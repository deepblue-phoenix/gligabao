//! GraphGPS (Rampášek et al., NeurIPS 2022), the minimal variant: RWSE + a local GCNII* layer + global self-attention.
//!
//!   H0     = ReLU(W0 X + b0 + RWSE-MLP(RWSE))                     RWSE: the K-step return probabilities (`rwse.rs`)
//!   local  = GCNII*-layer(H_{l-1}, H0)                            the same layer as GCNII* (`common/workspace.rs`, Â propagation)
//!   global = Wp · MHA(H_{l-1})                                    every node attends to every node of the graph (`attention.rs`)
//!   Y      = LayerNorm(local + global + H_{l-1})
//!   H_l    = Y + W_b GELU(W_a Y + b_a)                            the FFN, 2x expansion, with its residual (`block.rs`)
//!
//! The pooling and the head are the shared ones. The input projection, the local GCNII* step and the chain of layers run in
//! `common/workspace.rs`; this module adds what the other models do not have: the RWSE input, the global branch, the norm and the FFN.
//! Its tensors are laid out after the shared ones in the flat parameters: the RWSE MLP, then the block of every layer.
//!
//! Memory: no allocation, all in the work buffer. The attention works row by row (a softmax row is `n` floats), never an `n × n` matrix,
//! so the cost is O(n²·hidden) time and O(n·hidden) memory; the RWSE costs O(n·K·nnz) time.

use crate::{Dims, Rng};
use core::ops::Range;

pub mod attention;
pub mod block;
pub mod rwse;

/// Steps of the random walk of the RWSE: the input has `K` features per node.
pub const K: usize = 16;

/// Attention heads: 4 when `hidden` is divisible by 4, else 2, else 1.
pub fn heads(hidden: usize) -> usize {
    [4, 2].into_iter().find(|h| hidden % h == 0).unwrap_or(1)
}

/// The width of the FFN: twice the hidden width.
pub fn ffn(hidden: usize) -> usize {
    2 * hidden
}

/// The tensors of the RWSE MLP `Linear(K, hidden) - ReLU - Linear(hidden, hidden)`.
pub struct RwseTensors {
    pub w1: Range<usize>,
    pub b1: Range<usize>,
    pub w2: Range<usize>,
    pub b2: Range<usize>,
}

/// The tensors of the block of one layer (the global branch, the norm and the FFN).
pub struct BlockTensors {
    pub wq: Range<usize>,
    pub wk: Range<usize>,
    pub wv: Range<usize>,
    pub wp: Range<usize>,
    pub gamma: Range<usize>,
    pub beta: Range<usize>,
    pub wa: Range<usize>,
    pub ba: Range<usize>,
    pub wb: Range<usize>,
    pub bb: Range<usize>,
}

/// Consecutive ranges of the given lengths starting at `start`.
fn ranges<const N: usize>(start: usize, lens: [usize; N]) -> [Range<usize>; N] {
    let mut at = start;
    lens.map(|len| {
        at += len;
        at - len..at
    })
}

pub fn rwse_tensors(d: &Dims) -> RwseTensors {
    let h = d.hidden;
    let [w1, b1, w2, b2] = ranges(d.bo().end, [h * K, h, h * h, h]);
    RwseTensors { w1, b1, w2, b2 }
}

fn block_len(d: &Dims) -> usize {
    let (h, f) = (d.hidden, ffn(d.hidden));
    4 * h * h + 2 * h + f * h + f + h * f + h
}

/// The tensors of layer `l` (1-based).
pub fn block_tensors(d: &Dims, l: usize) -> BlockTensors {
    let (h, f) = (d.hidden, ffn(d.hidden));
    let start = rwse_tensors(d).b2.end + (l - 1) * block_len(d);
    let [wq, wk, wv, wp, gamma, beta, wa, ba, wb, bb] = ranges(start, [h * h, h * h, h * h, h * h, h, h, f * h, f, h * f, h]);
    BlockTensors { wq, wk, wv, wp, gamma, beta, wa, ba, wb, bb }
}

/// Floats of the tensors of GraphGPS after `bo`.
pub fn params_len(d: &Dims) -> usize {
    rwse_tensors(d).b2.end - d.bo().end + d.depth * block_len(d)
}

/// Initial tensors: normal weights (He-like), zero biases, the norm scale 1.
pub fn init(d: &Dims, rng: &mut Rng, params: &mut [f32]) {
    let h = d.hidden;
    let mut normal = |r: Range<usize>, fan_in: usize| {
        let std = libm::sqrtf(1.0 / fan_in as f32);
        params[r].iter_mut().for_each(|v| *v = rng.normal() * std)
    };
    let r = rwse_tensors(d);
    normal(r.w1, K);
    normal(r.w2, h);
    for l in 1..=d.depth {
        let b = block_tensors(d, l);
        [b.wq, b.wk, b.wv, b.wp, b.wa].into_iter().for_each(|w| normal(w, h));
        normal(b.wb, ffn(h));
    }
    for r in [rwse_tensors(d).b1, rwse_tensors(d).b2] {
        params[r].fill(0.0);
    }
    for l in 1..=d.depth {
        let b = block_tensors(d, l);
        params[b.gamma].fill(1.0);
        [b.beta, b.ba, b.bb].into_iter().for_each(|r| params[r].fill(0.0));
    }
}

/// Floats of the work buffer, for `layers` kept layers of a graph of `n` nodes: (per layer, the RWSE input and its hidden layer, scratch).
/// Scratch holds two rows of `n` (the softmax rows, the walk of the RWSE) and, when `training`, the gradients of the block.
pub fn buffers(d: &Dims, layers: usize, n: usize, training: bool) -> (usize, usize, usize) {
    (layers * block::kept(d, n), (K + d.hidden) * n, 2 * n + if training { block::backward_scratch(d, n) } else { 0 })
}

/// Y[out][n] = W[out][inp] · X[inp][n] (+ bias per row).
pub(crate) fn linear(w: &[f32], out: usize, inp: usize, x: &[f32], n: usize, bias: Option<&[f32]>, y: &mut [f32]) {
    for f in 0..out {
        for i in 0..n {
            let s: f32 = (0..inp).map(|k| w[f * inp + k] * x[k * n + i]).sum();
            y[f * n + i] = s + bias.map_or(0.0, |b| b[f]);
        }
    }
}

/// dX[inp][n] += Wᵀ · dY[out][n].
pub(crate) fn linear_back_acc(w: &[f32], out: usize, inp: usize, dy: &[f32], n: usize, dx: &mut [f32]) {
    for k in 0..inp {
        for i in 0..n {
            dx[k * n + i] += (0..out).map(|f| w[f * inp + k] * dy[f * n + i]).sum::<f32>();
        }
    }
}

/// dW[out][inp] = dY[out][n] · X[inp][n]ᵀ into `grads[w]`, and with `b` the sum of every row of dY into `grads[b]`.
pub(crate) fn weight_grad(dy: &[f32], out: usize, x: &[f32], inp: usize, n: usize, grads: &mut [f32], w: Range<usize>, b: Option<Range<usize>>) {
    for f in 0..out {
        for k in 0..inp {
            grads[w.start + f * inp + k] = (0..n).map(|i| dy[f * n + i] * x[k * n + i]).sum();
        }
    }
    if let Some(b) = b {
        for f in 0..out {
            grads[b.start + f] = dy[f * n..(f + 1) * n].iter().sum();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Kind;

    fn dims() -> Dims {
        Dims { in_features: 4, hidden: 8, depth: 3, classes: 3, kind: Kind::GraphGps }
    }

    #[test]
    fn tensors_follow_the_shared_ones_without_gaps() {
        let d = dims();
        assert_eq!(rwse_tensors(&d).w1.start, d.bo().end);
        assert_eq!(block_tensors(&d, 1).wq.start, rwse_tensors(&d).b2.end);
        assert!((1..d.depth).all(|l| block_tensors(&d, l).bb.end == block_tensors(&d, l + 1).wq.start));
        assert_eq!(block_tensors(&d, d.depth).bb.end, d.params_len());
    }

    #[test]
    fn heads_divide_the_hidden_width() {
        assert_eq!((heads(16), heads(6), heads(5)), (4, 2, 1));
    }
}
