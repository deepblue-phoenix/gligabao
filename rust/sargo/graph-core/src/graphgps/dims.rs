//! The size of a GraphGPS model and the layout of its flat parameters: `w0`, `b0`, `w1` and `w2` of every layer, `wo`, `bo` (laid out
//! like GCNII*'s, but this model's own copy), then the RWSE MLP, then the block of every layer.

use crate::common::layer::ClsHead;
use core::ops::Range;

/// The size of a GraphGPS model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Dims {
    /// Rows of X.
    pub in_features: usize,
    /// Width of the node embeddings (and of the graph embedding).
    pub hidden: usize,
    /// Number of graph layers.
    pub depth: usize,
    /// Number of outputs (classes).
    pub classes: usize,
}

impl Dims {
    /// `l` is 1-based in `w1` and `w2`.
    pub fn w0(&self) -> Range<usize> {
        0..self.hidden * self.in_features
    }
    pub fn b0(&self) -> Range<usize> {
        self.w0().end..self.w0().end + self.hidden
    }
    fn conv(&self, kind: usize, l: usize) -> Range<usize> {
        let size = self.hidden * self.hidden;
        let start = self.b0().end + (kind * self.depth + l - 1) * size;
        start..start + size
    }
    /// W1 of layer `l` (applied to the neighbours), [hidden][hidden].
    pub fn w1(&self, l: usize) -> Range<usize> {
        self.conv(0, l)
    }
    /// W2 of layer `l` (applied to the initial residual).
    pub fn w2(&self, l: usize) -> Range<usize> {
        self.conv(1, l)
    }
    /// The classification head (`wo`, then `bo`), after the layers.
    pub fn cls_head(&self) -> ClsHead {
        ClsHead::at(self.b0().end + 2 * self.depth * self.hidden * self.hidden, self.hidden, self.classes)
    }
    pub fn wo(&self) -> Range<usize> {
        self.cls_head().wo
    }
    pub fn bo(&self) -> Range<usize> {
        self.cls_head().bo
    }
    /// Length of the flat parameters (and of the gradients): the shared tensors, the RWSE MLP, the blocks.
    pub fn params_len(&self) -> usize {
        self.bo().end + params_len_after_bo(self)
    }
}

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
fn params_len_after_bo(d: &Dims) -> usize {
    rwse_tensors(d).b2.end - d.bo().end + d.depth * block_len(d)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dims() -> Dims {
        Dims { in_features: 4, hidden: 8, depth: 3, classes: 3 }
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
