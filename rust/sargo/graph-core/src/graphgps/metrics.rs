//! The metrics of GraphGPS: the same as GCNII*'s (counters, estimated FLOPs, time if the caller gave a clock) and the gradient statistics
//! of its tensor groups. See `common/metrics.rs` for the rules (off by default, never in a loop). Every method returns the new `Metrics`.

use super::dims::{block_tensors, rwse_tensors, Dims, K};
use crate::common::metrics::GradStat;
use core::ops::Range;

/// What a `Workspace` with metrics on has recorded since `enable_metrics`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Metrics {
    /// Calls of `encode` (a `forward` is one) and of `backward_encoder` (an `example_grads` is one).
    pub encode_calls: u64,
    pub backward_calls: u64,
    /// Training examples (`example_grads`) and how many were classified right; the sum of their losses (the mean is `loss_sum / examples`).
    pub examples: u64,
    pub correct: u64,
    pub loss_sum: f64,
    /// Nodes, edges (the entries of the graph) and graph layers, summed over the `encode` calls.
    pub nodes: u64,
    pub edges: u64,
    pub layers: u64,
    /// Estimated floating point operations (multiply-adds count 2): from the shapes, not measured. The matrix products, the propagation,
    /// the attention and the RWSE walks; the element-wise work is left out.
    pub forward_flops: u64,
    pub backward_flops: u64,
    /// Nanoseconds in `encode` and `backward_encoder`; 0 without a clock.
    pub encode_ns: u64,
    pub backward_ns: u64,
    /// Gradient statistics, after the backward pass: the input projection (`w0`, `b0`), the local branch (`w1`, `w2` of all layers), the
    /// RWSE MLP, the attention (`wq wk wv wp`), the LayerNorms (`gamma beta`), the FFNs, the head (`wo`, `bo`).
    pub grad_input: GradStat,
    pub grad_local: GradStat,
    pub grad_rwse: GradStat,
    pub grad_attention: GradStat,
    pub grad_norm: GradStat,
    pub grad_ffn: GradStat,
    pub grad_head: GradStat,
}

/// Estimated FLOPs of `encode` for a graph of `n` nodes and `nnz` entries.
pub fn encode_flops(d: &Dims, n: usize, nnz: usize) -> u64 {
    let (h, f, n, nnz, l, k) = (d.hidden as u64, d.in_features as u64, n as u64, nnz as u64, d.depth as u64, K as u64);
    let rwse = 2 * n * k * nnz + 2 * k * h * n + 2 * h * h * n;
    let local = 2 * nnz * h + 4 * h * h * n;
    // the block: q, k, v, p (8 h² n), scores and weighted sum (4 n² h), the FFN of width 2h (8 h² n)
    let block = 16 * h * h * n + 4 * n * n * h;
    rwse + 2 * f * h * n + l * (local + block)
}

/// Estimated FLOPs of `backward_encoder`: the matrix products twice (input and weight gradients).
pub fn backward_flops(d: &Dims, n: usize, nnz: usize) -> u64 {
    let (h, f, n, nnz, l, k) = (d.hidden as u64, d.in_features as u64, n as u64, nnz as u64, d.depth as u64, K as u64);
    let rwse = 2 * k * h * n + 4 * h * h * n;
    let local = 2 * nnz * h + 8 * h * h * n;
    let block = 2 * (16 * h * h * n + 4 * n * n * h);
    rwse + 2 * f * h * n + l * (local + block)
}

impl Metrics {
    /// After an `encode` (`ns`: its time, 0 without a clock).
    pub fn after_encode(self, d: &Dims, n: usize, nnz: usize, ns: u64) -> Metrics {
        Metrics {
            encode_calls: self.encode_calls + 1,
            nodes: self.nodes + n as u64,
            edges: self.edges + nnz as u64,
            layers: self.layers + d.depth as u64,
            forward_flops: self.forward_flops + encode_flops(d, n, nnz),
            encode_ns: self.encode_ns + ns,
            ..self
        }
    }

    /// After the head of a `forward`: logits = Wo · pooled.
    pub fn after_head(self, d: &Dims) -> Metrics {
        Metrics { forward_flops: self.forward_flops + 2 * (d.hidden * d.classes) as u64, ..self }
    }

    /// After a `backward_encoder`; `grads` are the gradients it wrote.
    pub fn after_backward(self, d: &Dims, n: usize, nnz: usize, grads: &[f32], ns: u64) -> Metrics {
        let stat = |r: Range<usize>| GradStat::of(&grads[r]);
        let all = |ranges: &dyn Fn(usize) -> [Range<usize>; 2]| (1..=d.depth).fold(GradStat::default(), |s, l| ranges(l).into_iter().fold(s, |s, r| s.merge(stat(r))));
        let blocks = |pick: &dyn Fn(&super::dims::BlockTensors) -> [Range<usize>; 4]| {
            (1..=d.depth).fold(GradStat::default(), |s, l| pick(&block_tensors(d, l)).into_iter().fold(s, |s, r| s.merge(stat(r))))
        };
        let rw = rwse_tensors(d);
        Metrics {
            backward_calls: self.backward_calls + 1,
            backward_flops: self.backward_flops + backward_flops(d, n, nnz),
            backward_ns: self.backward_ns + ns,
            grad_input: self.grad_input.merge(stat(d.w0())).merge(stat(d.b0())),
            grad_local: self.grad_local.merge(all(&|l| [d.w1(l), d.w2(l)])),
            grad_rwse: [rw.w1, rw.b1, rw.w2, rw.b2].into_iter().fold(self.grad_rwse, |s, r| s.merge(stat(r))),
            grad_attention: self.grad_attention.merge(blocks(&|t| [t.wq.clone(), t.wk.clone(), t.wv.clone(), t.wp.clone()])),
            grad_norm: self.grad_norm.merge(all_norm(d, grads)),
            grad_ffn: self.grad_ffn.merge(blocks(&|t| [t.wa.clone(), t.ba.clone(), t.wb.clone(), t.bb.clone()])),
            ..self
        }
    }

    /// After the gradient of the head of an example (`grads`: the flat gradients, the head's tensors set).
    pub fn after_head_grads(self, d: &Dims, grads: &[f32]) -> Metrics {
        let head = GradStat::of(&grads[d.wo()]).merge(GradStat::of(&grads[d.bo()]));
        Metrics { grad_head: self.grad_head.merge(head), ..self }
    }

    /// After the gradient of the link head of a link example.
    pub fn after_link_head(self, head_grads: &[f32]) -> Metrics {
        Metrics { grad_head: self.grad_head.merge(GradStat::of(head_grads)), ..self }
    }

    /// After a training example: its loss and whether the class was right.
    pub fn after_example(self, loss: f32, correct: bool) -> Metrics {
        Metrics { examples: self.examples + 1, correct: self.correct + correct as u64, loss_sum: self.loss_sum + loss as f64, ..self }
    }

    /// The counters of both (the metrics of several workspaces, say one per thread, add up).
    pub fn merge(self, o: Metrics) -> Metrics {
        Metrics {
            encode_calls: self.encode_calls + o.encode_calls,
            backward_calls: self.backward_calls + o.backward_calls,
            examples: self.examples + o.examples,
            correct: self.correct + o.correct,
            loss_sum: self.loss_sum + o.loss_sum,
            nodes: self.nodes + o.nodes,
            edges: self.edges + o.edges,
            layers: self.layers + o.layers,
            forward_flops: self.forward_flops + o.forward_flops,
            backward_flops: self.backward_flops + o.backward_flops,
            encode_ns: self.encode_ns + o.encode_ns,
            backward_ns: self.backward_ns + o.backward_ns,
            grad_input: self.grad_input.merge(o.grad_input),
            grad_local: self.grad_local.merge(o.grad_local),
            grad_rwse: self.grad_rwse.merge(o.grad_rwse),
            grad_attention: self.grad_attention.merge(o.grad_attention),
            grad_norm: self.grad_norm.merge(o.grad_norm),
            grad_ffn: self.grad_ffn.merge(o.grad_ffn),
            grad_head: self.grad_head.merge(o.grad_head),
        }
    }

    /// The counters by name, for reporting.
    pub fn counters(&self) -> [(&'static str, f64); 12] {
        [
            ("encode_calls", self.encode_calls as f64),
            ("backward_calls", self.backward_calls as f64),
            ("examples", self.examples as f64),
            ("correct", self.correct as f64),
            ("loss_sum", self.loss_sum),
            ("nodes", self.nodes as f64),
            ("edges", self.edges as f64),
            ("layers", self.layers as f64),
            ("forward_flops", self.forward_flops as f64),
            ("backward_flops", self.backward_flops as f64),
            ("encode_ns", self.encode_ns as f64),
            ("backward_ns", self.backward_ns as f64),
        ]
    }

    /// The gradient statistics by name.
    pub fn grads(&self) -> [(&'static str, GradStat); 7] {
        [
            ("input", self.grad_input),
            ("local", self.grad_local),
            ("rwse", self.grad_rwse),
            ("attention", self.grad_attention),
            ("norm", self.grad_norm),
            ("ffn", self.grad_ffn),
            ("head", self.grad_head),
        ]
    }
}

/// The statistics of `gamma` and `beta` of every layer.
fn all_norm(d: &Dims, grads: &[f32]) -> GradStat {
    (1..=d.depth).fold(GradStat::default(), |s, l| {
        let t = block_tensors(d, l);
        s.merge(GradStat::of(&grads[t.gamma])).merge(GradStat::of(&grads[t.beta]))
    })
}
