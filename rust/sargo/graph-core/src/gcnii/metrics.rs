//! The metrics of GCNII*: counters, estimated FLOPs, time (if the caller gave a clock) and the statistics of the gradients. See
//! `common/metrics.rs` for the rules (off by default, never in a loop). Every method returns the new `Metrics`; the `Workspace` keeps it.

use super::Dims;
use crate::common::metrics::GradStat;

/// What a `Workspace` with metrics on has recorded since `enable_metrics` (or since the last `merge`d reset).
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
    /// Estimated floating point operations (multiply-adds count 2): from the shapes, not measured. Only the matrix products and the
    /// propagation; the element-wise work is left out.
    pub forward_flops: u64,
    pub backward_flops: u64,
    /// Nanoseconds in `encode` and `backward_encoder`; 0 without a clock.
    pub encode_ns: u64,
    pub backward_ns: u64,
    /// Gradient statistics, after the backward pass: `w0`, `b0`, `w1` and `w2` of all layers, the head (`wo` and `bo`).
    pub grad_w0: GradStat,
    pub grad_b0: GradStat,
    pub grad_w1: GradStat,
    pub grad_w2: GradStat,
    pub grad_head: GradStat,
}

/// Estimated FLOPs of `encode` for a graph of `n` nodes and `nnz` entries.
pub fn encode_flops(d: &Dims, n: usize, nnz: usize) -> u64 {
    let (h, f, n, nnz, l) = (d.hidden as u64, d.in_features as u64, n as u64, nnz as u64, d.depth as u64);
    // input projection, then per layer the propagation and the two transforms
    2 * f * h * n + l * (2 * nnz * h + 4 * h * h * n)
}

/// Estimated FLOPs of `backward_encoder`: the propagation again, the transforms twice (input and weight gradients), the weight gradient of the projection.
pub fn backward_flops(d: &Dims, n: usize, nnz: usize) -> u64 {
    let (h, f, n, nnz, l) = (d.hidden as u64, d.in_features as u64, n as u64, nnz as u64, d.depth as u64);
    2 * f * h * n + l * (2 * nnz * h + 8 * h * h * n)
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
        let stat = |r: core::ops::Range<usize>| GradStat::of(&grads[r]);
        let layers = |w: fn(&Dims, usize) -> core::ops::Range<usize>| (1..=d.depth).fold(GradStat::default(), |s, l| s.merge(stat(w(d, l))));
        Metrics {
            backward_calls: self.backward_calls + 1,
            backward_flops: self.backward_flops + backward_flops(d, n, nnz),
            backward_ns: self.backward_ns + ns,
            grad_w0: self.grad_w0.merge(stat(d.w0())),
            grad_b0: self.grad_b0.merge(stat(d.b0())),
            grad_w1: self.grad_w1.merge(layers(Dims::w1)),
            grad_w2: self.grad_w2.merge(layers(Dims::w2)),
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
            grad_w0: self.grad_w0.merge(o.grad_w0),
            grad_b0: self.grad_b0.merge(o.grad_b0),
            grad_w1: self.grad_w1.merge(o.grad_w1),
            grad_w2: self.grad_w2.merge(o.grad_w2),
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
    pub fn grads(&self) -> [(&'static str, GradStat); 5] {
        [("w0", self.grad_w0), ("b0", self.grad_b0), ("w1", self.grad_w1), ("w2", self.grad_w2), ("head", self.grad_head)]
    }
}
