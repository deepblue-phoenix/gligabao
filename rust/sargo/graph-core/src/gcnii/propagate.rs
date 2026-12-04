//! The propagation of a GCNII* layer: the fixed matrix Â.

use crate::common::graph::Graph;

/// `out = Â h`, [hidden][n].
pub fn propagate(g: &Graph, h: &[f32], hidden: usize, out: &mut [f32]) {
    g.spmm(h, hidden, out);
}

/// Backward of `propagate`: `dh = Âᵀ dout` (Â is symmetric, so `Âᵀ = Â`).
pub fn propagate_backward(g: &Graph, dout: &[f32], hidden: usize, dh: &mut [f32]) {
    g.spmm(dout, hidden, dh);
}
