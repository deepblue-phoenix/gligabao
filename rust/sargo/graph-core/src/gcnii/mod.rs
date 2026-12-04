//! GCNII*: the untied variant of GCNII (Chen et al., ICML 2020). Its layers propagate with the fixed matrix Â (the renormalized adjacency,
//! `Graph`), so a model of this kind has no tensors beyond the shared ones (`common/dims.rs`). The rest of the model (the input
//! projection, the identity mapping, the pooling and the head) is shared with GATII* and runs in `common/workspace.rs`.

use crate::Graph;

/// The propagation of one layer: `out = Â h`, [hidden][n].
pub fn propagate(g: &Graph, h: &[f32], hidden: usize, out: &mut [f32]) {
    g.spmm(h, hidden, out);
}

/// Backward of `propagate`: `dh = Âᵀ dout` (Â is symmetric, so `Âᵀ = Â`).
pub fn propagate_backward(g: &Graph, dout: &[f32], hidden: usize, dh: &mut [f32]) {
    g.spmm(dout, hidden, dh);
}

#[cfg(test)]
mod tests {
    use crate::Dims;

    #[test]
    fn has_no_tensors_beyond_the_shared_ones() {
        let d = Dims { in_features: 4, hidden: 5, depth: 3, classes: 3, kind: crate::Kind::Gcnii };
        assert_eq!(d.params_len(), d.bo().end);
    }
}
