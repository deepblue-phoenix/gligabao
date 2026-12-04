//! GATII*: GCNII* with the fixed propagation Â of every layer replaced by learned graph attention (one GAT head per layer,
//! `attention.rs`). Everything else is GCNII*'s, shared in `common/`. The tensors and buffers that only this model has are here:
//! the attention vector of every layer (after the shared tensors in the flat parameters), the α of every layer and the scratch.

use crate::{Dims, Rng};
use attention::Attention;
use core::ops::Range;

pub mod attention;

/// The attention vector [a_src, a_dst] of layer `l` (1-based), in the flat parameters.
pub fn att(d: &Dims, l: usize) -> Range<usize> {
    let start = d.bo().end + (l - 1) * 2 * d.hidden;
    start..start + 2 * d.hidden
}

/// Length of the attention vectors of all the layers (the tensors after `bo`).
pub fn att_len(d: &Dims) -> usize {
    d.depth * 2 * d.hidden
}

/// Floats of α and of scratch for `layers` layers of a graph of `n` nodes and `nnz` entries: α per layer and entry, scratch 5 * n
/// (forward uses the first 2 * n).
pub fn buffers(layers: usize, n: usize, nnz: usize) -> (usize, usize) {
    (layers * nnz, 5 * n)
}

/// The propagation of one layer: out_i = Σ_j α_ij h_j with the attention weights of `a`; α is written to `alpha` (one per graph entry).
pub fn propagate(at: &Attention, out: &mut [f32], alpha: &mut [f32], scratch: &mut [f32]) {
    attention::forward(at, out, alpha, scratch);
}

/// Backward of `propagate`: writes dh and the gradient of the attention vector `da` (see `attention::backward`).
pub fn propagate_backward(at: &Attention, alpha: &[f32], dout: &[f32], dh: &mut [f32], da: &mut [f32], scratch: &mut [f32]) {
    attention::backward(at, alpha, dout, dh, da, scratch);
}

/// The initial attention vectors: normal with std 0.1, every layer (the shared tensors are initialised before, in `common/init.rs`).
pub fn init_attention(d: &Dims, rng: &mut Rng, params: &mut [f32]) {
    for l in 1..=d.depth {
        params[att(d, l)].iter_mut().for_each(|v| *v = rng.normal() * 0.1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attention_vectors_follow_the_shared_tensors_one_per_layer() {
        let d = Dims { in_features: 4, hidden: 5, depth: 3, classes: 3, kind: crate::Kind::Gatii };
        assert_eq!(att(&d, 1).start, d.bo().end);
        assert!((1..d.depth).all(|l| att(&d, l).end == att(&d, l + 1).start));
        assert_eq!(att(&d, d.depth).end, d.params_len());
        assert_eq!(att_len(&d), d.depth * 2 * d.hidden);
    }

    #[test]
    fn init_touches_only_the_attention_vectors() {
        let d = Dims { in_features: 4, hidden: 5, depth: 3, classes: 3, kind: crate::Kind::Gatii };
        let mut p = std::vec![0.0; d.params_len()];
        init_attention(&d, &mut Rng::new(1), &mut p);
        assert!(p[..d.bo().end].iter().all(|v| *v == 0.0));
        assert!(p[att(&d, 1).start..].iter().all(|v| *v != 0.0));
    }
}
