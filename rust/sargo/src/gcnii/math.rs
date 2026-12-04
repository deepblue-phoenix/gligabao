//! What the GCNII* model needs from `graph-core` besides the model, with the `Vec` conveniences of this crate.

pub use graph_core::common::math::{argmax, cross_entropy};
pub use graph_core::common::rng::Rng;

/// A random permutation of `0..len` (Fisher-Yates).
pub trait Permute {
    fn permutation(&mut self, len: usize) -> Vec<usize>;
}

impl Permute for Rng {
    fn permutation(&mut self, len: usize) -> Vec<usize> {
        let mut order: Vec<usize> = (0..len).collect();
        self.shuffle(&mut order);
        order
    }
}

/// Softmax of the logits.
pub fn softmax(logits: &[f32]) -> Vec<f32> {
    let mut probs = logits.to_vec();
    graph_core::common::math::softmax(&mut probs);
    probs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_sums_to_one_and_the_loss_is_positive() {
        let logits = [0.1, 2.0, -1.0];
        assert!((softmax(&logits).iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(cross_entropy(&logits, 1) > 0.0);
        assert_eq!(argmax(&logits), 1);
    }
}
