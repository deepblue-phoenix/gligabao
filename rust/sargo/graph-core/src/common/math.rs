//! The constants and small pure scalar helpers the models use.

pub const ALPHA: f32 = 0.1;
pub const LAMBDA: f32 = 0.5;

/// β_l = ln(λ / l + 1), the identity-mapping strength of layer l (1-based).
pub fn beta(l: usize) -> f32 {
    libm::logf(LAMBDA / l as f32 + 1.0)
}

/// Plain SGD: `params -= lr * grads`.
pub fn sgd_step(params: &mut [f32], grads: &[f32], lr: f32) {
    params.iter_mut().zip(grads).for_each(|(w, d)| *w -= lr * d);
}

/// Softmax cross-entropy of the logits for the class `label`.
pub fn cross_entropy(logits: &[f32], label: usize) -> f32 {
    let max = logits.iter().cloned().fold(f32::MIN, f32::max);
    let sum: f32 = logits.iter().map(|l| libm::expf(l - max)).sum();
    -libm::logf((libm::expf(logits[label] - max) / sum).max(1e-12))
}

/// Index of the largest value (the first of equals).
pub fn argmax(v: &[f32]) -> usize {
    (0..v.len()).fold(0, |best, i| if v[i] > v[best] { i } else { best })
}

/// In-place softmax.
pub fn softmax(v: &mut [f32]) {
    let max = v.iter().cloned().fold(f32::MIN, f32::max);
    v.iter_mut().for_each(|x| *x = libm::expf(*x - max));
    let sum: f32 = v.iter().sum();
    v.iter_mut().for_each(|x| *x /= sum);
}
