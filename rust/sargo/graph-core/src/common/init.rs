//! The initial parameters of either model: the shared tensors here, the tensors of one model in that model's module.

use super::{dispatch, Dims, Rng};

/// Initial parameters (`params_len` floats): He-like normal weights, zero biases, and the tensors of the model (`dispatch::init_extra`).
pub fn init_params(d: &Dims, rng: &mut Rng, params: &mut [f32]) {
    let mut normal = |r: core::ops::Range<usize>, std: f32| params[r].iter_mut().for_each(|v| *v = rng.normal() * std);
    normal(d.w0(), libm::sqrtf(2.0 / d.in_features as f32));
    for l in 1..=d.depth {
        normal(d.w1(l), libm::sqrtf(1.0 / d.hidden as f32));
    }
    for l in 1..=d.depth {
        normal(d.w2(l), libm::sqrtf(1.0 / d.hidden as f32));
    }
    normal(d.wo(), libm::sqrtf(2.0 / d.hidden as f32));
    dispatch::init_extra(d, rng, params);
    params[d.b0()].fill(0.0);
    params[d.bo()].fill(0.0);
}
