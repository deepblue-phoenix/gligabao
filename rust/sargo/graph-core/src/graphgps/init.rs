//! The initial parameters of GraphGPS.

use super::dims::{block_tensors, ffn, rwse_tensors, Dims, K};
use crate::common::rng::Rng;
use core::ops::Range;

/// Initial parameters (`params_len` floats): He-like normal weights, zero biases, the norm scale 1.
pub fn init_params(d: &Dims, rng: &mut Rng, params: &mut [f32]) {
    let h = d.hidden;
    let mut shared = |r: Range<usize>, std: f32| params[r].iter_mut().for_each(|v| *v = rng.normal() * std);
    shared(d.w0(), libm::sqrtf(2.0 / d.in_features as f32));
    for l in 1..=d.depth {
        shared(d.w1(l), libm::sqrtf(1.0 / h as f32));
    }
    for l in 1..=d.depth {
        shared(d.w2(l), libm::sqrtf(1.0 / h as f32));
    }
    shared(d.wo(), libm::sqrtf(2.0 / h as f32));
    params[d.b0()].fill(0.0);
    params[d.bo()].fill(0.0);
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

