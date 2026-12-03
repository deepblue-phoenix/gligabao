//! The RNG and the initial weights.

use crate::Dims;

/// Tiny xorshift RNG. Used for the weight initialisation and, by the caller, for shuffles.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    pub fn uniform(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 + 0.5) / (1u64 << 24) as f32
    }

    pub fn normal(&mut self) -> f32 {
        let (u1, u2) = (self.uniform(), self.uniform());
        libm::sqrtf(-2.0 * libm::logf(u1)) * libm::cosf(2.0 * core::f32::consts::PI * u2)
    }

    /// Fisher-Yates shuffle of `out` (any content).
    pub fn shuffle<T>(&mut self, out: &mut [T]) {
        for i in (1..out.len()).rev() {
            let j = self.next_u64() as usize % (i + 1);
            out.swap(i, j);
        }
    }
}

/// Initial parameters (`params_len` floats): He-like normal weights, zero biases, small attention vectors.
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
    if d.attention {
        for l in 1..=d.depth {
            normal(d.att(l), 0.1);
        }
    }
    params[d.b0()].fill(0.0);
    params[d.bo()].fill(0.0);
}
