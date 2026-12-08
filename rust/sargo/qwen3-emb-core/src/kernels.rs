//! Scalar math kernels of the engine (phase 3): correctness first, no SIMD, no allocation. Every output buffer is an explicit `&mut` argument.
//!
//! - `quantize_row_q8_0` / `vec_dot_q8_0` / `matmul_q8_0`: the `W8A8` linear projection, `Y = X W^T`; `matmul_q8_0_f32`: the `W8A32` variant (phase 4).
//! - `rms_norm`, `rope_table` + `rope_apply`, `causal_softmax`, `swiglu`.
//!
//! Phase 5: the `*_with` functions run a kernel at the instruction set level of an `Isa` (`isa.rs`; SSE4.1, AVX2, AVX-512 VNNI on x86-64,
//! kernels in `simd.rs`) and `matmul_q8_0_with` also spreads the work over an `Exec`'s threads. The functions without `_with` are the scalar
//! reference the `_with` ones are tested against (`Isa::SCALAR` gives exactly them).

use crate::isa::{Exec, Isa, IsaKind, Shared};
use crate::q8::{dequantize_block, f16_bits_to_f32, quantize_block, BlockQ8_0};
use crate::{Q8_BLOCK, RMS_EPS, ROPE_THETA};

/// Quantizes a row (a multiple of 32 values) into `out` (`x.len() / 32` blocks), one scale per block.
pub fn quantize_row_q8_0(x: &[f32], out: &mut [BlockQ8_0]) -> Result<(), &'static str> {
    if x.len() % Q8_BLOCK != 0 || out.len() != x.len() / Q8_BLOCK {
        return Err("quantize_row_q8_0: x must be a multiple of 32 and out must have x.len() / 32 blocks");
    }
    x.chunks_exact(Q8_BLOCK).zip(out.iter_mut()).for_each(|(c, o)| {
        let block: &[f32; Q8_BLOCK] = c.try_into().expect("chunk of 32");
        *o = quantize_block(block);
    });
    Ok(())
}

/// Dequantizes a row of blocks into `out` (`x.len() * 32` values).
pub fn dequantize_row_q8_0(x: &[BlockQ8_0], out: &mut [f32]) -> Result<(), &'static str> {
    if out.len() != x.len() * Q8_BLOCK {
        return Err("dequantize_row_q8_0: out must have x.len() * 32 values");
    }
    x.iter().zip(out.chunks_exact_mut(Q8_BLOCK)).for_each(|(b, o)| dequantize_block(b, o.try_into().expect("chunk of 32")));
    Ok(())
}

/// Dot product of two rows of blocks: per block an exact `i8 x i8 -> i32` sum, scaled by `d_x * d_w`, accumulated in `f32`.
/// The caller guarantees equal lengths (checked by `matmul_q8_0`); extra blocks of the longer row are ignored.
pub fn vec_dot_q8_0(x: &[BlockQ8_0], w: &[BlockQ8_0]) -> f32 {
    x.iter().zip(w.iter()).fold(0.0f32, |acc, (bx, bw)| {
        let (dx, dw, qx, qw) = (bx.d, bw.d, bx.qs, bw.qs);
        let isum: i32 = qx.iter().zip(qw.iter()).map(|(a, b)| *a as i32 * *b as i32).sum();
        acc + isum as f32 * (f16_bits_to_f32(dx) * f16_bits_to_f32(dw))
    })
}

/// `out[m, n] = sum_k x[m, k] * w[n, k]`: `x` is `m` quantized activation rows and `w` is `n` weight rows, both of `k / 32` blocks.
pub fn matmul_q8_0(x: &[BlockQ8_0], w: &[BlockQ8_0], k: usize, out: &mut [f32]) -> Result<(), &'static str> {
    let kb = k / Q8_BLOCK;
    if k == 0 || k % Q8_BLOCK != 0 || x.len() % kb != 0 || w.len() % kb != 0 {
        return Err("matmul_q8_0: k must be a positive multiple of 32 and x, w whole rows of k / 32 blocks");
    }
    let (m, n) = (x.len() / kb, w.len() / kb);
    if out.len() != m * n {
        return Err("matmul_q8_0: out must have m * n values");
    }
    x.chunks_exact(kb).zip(out.chunks_exact_mut(n)).for_each(|(xr, orow)| {
        orow.iter_mut().zip(w.chunks_exact(kb)).for_each(|(o, wr)| *o = vec_dot_q8_0(xr, wr));
    });
    Ok(())
}

/// `W8A32` matmul: `out[m, n] = sum_k x[m, k] * w[n, k]` with `x` in `f32` (not quantized) and `w` as `Q8_0` rows (`k / 32` blocks).
/// Per block the `f32` sum `sum(x * q)` is scaled by `d_w`; only the weights are 8-bit, so it is slower than `matmul_q8_0` but exact in the activations.
pub fn matmul_q8_0_f32(x: &[f32], w: &[BlockQ8_0], k: usize, out: &mut [f32]) -> Result<(), &'static str> {
    let kb = k / Q8_BLOCK;
    if k == 0 || k % Q8_BLOCK != 0 || x.len() % k != 0 || w.len() % kb != 0 {
        return Err("matmul_q8_0_f32: k must be a positive multiple of 32 and x, w whole rows of k values / k / 32 blocks");
    }
    let (m, n) = (x.len() / k, w.len() / kb);
    if out.len() != m * n {
        return Err("matmul_q8_0_f32: out must have m * n values");
    }
    x.chunks_exact(k).zip(out.chunks_exact_mut(n)).for_each(|(xr, orow)| {
        orow.iter_mut().zip(w.chunks_exact(kb)).for_each(|(o, wr)| {
            *o = xr.chunks_exact(Q8_BLOCK).zip(wr.iter()).fold(0.0f32, |acc, (xb, wb)| {
                let (d, qs) = (wb.d, wb.qs);
                acc + xb.iter().zip(qs.iter()).map(|(a, q)| a * *q as f32).sum::<f32>() * f16_bits_to_f32(d)
            });
        });
    });
    Ok(())
}

/// `out = x / sqrt(mean(x^2) + eps) * weight`, in `f32`. Used for the layer norms (`n = 1024`) and the per-head QK-Norm (`n = 128`).
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) -> Result<(), &'static str> {
    if x.is_empty() || weight.len() != x.len() || out.len() != x.len() {
        return Err("rms_norm: x, weight and out must have the same non-zero length");
    }
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let scale = 1.0 / libm::sqrtf(mean_sq + eps);
    out.iter_mut().zip(x.iter().zip(weight.iter())).for_each(|(o, (v, w))| *o = v * scale * w);
    Ok(())
}

/// `rms_norm` with the model's `eps = 1e-6`.
pub fn rms_norm_default(x: &[f32], weight: &[f32], out: &mut [f32]) -> Result<(), &'static str> {
    rms_norm(x, weight, RMS_EPS, out)
}

/// `cos` and `sin` of `pos * theta^(-2i / head_dim)` for `i in 0..head_dim/2` (`theta = 1e6`), the angles of one position.
pub fn rope_table(pos: usize, cos: &mut [f32], sin: &mut [f32]) -> Result<(), &'static str> {
    if cos.len() != sin.len() || cos.is_empty() {
        return Err("rope_table: cos and sin must have the same non-zero length (head_dim / 2)");
    }
    let head_dim = (cos.len() * 2) as f32;
    cos.iter_mut().zip(sin.iter_mut()).enumerate().for_each(|(i, (c, s))| {
        let angle = pos as f32 * libm::powf(ROPE_THETA, -((2 * i) as f32) / head_dim);
        *c = libm::cosf(angle);
        *s = libm::sinf(angle);
    });
    Ok(())
}

/// Split-half RoPE of one head in place: `x = [a | b]` (halves of `head_dim / 2`), result `[a cos - b sin | b cos + a sin]`.
pub fn rope_apply(x: &mut [f32], cos: &[f32], sin: &[f32]) -> Result<(), &'static str> {
    let half = cos.len();
    if x.len() != half * 2 || sin.len() != half {
        return Err("rope_apply: x must have 2 * cos.len() values and sin the same length as cos");
    }
    let (a, b) = x.split_at_mut(half);
    a.iter_mut().zip(b.iter_mut()).zip(cos.iter().zip(sin.iter())).for_each(|((va, vb), (c, s))| {
        let (xa, xb) = (*va, *vb);
        *va = xa * c - xb * s;
        *vb = xb * c + xa * s;
    });
    Ok(())
}

/// Causal softmax of the score row of query position `q_pos` over `scores.len()` key positions: keys `0..=q_pos` get the softmax
/// (max-subtracted), the keys after the query get exactly 0. In place.
pub fn causal_softmax(scores: &mut [f32], q_pos: usize) -> Result<(), &'static str> {
    if q_pos >= scores.len() {
        return Err("causal_softmax: q_pos must be inside the score row");
    }
    let (visible, hidden) = scores.split_at_mut(q_pos + 1);
    let max = visible.iter().fold(f32::NEG_INFINITY, |m, v| m.max(*v));
    visible.iter_mut().for_each(|v| *v = libm::expf(*v - max));
    let inv = 1.0 / visible.iter().sum::<f32>();
    visible.iter_mut().for_each(|v| *v *= inv);
    hidden.iter_mut().for_each(|v| *v = 0.0);
    Ok(())
}

/// `silu(x) = x / (1 + e^-x)`.
pub fn silu(x: f32) -> f32 {
    x / (1.0 + libm::expf(-x))
}

/// `out = silu(gate) * up`.
pub fn swiglu(gate: &[f32], up: &[f32], out: &mut [f32]) -> Result<(), &'static str> {
    if gate.len() != up.len() || out.len() != gate.len() {
        return Err("swiglu: gate, up and out must have the same length");
    }
    out.iter_mut().zip(gate.iter().zip(up.iter())).for_each(|(o, (g, u))| *o = silu(*g) * u);
    Ok(())
}

// ------------------------------------------------------------------------------------------------------------------------------
// Phase 5: dispatch by instruction set level, tiled parallel matmul

/// `quantize_row_q8_0` at the level of `isa`; the result is bit-identical to the scalar one for finite inputs.
pub fn quantize_row_q8_0_with(isa: Isa, x: &[f32], out: &mut [BlockQ8_0]) -> Result<(), &'static str> {
    if x.len() % Q8_BLOCK != 0 || out.len() != x.len() / Q8_BLOCK {
        return Err("quantize_row_q8_0: x must be a multiple of 32 and out must have x.len() / 32 blocks");
    }
    match isa.kind() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY (all arms): an `Isa` of a level exists only when the CPU has that level's features.
        IsaKind::Sse41 => Ok(unsafe { crate::simd::quantize_sse41(x, out) }),
        #[cfg(target_arch = "x86_64")]
        IsaKind::Avx2 | IsaKind::Avx512Vnni => Ok(unsafe { crate::simd::quantize_avx2(x, out) }),
        _ => quantize_row_q8_0(x, out),
    }
}

/// `vec_dot_q8_0` at the level of `isa`. The `i8` products are summed exactly; only the `f32` accumulation order differs from the scalar one.
pub fn vec_dot_q8_0_with(isa: Isa, x: &[BlockQ8_0], w: &[BlockQ8_0]) -> f32 {
    let n = x.len().min(w.len());
    #[cfg(target_arch = "x86_64")]
    if let Some(dot) = crate::simd::dot_fn(isa) {
        return dot(&x[..n], &w[..n]);
    }
    vec_dot_q8_0(&x[..n], &w[..n])
}

/// `matmul_q8_0` at the level of `isa`, with the work split over the threads of `exec`: tiles of output rows (`m <= 32`: all `m` rows
/// by a slice of the `n` weight rows) or cache-blocked `(row tile, column tile)` chunks (`m > 32`). Same shape rules as `matmul_q8_0`.
pub fn matmul_q8_0_with(exec: &Exec, x: &[BlockQ8_0], w: &[BlockQ8_0], k: usize, out: &mut [f32]) -> Result<(), &'static str> {
    let kb = k / Q8_BLOCK;
    if k == 0 || k % Q8_BLOCK != 0 || x.len() % kb != 0 || w.len() % kb != 0 {
        return Err("matmul_q8_0: k must be a positive multiple of 32 and x, w whole rows of k / 32 blocks");
    }
    let (m, n) = (x.len() / kb, w.len() / kb);
    if out.len() != m * n {
        return Err("matmul_q8_0: out must have m * n values");
    }
    if m == 0 || n == 0 {
        return Ok(());
    }
    #[cfg(target_arch = "x86_64")]
    let simd_dot = crate::simd::dot_fn(exec.isa);
    #[cfg(not(target_arch = "x86_64"))]
    let simd_dot: Option<fn(&[BlockQ8_0], &[BlockQ8_0]) -> f32> = None;
    #[cfg(target_arch = "x86_64")]
    let simd_dot4 = crate::simd::dot4_fn(exec.isa);
    #[cfg(not(target_arch = "x86_64"))]
    let simd_dot4: Option<fn(&[BlockQ8_0], &[BlockQ8_0]) -> [f32; 4]> = None;
    let dot = move |a: &[BlockQ8_0], b: &[BlockQ8_0]| simd_dot.map_or_else(|| vec_dot_q8_0(a, b), |f| f(a, b));
    // 4 weight rows at a time when the level has a 4-row kernel, else one by one
    let dot4 = move |a: &[BlockQ8_0], w4: &[BlockQ8_0]| -> [f32; 4] {
        simd_dot4.map_or_else(|| core::array::from_fn(|r| dot(a, &w4[r * a.len()..(r + 1) * a.len()])), |f| f(a, w4))
    };
    let (row_tile, col_tile) = if m <= 32 {
        (m, n.div_ceil(exec.par.threads().max(1) * 4).max(4))
    } else {
        (16, 32)
    };
    let (row_tiles, col_tiles) = (m.div_ceil(row_tile), n.div_ceil(col_tile));
    let shared = Shared::new(out);
    exec.par.run(row_tiles * col_tiles, &|task| {
        let (r0, c0) = ((task / col_tiles) * row_tile, (task % col_tiles) * col_tile);
        let c1 = (c0 + col_tile).min(n);
        let c4 = c0 + (c1 - c0) / 4 * 4;
        (r0..(r0 + row_tile).min(m)).for_each(|i| {
            let xr = &x[i * kb..(i + 1) * kb];
            (c0..c4).step_by(4).for_each(|j| {
                let d = dot4(xr, &w[j * kb..(j + 4) * kb]);
                // SAFETY: every `(i, j)` belongs to exactly one tile, so no two tasks write the same index.
                d.iter().enumerate().for_each(|(r, v)| unsafe { shared.write(i * n + j + r, *v) });
            });
            (c4..c1).for_each(|j| unsafe { shared.write(i * n + j, dot(xr, &w[j * kb..(j + 1) * kb])) });
        });
    });
    Ok(())
}

/// `rms_norm` at the level of `isa` (same `f32` operations, the sum of squares is accumulated in lanes).
pub fn rms_norm_with(isa: Isa, x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) -> Result<(), &'static str> {
    if x.is_empty() || weight.len() != x.len() || out.len() != x.len() {
        return Err("rms_norm: x, weight and out must have the same non-zero length");
    }
    match isa.kind() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY (all arms): see `quantize_row_q8_0_with`.
        IsaKind::Sse41 => Ok(unsafe { crate::simd::rms_norm_sse41(x, weight, eps, out) }),
        #[cfg(target_arch = "x86_64")]
        IsaKind::Avx2 | IsaKind::Avx512Vnni => Ok(unsafe { crate::simd::rms_norm_avx2(x, weight, eps, out) }),
        _ => rms_norm(x, weight, eps, out),
    }
}

/// `rms_norm_with` using the model's `eps = 1e-6`.
pub fn rms_norm_default_with(isa: Isa, x: &[f32], weight: &[f32], out: &mut [f32]) -> Result<(), &'static str> {
    rms_norm_with(isa, x, weight, RMS_EPS, out)
}

/// `swiglu` at the level of `isa` (vectorized `exp`, relative error about `1e-7`).
pub fn swiglu_with(isa: Isa, gate: &[f32], up: &[f32], out: &mut [f32]) -> Result<(), &'static str> {
    if gate.len() != up.len() || out.len() != gate.len() {
        return Err("swiglu: gate, up and out must have the same length");
    }
    match isa.kind() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY (all arms): see `quantize_row_q8_0_with`.
        IsaKind::Sse41 => Ok(unsafe { crate::simd::swiglu_sse41(gate, up, out) }),
        #[cfg(target_arch = "x86_64")]
        IsaKind::Avx2 | IsaKind::Avx512Vnni => Ok(unsafe { crate::simd::swiglu_avx2(gate, up, out) }),
        _ => swiglu(gate, up, out),
    }
}

/// `sum(a * b)` in `f32` at the level of `isa` (attention scores).
pub fn dot_f32_with(isa: Isa, a: &[f32], b: &[f32]) -> f32 {
    match isa.kind() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY (all arms): see `quantize_row_q8_0_with`.
        IsaKind::Sse41 => unsafe { crate::simd::dot_f32_sse41(a, b) },
        #[cfg(target_arch = "x86_64")]
        IsaKind::Avx2 | IsaKind::Avx512Vnni => unsafe { crate::simd::dot_f32_avx2(a, b) },
        _ => a.iter().zip(b).map(|(x, y)| x * y).sum(),
    }
}

/// `o += alpha * v` at the level of `isa` (attention values).
pub fn axpy_f32_with(isa: Isa, alpha: f32, v: &[f32], o: &mut [f32]) {
    match isa.kind() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY (all arms): see `quantize_row_q8_0_with`.
        IsaKind::Sse41 => unsafe { crate::simd::axpy_f32_sse41(alpha, v, o) },
        #[cfg(target_arch = "x86_64")]
        IsaKind::Avx2 | IsaKind::Avx512Vnni => unsafe { crate::simd::axpy_f32_avx2(alpha, v, o) },
        _ => o.iter_mut().zip(v).for_each(|(a, b)| *a += alpha * b),
    }
}

/// `s[i] = exp(s[i] - max)` in place, returns their sum (the softmax numerators of one block of keys).
pub fn exp_sub_sum_with(isa: Isa, s: &mut [f32], max: f32) -> f32 {
    match isa.kind() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY (all arms): see `quantize_row_q8_0_with`.
        IsaKind::Sse41 => unsafe { crate::simd::exp_sub_sum_sse41(s, max) },
        #[cfg(target_arch = "x86_64")]
        IsaKind::Avx2 | IsaKind::Avx512Vnni => unsafe { crate::simd::exp_sub_sum_avx2(s, max) },
        _ => {
            s.iter_mut().for_each(|v| *v = libm::expf(*v - max));
            s.iter().sum()
        }
    }
}

/// `out[j] = q . keys[j * stride ..][..q.len()]` for every `j < out.len()` (the scores of a block of keys; `keys` is strided because a head
/// is a slice of a K row).
pub fn dots_f32_with(isa: Isa, q: &[f32], keys: &[f32], stride: usize, out: &mut [f32]) -> Result<(), &'static str> {
    let need = out.len().saturating_sub(1) * stride + q.len();
    if out.is_empty() {
        return Ok(());
    }
    if q.is_empty() || keys.len() < need {
        return Err("dots_f32: q must not be empty and keys must hold (n - 1) * stride + q.len() values");
    }
    match isa.kind() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: see `quantize_row_q8_0_with`; lengths checked above, `q.len() % 8 == 0` by the guard.
        IsaKind::Avx2 | IsaKind::Avx512Vnni if q.len() % 8 == 0 => Ok(unsafe { crate::simd::dots_f32_avx2(q, keys, stride, out) }),
        _ => {
            out.iter_mut().enumerate().for_each(|(j, o)| *o = dot_f32_with(isa, q, &keys[j * stride..j * stride + q.len()]));
            Ok(())
        }
    }
}

/// `acc += sum_j p[j] * vals[j * stride ..][..acc.len()]` (the weighted sum of a block of values).
pub fn weighted_sum_f32_with(isa: Isa, p: &[f32], vals: &[f32], stride: usize, acc: &mut [f32]) -> Result<(), &'static str> {
    if p.is_empty() {
        return Ok(());
    }
    if acc.is_empty() || vals.len() < (p.len() - 1) * stride + acc.len() {
        return Err("weighted_sum_f32: acc must not be empty and vals must hold (n - 1) * stride + acc.len() values");
    }
    match isa.kind() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: see `quantize_row_q8_0_with`; lengths checked above, `acc.len() % 64 == 0` by the guard.
        IsaKind::Avx2 | IsaKind::Avx512Vnni if acc.len() % 64 == 0 => Ok(unsafe { crate::simd::weighted_sum_f32_avx2(p, vals, stride, acc) }),
        _ => {
            p.iter().enumerate().for_each(|(j, pj)| axpy_f32_with(isa, *pj, &vals[j * stride..j * stride + acc.len()], acc));
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec;
    use std::vec::Vec;

    fn ramp(n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|i| ((i * 37 % 101) as f32 - 50.0) * scale).collect()
    }

    #[test]
    fn quantize_row_round_trip_and_errors() {
        let x = ramp(96, 0.02);
        let mut blocks = vec![BlockQ8_0 { d: 0, qs: [0; 32] }; 3];
        quantize_row_q8_0(&x, &mut blocks).unwrap();
        let mut y = vec![0.0; 96];
        dequantize_row_q8_0(&blocks, &mut y).unwrap();
        x.iter().zip(&y).for_each(|(a, b)| assert!((a - b).abs() < 0.02 * 50.0 / 127.0));
        assert!(quantize_row_q8_0(&x[..95], &mut blocks).is_err());
        assert!(quantize_row_q8_0(&x, &mut blocks[..2]).is_err());
    }

    #[test]
    fn vec_dot_is_exact_for_small_integers() {
        // d = 1.0 (0x3c00): the dot is the plain integer dot product.
        let mk = |f: fn(usize) -> i8| BlockQ8_0 { d: 0x3c00, qs: core::array::from_fn(f) };
        let (x, w) = ([mk(|i| i as i8 - 16)], [mk(|i| (i % 5) as i8 - 2)]);
        let want: i32 = (0..32).map(|i| (i as i32 - 16) * ((i % 5) as i32 - 2)).sum();
        assert_eq!(vec_dot_q8_0(&x, &w), want as f32);
    }

    #[test]
    fn matmul_matches_f32_on_small_case() {
        let (m, n, k) = (3, 4, 64);
        let (xf, wf) = (ramp(m * k, 0.03), ramp(n * k, 0.01));
        let (mut xb, mut wb) = (vec![BlockQ8_0 { d: 0, qs: [0; 32] }; m * 2], vec![BlockQ8_0 { d: 0, qs: [0; 32] }; n * 2]);
        quantize_row_q8_0(&xf, &mut xb).unwrap();
        quantize_row_q8_0(&wf, &mut wb).unwrap();
        let mut out = vec![0.0; m * n];
        matmul_q8_0(&xb, &wb, k, &mut out).unwrap();
        (0..m).for_each(|i| {
            (0..n).for_each(|j| {
                let want: f32 = (0..k).map(|t| xf[i * k + t] * wf[j * k + t]).sum();
                assert!((out[i * n + j] - want).abs() < 0.02 * want.abs().max(1.0), "({i},{j}) {} vs {want}", out[i * n + j]);
            })
        });
        assert!(matmul_q8_0(&xb, &wb, k, &mut out[..5]).is_err());
    }

    #[test]
    fn matmul_f32_activations_is_closer_than_w8a8() {
        let (m, n, k) = (3, 4, 64);
        let (xf, wf) = (ramp(m * k, 0.03), ramp(n * k, 0.01));
        let mut wb = vec![BlockQ8_0 { d: 0, qs: [0; 32] }; n * 2];
        quantize_row_q8_0(&wf, &mut wb).unwrap();
        let mut wd = vec![0.0; n * k];
        dequantize_row_q8_0(&wb, &mut wd).unwrap();
        let mut out = vec![0.0; m * n];
        matmul_q8_0_f32(&xf, &wb, k, &mut out).unwrap();
        (0..m).for_each(|i| {
            (0..n).for_each(|j| {
                let want: f32 = (0..k).map(|t| xf[i * k + t] * wd[j * k + t]).sum();
                assert!((out[i * n + j] - want).abs() < 1e-3 * want.abs().max(1.0), "({i},{j})");
            })
        });
        assert!(matmul_q8_0_f32(&xf, &wb, k, &mut out[..5]).is_err());
    }

    #[test]
    fn rms_norm_known_values() {
        let mut out = [0.0f32; 4];
        rms_norm(&[3.0, 4.0, 0.0, 0.0], &[1.0, 2.0, 1.0, 1.0], 0.0, &mut out).unwrap();
        let rms = libm::sqrtf(25.0 / 4.0);
        assert!((out[0] - 3.0 / rms).abs() < 1e-6 && (out[1] - 8.0 / rms).abs() < 1e-6 && out[2] == 0.0);
        assert!(rms_norm(&[1.0], &[1.0, 1.0], 1e-6, &mut out).is_err());
    }

    #[test]
    fn rope_position_zero_is_identity_and_rotation_keeps_norm() {
        let (mut cos, mut sin) = ([0.0f32; 64], [0.0f32; 64]);
        let x0 = ramp(128, 0.1);
        let mut x = x0.clone();
        rope_table(0, &mut cos, &mut sin).unwrap();
        rope_apply(&mut x, &cos, &sin).unwrap();
        assert_eq!(x, x0);
        rope_table(1234, &mut cos, &mut sin).unwrap();
        rope_apply(&mut x, &cos, &sin).unwrap();
        let norm = |v: &[f32]| v.iter().map(|a| a * a).sum::<f32>();
        assert!((norm(&x) - norm(&x0)).abs() < 1e-3 * norm(&x0));
        // pair (0, 64) rotates by angle pos * theta^0 = pos
        let angle = 1234.0f32;
        assert!((x[0] - (x0[0] * libm::cosf(angle) - x0[64] * libm::sinf(angle))).abs() < 1e-4);
    }

    #[test]
    fn causal_softmax_masks_the_future() {
        let mut s = [1.0f32, 2.0, 3.0, 100.0, 100.0];
        causal_softmax(&mut s, 2).unwrap();
        assert_eq!(&s[3..], &[0.0, 0.0]);
        assert!((s[..3].iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(s[2] > s[1] && s[1] > s[0]);
        assert!(causal_softmax(&mut s, 5).is_err());
        let mut big = [1000.0f32, 1000.0];
        causal_softmax(&mut big, 1).unwrap();
        assert!((big[0] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn swiglu_known_values() {
        let mut out = [0.0f32; 3];
        swiglu(&[0.0, 1.0, -1.0], &[5.0, 2.0, 2.0], &mut out).unwrap();
        assert_eq!(out[0], 0.0);
        assert!((out[1] - 2.0 / (1.0 + libm::expf(-1.0))).abs() < 1e-6);
        assert!((out[2] - -2.0 / (1.0 + libm::expf(1.0))).abs() < 1e-6);
    }
}
