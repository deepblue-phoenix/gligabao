//! x86-64 SIMD kernels (phase 5): SSE4.1 (128-bit), AVX2 + FMA + F16C (256-bit), AVX-512 VNNI (`vpdpbusd` on 256-bit vectors).
//!
//! Every function here is `unsafe` with `#[target_feature]`: it may only run when the CPU has the features. The safe callers in
//! `kernels.rs` get an `Isa`, whose constructor checked exactly that. The scalar kernels are the reference; `proptest` tests at the
//! bottom compare each level with them.
//!
//! Int8 dot trick (`pmaddubsw` wants unsigned x signed): `|x|` as the unsigned operand and `sign(w, x)` as the signed one give `x * w`.
//! `Q8_0` values are in `-127..=127` (the quantizer never writes `-128`), so `sign` never wraps and the 16-bit pair sums of `pmaddubsw`
//! (at most `2 * 127 * 127`) never saturate.

#![allow(clippy::missing_safety_doc)]

use core::arch::x86_64::*;

use crate::q8::{f16_bits_to_f32, f32_to_f16_bits, BlockQ8_0};
use crate::Q8_BLOCK;

/// Safe function pointer type of the block dot products.
pub type DotFn = fn(&[BlockQ8_0], &[BlockQ8_0]) -> f32;

// ------------------------------------------------------------------------------------------------------------------------------
// horizontal helpers

#[inline]
#[target_feature(enable = "sse2")]
unsafe fn hsum128(v: __m128) -> f32 {
    let s = _mm_add_ps(v, _mm_movehl_ps(v, v));
    _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)))
}

#[inline]
#[target_feature(enable = "avx")]
unsafe fn hsum256(v: __m256) -> f32 {
    hsum128(_mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)))
}

#[inline]
#[target_feature(enable = "avx")]
unsafe fn hmax256(v: __m256) -> f32 {
    let m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    _mm_cvtss_f32(_mm_max_ss(m, _mm_shuffle_ps(m, m, 1)))
}

#[inline]
#[target_feature(enable = "sse2")]
unsafe fn hmax128(v: __m128) -> f32 {
    let m = _mm_max_ps(v, _mm_movehl_ps(v, v));
    _mm_cvtss_f32(_mm_max_ss(m, _mm_shuffle_ps(m, m, 1)))
}

// ------------------------------------------------------------------------------------------------------------------------------
// vec_dot_q8_0

#[inline]
#[target_feature(enable = "avx")]
unsafe fn load256(b: &BlockQ8_0) -> __m256i {
    _mm256_loadu_si256(core::ptr::addr_of!(b.qs) as *const __m256i)
}

/// `f16(a) * f16(b)` broadcast to all 8 lanes (the same `f32` product as the scalar kernel).
#[inline]
#[target_feature(enable = "avx2,f16c")]
unsafe fn scale256(a: u16, b: u16) -> __m256 {
    let (fa, fb) = (_mm_cvtph_ps(_mm_cvtsi32_si128(a as i32)), _mm_cvtph_ps(_mm_cvtsi32_si128(b as i32)));
    _mm256_broadcastss_ps(_mm_mul_ss(fa, fb))
}

#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_avx2(x: &[BlockQ8_0], w: &[BlockQ8_0]) -> f32 {
    let ones = _mm256_set1_epi16(1);
    let acc = x.iter().zip(w).fold(_mm256_setzero_ps(), |acc, (bx, bw)| {
        let (qx, qw) = (load256(bx), load256(bw));
        let prod = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(qx, qx), _mm256_sign_epi8(qw, qx)), ones);
        _mm256_fmadd_ps(_mm256_cvtepi32_ps(prod), scale256(bx.d, bw.d), acc)
    });
    hsum256(acc)
}

#[target_feature(enable = "avx2,fma,f16c,avx512vnni,avx512vl")]
pub unsafe fn dot_vnni(x: &[BlockQ8_0], w: &[BlockQ8_0]) -> f32 {
    let acc = x.iter().zip(w).fold(_mm256_setzero_ps(), |acc, (bx, bw)| {
        let (qx, qw) = (load256(bx), load256(bw));
        let prod = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_sign_epi8(qx, qx), _mm256_sign_epi8(qw, qx));
        _mm256_fmadd_ps(_mm256_cvtepi32_ps(prod), scale256(bx.d, bw.d), acc)
    });
    hsum256(acc)
}

#[target_feature(enable = "ssse3,sse4.1")]
pub unsafe fn dot_sse41(x: &[BlockQ8_0], w: &[BlockQ8_0]) -> f32 {
    let ones = _mm_set1_epi16(1);
    let half = |px: *const u8, pw: *const u8| {
        let (qx, qw) = (_mm_loadu_si128(px as *const __m128i), _mm_loadu_si128(pw as *const __m128i));
        _mm_madd_epi16(_mm_maddubs_epi16(_mm_sign_epi8(qx, qx), _mm_sign_epi8(qw, qx)), ones)
    };
    let acc = x.iter().zip(w).fold(_mm_setzero_ps(), |acc, (bx, bw)| {
        let (px, pw) = (core::ptr::addr_of!(bx.qs) as *const u8, core::ptr::addr_of!(bw.qs) as *const u8);
        let isum = _mm_add_epi32(half(px, pw), half(px.add(16), pw.add(16)));
        let scale = _mm_set1_ps(f16_bits_to_f32(bx.d) * f16_bits_to_f32(bw.d));
        _mm_add_ps(acc, _mm_mul_ps(_mm_cvtepi32_ps(isum), scale))
    });
    hsum128(acc)
}

// Safe wrappers, only handed out for a level whose `Isa` exists (see `dot_fn`).
fn dot_avx2_safe(x: &[BlockQ8_0], w: &[BlockQ8_0]) -> f32 {
    // SAFETY: only reachable through `dot_fn(Isa)`, and an `Isa` of that level exists only when the CPU has the features.
    unsafe { dot_avx2(x, w) }
}
fn dot_vnni_safe(x: &[BlockQ8_0], w: &[BlockQ8_0]) -> f32 {
    // SAFETY: as above.
    unsafe { dot_vnni(x, w) }
}
fn dot_sse41_safe(x: &[BlockQ8_0], w: &[BlockQ8_0]) -> f32 {
    // SAFETY: as above.
    unsafe { dot_sse41(x, w) }
}

/// The dot product kernel of a level (`None` for `Scalar`).
pub fn dot_fn(isa: crate::isa::Isa) -> Option<DotFn> {
    use crate::isa::IsaKind::*;
    match isa.kind() {
        Scalar => None,
        Sse41 => Some(dot_sse41_safe),
        Avx2 => Some(dot_avx2_safe),
        Avx512Vnni => Some(dot_vnni_safe),
    }
}

// ------------------------------------------------------------------------------------------------------------------------------
// 4 weight rows against one activation row (the matmul micro-kernel): the activation block, its `|x|` and its scale are prepared once
// per block and used by 4 independent accumulators.

/// Safe function pointer type of the 4-row dot products: `x` is one row, `w4` four consecutive weight rows of `x.len()` blocks each.
pub type Dot4Fn = fn(&[BlockQ8_0], &[BlockQ8_0]) -> [f32; 4];

#[inline(always)]
unsafe fn dot4_generic<const VNNI: bool>(x: &[BlockQ8_0], w4: &[BlockQ8_0]) -> [f32; 4] {
    let kb = x.len();
    assert!(w4.len() >= 4 * kb, "dot4: w4 must hold 4 rows of x.len() blocks");
    let ones = _mm256_set1_epi16(1);
    let z = _mm256_setzero_ps();
    let acc = x.iter().enumerate().fold([z; 4], |acc, (b, bx)| {
        let qx = load256(bx);
        let ax = _mm256_sign_epi8(qx, qx);
        let sx = _mm_cvtph_ps(_mm_cvtsi32_si128(bx.d as i32));
        core::array::from_fn(|r| {
            let bw = &w4[r * kb + b];
            let sy = _mm256_sign_epi8(load256(bw), qx);
            let prod = if VNNI {
                _mm256_dpbusd_epi32(_mm256_setzero_si256(), ax, sy)
            } else {
                _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), ones)
            };
            let scale = _mm256_broadcastss_ps(_mm_mul_ss(sx, _mm_cvtph_ps(_mm_cvtsi32_si128(bw.d as i32))));
            _mm256_fmadd_ps(_mm256_cvtepi32_ps(prod), scale, acc[r])
        })
    });
    acc.map(|a| hsum256(a))
}

#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot4_avx2(x: &[BlockQ8_0], w4: &[BlockQ8_0]) -> [f32; 4] {
    dot4_generic::<false>(x, w4)
}

#[target_feature(enable = "avx2,fma,f16c,avx512vnni,avx512vl")]
pub unsafe fn dot4_vnni(x: &[BlockQ8_0], w4: &[BlockQ8_0]) -> [f32; 4] {
    dot4_generic::<true>(x, w4)
}

fn dot4_avx2_safe(x: &[BlockQ8_0], w4: &[BlockQ8_0]) -> [f32; 4] {
    // SAFETY: only reachable through `dot4_fn(Isa)`, see `dot_fn`.
    unsafe { dot4_avx2(x, w4) }
}
fn dot4_vnni_safe(x: &[BlockQ8_0], w4: &[BlockQ8_0]) -> [f32; 4] {
    // SAFETY: as above.
    unsafe { dot4_vnni(x, w4) }
}

/// The 4-row dot product kernel of a level (`None` below AVX2: those levels use 4 single dots).
pub fn dot4_fn(isa: crate::isa::Isa) -> Option<Dot4Fn> {
    use crate::isa::IsaKind::*;
    match isa.kind() {
        Scalar | Sse41 => None,
        Avx2 => Some(dot4_avx2_safe),
        Avx512Vnni => Some(dot4_vnni_safe),
    }
}

// ------------------------------------------------------------------------------------------------------------------------------
// quantize_row_q8_0 (same result as the scalar `quantize_block`: round half away from zero, scale `amax / 127`, `inv = 1 / d`)

/// `round half away from zero` of 8 floats, exact like the scalar helper: truncate, then add the sign when the fraction is >= 0.5.
#[inline]
#[target_feature(enable = "avx")]
unsafe fn round_away256(t: __m256) -> __m256 {
    let sign = _mm256_set1_ps(-0.0);
    let r = _mm256_round_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(t);
    let frac = _mm256_andnot_ps(sign, _mm256_sub_ps(t, r));
    let step = _mm256_or_ps(_mm256_and_ps(t, sign), _mm256_set1_ps(1.0));
    _mm256_add_ps(r, _mm256_and_ps(_mm256_cmp_ps::<_CMP_GE_OQ>(frac, _mm256_set1_ps(0.5)), step))
}

#[inline]
#[target_feature(enable = "sse4.1")]
unsafe fn round_away128(t: __m128) -> __m128 {
    let sign = _mm_set1_ps(-0.0);
    let r = _mm_round_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(t);
    let frac = _mm_andnot_ps(sign, _mm_sub_ps(t, r));
    let step = _mm_or_ps(_mm_and_ps(t, sign), _mm_set1_ps(1.0));
    _mm_add_ps(r, _mm_and_ps(_mm_cmpge_ps(frac, _mm_set1_ps(0.5)), step))
}

/// Quantizes whole 32-value blocks (the caller checked the lengths). Not for NaN / infinite inputs.
#[target_feature(enable = "avx2")]
pub unsafe fn quantize_avx2(x: &[f32], out: &mut [BlockQ8_0]) {
    let abs_mask = _mm256_set1_ps(-0.0);
    let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    x.chunks_exact(Q8_BLOCK).zip(out.iter_mut()).for_each(|(c, o)| {
        let p = c.as_ptr();
        let v = [_mm256_loadu_ps(p), _mm256_loadu_ps(p.add(8)), _mm256_loadu_ps(p.add(16)), _mm256_loadu_ps(p.add(24))];
        let m = _mm256_max_ps(
            _mm256_max_ps(_mm256_andnot_ps(abs_mask, v[0]), _mm256_andnot_ps(abs_mask, v[1])),
            _mm256_max_ps(_mm256_andnot_ps(abs_mask, v[2]), _mm256_andnot_ps(abs_mask, v[3])),
        );
        let d = hmax256(m) / 127.0;
        let inv = _mm256_set1_ps(if d == 0.0 { 0.0 } else { 1.0 / d });
        let q = v.map(|a| _mm256_cvttps_epi32(round_away256(_mm256_mul_ps(a, inv))));
        let packed = _mm256_packs_epi16(_mm256_packs_epi32(q[0], q[1]), _mm256_packs_epi32(q[2], q[3]));
        let mut qs = [0i8; Q8_BLOCK];
        _mm256_storeu_si256(qs.as_mut_ptr() as *mut __m256i, _mm256_permutevar8x32_epi32(packed, order));
        *o = BlockQ8_0 { d: f32_to_f16_bits(d), qs };
    });
}

#[target_feature(enable = "sse4.1")]
pub unsafe fn quantize_sse41(x: &[f32], out: &mut [BlockQ8_0]) {
    let abs_mask = _mm_set1_ps(-0.0);
    x.chunks_exact(Q8_BLOCK).zip(out.iter_mut()).for_each(|(c, o)| {
        let p = c.as_ptr();
        let v: [__m128; 8] = core::array::from_fn(|i| _mm_loadu_ps(p.add(4 * i)));
        let m = v.iter().fold(_mm_setzero_ps(), |m, a| _mm_max_ps(m, _mm_andnot_ps(abs_mask, *a)));
        let d = hmax128(m) / 127.0;
        let inv = _mm_set1_ps(if d == 0.0 { 0.0 } else { 1.0 / d });
        let q = v.map(|a| _mm_cvttps_epi32(round_away128(_mm_mul_ps(a, inv))));
        let mut qs = [0i8; Q8_BLOCK];
        (0..2).for_each(|h| {
            let lo = _mm_packs_epi32(q[4 * h], q[4 * h + 1]);
            let hi = _mm_packs_epi32(q[4 * h + 2], q[4 * h + 3]);
            _mm_storeu_si128(qs.as_mut_ptr().add(16 * h) as *mut __m128i, _mm_packs_epi16(lo, hi));
        });
        *o = BlockQ8_0 { d: f32_to_f16_bits(d), qs };
    });
}

// ------------------------------------------------------------------------------------------------------------------------------
// exp / silu

const LOG2E: f32 = 1.442_695;
const LN2_HI: f32 = 0.693_359_4;
const LN2_LO: f32 = -2.121_944_4e-4;
/// Cephes `expf` coefficients (relative error about 1 ulp on the clamped range).
const EXP_POLY: [f32; 6] = [1.987_569_1e-4, 1.398_199_9e-3, 8.333_452e-3, 4.166_579_6e-2, 1.666_666_5e-1, 5.000_000_1e-1];
const EXP_HI: f32 = 88.376_26;
const EXP_LO: f32 = -87.336_54;

/// `e^x` of 8 floats; `x` is clamped to `[-87.3, 88.4]` (so very negative inputs give about `1e-38` instead of 0, and `+inf` stays finite).
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp256(x: __m256) -> __m256 {
    let x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(EXP_LO)), _mm256_set1_ps(EXP_HI));
    let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(x, _mm256_set1_ps(LOG2E)));
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(LN2_LO), _mm256_fnmadd_ps(n, _mm256_set1_ps(LN2_HI), x));
    let poly = EXP_POLY[1..].iter().fold(_mm256_set1_ps(EXP_POLY[0]), |y, c| _mm256_fmadd_ps(y, r, _mm256_set1_ps(*c)));
    let y = _mm256_fmadd_ps(_mm256_mul_ps(poly, r), r, _mm256_add_ps(r, _mm256_set1_ps(1.0)));
    let pow2 = _mm256_slli_epi32::<23>(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)));
    _mm256_mul_ps(y, _mm256_castsi256_ps(pow2))
}

#[inline]
#[target_feature(enable = "sse4.1")]
unsafe fn exp128(x: __m128) -> __m128 {
    let x = _mm_min_ps(_mm_max_ps(x, _mm_set1_ps(EXP_LO)), _mm_set1_ps(EXP_HI));
    let n = _mm_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm_mul_ps(x, _mm_set1_ps(LOG2E)));
    let r = _mm_sub_ps(_mm_sub_ps(x, _mm_mul_ps(n, _mm_set1_ps(LN2_HI))), _mm_mul_ps(n, _mm_set1_ps(LN2_LO)));
    let poly = EXP_POLY[1..].iter().fold(_mm_set1_ps(EXP_POLY[0]), |y, c| _mm_add_ps(_mm_mul_ps(y, r), _mm_set1_ps(*c)));
    let y = _mm_add_ps(_mm_mul_ps(_mm_mul_ps(poly, r), r), _mm_add_ps(r, _mm_set1_ps(1.0)));
    let pow2 = _mm_slli_epi32::<23>(_mm_add_epi32(_mm_cvtps_epi32(n), _mm_set1_epi32(127)));
    _mm_mul_ps(y, _mm_castsi128_ps(pow2))
}

/// `out = silu(gate) * up`, any length.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn swiglu_avx2(gate: &[f32], up: &[f32], out: &mut [f32]) {
    let n8 = gate.len() / 8 * 8;
    (0..n8).step_by(8).for_each(|i| {
        let g = _mm256_loadu_ps(gate.as_ptr().add(i));
        let e = exp256(_mm256_sub_ps(_mm256_setzero_ps(), g));
        let silu = _mm256_div_ps(g, _mm256_add_ps(_mm256_set1_ps(1.0), e));
        _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_mul_ps(silu, _mm256_loadu_ps(up.as_ptr().add(i))));
    });
    (n8..gate.len()).for_each(|i| out[i] = crate::kernels::silu(gate[i]) * up[i]);
}

#[target_feature(enable = "sse4.1")]
pub unsafe fn swiglu_sse41(gate: &[f32], up: &[f32], out: &mut [f32]) {
    let n4 = gate.len() / 4 * 4;
    (0..n4).step_by(4).for_each(|i| {
        let g = _mm_loadu_ps(gate.as_ptr().add(i));
        let e = exp128(_mm_sub_ps(_mm_setzero_ps(), g));
        let silu = _mm_div_ps(g, _mm_add_ps(_mm_set1_ps(1.0), e));
        _mm_storeu_ps(out.as_mut_ptr().add(i), _mm_mul_ps(silu, _mm_loadu_ps(up.as_ptr().add(i))));
    });
    (n4..gate.len()).for_each(|i| out[i] = crate::kernels::silu(gate[i]) * up[i]);
}

// ------------------------------------------------------------------------------------------------------------------------------
// rms_norm

/// `out = x / sqrt(mean(x^2) + eps) * weight`; the sum of squares is accumulated in 8 lanes.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn rms_norm_avx2(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let n8 = x.len() / 8 * 8;
    let sq = (0..n8).step_by(8).fold(_mm256_setzero_ps(), |acc, i| {
        let v = _mm256_loadu_ps(x.as_ptr().add(i));
        _mm256_fmadd_ps(v, v, acc)
    });
    let sum = hsum256(sq) + x[n8..].iter().map(|v| v * v).sum::<f32>();
    let scale = 1.0 / libm::sqrtf(sum / x.len() as f32 + eps);
    let vs = _mm256_set1_ps(scale);
    (0..n8).step_by(8).for_each(|i| {
        let v = _mm256_mul_ps(_mm256_loadu_ps(x.as_ptr().add(i)), vs);
        _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_mul_ps(v, _mm256_loadu_ps(weight.as_ptr().add(i))));
    });
    (n8..x.len()).for_each(|i| out[i] = x[i] * scale * weight[i]);
}

#[target_feature(enable = "sse4.1")]
pub unsafe fn rms_norm_sse41(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let n4 = x.len() / 4 * 4;
    let sq = (0..n4).step_by(4).fold(_mm_setzero_ps(), |acc, i| {
        let v = _mm_loadu_ps(x.as_ptr().add(i));
        _mm_add_ps(acc, _mm_mul_ps(v, v))
    });
    let sum = hsum128(sq) + x[n4..].iter().map(|v| v * v).sum::<f32>();
    let scale = 1.0 / libm::sqrtf(sum / x.len() as f32 + eps);
    let vs = _mm_set1_ps(scale);
    (0..n4).step_by(4).for_each(|i| {
        let v = _mm_mul_ps(_mm_loadu_ps(x.as_ptr().add(i)), vs);
        _mm_storeu_ps(out.as_mut_ptr().add(i), _mm_mul_ps(v, _mm_loadu_ps(weight.as_ptr().add(i))));
    });
    (n4..x.len()).for_each(|i| out[i] = x[i] * scale * weight[i]);
}

// ------------------------------------------------------------------------------------------------------------------------------
// f32 primitives of the online-softmax attention

#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let n8 = n / 8 * 8;
    let acc = (0..n8).step_by(8).fold(_mm256_setzero_ps(), |acc, i| {
        _mm256_fmadd_ps(_mm256_loadu_ps(a.as_ptr().add(i)), _mm256_loadu_ps(b.as_ptr().add(i)), acc)
    });
    hsum256(acc) + (n8..n).map(|i| a[i] * b[i]).sum::<f32>()
}

#[target_feature(enable = "sse4.1")]
pub unsafe fn dot_f32_sse41(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let n4 = n / 4 * 4;
    let acc = (0..n4).step_by(4).fold(_mm_setzero_ps(), |acc, i| {
        _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(a.as_ptr().add(i)), _mm_loadu_ps(b.as_ptr().add(i))))
    });
    hsum128(acc) + (n4..n).map(|i| a[i] * b[i]).sum::<f32>()
}

/// `o += alpha * v`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn axpy_f32_avx2(alpha: f32, v: &[f32], o: &mut [f32]) {
    let n = v.len().min(o.len());
    let n8 = n / 8 * 8;
    let va = _mm256_set1_ps(alpha);
    (0..n8).step_by(8).for_each(|i| {
        let r = _mm256_fmadd_ps(va, _mm256_loadu_ps(v.as_ptr().add(i)), _mm256_loadu_ps(o.as_ptr().add(i)));
        _mm256_storeu_ps(o.as_mut_ptr().add(i), r);
    });
    (n8..n).for_each(|i| o[i] += alpha * v[i]);
}

#[target_feature(enable = "sse4.1")]
pub unsafe fn axpy_f32_sse41(alpha: f32, v: &[f32], o: &mut [f32]) {
    let n = v.len().min(o.len());
    let n4 = n / 4 * 4;
    let va = _mm_set1_ps(alpha);
    (0..n4).step_by(4).for_each(|i| {
        let r = _mm_add_ps(_mm_loadu_ps(o.as_ptr().add(i)), _mm_mul_ps(va, _mm_loadu_ps(v.as_ptr().add(i))));
        _mm_storeu_ps(o.as_mut_ptr().add(i), r);
    });
    (n4..n).for_each(|i| o[i] += alpha * v[i]);
}

/// `s = exp(s - max)` in place, returns the sum of the results.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn exp_sub_sum_avx2(s: &mut [f32], max: f32) -> f32 {
    let n8 = s.len() / 8 * 8;
    let vm = _mm256_set1_ps(max);
    let acc = (0..n8).step_by(8).fold(_mm256_setzero_ps(), |acc, i| {
        let e = exp256(_mm256_sub_ps(_mm256_loadu_ps(s.as_ptr().add(i)), vm));
        _mm256_storeu_ps(s.as_mut_ptr().add(i), e);
        _mm256_add_ps(acc, e)
    });
    let tail = (n8..s.len()).map(|i| {
        s[i] = libm::expf(s[i] - max);
        s[i]
    });
    hsum256(acc) + tail.sum::<f32>()
}

#[target_feature(enable = "sse4.1")]
pub unsafe fn exp_sub_sum_sse41(s: &mut [f32], max: f32) -> f32 {
    let n4 = s.len() / 4 * 4;
    let vm = _mm_set1_ps(max);
    let acc = (0..n4).step_by(4).fold(_mm_setzero_ps(), |acc, i| {
        let e = exp128(_mm_sub_ps(_mm_loadu_ps(s.as_ptr().add(i)), vm));
        _mm_storeu_ps(s.as_mut_ptr().add(i), e);
        _mm_add_ps(acc, e)
    });
    let tail = (n4..s.len()).map(|i| {
        s[i] = libm::expf(s[i] - max);
        s[i]
    });
    hsum128(acc) + tail.sum::<f32>()
}

// ------------------------------------------------------------------------------------------------------------------------------
// multi-key primitives of the tiled attention (the caller checked all lengths)

/// `out[j] = q . keys[j * stride ..][..q.len()]` for `j < out.len()`: four keys at a time, sharing the loads of `q` and with one combined
/// horizontal reduction for the four sums. `q.len()` must be a multiple of 8.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dots_f32_avx2(q: &[f32], keys: &[f32], stride: usize, out: &mut [f32]) {
    let (d, n) = (q.len(), out.len());
    let key = |j: usize| keys.as_ptr().add(j * stride);
    let n4 = n / 4 * 4;
    (0..n4).step_by(4).for_each(|j| {
        let (k0, k1, k2, k3) = (key(j), key(j + 1), key(j + 2), key(j + 3));
        let z = _mm256_setzero_ps();
        let (a0, a1, a2, a3) = (0..d).step_by(8).fold((z, z, z, z), |(a0, a1, a2, a3), i| {
            let qv = _mm256_loadu_ps(q.as_ptr().add(i));
            (
                _mm256_fmadd_ps(qv, _mm256_loadu_ps(k0.add(i)), a0),
                _mm256_fmadd_ps(qv, _mm256_loadu_ps(k1.add(i)), a1),
                _mm256_fmadd_ps(qv, _mm256_loadu_ps(k2.add(i)), a2),
                _mm256_fmadd_ps(qv, _mm256_loadu_ps(k3.add(i)), a3),
            )
        });
        let t = _mm256_hadd_ps(_mm256_hadd_ps(a0, a1), _mm256_hadd_ps(a2, a3));
        _mm_storeu_ps(out.as_mut_ptr().add(j), _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t, 1)));
    });
    (n4..n).for_each(|j| out[j] = dot_f32_avx2(q, core::slice::from_raw_parts(key(j), d)));
}

/// `acc += sum_j p[j] * vals[j * stride ..][..acc.len()]`, with the accumulator kept in 8 registers (64 floats) per pass over the keys.
/// `acc.len()` must be a multiple of 64.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn weighted_sum_f32_avx2(p: &[f32], vals: &[f32], stride: usize, acc: &mut [f32]) {
    (0..acc.len()).step_by(64).for_each(|c| {
        let ap = acc.as_mut_ptr().add(c);
        let init: [__m256; 8] = core::array::from_fn(|i| _mm256_loadu_ps(ap.add(8 * i)));
        let sum = p.iter().enumerate().fold(init, |r, (j, pj)| {
            let (vp, w) = (vals.as_ptr().add(j * stride + c), _mm256_set1_ps(*pj));
            core::array::from_fn(|i| _mm256_fmadd_ps(w, _mm256_loadu_ps(vp.add(8 * i)), r[i]))
        });
        sum.iter().enumerate().for_each(|(i, r)| _mm256_storeu_ps(ap.add(8 * i), *r));
    });
}
