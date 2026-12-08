//! The `Q8_0` block (32 weights share one `f16` scale) and the f16 conversions it needs. Pure functions, no allocation.
//!
//! `d = max(|w|) / 127`, `q_i = round(w_i / d)`; the scale stored in the block is `d` rounded to `f16`.

use crate::Q8_BLOCK;

/// Bytes of one block on disk: `u16` scale + 32 `i8`.
pub const BLOCK_BYTES: usize = 34;

/// `{ d: f16 bits, qs: [i8; 32] }`, packed (34 bytes), so a byte slice of the model file can be cast to blocks.
#[repr(C, packed)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockQ8_0 {
    pub d: u16,
    pub qs: [i8; Q8_BLOCK],
}

/// `f32` to `f16` bits, round to nearest even; overflow gives infinity, NaN stays NaN.
pub fn f32_to_f16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let q = m >> shift;
        let rem = m & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        let r = if rem > half || (rem == half && q & 1 == 1) { q + 1 } else { q };
        return sign | r as u16;
    }
    let q = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1fff;
    let r = if rem > 0x1000 || (rem == 0x1000 && q & 1 == 1) { q + 1 } else { q };
    sign | r as u16
}

/// `f16` bits to `f32` (exact).
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let s = ((h & 0x8000) as u32) << 16;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = match (e, m) {
        (0, 0) => s,
        (0, _) => {
            let lz = m.leading_zeros() - 22;
            s | ((127 - 15 - lz) << 23) | (((m << (lz + 1)) & 0x3ff) << 13)
        }
        (0x1f, _) => s | 0x7f80_0000 | (m << 13),
        _ => s | ((e + 112) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

/// Rounds to the nearest integer, halves away from zero (`f32::round` is not in `core`). Exact: the fraction `x - trunc(x)` has no rounding error.
fn round_half_away(x: f32) -> i32 {
    let t = x as i32;
    let frac = x - t as f32;
    if frac >= 0.5 {
        t + 1
    } else if frac <= -0.5 {
        t - 1
    } else {
        t
    }
}

/// Quantizes 32 values into one block. An all-zero block has scale 0.
pub fn quantize_block(x: &[f32; Q8_BLOCK]) -> BlockQ8_0 {
    let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let d = amax / 127.0;
    let inv = if d == 0.0 { 0.0 } else { 1.0 / d };
    let mut qs = [0i8; Q8_BLOCK];
    qs.iter_mut().zip(x.iter()).for_each(|(q, v)| *q = round_half_away(v * inv) as i8);
    BlockQ8_0 { d: f32_to_f16_bits(d), qs }
}

/// Dequantizes one block into `out`.
pub fn dequantize_block(b: &BlockQ8_0, out: &mut [f32; Q8_BLOCK]) {
    let d = f16_bits_to_f32(b.d);
    let qs = b.qs;
    out.iter_mut().zip(qs.iter()).for_each(|(o, q)| *o = *q as f32 * d);
}

/// Views model-file bytes as blocks, zero copy. `BlockQ8_0` is packed (alignment 1), so any byte slice whose length is a multiple of 34 is valid.
pub fn blocks_from_bytes(bytes: &[u8]) -> Result<&[BlockQ8_0], &'static str> {
    if bytes.len() % BLOCK_BYTES != 0 {
        return Err("q8: byte length is not a multiple of 34");
    }
    // SAFETY: `BlockQ8_0` is `repr(C, packed)` with size 34 and alignment 1, every bit pattern is valid, and the length is a whole number of blocks.
    Ok(unsafe { core::slice::from_raw_parts(bytes.as_ptr() as *const BlockQ8_0, bytes.len() / BLOCK_BYTES) })
}

/// Views little-endian `f32` payload bytes as `f32`, zero copy; fails when the bytes are not 4-byte aligned (payloads of the model file are 64-byte aligned).
pub fn f32_from_bytes(bytes: &[u8]) -> Result<&[f32], &'static str> {
    if bytes.len() % 4 != 0 || bytes.as_ptr() as usize % 4 != 0 {
        return Err("f32: bytes are not 4-byte aligned or not a multiple of 4");
    }
    if cfg!(target_endian = "big") {
        return Err("f32: zero-copy view needs a little-endian target");
    }
    // SAFETY: alignment and length checked above, every bit pattern is a valid f32.
    Ok(unsafe { core::slice::from_raw_parts(bytes.as_ptr() as *const f32, bytes.len() / 4) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_is_34_bytes() {
        assert_eq!(core::mem::size_of::<BlockQ8_0>(), BLOCK_BYTES);
        assert_eq!(core::mem::align_of::<BlockQ8_0>(), 1);
    }

    #[test]
    fn f16_known_values() {
        [
            (0.0f32, 0x0000u16),
            (1.0, 0x3c00),
            (-2.0, 0xc000),
            (65504.0, 0x7bff),
            (65520.0, 0x7c00),
            (f32::INFINITY, 0x7c00),
            (5.960_464_5e-8, 0x0001),
            (6.103_515_6e-5, 0x0400),
            (1.0 + 1.0 / 2048.0, 0x3c00),
            (1.0 + 3.0 / 2048.0, 0x3c02),
            (2.0e-8, 0x0000),
        ]
        .iter()
        .for_each(|(x, h)| assert_eq!(f32_to_f16_bits(*x), *h, "x = {x}"));
    }

    #[test]
    fn f16_round_trip_all_patterns() {
        (0..=u16::MAX)
            .filter(|h| (h >> 10) & 0x1f != 0x1f)
            .for_each(|h| assert_eq!(f32_to_f16_bits(f16_bits_to_f32(h)), h, "h = {h:#06x}"));
    }

    #[test]
    fn quantize_dequantize_error_is_bounded() {
        let x: [f32; Q8_BLOCK] = core::array::from_fn(|i| ((i as f32) - 15.5) * 0.037);
        let b = quantize_block(&x);
        let mut y = [0.0f32; Q8_BLOCK];
        dequantize_block(&b, &mut y);
        let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        x.iter().zip(y.iter()).for_each(|(a, c)| assert!((a - c).abs() <= amax / 127.0 * 0.51 + 1e-6));
        let qs = b.qs;
        assert!(qs.iter().any(|q| q.unsigned_abs() == 127));
    }

    #[test]
    fn rounding_is_half_away_from_zero() {
        [(0.5f32, 1), (-0.5, -1), (1.5, 2), (2.5, 3), (0.499_999_97, 0), (-126.6, -127), (127.0, 127)]
            .iter()
            .for_each(|(x, r)| assert_eq!(round_half_away(*x), *r, "x = {x}"));
    }

    #[test]
    fn zero_block_has_zero_scale() {
        let b = quantize_block(&[0.0; Q8_BLOCK]);
        let (d, qs) = (b.d, b.qs);
        assert_eq!(d, 0);
        assert!(qs.iter().all(|q| *q == 0));
    }
}
