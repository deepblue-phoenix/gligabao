//! Small helpers to carve one work buffer into slices.

/// Takes the first `len` floats off `buf`.
pub fn take<'a>(buf: &mut &'a mut [f32], len: usize) -> &'a mut [f32] {
    let (head, tail) = core::mem::take(buf).split_at_mut(len);
    *buf = tail;
    head
}

/// The slots (of `hn` floats) of `h` before and after slot `out`, and the slot `out` itself: `h` borrowed once mutably, once for the rest.
pub fn split_slot(h: &mut [f32], hn: usize, out: usize) -> (&[f32], &mut [f32], &[f32]) {
    let (lo, rest) = h.split_at_mut(out * hn);
    let (o, hi) = rest.split_at_mut(hn);
    (lo, o, hi)
}

/// Slot `s` (not `out`) out of the two sides given by `split_slot`.
pub fn slot<'b>(lo: &'b [f32], hi: &'b [f32], hn: usize, out: usize, s: usize) -> &'b [f32] {
    if s < out {
        &lo[s * hn..(s + 1) * hn]
    } else {
        &hi[(s - out - 1) * hn..(s - out) * hn]
    }
}
