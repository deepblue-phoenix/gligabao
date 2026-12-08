//! The Qwen3 forward pass (phases 4 and 5), `no_std`, no allocation: every buffer is carved from caller-given slices (`Workspace`).
//!
//! Layer: `h += O(attn(RoPE(QKNorm(Q, K)), V))` on `RMSNorm(h)`, then `h += Down(SwiGLU(Gate, Up))` on `RMSNorm(h)`.
//! Projections are `W8A8` (`ActMode::Q8`: `quantize_row_q8_0` of the activations + `matmul_q8_0`) or `W8A32` (`ActMode::F32`: only the
//! weights are 8-bit, `matmul_q8_0_f32`, scalar); norms, RoPE, softmax, attention and the
//! residual stream stay `f32`. GQA: 16 query heads share 8 KV heads (2x). Batch 1, no padding; the embedding is the hidden state of
//! the last token (the appended `<|endoftext|>`), final-normed and L2-normalized, optionally cut to its first `dim` values (Matryoshka).
//!
//! Memory (phase 5): the sequence goes through each block in chunks of `CHUNK` (64) tokens, so the temporaries (normed input, Q, attention
//! output, MLP intermediates, quantized activations) cost `CHUNK` rows, not `t` rows. Only the residual stream (`t * 1024`) and the K / V of the
//! layer in progress (`2 * t * 1024`) grow with `t`: 12 KB per token. Attention is blockwise online-softmax (FlashAttention style): it never
//! builds a score row longer than `KEY_BLOCK`, so a 16k-token input needs no `[16, t, t]` scores. The chunks are processed in order, so a
//! chunk sees the K / V of all earlier chunks (causal), and every chunk's K / V depend only on the layer input of its own rows.
//!
//! The kernels run with the `Exec` of the workspace (`Workspace::with_exec`): instruction set level + thread pool. Default: scalar, one thread.

use crate::isa::{Exec, Shared};
use crate::kernels::{
    rms_norm_default,
    dequantize_row_q8_0, dots_f32_with, exp_sub_sum_with, matmul_q8_0_f32, matmul_q8_0_with, quantize_row_q8_0_with, rms_norm_default_with, rope_apply,
    rope_table, swiglu_with, weighted_sum_f32_with,
};
use crate::q8::BlockQ8_0;
use crate::{HEAD_DIM, HIDDEN, INTERMEDIATE, KV_HEADS, LAYERS, Q8_BLOCK, Q_HEADS, VOCAB};

const Q_DIM: usize = Q_HEADS * HEAD_DIM;
const KV_DIM: usize = KV_HEADS * HEAD_DIM;
const GROUP: usize = Q_HEADS / KV_HEADS;
/// Widest activation row that is quantized (the `down_proj` input).
const MAX_ROW_BLOCKS: usize = INTERMEDIATE / Q8_BLOCK;
/// Tokens per chunk of a block (rows of every temporary buffer).
pub const CHUNK: usize = 64;
/// Keys per step of the online softmax.
const KEY_BLOCK: usize = 64;

/// How the activations enter a projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActMode {
    /// `W8A8`: dynamic per-block `Q8_0` quantization of the activations, integer dot products.
    Q8,
    /// `W8A32`: activations stay `f32`, only the weights are 8-bit.
    F32,
}

/// The weights of one transformer layer (views of the model file).
#[derive(Clone, Copy)]
pub struct LayerWeights<'a> {
    pub input_norm: &'a [f32],
    pub q_proj: &'a [BlockQ8_0],
    pub k_proj: &'a [BlockQ8_0],
    pub v_proj: &'a [BlockQ8_0],
    pub o_proj: &'a [BlockQ8_0],
    pub q_norm: &'a [f32],
    pub k_norm: &'a [f32],
    pub post_attn_norm: &'a [f32],
    pub gate_proj: &'a [BlockQ8_0],
    pub up_proj: &'a [BlockQ8_0],
    pub down_proj: &'a [BlockQ8_0],
}

/// All weights of the model.
#[derive(Clone, Copy)]
pub struct Weights<'a> {
    pub embed_tokens: &'a [BlockQ8_0],
    pub layers: &'a [LayerWeights<'a>],
    pub final_norm: &'a [f32],
}

/// Work buffers for a sequence of `t` tokens, carved from one `f32` slice and one block slice by `Workspace::carve`.
pub struct Workspace<'a> {
    /// Residual stream `[t, 1024]`: input of the first layer, output of the last.
    pub hidden: &'a mut [f32],
    /// K and V of the layer in progress, `[t, 1024]` each (8 KV heads x 128).
    k: &'a mut [f32],
    v: &'a mut [f32],
    // one chunk (`min(t, CHUNK)` rows)
    normed: &'a mut [f32],
    q: &'a mut [f32],
    attn: &'a mut [f32],
    proj: &'a mut [f32],
    gate: &'a mut [f32],
    up: &'a mut [f32],
    act: &'a mut [BlockQ8_0],
    mode: ActMode,
    exec: Exec<'a>,
}

fn take<'a, T>(buf: &mut &'a mut [T], n: usize) -> Result<&'a mut [T], &'static str> {
    if buf.len() < n {
        return Err("workspace: buffer too small");
    }
    let (head, tail) = core::mem::take(buf).split_at_mut(n);
    *buf = tail;
    Ok(head)
}

/// Rows of the chunk buffers for `t` tokens.
const fn chunk_rows(t: usize) -> usize {
    if t < CHUNK {
        t
    } else {
        CHUNK
    }
}

impl<'a> Workspace<'a> {
    /// Number of `f32` values the workspace needs for `t` tokens.
    pub const fn f32_len(t: usize) -> usize {
        t * (HIDDEN + KV_DIM * 2) + chunk_rows(t) * (HIDDEN * 2 + Q_DIM * 2 + INTERMEDIATE * 2)
    }

    /// Number of blocks the workspace needs for `t` tokens.
    pub const fn block_len(t: usize) -> usize {
        chunk_rows(t) * MAX_ROW_BLOCKS
    }

    /// Splits the two caller buffers into the work buffers of a `t`-token sequence (the buffers may be longer). Scalar, single-threaded
    /// until `with_exec` says otherwise.
    pub fn carve(t: usize, mode: ActMode, floats: &'a mut [f32], blocks: &'a mut [BlockQ8_0]) -> Result<Workspace<'a>, &'static str> {
        let (mut f, mut b, c) = (floats, blocks, chunk_rows(t));
        Ok(Workspace {
            hidden: take(&mut f, t * HIDDEN)?,
            k: take(&mut f, t * KV_DIM)?,
            v: take(&mut f, t * KV_DIM)?,
            normed: take(&mut f, c * HIDDEN)?,
            q: take(&mut f, c * Q_DIM)?,
            attn: take(&mut f, c * Q_DIM)?,
            proj: take(&mut f, c * HIDDEN)?,
            gate: take(&mut f, c * INTERMEDIATE)?,
            up: take(&mut f, c * INTERMEDIATE)?,
            act: take(&mut b, c * MAX_ROW_BLOCKS)?,
            mode,
            exec: Exec::scalar(),
        })
    }

    /// The same workspace running its kernels with `exec` (instruction set level and threads).
    pub fn with_exec(self, exec: Exec<'a>) -> Workspace<'a> {
        Workspace { exec, ..self }
    }

    fn tokens(&self) -> usize {
        self.hidden.len() / HIDDEN
    }
}

/// Looks the token embeddings up (dequantized rows of `embed_tokens`) into `out` (`ids.len() * 1024`).
pub fn embed_lookup(embed_tokens: &[BlockQ8_0], ids: &[u32], out: &mut [f32]) -> Result<(), &'static str> {
    const KB: usize = HIDDEN / Q8_BLOCK;
    if out.len() != ids.len() * HIDDEN || embed_tokens.len() != VOCAB * KB {
        return Err("embed_lookup: out must have ids.len() * 1024 values and embed_tokens VOCAB rows");
    }
    ids.iter().zip(out.chunks_exact_mut(HIDDEN)).try_for_each(|(id, row)| {
        let id = *id as usize;
        if id >= VOCAB {
            return Err("embed_lookup: token id out of the vocabulary");
        }
        dequantize_row_q8_0(&embed_tokens[id * KB..(id + 1) * KB], row)
    })
}

/// Quantizes `x` into `act` once (`W8A8`) so several projections can share it; no-op in `W8A32`.
fn prepare(exec: &Exec, mode: ActMode, x: &[f32], act: &mut [BlockQ8_0]) -> Result<(), &'static str> {
    match mode {
        ActMode::Q8 => quantize_row_q8_0_with(exec.isa, x, &mut act[..x.len() / Q8_BLOCK]),
        ActMode::F32 => Ok(()),
    }
}

/// `out[t, n] = x[t, k] * w[n, k]^T` after `prepare(x)`.
fn apply(exec: &Exec, mode: ActMode, x: &[f32], act: &[BlockQ8_0], w: &[BlockQ8_0], k: usize, out: &mut [f32]) -> Result<(), &'static str> {
    match mode {
        ActMode::Q8 => matmul_q8_0_with(exec, &act[..x.len() / Q8_BLOCK], w, k, out),
        ActMode::F32 => matmul_q8_0_f32(x, w, k, out),
    }
}

/// `out[row] = rms_norm(x[row], weight)` for every row of `n` values.
fn norm_rows(exec: &Exec, x: &[f32], weight: &[f32], n: usize, out: &mut [f32]) -> Result<(), &'static str> {
    x.chunks_exact(n).zip(out.chunks_exact_mut(n)).try_for_each(|(row, o)| rms_norm_default_with(exec.isa, row, weight, o))
}

/// Per-head QK-Norm (`weight` of `head_dim`) of one token row, in place.
fn qk_norm_row(exec: &Exec, row: &mut [f32], weight: &[f32]) -> Result<(), &'static str> {
    row.chunks_exact_mut(HEAD_DIM).try_for_each(|head| {
        let mut tmp = [0.0f32; HEAD_DIM];
        rms_norm_default_with(exec.isa, head, weight, &mut tmp)?;
        head.copy_from_slice(&tmp);
        Ok(())
    })
}

/// QK-Norm and RoPE of the rows of one chunk (`q`: `[n, 2048]`, `k`: `[n, 1024]`, the first row has position `start`), one task per row.
fn qk_norm_rope(exec: &Exec, lw: &LayerWeights, q: &mut [f32], k: &mut [f32], start: usize) {
    let (qs, ks) = (Shared::new(q), Shared::new(k));
    exec.par.run(q.len() / Q_DIM, &|r| {
        // SAFETY: task `r` is the only one touching row `r` of `q` and `k`.
        let (qr, kr) = unsafe { (qs.slice(r * Q_DIM, Q_DIM), ks.slice(r * KV_DIM, KV_DIM)) };
        let (mut cos, mut sin) = ([0.0f32; HEAD_DIM / 2], [0.0f32; HEAD_DIM / 2]);
        qk_norm_row(exec, qr, lw.q_norm)
            .and_then(|_| qk_norm_row(exec, kr, lw.k_norm))
            .and_then(|_| rope_table(start + r, &mut cos, &mut sin))
            .and_then(|_| qr.chunks_exact_mut(HEAD_DIM).chain(kr.chunks_exact_mut(HEAD_DIM)).try_for_each(|head| rope_apply(head, &cos, &sin)))
            .expect("qk_norm_rope: fixed shapes");
    });
}

/// Query rows per attention task: the K / V block of 64 keys (2 x 32 KB) is loaded once and used by `ROW_TILE * 2` (row, head) pairs.
const ROW_TILE: usize = 16;

/// Attention of the query rows `rows` of a chunk (the chunk's first row has position `start`) for the 2 query heads of KV head `kvh`:
/// online softmax over the keys `0..=pos` in blocks of `KEY_BLOCK` (per (row, head): running max `m`, running sum `l`, running weighted
/// value sum `acc`, rescaled when the max grows). The loop over key blocks is outermost, so all (row, head) pairs of the tile reuse the same
/// K / V block from cache; `out` rows get `acc / l`.
fn attention_tile(isa: crate::isa::Isa, q: &[f32], k: &[f32], v: &[f32], start: usize, rows: core::ops::Range<usize>, kvh: usize, out: &Shared<f32>) {
    let scale = 1.0 / libm::sqrtf(HEAD_DIM as f32);
    let pairs = rows.len() * GROUP;
    let (mut m, mut l, mut acc) = ([f32::NEG_INFINITY; ROW_TILE * GROUP], [0.0f32; ROW_TILE * GROUP], [[0.0f32; HEAD_DIM]; ROW_TILE * GROUP]);
    let last_pos = start + rows.end - 1;
    (0..=last_pos).step_by(KEY_BLOCK).for_each(|j0| {
        let (kb, vb) = (&k[j0 * KV_DIM + kvh * HEAD_DIM..], &v[j0 * KV_DIM + kvh * HEAD_DIM..]);
        (0..pairs).for_each(|s| {
            let (r, g) = (rows.start + s / GROUP, s % GROUP);
            let pos = start + r;
            if j0 > pos {
                return; // the whole block is in the future of this row
            }
            let nb = (j0 + KEY_BLOCK).min(pos + 1) - j0;
            let qh = &q[r * Q_DIM + (kvh * GROUP + g) * HEAD_DIM..][..HEAD_DIM];
            let mut sc = [0.0f32; KEY_BLOCK];
            dots_f32_with(isa, qh, kb, KV_DIM, &mut sc[..nb]).expect("attention: checked shapes");
            sc[..nb].iter_mut().for_each(|x| *x *= scale);
            let new_m = sc[..nb].iter().fold(m[s], |a, b| a.max(*b));
            let corr = if m[s] == f32::NEG_INFINITY { 0.0 } else { libm::expf(m[s] - new_m) };
            acc[s].iter_mut().for_each(|a| *a *= corr);
            let sum = exp_sub_sum_with(isa, &mut sc[..nb], new_m);
            weighted_sum_f32_with(isa, &sc[..nb], vb, KV_DIM, &mut acc[s]).expect("attention: checked shapes");
            m[s] = new_m;
            l[s] = l[s] * corr + sum;
        });
    });
    (0..pairs).for_each(|s| {
        let (r, g) = (rows.start + s / GROUP, s % GROUP);
        // SAFETY: the (row, head) output slices of different tasks are disjoint: tasks differ in the row tile or in the KV head.
        let o = unsafe { out.slice(r * Q_DIM + (kvh * GROUP + g) * HEAD_DIM, HEAD_DIM) };
        o.iter_mut().zip(acc[s].iter()).for_each(|(o, a)| *o = a / l[s]);
    });
}

/// Causal GQA attention of the `q.len() / 2048` query rows of a chunk (the first has position `start`) against the keys / values of rows
/// `0..start + rows` (`k`, `v` hold at least those rows): `out[i, h] = softmax(q[i, h] . k[j, h / 2] / sqrt(128), j <= i) . v[j, h / 2]`.
/// One task per (tile of `ROW_TILE` rows, KV head).
fn attention(exec: &Exec, q: &[f32], k: &[f32], v: &[f32], start: usize, out: &mut [f32]) -> Result<(), &'static str> {
    let rows = q.len() / Q_DIM;
    if out.len() != q.len() || k.len() < (start + rows) * KV_DIM || v.len() < (start + rows) * KV_DIM {
        return Err("attention: out must have the size of q, k and v must hold rows 0..start + rows");
    }
    let shared = Shared::new(out);
    exec.par.run(rows.div_ceil(ROW_TILE) * KV_HEADS, &|task| {
        let (tile, kvh) = (task / KV_HEADS, task % KV_HEADS);
        attention_tile(exec.isa, q, k, v, start, tile * ROW_TILE..((tile + 1) * ROW_TILE).min(rows), kvh, &shared);
    });
    Ok(())
}

/// First half of a layer: `hidden += O_proj(attention(RMSNorm(hidden)))`, in place; chunk by chunk, K / V of the whole sequence are left in the workspace.
pub fn attention_block(lw: &LayerWeights, ws: &mut Workspace) -> Result<(), &'static str> {
    let (t, exec, mode) = (ws.tokens(), ws.exec, ws.mode);
    (0..t).step_by(CHUNK).try_for_each(|start| {
        let end = (start + CHUNK).min(t);
        let n = end - start;
        let hid = &mut ws.hidden[start * HIDDEN..end * HIDDEN];
        let normed = &mut ws.normed[..n * HIDDEN];
        let (q, attn, proj) = (&mut ws.q[..n * Q_DIM], &mut ws.attn[..n * Q_DIM], &mut ws.proj[..n * HIDDEN]);
        norm_rows(&exec, hid, lw.input_norm, HIDDEN, normed)?;
        prepare(&exec, mode, normed, ws.act)?;
        apply(&exec, mode, normed, ws.act, lw.q_proj, HIDDEN, q)?;
        apply(&exec, mode, normed, ws.act, lw.k_proj, HIDDEN, &mut ws.k[start * KV_DIM..end * KV_DIM])?;
        apply(&exec, mode, normed, ws.act, lw.v_proj, HIDDEN, &mut ws.v[start * KV_DIM..end * KV_DIM])?;
        qk_norm_rope(&exec, lw, q, &mut ws.k[start * KV_DIM..end * KV_DIM], start);
        attention(&exec, q, &ws.k[..end * KV_DIM], &ws.v[..end * KV_DIM], start, attn)?;
        prepare(&exec, mode, attn, ws.act)?;
        apply(&exec, mode, attn, ws.act, lw.o_proj, Q_DIM, proj)?;
        hid.iter_mut().zip(proj.iter()).for_each(|(h, p)| *h += p);
        Ok(())
    })
}

/// Second half of a layer: `hidden += Down(SwiGLU(Gate(x), Up(x)))` with `x = RMSNorm(hidden)`, in place, chunk by chunk.
pub fn mlp_block(lw: &LayerWeights, ws: &mut Workspace) -> Result<(), &'static str> {
    let (t, exec, mode) = (ws.tokens(), ws.exec, ws.mode);
    (0..t).step_by(CHUNK).try_for_each(|start| {
        let end = (start + CHUNK).min(t);
        let n = end - start;
        let hid = &mut ws.hidden[start * HIDDEN..end * HIDDEN];
        let normed = &mut ws.normed[..n * HIDDEN];
        let (gate, up, proj) = (&mut ws.gate[..n * INTERMEDIATE], &mut ws.up[..n * INTERMEDIATE], &mut ws.proj[..n * HIDDEN]);
        norm_rows(&exec, hid, lw.post_attn_norm, HIDDEN, normed)?;
        prepare(&exec, mode, normed, ws.act)?;
        apply(&exec, mode, normed, ws.act, lw.gate_proj, HIDDEN, gate)?;
        apply(&exec, mode, normed, ws.act, lw.up_proj, HIDDEN, up)?;
        swiglu_in_place(&exec, gate, up)?;
        prepare(&exec, mode, gate, ws.act)?;
        apply(&exec, mode, gate, ws.act, lw.down_proj, INTERMEDIATE, proj)?;
        hid.iter_mut().zip(proj.iter()).for_each(|(h, p)| *h += p);
        Ok(())
    })
}

/// `gate = silu(gate) * up` in place (through a small stack tile, the SIMD kernel wants separate input and output).
fn swiglu_in_place(exec: &Exec, gate: &mut [f32], up: &[f32]) -> Result<(), &'static str> {
    let mut tmp = [0.0f32; 1024];
    gate.chunks_mut(tmp.len()).zip(up.chunks(tmp.len())).try_for_each(|(g, u)| {
        swiglu_with(exec.isa, g, u, &mut tmp[..g.len()])?;
        g.copy_from_slice(&tmp[..g.len()]);
        Ok(())
    })
}

/// One full layer, in place on `ws.hidden`.
pub fn layer_forward(lw: &LayerWeights, ws: &mut Workspace) -> Result<(), &'static str> {
    attention_block(lw, ws)?;
    mlp_block(lw, ws)
}

/// Embedding lookup of `ids` into `ws.hidden`, then the 28 layers. `ws` must have been carved for `ids.len()` tokens.
pub fn forward_hidden(w: &Weights, ids: &[u32], ws: &mut Workspace) -> Result<(), &'static str> {
    if w.layers.len() != LAYERS || ids.is_empty() || ws.tokens() != ids.len() {
        return Err("forward_hidden: need 28 layers and a workspace carved for ids.len() > 0 tokens");
    }
    embed_lookup(w.embed_tokens, ids, ws.hidden)?;
    w.layers.iter().try_for_each(|lw| layer_forward(lw, ws))
}

/// Final `RMSNorm` of the last token's hidden state (`hidden[t - 1]`), before the L2 normalization.
pub fn final_norm_last(hidden: &[f32], final_norm: &[f32], out: &mut [f32]) -> Result<(), &'static str> {
    if hidden.len() < HIDDEN || hidden.len() % HIDDEN != 0 {
        return Err("final_norm_last: hidden must be whole rows of 1024 values");
    }
    rms_norm_default(&hidden[hidden.len() - HIDDEN..], final_norm, out)
}

/// `out = x / ||x||` (an all-zero `x` is an error, not a NaN).
pub fn l2_normalize(x: &[f32], out: &mut [f32]) -> Result<(), &'static str> {
    if out.len() != x.len() {
        return Err("l2_normalize: out must have the length of x");
    }
    let norm = libm::sqrtf(x.iter().map(|v| v * v).sum::<f32>());
    if norm == 0.0 || !norm.is_finite() {
        return Err("l2_normalize: the norm is zero or not finite");
    }
    out.iter_mut().zip(x).for_each(|(o, v)| *o = v / norm);
    Ok(())
}

/// The embedding: last-token pooling, final `RMSNorm`, cut to the first `out.len()` values (Matryoshka; `1024` = no cut), L2 norm.
/// `hidden` is the output of the last layer (`ws.hidden` after `forward_hidden`).
pub fn pool(hidden: &[f32], final_norm: &[f32], out: &mut [f32]) -> Result<(), &'static str> {
    if out.is_empty() || out.len() > HIDDEN {
        return Err("pool: the embedding dimension must be in 1..=1024");
    }
    let mut normed = [0.0f32; HIDDEN];
    final_norm_last(hidden, final_norm, &mut normed)?;
    l2_normalize(&normed[..out.len()], out)
}

/// Whole pipeline: token ids to the L2-normalized `out.len()`-dimensional embedding.
pub fn embed(w: &Weights, ids: &[u32], ws: &mut Workspace, out: &mut [f32]) -> Result<(), &'static str> {
    forward_hidden(w, ids, ws)?;
    pool(ws.hidden, w.final_norm, out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec;
    use std::vec::Vec;

    #[test]
    fn workspace_sizes_and_carve() {
        let t = 3;
        let (mut f, mut b) = (vec![0.0f32; Workspace::f32_len(t)], vec![BlockQ8_0 { d: 0, qs: [0; 32] }; Workspace::block_len(t)]);
        let ws = Workspace::carve(t, ActMode::Q8, &mut f, &mut b).unwrap();
        assert_eq!(ws.tokens(), t);
        let (mut small, mut b2) = (vec![0.0f32; Workspace::f32_len(t) - 1], vec![BlockQ8_0 { d: 0, qs: [0; 32] }; Workspace::block_len(t)]);
        assert!(Workspace::carve(t, ActMode::Q8, &mut small, &mut b2).is_err());
    }

    #[test]
    fn l2_and_pool() {
        let mut out = [0.0f32; 2];
        l2_normalize(&[3.0, 4.0], &mut out).unwrap();
        assert!((out[0] - 0.6).abs() < 1e-6 && (out[1] - 0.8).abs() < 1e-6);
        assert!(l2_normalize(&[0.0, 0.0], &mut out).is_err());
        // two tokens; the last row is 1..=1024, the weight is 1: the first 4 values are cut and normalized
        let hidden: Vec<f32> = (0..2 * HIDDEN).map(|i| if i < HIDDEN { 100.0 } else { (i - HIDDEN + 1) as f32 }).collect();
        let (w, mut e) = (vec![1.0f32; HIDDEN], [0.0f32; 4]);
        pool(&hidden, &w, &mut e).unwrap();
        let n = libm::sqrtf(1.0 + 4.0 + 9.0 + 16.0);
        assert!((e[3] - 4.0 / n).abs() < 1e-5 && (e[0] - 1.0 / n).abs() < 1e-5);
        assert!(pool(&hidden, &w, &mut []).is_err());
    }

    #[test]
    fn attention_one_token_returns_v_and_is_causal() {
        // t = 2: token 0 sees only itself, so its output is v[0] of the matching kv head
        let t = 2;
        let q: Vec<f32> = (0..t * Q_DIM).map(|i| (i % 7) as f32 * 0.1).collect();
        let k: Vec<f32> = (0..t * KV_DIM).map(|i| (i % 5) as f32 * 0.1).collect();
        let v: Vec<f32> = (0..t * KV_DIM).map(|i| (i % 11) as f32).collect();
        let mut out = vec![0.0f32; t * Q_DIM];
        attention(&Exec::scalar(), &q, &k, &v, 0, &mut out).unwrap();
        (0..Q_HEADS).for_each(|h| (0..HEAD_DIM).for_each(|d| assert_eq!(out[h * HEAD_DIM + d], v[(h / GROUP) * HEAD_DIM + d])));
        // token 1 is a convex mix of v[0] and v[1]
        let (lo, hi) = (v[0].min(v[KV_DIM]), v[0].max(v[KV_DIM]));
        assert!(out[Q_DIM] >= lo - 1e-5 && out[Q_DIM] <= hi + 1e-5);
    }

    #[test]
    fn embed_lookup_checks_ids() {
        let table = vec![BlockQ8_0 { d: 0, qs: [0; 32] }; VOCAB * (HIDDEN / Q8_BLOCK)];
        let mut out = vec![1.0f32; HIDDEN];
        embed_lookup(&table, &[5], &mut out).unwrap();
        assert!(out.iter().all(|v| *v == 0.0));
        assert!(embed_lookup(&table, &[VOCAB as u32], &mut out).is_err());
    }

    /// Naive reference: full score row + `causal_softmax`, the way phase 4 did it.
    fn attention_naive(q: &[f32], k: &[f32], v: &[f32], out: &mut [f32]) {
        let t = q.len() / Q_DIM;
        let scale = 1.0 / libm::sqrtf(HEAD_DIM as f32);
        (0..t).for_each(|i| {
            (0..Q_HEADS).for_each(|h| {
                let (kvh, qh) = (h / GROUP, &q[i * Q_DIM + h * HEAD_DIM..i * Q_DIM + (h + 1) * HEAD_DIM]);
                let mut row: Vec<f32> = (0..t).map(|j| qh.iter().zip(&k[j * KV_DIM + kvh * HEAD_DIM..]).map(|(a, b)| a * b).sum::<f32>() * scale).collect();
                crate::kernels::causal_softmax(&mut row, i).unwrap();
                (0..HEAD_DIM).for_each(|d| out[i * Q_DIM + h * HEAD_DIM + d] = (0..t).map(|j| row[j] * v[j * KV_DIM + kvh * HEAD_DIM + d]).sum());
            })
        });
    }

    #[test]
    fn online_softmax_matches_naive_for_every_level_and_chunk_offset() {
        // 150 tokens: more than 2 key blocks; the query rows are also given as a later chunk (start = 100)
        let t = 150;
        let gen = |n: usize, salt: usize| -> Vec<f32> { (0..n).map(|i| (((i * 2654435761 + salt) >> 7) % 2001) as f32 / 500.0 - 2.0).collect() };
        let (q, k, v) = (gen(t * Q_DIM, 1), gen(t * KV_DIM, 2), gen(t * KV_DIM, 3));
        let mut want = vec![0.0f32; t * Q_DIM];
        attention_naive(&q, &k, &v, &mut want);
        crate::isa::Isa::all_supported().for_each(|isa| {
            let exec = Exec::new(isa, &crate::isa::Serial);
            let mut whole = vec![0.0f32; t * Q_DIM];
            attention(&exec, &q, &k, &v, 0, &mut whole).unwrap();
            assert!(whole.iter().zip(&want).all(|(a, b)| (a - b).abs() < 2e-5), "{isa:?} whole");
            let mut tail = vec![0.0f32; 50 * Q_DIM];
            attention(&exec, &q[100 * Q_DIM..], &k, &v, 100, &mut tail).unwrap();
            assert!(tail.iter().zip(&want[100 * Q_DIM..]).all(|(a, b)| (a - b).abs() < 2e-5), "{isa:?} chunk at 100");
        });
    }
}
