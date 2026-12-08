//! The Qwen3 forward pass (phase 4), scalar, `no_std`, no allocation: every buffer is carved from caller-given slices (`Workspace`).
//!
//! Layer: `h += O(attn(RoPE(QKNorm(Q, K)), V))` on `RMSNorm(h)`, then `h += Down(SwiGLU(Gate, Up))` on `RMSNorm(h)`.
//! Projections are `W8A8` (`ActMode::Q8`: `quantize_row_q8_0` of the activations + `matmul_q8_0`) or `W8A32` (`ActMode::F32`: only the
//! weights are 8-bit, `matmul_q8_0_f32`); norms, RoPE, softmax, attention and the
//! residual stream stay `f32`. GQA: 16 query heads share 8 KV heads (2x). Batch 1, no padding; the embedding is the hidden state of
//! the last token (the appended `<|endoftext|>`), final-normed and L2-normalized, optionally cut to its first `dim` values (Matryoshka).

use crate::kernels::{causal_softmax, dequantize_row_q8_0, matmul_q8_0, matmul_q8_0_f32, quantize_row_q8_0, rms_norm_default, rope_apply, rope_table};
use crate::q8::BlockQ8_0;
use crate::{HEAD_DIM, HIDDEN, INTERMEDIATE, KV_HEADS, LAYERS, Q8_BLOCK, Q_HEADS, VOCAB};

const Q_DIM: usize = Q_HEADS * HEAD_DIM;
const KV_DIM: usize = KV_HEADS * HEAD_DIM;
const GROUP: usize = Q_HEADS / KV_HEADS;
/// Widest activation row that is quantized (the `down_proj` input).
const MAX_ROW_BLOCKS: usize = INTERMEDIATE / Q8_BLOCK;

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
    normed: &'a mut [f32],
    q: &'a mut [f32],
    k: &'a mut [f32],
    v: &'a mut [f32],
    attn: &'a mut [f32],
    proj: &'a mut [f32],
    gate: &'a mut [f32],
    up: &'a mut [f32],
    scores: &'a mut [f32],
    act: &'a mut [BlockQ8_0],
    mode: ActMode,
}

fn take<'a, T>(buf: &mut &'a mut [T], n: usize) -> Result<&'a mut [T], &'static str> {
    if buf.len() < n {
        return Err("workspace: buffer too small");
    }
    let (head, tail) = core::mem::take(buf).split_at_mut(n);
    *buf = tail;
    Ok(head)
}

impl<'a> Workspace<'a> {
    /// Number of `f32` values the workspace needs for `t` tokens.
    pub const fn f32_len(t: usize) -> usize {
        t * (HIDDEN * 3 + Q_DIM * 2 + KV_DIM * 2 + INTERMEDIATE * 2 + 1)
    }

    /// Number of blocks the workspace needs for `t` tokens.
    pub const fn block_len(t: usize) -> usize {
        t * MAX_ROW_BLOCKS
    }

    /// Splits the two caller buffers into the work buffers of a `t`-token sequence (the buffers may be longer).
    pub fn carve(t: usize, mode: ActMode, floats: &'a mut [f32], blocks: &'a mut [BlockQ8_0]) -> Result<Workspace<'a>, &'static str> {
        let (mut f, mut b) = (floats, blocks);
        Ok(Workspace {
            hidden: take(&mut f, t * HIDDEN)?,
            normed: take(&mut f, t * HIDDEN)?,
            q: take(&mut f, t * Q_DIM)?,
            k: take(&mut f, t * KV_DIM)?,
            v: take(&mut f, t * KV_DIM)?,
            attn: take(&mut f, t * Q_DIM)?,
            proj: take(&mut f, t * HIDDEN)?,
            gate: take(&mut f, t * INTERMEDIATE)?,
            up: take(&mut f, t * INTERMEDIATE)?,
            scores: take(&mut f, t)?,
            act: take(&mut b, t * MAX_ROW_BLOCKS)?,
            mode,
        })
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
fn prepare(mode: ActMode, x: &[f32], act: &mut [BlockQ8_0]) -> Result<(), &'static str> {
    match mode {
        ActMode::Q8 => quantize_row_q8_0(x, &mut act[..x.len() / Q8_BLOCK]),
        ActMode::F32 => Ok(()),
    }
}

/// `out[t, n] = x[t, k] * w[n, k]^T` after `prepare(x)`.
fn apply(mode: ActMode, x: &[f32], act: &[BlockQ8_0], w: &[BlockQ8_0], k: usize, out: &mut [f32]) -> Result<(), &'static str> {
    match mode {
        ActMode::Q8 => matmul_q8_0(&act[..x.len() / Q8_BLOCK], w, k, out),
        ActMode::F32 => matmul_q8_0_f32(x, w, k, out),
    }
}

/// `out[row] = rms_norm(x[row], weight)` for every row of `n` values.
fn norm_rows(x: &[f32], weight: &[f32], n: usize, out: &mut [f32]) -> Result<(), &'static str> {
    x.chunks_exact(n).zip(out.chunks_exact_mut(n)).try_for_each(|(row, o)| rms_norm_default(row, weight, o))
}

/// Per-head QK-Norm (`weight` of `head_dim`) in place on `x[t, heads * head_dim]`.
fn qk_norm(x: &mut [f32], weight: &[f32]) -> Result<(), &'static str> {
    x.chunks_exact_mut(HEAD_DIM).try_for_each(|head| {
        let mut tmp = [0.0f32; HEAD_DIM];
        rms_norm_default(head, weight, &mut tmp)?;
        head.copy_from_slice(&tmp);
        Ok(())
    })
}

/// RoPE of position `pos` on every head of one token row.
fn rope_row(row: &mut [f32], pos: usize) -> Result<(), &'static str> {
    let (mut cos, mut sin) = ([0.0f32; HEAD_DIM / 2], [0.0f32; HEAD_DIM / 2]);
    rope_table(pos, &mut cos, &mut sin)?;
    row.chunks_exact_mut(HEAD_DIM).try_for_each(|head| rope_apply(head, &cos, &sin))
}

/// Causal GQA attention: `out[i, h] = softmax(q[i, h] . k[j, h / 2] / sqrt(128), j <= i) . v[j, h / 2]`.
fn attention(q: &[f32], k: &[f32], v: &[f32], scores: &mut [f32], out: &mut [f32]) -> Result<(), &'static str> {
    let scale = 1.0 / libm::sqrtf(HEAD_DIM as f32);
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    let t = q.len() / Q_DIM;
    (0..t).try_for_each(|i| {
        (0..Q_HEADS).try_for_each(|h| {
            let (kvh, qh) = (h / GROUP, &q[i * Q_DIM + h * HEAD_DIM..i * Q_DIM + (h + 1) * HEAD_DIM]);
            let row = &mut scores[..=i];
            row.iter_mut().enumerate().for_each(|(j, s)| *s = dot(qh, &k[j * KV_DIM + kvh * HEAD_DIM..j * KV_DIM + (kvh + 1) * HEAD_DIM]) * scale);
            causal_softmax(row, i)?;
            let o = &mut out[i * Q_DIM + h * HEAD_DIM..i * Q_DIM + (h + 1) * HEAD_DIM];
            o.iter_mut().enumerate().for_each(|(d, od)| {
                *od = row.iter().enumerate().map(|(j, p)| p * v[j * KV_DIM + kvh * HEAD_DIM + d]).sum();
            });
            Ok(())
        })
    })
}

/// First half of a layer: `hidden += O_proj(attention(RMSNorm(hidden)))`, in place.
pub fn attention_block(lw: &LayerWeights, ws: &mut Workspace) -> Result<(), &'static str> {
    norm_rows(ws.hidden, lw.input_norm, HIDDEN, ws.normed)?;
    prepare(ws.mode, ws.normed, ws.act)?;
    apply(ws.mode, ws.normed, ws.act, lw.q_proj, HIDDEN, ws.q)?;
    apply(ws.mode, ws.normed, ws.act, lw.k_proj, HIDDEN, ws.k)?;
    apply(ws.mode, ws.normed, ws.act, lw.v_proj, HIDDEN, ws.v)?;
    qk_norm(ws.q, lw.q_norm)?;
    qk_norm(ws.k, lw.k_norm)?;
    ws.q.chunks_exact_mut(Q_DIM).enumerate().try_for_each(|(pos, row)| rope_row(row, pos))?;
    ws.k.chunks_exact_mut(KV_DIM).enumerate().try_for_each(|(pos, row)| rope_row(row, pos))?;
    attention(ws.q, ws.k, ws.v, ws.scores, ws.attn)?;
    prepare(ws.mode, ws.attn, ws.act)?;
    apply(ws.mode, ws.attn, ws.act, lw.o_proj, Q_DIM, ws.proj)?;
    ws.hidden.iter_mut().zip(ws.proj.iter()).for_each(|(h, p)| *h += p);
    Ok(())
}

/// Second half of a layer: `hidden += Down(SwiGLU(Gate(x), Up(x)))` with `x = RMSNorm(hidden)`, in place.
pub fn mlp_block(lw: &LayerWeights, ws: &mut Workspace) -> Result<(), &'static str> {
    norm_rows(ws.hidden, lw.post_attn_norm, HIDDEN, ws.normed)?;
    prepare(ws.mode, ws.normed, ws.act)?;
    apply(ws.mode, ws.normed, ws.act, lw.gate_proj, HIDDEN, ws.gate)?;
    apply(ws.mode, ws.normed, ws.act, lw.up_proj, HIDDEN, ws.up)?;
    ws.gate.iter_mut().zip(ws.up.iter()).for_each(|(g, u)| *g = crate::kernels::silu(*g) * u);
    prepare(ws.mode, ws.gate, ws.act)?;
    apply(ws.mode, ws.gate, ws.act, lw.down_proj, INTERMEDIATE, ws.proj)?;
    ws.hidden.iter_mut().zip(ws.proj.iter()).for_each(|(h, p)| *h += p);
    Ok(())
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
        let (t, mut scores) = (2, [0.0f32; 2]);
        let q: Vec<f32> = (0..t * Q_DIM).map(|i| (i % 7) as f32 * 0.1).collect();
        let k: Vec<f32> = (0..t * KV_DIM).map(|i| (i % 5) as f32 * 0.1).collect();
        let v: Vec<f32> = (0..t * KV_DIM).map(|i| (i % 11) as f32).collect();
        let mut out = vec![0.0f32; t * Q_DIM];
        attention(&q, &k, &v, &mut scores, &mut out).unwrap();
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
}
