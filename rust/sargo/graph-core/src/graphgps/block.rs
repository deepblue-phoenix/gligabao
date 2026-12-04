//! The block GraphGPS adds to the GCNII* layer: the global attention, the sum with the local branch and the layer input, LayerNorm over
//! the features of every node, and the FFN `Y + W_b GELU(W_a Y + b_a)`. Forward keeps what the backward needs in the work buffer of the
//! layer (`Kept`); backward runs from the gradient of the layer output down to the layer input.
//!
//! Layout of the kept floats of one layer, in this order (`h` = hidden, all [features][n]): local `h`, q `h`, k `h`, v `h`, attention
//! output `h`, the sum `h` (before the norm), the norm output `h`, the FFN pre-activation `2h`, its GELU `2h`, then mean and rstd of
//! every node (`n` each). Training scratch after the two rows of `n`: dx (the gradient that reaches the layer input through the block),
//! dY, dU `2h`, dO, dQ, dK, dV.

use super::attention;
use super::dims::{block_tensors, ffn, heads, Dims};
use super::ops::{linear, linear_back_acc, weight_grad};

const EPS: f32 = 1e-5;

/// Floats kept per layer.
pub fn kept(d: &Dims, n: usize) -> usize {
    11 * d.hidden * n + 2 * n
}

/// Floats of training scratch for the backward (besides the two rows).
pub fn backward_scratch(d: &Dims, n: usize) -> usize {
    8 * d.hidden * n
}

/// The kept floats of a layer, split.
struct Kept<'a> {
    local: &'a mut [f32],
    q: &'a mut [f32],
    k: &'a mut [f32],
    v: &'a mut [f32],
    o: &'a mut [f32],
    s: &'a mut [f32],
    y: &'a mut [f32],
    u: &'a mut [f32],
    gl: &'a mut [f32],
    mean: &'a mut [f32],
    rstd: &'a mut [f32],
}

fn split<'a>(buf: &'a mut [f32], hidden: usize, n: usize) -> Kept<'a> {
    let hn = hidden * n;
    let (local, buf) = buf.split_at_mut(hn);
    let (q, buf) = buf.split_at_mut(hn);
    let (k, buf) = buf.split_at_mut(hn);
    let (v, buf) = buf.split_at_mut(hn);
    let (o, buf) = buf.split_at_mut(hn);
    let (s, buf) = buf.split_at_mut(hn);
    let (y, buf) = buf.split_at_mut(hn);
    let (u, buf) = buf.split_at_mut(2 * hn);
    let (gl, buf) = buf.split_at_mut(2 * hn);
    let (mean, rstd) = buf.split_at_mut(n);
    Kept { local, q, k, v, o, s, y, u, gl, mean, rstd: &mut rstd[..n] }
}

/// The local branch (the GCNII* layer output) of a kept layer: the ReLU mask of its backward.
pub fn local<'a>(buf: &'a [f32], hidden: usize, n: usize) -> &'a [f32] {
    &buf[..hidden * n]
}

/// The gradient that the block sends to the layer input, after `backward` (in `scratch`).
pub fn dx<'a>(scratch: &'a [f32], hidden: usize, n: usize) -> &'a [f32] {
    &scratch[2 * n..2 * n + hidden * n]
}

fn gelu(x: f32) -> f32 {
    let u = 0.797_884_6 * (x + 0.044_715 * x * x * x);
    0.5 * x * (1.0 + libm::tanhf(u))
}

fn gelu_grad(x: f32) -> f32 {
    let u = 0.797_884_6 * (x + 0.044_715 * x * x * x);
    let t = libm::tanhf(u);
    0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * 0.797_884_6 * (1.0 + 3.0 * 0.044_715 * x * x)
}

/// Layer `l` (1-based): `out` holds the local branch on entry, the layer output on exit; `x` is the layer input. `buf`: the kept
/// floats of this layer; `rows`: `n` floats of scratch.
pub fn forward(d: &Dims, p: &[f32], l: usize, x: &[f32], out: &mut [f32], buf: &mut [f32], n: usize, rows: &mut [f32]) {
    let (h, f) = (d.hidden, ffn(d.hidden));
    let t = block_tensors(d, l);
    let Kept { local, q, k, v, o, s, y, u, gl, mean, rstd } = split(buf, h, n);
    local.copy_from_slice(out);
    // global branch: G = Wp MHA(x) (into `out`)
    linear(&p[t.wq], h, h, x, n, None, q);
    linear(&p[t.wk], h, h, x, n, None, k);
    linear(&p[t.wv], h, h, x, n, None, v);
    attention::forward(q, k, v, h, heads(h), n, o, rows);
    linear(&p[t.wp], h, h, o, n, None, out);
    // S = local + G + x; Y = γ ⊙ (S - mean) / √(var + ε) + β, per node over the features
    s.iter_mut().zip(out.iter()).zip(local.iter().zip(x)).for_each(|((s, g), (l, x))| *s = l + g + x);
    let (gamma, beta) = (&p[t.gamma], &p[t.beta]);
    for i in 0..n {
        let m = (0..h).map(|c| s[c * n + i]).sum::<f32>() / h as f32;
        let var = (0..h).map(|c| (s[c * n + i] - m) * (s[c * n + i] - m)).sum::<f32>() / h as f32;
        let r = 1.0 / libm::sqrtf(var + EPS);
        (mean[i], rstd[i]) = (m, r);
        (0..h).for_each(|c| y[c * n + i] = gamma[c] * (s[c * n + i] - m) * r + beta[c]);
    }
    // FFN with its residual: out = Y + W_b GELU(W_a Y + b_a) + b_b
    linear(&p[t.wa], f, h, y, n, Some(&p[t.ba]), u);
    gl.iter_mut().zip(u.iter()).for_each(|(g, u)| *g = gelu(*u));
    linear(&p[t.wb], h, f, gl, n, Some(&p[t.bb]), out);
    out.iter_mut().zip(y.iter()).for_each(|(o, y)| *o += y);
}

/// Backward of `forward`. On entry `dout` is the gradient of the layer output; on exit it is the gradient of the local branch (the sum
/// before the norm has the same gradient on all three of its terms). The gradient that reaches the layer input through the sum and the
/// attention is in `scratch` (`dx`); the caller adds the gradient of the local branch's propagation. Writes the block's gradients into
/// `grads`. `scratch`: the two rows of `n`, then `backward_scratch`.
pub fn backward(d: &Dims, p: &[f32], l: usize, x: &[f32], buf: &mut [f32], dout: &mut [f32], grads: &mut [f32], scratch: &mut [f32], n: usize) {
    let (h, f) = (d.hidden, ffn(d.hidden));
    let hn = h * n;
    let t = block_tensors(d, l);
    let Kept { q, k, v, o, s, y, u, gl, mean, rstd, .. } = split(buf, h, n);
    let (rows, rest) = scratch.split_at_mut(2 * n);
    let (dxe, rest) = rest.split_at_mut(hn);
    let (dy, rest) = rest.split_at_mut(hn);
    let (du, rest) = rest.split_at_mut(2 * hn);
    let (d_o, rest) = rest.split_at_mut(hn);
    let (dq, rest) = rest.split_at_mut(hn);
    let (dk, rest) = rest.split_at_mut(hn);
    let dv = &mut rest[..hn];
    // FFN: dY = dout + W_aᵀ dU, dU = (W_bᵀ dout) ⊙ GELU'(U)
    dy.copy_from_slice(dout);
    weight_grad(dout, h, gl, f, n, grads, t.wb.clone(), Some(t.bb.clone()));
    du.fill(0.0);
    linear_back_acc(&p[t.wb], h, f, dout, n, du);
    du.iter_mut().zip(u.iter()).for_each(|(g, u)| *g *= gelu_grad(*u));
    weight_grad(du, f, y, h, n, grads, t.wa.clone(), Some(t.ba.clone()));
    linear_back_acc(&p[t.wa], f, h, du, n, dy);
    // LayerNorm: dS = rstd (dŷ - mean(dŷ) - ŷ mean(dŷ ŷ)), dŷ = γ dY; dγ = Σ_nodes dY ŷ, dβ = Σ_nodes dY. dS goes into `dout`.
    let gamma = &p[t.gamma.clone()];
    grads[t.gamma.clone()].fill(0.0);
    grads[t.beta.clone()].fill(0.0);
    for i in 0..n {
        let yhat = |c: usize| (s[c * n + i] - mean[i]) * rstd[i];
        let m1 = (0..h).map(|c| gamma[c] * dy[c * n + i]).sum::<f32>() / h as f32;
        let m2 = (0..h).map(|c| gamma[c] * dy[c * n + i] * yhat(c)).sum::<f32>() / h as f32;
        for c in 0..h {
            dout[c * n + i] = rstd[i] * (gamma[c] * dy[c * n + i] - m1 - yhat(c) * m2);
            grads[t.gamma.start + c] += dy[c * n + i] * yhat(c);
            grads[t.beta.start + c] += dy[c * n + i];
        }
    }
    // the sum: the layer input gets dS directly; the attention gets it through Wp
    dxe.copy_from_slice(dout);
    d_o.fill(0.0);
    linear_back_acc(&p[t.wp.clone()], h, h, dout, n, d_o);
    weight_grad(dout, h, o, h, n, grads, t.wp.clone(), None);
    attention::backward(q, k, v, d_o, h, heads(h), n, dq, dk, dv, rows);
    for (dz, w) in [(&*dq, &t.wq), (&*dk, &t.wk), (&*dv, &t.wv)] {
        weight_grad(dz, h, x, h, n, grads, w.clone(), None);
        linear_back_acc(&p[w.clone()], h, h, dz, n, dxe);
    }
}
