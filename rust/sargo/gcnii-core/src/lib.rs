//! gcnii-core: the GCNII* model (the untied variant of GCNII, Chen et al., ICML 2020) and GATII* (the same with graph attention instead
//! of the fixed propagation), forward and backward, hand written, in `no_std` and **without an allocator**.
//!
//!   H0   = ReLU(W0 X + b0)                                                   X: the raw node features, [in_features][n]
//!   A_l  = (1-α) Â H_{l-1}        (GATII*: (1-α) Att_l(H_{l-1}) H_{l-1}, see `attention.rs`)
//!   B_l  = α H0                                                              initial residual
//!   H_l  = ReLU(A_l ((1-β_l) I + β_l W1_l) + B_l ((1-β_l) I + β_l W2_l))     l = 1..depth, β_l = ln(λ/l + 1)
//!   out  = Wo · mean_nodes(H_depth) + bo                                     graph embedding -> class logits
//!
//! **Memory.** The crate never allocates. The caller gives it three things, all plain slices (a Rust `Vec`, an array, or a C buffer
//! through `ffi.rs`; f32 aligned):
//!   - the parameters, one flat `&[f32]` (`Dims::params_len`), the tensors one after the other in the order of `Dims::w0`, `b0`, `w1`,
//!     `w2`, `wo`, `bo`, `att`; and the gradients, the same layout;
//!   - the graph (`Graph`, CSR) and X;
//!   - one work buffer, `&mut [f32]` of `workspace_len(..)` floats, that `Workspace::new` carves up. It holds everything a pass needs; a
//!     `Workspace` is for one graph size (`n`, `nnz`) and is made again (it costs nothing) for the next.
//!
//! Every tensor is [features][nodes], row-major. Parts of the pipeline that need strings, files or an RNG (node types, weights file,
//! initialisation, SGD, batching) are not here: they are the caller's.

#![no_std]
#[cfg(test)]
extern crate std;

pub mod attention;
pub mod features;
pub mod ffi;
pub mod graph;
pub mod link;
mod rng;

pub use features::initial_matrix;
pub use graph::{normalize, Graph};
pub use rng::{init_params, Rng};

use core::ops::Range;

pub const ALPHA: f32 = 0.1;
pub const LAMBDA: f32 = 0.5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// A slice has the wrong length, the graph is not a valid CSR, or the label is out of range.
    Shape,
    /// The work buffer is shorter than `workspace_len`.
    Buffer,
    /// A backward pass on a `Workspace` made for inference (`training == false`).
    Inference,
}

/// The size of a model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Dims {
    /// Rows of X.
    pub in_features: usize,
    /// Width of the node embeddings (and of the graph embedding).
    pub hidden: usize,
    /// Number of graph layers.
    pub depth: usize,
    /// Number of outputs (classes).
    pub classes: usize,
    /// GATII*: learned attention in every layer.
    pub attention: bool,
}

/// β_l = ln(λ / l + 1), the identity-mapping strength of layer l.
fn beta(l: usize) -> f32 {
    libm::logf(LAMBDA / l as f32 + 1.0)
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Error::Shape => "gcnii-core: a slice or the graph has the wrong shape",
            Error::Buffer => "gcnii-core: the work buffer is too short",
            Error::Inference => "gcnii-core: the workspace was made for inference",
        })
    }
}

/// Plain SGD: `params -= lr * grads`.
pub fn sgd_step(params: &mut [f32], grads: &[f32], lr: f32) {
    params.iter_mut().zip(grads).for_each(|(w, d)| *w -= lr * d);
}

/// Softmax cross-entropy of the logits for the class `label`.
pub fn cross_entropy(logits: &[f32], label: usize) -> f32 {
    let max = logits.iter().cloned().fold(f32::MIN, f32::max);
    let sum: f32 = logits.iter().map(|l| libm::expf(l - max)).sum();
    -libm::logf((libm::expf(logits[label] - max) / sum).max(1e-12))
}

/// Index of the largest value (the first of equals).
pub fn argmax(v: &[f32]) -> usize {
    (0..v.len()).fold(0, |best, i| if v[i] > v[best] { i } else { best })
}

/// In-place softmax.
pub fn softmax(v: &mut [f32]) {
    let max = v.iter().cloned().fold(f32::MIN, f32::max);
    v.iter_mut().for_each(|x| *x = libm::expf(*x - max));
    let sum: f32 = v.iter().sum();
    v.iter_mut().for_each(|x| *x /= sum);
}

impl Dims {
    /// The tensors of the flat parameters (`l` is 1-based).
    pub fn w0(&self) -> Range<usize> {
        0..self.hidden * self.in_features
    }
    pub fn b0(&self) -> Range<usize> {
        self.w0().end..self.w0().end + self.hidden
    }
    fn conv(&self, kind: usize, l: usize) -> Range<usize> {
        let size = self.hidden * self.hidden;
        let start = self.b0().end + (kind * self.depth + l - 1) * size;
        start..start + size
    }
    /// W1 of layer `l` (applied to the neighbours), [hidden][hidden].
    pub fn w1(&self, l: usize) -> Range<usize> {
        self.conv(0, l)
    }
    /// W2 of layer `l` (applied to the initial residual).
    pub fn w2(&self, l: usize) -> Range<usize> {
        self.conv(1, l)
    }
    pub fn wo(&self) -> Range<usize> {
        let start = self.b0().end + 2 * self.depth * self.hidden * self.hidden;
        start..start + self.classes * self.hidden
    }
    pub fn bo(&self) -> Range<usize> {
        self.wo().end..self.wo().end + self.classes
    }
    /// The attention vector [a_src, a_dst] of layer `l` (GATII* only).
    pub fn att(&self, l: usize) -> Range<usize> {
        let start = self.bo().end + (l - 1) * 2 * self.hidden;
        start..start + 2 * self.hidden
    }
    /// Length of the flat parameters (and of the gradients).
    pub fn params_len(&self) -> usize {
        self.bo().end + if self.attention { self.depth * 2 * self.hidden } else { 0 }
    }
}

/// How the work buffer is divided, in floats.
struct Sizes {
    h: usize,
    a: usize,
    alpha: usize,
    pooled: usize,
    logits: usize,
    // training only
    dh: usize,
    dz: usize,
    da: usize,
    dh0: usize,
    dlogits: usize,
    dpooled: usize,
    // attention scratch (forward: 2n, backward: 5n)
    scratch: usize,
}

impl Sizes {
    /// With `training` every layer keeps its H, A and α for the backward pass; without it the layers share 3 H, 1 A and 1 α: the memory
    /// of an inference is about `4 * hidden * n`, whatever the depth.
    fn new(d: &Dims, n: usize, nnz: usize, training: bool) -> Sizes {
        let hn = d.hidden * n;
        let (layers, h_slots) = if training { (d.depth, d.depth + 1) } else { (1, 3) };
        let t = |v: usize| if training { v } else { 0 };
        Sizes {
            h: h_slots * hn,
            a: layers * hn,
            alpha: if d.attention { layers * nnz } else { 0 },
            pooled: d.hidden,
            logits: d.classes,
            dh: t(hn),
            dz: t(hn),
            da: t(hn),
            dh0: t(hn),
            dlogits: t(d.classes),
            dpooled: t(d.hidden),
            scratch: if d.attention { 5 * n } else { 0 },
        }
    }

    fn total(&self) -> usize {
        self.h + self.a + self.alpha + self.pooled + self.logits + self.dh + self.dz + self.da + self.dh0 + self.dlogits + self.dpooled + self.scratch
    }
}

/// Floats of work buffer for a graph of `n` nodes and `nnz` entries (`Graph::nnz`: twice the edges plus `n`).
pub fn workspace_len(d: &Dims, n: usize, nnz: usize, training: bool) -> usize {
    Sizes::new(d, n, nnz, training).total()
}

fn take<'a>(buf: &mut &'a mut [f32], len: usize) -> &'a mut [f32] {
    let (head, tail) = core::mem::take(buf).split_at_mut(len);
    *buf = tail;
    head
}

/// A work buffer carved up for one model size and one graph size. Run `encode` or `forward`, then read the results (`pooled`,
/// `logits`, `last_h`) or go on with `example_grads` / `backward_encoder`.
pub struct Workspace<'a> {
    d: Dims,
    n: usize,
    nnz: usize,
    training: bool,
    h: &'a mut [f32],
    a: &'a mut [f32],
    alpha: &'a mut [f32],
    pooled: &'a mut [f32],
    logits: &'a mut [f32],
    dh: &'a mut [f32],
    dz: &'a mut [f32],
    da: &'a mut [f32],
    dh0: &'a mut [f32],
    dlogits: &'a mut [f32],
    dpooled: &'a mut [f32],
    scratch: &'a mut [f32],
}

/// The slots of `h` before and after slot `out`, and the slot `out` itself: `h` borrowed once mutably, once for the rest.
fn split_slot(h: &mut [f32], hn: usize, out: usize) -> (&[f32], &mut [f32], &[f32]) {
    let (lo, rest) = h.split_at_mut(out * hn);
    let (o, hi) = rest.split_at_mut(hn);
    (lo, o, hi)
}

fn slot<'b>(lo: &'b [f32], hi: &'b [f32], hn: usize, out: usize, s: usize) -> &'b [f32] {
    if s < out {
        &lo[s * hn..(s + 1) * hn]
    } else {
        &hi[(s - out - 1) * hn..(s - out) * hn]
    }
}

impl<'a> Workspace<'a> {
    /// Carves `buf` (at least `workspace_len` floats; the content does not matter). `training` keeps what the backward pass needs.
    pub fn new(d: Dims, n: usize, nnz: usize, training: bool, buf: &'a mut [f32]) -> Result<Workspace<'a>, Error> {
        let s = Sizes::new(&d, n, nnz, training);
        if buf.len() < s.total() {
            return Err(Error::Buffer);
        }
        let mut buf = buf;
        let b = &mut buf;
        Ok(Workspace {
            d,
            n,
            nnz,
            training,
            h: take(b, s.h),
            a: take(b, s.a),
            alpha: take(b, s.alpha),
            pooled: take(b, s.pooled),
            logits: take(b, s.logits),
            dh: take(b, s.dh),
            dz: take(b, s.dz),
            da: take(b, s.da),
            dh0: take(b, s.dh0),
            dlogits: take(b, s.dlogits),
            dpooled: take(b, s.dpooled),
            scratch: take(b, s.scratch),
        })
    }

    fn hslot(&self, l: usize) -> usize {
        match (self.training, l) {
            (true, l) => l,
            (false, 0) => 0,
            (false, l) => 1 + l % 2,
        }
    }

    fn aslot(&self, l: usize) -> usize {
        if self.training {
            l - 1
        } else {
            0
        }
    }

    fn check(&self, p: &[f32], g: &Graph, x: &[f32]) -> Result<(), Error> {
        let ok = p.len() == self.d.params_len() && g.n == self.n && g.nnz() == self.nnz && x.len() == self.d.in_features * self.n;
        if ok {
            Ok(())
        } else {
            Err(Error::Shape)
        }
    }

    /// The graph embedding, [hidden]: the mean of the node embeddings. Set by `encode` and `forward`.
    pub fn pooled(&self) -> &[f32] {
        self.pooled
    }

    /// The class logits, [classes]. Set by `forward`.
    pub fn logits(&self) -> &[f32] {
        self.logits
    }

    /// The embedding of every node (H_depth), [hidden][n]. Set by `encode` and `forward`.
    pub fn last_h(&self) -> &[f32] {
        let hn = self.d.hidden * self.n;
        let s = self.hslot(self.d.depth);
        &self.h[s * hn..(s + 1) * hn]
    }

    /// Where a caller that does its own head (a link head, say) writes the gradient of H_depth [hidden][n] before
    /// `backward_encoder`. Training workspaces only.
    pub fn grad_h_mut(&mut self) -> &mut [f32] {
        self.dh
    }

    /// Input projection, the layers and the mean pooling (no classification head).
    pub fn encode(&mut self, p: &[f32], g: &Graph, x: &[f32]) -> Result<(), Error> {
        self.check(p, g, x)?;
        let (d, n) = (self.d, self.n);
        let (hidden, fin) = (d.hidden, d.in_features);
        let hn = hidden * n;
        // H0 = ReLU(W0 X + b0)
        let (w0, b0) = (&p[d.w0()], &p[d.b0()]);
        for f in 0..hidden {
            for i in 0..n {
                let s: f32 = (0..fin).map(|k| w0[f * fin + k] * x[k * n + i]).sum();
                self.h[f * n + i] = (s + b0[f]).max(0.0);
            }
        }
        for l in 1..=d.depth {
            let (prev, out, ai) = (self.hslot(l - 1), self.hslot(l), self.aslot(l));
            let (lo, o, hi) = split_slot(self.h, hn, out);
            let (h0, hp) = (slot(lo, hi, hn, out, 0), slot(lo, hi, hn, out, prev));
            let a = &mut self.a[ai * hn..(ai + 1) * hn];
            // PROPAGATE + SCALE: A = (1 - α) P H^(l-1)
            if d.attention {
                let alpha = &mut self.alpha[ai * g.nnz()..(ai + 1) * g.nnz()];
                attention::forward(g, hp, &p[d.att(l)], hidden, a, alpha, self.scratch);
            } else {
                g.spmm(hp, hidden, a);
            }
            a.iter_mut().for_each(|v| *v *= 1.0 - ALPHA);
            // TRANSFORM + IDENTITY MAPPING + RELU, B = α H0 on the fly
            let (b, w1, w2) = (beta(l), &p[d.w1(l)], &p[d.w2(l)]);
            for f in 0..hidden {
                for i in 0..n {
                    let t: f32 = (0..hidden).map(|k| w1[f * hidden + k] * a[k * n + i] + w2[f * hidden + k] * ALPHA * h0[k * n + i]).sum();
                    o[f * n + i] = ((1.0 - b) * (a[f * n + i] + ALPHA * h0[f * n + i]) + b * t).max(0.0);
                }
            }
        }
        let last = self.hslot(d.depth) * hn;
        for f in 0..hidden {
            self.pooled[f] = self.h[last + f * n..last + (f + 1) * n].iter().sum::<f32>() / n as f32;
        }
        Ok(())
    }

    /// `encode`, then logits = Wo · pooled + bo.
    pub fn forward(&mut self, p: &[f32], g: &Graph, x: &[f32]) -> Result<(), Error> {
        self.encode(p, g, x)?;
        let (hidden, wo, bo) = (self.d.hidden, &p[self.d.wo()], &p[self.d.bo()]);
        for c in 0..self.d.classes {
            self.logits[c] = bo[c] + (0..hidden).map(|f| wo[c * hidden + f] * self.pooled[f]).sum::<f32>();
        }
        Ok(())
    }

    /// One training example: `forward`, softmax cross-entropy, backward. Writes every gradient into `grads`
    /// (`params_len`), multiplied by `scale` (1 / the batch size gives the gradient of the mean loss of a batch). Returns the loss and
    /// whether the class was right. With `probes` (`(depth + 1) * hidden * n` floats) the gradient probes are written too: probe 0 is
    /// the whole gradient of H0 (before its ReLU mask), probe l the part layer l adds to it through the initial residual.
    pub fn example_grads(&mut self, p: &[f32], g: &Graph, x: &[f32], label: usize, scale: f32, grads: &mut [f32], probes: Option<&mut [f32]>) -> Result<(f32, bool), Error> {
        if !self.training {
            return Err(Error::Inference);
        }
        if label >= self.d.classes || grads.len() != p.len() {
            return Err(Error::Shape);
        }
        self.forward(p, g, x)?;
        let (n, hidden, classes) = (self.n, self.d.hidden, self.d.classes);
        // softmax cross-entropy: dlogits = softmax - onehot(label)
        self.dlogits.copy_from_slice(self.logits);
        softmax(self.dlogits);
        let loss = -libm::logf(self.dlogits[label].max(1e-12));
        let correct = argmax(self.logits) == label;
        self.dlogits[label] -= 1.0;
        self.dlogits.iter_mut().for_each(|v| *v *= scale);
        // HEAD: dbo = dlogits, dWo = dlogits ⊗ pooled, dpooled = Woᵀ dlogits
        let (wo, bo) = (self.d.wo(), self.d.bo());
        grads[bo].copy_from_slice(self.dlogits);
        for c in 0..classes {
            for f in 0..hidden {
                grads[wo.start + c * hidden + f] = self.dlogits[c] * self.pooled[f];
            }
        }
        for f in 0..hidden {
            self.dpooled[f] = (0..classes).map(|c| p[wo.start + c * hidden + f] * self.dlogits[c]).sum();
        }
        // POOLING: every node gets dpooled / n
        for i in 0..hidden * n {
            self.dh[i] = self.dpooled[i / n] / n as f32;
        }
        self.backward_encoder(p, g, x, grads, probes)?;
        Ok((loss, correct))
    }

    /// The gradients of the input projection and of the layers (the tensors `w0`, `b0`, `w1`, `w2`, `att`; `wo` and `bo` are not touched),
    /// from the gradient of H_depth that is in `grad_h_mut`. After `encode` or `forward` of a training workspace.
    pub fn backward_encoder(&mut self, p: &[f32], g: &Graph, x: &[f32], grads: &mut [f32], mut probes: Option<&mut [f32]>) -> Result<(), Error> {
        self.check(p, g, x)?;
        let (d, n) = (self.d, self.n);
        let (hidden, fin, hn) = (d.hidden, d.in_features, d.hidden * n);
        if !self.training {
            return Err(Error::Inference);
        }
        if grads.len() != p.len() || probes.as_ref().is_some_and(|pr| pr.len() != (d.depth + 1) * hn) {
            return Err(Error::Shape);
        }
        let Workspace { h, a, alpha, dh, dz, da, dh0, scratch, .. } = self;
        dh0.fill(0.0);
        // LAYERS, last to first. `dh` is the gradient of the chain path, `dh0` collects the gradient of H0 from the residual paths.
        for l in (1..=d.depth).rev() {
            let b = beta(l);
            let (hl, hp, h0, al) = (&h[l * hn..(l + 1) * hn], &h[(l - 1) * hn..l * hn], &h[..hn], &a[(l - 1) * hn..l * hn]);
            // RELU MASK: dZ = dH ⊙ 1[H^(l) > 0]
            for i in 0..hn {
                dz[i] = if hl[i] <= 0.0 { 0.0 } else { dh[i] };
            }
            let (w1, w2) = (&p[d.w1(l)], &p[d.w2(l)]);
            // INPUT GRADIENTS: dA = (1-β) dZ + β W1ᵀ dZ, dB = (1-β) dZ + β W2ᵀ dZ; the residual path adds α dB to dH0
            for f in 0..hidden {
                for i in 0..n {
                    let t1: f32 = (0..hidden).map(|k| w1[k * hidden + f] * dz[k * n + i]).sum();
                    let t2: f32 = (0..hidden).map(|k| w2[k * hidden + f] * dz[k * n + i]).sum();
                    let z = dz[f * n + i];
                    da[f * n + i] = (1.0 - b) * z + b * t1;
                    let db = ALPHA * ((1.0 - b) * z + b * t2);
                    dh0[f * n + i] += db;
                    if let Some(pr) = probes.as_deref_mut() {
                        pr[l * hn + f * n + i] = db; // PROBE: what layer l adds to dH0
                    }
                }
            }
            // WEIGHT GRADIENTS: dW1 = β dZ Aᵀ, dW2 = β dZ Bᵀ (B = α H0)
            for f in 0..hidden {
                for k in 0..hidden {
                    let s1: f32 = (0..n).map(|i| dz[f * n + i] * al[k * n + i]).sum();
                    let s2: f32 = (0..n).map(|i| dz[f * n + i] * ALPHA * h0[k * n + i]).sum();
                    grads[d.w1(l).start + f * hidden + k] = b * s1;
                    grads[d.w2(l).start + f * hidden + k] = b * s2;
                }
            }
            // CHAIN PATH: dH^(l-1) = (1-α) P̃ dA, written into `dz` (no longer needed), which then becomes `dh`
            da.iter_mut().for_each(|v| *v *= 1.0 - ALPHA);
            if d.attention {
                let alpha = &alpha[(l - 1) * g.nnz()..l * g.nnz()];
                attention::backward(g, hp, &p[d.att(l)], alpha, da, hidden, dz, &mut grads[d.att(l)], scratch);
            } else {
                g.spmm(da, hidden, dz);
            }
            core::mem::swap(dh, dz);
        }
        // H0 MERGE: chain gradient + residual gradients, then the ReLU mask of H0 (into `dh`)
        for i in 0..hn {
            dh[i] += dh0[i];
            if let Some(pr) = probes.as_deref_mut() {
                pr[i] = dh[i]; // PROBE: the whole gradient of H0
            }
            if h[i] <= 0.0 {
                dh[i] = 0.0;
            }
        }
        // INPUT PROJECTION: db0 = Σ_nodes dZ0, dW0 = dZ0 Xᵀ
        for f in 0..hidden {
            grads[d.b0().start + f] = dh[f * n..(f + 1) * n].iter().sum();
            for k in 0..fin {
                grads[d.w0().start + f * fin + k] = (0..n).map(|i| dh[f * n + i] * x[k * n + i]).sum();
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec;
    use std::vec::Vec;

    fn dims(attention: bool) -> Dims {
        Dims { in_features: 4, hidden: 5, depth: 3, classes: 3, attention }
    }

    /// The path 0-1-2-3-4 plus the edges 0-4 and 1-3: CSR with the self loops, normalized.
    fn graph() -> (Vec<u32>, Vec<u32>, Vec<f32>) {
        let edges = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 4), (1, 3)];
        let rows: Vec<Vec<u32>> = (0..5u32)
            .map(|i| {
                let mut r: Vec<u32> = edges.iter().filter_map(|&(a, b)| if a == i { Some(b) } else if b == i { Some(a) } else { None }).collect();
                r.push(i);
                r.sort();
                r
            })
            .collect();
        let row_ptr = core::iter::once(0).chain(rows.iter().scan(0, |e, r| { *e += r.len() as u32; Some(*e) })).collect::<Vec<u32>>();
        let col: Vec<u32> = rows.concat();
        let mut val = vec![0.0; col.len()];
        normalize(&row_ptr, &col, &mut val);
        (row_ptr, col, val)
    }

    fn params(d: &Dims) -> Vec<f32> {
        (0..d.params_len()).map(|i| (((i * 7919) % 211) as f32 / 211.0 - 0.5) * 0.8).collect()
    }

    fn x(d: &Dims, n: usize) -> Vec<f32> {
        (0..d.in_features * n).map(|i| ((i * 31) % 17) as f32 / 17.0).collect()
    }

    fn loss(d: &Dims, p: &[f32], g: &Graph, x: &[f32], label: usize) -> f32 {
        let mut buf = vec![0.0; workspace_len(d, g.n, g.nnz(), false)];
        let mut ws = Workspace::new(*d, g.n, g.nnz(), false, &mut buf).unwrap();
        ws.forward(p, g, x).unwrap();
        let mut probs = [0.0; 3];
        probs.copy_from_slice(ws.logits());
        softmax(&mut probs);
        -libm::logf(probs[label])
    }

    #[test]
    fn gradients_match_finite_differences() {
        for attention in [false, true] {
            let d = dims(attention);
            let (rp, col, val) = graph();
            let g = Graph::new(&rp, &col, &val).unwrap();
            let (p, x) = (params(&d), x(&d, g.n));
            let mut buf = vec![0.0; workspace_len(&d, g.n, g.nnz(), true)];
            let mut grads = vec![0.0; d.params_len()];
            let mut probes = vec![0.0; (d.depth + 1) * d.hidden * g.n];
            let mut ws = Workspace::new(d, g.n, g.nnz(), true, &mut buf).unwrap();
            let (l, _) = ws.example_grads(&p, &g, &x, 1, 1.0, &mut grads, Some(&mut probes)).unwrap();
            assert!((l - loss(&d, &p, &g, &x, 1)).abs() < 1e-5);
            assert!(probes.iter().any(|v| *v != 0.0));
            let eps = 1e-3;
            for i in (0..p.len()).step_by(3) {
                let at = |delta: f32| {
                    let mut q = p.clone();
                    q[i] += delta;
                    loss(&d, &q, &g, &x, 1)
                };
                let num = (at(eps) - at(-eps)) / (2.0 * eps);
                assert!((num - grads[i]).abs() < 2e-3 + 0.05 * num.abs(), "attention {attention}, param {i}: numeric {num}, analytic {}", grads[i]);
            }
        }
    }

    #[test]
    fn inference_and_training_buffers_agree_and_the_small_one_is_small() {
        for attention in [false, true] {
            let d = dims(attention);
            let (rp, col, val) = graph();
            let g = Graph::new(&rp, &col, &val).unwrap();
            let (p, x) = (params(&d), x(&d, g.n));
            let run = |training: bool| {
                let mut buf = vec![0.0; workspace_len(&d, g.n, g.nnz(), training)];
                let mut ws = Workspace::new(d, g.n, g.nnz(), training, &mut buf).unwrap();
                ws.forward(&p, &g, &x).unwrap();
                (ws.logits().to_vec(), ws.last_h().to_vec())
            };
            assert_eq!(run(true), run(false));
            assert!(workspace_len(&d, g.n, g.nnz(), false) * 2 < workspace_len(&d, g.n, g.nnz(), true));
        }
    }

    #[test]
    fn errors() {
        let d = dims(false);
        let (rp, col, val) = graph();
        let g = Graph::new(&rp, &col, &val).unwrap();
        let (p, x) = (params(&d), x(&d, g.n));
        let need = workspace_len(&d, g.n, g.nnz(), false);
        assert_eq!(Workspace::new(d, g.n, g.nnz(), false, &mut vec![0.0; need - 1]).err(), Some(Error::Buffer));
        let mut buf = vec![0.0; need];
        let mut ws = Workspace::new(d, g.n, g.nnz(), false, &mut buf).unwrap();
        assert_eq!(ws.forward(&p[1..], &g, &x), Err(Error::Shape));
        let mut grads = vec![0.0; p.len()];
        assert_eq!(ws.example_grads(&p, &g, &x, 0, 1.0, &mut grads, None).err(), Some(Error::Inference));
        assert!(Graph::new(&[0, 1], &[3], &[1.0]).is_err(), "column outside the graph");
        assert!(Graph::new(&[], &[], &[]).is_err(), "no node");
    }

    #[test]
    fn the_c_abi_gives_the_same_numbers() {
        let d = dims(true);
        let (rp, col, val) = graph();
        let g = Graph::new(&rp, &col, &val).unwrap();
        let (p, x) = (params(&d), x(&d, g.n));
        let mut work = vec![0.0f32; ffi::gcnii_workspace_len(&d, g.n, g.nnz(), true)];
        let (mut logits, mut emb, mut grads, mut l) = ([0.0f32; 3], [0.0f32; 5], vec![0.0f32; p.len()], 0.0f32);
        unsafe {
            let r = ffi::gcnii_forward(&d, p.as_ptr(), rp.as_ptr(), g.n, col.as_ptr(), val.as_ptr(), x.as_ptr(), work.as_mut_ptr(), work.len(), logits.as_mut_ptr(), emb.as_mut_ptr());
            assert_eq!(r, 0);
            let r = ffi::gcnii_example_grads(&d, p.as_ptr(), rp.as_ptr(), g.n, col.as_ptr(), val.as_ptr(), x.as_ptr(), work.as_mut_ptr(), work.len(), 1, 1.0, grads.as_mut_ptr(), &mut l);
            assert_eq!(r, 0);
        }
        assert!((l - loss(&d, &p, &g, &x, 1)).abs() < 1e-5);
        assert!(grads.iter().any(|v| *v != 0.0));
        assert!(emb.iter().any(|v| *v != 0.0));
    }
}
