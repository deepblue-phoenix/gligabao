//! The work buffer and the passes both models share: the input projection H0, the layers, the mean pooling, the head, and their backward.
//! What differs between the models is only the propagation of a layer (`gcnii::propagate` / `gatii::propagate`, and their backward) and the
//! tensors and buffers of GATII* attention, and GraphGPS' extra steps (its RWSE input and, after the GCNII* step of every layer, its
//! global attention + norm + FFN block); those are dispatched on `Dims::kind`.

use super::dispatch::Layer;
use super::{argmax, beta, dispatch, softmax, Dims, Error, Gradients, Graph, Input, Kind, ALPHA};
use crate::graphgps::{self, block, rwse};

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
    // GATII* attention: the scratch of its forward and backward (0 for GCNII*). Its alpha is the field above.
    scratch: usize,
    // GraphGPS (0 for the other models): the kept floats of the layers, the RWSE input, the scratch (`graphgps::buffers`)
    gps_layer: usize,
    gps_global: usize,
    gps_scratch: usize,
}

impl Sizes {
    /// With `training` every layer keeps its H, A and α for the backward pass; without it the layers share 3 H, 1 A and 1 α: the memory
    /// of an inference is about `4 * hidden * n`, whatever the depth.
    fn new(d: &Dims, n: usize, nnz: usize, training: bool) -> Sizes {
        let hn = d.hidden * n;
        let (layers, h_slots) = if training { (d.depth, d.depth + 1) } else { (1, 3) };
        let t = |v: usize| if training { v } else { 0 };
        let (alpha, scratch) = dispatch::buffers(d, layers, n, nnz);
        let (gps_layer, gps_global, gps_scratch) = dispatch::gps_buffers(d, layers, n, training);
        Sizes {
            h: h_slots * hn,
            a: layers * hn,
            alpha,
            pooled: d.hidden,
            logits: d.classes,
            dh: t(hn),
            dz: t(hn),
            da: t(hn),
            dh0: t(hn),
            dlogits: t(d.classes),
            dpooled: t(d.hidden),
            scratch,
            gps_layer,
            gps_global,
            gps_scratch,
        }
    }

    fn total(&self) -> usize {
        self.h + self.a + self.alpha + self.pooled + self.logits + self.dh + self.dz + self.da + self.dh0 + self.dlogits + self.dpooled + self.scratch + self.gps_layer + self.gps_global + self.gps_scratch
    }
}

/// Floats of work buffer for a graph of `n` nodes and `nnz` entries (`Graph::nnz`: twice the edges plus `n`).
pub fn workspace_len(d: &Dims, n: usize, nnz: usize, training: bool) -> usize {
    Sizes::new(d, n, nnz, training).total()
}

/// Floats of α one layer keeps: `nnz` for GATII*, 0 for GCNII* (which has no α).
fn alpha_per_layer(d: &Dims, g: &Graph) -> usize {
    dispatch::buffers(d, 1, g.n, g.nnz()).0
}

fn take<'a>(buf: &mut &'a mut [f32], len: usize) -> &'a mut [f32] {
    let (head, tail) = core::mem::take(buf).split_at_mut(len);
    *buf = tail;
    head
}

/// A work buffer carved up for one model size and one graph size. Run `encode` or `forward`, then read the results (`pooled`,
/// `logits`, `last_h`) or go on with `example_grads` / `backward_encoder`.
pub struct Workspace<'a> {
    pub(crate) d: Dims,
    pub(crate) n: usize,
    pub(crate) nnz: usize,
    pub(crate) training: bool,
    pub(crate) h: &'a mut [f32],
    pub(crate) a: &'a mut [f32],
    pub(crate) alpha: &'a mut [f32],
    pub(crate) pooled: &'a mut [f32],
    pub(crate) logits: &'a mut [f32],
    pub(crate) dh: &'a mut [f32],
    pub(crate) dz: &'a mut [f32],
    pub(crate) da: &'a mut [f32],
    pub(crate) dh0: &'a mut [f32],
    pub(crate) dlogits: &'a mut [f32],
    pub(crate) dpooled: &'a mut [f32],
    pub(crate) scratch: &'a mut [f32],
    pub(crate) gps_layer: &'a mut [f32],
    pub(crate) gps_global: &'a mut [f32],
    pub(crate) gps_scratch: &'a mut [f32],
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
            gps_layer: take(b, s.gps_layer),
            gps_global: take(b, s.gps_global),
            gps_scratch: take(b, s.gps_scratch),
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
    pub fn encode(&mut self, input: Input) -> Result<(), Error> {
        let Input { params: p, graph, x } = input;
        let g = &graph;
        self.check(p, g, x)?;
        let (d, n) = (self.d, self.n);
        let (hidden, fin) = (d.hidden, d.in_features);
        let hn = hidden * n;
        let gps = d.kind == Kind::GraphGps;
        let (z, ru) = self.gps_global.split_at_mut(if gps { graphgps::K * n } else { 0 });
        if gps {
            rwse::compute(g, z, self.gps_scratch);
            rwse::hidden_layer(&d, p, z, n, ru);
        }
        // H0 = ReLU(W0 X + b0 (+ the RWSE MLP for GraphGPS))
        let (w0, b0) = (&p[d.w0()], &p[d.b0()]);
        for f in 0..hidden {
            for i in 0..n {
                let s: f32 = (0..fin).map(|k| w0[f * fin + k] * x[k * n + i]).sum();
                let r = if gps { rwse::term(&d, p, ru, n, f, i) } else { 0.0 };
                self.h[f * n + i] = (s + b0[f] + r).max(0.0);
            }
        }
        for l in 1..=d.depth {
            let (prev, out, ai) = (self.hslot(l - 1), self.hslot(l), self.aslot(l));
            let (lo, o, hi) = split_slot(self.h, hn, out);
            let (h0, hp) = (slot(lo, hi, hn, out, 0), slot(lo, hi, hn, out, prev));
            let a = &mut self.a[ai * hn..(ai + 1) * hn];
            // PROPAGATE + SCALE: A = (1 - α) P H^(l-1)
            let per = alpha_per_layer(&d, g);
            let alpha = &mut self.alpha[ai * per..(ai + 1) * per];
            dispatch::propagate(&Layer { dims: &d, l, params: p, graph: *g, h: hp }, a, alpha, self.scratch);
            a.iter_mut().for_each(|v| *v *= 1.0 - ALPHA);
            // TRANSFORM + IDENTITY MAPPING + RELU, B = α H0 on the fly
            let (b, w1, w2) = (beta(l), &p[d.w1(l)], &p[d.w2(l)]);
            for f in 0..hidden {
                for i in 0..n {
                    let t: f32 = (0..hidden).map(|k| w1[f * hidden + k] * a[k * n + i] + w2[f * hidden + k] * ALPHA * h0[k * n + i]).sum();
                    o[f * n + i] = ((1.0 - b) * (a[f * n + i] + ALPHA * h0[f * n + i]) + b * t).max(0.0);
                }
            }
            // GraphGPS: o was the local branch, it becomes the output of the block (global attention, norm, FFN)
            if gps {
                let per = graphgps::buffers(&d, 1, n, false).0;
                graphgps::block::forward(&d, p, l, hp, o, &mut self.gps_layer[ai * per..(ai + 1) * per], n, self.gps_scratch);
            }
        }
        let last = self.hslot(d.depth) * hn;
        for f in 0..hidden {
            self.pooled[f] = self.h[last + f * n..last + (f + 1) * n].iter().sum::<f32>() / n as f32;
        }
        Ok(())
    }

    /// `encode`, then logits = Wo · pooled + bo.
    pub fn forward(&mut self, input: Input) -> Result<(), Error> {
        self.encode(input)?;
        let p = input.params;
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
    pub fn example_grads(&mut self, input: Input, label: usize, scale: f32, out: Gradients) -> Result<(f32, bool), Error> {
        let p = input.params;
        if !self.training {
            return Err(Error::Inference);
        }
        if label >= self.d.classes || out.params.len() != p.len() {
            return Err(Error::Shape);
        }
        self.forward(input)?;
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
        out.params[bo].copy_from_slice(self.dlogits);
        for c in 0..classes {
            for f in 0..hidden {
                out.params[wo.start + c * hidden + f] = self.dlogits[c] * self.pooled[f];
            }
        }
        for f in 0..hidden {
            self.dpooled[f] = (0..classes).map(|c| p[wo.start + c * hidden + f] * self.dlogits[c]).sum();
        }
        // POOLING: every node gets dpooled / n
        for i in 0..hidden * n {
            self.dh[i] = self.dpooled[i / n] / n as f32;
        }
        self.backward_encoder(input, out)?;
        Ok((loss, correct))
    }

    /// The gradients of the input projection and of the layers (the tensors `w0`, `b0`, `w1`, `w2`, `att`; `wo` and `bo` are not touched),
    /// from the gradient of H_depth that is in `grad_h_mut`. After `encode` or `forward` of a training workspace.
    pub fn backward_encoder(&mut self, input: Input, out: Gradients) -> Result<(), Error> {
        let Input { params: p, graph, x } = input;
        let g = &graph;
        let Gradients { params: grads, mut probes } = out;
        self.check(p, g, x)?;
        let (d, n) = (self.d, self.n);
        let (hidden, fin, hn) = (d.hidden, d.in_features, d.hidden * n);
        if !self.training {
            return Err(Error::Inference);
        }
        if grads.len() != p.len() || probes.as_ref().is_some_and(|pr| pr.len() != (d.depth + 1) * hn) {
            return Err(Error::Shape);
        }
        let Workspace { h, a, alpha, dh, dz, da, dh0, scratch, gps_layer, gps_global, gps_scratch, .. } = self;
        let gps = d.kind == Kind::GraphGps;
        let per_gps = if gps { graphgps::buffers(&d, 1, n, false).0 } else { 0 };
        dh0.fill(0.0);
        // LAYERS, last to first. `dh` is the gradient of the chain path, `dh0` collects the gradient of H0 from the residual paths.
        for l in (1..=d.depth).rev() {
            let b = beta(l);
            let (hp, h0, al) = (&h[(l - 1) * hn..l * hn], &h[..hn], &a[(l - 1) * hn..l * hn]);
            // GraphGPS: back through the block first; dh becomes the gradient of the local branch, whose ReLU mask is the kept local output
            let kept = &mut gps_layer[(l - 1) * per_gps..l * per_gps];
            if gps {
                block::backward(&d, p, l, hp, kept, dh, grads, gps_scratch, n);
            }
            let hl = if gps { block::local(kept, hidden, n) } else { &h[l * hn..(l + 1) * hn] };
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
            let per = alpha_per_layer(&d, g);
            let alpha = &alpha[(l - 1) * per..l * per];
            dispatch::propagate_backward(&Layer { dims: &d, l, params: p, graph: *g, h: hp }, alpha, da, dz, grads, scratch);
            if gps {
                dz.iter_mut().zip(block::dx(gps_scratch, hidden, n)).for_each(|(g, e)| *g += e);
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
        // RWSE MLP (GraphGPS): the pre-activation of H0 has the gradient `dh`
        if gps {
            let (z, ru) = gps_global.split_at(graphgps::K * n);
            rwse::backward(&d, p, z, ru, dh, n, grads, dz);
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

