//! The work buffer and the passes of GraphGPS: the RWSE input, the input projection H0, then per layer the GCNII* layer (local) and the block
//! (global attention + LayerNorm + FFN), the mean pooling, the head, and their backward.

use super::block;
use super::Metrics;
use super::dims::{Dims, K};
use super::rwse;
use crate::common::buf::{slot, split_slot, take};
use crate::common::error::Error;
use crate::common::graph::Graph;
use crate::common::input::{Gradients, Input, LinkGradients, LinkTask};
use crate::common::layer;
use crate::common::link;
use crate::common::math::{beta, ALPHA};
use crate::common::metrics::{since, tick, Clock};


/// Floats of the work buffer, for `layers` kept layers of a graph of `n` nodes: (per layer, the RWSE input and its hidden layer, scratch).
/// Scratch holds two rows of `n` (the softmax rows, the walk of the RWSE) and, when `training`, the gradients of the block.
fn buffers(d: &Dims, layers: usize, n: usize, training: bool) -> (usize, usize, usize) {
    (layers * block::kept(d, n), (K + d.hidden) * n, 2 * n + if training { block::backward_scratch(d, n) } else { 0 })
}


/// How the work buffer is divided, in floats.
struct Sizes {
    h: usize,
    a: usize,
    pooled: usize,
    logits: usize,
    // training only
    dh: usize,
    dz: usize,
    da: usize,
    dh0: usize,
    dlogits: usize,
    dpooled: usize,
    // the kept floats of the layers, the RWSE input, the scratch (`buffers`)
    gps_layer: usize,
    gps_global: usize,
    gps_scratch: usize,
}

impl Sizes {
    /// With `training` every layer keeps its H, A and block floats for the backward pass; without it the layers share 3 H, 1 A and 1 block.
    fn new(d: &Dims, n: usize, training: bool) -> Sizes {
        let hn = d.hidden * n;
        let (layers, h_slots) = if training { (d.depth, d.depth + 1) } else { (1, 3) };
        let t = |v: usize| if training { v } else { 0 };
        let (gps_layer, gps_global, gps_scratch) = buffers(d, layers, n, training);
        Sizes {
            h: h_slots * hn,
            a: layers * hn,
            pooled: d.hidden,
            logits: d.classes,
            dh: t(hn),
            dz: t(hn),
            da: t(hn),
            dh0: t(hn),
            dlogits: t(d.classes),
            dpooled: t(d.hidden),
            gps_layer,
            gps_global,
            gps_scratch,
        }
    }

    fn total(&self) -> usize {
        self.h + self.a + self.pooled + self.logits + self.dh + self.dz + self.da + self.dh0 + self.dlogits + self.dpooled + self.gps_layer + self.gps_global + self.gps_scratch
    }
}

/// Floats of work buffer for a graph of `n` nodes (`nnz`, the entries of the graph, is not used by the sizes; it is there so that the
/// models are called alike).
pub fn workspace_len(d: &Dims, n: usize, _nnz: usize, training: bool) -> usize {
    Sizes::new(d, n, training).total()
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
    pub(crate) pooled: &'a mut [f32],
    pub(crate) logits: &'a mut [f32],
    pub(crate) dh: &'a mut [f32],
    pub(crate) dz: &'a mut [f32],
    pub(crate) da: &'a mut [f32],
    pub(crate) dh0: &'a mut [f32],
    pub(crate) dlogits: &'a mut [f32],
    pub(crate) dpooled: &'a mut [f32],
    pub(crate) metrics: Option<Metrics>,
    pub(crate) clock: Option<Clock>,
    pub(crate) gps_layer: &'a mut [f32],
    pub(crate) gps_global: &'a mut [f32],
    pub(crate) gps_scratch: &'a mut [f32],
}

impl<'a> Workspace<'a> {
    /// Carves `buf` (at least `workspace_len` floats; the content does not matter). `training` keeps what the backward pass needs.
    pub fn new(d: Dims, n: usize, nnz: usize, training: bool, buf: &'a mut [f32]) -> Result<Workspace<'a>, Error> {
        let s = Sizes::new(&d, n, training);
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
            pooled: take(b, s.pooled),
            logits: take(b, s.logits),
            dh: take(b, s.dh),
            dz: take(b, s.dz),
            da: take(b, s.da),
            dh0: take(b, s.dh0),
            dlogits: take(b, s.dlogits),
            dpooled: take(b, s.dpooled),
            metrics: None,
            clock: None,
            gps_layer: take(b, s.gps_layer),
            gps_global: take(b, s.gps_global),
            gps_scratch: take(b, s.gps_scratch),
        })
    }

    /// Turns the metrics on (a fresh `Metrics`) for the passes that follow. With a `clock` the passes are also timed, with its two calls
    /// at the start and the end of `encode` and `backward_encoder`; without one there is no timing.
    pub fn enable_metrics(&mut self, clock: Option<Clock>) {
        self.metrics = Some(Metrics::default());
        self.clock = clock;
    }

    /// What was recorded since `enable_metrics`; `None` if the metrics are off.
    pub fn metrics(&self) -> Option<&Metrics> {
        self.metrics.as_ref()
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

    /// RWSE, input projection, the layers and the mean pooling (no classification head).
    pub fn encode(&mut self, input: Input) -> Result<(), Error> {
        let Input { params: p, graph, x } = input;
        let g = &graph;
        self.check(p, g, x)?;
        let t0 = tick(self.metrics.is_some(), self.clock);
        let (d, n) = (self.d, self.n);
        let (hidden, fin) = (d.hidden, d.in_features);
        let hn = hidden * n;
        let (z, ru) = self.gps_global.split_at_mut(K * n);
        rwse::compute(g, z, self.gps_scratch);
        rwse::hidden_layer(&d, p, z, n, ru);
        // H0 = ReLU(W0 X + b0 + the RWSE MLP)
        layer::project_input(&p[d.w0()], &p[d.b0()], x, fin, hidden, n, |f, i| rwse::term(&d, p, ru, n, f, i), &mut self.h[..hn]);
        for l in 1..=d.depth {
            let (prev, out, ai) = (self.hslot(l - 1), self.hslot(l), self.aslot(l));
            let (lo, o, hi) = split_slot(self.h, hn, out);
            let (h0, hp) = (slot(lo, hi, hn, out, 0), slot(lo, hi, hn, out, prev));
            let a = &mut self.a[ai * hn..(ai + 1) * hn];
            // LOCAL BRANCH, the GCNII* layer. PROPAGATE + SCALE: A = (1 - α) Â H^(l-1)
            g.spmm(hp, hidden, a);
            a.iter_mut().for_each(|v| *v *= 1.0 - ALPHA);
            // TRANSFORM + IDENTITY MAPPING + RELU, B = α H0 on the fly
            layer::transform(a, h0, &p[d.w1(l)], &p[d.w2(l)], beta(l), hidden, n, o);
            // o was the local branch, it becomes the output of the block (global attention, norm, FFN)
            let per = block::kept(&d, n);
            block::forward(&d, p, l, hp, o, &mut self.gps_layer[ai * per..(ai + 1) * per], n, self.gps_scratch);
        }
        layer::pool(&self.h[self.hslot(d.depth) * hn..], hidden, n, self.pooled);
        self.metrics = self.metrics.map(|m| m.after_encode(&d, n, self.nnz, since(self.clock, t0)));
        Ok(())
    }

    /// `encode`, then logits = Wo · pooled + bo.
    pub fn forward(&mut self, input: Input) -> Result<(), Error> {
        self.encode(input)?;
        let (d, p) = (self.d, input.params);
        d.cls_head().forward(p, self.pooled, self.logits);
        self.metrics = self.metrics.map(|m| m.after_head(&d));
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
        let (n, d) = (self.n, self.d);
        let (loss, correct) = layer::classify_backward(self.logits, label, scale, self.dlogits);
        d.cls_head().backward(p, self.pooled, self.dlogits, out.params, self.dpooled);
        layer::unpool(self.dpooled, d.hidden, n, self.dh);
        self.metrics = self.metrics.map(|m| m.after_head_grads(&d, out.params).after_example(loss, correct));
        self.backward_encoder(input, out)?;
        Ok((loss, correct))
    }

    /// The gradients of the input projection, the RWSE MLP and the layers (every tensor but `wo` and `bo`), from the gradient of H_depth
    /// that is in `grad_h_mut`. After `encode` or `forward` of a training workspace.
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
        let t0 = tick(self.metrics.is_some(), self.clock);
        let Workspace { h, a, dh, dz, da, dh0, gps_layer, gps_global, gps_scratch, .. } = self;
        let per = block::kept(&d, n);
        dh0.fill(0.0);
        // LAYERS, last to first. `dh` is the gradient of the chain path, `dh0` collects the gradient of H0 from the residual paths.
        for l in (1..=d.depth).rev() {
            let (hp, h0, al) = (&h[(l - 1) * hn..l * hn], &h[..hn], &a[(l - 1) * hn..l * hn]);
            // back through the block first; dh becomes the gradient of the local branch, whose ReLU mask is the kept local output
            let kept = &mut gps_layer[(l - 1) * per..l * per];
            block::backward(&d, p, l, hp, kept, dh, grads, gps_scratch, n);
            // RELU MASK, INPUT GRADIENTS, WEIGHT GRADIENTS
            layer::relu_mask(block::local(kept, hidden, n), dh, dz);
            let probe = probes.as_deref_mut().map(|pr| &mut pr[l * hn..(l + 1) * hn]);
            layer::transform_backward(&p[d.w1(l)], &p[d.w2(l)], al, h0, dz, beta(l), hidden, n, da, dh0, probe, grads, d.w1(l), d.w2(l));
            // CHAIN PATH: dH^(l-1) = (1-α) Â dA, written into `dz` (no longer needed), plus what reaches the input through the block
            da.iter_mut().for_each(|v| *v *= 1.0 - ALPHA);
            g.spmm(da, hidden, dz);
            dz.iter_mut().zip(block::dx(gps_scratch, hidden, n)).for_each(|(g, e)| *g += e);
            core::mem::swap(dh, dz);
        }
        // H0 MERGE: chain gradient + residual gradients, then the ReLU mask of H0 (into `dh`)
        layer::merge_h0(dh, dh0, &h[..hn], probes.as_deref_mut().map(|pr| &mut pr[..hn]));
        // RWSE MLP: the pre-activation of H0 has the gradient `dh`
        let (z, ru) = gps_global.split_at(K * n);
        rwse::backward(&d, p, z, ru, dh, n, grads, dz);
        // INPUT PROJECTION: db0 = Σ_nodes dZ0, dW0 = dZ0 Xᵀ
        layer::project_input_backward(dh, x, fin, hidden, n, grads, d.w0(), d.b0());
        self.metrics = self.metrics.map(|m| m.after_backward(&d, n, self.nnz, grads, since(self.clock, t0)));
        Ok(())
    }

    /// The link loss of one graph (see `common::link`), a training workspace. `pairs`: (u, v, label 0 or 1), at least one. Writes the
    /// gradient of the head into `out.head` and, with `out.encoder` (`params_len`), the gradients of the encoder tensors (see
    /// `backward_encoder`; `wo` and `bo` are not touched). Returns the loss and how many pairs were right.
    pub fn link_grads(&mut self, input: Input, task: LinkTask, scale: f32, out: LinkGradients) -> Result<(f32, usize), Error> {
        let (LinkTask { head, pairs }, LinkGradients { head: head_grads, encoder }) = (task, out);
        let (hidden, n) = (self.d.hidden, self.n);
        if !self.training {
            return Err(Error::Inference);
        }
        if !link::shapes_ok(head, head_grads, pairs, hidden, n) {
            return Err(Error::Shape);
        }
        self.encode(input)?;
        let hn = hidden * n;
        // `dz` and `da` are free until the backward pass: the unit embeddings and their gradient
        let Workspace { h, dh, dz, da, d, .. } = &mut *self;
        let raw = &h[d.depth * hn..(d.depth + 1) * hn];
        let r = link::loss_and_grads(head, raw, hidden, n, pairs, scale, dz, da, dh, head_grads);
        self.metrics = self.metrics.map(|m| m.after_link_head(head_grads));
        if let Some(grads) = encoder {
            self.backward_encoder(input, Gradients { params: grads, probes: None })?;
        }
        Ok(r)
    }
}
