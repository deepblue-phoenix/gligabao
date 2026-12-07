//! The parts of GCNII* that GATII* and GraphGPS also use, as pure kernels on slices (every matrix is [features][nodes], row-major):
//! the input projection, the identity-mapping transform of a layer, the mean pooling, the classification head, and the backward of each.
//! They know nothing of any model's `Dims`, parameter layout or work buffer; the models call them with slices they carve themselves.
//! The propagation of a layer (Â h, graph attention) is *not* here: it is what the models differ in.

use super::math::{argmax, softmax, ALPHA};
use core::ops::Range;

/// H0 = ReLU(W0 X + b0 + extra(f, i)); `extra` is the model's own additive term per feature `f` and node `i` (0 for GCNII*).
pub fn project_input(w0: &[f32], b0: &[f32], x: &[f32], fin: usize, hidden: usize, n: usize, extra: impl Fn(usize, usize) -> f32, h0: &mut [f32]) {
    for f in 0..hidden {
        for i in 0..n {
            let s: f32 = (0..fin).map(|k| w0[f * fin + k] * x[k * n + i]).sum();
            h0[f * n + i] = (s + b0[f] + extra(f, i)).max(0.0);
        }
    }
}

/// `o = ReLU((1-β)(A + α H0) + β (A W1 + α H0 W2))`: the identity mapping on the scaled propagation `a` (already (1-α) P H) and the initial residual.
pub fn transform(a: &[f32], h0: &[f32], w1: &[f32], w2: &[f32], b: f32, hidden: usize, n: usize, o: &mut [f32]) {
    for f in 0..hidden {
        for i in 0..n {
            let t: f32 = (0..hidden).map(|k| w1[f * hidden + k] * a[k * n + i] + w2[f * hidden + k] * ALPHA * h0[k * n + i]).sum();
            o[f * n + i] = ((1.0 - b) * (a[f * n + i] + ALPHA * h0[f * n + i]) + b * t).max(0.0);
        }
    }
}

/// `pooled` = the mean of the node embeddings `h`.
pub fn pool(h: &[f32], hidden: usize, n: usize, pooled: &mut [f32]) {
    for f in 0..hidden {
        pooled[f] = h[f * n..(f + 1) * n].iter().sum::<f32>() / n as f32;
    }
}

/// Where the classification head (`wo` [classes][hidden], then `bo` [classes]) sits in a model's flat parameters (and in its gradients,
/// which have the same layout). The kernels read the head from `params` through it, so no caller slices `wo` and `bo` by hand.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClsHead {
    pub hidden: usize,
    pub classes: usize,
    pub wo: Range<usize>,
    pub bo: Range<usize>,
}

impl ClsHead {
    /// The head whose `wo` starts at `start`; `bo` follows it.
    pub fn at(start: usize, hidden: usize, classes: usize) -> ClsHead {
        let wo = start..start + classes * hidden;
        let bo = wo.end..wo.end + classes;
        ClsHead { hidden, classes, wo, bo }
    }

    /// logits = Wo · pooled + bo.
    pub fn forward(&self, params: &[f32], pooled: &[f32], logits: &mut [f32]) {
        let (wo, bo) = (&params[self.wo.clone()], &params[self.bo.clone()]);
        for c in 0..self.classes {
            logits[c] = bo[c] + (0..self.hidden).map(|f| wo[c * self.hidden + f] * pooled[f]).sum::<f32>();
        }
    }

    /// The head's gradients: dbo = dlogits into `grads[bo]`, dWo = dlogits ⊗ pooled into `grads[wo]`, dpooled = Woᵀ dlogits.
    pub fn backward(&self, params: &[f32], pooled: &[f32], dlogits: &[f32], grads: &mut [f32], dpooled: &mut [f32]) {
        let (hidden, classes) = (self.hidden, self.classes);
        let wo = &params[self.wo.clone()];
        grads[self.bo.clone()].copy_from_slice(dlogits);
        for c in 0..classes {
            for f in 0..hidden {
                grads[self.wo.start + c * hidden + f] = dlogits[c] * pooled[f];
            }
        }
        for f in 0..hidden {
            dpooled[f] = (0..classes).map(|c| wo[c * hidden + f] * dlogits[c]).sum();
        }
    }
}

/// Softmax cross-entropy: `dlogits` = (softmax - onehot(label)) * scale. Returns the loss and whether the class was right.
pub fn classify_backward(logits: &[f32], label: usize, scale: f32, dlogits: &mut [f32]) -> (f32, bool) {
    dlogits.copy_from_slice(logits);
    softmax(dlogits);
    let loss = -libm::logf(dlogits[label].max(1e-12));
    let correct = argmax(logits) == label;
    dlogits[label] -= 1.0;
    dlogits.iter_mut().for_each(|v| *v *= scale);
    (loss, correct)
}

/// Back through the mean pooling: every node gets `dpooled / n`.
pub fn unpool(dpooled: &[f32], hidden: usize, n: usize, dh: &mut [f32]) {
    for i in 0..hidden * n {
        dh[i] = dpooled[i / n] / n as f32;
    }
}

/// dZ = dH ⊙ 1[H > 0].
pub fn relu_mask(h: &[f32], dh: &[f32], dz: &mut [f32]) {
    for i in 0..dz.len() {
        dz[i] = if h[i] <= 0.0 { 0.0 } else { dh[i] };
    }
}

/// Backward of `transform` from `dz` (the gradient before the ReLU): writes dA = (1-β) dZ + β W1ᵀ dZ into `da` (not yet scaled by 1-α),
/// adds the initial-residual gradient α((1-β) dZ + β W2ᵀ dZ) to `dh0` (and writes it to `probe`), and the weight gradients
/// dW1 = β dZ Aᵀ, dW2 = β dZ (α H0)ᵀ into `grads[w1r]`, `grads[w2r]`.
#[allow(clippy::too_many_arguments)]
pub fn transform_backward(
    w1: &[f32], w2: &[f32], a: &[f32], h0: &[f32], dz: &[f32], b: f32, hidden: usize, n: usize, da: &mut [f32], dh0: &mut [f32],
    mut probe: Option<&mut [f32]>, grads: &mut [f32], w1r: Range<usize>, w2r: Range<usize>,
) {
    for f in 0..hidden {
        for i in 0..n {
            let t1: f32 = (0..hidden).map(|k| w1[k * hidden + f] * dz[k * n + i]).sum();
            let t2: f32 = (0..hidden).map(|k| w2[k * hidden + f] * dz[k * n + i]).sum();
            let z = dz[f * n + i];
            da[f * n + i] = (1.0 - b) * z + b * t1;
            let db = ALPHA * ((1.0 - b) * z + b * t2);
            dh0[f * n + i] += db;
            if let Some(pr) = probe.as_deref_mut() {
                pr[f * n + i] = db;
            }
        }
    }
    for f in 0..hidden {
        for k in 0..hidden {
            let s1: f32 = (0..n).map(|i| dz[f * n + i] * a[k * n + i]).sum();
            let s2: f32 = (0..n).map(|i| dz[f * n + i] * ALPHA * h0[k * n + i]).sum();
            grads[w1r.start + f * hidden + k] = b * s1;
            grads[w2r.start + f * hidden + k] = b * s2;
        }
    }
}

/// The H0 merge: `dh += dh0` (chain gradient + residual gradients), written to `probe` when given (the whole gradient of H0), then the ReLU mask of H0.
pub fn merge_h0(dh: &mut [f32], dh0: &[f32], h0: &[f32], mut probe: Option<&mut [f32]>) {
    for i in 0..dh.len() {
        dh[i] += dh0[i];
        if let Some(pr) = probe.as_deref_mut() {
            pr[i] = dh[i];
        }
        if h0[i] <= 0.0 {
            dh[i] = 0.0;
        }
    }
}

/// Backward of `project_input`: db0 = Σ_nodes dZ0, dW0 = dZ0 Xᵀ, from `dz0` ([hidden][n], masked).
pub fn project_input_backward(dz0: &[f32], x: &[f32], fin: usize, hidden: usize, n: usize, grads: &mut [f32], w0: Range<usize>, b0: Range<usize>) {
    for f in 0..hidden {
        grads[b0.start + f] = dz0[f * n..(f + 1) * n].iter().sum();
        for k in 0..fin {
            grads[w0.start + f * fin + k] = (0..n).map(|i| dz0[f * n + i] * x[k * n + i]).sum();
        }
    }
}
