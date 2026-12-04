//! Link prediction on the node embeddings: the link head and the cosine scorer.
//!
//! The head is `hidden` weights and a bias. It scores a pair of nodes from their embeddings normalized to unit length (`unit_columns`):
//! logit = w · (û_u ⊙ û_v) + b. It starts as a scaled cosine scorer (`init_link_head`), so training starts from the cosine method.
//! Pure functions on slices: each model's `Workspace::link_grads` calls `loss_and_grads` with its own buffers.

use super::rng::Rng;

/// The initial weight of the link head.
pub const LINK_INIT_SCALE: f32 = 6.0;

/// Every weight `LINK_INIT_SCALE` plus a little noise, bias `-LINK_INIT_SCALE / 2`. `head`: `hidden + 1` floats.
pub fn init_link_head(rng: &mut Rng, head: &mut [f32]) {
    let hidden = head.len() - 1;
    head[..hidden].iter_mut().for_each(|w| *w = LINK_INIT_SCALE + rng.normal() * 0.1);
    head[hidden] = -LINK_INIT_SCALE / 2.0;
}

/// Every column of the [hidden][n] matrix `h` scaled to unit length into `out`; a zero column stays zero.
pub fn unit_columns(h: &[f32], hidden: usize, n: usize, out: &mut [f32]) {
    for j in 0..n {
        let norm = libm::sqrtf((0..hidden).map(|f| h[f * n + j] * h[f * n + j]).sum());
        for f in 0..hidden {
            out[f * n + j] = if norm > 0.0 { h[f * n + j] / norm } else { 0.0 };
        }
    }
}

/// The link logit of the nodes u and v: `head` (hidden weights, then the bias) on the unit embeddings `unit_h` ([hidden][n]).
pub fn pair_logit(head: &[f32], unit_h: &[f32], n: usize, u: usize, v: usize) -> f32 {
    let hidden = head.len() - 1;
    head[hidden] + (0..hidden).map(|f| head[f] * unit_h[f * n + u] * unit_h[f * n + v]).sum::<f32>()
}

fn sigmoid(z: f32) -> f32 {
    1.0 / (1.0 + libm::expf(-z))
}

/// The probability of a link between u and v: sigmoid of `pair_logit`.
pub fn link_probability(head: &[f32], unit_h: &[f32], n: usize, u: usize, v: usize) -> f32 {
    sigmoid(pair_logit(head, unit_h, n, u, v))
}

/// Cosine similarity of the columns `a` and `b` of a [hidden][n] matrix (0 when one is a zero vector).
pub fn cosine(h: &[f32], n: usize, hidden: usize, a: usize, b: usize) -> f32 {
    let (dot, na, nb) = (0..hidden).fold((0.0f32, 0.0f32, 0.0f32), |(d, x, y), f| {
        let (p, q) = (h[f * n + a], h[f * n + b]);
        (d + p * q, x + p * p, y + q * q)
    });
    if na > 0.0 && nb > 0.0 {
        dot / (libm::sqrtf(na) * libm::sqrtf(nb))
    } else {
        0.0
    }
}

fn bce_with_logit(z: f32, y: f32) -> f32 {
    z.max(0.0) - z * y + libm::log1pf(libm::expf(-z.abs()))
}

/// The link loss of one graph and its gradient with respect to the node embeddings. `raw`: the [hidden][n] embeddings of the encoder; `head`
/// and `pairs` as in `LinkTask`. Mean binary cross-entropy of the pairs, every gradient multiplied by `scale`. Writes the gradient of the
/// head into `head_grads` (`hidden + 1`) and the gradient of `raw` into `draw` ([hidden][n]); `unit` and `dunit` ([hidden][n]) are scratch.
/// Returns the loss and how many pairs were right (logit > 0 for a link).
#[allow(clippy::too_many_arguments)]
pub fn loss_and_grads(
    head: &[f32], raw: &[f32], hidden: usize, n: usize, pairs: &[(usize, usize, f32)], scale: f32, unit: &mut [f32], dunit: &mut [f32],
    draw: &mut [f32], head_grads: &mut [f32],
) -> (f32, usize) {
    let m = pairs.len() as f32;
    unit_columns(raw, hidden, n, unit);
    dunit.fill(0.0);
    head_grads.fill(0.0);
    let (mut loss, mut correct) = (0.0, 0);
    for &(u, v, y) in pairs {
        let z = pair_logit(head, unit, n, u, v);
        let dz = (sigmoid(z) - y) / m * scale;
        for f in 0..hidden {
            head_grads[f] += dz * unit[f * n + u] * unit[f * n + v];
            dunit[f * n + u] += dz * head[f] * unit[f * n + v];
            dunit[f * n + v] += dz * head[f] * unit[f * n + u];
        }
        head_grads[hidden] += dz;
        loss += bce_with_logit(z, y) / m;
        correct += usize::from((z > 0.0) == (y > 0.5));
    }
    // back through the normalization: dh = (dĥ - ĥ (ĥ · dĥ)) / |h|, per node
    for j in 0..n {
        let norm = libm::sqrtf((0..hidden).map(|f| raw[f * n + j] * raw[f * n + j]).sum());
        let dot: f32 = (0..hidden).map(|f| unit[f * n + j] * dunit[f * n + j]).sum();
        for f in 0..hidden {
            let i = f * n + j;
            draw[i] = if norm > 0.0 { (dunit[i] - unit[i] * dot) / norm } else { 0.0 };
        }
    }
    (loss, correct)
}

/// Checks the shapes of a link example: the head, its gradient and the pairs (at least one, nodes `< n`).
pub fn shapes_ok(head: &[f32], head_grads: &[f32], pairs: &[(usize, usize, f32)], hidden: usize, n: usize) -> bool {
    head.len() == hidden + 1 && head_grads.len() == hidden + 1 && !pairs.is_empty() && pairs.iter().all(|&(u, v, _)| u < n && v < n)
}
