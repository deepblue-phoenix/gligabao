//! The global branch of GraphGPS: multi-head scaled dot-product self-attention over all the nodes of the graph (one graph per
//! workspace, so no mask is needed). Q, K, V, O are [hidden][n]; head `t` owns the features `t*dk..(t+1)*dk`, `dk = hidden / heads`.
//! It works one query at a time: a softmax row is `n` floats, and the backward recomputes it, so memory is O(n) besides Q, K, V.

/// O = softmax(Qᵀ K / √dk) V per head. `row`: `n` floats of scratch.
pub fn forward(q: &[f32], k: &[f32], v: &[f32], hidden: usize, heads: usize, n: usize, o: &mut [f32], row: &mut [f32]) {
    let dk = hidden / heads;
    let scale = 1.0 / libm::sqrtf(dk as f32);
    for t in 0..heads {
        let feats = t * dk..(t + 1) * dk;
        for i in 0..n {
            probabilities(q, k, feats.clone(), n, i, scale, row);
            for c in feats.clone() {
                o[c * n + i] = (0..n).map(|j| row[j] * v[c * n + j]).sum();
            }
        }
    }
}

/// The attention weights of query `i` over all the nodes, into `row`.
fn probabilities(q: &[f32], k: &[f32], feats: core::ops::Range<usize>, n: usize, i: usize, scale: f32, row: &mut [f32]) {
    for j in 0..n {
        row[j] = scale * feats.clone().map(|c| q[c * n + i] * k[c * n + j]).sum::<f32>();
    }
    let max = row[..n].iter().cloned().fold(f32::MIN, f32::max);
    row[..n].iter_mut().for_each(|s| *s = libm::expf(*s - max));
    let sum: f32 = row[..n].iter().sum();
    row[..n].iter_mut().for_each(|s| *s /= sum);
}

/// Gradients dQ, dK, dV (overwritten) from dO. `rows`: `2 * n` floats of scratch.
pub fn backward(
    q: &[f32], k: &[f32], v: &[f32], d_o: &[f32], hidden: usize, heads: usize, n: usize, dq: &mut [f32], dk_: &mut [f32], dv: &mut [f32],
    rows: &mut [f32],
) {
    let dk = hidden / heads;
    let scale = 1.0 / libm::sqrtf(dk as f32);
    dq.fill(0.0);
    dk_.fill(0.0);
    dv.fill(0.0);
    let (p, dp) = rows.split_at_mut(n);
    for t in 0..heads {
        let feats = t * dk..(t + 1) * dk;
        for i in 0..n {
            probabilities(q, k, feats.clone(), n, i, scale, p);
            // dP_j = dO_i · V_j; dS_j = P_j (dP_j - Σ P dP)
            for j in 0..n {
                dp[j] = feats.clone().map(|c| d_o[c * n + i] * v[c * n + j]).sum();
            }
            let dot: f32 = (0..n).map(|j| p[j] * dp[j]).sum();
            for j in 0..n {
                let ds = scale * p[j] * (dp[j] - dot);
                for c in feats.clone() {
                    dq[c * n + i] += ds * k[c * n + j];
                    dk_[c * n + j] += ds * q[c * n + i];
                    dv[c * n + j] += p[j] * d_o[c * n + i];
                }
            }
        }
    }
}
