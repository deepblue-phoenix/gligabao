//! Random Walk Structural Encoding: RWSE_i = [(P¹)_ii, ..., (P^K)_ii], the probabilities that a walk from node i is back at i after
//! 1..K steps, P = D⁻¹A (A without the self loops of `Graph`; an isolated node has a zero row). Never a dense P^k: for each node the
//! walk is a vector of `n` floats pushed through the sparse P `K` times.
//!
//! The RWSE is data, not a parameter: it is standardized per step over the nodes of the graph (zero mean, unit variance; what the
//! BatchNorm of the reference implementation does) and then goes through the learned MLP of `dims::rwse_tensors`, so it has no
//! gradient of its own.

use super::dims::{rwse_tensors, Dims, K};
use super::ops::{linear, linear_back_acc, weight_grad};
use crate::common::graph::Graph;

/// The standardized RWSE of `g` into `z` ([K][n]). `rows`: `2 * n` floats of scratch.
pub fn compute(g: &Graph, z: &mut [f32], rows: &mut [f32]) {
    returns(g, z, rows);
    standardize(z, g.n);
}

/// The raw return probabilities `(P^k)_ii` of `g` into `z` ([K][n], row `k` is step `k + 1`), before the standardization.
/// `rows`: `2 * n` floats of scratch.
pub fn returns(g: &Graph, z: &mut [f32], rows: &mut [f32]) {
    let n = g.n;
    let (u, next) = rows.split_at_mut(n);
    let next = &mut next[..n];
    let degree = |r: usize| g.row(r).filter(|&e| g.col[e] as usize != r).count();
    for i in 0..n {
        u.fill(0.0);
        u[i] = 1.0;
        for k in 0..K {
            next.fill(0.0);
            for r in (0..n).filter(|&r| u[r] != 0.0) {
                let w = u[r] / degree(r).max(1) as f32;
                g.row(r).map(|e| g.col[e] as usize).filter(|&c| c != r).for_each(|c| next[c] += w);
            }
            u.copy_from_slice(next);
            z[k * n + i] = u[i];
        }
    }
}

/// Standardizes every row of `z` ([K][n]) over the nodes: zero mean, unit variance.
pub fn standardize(z: &mut [f32], n: usize) {
    for k in 0..K {
        let row = &mut z[k * n..(k + 1) * n];
        let mean = row.iter().sum::<f32>() / n as f32;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n as f32;
        let inv = 1.0 / libm::sqrtf(var + 1e-5);
        row.iter_mut().for_each(|v| *v = (*v - mean) * inv);
    }
}

/// The hidden layer of the MLP: `ru = ReLU(W1 z + b1)`, [hidden][n].
pub fn hidden_layer(d: &Dims, p: &[f32], z: &[f32], n: usize, ru: &mut [f32]) {
    let t = rwse_tensors(d);
    linear(&p[t.w1], d.hidden, K, z, n, Some(&p[t.b1]), ru);
    ru.iter_mut().for_each(|v| *v = v.max(0.0));
}

/// Row `f`, node `i` of the MLP output `W2 ru + b2`: what is added to the input projection of H0.
pub fn term(d: &Dims, p: &[f32], ru: &[f32], n: usize, f: usize, i: usize) -> f32 {
    let t = rwse_tensors(d);
    let w2 = &p[t.w2];
    p[t.b2][f] + (0..d.hidden).map(|k| w2[f * d.hidden + k] * ru[k * n + i]).sum::<f32>()
}

/// Gradients of the MLP from the gradient of the pre-activation of H0 (`dpre`, [hidden][n], already masked by the ReLU of H0).
/// `tmp`: `hidden * n` floats of scratch.
pub fn backward(d: &Dims, p: &[f32], z: &[f32], ru: &[f32], dpre: &[f32], n: usize, grads: &mut [f32], tmp: &mut [f32]) {
    let (t, h) = (rwse_tensors(d), d.hidden);
    // dW2, db2; dru = W2ᵀ dpre ⊙ 1[ru > 0]; dW1, db1
    weight_grad(dpre, h, ru, h, n, grads, t.w2.clone(), Some(t.b2));
    tmp.fill(0.0);
    linear_back_acc(&p[t.w2], h, h, dpre, n, tmp);
    tmp.iter_mut().zip(ru).for_each(|(g, r)| *g = if *r > 0.0 { *g } else { 0.0 });
    weight_grad(tmp, h, z, K, n, grads, t.w1, Some(t.b1));
}
