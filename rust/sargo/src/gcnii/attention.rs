//! Graph attention for the GATII* variant: the propagation matrix P̃ of GCNII* is replaced by learned attention weights (GAT, Veličković
//! et al., ICLR 2018, one head) over the same neighbourhoods (the neighbours of a node and the node itself, `Graph::rows`).
//!
//!   s_j  = a_srcᵀ h_j,   d_i = a_dstᵀ h_i
//!   e_ij = LeakyReLU(d_i + s_j)                  for every j in the neighbourhood of i
//!   α_ij = softmax_j(e_ij)
//!   out_i = Σ_j α_ij h_j
//!
//! `a` is one tensor of `2 * hidden` values: a_src, then a_dst. The attention weights α are stored per node in the order of `Graph::rows`, flat.
//! H is [hidden][n] row-major, like everywhere in the model.

use super::graph::Graph;
use super::math::softmax;

const LEAKY_SLOPE: f32 = 0.2;

fn leaky(u: f32) -> f32 {
    if u > 0.0 {
        u
    } else {
        LEAKY_SLOPE * u
    }
}

/// (a_srcᵀ h_j for every node j, a_dstᵀ h_i for every node i).
fn scores(h: &[f32], a: &[f32], hidden: usize, n: usize) -> (Vec<f32>, Vec<f32>) {
    let dot = |part: &[f32]| -> Vec<f32> {
        (0..n)
            .map(|j| (0..hidden).map(|f| part[f] * h[f * n + j]).sum())
            .collect()
    };
    (dot(&a[..hidden]), dot(&a[hidden..]))
}

/// Returns (out [hidden][n], α flat in the order of `g.rows`).
pub fn forward(g: &Graph, h: &[f32], a: &[f32], hidden: usize) -> (Vec<f32>, Vec<f32>) {
    let n = g.n;
    let (src, dst) = scores(h, a, hidden, n);
    let alpha: Vec<f32> = g
        .rows
        .iter()
        .enumerate()
        .flat_map(|(i, row)| {
            let e: Vec<f32> = row.iter().map(|&(j, _)| leaky(dst[i] + src[j])).collect();
            softmax(&e)
        })
        .collect();
    let mut out = vec![0.0f32; hidden * n];
    let mut k = 0;
    for (i, row) in g.rows.iter().enumerate() {
        for &(j, _) in row {
            for f in 0..hidden {
                out[f * n + i] += alpha[k] * h[f * n + j];
            }
            k += 1;
        }
    }
    (out, alpha)
}

/// Backward of `forward`. `dout`: gradient of the output [hidden][n]. Returns (dH, da) with `da` shaped like `a`.
pub fn backward(g: &Graph, h: &[f32], a: &[f32], alpha: &[f32], dout: &[f32], hidden: usize) -> (Vec<f32>, Vec<f32>) {
    let n = g.n;
    let (src, dst) = scores(h, a, hidden, n);
    let mut dh = vec![0.0f32; hidden * n];
    let mut dsrc = vec![0.0f32; n];
    let mut ddst = vec![0.0f32; n];
    let mut k = 0;
    for (i, row) in g.rows.iter().enumerate() {
        let alphas = &alpha[k..k + row.len()];
        // dα_ij = dout_i · h_j, and the value path dH_j += α_ij dout_i
        let dalpha: Vec<f32> = row
            .iter()
            .zip(alphas)
            .map(|(&(j, _), al)| {
                (0..hidden)
                    .map(|f| {
                        dh[f * n + j] += al * dout[f * n + i];
                        dout[f * n + i] * h[f * n + j]
                    })
                    .sum()
            })
            .collect();
        // softmax: de_ij = α_ij (dα_ij - Σ_k α_ik dα_ik)
        let mean: f32 = alphas.iter().zip(&dalpha).map(|(al, d)| al * d).sum();
        for (idx, &(j, _)) in row.iter().enumerate() {
            let slope = if dst[i] + src[j] > 0.0 { 1.0 } else { LEAKY_SLOPE };
            let dz = alphas[idx] * (dalpha[idx] - mean) * slope;
            ddst[i] += dz;
            dsrc[j] += dz;
        }
        k += row.len();
    }
    // through s_j = a_srcᵀ h_j and d_i = a_dstᵀ h_i
    let mut da = vec![0.0f32; 2 * hidden];
    for f in 0..hidden {
        for j in 0..n {
            da[f] += dsrc[j] * h[f * n + j];
            da[hidden + f] += ddst[j] * h[f * n + j];
            dh[f * n + j] += dsrc[j] * a[f] + ddst[j] * a[hidden + f];
        }
    }
    (dh, da)
}
