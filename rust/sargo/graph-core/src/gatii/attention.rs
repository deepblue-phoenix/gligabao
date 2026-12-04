//! Graph attention of GATII* (GAT, Veličković et al., ICLR 2018, one head): the propagation Â H of GCNII* becomes
//!
//!   s_j  = a_srcᵀ h_j,   d_i = a_dstᵀ h_i
//!   α_ij = softmax_j(LeakyReLU(d_i + s_j))      j over the row i of the graph (its neighbours and itself)
//!   out_i = Σ_j α_ij h_j
//!
//! `a` is `2 * hidden` values: a_src, then a_dst. α is stored flat, in the order of the graph entries. H is [hidden][n].
//! The graph values (Â) are not used. `scratch` is `5 * n` floats (the forward uses the first `2 * n`).

use crate::common::graph::Graph;
use crate::common::math::softmax;

const LEAKY_SLOPE: f32 = 0.2;

fn leaky(u: f32) -> f32 {
    if u > 0.0 {
        u
    } else {
        LEAKY_SLOPE * u
    }
}

fn scores(h: &[f32], a: &[f32], hidden: usize, n: usize, src: &mut [f32], dst: &mut [f32]) {
    for j in 0..n {
        src[j] = (0..hidden).map(|f| a[f] * h[f * n + j]).sum();
        dst[j] = (0..hidden).map(|f| a[hidden + f] * h[f * n + j]).sum();
    }
}

/// What the attention of one layer reads: the graph, H [hidden][n] and the attention vector `a` (`2 * hidden`).
#[derive(Clone, Copy)]
pub struct Attention<'a> {
    pub graph: Graph<'a>,
    pub h: &'a [f32],
    pub a: &'a [f32],
    pub hidden: usize,
}

/// out [hidden][n] and alpha (one value per graph entry).
pub fn forward(at: &Attention, out: &mut [f32], alpha: &mut [f32], scratch: &mut [f32]) {
    let Attention { graph: g, h, a, hidden } = *at;
    let g = &g;
    let n = g.n;
    let (src, rest) = scratch.split_at_mut(n);
    let dst = &mut rest[..n];
    scores(h, a, hidden, n, src, dst);
    out.fill(0.0);
    for i in 0..n {
        let r = g.row(i);
        for e in r.clone() {
            alpha[e] = leaky(dst[i] + src[g.col[e] as usize]);
        }
        softmax(&mut alpha[r.clone()]);
        for e in r {
            let j = g.col[e] as usize;
            for f in 0..hidden {
                out[f * n + i] += alpha[e] * h[f * n + j];
            }
        }
    }
}

/// Backward of `forward`. `dout`: gradient of the output. Writes dH [hidden][n] and da (shaped like `a`).
pub fn backward(at: &Attention, alpha: &[f32], dout: &[f32], dh: &mut [f32], da: &mut [f32], scratch: &mut [f32]) {
    let Attention { graph: g, h, a, hidden } = *at;
    let g = &g;
    let n = g.n;
    let (src, rest) = scratch.split_at_mut(n);
    let (dst, rest) = rest.split_at_mut(n);
    let (dsrc, rest) = rest.split_at_mut(n);
    let (ddst, rest) = rest.split_at_mut(n);
    let dalpha = &mut rest[..n];
    scores(h, a, hidden, n, src, dst);
    dh.fill(0.0);
    da.fill(0.0);
    dsrc.fill(0.0);
    ddst.fill(0.0);
    for i in 0..n {
        let r = g.row(i);
        // dα_ij = dout_i · h_j, and the value path dH_j += α_ij dout_i
        for (k, e) in r.clone().enumerate() {
            let j = g.col[e] as usize;
            dalpha[k] = (0..hidden)
                .map(|f| {
                    dh[f * n + j] += alpha[e] * dout[f * n + i];
                    dout[f * n + i] * h[f * n + j]
                })
                .sum();
        }
        // softmax: de_ij = α_ij (dα_ij - Σ_k α_ik dα_ik), then through the LeakyReLU
        let mean: f32 = r.clone().enumerate().map(|(k, e)| alpha[e] * dalpha[k]).sum();
        for (k, e) in r.enumerate() {
            let j = g.col[e] as usize;
            let slope = if dst[i] + src[j] > 0.0 { 1.0 } else { LEAKY_SLOPE };
            let dz = alpha[e] * (dalpha[k] - mean) * slope;
            ddst[i] += dz;
            dsrc[j] += dz;
        }
    }
    // through s_j = a_srcᵀ h_j and d_i = a_dstᵀ h_i
    for f in 0..hidden {
        for j in 0..n {
            da[f] += dsrc[j] * h[f * n + j];
            da[hidden + f] += ddst[j] * h[f * n + j];
            dh[f * n + j] += dsrc[j] * a[f] + ddst[j] * a[hidden + f];
        }
    }
}
