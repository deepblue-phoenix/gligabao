//! The dense kernels of GraphGPS (linear layers and their backward). GraphGPS' own: its blocks and its RWSE MLP use them.

use core::ops::Range;

/// Y[out][n] = W[out][inp] · X[inp][n] (+ bias per row).
pub fn linear(w: &[f32], out: usize, inp: usize, x: &[f32], n: usize, bias: Option<&[f32]>, y: &mut [f32]) {
    for f in 0..out {
        for i in 0..n {
            let s: f32 = (0..inp).map(|k| w[f * inp + k] * x[k * n + i]).sum();
            y[f * n + i] = s + bias.map_or(0.0, |b| b[f]);
        }
    }
}

/// dX[inp][n] += Wᵀ · dY[out][n].
pub fn linear_back_acc(w: &[f32], out: usize, inp: usize, dy: &[f32], n: usize, dx: &mut [f32]) {
    for k in 0..inp {
        for i in 0..n {
            dx[k * n + i] += (0..out).map(|f| w[f * inp + k] * dy[f * n + i]).sum::<f32>();
        }
    }
}

/// dW[out][inp] = dY[out][n] · X[inp][n]ᵀ into `grads[w]`, and with `b` the sum of every row of dY into `grads[b]`.
pub fn weight_grad(dy: &[f32], out: usize, x: &[f32], inp: usize, n: usize, grads: &mut [f32], w: Range<usize>, b: Option<Range<usize>>) {
    for f in 0..out {
        for k in 0..inp {
            grads[w.start + f * inp + k] = (0..n).map(|i| dy[f * n + i] * x[k * n + i]).sum();
        }
    }
    if let Some(b) = b {
        for f in 0..out {
            grads[b.start + f] = dy[f * n..(f + 1) * n].iter().sum();
        }
    }
}

