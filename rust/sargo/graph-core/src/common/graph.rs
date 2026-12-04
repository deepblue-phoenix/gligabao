//! The graph the model runs on: the renormalized adjacency Â = D^-1/2 (A+I) D^-1/2 in CSR form, in buffers of the caller.

use super::error::Error;
use core::ops::Range;

/// CSR adjacency of `n` nodes, **with the self loops**. Row `i` is `col[row_ptr[i]..row_ptr[i+1]]` (its neighbours and `i`
/// itself, each once, any order) with the matching `val` (Â). Â is symmetric. `normalize` fills `val`.
#[derive(Clone, Copy)]
pub struct Graph<'a> {
    pub n: usize,
    pub row_ptr: &'a [u32],
    pub col: &'a [u32],
    pub val: &'a [f32],
}

impl<'a> Graph<'a> {
    /// Checks the CSR (`n = row_ptr.len() - 1`, at least 1 node): rows ascending, columns `< n`, a row has at most `n` entries.
    pub fn new(row_ptr: &'a [u32], col: &'a [u32], val: &'a [f32]) -> Result<Graph<'a>, Error> {
        let n = row_ptr.len().checked_sub(1).filter(|&n| n > 0).ok_or(Error::Shape)?;
        let ok = row_ptr[0] == 0
            && row_ptr[n] as usize == col.len()
            && col.len() == val.len()
            && row_ptr.windows(2).all(|w| w[0] <= w[1] && (w[1] - w[0]) as usize <= n)
            && col.iter().all(|&c| (c as usize) < n);
        if ok {
            Ok(Graph { n, row_ptr, col, val })
        } else {
            Err(Error::Shape)
        }
    }

    /// Number of stored entries (edges counted twice, plus the self loops).
    pub fn nnz(&self) -> usize {
        self.col.len()
    }

    /// Where row `i` is in `col` / `val`.
    pub fn row(&self, i: usize) -> Range<usize> {
        self.row_ptr[i] as usize..self.row_ptr[i + 1] as usize
    }

    /// out = Â · h for h, out of shape [f][n] (row-major).
    pub fn spmm(&self, h: &[f32], f: usize, out: &mut [f32]) {
        let n = self.n;
        for k in 0..f {
            for i in 0..n {
                out[k * n + i] = self.row(i).map(|e| self.val[e] * h[k * n + self.col[e] as usize]).sum();
            }
        }
    }
}

/// Fills `val` with Â from the structure: `val[i→j] = 1 / sqrt(len(row i) * len(row j))`.
pub fn normalize(row_ptr: &[u32], col: &[u32], val: &mut [f32]) {
    let len = |i: usize| (row_ptr[i + 1] - row_ptr[i]) as f32;
    for i in 0..row_ptr.len() - 1 {
        for e in row_ptr[i] as usize..row_ptr[i + 1] as usize {
            val[e] = 1.0 / libm::sqrtf(len(i) * len(col[e] as usize));
        }
    }
}
