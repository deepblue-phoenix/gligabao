//! C ABI: the same calls for a C (or any other) caller, on raw buffers. All buffers are `float` arrays (4-byte aligned) that the caller
//! owns; nothing is kept between calls. Return 0 on success, else 1 = bad shape, 2 = work buffer too short, 3 = inference workspace.
//! The graph is the CSR of `Graph` (`uint32_t row_ptr[n + 1]`, `col[nnz]`, `float val[nnz]`).
//!
//! ```c
//! size_t gcnii_workspace_len(const Dims *d, size_t n, size_t nnz, bool training);
//! int gcnii_forward(const Dims *d, const float *params, const uint32_t *row_ptr, size_t n, const uint32_t *col, const float *val,
//!                   const float *x, float *work, size_t work_len, float *logits, float *embedding);
//! int gcnii_example_grads(... same, plus: size_t label, float scale, float *grads, float *loss) // `work` made for training
//! ```
//! A caller of the static library provides the `#[panic_handler]` (a `no_std` library cannot).

use crate::{Dims, Error, Gradients, Graph, Input, Workspace};
use core::slice::{from_raw_parts, from_raw_parts_mut};

fn code(r: Result<(), Error>) -> i32 {
    match r {
        Ok(()) => 0,
        Err(Error::Shape) => 1,
        Err(Error::Buffer) => 2,
        Err(Error::Inference) => 3,
    }
}

#[no_mangle]
pub extern "C" fn gcnii_workspace_len(d: &Dims, n: usize, nnz: usize, training: bool) -> usize {
    crate::workspace_len(d, n, nnz, training)
}

/// Class logits `[classes]` into `logits` and the graph embedding `[hidden]` into `embedding` (either may be null).
///
/// # Safety
/// Every pointer must be valid for the lengths given by `d`, `n`, `nnz` (the graph has `row_ptr[n]` entries) and `work_len`.
#[no_mangle]
pub unsafe extern "C" fn gcnii_forward(
    d: &Dims, params: *const f32, row_ptr: *const u32, n: usize, col: *const u32, val: *const f32, x: *const f32, work: *mut f32, work_len: usize,
    logits: *mut f32, embedding: *mut f32,
) -> i32 {
    let nnz = *row_ptr.add(n) as usize;
    let g = match Graph::new(from_raw_parts(row_ptr, n + 1), from_raw_parts(col, nnz), from_raw_parts(val, nnz)) {
        Ok(g) => g,
        Err(e) => return code(Err(e)),
    };
    let r = Workspace::new(*d, n, nnz, false, from_raw_parts_mut(work, work_len)).and_then(|mut ws| {
        ws.forward(Input { params: from_raw_parts(params, d.params_len()), graph: g, x: from_raw_parts(x, d.in_features * n) })?;
        if !logits.is_null() {
            from_raw_parts_mut(logits, d.classes).copy_from_slice(ws.logits());
        }
        if !embedding.is_null() {
            from_raw_parts_mut(embedding, d.hidden).copy_from_slice(ws.pooled());
        }
        Ok(())
    });
    code(r)
}

/// `Workspace::example_grads`: the gradients into `grads` (`params_len` floats) and the loss into `loss`. `work` was sized with `training`.
///
/// # Safety
/// As `gcnii_forward`; `grads` and `loss` are valid for writing.
#[no_mangle]
pub unsafe extern "C" fn gcnii_example_grads(
    d: &Dims, params: *const f32, row_ptr: *const u32, n: usize, col: *const u32, val: *const f32, x: *const f32, work: *mut f32, work_len: usize,
    label: usize, scale: f32, grads: *mut f32, loss: *mut f32,
) -> i32 {
    let nnz = *row_ptr.add(n) as usize;
    let g = match Graph::new(from_raw_parts(row_ptr, n + 1), from_raw_parts(col, nnz), from_raw_parts(val, nnz)) {
        Ok(g) => g,
        Err(e) => return code(Err(e)),
    };
    let r = Workspace::new(*d, n, nnz, true, from_raw_parts_mut(work, work_len)).and_then(|mut ws| {
        let input = Input { params: from_raw_parts(params, d.params_len()), graph: g, x: from_raw_parts(x, d.in_features * n) };
        let out = Gradients { params: from_raw_parts_mut(grads, d.params_len()), probes: None };
        let (l, _) = ws.example_grads(input, label, scale, out)?;
        *loss = l;
        Ok(())
    });
    code(r)
}
