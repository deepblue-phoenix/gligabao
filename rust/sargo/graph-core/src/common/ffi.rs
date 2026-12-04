//! What the C ABIs of the models (`gcnii::ffi`, `gatii::ffi`, `graphgps::ffi`) share: the error codes and the graph from raw pointers.
//! Return codes: 0 success, 1 = bad shape, 2 = work buffer too short, 3 = inference workspace.

use super::error::Error;
use super::graph::Graph;
use core::slice::from_raw_parts;

pub fn code(r: Result<(), Error>) -> i32 {
    match r {
        Ok(()) => 0,
        Err(Error::Shape) => 1,
        Err(Error::Buffer) => 2,
        Err(Error::Inference) => 3,
    }
}

/// The `Graph` of a CSR given by pointers (`row_ptr[n + 1]`, `col[nnz]`, `val[nnz]`, `nnz = row_ptr[n]`).
///
/// # Safety
/// The pointers must be valid for those lengths.
pub unsafe fn graph<'a>(row_ptr: *const u32, n: usize, col: *const u32, val: *const f32) -> Result<Graph<'a>, Error> {
    let nnz = *row_ptr.add(n) as usize;
    Graph::new(from_raw_parts(row_ptr, n + 1), from_raw_parts(col, nnz), from_raw_parts(val, nnz))
}
