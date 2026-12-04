//! GATII*: GCNII* with the fixed propagation Â of every layer replaced by learned graph attention (one GAT head per layer,
//! `attention.rs`). A self-contained model: its own `Dims`, parameter layout, work buffer, passes and C ABI. It uses `crate::common` (small
//! pure functions, and the GCNII* kernels of `common/layer.rs`) and nothing of `gcnii/` or `graphgps/`.
//!
//!   A_l  = (1-α) Att_l(H_{l-1}) H_{l-1}        the attention, `attention.rs`
//!   H_l  = ReLU(A_l ((1-β_l) I + β_l W1_l) + α H0 ((1-β_l) I + β_l W2_l))     the rest is the GCNII* layer
//!
//! Its own tensors: the attention vector of every layer (`Dims::att`, after `bo` in the flat parameters). Its own buffers in the work
//! buffer: the attention weights of the kept layers and the scratch of the attention.
//!
//! Files: `dims.rs`, `init.rs`, `attention.rs`, `workspace.rs`, `ffi.rs`, `tests.rs`. Nothing is allocated; see `gcnii/mod.rs` for what the
//! caller gives.

pub mod attention;
pub mod dims;
pub mod ffi;
pub mod init;
pub mod workspace;
#[cfg(test)]
mod tests;

pub use dims::Dims;
pub use init::init_params;
pub use workspace::{workspace_len, Workspace};
