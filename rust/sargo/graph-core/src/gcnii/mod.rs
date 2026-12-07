//! GCNII*: the untied variant of GCNII (Chen et al., ICML 2020), hand written, forward and backward, in `no_std` and **without an allocator**.
//! A self-contained model: its own `Dims`, parameter layout, work buffer, passes and C ABI. It uses `crate::common` (small pure functions)
//! and nothing of `gatii/` or `graphgps/`.
//!
//!   H0   = ReLU(W0 X + b0)                                                   X: the raw node features, [in_features][n]
//!   A_l  = (1-α) Â H_{l-1}                                                   `propagate.rs`
//!   B_l  = α H0                                                              initial residual
//!   H_l  = ReLU(A_l ((1-β_l) I + β_l W1_l) + B_l ((1-β_l) I + β_l W2_l))     l = 1..depth, β_l = ln(λ/l + 1)
//!   out  = Wo · mean_nodes(H_depth) + bo                                     graph embedding -> class logits
//!
//! Files: `dims.rs` (size and parameter layout), `init.rs`, `metrics.rs` (counters, FLOPs, time, gradient statistics; off unless `Workspace::enable_metrics`), `propagate.rs` (Â and its backward), `workspace.rs` (the work buffer and the
//! passes), `ffi.rs` (C ABI), `tests.rs`.
//!
//! **Memory.** Nothing is allocated. The caller gives: the parameters (one flat `&[f32]`, `Dims::params_len`; the gradients the same layout),
//! the graph (`common::graph::Graph`, CSR) and X, and one work buffer of `workspace_len(..)` floats that `Workspace::new` carves up. Every
//! tensor is [features][nodes], row-major.

pub mod dims;
pub mod ffi;
pub mod init;
pub mod metrics;
pub mod propagate;
pub mod workspace;
#[cfg(test)]
mod tests;

pub use dims::Dims;
pub use init::init_params;
pub use metrics::Metrics;
pub use propagate::{propagate, propagate_backward};
pub use workspace::{workspace_len, Workspace};
