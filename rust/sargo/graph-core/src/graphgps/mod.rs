//! GraphGPS (Rampášek et al., NeurIPS 2022), the minimal variant: RWSE + a local GCNII* layer + global self-attention. A self-contained model:
//! its own `Dims`, parameter layout, work buffer, passes and C ABI. It uses `crate::common` (small pure functions, and the GCNII* kernels of
//! `common/layer.rs`) and nothing of `gcnii/` or `gatii/`.
//!
//!   H0     = ReLU(W0 X + b0 + RWSE-MLP(RWSE))                     RWSE: the K-step return probabilities (`rwse.rs`)
//!   local  = GCNII*-layer(H_{l-1}, H0)                            the GCNII* layer (`workspace.rs`, Â propagation, `common/layer.rs`)
//!   global = Wp · MHA(H_{l-1})                                    every node attends to every node of the graph (`attention.rs`)
//!   Y      = LayerNorm(local + global + H_{l-1})
//!   H_l    = Y + W_b GELU(W_a Y + b_a)                            the FFN, 2x expansion, with its residual (`block.rs`)
//!
//! The pooling and the head are GCNII*'s. The tensors are laid out after `w0 .. bo` in the flat parameters: the RWSE MLP, then the block of
//! every layer (`dims.rs`).
//!
//! Files: `dims.rs` (size, parameter layout, constants), `init.rs`, `metrics.rs` (counters, FLOPs, time, gradient statistics; off unless `Workspace::enable_metrics`), `rwse.rs`, `attention.rs`, `block.rs`, `ops.rs` (dense kernels),
//! `workspace.rs` (the work buffer and the passes), `ffi.rs` (C ABI), `tests.rs`.
//!
//! Memory: no allocation, all in the work buffer. The attention works row by row (a softmax row is `n` floats), never an `n × n` matrix,
//! so the cost is O(n²·hidden) time and O(n·hidden) memory; the RWSE costs O(n·K·nnz) time.

pub mod attention;
pub mod block;
pub mod dims;
pub mod ffi;
pub mod init;
pub mod metrics;
pub mod ops;
pub mod rwse;
pub mod workspace;
#[cfg(test)]
mod tests;

pub use dims::{block_tensors, ffn, heads, rwse_tensors, BlockTensors, Dims, RwseTensors, K};
pub use init::init_params;
pub use metrics::Metrics;
pub use workspace::{workspace_len, Workspace};
