//! graph-core: the graph models. GCNII* (the untied variant of GCNII, Chen et al., ICML 2020), GATII* (the same with graph attention instead
//! of the fixed propagation) and GraphGPS, forward and backward, hand written, in `no_std` and **without an allocator**.
//!
//!   H0   = ReLU(W0 X + b0)                                                   X: the raw node features, [in_features][n]
//!   A_l  = (1-α) Â H_{l-1}        (GATII*: (1-α) Att_l(H_{l-1}) H_{l-1}, see `gatii/attention.rs`)
//!   B_l  = α H0                                                              initial residual
//!   H_l  = ReLU(A_l ((1-β_l) I + β_l W1_l) + B_l ((1-β_l) I + β_l W2_l))     l = 1..depth, β_l = ln(λ/l + 1)
//!   out  = Wo · mean_nodes(H_depth) + bo                                     graph embedding -> class logits
//!
//! The crate is laid out in four parts:
//!   - `common/`: what both models share: `Graph` (CSR, with the self loops), `features` (X), `Rng`, `init_params`, `Dims` (the size and the
//!     layout of the shared tensors), `Workspace` (the work buffer and the layer loop, H0, the pooling, the head and their backward), the
//!     link head (`link`), the C ABI (`ffi`) and the scalar helpers (`math`).
//!   - `gcnii/`: GCNII*. Its propagation is `Â h` (`gcnii::propagate`, and its backward); it has no tensors of its own.
//!   - `gatii/`: GATII*. Its propagation is graph attention (`gatii::propagate`, `gatii/attention.rs`); its own tensors are the attention
//!     vectors (`gatii::att`), and its own buffers are α and the attention scratch (`gatii::buffers`).
//!   - `graphgps/`: GraphGPS (RWSE + local GCNII* layer + global self-attention, LayerNorm, FFN); its tensors are the RWSE MLP and the
//!     block of every layer (`graphgps::rwse_tensors`, `block_tensors`), its buffers the kept floats of the layers and the RWSE input.
//!
//! `Dims::kind` picks the model. `common/dispatch.rs` is the only file of `common/` that calls `gcnii/` or `gatii/`: the
//! layer loop in `common/workspace.rs` asks it for the propagation, the extra tensors and the extra buffers of the model.
//!
//! **Memory.** The crate never allocates. The caller gives it three things, all plain slices (a Rust `Vec`, an array, or a C buffer
//! through `ffi`; f32 aligned):
//!   - the parameters, one flat `&[f32]` (`Dims::params_len`), the tensors one after the other in the order of `Dims::w0`, `b0`, `w1`,
//!     `w2`, `wo`, `bo`, and for GATII* `gatii::att` / `graphgps::rwse_tensors`, `block_tensors`; and the gradients, the same layout;
//!   - the graph (`Graph`, CSR) and X;
//!   - one work buffer, `&mut [f32]` of `workspace_len(..)` floats, that `Workspace::new` carves up. It holds everything a pass needs; a
//!     `Workspace` is for one graph size (`n`, `nnz`) and is made again (it costs nothing) for the next.
//!
//! Every tensor is [features][nodes], row-major. Parts of the pipeline that need strings, files or an RNG (node types, weights file,
//! initialisation, SGD, batching) are not here: they are the caller's.

#![no_std]
#[cfg(test)]
extern crate std;

pub mod common;
pub mod gatii;
pub mod gcnii;
pub mod graphgps;
#[cfg(test)]
mod tests;

pub use common::{
    argmax, beta, cross_entropy, features, ffi, graph, init_params, link, normalize, sgd_step, softmax, workspace_len, ALPHA, Dims, Error,
    Gradients, Graph, Input, Kind, LAMBDA, LinkGradients, LinkTask, Rng, Workspace,
};
pub use common::features::initial_matrix;
pub use gatii::attention;
