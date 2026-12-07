//! graph-core: the graph models, forward and backward, hand written, in `no_std` and **without an allocator**.
//!
//! Three independent models, each in its own directory with its own `Dims`, parameter layout, work buffer, passes, C ABI and tests:
//!   - `gcnii/`: GCNII* (the untied variant of GCNII, Chen et al., ICML 2020), fixed propagation Â.
//!   - `gatii/`: GATII*, GCNII* with graph attention instead of the fixed propagation (`gatii/attention.rs`).
//!   - `graphgps/`: GraphGPS (RWSE + local GCNII* layer + global self-attention, LayerNorm, FFN).
//!
//! A model uses `common/` and nothing of the other models; no model calls another, and the crate has no model dispatch: the caller picks
//! `graph_core::gcnii`, `graph_core::gatii` or `graph_core::graphgps` and uses its `Dims`, `Workspace`, `workspace_len`, `init_params`.
//! A model can be changed, extended or deleted without touching the others.
//!
//! `common/` holds only small pure functions and plain types (graph, features, RNG, scalar helpers, the link head, the enrichment task's examples and scoring, the error type) and
//! the kernels of GCNII* that GATII* and GraphGPS also run (`common/layer.rs`). Changing it changes all models, so it stays small; code that
//! only one model needs belongs to that model, even if another has a similar copy.
//!
//! **Memory.** The crate never allocates. The caller gives plain slices (a Rust `Vec`, an array, or a C buffer through a model's `ffi`;
//! f32 aligned): the flat parameters, the graph (`common::graph::Graph`, CSR) and X, and one work buffer of `workspace_len(..)` floats
//! that `Workspace::new` carves up. Every tensor is [features][nodes], row-major. Parts of the pipeline that need strings, files or an
//! RNG (node types, weights file, initialisation, SGD, batching) are the caller's.

#![no_std]
#[cfg(test)]
extern crate std;

pub mod common;
pub mod gatii;
pub mod gcnii;
pub mod graphgps;
