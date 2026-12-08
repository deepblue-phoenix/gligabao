//! `gligabao_sargo._native`: the graph models of sargo (GCNII*, GraphGPS) called in process from Python.
//!
//! No HTTP and no JSON: graphs come in as `Graph` objects built from Python lists or numpy arrays, results come out as plain Python objects
//! and numpy arrays. Everything runs on the typed API of the `sargo` crate (`sargo::api`, `gcnii::*`), the same code the HTTP router runs on.
//!
//! Layout:
//!   convert.rs   Python values -> Rust (integer arrays, strings), Rust errors -> the exceptions of `gligabao_sargo.errors`
//!   graph.rs     `Graph`, `NewNode`
//!   results.rs   the result objects (`Inference`, `RunMetrics`, `LinkPrediction`, `LinkEval`, `Enrichment`, `Job`, `TrainStatus`)
//!   features.rs  `node_features`: the type vocabulary and the initial matrix X, for debugging
//!   rwse.rs      `random_walk`: the adjacency, the transition matrix and the RWSE of GraphGPS, for debugging
//!   embedding.rs `Qwen3Embedding`: the Qwen3-Embedding-0.6B text embedding model, one method `embed`
//!   engine.rs    `Sargo`: the models of a config / a models directory, and every operation on them
//!
//! The GIL is released while a model runs, so other Python threads go on.

mod convert;
mod embedding;
mod engine;
mod features;
mod graph;
mod results;
mod rwse;

use pyo3::prelude::*;

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<graph::Graph>()?;
    m.add_class::<graph::NewNode>()?;
    m.add_class::<results::Inference>()?;
    m.add_class::<results::RunMetrics>()?;
    m.add_class::<results::LinkScore>()?;
    m.add_class::<results::LinkPrediction>()?;
    m.add_class::<results::Metrics>()?;
    m.add_class::<results::LinkEval>()?;
    m.add_class::<results::EnrichLink>()?;
    m.add_class::<results::Enrichment>()?;
    m.add_class::<results::Job>()?;
    m.add_class::<results::TrainStatus>()?;
    m.add_class::<engine::Sargo>()?;
    m.add_class::<embedding::Qwen3Embedding>()?;
    m.add_class::<features::NodeFeatures>()?;
    m.add_function(wrap_pyfunction!(features::node_features, m)?)?;
    m.add_class::<rwse::RandomWalk>()?;
    m.add_function(wrap_pyfunction!(rwse::random_walk, m)?)?;
    m.add("MODELS", vec!["gcnii", "graphgps"])?;
    Ok(())
}
