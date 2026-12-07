//! Small things the models share: pure functions and plain types, nothing that is a model. No model is reachable from here, and nothing
//! here is the entry point of the crate: use `crate::gcnii`, `crate::gatii` or `crate::graphgps`.
//!
//!   graph, features   the CSR graph (Â) and the initial matrix X
//!   rng, math         the RNG, the scalar helpers and constants (α, λ, β_l, softmax, cross-entropy, SGD)
//!   error, input      the error type and the plain argument structs of the passes
//!   link              the link head and the cosine scorer, and the link loss on embeddings
//!   enrich            the enrichment task: link prediction on the pairs of a concept graph and an ontology (examples, scoring)
//!   layer             the parts of GCNII* that GATII* and GraphGPS also use (kernels of the layer, the pooling and `ClsHead`, the classification head)
//!   metrics           the clock type and the gradient statistics the models' metrics use
//!   buf, ffi          carving a work buffer; what the C ABIs share
//!
//! Rule: a change here changes all three models. Anything only one model needs lives in that model's directory, even when another model
//! has a copy of it.

pub mod buf;
pub mod enrich;
pub mod error;
pub mod features;
pub mod ffi;
pub mod graph;
pub mod input;
pub mod layer;
pub mod link;
pub mod math;
pub mod metrics;
pub mod rng;
#[cfg(test)]
pub mod test_support;
