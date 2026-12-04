//! What both models share: the graph, the features, the RNG, the link head, the size and parameter layout, the work buffer with the
//! layer loop, the C ABI. A model's own part is in `crate::gcnii`, `crate::gatii` and `crate::graphgps`; `dispatch.rs` is the only file here that calls them.

pub mod dims;
pub mod dispatch;
pub mod error;
pub mod features;
pub mod ffi;
pub mod graph;
pub mod init;
pub mod input;
pub mod link;
pub mod math;
pub mod rng;
pub mod workspace;

pub use dims::{Dims, Kind};
pub use error::Error;
pub use graph::{normalize, Graph};
pub use init::init_params;
pub use input::{Gradients, Input, LinkGradients, LinkTask};
pub use math::{argmax, beta, cross_entropy, sgd_step, softmax, ALPHA, LAMBDA};
pub use rng::Rng;
pub use workspace::{workspace_len, Workspace};
