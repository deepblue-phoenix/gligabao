//! The error type of every call of the crate.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// A slice has the wrong length, the graph is not a valid CSR, or the label is out of range.
    Shape,
    /// The work buffer is shorter than the model's `workspace_len`.
    Buffer,
    /// A backward pass on a `Workspace` made for inference (`training == false`).
    Inference,
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Error::Shape => "graph-core: a slice or the graph has the wrong shape",
            Error::Buffer => "graph-core: the work buffer is too short",
            Error::Inference => "graph-core: the workspace was made for inference",
        })
    }
}
