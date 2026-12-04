//! The size of a model and the layout of its flat parameters. The tensors every model has are laid out here; the tensors of one model
//! only (the attention vectors of GATII*, the tensors of GraphGPS) are laid out by that model, after these.

use super::dispatch;
use core::ops::Range;

/// Which model a `Dims` describes. Chosen by `Dims::kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub enum Kind {
    /// GCNII*: the fixed propagation Â of every layer (`crate::gcnii`).
    Gcnii,
    /// GATII*: learned graph attention in every layer (`crate::gatii`).
    Gatii,
    /// GraphGPS: in every layer a GCNII* layer (local) in parallel with multi-head self-attention over all the nodes (global), then
    /// LayerNorm and an FFN; RWSE as extra input (`crate::graphgps`).
    GraphGps,
}

/// The size of a model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Dims {
    /// Rows of X.
    pub in_features: usize,
    /// Width of the node embeddings (and of the graph embedding).
    pub hidden: usize,
    /// Number of graph layers.
    pub depth: usize,
    /// Number of outputs (classes).
    pub classes: usize,
    /// The model: GCNII*, GATII* or GraphGPS.
    pub kind: Kind,
}

impl Dims {
    /// The shared tensors of the flat parameters, in this order: `w0`, `b0`, `w1` and `w2` of every layer, `wo`, `bo`; then the tensors of
    /// the model (`gatii::att` for GATII*, `graphgps` for GraphGPS). `l` is 1-based.
    pub fn w0(&self) -> Range<usize> {
        0..self.hidden * self.in_features
    }
    pub fn b0(&self) -> Range<usize> {
        self.w0().end..self.w0().end + self.hidden
    }
    fn conv(&self, kind: usize, l: usize) -> Range<usize> {
        let size = self.hidden * self.hidden;
        let start = self.b0().end + (kind * self.depth + l - 1) * size;
        start..start + size
    }
    /// W1 of layer `l` (applied to the neighbours), [hidden][hidden].
    pub fn w1(&self, l: usize) -> Range<usize> {
        self.conv(0, l)
    }
    /// W2 of layer `l` (applied to the initial residual).
    pub fn w2(&self, l: usize) -> Range<usize> {
        self.conv(1, l)
    }
    pub fn wo(&self) -> Range<usize> {
        let start = self.b0().end + 2 * self.depth * self.hidden * self.hidden;
        start..start + self.classes * self.hidden
    }
    pub fn bo(&self) -> Range<usize> {
        self.wo().end..self.wo().end + self.classes
    }
    /// Length of the flat parameters (and of the gradients): the shared tensors, then the tensors of the model.
    pub fn params_len(&self) -> usize {
        self.bo().end + dispatch::extra_params_len(self)
    }
}
