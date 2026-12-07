//! The size of a GATII* model and the layout of its flat parameters: `w0`, `b0`, `w1` and `w2` of every layer, `wo`, `bo`, then the
//! attention vector of every layer. (The first six are laid out like GCNII*'s, but this is this model's own copy.)

use crate::common::layer::ClsHead;
use core::ops::Range;

/// The size of a GATII* model.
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
}

impl Dims {
    /// `l` is 1-based in `w1` and `w2`.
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
    /// The classification head (`wo`, then `bo`), after the layers.
    pub fn cls_head(&self) -> ClsHead {
        ClsHead::at(self.b0().end + 2 * self.depth * self.hidden * self.hidden, self.hidden, self.classes)
    }
    pub fn wo(&self) -> Range<usize> {
        self.cls_head().wo
    }
    pub fn bo(&self) -> Range<usize> {
        self.cls_head().bo
    }
    /// The attention vector [a_src, a_dst] of layer `l` (1-based).
    pub fn att(&self, l: usize) -> Range<usize> {
        let start = self.bo().end + (l - 1) * 2 * self.hidden;
        start..start + 2 * self.hidden
    }
    /// Length of the attention vectors of all the layers (the tensors after `bo`).
    pub fn att_len(&self) -> usize {
        self.depth * 2 * self.hidden
    }
    /// Length of the flat parameters (and of the gradients).
    pub fn params_len(&self) -> usize {
        self.bo().end + self.att_len()
    }
}
