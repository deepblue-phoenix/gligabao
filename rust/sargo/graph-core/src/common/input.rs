//! The plain argument structs that the passes of a model's `Workspace` take, grouped so that no call takes a long list of slices.
//! They only name slices; each model decides what the layout of its parameters is.

use super::graph::Graph;
use super::link::LinkHead;

/// What a pass reads: the flat parameters (the model's `Dims::params_len`), the graph and X (`[in_features][n]`).
#[derive(Clone, Copy)]
pub struct Input<'a> {
    pub params: &'a [f32],
    pub graph: Graph<'a>,
    pub x: &'a [f32],
}

/// What a backward pass writes: the gradients, the layout of the parameters (`params_len`), and optionally the gradient probes
/// (`(depth + 1) * hidden * n` floats: probe 0 is the whole gradient of H0 before its ReLU mask, probe l the part layer l adds to it
/// through the initial residual).
pub struct Gradients<'a> {
    pub params: &'a mut [f32],
    pub probes: Option<&'a mut [f32]>,
}

/// The link head and the pairs of a link training example: `head` is `hidden` weights and a bias, `pairs` are (u, v, label 0 or 1).
#[derive(Clone, Copy)]
pub struct LinkTask<'a> {
    pub head: LinkHead<'a>,
    pub pairs: &'a [(usize, usize, f32)],
}

/// What `link_grads` writes: the gradient of the head (`hidden + 1`) and, optionally, the gradients of the encoder tensors (`params_len`).
pub struct LinkGradients<'a> {
    pub head: &'a mut [f32],
    pub encoder: Option<&'a mut [f32]>,
}
