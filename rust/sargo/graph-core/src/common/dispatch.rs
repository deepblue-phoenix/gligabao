//! The only place of `common/` that knows the models: what differs between GCNII*, GATII* and GraphGPS is chosen here, by `Dims::kind`.
//! Everything else in `common/` (the layer loop, the head, the buffers, the link head) is the same code for both.
//!
//!   propagate / propagate_backward   the propagation of a layer: `Ã h` (`gcnii`) or the graph attention (`gatii`)
//!   extra_params_len / init_extra    the tensors after `bo` that only one model has (the attention vectors of GATII*, the RWSE MLP and the blocks of GraphGPS)
//!   buffers                          the buffers that only one model has in the work buffer (Î± and the attention scratch of GATII*)

use super::{Dims, Graph, Kind, Rng};
use crate::gatii::attention::Attention;
use crate::{gatii, gcnii, graphgps};

/// Floats of the tensors of the model after `bo` in the flat parameters.
pub fn extra_params_len(d: &Dims) -> usize {
    match d.kind {
        Kind::Gcnii => 0,
        Kind::Gatii => gatii::att_len(d),
        Kind::GraphGps => graphgps::params_len(d),
    }
}

/// Initialises the tensors of the model after `bo` (the shared ones are done by `init_params`).
pub fn init_extra(d: &Dims, rng: &mut Rng, params: &mut [f32]) {
    match d.kind {
        Kind::Gcnii => {}
        Kind::Gatii => gatii::init_attention(d, rng, params),
        Kind::GraphGps => graphgps::init(d, rng, params),
    }
}

/// Floats of (Î±, scratch) in the work buffer for `layers` kept layers.
pub fn buffers(d: &Dims, layers: usize, n: usize, nnz: usize) -> (usize, usize) {
    match d.kind {
        Kind::Gcnii | Kind::GraphGps => (0, 0),
        Kind::Gatii => gatii::buffers(layers, n, nnz),
    }
}

/// What the propagation of one layer reads: the model size, the layer (1-based), the flat parameters, the graph and H of the layer before.
#[derive(Clone, Copy)]
pub struct Layer<'a> {
    pub dims: &'a Dims,
    pub l: usize,
    pub params: &'a [f32],
    pub graph: Graph<'a>,
    pub h: &'a [f32],
}

impl<'a> Layer<'a> {
    /// The attention of this layer (GATII* only: its vector is in the parameters).
    fn attention(&self) -> Attention<'a> {
        Attention { graph: self.graph, h: self.h, a: &self.params[gatii::att(self.dims, self.l)], hidden: self.dims.hidden }
    }
}

/// The propagation of the layer, `out = P h` (not yet scaled by 1 - Î±). `alpha`: the slice of the layer (GATII* writes it).
pub fn propagate(layer: &Layer, out: &mut [f32], alpha: &mut [f32], scratch: &mut [f32]) {
    match layer.dims.kind {
        Kind::Gcnii | Kind::GraphGps => gcnii::propagate(&layer.graph, layer.h, layer.dims.hidden, out),
        Kind::Gatii => gatii::propagate(&layer.attention(), out, alpha, scratch),
    }
}

/// Backward of `propagate`: `dh` from `dout`; GATII* also writes the gradient of its attention vector of the layer into `grads`.
pub fn propagate_backward(layer: &Layer, alpha: &[f32], dout: &[f32], dh: &mut [f32], grads: &mut [f32], scratch: &mut [f32]) {
    match layer.dims.kind {
        Kind::Gcnii | Kind::GraphGps => gcnii::propagate_backward(&layer.graph, dout, layer.dims.hidden, dh),
        Kind::Gatii => gatii::propagate_backward(&layer.attention(), alpha, dout, dh, &mut grads[gatii::att(layer.dims, layer.l)], scratch),
    }
}

/// GraphGPS' buffers in the work buffer for `layers` kept layers (per layer, the RWSE input and its hidden layer, scratch); zeros for the
/// other models. GraphGPS runs its local branch as the GCNII* layer (`propagate` above), so it has no α.
pub fn gps_buffers(d: &Dims, layers: usize, n: usize, training: bool) -> (usize, usize, usize) {
    match d.kind {
        Kind::GraphGps => graphgps::buffers(d, layers, n, training),
        Kind::Gcnii | Kind::Gatii => (0, 0, 0),
    }
}
