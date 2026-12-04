//! Picks which `graph-core` model runs. `graph-core` has three independent models (`gcnii`, `gatii`, `graphgps`) and no dispatch of its
//! own: this is the dispatch, on the `std` side. Every method only forwards to the model of the `Kind`; nothing of a model's maths is here.

use graph_core::common::input::{Gradients, Input, LinkGradients, LinkTask};
use graph_core::common::rng::Rng;
use graph_core::common::error::Error;
use graph_core::{gatii, gcnii, graphgps};

/// Which model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// GCNII*: the fixed propagation Â of every layer.
    Gcnii,
    /// GATII*: learned graph attention in every layer.
    Gatii,
    /// GraphGPS: RWSE input, per layer a GCNII* layer (local) in parallel with self-attention over all the nodes (global), LayerNorm, FFN.
    GraphGps,
}

/// The size of a model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dims {
    pub in_features: usize,
    pub hidden: usize,
    pub depth: usize,
    pub classes: usize,
    pub kind: Kind,
}

impl Dims {
    /// Length of the flat parameters of the model.
    pub fn params_len(&self) -> usize {
        match self.kind {
            Kind::Gcnii => self.gcnii().params_len(),
            Kind::Gatii => self.gatii().params_len(),
            Kind::GraphGps => self.graphgps().params_len(),
        }
    }
    fn gcnii(&self) -> gcnii::Dims {
        gcnii::Dims { in_features: self.in_features, hidden: self.hidden, depth: self.depth, classes: self.classes }
    }
    fn gatii(&self) -> gatii::Dims {
        gatii::Dims { in_features: self.in_features, hidden: self.hidden, depth: self.depth, classes: self.classes }
    }
    fn graphgps(&self) -> graphgps::Dims {
        graphgps::Dims { in_features: self.in_features, hidden: self.hidden, depth: self.depth, classes: self.classes }
    }
}

/// Floats of work buffer for a graph of `n` nodes and `nnz` entries.
pub fn workspace_len(d: &Dims, n: usize, nnz: usize, training: bool) -> usize {
    match d.kind {
        Kind::Gcnii => gcnii::workspace_len(&d.gcnii(), n, nnz, training),
        Kind::Gatii => gatii::workspace_len(&d.gatii(), n, nnz, training),
        Kind::GraphGps => graphgps::workspace_len(&d.graphgps(), n, nnz, training),
    }
}

/// Initial parameters (`params_len` floats).
pub fn init_params(d: &Dims, rng: &mut Rng, params: &mut [f32]) {
    match d.kind {
        Kind::Gcnii => gcnii::init_params(&d.gcnii(), rng, params),
        Kind::Gatii => gatii::init_params(&d.gatii(), rng, params),
        Kind::GraphGps => graphgps::init_params(&d.graphgps(), rng, params),
    }
}

/// The work buffer of the model of the `Kind`.
pub enum Workspace<'a> {
    Gcnii(gcnii::Workspace<'a>),
    Gatii(gatii::Workspace<'a>),
    GraphGps(graphgps::Workspace<'a>),
}

macro_rules! each {
    ($self:ident, $w:ident => $e:expr) => {
        match $self {
            Workspace::Gcnii($w) => $e,
            Workspace::Gatii($w) => $e,
            Workspace::GraphGps($w) => $e,
        }
    };
}

impl<'a> Workspace<'a> {
    pub fn new(d: Dims, n: usize, nnz: usize, training: bool, buf: &'a mut [f32]) -> Result<Workspace<'a>, Error> {
        Ok(match d.kind {
            Kind::Gcnii => Workspace::Gcnii(gcnii::Workspace::new(d.gcnii(), n, nnz, training, buf)?),
            Kind::Gatii => Workspace::Gatii(gatii::Workspace::new(d.gatii(), n, nnz, training, buf)?),
            Kind::GraphGps => Workspace::GraphGps(graphgps::Workspace::new(d.graphgps(), n, nnz, training, buf)?),
        })
    }
    pub fn pooled(&self) -> &[f32] {
        each!(self, w => w.pooled())
    }
    pub fn logits(&self) -> &[f32] {
        each!(self, w => w.logits())
    }
    pub fn last_h(&self) -> &[f32] {
        each!(self, w => w.last_h())
    }
    pub fn grad_h_mut(&mut self) -> &mut [f32] {
        each!(self, w => w.grad_h_mut())
    }
    pub fn encode(&mut self, input: Input) -> Result<(), Error> {
        each!(self, w => w.encode(input))
    }
    pub fn forward(&mut self, input: Input) -> Result<(), Error> {
        each!(self, w => w.forward(input))
    }
    pub fn example_grads(&mut self, input: Input, label: usize, scale: f32, out: Gradients) -> Result<(f32, bool), Error> {
        each!(self, w => w.example_grads(input, label, scale, out))
    }
    pub fn backward_encoder(&mut self, input: Input, out: Gradients) -> Result<(), Error> {
        each!(self, w => w.backward_encoder(input, out))
    }
    pub fn link_grads(&mut self, input: Input, task: LinkTask, scale: f32, out: LinkGradients) -> Result<(f32, usize), Error> {
        each!(self, w => w.link_grads(input, task, scale, out))
    }
}
