//! The GCNII* model (the untied variant of GCNII, Chen et al., ICML 2020), CPU only, with hand-written
//! forward and backward passes.
//!
//!   H0   = ReLU(W0 X + b0)                                   input projection of X (`features.rs`), [hidden][N]
//!   A_l  = (1-α) P̃ H_{l-1}                                   propagated neighbors   (P̃ = D̃^-1/2 Ã D̃^-1/2, `Graph::spmm`)
//!   B_l  = α H0                                              initial residual (ego features)
//!   H_l  = ReLU(A_l ((1-β_l) I + β_l W1_l) + B_l ((1-β_l) I + β_l W2_l))     l = 1..depth, β_l = ln(λ/l + 1)
//!   out  = Wo · mean_nodes(H_depth) + bo                     graph embedding -> class logits
//!
//! The neighbor part and the initial residual get SEPARATE weights (W1, W2): the layer equals one wide linear
//! layer on [A ‖ B], so the model can suppress misleading neighbor signal (W1 -> 0) and keep the ego features.
//!
//! Layout: [features][nodes], row-major. The model is immutable: `example_grads` returns the gradients of one
//! example and `sgd_step` returns the updated model (see `train.rs`).
//!
//! GATII* (`Kind::Gatii`): P̃ is replaced by attention weights, A_l = (1-α) Att_l(H_{l-1}) H_{l-1} (`graph-core/src/gatii/attention.rs`, one head, its
//! vector a_l = [a_src, a_dst] is a parameter of layer l). Everything else is the same.
//!
//! GraphGPS (`Kind::GraphGps`): an RWSE input, and every layer is a GCNII* step plus a global self-attention branch, a LayerNorm and an FFN
//! (`graph-core/src/graphgps`). Its tensors come after the shared ones (see `extra_names`).
//!
//! The maths (forward, backward) is the `graph-core` crate, which runs on buffers it is given; this file is the `Vec` side of it: it makes
//! the buffers (the work buffer, the flat parameters, the CSR of the graph), calls the core, and gives back `Vec`s.
//!
//! Parameter tensors, in this order (the order of the weights file, `weights.rs`): w0, b0, W1 of layers 1..depth,
//! W2 of layers 1..depth, wo, bo, and only for GATII* the attention vectors of layers 1..depth.

use super::features::TypeVocab;
use super::graph::Graph;
use super::math::Rng;
use super::engine::{init_params, now_ns, workspace_len, Dims, Kind, Metrics, Workspace};
use graph_core::common::input::{Gradients, Input, LinkGradients, LinkTask};

pub use graph_core::common::link::LINK_INIT_SCALE;
use graph_core::common::link::LinkHead;
pub use graph_core::common::math::{ALPHA, LAMBDA};

pub const DEFAULT_HIDDEN: usize = 16;
pub const DEFAULT_DEPTH: usize = 16;

/// The size of a model; the weights file stores it in its header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelConfig {
    /// Number of outputs (classes).
    pub classes: usize,
    /// Width of the node embeddings (and so the length of the graph embedding).
    pub hidden: usize,
    /// Number of graph layers (message passing steps).
    pub depth: usize,
    /// Which model: GCNII* (the default), GATII* (learned graph attention, `graph-core/src/gatii/attention.rs`) or GraphGPS.
    pub kind: Kind,
}

/// The name of a model kind, as the requests and the command line say it (`gcnii`, `gatii`, `graphgps`).
pub fn kind_name(kind: Kind) -> &'static str {
    match kind {
        Kind::Gcnii => "gcnii",
        Kind::Gatii => "gatii",
        Kind::GraphGps => "graphgps",
    }
}

/// The model kind of a name (`gcnii`, `gatii`, `graphgps`), or an error that lists them.
pub fn kind_named(name: &str) -> Result<Kind, String> {
    match name {
        "gcnii" => Ok(Kind::Gcnii),
        "gatii" => Ok(Kind::Gatii),
        "graphgps" => Ok(Kind::GraphGps),
        other => Err(format!("unknown model {other:?} (gcnii, gatii or graphgps)")),
    }
}

/// The model kind a request asks for: `model` (a name, optional) and `attention` (the older flag, true for GATII*). Without either, GCNII*.
/// `attention` is only true for GATII*, so it cannot contradict another model.
pub fn kind_of_request(model: Option<&str>, attention: bool) -> Result<Kind, String> {
    match (model.map(kind_named).transpose()?, attention) {
        (None, false) => Ok(Kind::Gcnii),
        (None, true) => Ok(Kind::Gatii),
        (Some(kind), false) => Ok(kind),
        (Some(Kind::Gatii), true) => Ok(Kind::Gatii),
        (Some(kind), true) => Err(format!("attention is true only for the model gatii, not {}", kind_name(kind))),
    }
}

/// What the forward pass keeps for the backward pass: the work buffer of the core, and the results copied out of it.
pub struct Cache {
    buf: Vec<f32>,
    /// Made for a backward pass (otherwise the buffer is the small one of an inference).
    training: bool,
    /// Graph embedding: the mean over the nodes of H_depth, [hidden].
    pub pooled: Vec<f32>,
    /// Empty after `encode`.
    pub logits: Vec<f32>,
    /// H_depth, the embedding of every node, [hidden][n].
    pub last_h: Vec<f32>,
}

/// The adjacency of a graph as the CSR buffers of `graph_core::common::graph::Graph`.
struct Csr {
    row_ptr: Vec<u32>,
    col: Vec<u32>,
    val: Vec<f32>,
}

impl Csr {
    fn of(g: &Graph) -> Csr {
        let row_ptr = std::iter::once(0)
            .chain(g.rows.iter().scan(0u32, |end, row| {
                *end += row.len() as u32;
                Some(*end)
            }))
            .collect();
        let entries = g.rows.iter().flatten();
        Csr {
            row_ptr,
            col: entries.clone().map(|&(j, _)| j as u32).collect(),
            val: entries.map(|&(_, v)| v).collect(),
        }
    }

    fn graph(&self) -> graph_core::common::graph::Graph<'_> {
        graph_core::common::graph::Graph::new(&self.row_ptr, &self.col, &self.val).expect("a Graph is a valid CSR")
    }
}

/// A GCNII* model.
#[derive(Clone)]
pub struct GcniiStar {
    pub cfg: ModelConfig,
    /// The node types of X; fixes the number of input features. Saved in the weights file.
    pub vocab: TypeVocab,
    pub params: Vec<Vec<f32>>,
    /// The optional link-prediction head (`link_train.rs`): `hidden` weights and a bias. It scores a pair of nodes from their
    /// embeddings, normalized to unit length (`unit_columns`): logit = w · (ĥ_u ⊙ ĥ_v) + b. `None` for a model trained only for classification.
    pub link: Option<Vec<f32>>,
}

/// Gradient of one example: one buffer per parameter tensor, same shapes as `params`.
pub type Grads = Vec<Vec<f32>>;

/// Result of `GcniiStar::example_grads`.
pub struct ExampleGrads {
    pub loss: f32,
    pub correct: bool,
    pub grads: Grads,
    /// The gradient probes, `depth + 1` vectors of [hidden][n] (empty unless asked for): probe 0 is the whole
    /// gradient of H0 (before its ReLU mask), probe l the part layer l adds to it through the initial residual.
    pub probes: Vec<Vec<f32>>,
    /// The metrics of the pass, if it was asked to measure (`None` for GATII*).
    pub metrics: Option<Metrics>,
}

/// Element-wise sum of two gradient sets.
pub fn add_grads(a: Grads, b: &Grads) -> Grads {
    a.into_iter()
        .zip(b)
        .map(|(x, y)| x.iter().zip(y).map(|(p, q)| p + q).collect())
        .collect()
}

impl GcniiStar {
    pub fn new(cfg: ModelConfig, vocab: TypeVocab, rng: &mut Rng) -> GcniiStar {
        let empty = GcniiStar {
            cfg,
            vocab,
            params: Vec::new(),
            link: None,
        };
        let mut flat = vec![0.0; empty.dims().params_len()];
        init_params(&empty.dims(), rng, &mut flat);
        GcniiStar {
            params: empty.split(&flat),
            ..empty
        }
    }

    /// The same model with a new, untrained link head: a scaled cosine scorer, so training starts from the cosine method and improves on it.
    pub fn with_new_link_head(self, rng: &mut Rng) -> GcniiStar {
        let mut head = vec![0.0; self.cfg.hidden + 1];
        graph_core::common::link::init_link_head(rng, &mut head);
        GcniiStar {
            link: Some(head),
            ..self
        }
    }

    /// The link head, or an error for a model that has none.
    pub fn link_head(&self) -> Result<LinkHead<'_>, String> {
        self.link
            .as_deref()
            .and_then(LinkHead::new)
            .ok_or_else(|| "this model has no link head (train one with `sargo gcnii train-link`)".to_string())
    }

    /// Index of the attention vector tensor of layer `l` (1-based); only for models with attention.
    #[cfg(test)]
    fn att(&self, l: usize) -> usize {
        2 + 2 * self.cfg.depth + 2 + l - 1
    }

    /// Number of raw features per node, the rows of X.
    pub fn in_features(&self) -> usize {
        self.vocab.width()
    }

    /// One name per parameter tensor, same order as `params`: `ROW.COL` (`in.W0`, `L03.W2`, `out.Wo`).
    pub fn param_names(&self) -> Vec<String> {
        let depth = self.cfg.depth;
        let layers = (1..=2).flat_map(|kind| (1..=depth).map(move |l| format!("L{l:02}.W{kind}")));
        ["in.W0".to_string(), "in.b0".to_string()]
            .into_iter()
            .chain(layers)
            .chain(["out.Wo".to_string(), "out.bo".to_string()])
            .chain(self.extra_names())
            .collect()
    }

    /// One (rows, cols) per parameter tensor, same order as `params` (a vector is (n, 1)).
    pub fn param_shapes(&self) -> Vec<(usize, usize)> {
        let ModelConfig {
            classes,
            hidden,
            depth,
            ..
        } = self.cfg;
        [(hidden, self.in_features()), (hidden, 1)]
            .into_iter()
            .chain((0..2 * depth).map(|_| (hidden, hidden)))
            .chain([(classes, hidden), (classes, 1)])
            .chain(self.extra_shapes())
            .collect()
    }

    /// Names of the tensors after `bo` that only one model has, same order as `params` (none for GCNII*).
    fn extra_names(&self) -> Vec<String> {
        let depth = self.cfg.depth;
        match self.cfg.kind {
            Kind::Gcnii => Vec::new(),
            Kind::Gatii => (1..=depth).map(|l| format!("L{l:02}.att")).collect(),
            Kind::GraphGps => ["gps.rwse.W1", "gps.rwse.b1", "gps.rwse.W2", "gps.rwse.b2"]
                .into_iter()
                .map(String::from)
                .chain((1..=depth).flat_map(|l| {
                    ["Wq", "Wk", "Wv", "Wp", "gamma", "beta", "Wa", "ba", "Wb", "bb"].map(|t| format!("L{l:02}.{t}"))
                }))
                .collect(),
        }
    }

    /// Shapes of the tensors after `bo`, same order as `extra_names`.
    fn extra_shapes(&self) -> Vec<(usize, usize)> {
        let (h, depth) = (self.cfg.hidden, self.cfg.depth);
        let f = graph_core::graphgps::ffn(h);
        match self.cfg.kind {
            Kind::Gcnii => Vec::new(),
            Kind::Gatii => (0..depth).map(|_| (2 * h, 1)).collect(),
            Kind::GraphGps => [(h, graph_core::graphgps::K), (h, 1), (h, h), (h, 1)]
                .into_iter()
                .chain((0..depth).flat_map(|_| [(h, h), (h, h), (h, h), (h, h), (h, 1), (h, 1), (f, h), (f, 1), (h, f), (h, 1)]))
                .collect(),
        }
    }

    /// Names of the probes of `ExampleGrads::probes`: `in.dH0` and `Lxx.dH0`.
    pub fn probe_names(&self) -> Vec<String> {
        std::iter::once("in.dH0".to_string())
            .chain((1..=self.cfg.depth).map(|l| format!("L{l:02}.dH0")))
            .collect()
    }

    /// One line for the training log.
    pub fn describe(&self) -> String {
        format!(
            "{} {} layers (untied weights), hidden {}, alpha {ALPHA}, lambda {LAMBDA}",
            self.cfg.depth,
            match self.cfg.kind {
                Kind::Gcnii => "GCNII*",
                Kind::Gatii => "GATII*",
                Kind::GraphGps => "GraphGPS",
            },
            self.cfg.hidden
        )
    }

    pub fn dims(&self) -> Dims {
        Dims {
            in_features: self.in_features(),
            hidden: self.cfg.hidden,
            depth: self.cfg.depth,
            classes: self.cfg.classes,
            kind: self.cfg.kind,
        }
    }

    /// The tensors of `grads` / `params` one after the other, the layout of the core.
    fn join(tensors: &[Vec<f32>]) -> Vec<f32> {
        tensors.concat()
    }

    fn split(&self, flat: &[f32]) -> Grads {
        self.param_shapes()
            .iter()
            .scan(0, |start, &(r, c)| {
                *start += r * c;
                Some(flat[*start - r * c..*start].to_vec())
            })
            .collect()
    }

    /// Runs the core on `g` and `x`, with or without the head, on a work buffer made for `training` or only for inference.
    fn run(&self, g: &Graph, x: &[f32], training: bool, head: bool) -> Cache {
        self.run_measured(g, x, training, head, false).0
    }

    /// `run`, and with `measure` the metrics of the pass (timed with `engine::now_ns`; `None` for GATII*).
    fn run_measured(&self, g: &Graph, x: &[f32], training: bool, head: bool, measure: bool) -> (Cache, Option<Metrics>) {
        let (csr, d) = (Csr::of(g), self.dims());
        let cg = csr.graph();
        let mut buf = vec![0.0; workspace_len(&d, g.n, cg.nnz(), training)];
        let mut ws = Workspace::new(d, g.n, cg.nnz(), training, &mut buf).expect("the buffer is sized by workspace_len");
        if measure {
            ws.enable_metrics(Some(now_ns));
        }
        let p = Self::join(&self.params);
        let input = Input { params: &p, graph: cg, x };
        let done = if head { ws.forward(input) } else { ws.encode(input) };
        done.expect("x and the graph fit the model");
        let (pooled, logits, last_h) = (ws.pooled().to_vec(), if head { ws.logits().to_vec() } else { Vec::new() }, ws.last_h().to_vec());
        let metrics = ws.metrics();
        (
            Cache {
                buf,
                training,
                pooled,
                logits,
                last_h,
            },
            metrics,
        )
    }

    //------------------------------------------------------------------------------------------------------------
    // FORWARD
    /// The class logits of a graph (forward pass only). x: the initial matrix X of the graph.
    pub fn logits(&self, g: &Graph, x: &[f32]) -> Vec<f32> {
        self.run(g, x, false, true).logits
    }

    /// `logits`, and the metrics of the pass (`None` for GATII*).
    pub fn logits_measured(&self, g: &Graph, x: &[f32]) -> (Vec<f32>, Option<Metrics>) {
        let (cache, metrics) = self.run_measured(g, x, false, true, true);
        (cache.logits, metrics)
    }

    /// `embed`, and the metrics of the pass (`None` for GATII*).
    pub fn embed_measured(&self, g: &Graph) -> (Vec<f32>, Option<Metrics>) {
        let (cache, metrics) = self.run_measured(g, &self.vocab.initial_matrix(g), false, false, true);
        (cache.pooled, metrics)
    }

    /// The graph embedding (pooled vector before the head), [hidden].
    pub fn embed(&self, g: &Graph) -> Vec<f32> {
        self.run(g, &self.vocab.initial_matrix(g), false, false).pooled
    }

    /// The embedding of every node (H_depth, before the pooling), [hidden][n] row-major.
    pub fn node_embeddings(&self, g: &Graph) -> Vec<f32> {
        self.run(g, &self.vocab.initial_matrix(g), false, false).last_h
    }

    /// Forward pass that keeps what the backward pass needs.
    pub fn forward(&self, g: &Graph, x: &[f32]) -> Cache {
        self.run(g, x, true, true)
    }

    /// Input projection, the layers and the mean pooling (no head), keeping what `backward_encoder` needs.
    pub fn encode(&self, g: &Graph, x: &[f32]) -> Cache {
        self.run(g, x, true, false)
    }

    //------------------------------------------------------------------------------------------------------------
    // BACKWARD
    /// One training example: forward, softmax cross-entropy, backward. The returned gradient is divided by
    /// `batch_len`, so the gradients of the examples of a batch add up to the gradient of the mean batch loss.
    /// With `with_probes` the gradient probes are returned too (otherwise nothing extra is computed).
    pub fn example_grads(
        &self,
        g: &Graph,
        x: &[f32],
        label: usize,
        batch_len: usize,
        with_probes: bool,
    ) -> ExampleGrads {
        self.example_grads_with(g, x, label, batch_len, with_probes, false)
    }

    /// `example_grads`, and with `measure` the metrics of the pass in the result (timed with `engine::now_ns`).
    pub fn example_grads_with(
        &self,
        g: &Graph,
        x: &[f32],
        label: usize,
        batch_len: usize,
        with_probes: bool,
        measure: bool,
    ) -> ExampleGrads {
        let (csr, d) = (Csr::of(g), self.dims());
        let cg = csr.graph();
        let hn = d.hidden * g.n;
        let mut buf = vec![0.0; workspace_len(&d, g.n, cg.nnz(), true)];
        let mut ws = Workspace::new(d, g.n, cg.nnz(), true, &mut buf).expect("the buffer is sized by workspace_len");
        if measure {
            ws.enable_metrics(Some(now_ns));
        }
        let mut grads = vec![0.0; d.params_len()];
        let mut probes = with_probes.then(|| vec![0.0; (d.depth + 1) * hn]);
        let p = Self::join(&self.params);
        let out = Gradients { params: &mut grads, probes: probes.as_deref_mut() };
        let (loss, correct) = ws
            .example_grads(Input { params: &p, graph: cg, x }, label, 1.0 / batch_len as f32, out)
            .expect("x, the graph and the label fit the model");
        ExampleGrads {
            loss,
            correct,
            metrics: ws.metrics(),
            grads: self.split(&grads),
            probes: probes.map_or_else(Vec::new, |p| p.chunks(hn).map(|c| c.to_vec()).collect()),
        }
    }

    /// The gradients of the input projection and the layers, given dH of the last layer ([hidden][n]); `grads` already holds
    /// the gradients of the head (zeros when only the encoder is trained, see `link_train.rs`).
    pub fn backward_encoder(
        &self,
        g: &Graph,
        x: &[f32],
        c: &Cache,
        dh: Vec<f32>,
        grads: Grads,
        with_probes: bool,
    ) -> (Grads, Vec<Vec<f32>>) {
        assert!(c.training, "backward needs the cache of `encode` or `forward`");
        let (csr, d) = (Csr::of(g), self.dims());
        let cg = csr.graph();
        let hn = d.hidden * g.n;
        let mut buf = c.buf.clone();
        let mut ws = Workspace::new(d, g.n, cg.nnz(), true, &mut buf).expect("the buffer is the one of the cache");
        ws.grad_h_mut().copy_from_slice(&dh);
        let mut flat = Self::join(&grads);
        let mut probes = with_probes.then(|| vec![0.0; (d.depth + 1) * hn]);
        let p = Self::join(&self.params);
        let out = Gradients { params: &mut flat, probes: probes.as_deref_mut() };
        ws.backward_encoder(Input { params: &p, graph: cg, x }, out)
            .expect("x and the graph fit the model");
        (self.split(&flat), probes.map_or_else(Vec::new, |p| p.chunks(hn).map(|c| c.to_vec()).collect()))
    }

    /// Plain SGD (`graph_core::common::math::sgd_step`): returns the model with `params - lr * grads`.
    pub fn sgd_step(self, grads: &Grads, lr: f32) -> GcniiStar {
        let mut flat = Self::join(&self.params);
        graph_core::common::math::sgd_step(&mut flat, &Self::join(grads), lr);
        GcniiStar {
            params: self.split(&flat),
            ..self
        }
    }

    /// The link loss of one graph with `x`, the pairs `(u, v, label)` and the link head: (mean loss, pairs right, gradient of the head, and
    /// with `with_encoder` the gradients of the encoder tensors, zeros in the head tensors), all multiplied by `scale`.
    /// With `measure` the metrics of the pass are returned too (timed with `engine::now_ns`).
    pub fn link_grads(&self, g: &Graph, x: &[f32], pairs: &[(usize, usize, f32)], with_encoder: bool, scale: f32, measure: bool) -> Result<(f32, usize, Vec<f32>, Option<Grads>, Option<Metrics>), String> {
        let head = self.link_head()?;
        let (csr, d) = (Csr::of(g), self.dims());
        let cg = csr.graph();
        let mut buf = vec![0.0; workspace_len(&d, g.n, cg.nnz(), true)];
        let mut ws = Workspace::new(d, g.n, cg.nnz(), true, &mut buf).map_err(|e| e.to_string())?;
        if measure {
            ws.enable_metrics(Some(now_ns));
        }
        let mut head_grads = vec![0.0; head.as_slice().len()];
        let mut encoder = with_encoder.then(|| vec![0.0; d.params_len()]);
        let p = Self::join(&self.params);
        let out = LinkGradients { head: &mut head_grads, encoder: encoder.as_deref_mut() };
        let (loss, correct) = ws
            .link_grads(Input { params: &p, graph: cg, x }, LinkTask { head, pairs }, scale, out)
            .map_err(|e| e.to_string())?;
        Ok((loss, correct, head_grads, encoder.map(|e| self.split(&e)), ws.metrics()))
    }
}

#[cfg(test)]
pub mod tests {
    use super::super::math::cross_entropy;
    use super::*;

    pub fn setup() -> (GcniiStar, Graph, Vec<f32>) {
        setup_with(Kind::Gcnii)
    }

    pub fn setup_with(kind: Kind) -> (GcniiStar, Graph, Vec<f32>) {
        let cfg = ModelConfig {
            classes: 3,
            hidden: 5,
            depth: 3,
            kind,
        };
        let vocab = TypeVocab::new(vec!["a".into(), "b".into()]);
        let m = GcniiStar::new(cfg, vocab, &mut Rng::new(3));
        let mut g = Graph::new(5, &[(0, 1), (1, 2), (2, 3), (3, 4), (0, 4), (1, 3)]).unwrap();
        g.types = ["a", "b", "a", "a", "b"].map(String::from).to_vec();
        let x = m.vocab.initial_matrix(&g);
        (m, g, x)
    }

    fn loss(m: &GcniiStar, g: &Graph, x: &[f32]) -> f32 {
        cross_entropy(&m.logits(g, x), 1)
    }

    #[test]
    fn gradients_match_finite_differences() {
        let (m, g, x) = setup();
        assert_eq!(m.params.len(), 2 + 2 * m.cfg.depth + 2);
        check_gradients(&m, &g, &x);
    }

    #[test]
    fn attention_gradients_match_finite_differences() {
        let (mut m, g, x) = setup_with(Kind::Gatii);
        assert_eq!(m.params.len(), 2 + 2 * m.cfg.depth + 2 + m.cfg.depth);
        assert_eq!(m.param_names().len(), m.params.len());
        // a larger attention vector, so the attention is far from uniform and its gradient matters
        let first = m.att(1);
        m.params[first..].iter_mut().flatten().enumerate().for_each(|(i, v)| *v = ((i % 7) as f32 - 3.0) * 0.4);
        check_gradients(&m, &g, &x);
        assert!(m.forward(&g, &x).pooled.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn graphgps_gradients_match_finite_differences() {
        let (m, g, x) = setup_with(Kind::GraphGps);
        assert_eq!(m.param_names().len(), m.params.len());
        assert_eq!(m.params.len(), 2 + 2 * m.cfg.depth + 2 + 4 + 10 * m.cfg.depth);
        check_gradients(&m, &g, &x);
    }

    fn check_gradients(m: &GcniiStar, g: &Graph, x: &[f32]) {
        let grads = m.example_grads(g, x, 1, 1, false).grads;
        let eps = 1e-3;
        for t in 0..m.params.len() {
            for i in (0..m.params[t].len()).step_by(3) {
                let bumped = |delta: f32| {
                    let mut m2 = m.clone();
                    m2.params[t][i] += delta;
                    loss(&m2, g, x)
                };
                let num = (bumped(eps) - bumped(-eps)) / (2.0 * eps);
                assert!(
                    (num - grads[t][i]).abs() < 2e-3 + 0.05 * num.abs(),
                    "tensor {t}[{i}]: numeric {num}, analytic {}",
                    grads[t][i]
                );
            }
        }
    }

    #[test]
    fn names_and_shapes_match_the_params() {
        let (m, _, _) = setup();
        assert_eq!(m.param_names().len(), m.params.len());
        assert!(m
            .param_shapes()
            .iter()
            .zip(&m.params)
            .all(|(&(r, c), p)| r * c == p.len()));
        assert_eq!(m.param_names()[2], "L01.W1");
        assert_eq!(m.param_names()[2 + m.cfg.depth], "L01.W2");
    }

    #[test]
    fn probes_see_every_element() {
        let (m, g, x) = setup();
        assert!(m.example_grads(&g, &x, 1, 1, false).probes.is_empty());
        let probes = m.example_grads(&g, &x, 1, 1, true).probes;
        assert_eq!(probes.len(), m.cfg.depth + 1);
        assert_eq!(m.probe_names().len(), probes.len());
        assert!(probes.iter().all(|p| p.len() == m.cfg.hidden * g.n));
    }

    #[test]
    fn sgd_step_lowers_the_loss() {
        let (m, g, x) = setup();
        let before = loss(&m, &g, &x);
        let grads = m.example_grads(&g, &x, 1, 1, false).grads;
        let after = loss(&m.sgd_step(&grads, 0.05), &g, &x);
        assert!(after < before);
    }
}
