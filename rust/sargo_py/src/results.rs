//! The result objects. They are plain data (frozen); arrays are numpy arrays.

use numpy::{PyArray1, ToPyArray};
use pyo3::exceptions::PyIndexError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use sargo::gcnii::engine::Metrics as CoreMetrics;
use sargo::gcnii::link as core_link;
use sargo::gcnii::link_eval as core_eval;
use sargo::gcnii::train::Inference as CoreInference;
use sargo::gcnii::users as core_users;

/// What a call measured, when it was asked to (`metrics=True`): `model` ("gcnii" or "graphgps"; GATII* has no metrics yet, so `metrics` is None),
/// `counters` (dict name -> number: calls, nodes, edges, layers, estimated `forward_flops` / `backward_flops`, `encode_ns` / `backward_ns`, and for
/// training examples `examples`, `correct`, `loss_sum`) and `grads` (dict tensor group -> dict of `count`, `mean`, `l2`, `rms`, `max_abs`,
/// `non_finite`; empty for an inference, there is no backward pass). The FLOPs are estimates from the shapes, not measured.
#[pyclass(frozen, module = "gligabao_sargo")]
#[derive(Clone)]
pub struct RunMetrics {
    inner: CoreMetrics,
}

impl RunMetrics {
    pub fn new(inner: CoreMetrics) -> RunMetrics {
        RunMetrics { inner }
    }
}

#[pymethods]
impl RunMetrics {
    #[getter]
    fn model(&self) -> &'static str {
        self.inner.model()
    }

    #[getter]
    fn counters<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        self.inner.counters().into_iter().try_for_each(|(k, v)| d.set_item(k, v))?;
        Ok(d)
    }

    #[getter]
    fn grads<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        self.inner
            .grads()
            .into_iter()
            .filter(|(_, g)| g.count + g.non_finite > 0)
            .try_for_each(|(name, g)| {
                let s = PyDict::new(py);
                s.set_item("count", g.count)?;
                s.set_item("mean", g.mean())?;
                s.set_item("l2", g.l2())?;
                s.set_item("rms", g.rms())?;
                s.set_item("max_abs", g.max_abs)?;
                s.set_item("non_finite", g.non_finite)?;
                d.set_item(name, s)
            })?;
        Ok(d)
    }

    /// `{"model", "counters", "grads"}`.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("model", self.model())?;
        d.set_item("counters", self.counters(py)?)?;
        d.set_item("grads", self.grads(py)?)?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        let c = self.inner.counters();
        let get = |k: &str| c.iter().find(|(n, _)| *n == k).map_or(0.0, |(_, v)| *v);
        format!("RunMetrics(model={:?}, forward_flops={}, encode_ns={})", self.model(), get("forward_flops"), get("encode_ns"))
    }
}

/// The class of a graph: `class_name`, `class_index`, `logits` and `probs` (float32 arrays, in class order), `classes` (the names), `nodes`
/// and `edges` of the graph. `probabilities` is the dict class name -> probability.
#[pyclass(frozen, module = "gligabao_sargo")]
pub struct Inference {
    inner: CoreInference,
    metrics: Option<RunMetrics>,
}

impl Inference {
    pub fn new(inner: CoreInference) -> Inference {
        Inference { inner, metrics: None }
    }

    /// With the metrics of the pass (`Sargo.infer(..., metrics=True)`).
    pub fn with_metrics(inner: CoreInference, metrics: Option<CoreMetrics>) -> Inference {
        Inference { inner, metrics: metrics.map(RunMetrics::new) }
    }
}

#[pymethods]
impl Inference {
    /// The `RunMetrics` of the call, if it was made with `metrics=True` (and the model has metrics), else None.
    #[getter]
    fn metrics(&self) -> Option<RunMetrics> {
        self.metrics.clone()
    }

    #[getter]
    fn class_name(&self) -> String {
        self.inner.class.clone()
    }

    #[getter]
    fn class_index(&self) -> usize {
        self.inner.index
    }

    #[getter]
    fn logits<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        self.inner.logits.to_pyarray(py)
    }

    #[getter]
    fn probs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        self.inner.probabilities.iter().map(|(_, p)| *p).collect::<Vec<_>>().to_pyarray(py)
    }

    #[getter]
    fn classes(&self) -> Vec<String> {
        self.inner.probabilities.iter().map(|(name, _)| name.clone()).collect()
    }

    #[getter]
    fn probabilities<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        for (name, p) in &self.inner.probabilities {
            dict.set_item(name, p)?;
        }
        Ok(dict)
    }

    #[getter]
    fn nodes(&self) -> usize {
        self.inner.nodes
    }

    #[getter]
    fn edges(&self) -> usize {
        self.inner.edges
    }

    fn __repr__(&self) -> String {
        let p = self.inner.probabilities.get(self.inner.index).map_or(0.0, |(_, p)| *p);
        format!("Inference(class_name={:?}, probability={p:.4})", self.inner.class)
    }
}

/// One entry of a link prediction.
#[pyclass(frozen, get_all, module = "gligabao_sargo")]
#[derive(Clone)]
pub struct LinkScore {
    pub node: usize,
    pub name: Option<String>,
    pub score: f32,
    /// True for a node in `neighbors` (a link already known).
    pub connected: bool,
}

#[pymethods]
impl LinkScore {
    fn __repr__(&self) -> String {
        format!("LinkScore(node={}, score={:.4}, connected={})", self.node, self.score, self.connected)
    }
}

/// The scores of a new node against every node of the graph, best first: `method` ("cosine" or "head"), `node` (the index the new node
/// has in the grown graph), `nodes`, and the arrays `indices` (int64), `scores` (float32) and `connected` (bool), one entry per ranked node.
/// It is a sequence of `LinkScore`.
#[pyclass(frozen, module = "gligabao_sargo")]
pub struct LinkPrediction {
    inner: core_link::LinkPrediction,
}

impl LinkPrediction {
    pub fn new(inner: core_link::LinkPrediction) -> LinkPrediction {
        LinkPrediction { inner }
    }
}

fn score(s: &core_link::LinkScore) -> LinkScore {
    LinkScore {
        node: s.node,
        name: s.name.clone(),
        score: s.score,
        connected: s.connected,
    }
}

#[pymethods]
impl LinkPrediction {
    #[getter]
    fn method(&self) -> &'static str {
        self.inner.method.name()
    }

    #[getter]
    fn node(&self) -> usize {
        self.inner.node
    }

    #[getter]
    fn nodes(&self) -> usize {
        self.inner.nodes
    }

    #[getter]
    fn indices<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        self.inner.scores.iter().map(|s| s.node as i64).collect::<Vec<_>>().to_pyarray(py)
    }

    #[getter]
    fn scores<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        self.inner.scores.iter().map(|s| s.score).collect::<Vec<_>>().to_pyarray(py)
    }

    #[getter]
    fn connected<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        self.inner.scores.iter().map(|s| s.connected).collect::<Vec<_>>().to_pyarray(py)
    }

    fn entries(&self) -> Vec<LinkScore> {
        self.inner.scores.iter().map(score).collect()
    }

    fn __len__(&self) -> usize {
        self.inner.scores.len()
    }

    fn __getitem__(&self, i: isize) -> PyResult<LinkScore> {
        let len = self.inner.scores.len() as isize;
        let at = if i < 0 { i + len } else { i };
        usize::try_from(at)
            .ok()
            .and_then(|at| self.inner.scores.get(at))
            .map(score)
            .ok_or_else(|| PyIndexError::new_err("LinkPrediction index out of range"))
    }

    fn __repr__(&self) -> String {
        format!("LinkPrediction(method={:?}, entries={})", self.inner.method.name(), self.inner.scores.len())
    }
}

/// The mean metrics of one way to predict links over the held-out cases: `auc`, `mrr` and `hits_at_10`.
#[pyclass(frozen, get_all, module = "gligabao_sargo")]
#[derive(Clone)]
pub struct Metrics {
    pub cases: usize,
    pub auc: f32,
    pub mrr: f32,
    pub hits_at_10: f32,
}

#[pymethods]
impl Metrics {
    fn __repr__(&self) -> String {
        format!("Metrics(cases={}, auc={:.4}, mrr={:.4}, hits_at_10={:.4})", self.cases, self.auc, self.mrr, self.hits_at_10)
    }
}

fn metrics(m: &core_eval::Metrics) -> Metrics {
    Metrics {
        cases: m.cases,
        auc: m.auc,
        mrr: m.mrr,
        hits_at_10: m.hits_at_10,
    }
}

/// Both ways to predict links (`cosine` and `head`, None for a model without a link head) tested on the same held-out nodes.
#[pyclass(frozen, get_all, module = "gligabao_sargo")]
#[derive(Clone)]
pub struct LinkEval {
    pub cases: usize,
    pub cosine: Metrics,
    pub head: Option<Metrics>,
}

#[pymethods]
impl LinkEval {
    fn __repr__(&self) -> String {
        format!("LinkEval(cases={}, cosine={}, head={})", self.cases, self.cosine.__repr__(), self.head.as_ref().map_or("None".to_string(), |h| h.__repr__()))
    }
}

/// A `LinkEval` of the metrics of the two scoring methods.
pub fn link_eval_of(cosine: core_eval::Metrics, head: Option<core_eval::Metrics>) -> LinkEval {
    LinkEval {
        cases: cosine.cases,
        cosine: metrics(&cosine),
        head: head.as_ref().map(metrics),
    }
}

pub fn link_eval(e: &core_eval::LinkEval) -> LinkEval {
    LinkEval {
        cases: e.cases,
        cosine: metrics(&e.cosine),
        head: e.head.as_ref().map(metrics),
    }
}

/// One training of a user. `state` is "running", "done", "failed" or "cancelled"; `task` "classify" or "link". The numbers of a done job:
/// `accuracy`, `loss` (and `val_accuracy`, `val_loss` with validation graphs) for a classification training; `link_loss`, `link_eval` and
/// `val_link_eval` for a link training (`link_eval_error` when they could not be computed).
#[pyclass(frozen, get_all, module = "gligabao_sargo")]
#[derive(Clone)]
pub struct Job {
    pub state: String,
    pub task: String,
    pub graphs: usize,
    pub validation_graphs: usize,
    pub classes: Vec<String>,
    pub epochs: usize,
    pub encoder: Option<String>,
    pub from_current: Option<bool>,
    pub started_unix: u64,
    pub finished_unix: Option<u64>,
    pub error: Option<String>,
    pub accuracy: Option<f32>,
    pub loss: Option<f32>,
    pub val_accuracy: Option<f32>,
    pub val_loss: Option<f32>,
    pub link_loss: Option<f32>,
    pub link_eval: Option<LinkEval>,
    pub val_link_eval: Option<LinkEval>,
    pub link_eval_error: Option<String>,
    /// The `RunMetrics` of the training passes if it was started with `metrics=True` (live while running), else None.
    pub metrics: Option<RunMetrics>,
}

#[pymethods]
impl Job {
    fn __repr__(&self) -> String {
        format!("Job(state={:?}, task={:?}, graphs={}, epochs={})", self.state, self.task, self.graphs, self.epochs)
    }
}

pub fn job(j: &core_users::Job) -> Job {
    use core_users::Outcome;
    let (mut accuracy, mut loss, mut val_accuracy, mut val_loss) = (None, None, None, None);
    let (mut link_loss, mut le, mut val_le, mut le_error) = (None, None, None, None);
    match &j.outcome {
        Some(Outcome::Classify { accuracy: a, loss: l, validation }) => {
            (accuracy, loss) = (Some(*a), Some(*l));
            (val_accuracy, val_loss) = (validation.map(|v| v.0), validation.map(|v| v.1));
        }
        Some(Outcome::Link { link_loss: l, link_eval: e, validation }) => {
            link_loss = Some(*l);
            match e {
                Ok(e) => le = Some(link_eval(e)),
                Err(err) => le_error = Some(err.clone()),
            }
            val_le = validation.as_ref().and_then(|v| v.as_ref().ok()).map(link_eval);
        }
        None => {}
    }
    Job {
        state: j.state.name().to_string(),
        task: j.task.name().to_string(),
        graphs: j.graphs,
        validation_graphs: j.validation_graphs,
        classes: j.classes.clone(),
        epochs: j.epochs,
        encoder: j.encoder.clone(),
        from_current: j.from_current,
        started_unix: j.started_unix,
        finished_unix: j.finished_unix,
        error: j.error.clone(),
        accuracy,
        loss,
        val_accuracy,
        val_loss,
        link_loss,
        link_eval: le,
        val_link_eval: val_le,
        link_eval_error: le_error,
        metrics: j.metrics.map(RunMetrics::new),
    }
}

/// The state of the last training of a user: `trained` (a model is saved), `job` (None if the user never trained), and the progress of a
/// running job: `epoch`, `epoch_loss`; `epoch_losses` has the mean loss of every finished epoch.
#[pyclass(frozen, get_all, module = "gligabao_sargo")]
#[derive(Clone)]
pub struct TrainStatus {
    pub user_id: String,
    pub trained: bool,
    pub job: Option<Job>,
    pub epoch: Option<usize>,
    pub epoch_loss: Option<f32>,
    pub epoch_losses: Option<Vec<f32>>,
}

#[pymethods]
impl TrainStatus {
    fn __repr__(&self) -> String {
        format!("TrainStatus(user_id={:?}, trained={}, job={})", self.user_id, self.trained, self.job.as_ref().map_or("None".to_string(), |j| j.__repr__()))
    }
}

pub fn train_status(s: &core_users::TrainStatus) -> TrainStatus {
    TrainStatus {
        user_id: s.user_id.clone(),
        trained: s.trained,
        job: s.job.as_ref().map(job),
        epoch: s.epoch,
        epoch_loss: s.epoch_loss,
        epoch_losses: s.epoch_losses.clone(),
    }
}

/// One proposed grounding: the concept (a node of the graph), the ontology node (a node of the ontology graph, its own index) and the score.
#[pyclass(frozen, get_all, module = "gligabao_sargo")]
#[derive(Clone)]
pub struct EnrichLink {
    pub concept: usize,
    pub ontology: usize,
    pub score: f32,
    pub name: Option<String>,
    pub ontology_name: Option<String>,
}

#[pymethods]
impl EnrichLink {
    fn __repr__(&self) -> String {
        format!("EnrichLink(concept={}, ontology={}, score={:.4})", self.concept, self.ontology, self.score)
    }
}

/// The groundings proposed for a graph: `method`, `concepts`, `ontology` (the sizes of the two graphs) and `links`, by concept, best first.
#[pyclass(frozen, get_all, module = "gligabao_sargo")]
#[derive(Clone)]
pub struct Enrichment {
    pub method: String,
    pub concepts: usize,
    pub ontology: usize,
    pub links: Vec<EnrichLink>,
}

#[pymethods]
impl Enrichment {
    fn __len__(&self) -> usize {
        self.links.len()
    }

    fn __repr__(&self) -> String {
        format!("Enrichment(method={:?}, concepts={}, links={})", self.method, self.concepts, self.links.len())
    }
}

/// `enrich::rank`'s document as an `Enrichment`.
pub fn enrichment(doc: &serde_json::Value) -> Enrichment {
    let num = |v: &serde_json::Value, k: &str| v[k].as_u64().unwrap_or(0) as usize;
    let text = |v: &serde_json::Value, k: &str| v[k].as_str().map(str::to_string);
    Enrichment {
        method: text(doc, "method").unwrap_or_default(),
        concepts: num(doc, "concepts"),
        ontology: num(doc, "ontology"),
        links: doc["links"]
            .as_array()
            .map(|a| {
                a.iter()
                    .map(|l| EnrichLink {
                        concept: num(l, "concept"),
                        ontology: num(l, "ontology"),
                        score: l["score"].as_f64().unwrap_or(0.0) as f32,
                        name: text(l, "name"),
                        ontology_name: text(l, "ontology_name"),
                    })
                    .collect()
            })
            .unwrap_or_default(),
    }
}
