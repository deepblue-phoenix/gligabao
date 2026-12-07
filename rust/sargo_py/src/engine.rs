//! `Sargo`: the models of a config or a models directory, and every operation on them.

use crate::convert::{self, bad_request, from_router, from_user};
use crate::graph::{Graph, NewNode};
use crate::results::{self, Enrichment, Inference, RunMetrics, Job, LinkEval, LinkPrediction, TrainStatus};
use numpy::ToPyArray;
use pyo3::exceptions::PyTimeoutError;
use pyo3::prelude::*;
use sargo::api::Gcnii;
use sargo::config::Config;
use sargo::gcnii::dataset::{samples_from_graphs, Sample};
use sargo::gcnii::engine::Kind;
use sargo::gcnii::enrich::{self, Proposal};
use sargo::gcnii::graph::Graph as CoreGraph;
use sargo::gcnii::link::Method;
use sargo::gcnii::link_eval::{compare_typed, EvalOptions};
use sargo::gcnii::link_train::{Encoder, LinkOptions};
use sargo::gcnii::model::kind_named;
use sargo::gcnii::train::{classify, classify_measured, TrainOptions};
use sargo::gcnii::users::{check_link_options, check_train_options, link_mode, JobState, UserModels};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The graph models: `Sargo(models_dir="...")` for per-user models (training and inference by `user_id`), `Sargo(weights="model.weights")` for one
/// global model (inference without a `user_id`), or `Sargo(config="config.toml")` for what the `[gcnii]` section of a sargo config says. The
/// keyword arguments override the config. With nothing, only what needs no stored model works (nothing: every call raises `NotConfigured`).
///
/// `model` (where a training takes it) is "gcnii", "gatii" or "graphgps".
#[pyclass(frozen, module = "gligabao_sargo")]
pub struct Sargo {
    gcnii: Gcnii,
}

/// The graphs of a training set as (graph, class) pairs; `labels` has one class name per graph.
fn labelled(graphs: &[PyRef<'_, Graph>], labels: Option<Vec<String>>, what: &str) -> Result<Vec<(CoreGraph, Option<String>)>, String> {
    match labels {
        Some(labels) if labels.len() != graphs.len() => Err(format!("{what}: {} graphs but {} labels", graphs.len(), labels.len())),
        Some(labels) => Ok(graphs.iter().zip(labels).map(|(g, l)| ((*g.inner).clone(), Some(l))).collect()),
        None => Ok(graphs.iter().map(|g| ((*g.inner).clone(), None)).collect()),
    }
}

/// The graphs as samples for the enrichment task; an error for a graph without a `base`.
fn enriched_samples(graphs: &[PyRef<'_, Graph>]) -> Result<Vec<Sample>, String> {
    graphs
        .iter()
        .enumerate()
        .map(|(i, g)| match g.inner.base {
            None => Err(format!("graphs[{i}] has no base (it is not an enriched graph)")),
            Some(_) => Ok(Sample {
                path: format!("graphs[{i}]"),
                graph: (*g.inner).clone(),
                label: 0,
            }),
        })
        .collect()
}

fn kind_of(model: Option<&str>) -> Result<Kind, String> {
    model.map_or(Ok(Kind::Gcnii), kind_named)
}

#[allow(clippy::too_many_arguments)]
fn train_options(
    model: Option<&str>,
    epochs: Option<usize>,
    lr: Option<f32>,
    batch: Option<usize>,
    hidden: Option<usize>,
    depth: Option<usize>,
    seed: Option<u64>,
    metrics: bool,
) -> Result<TrainOptions, String> {
    let d = TrainOptions::default();
    Ok(TrainOptions {
        epochs: epochs.unwrap_or(d.epochs),
        lr: lr.unwrap_or(d.lr),
        batch: batch.unwrap_or(d.batch),
        hidden: hidden.unwrap_or(d.hidden),
        depth: depth.unwrap_or(d.depth),
        kind: kind_of(model)?,
        seed: seed.unwrap_or(d.seed),
        grad_stats: None,
        grad_map: None,
        metrics,
    })
}

impl Sargo {
    fn users(&self, py: Python<'_>) -> PyResult<&Arc<UserModels>> {
        self.gcnii.users().map_err(|e| from_router(py, e))
    }
}

#[pymethods]
impl Sargo {
    #[new]
    #[pyo3(signature = (config=None, *, config_toml=None, models_dir=None, weights=None, classes=None))]
    fn new(
        py: Python<'_>,
        config: Option<PathBuf>,
        config_toml: Option<String>,
        models_dir: Option<PathBuf>,
        weights: Option<PathBuf>,
        classes: Option<Vec<String>>,
    ) -> PyResult<Sargo> {
        let text = match (&config, config_toml) {
            (Some(_), Some(_)) => return Err(bad_request(py, "give config or config_toml, not both")),
            (Some(path), None) => Some(std::fs::read_to_string(path).map_err(|err| bad_request(py, &format!("cannot read config {}: {err}", path.display())))?),
            (None, text) => text,
        };
        let from_file = match text {
            Some(text) => Config::parse(&text).map_err(|err| bad_request(py, &format!("config: {err}")))?,
            None => Config::default(),
        };
        let path = |p: PathBuf| p.to_string_lossy().into_owned();
        let config = Config {
            gcnii: sargo::config::GcniiConfig {
                weights: weights.map_or(from_file.gcnii.weights.clone(), path),
                classes: classes.unwrap_or_else(|| from_file.gcnii.classes.clone()),
                models_dir: models_dir.map_or(from_file.gcnii.models_dir.clone(), path),
            },
            ..from_file
        };
        let gcnii = py
            .allow_threads(|| Gcnii::from_config(&config))
            .map_err(|err| bad_request(py, &err))?;
        Ok(Sargo { gcnii })
    }

    /// The class names of a model: the user's, or the global one's.
    #[pyo3(signature = (user_id=None))]
    fn classes(&self, py: Python<'_>, user_id: Option<String>) -> PyResult<Vec<String>> {
        py.allow_threads(|| self.gcnii.model(user_id.as_deref()).map(|m| m.classes().to_vec()))
            .map_err(|e| from_router(py, e))
    }

    /// Whether `user_id` has a trained model (False if there is no models directory).
    fn has_model(&self, py: Python<'_>, user_id: String) -> PyResult<bool> {
        match self.gcnii.users() {
            Err(_) => Ok(false),
            Ok(users) => py
                .allow_threads(|| users.get(&user_id).map(|m| m.is_some()))
                .map_err(|e| from_user(py, e)),
        }
    }

    /// Classifies a graph with the model of `user_id` (or the global one). `classes` overrides the class names of the model. With
    /// `metrics=True` the result's `metrics` is a `RunMetrics` of the forward pass (counters, estimated FLOPs, time); without it nothing is
    /// measured.
    #[pyo3(signature = (graph, *, user_id=None, classes=None, metrics=false))]
    fn infer(&self, py: Python<'_>, graph: &Graph, user_id: Option<String>, classes: Option<Vec<String>>, metrics: bool) -> PyResult<Inference> {
        let graph = Arc::clone(&graph.inner);
        py.allow_threads(|| {
            let model = self.gcnii.model(user_id.as_deref())?;
            let classes = classes.as_deref().unwrap_or(model.classes());
            Ok(if metrics {
                classify_measured(model.model(), &graph, classes)
            } else {
                (classify(model.model(), &graph, classes), None)
            })
        })
        .map(|(inference, measured)| Inference::with_metrics(inference, measured))
        .map_err(|e| from_router(py, e))
    }

    /// The embedding of a graph (a float32 array of `hidden` values, the same length for every graph of the model), optionally scaled to
    /// unit length. With `metrics=True` it returns `(embedding, RunMetrics or None)` instead of the array.
    #[pyo3(signature = (graph, *, user_id=None, normalize=false, metrics=false))]
    fn embed<'py>(&self, py: Python<'py>, graph: &Graph, user_id: Option<String>, normalize: bool, metrics: bool) -> PyResult<PyObject> {
        let graph = Arc::clone(&graph.inner);
        let (embedding, measured) = py
            .allow_threads(|| {
                let model = self.gcnii.model(user_id.as_deref())?;
                Ok(if metrics {
                    sargo::gcnii::embed::embed_measured(model.model(), &graph, normalize)
                } else {
                    (sargo::gcnii::embed::embed(model.model(), &graph, normalize), None)
                })
            })
            .map_err(|e| from_router(py, e))?;
        let array = embedding.to_pyarray(py);
        if metrics {
            Ok((array, measured.map(RunMetrics::new)).into_pyobject(py)?.into_any().unbind())
        } else {
            Ok(array.into_any().unbind())
        }
    }

    /// Scores a new node (`node`, default: no name, no type, no known neighbours) against every node of the graph, best first (the best
    /// `top_k` if given). `method` is "cosine" or "head" (default: the head if the model has one).
    #[pyo3(signature = (graph, node=None, *, user_id=None, top_k=None, method=None))]
    fn link(
        &self,
        py: Python<'_>,
        graph: &Graph,
        node: Option<&NewNode>,
        user_id: Option<String>,
        top_k: Option<usize>,
        method: Option<&str>,
    ) -> PyResult<LinkPrediction> {
        if top_k == Some(0) {
            return Err(bad_request(py, "top_k must be a whole number >= 1"));
        }
        let method = method.map(Method::parse).transpose().map_err(|e| bad_request(py, &e))?;
        let (graph, node) = (Arc::clone(&graph.inner), node.map_or_else(Default::default, NewNode::core));
        py.allow_threads(|| {
            let model = self.gcnii.model(user_id.as_deref())?;
            sargo::gcnii::link::rank(model.model(), &graph, &node, top_k, method).map_err(|e| sargo::error::RouterError::new(400, &e))
        })
        .map(LinkPrediction::new)
        .map_err(|e| from_router(py, e))
    }

    /// Tests both ways to predict links (cosine and head) on nodes held out of `graphs`: up to `nodes` per graph, `reveal` of their neighbours
    /// given as known. In-sample for the graphs the model was trained on.
    #[pyo3(signature = (graphs, *, user_id=None, nodes=5, reveal=0.5, seed=1))]
    fn link_eval(&self, py: Python<'_>, graphs: Vec<PyRef<'_, Graph>>, user_id: Option<String>, nodes: usize, reveal: f32, seed: u64) -> PyResult<LinkEval> {
        if nodes < 1 {
            return Err(bad_request(py, "nodes must be a whole number >= 1"));
        }
        if !(reveal > 0.0 && reveal < 1.0) {
            return Err(bad_request(py, "reveal must be a number between 0 and 1"));
        }
        let samples: Vec<Sample> = graphs
            .iter()
            .enumerate()
            .map(|(i, g)| Sample {
                path: format!("graphs[{i}]"),
                graph: (*g.inner).clone(),
                label: 0,
            })
            .collect();
        py.allow_threads(|| {
            let model = self.gcnii.model(user_id.as_deref()).map_err(|e| (e.status, e.message))?;
            compare_typed(model.model(), &samples, &EvalOptions { nodes, reveal, seed }).map_err(|e| (400, e))
        })
        .map(|e| results::link_eval(&e))
        .map_err(|e| from_user(py, e))
    }

    /// Starts training the classifier of `user_id` in the background and returns the running `Job`; a finished model replaces the user's
    /// previous one. `labels` is one class name per graph; `validation` / `validation_labels` are graphs the model is not trained on, scored
    /// at the end. With `wait=True` it returns when the training ends (the finished `Job`; raises `TrainingFailed` if it failed).
    #[pyo3(signature = (user_id, graphs, labels, *, validation=None, validation_labels=None, model=None, epochs=None, lr=None, batch=None, hidden=None, depth=None, seed=None, metrics=false, wait=false))]
    #[allow(clippy::too_many_arguments)]
    fn train(
        &self,
        py: Python<'_>,
        user_id: String,
        graphs: Vec<PyRef<'_, Graph>>,
        labels: Vec<String>,
        validation: Option<Vec<PyRef<'_, Graph>>>,
        validation_labels: Option<Vec<String>>,
        model: Option<&str>,
        epochs: Option<usize>,
        lr: Option<f32>,
        batch: Option<usize>,
        hidden: Option<usize>,
        depth: Option<usize>,
        seed: Option<u64>,
        metrics: bool,
        wait: bool,
    ) -> PyResult<Job> {
        let users = Arc::clone(self.users(py)?);
        let opts = train_options(model, epochs, lr, batch, hidden, depth, seed, metrics).map_err(|e| bad_request(py, &e))?;
        check_train_options(&opts).map_err(|e| from_user(py, e))?;
        let train = labelled(&graphs, Some(labels), "graphs").map_err(|e| bad_request(py, &e))?;
        let val = labelled(&validation.unwrap_or_default(), validation_labels, "validation")
            .map_err(|e| bad_request(py, &e))?;
        let (samples, val_samples, classes) = samples_from_graphs(train, val, None).map_err(|e| bad_request(py, &e))?;
        let job = users
            .start_samples(&user_id, samples, val_samples, classes, opts)
            .map_err(|e| from_user(py, e))?;
        self.finish_start(py, &users, &user_id, job, wait)
    }

    /// Starts the link-prediction training of `user_id` (a link head, and with `encoder="train"` the encoder too) in the background. `labels`
    /// are only needed with `class_weight` > 0. `encoder` is "frozen" (the default when starting from the user's model: it keeps classifying
    /// as before and gets a head) or "train"; `init` (start from the user's current model) defaults to True for a frozen encoder, else False.
    /// `holdout` is the fraction of the edges of a graph taken out as positive pairs each epoch. See `train` for the rest.
    #[pyo3(signature = (user_id, graphs, *, labels=None, validation=None, validation_labels=None, model=None, epochs=None, lr=None, batch=None, hidden=None, depth=None, seed=None, holdout=0.2, encoder=None, class_weight=0.0, init=None, metrics=false, wait=false))]
    #[allow(clippy::too_many_arguments)]
    fn train_link(
        &self,
        py: Python<'_>,
        user_id: String,
        graphs: Vec<PyRef<'_, Graph>>,
        labels: Option<Vec<String>>,
        validation: Option<Vec<PyRef<'_, Graph>>>,
        validation_labels: Option<Vec<String>>,
        model: Option<&str>,
        epochs: Option<usize>,
        lr: Option<f32>,
        batch: Option<usize>,
        hidden: Option<usize>,
        depth: Option<usize>,
        seed: Option<u64>,
        holdout: f32,
        encoder: Option<&str>,
        class_weight: f32,
        init: Option<bool>,
        metrics: bool,
        wait: bool,
    ) -> PyResult<Job> {
        let users = Arc::clone(self.users(py)?);
        let base = train_options(model, epochs, lr, batch, hidden, depth, seed, metrics).map_err(|e| bad_request(py, &e))?;
        let encoder = encoder.map(Encoder::parse).transpose().map_err(|e| bad_request(py, &e))?;
        let (encoder, from_current) = link_mode(encoder, init, class_weight).map_err(|e| from_user(py, e))?;
        let opts = LinkOptions {
            epochs: base.epochs,
            lr: base.lr,
            batch: base.batch,
            hidden: base.hidden,
            depth: base.depth,
            kind: base.kind,
            seed: base.seed,
            holdout,
            encoder,
            class_weight,
            metrics: base.metrics,
        };
        check_link_options(&opts).map_err(|e| from_user(py, e))?;
        let default_class = if class_weight > 0.0 { None } else { Some("_") };
        let train = labelled(&graphs, labels, "graphs").map_err(|e| bad_request(py, &e))?;
        let val = labelled(&validation.unwrap_or_default(), validation_labels, "validation")
            .map_err(|e| bad_request(py, &e))?;
        let (samples, val_samples, classes) = samples_from_graphs(train, val, default_class).map_err(|e| bad_request(py, &e))?;
        let job = users
            .start_link_samples(&user_id, samples, val_samples, classes, opts, from_current)
            .map_err(|e| from_user(py, e))?;
        self.finish_start(py, &users, &user_id, job, wait)
    }

    /// Proposes the grounding of a graph (the concepts) to an ontology (a graph too): for each concept the `top_k` ontology nodes with the best
    /// score, only those scoring at least `threshold`. The model is one trained with `train_enrich`. `method` is "cosine" or "head" (default:
    /// the head if the model has one).
    #[pyo3(signature = (graph, ontology, *, user_id=None, top_k=3, threshold=0.0, method=None))]
    fn enrich(&self, py: Python<'_>, graph: &Graph, ontology: &Graph, user_id: Option<String>, top_k: usize, threshold: f32, method: Option<&str>) -> PyResult<Enrichment> {
        if top_k == 0 {
            return Err(bad_request(py, "top_k must be a whole number >= 1"));
        }
        let method = method.map(Method::parse).transpose().map_err(|e| bad_request(py, &e))?;
        let (graph, onto) = (Arc::clone(&graph.inner), Arc::clone(&ontology.inner));
        py.allow_threads(|| {
            let model = self.gcnii.model(user_id.as_deref())?;
            enrich::rank(model.model(), &graph, &onto, method, Proposal { top_k, threshold }).map_err(|e| sargo::error::RouterError::new(400, &e))
        })
        .map(|doc| results::enrichment(&doc))
        .map_err(|e| from_router(py, e))
    }

    /// Tests a model on enriched graphs (graphs with a `base`) with their grounding hidden: for each concept the ontology nodes are ranked and
    /// the grounded ones are the targets. Both ways to score (cosine and head), `cases` being the number of concepts.
    #[pyo3(signature = (graphs, *, user_id=None))]
    fn enrich_eval(&self, py: Python<'_>, graphs: Vec<PyRef<'_, Graph>>, user_id: Option<String>) -> PyResult<LinkEval> {
        let samples = enriched_samples(&graphs).map_err(|e| bad_request(py, &e))?;
        py.allow_threads(|| {
            let model = self.gcnii.model(user_id.as_deref()).map_err(|e| (e.status, e.message))?;
            let cosine = enrich::measure(model.model(), &samples, Method::Cosine).map_err(|e| (400, e))?;
            let head = model
                .model()
                .link
                .as_ref()
                .map(|_| enrich::measure(model.model(), &samples, Method::Head))
                .transpose()
                .map_err(|e| (400, e))?;
            Ok((cosine, head))
        })
        .map(|(cosine, head)| results::link_eval_of(cosine, head))
        .map_err(|e| from_user(py, e))
    }

    /// Starts the enrichment training of `user_id` in the background: `graphs` are enriched graphs (each with a `base`: the concepts first, then
    /// the ontology nodes, the edges between them the grounding). Each epoch the grounding of every graph is hidden from the encoder and is
    /// what the link head and the encoder learn to predict (`train_link` with an encoder that trains, from scratch). `validation` graphs are
    /// scored at the end (`Job.val_link_eval` is the node-prediction score: use `enrich_eval` for the enrichment one). See `train` for the rest.
    #[pyo3(signature = (user_id, graphs, *, validation=None, model=None, epochs=None, lr=None, batch=None, hidden=None, depth=None, seed=None, metrics=false, wait=false))]
    #[allow(clippy::too_many_arguments)]
    fn train_enrich(
        &self,
        py: Python<'_>,
        user_id: String,
        graphs: Vec<PyRef<'_, Graph>>,
        validation: Option<Vec<PyRef<'_, Graph>>>,
        model: Option<&str>,
        epochs: Option<usize>,
        lr: Option<f32>,
        batch: Option<usize>,
        hidden: Option<usize>,
        depth: Option<usize>,
        seed: Option<u64>,
        metrics: bool,
        wait: bool,
    ) -> PyResult<Job> {
        let users = Arc::clone(self.users(py)?);
        let base = train_options(model, epochs, lr, batch, hidden, depth, seed, metrics).map_err(|e| bad_request(py, &e))?;
        let opts = LinkOptions {
            epochs: base.epochs,
            lr: base.lr,
            batch: base.batch,
            hidden: base.hidden,
            depth: base.depth,
            kind: base.kind,
            seed: base.seed,
            holdout: 0.2,
            encoder: Encoder::Train,
            class_weight: 0.0,
            metrics: base.metrics,
        };
        check_link_options(&opts).map_err(|e| from_user(py, e))?;
        let validation = validation.unwrap_or_default();
        enriched_samples(&graphs).map_err(|e| bad_request(py, &e))?;
        enriched_samples(&validation).map_err(|e| bad_request(py, &e))?;
        let train = labelled(&graphs, None, "graphs").map_err(|e| bad_request(py, &e))?;
        let val = labelled(&validation, None, "validation").map_err(|e| bad_request(py, &e))?;
        let (samples, val_samples, classes) = samples_from_graphs(train, val, Some("_")).map_err(|e| bad_request(py, &e))?;
        let job = users
            .start_link_samples(&user_id, samples, val_samples, classes, opts, false)
            .map_err(|e| from_user(py, e))?;
        self.finish_start(py, &users, &user_id, job, wait)
    }

    /// The state of the last training of `user_id`.
    fn train_status(&self, py: Python<'_>, user_id: String) -> PyResult<TrainStatus> {
        let users = self.users(py)?;
        py.allow_threads(|| users.train_status(&user_id))
            .map(|s| results::train_status(&s))
            .map_err(|e| from_user(py, e))
    }

    /// Stops the running training of `user_id` (it ends as "cancelled" at its next batch and the previous model is kept); raises
    /// `TrainingConflict` if the user is not training.
    fn train_cancel(&self, py: Python<'_>, user_id: String) -> PyResult<TrainStatus> {
        let users = self.users(py)?;
        py.allow_threads(|| users.cancel_training(&user_id))
            .map(|s| results::train_status(&s))
            .map_err(|e| from_user(py, e))
    }

    /// Waits until the training of `user_id` is not running (at most `timeout` seconds, else `TimeoutError`) and returns its status. Ctrl-C works.
    #[pyo3(signature = (user_id, timeout=None))]
    fn wait(&self, py: Python<'_>, user_id: String, timeout: Option<f64>) -> PyResult<TrainStatus> {
        let users = Arc::clone(self.users(py)?);
        self.wait_until_over(py, &users, &user_id, timeout)
    }

    fn __repr__(&self) -> String {
        "Sargo()".to_string()
    }
}

impl Sargo {
    fn wait_until_over(&self, py: Python<'_>, users: &Arc<UserModels>, user_id: &str, timeout: Option<f64>) -> PyResult<TrainStatus> {
        let start = Instant::now();
        loop {
            let status = py.allow_threads(|| users.train_status(user_id)).map_err(|e| from_user(py, e))?;
            if status.job.as_ref().map_or(true, |j| j.state != JobState::Running) {
                return Ok(results::train_status(&status));
            }
            py.check_signals()?;
            if timeout.is_some_and(|t| start.elapsed().as_secs_f64() > t) {
                return Err(PyTimeoutError::new_err(format!("the training of {user_id} is still running")));
            }
            py.allow_threads(|| std::thread::sleep(Duration::from_millis(20)));
        }
    }

    /// What `train` / `train_link` return: the running job, or (with `wait`) the finished one.
    fn finish_start(&self, py: Python<'_>, users: &Arc<UserModels>, user_id: &str, started: sargo::gcnii::users::Job, wait: bool) -> PyResult<Job> {
        if !wait {
            return Ok(results::job(&started));
        }
        let status = self.wait_until_over(py, users, user_id, None)?;
        let job = status.job.ok_or_else(|| convert::error(py, 500, "the job vanished"))?;
        match (job.state.as_str(), &job.error) {
            ("failed", Some(error)) => Err(convert::error_named(py, "TrainingFailed", error)),
            _ => Ok(job),
        }
    }
}
