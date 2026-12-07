//! Per-user GCNII* models: one model per user id, trained on request and served from memory.
//!
//! Layout on disk (`[gcnii] models_dir`): `<models_dir>/<hex of the user id>/model.weights` and `classes.json`. The user id is
//! hex-encoded, so any id is a safe directory name and two ids never collide.
//!
//! Training runs on a background thread (one at a time per user); `start` returns at once and `status` tells how it is going:
//! `running`, `done` (with accuracy / loss on the training data) or `failed` (with the error). A training is a classification training
//! (`start`) or a link-prediction one (`start_link`, see `link_train.rs`; it can start from the user's current model and gives it a link head). A finished model replaces the
//! user's previous one in the in-memory cache and on disk (the weights file is written to a temporary name and renamed).
//!
//! MEMORY NOTE: `UserModels` is shared as `Arc<UserModels>` between the HTTP threads and the training threads. Its two maps are
//! behind `Mutex`es held only for a lookup or an insert, never while training or reading a file. A loaded model is an
//! `Arc<UserModel>`, so inference borrows it without copying the weights and a retrain swaps the `Arc`, never mutating it.

use super::dataset::{samples_from_split, Sample};
use super::link_eval::{compare_typed, EvalOptions, LinkEval};
use super::link_train::{train_link, Encoder, LinkOptions};
use super::model::{kind_of_request, GcniiStar, DEFAULT_DEPTH, DEFAULT_HIDDEN};
use super::train::{evaluate, train_with, TrainControl, TrainOptions};
use super::weights;
use super::engine::{Kind, Metrics};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

const WEIGHTS_FILE: &str = "model.weights";
const CLASSES_FILE: &str = "classes.json";
const MAX_USER_ID_BYTES: usize = 256;

/// A user's trained model and the names of its outputs.
pub struct UserModel {
    pub model: GcniiStar,
    pub classes: Vec<String>,
}

/// An error for the caller: an HTTP-like status and a message.
pub type UserError = (u16, String);

pub struct UserModels {
    dir: PathBuf,
    /// The loaded models with the modification time of the weights file they were loaded from: another process (or another instance of a
    /// cluster, through a restore) may replace the file, and `get` then loads it again.
    models: Mutex<HashMap<String, (Option<SystemTime>, Arc<UserModel>)>>,
    jobs: Mutex<HashMap<String, Job>>,
    /// The control of the running (or last) training of each user: its progress, and the flag that stops it.
    controls: Mutex<HashMap<String, Arc<TrainControl>>>,
}

/// The error a training that was stopped ends with (see `UserModels::cancel`).
const CANCELLED: &str = "cancelled";

fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// The user id as it may be used: non-empty, not absurdly long.
fn check_user_id(user_id: &str) -> Result<(), UserError> {
    match user_id {
        "" => Err((400, "user_id is required".to_string())),
        id if id.len() > MAX_USER_ID_BYTES => Err((400, format!("user_id is longer than {MAX_USER_ID_BYTES} bytes"))),
        _ => Ok(()),
    }
}

/// The directory name of a user: the hex of the id bytes.
fn dir_name(user_id: &str) -> String {
    user_id.bytes().map(|b| format!("{b:02x}")).collect()
}

/// Training options of a request body: every key is optional (`model`, `attention`, `epochs`, `lr`, `batch`, `hidden`, `depth`, `seed`).
/// `model` is `gcnii` (the default), `gatii` or `graphgps`; `attention: true` is the older way to ask for `gatii`.
pub fn options_from_value(doc: &Value) -> Result<TrainOptions, UserError> {
    let num = |key: &str| -> Result<Option<&Value>, UserError> { Ok(doc.get(key).filter(|v| !v.is_null())) };
    let uint = |key: &str, default: u64, min: u64| -> Result<u64, UserError> {
        num(key)?.map_or(Ok(default), |v| {
            v.as_u64()
                .filter(|&n| n >= min)
                .ok_or((400, format!("{key} must be a whole number >= {min}")))
        })
    };
    let lr = num("lr")?.map_or(Ok(0.01), |v| {
        v.as_f64()
            .filter(|&x| x > 0.0 && x.is_finite())
            .ok_or((400, "lr must be a number > 0".to_string()))
    })?;
    Ok(TrainOptions {
        epochs: uint("epochs", 30, 1)? as usize,
        lr: lr as f32,
        batch: uint("batch", 4, 1)? as usize,
        hidden: uint("hidden", DEFAULT_HIDDEN as u64, 1)? as usize,
        depth: uint("depth", DEFAULT_DEPTH as u64, 1)? as usize,
        kind: model_kind(doc)?,
        seed: uint("seed", now_unix(), 0)?,
        grad_stats: None,
        grad_map: None,
        metrics: false,
    })
}

/// The model kind of a request body (see `options_from_value`).
fn model_kind(doc: &Value) -> Result<Kind, UserError> {
    let model = match doc.get("model").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => Some(v.as_str().ok_or((400, "model must be gcnii, gatii or graphgps".to_string()))?),
    };
    let attention = match doc.get("attention").filter(|v| !v.is_null()) {
        None => false,
        Some(v) => v.as_bool().ok_or((400, "attention must be true or false".to_string()))?,
    };
    kind_of_request(model, attention).map_err(|err| (400, err))
}

/// The numbers a finished training reports: accuracy and loss on the training graphs and, if there were validation graphs, on those; for a
/// link training the link metrics (see `link_eval.rs`).
#[derive(Clone, Debug, PartialEq)]
pub enum Outcome {
    Classify {
        accuracy: f32,
        loss: f32,
        /// (accuracy, loss) on the validation graphs.
        validation: Option<(f32, f32)>,
    },
    Link {
        link_loss: f32,
        /// An `Err` is the reason the metrics could not be computed (the training itself worked).
        link_eval: Result<LinkEval, String>,
        validation: Option<Result<LinkEval, String>>,
    },
}

fn link_eval_value(eval: &Result<LinkEval, String>) -> Value {
    match eval {
        Ok(e) => e.to_value(),
        Err(err) => json!({"error": err}),
    }
}

impl Outcome {
    fn extend(&self, out: &mut Value) {
        match self {
            Outcome::Classify { accuracy, loss, validation } => {
                out["accuracy"] = json!(accuracy);
                out["loss"] = json!(loss);
                if let Some((val_accuracy, val_loss)) = validation {
                    out["val_accuracy"] = json!(val_accuracy);
                    out["val_loss"] = json!(val_loss);
                }
            }
            Outcome::Link { link_loss, link_eval, validation } => {
                out["task"] = json!("link");
                out["link_loss"] = json!(link_loss);
                out["link_eval"] = link_eval_value(link_eval);
                if let Some(v) = validation {
                    out["val_link_eval"] = link_eval_value(v);
                }
            }
        }
    }
}

/// What a training is doing or did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobState {
    Running,
    Done,
    Failed,
    Cancelled,
}

impl JobState {
    pub fn name(self) -> &'static str {
        match self {
            JobState::Running => "running",
            JobState::Done => "done",
            JobState::Failed => "failed",
            JobState::Cancelled => "cancelled",
        }
    }
}

/// Which training.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Task {
    Classify,
    Link,
}

impl Task {
    pub fn name(self) -> &'static str {
        match self {
            Task::Classify => "classify",
            Task::Link => "link",
        }
    }
}

/// One training of a user: how it was asked for, its state and, when it ended, how it went.
#[derive(Clone, Debug, PartialEq)]
pub struct Job {
    pub state: JobState,
    pub task: Task,
    pub graphs: usize,
    pub validation_graphs: usize,
    pub classes: Vec<String>,
    pub epochs: usize,
    /// Link training only: `frozen` or `train`.
    pub encoder: Option<String>,
    /// Link training only: whether it started from the user's current model.
    pub from_current: Option<bool>,
    pub started_unix: u64,
    pub finished_unix: Option<u64>,
    /// Why a `Failed` job failed.
    pub error: Option<String>,
    /// The numbers of a `Done` job.
    pub outcome: Option<Outcome>,
    /// The metrics of the training passes (counters, estimated FLOPs, time, gradient statistics), if it was started to measure
    /// (`TrainOptions::metrics`, `LinkOptions::metrics`). Live while running, final when over (also for a cancelled or failed job).
    pub metrics: Option<Metrics>,
}

impl Job {
    /// The job as the HTTP API shows it (`status`, `task`, `graphs`, ..).
    pub fn to_value(&self) -> Value {
        let mut out = json!({
            "status": self.state.name(),
            "task": self.task.name(),
            "graphs": self.graphs,
            "validation_graphs": self.validation_graphs,
            "classes": self.classes,
            "epochs": self.epochs,
            "started_unix": self.started_unix,
        });
        if let Some(encoder) = &self.encoder {
            out["encoder"] = json!(encoder);
        }
        if let Some(from_current) = self.from_current {
            out["from_current"] = json!(from_current);
        }
        if let Some(t) = self.finished_unix {
            out["finished_unix"] = json!(t);
        }
        if let Some(err) = &self.error {
            out["error"] = json!(err);
        }
        if let Some(outcome) = &self.outcome {
            outcome.extend(&mut out);
        }
        out
    }
}

/// The state of the last training of a user, with the progress of the training that is running.
#[derive(Clone, Debug, PartialEq)]
pub struct TrainStatus {
    pub user_id: String,
    /// Whether the user has a saved model.
    pub trained: bool,
    pub job: Option<Job>,
    /// The last finished epoch and its mean loss, while the job runs (the loss only after the first epoch).
    pub epoch: Option<usize>,
    pub epoch_loss: Option<f32>,
    /// The mean loss of every finished epoch (also after the job ended).
    pub epoch_losses: Option<Vec<f32>>,
}

impl TrainStatus {
    /// `{"user_id", "trained", "job": {..} | null}`.
    pub fn to_value(&self) -> Value {
        match &self.job {
            None => json!({"user_id": self.user_id, "trained": self.trained, "job": null}),
            Some(job) => {
                let mut job = job.to_value();
                if let Some(epoch) = self.epoch {
                    job["epoch"] = json!(epoch);
                }
                if let Some(loss) = self.epoch_loss {
                    job["epoch_loss"] = json!(loss);
                }
                if let Some(losses) = &self.epoch_losses {
                    job["epoch_losses"] = json!(losses);
                }
                json!({"user_id": self.user_id, "trained": self.trained, "job": job})
            }
        }
    }
}

/// The outcome of a training: the model and the numbers the job reports.
type Trained = (UserModel, Outcome);

/// Writes the model of a user (weights through a temporary name, then the classes).
fn save_user_model(dir: &Path, model: &GcniiStar, classes: &[String]) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|err| format!("{}: {err}", dir.display()))?;
    let tmp = dir.join(format!("{WEIGHTS_FILE}.tmp"));
    weights::save(model, &tmp)?;
    fs::rename(&tmp, dir.join(WEIGHTS_FILE)).map_err(|err| format!("cannot save the weights: {err}"))?;
    fs::write(dir.join(CLASSES_FILE), json!(classes).to_string()).map_err(|err| format!("cannot save the classes: {err}"))
}

/// Trains, evaluates on the training data (and on the validation data, if any) and saves the model of one user into `dir`.
fn run_training(
    dir: &Path,
    samples: &[Sample],
    val_samples: &[Sample],
    classes: Vec<String>,
    opts: &TrainOptions,
    ctl: &TrainControl,
) -> Result<Trained, String> {
    let model = train_with(samples, &classes, opts, Some(ctl)).ok_or_else(|| CANCELLED.to_string())?;
    let (accuracy, loss) = evaluate(&model, samples)?;
    let validation = if val_samples.is_empty() {
        None
    } else {
        Some(evaluate(&model, val_samples)?)
    };
    save_user_model(dir, &model, &classes)?;
    Ok((UserModel { model, classes }, Outcome::Classify { accuracy, loss, validation }))
}

/// Trains the link head (see `link_train.rs`) of the model of one user, starting from `init` (the user's model) if given, evaluates both ways
/// to predict links on the training graphs (and on the validation ones) and saves the model, with its head, into `dir`.
fn run_link_training(
    dir: &Path,
    samples: &[Sample],
    val_samples: &[Sample],
    found_classes: Vec<String>,
    opts: &LinkOptions,
    init: Option<Arc<UserModel>>,
    ctl: &TrainControl,
) -> Result<Trained, String> {
    let classes = init.as_ref().map_or(found_classes, |m| m.classes.clone());
    let start = init.map(|m| m.model.clone());
    let model = train_link(samples, &classes, start, opts, Some(ctl))?.ok_or_else(|| CANCELLED.to_string())?;
    let eval = EvalOptions {
        seed: opts.seed,
        ..Default::default()
    };
    let scored = |set: &[Sample]| compare_typed(&model, set, &eval);
    let (_, link_loss) = ctl.progress();
    let outcome = Outcome::Link {
        link_loss,
        link_eval: scored(samples),
        validation: if val_samples.is_empty() { None } else { Some(scored(val_samples)) },
    };
    save_user_model(dir, &model, &classes)?;
    Ok((UserModel { model, classes }, outcome))
}

/// The default seed: the time, so two trainings differ unless a seed is given.
pub fn default_seed() -> u64 {
    now_unix()
}

/// Checks training options (what the HTTP parser checks): `epochs`, `batch`, `hidden` and `depth` at least 1, `lr` a number above 0.
pub fn check_train_options(opts: &TrainOptions) -> Result<(), UserError> {
    let at_least_1 = |name: &str, n: usize| {
        if n >= 1 {
            Ok(())
        } else {
            Err((400, format!("{name} must be a whole number >= 1")))
        }
    };
    at_least_1("epochs", opts.epochs)?;
    at_least_1("batch", opts.batch)?;
    at_least_1("hidden", opts.hidden)?;
    at_least_1("depth", opts.depth)?;
    if opts.lr > 0.0 && opts.lr.is_finite() {
        Ok(())
    } else {
        Err((400, "lr must be a number > 0".to_string()))
    }
}

/// Checks link training options: the training options, `holdout` between 0 and 1, `class_weight` >= 0 and not set with a frozen encoder.
pub fn check_link_options(opts: &LinkOptions) -> Result<(), UserError> {
    check_train_options(&TrainOptions {
        epochs: opts.epochs,
        lr: opts.lr,
        batch: opts.batch,
        hidden: opts.hidden,
        depth: opts.depth,
        kind: opts.kind,
        seed: opts.seed,
        grad_stats: None,
        grad_map: None,
        metrics: false,
    })?;
    if !(opts.holdout > 0.0 && opts.holdout < 1.0) {
        return Err((400, "holdout must be a number between 0 and 1".to_string()));
    }
    if !(opts.class_weight >= 0.0 && opts.class_weight.is_finite()) {
        return Err((400, "class_weight must be a number >= 0".to_string()));
    }
    if opts.encoder == Encoder::Frozen && opts.class_weight > 0.0 {
        return Err((400, "class_weight needs encoder train".to_string()));
    }
    Ok(())
}

/// The encoder mode and the `init` flag of a link training from what was asked (both optional): the encoder is `frozen` when starting from the
/// user's model (the default), `train` when `init` is false; `init` defaults to true for a frozen encoder, else false.
pub fn link_mode(encoder: Option<Encoder>, init: Option<bool>, class_weight: f32) -> Result<(Encoder, bool), UserError> {
    let encoder = match (encoder, init) {
        (Some(e), _) => e,
        (None, Some(false)) => Encoder::Train,
        (None, _) => Encoder::Frozen,
    };
    let init = init.unwrap_or(encoder == Encoder::Frozen);
    if encoder == Encoder::Frozen && !init {
        return Err((400, "a frozen encoder needs init (a model to start from)".to_string()));
    }
    if encoder == Encoder::Frozen && class_weight > 0.0 {
        return Err((400, "class_weight needs encoder train".to_string()));
    }
    Ok((encoder, init))
}

/// The body of a link training: the classification options' keys plus `holdout` (0..1, default 0.2), `encoder` (`frozen` | `train`, default
/// `frozen` when starting from the user's model, else `train`), `class_weight` (default 0, needs `encoder` train) and `init` (bool: start
/// from the current model of the user; default true for a frozen encoder, else false). Returns the options and `init`.
pub fn link_options_from_value(doc: &Value) -> Result<(LinkOptions, bool), UserError> {
    let base = options_from_value(doc)?;
    let get = |key: &str| doc.get(key).filter(|v| !v.is_null());
    let init_flag = match get("init") {
        None => None,
        Some(v) => Some(v.as_bool().ok_or((400, "init must be true or false".to_string()))?),
    };
    let encoder = match get("encoder") {
        Some(v) => Some(Encoder::parse(v.as_str().unwrap_or("")).map_err(|err| (400, err))?),
        None => None,
    };
    let holdout = get("holdout").map_or(Ok(0.2), |v| {
        v.as_f64()
            .filter(|&x| x > 0.0 && x < 1.0)
            .ok_or((400, "holdout must be a number between 0 and 1".to_string()))
    })?;
    let class_weight = get("class_weight").map_or(Ok(0.0), |v| {
        v.as_f64()
            .filter(|&x| x >= 0.0 && x.is_finite())
            .ok_or((400, "class_weight must be a number >= 0".to_string()))
    })?;
    let (encoder, init) = link_mode(encoder, init_flag, class_weight as f32)?;
    Ok((
        LinkOptions {
            epochs: base.epochs,
            lr: base.lr,
            batch: base.batch,
            hidden: base.hidden,
            depth: base.depth,
            kind: base.kind,
            seed: base.seed,
            holdout: holdout as f32,
            encoder,
            class_weight: class_weight as f32,
            metrics: false,
        },
        init,
    ))
}

/// Graph documents of a link training do not need a `class` (it only matters with a class weight): a missing one becomes `_`.
fn with_default_class(docs: &[Value], needs_class: bool) -> Vec<Value> {
    docs.iter()
        .map(|d| match d {
            Value::Object(o) if !needs_class && o.get("class").map_or(true, Value::is_null) => {
                let mut o = o.clone();
                o.insert("class".to_string(), json!("_"));
                Value::Object(o)
            }
            other => other.clone(),
        })
        .collect()
}

/// When the weights file of `dir` was last written (`None` if it has none).
fn weights_mtime(dir: &Path) -> Option<SystemTime> {
    fs::metadata(dir.join(WEIGHTS_FILE)).and_then(|m| m.modified()).ok()
}

/// Reads a saved user model from `dir`; `Ok(None)` if the user has none.
fn load_from(dir: &Path) -> Result<Option<UserModel>, String> {
    let weights_path = dir.join(WEIGHTS_FILE);
    if !weights_path.is_file() {
        return Ok(None);
    }
    let model = weights::load(&weights_path)?;
    let classes = match fs::read_to_string(dir.join(CLASSES_FILE)) {
        Ok(text) => serde_json::from_str::<Vec<String>>(&text).map_err(|err| format!("{CLASSES_FILE}: {err}"))?,
        Err(_) => Vec::new(),
    };
    Ok(Some(UserModel { model, classes }))
}

impl UserModels {
    /// Uses (and creates) `dir` as the root of the per-user models.
    pub fn new(dir: &Path) -> Result<UserModels, String> {
        fs::create_dir_all(dir).map_err(|err| format!("cannot create gcnii models_dir {}: {err}", dir.display()))?;
        Ok(UserModels {
            dir: dir.to_path_buf(),
            models: Mutex::new(HashMap::new()),
            jobs: Mutex::new(HashMap::new()),
            controls: Mutex::new(HashMap::new()),
        })
    }

    fn user_dir(&self, user_id: &str) -> PathBuf {
        self.dir.join(dir_name(user_id))
    }

    /// The model of a user (from the cache, else from disk), `None` if never trained.
    pub fn get(&self, user_id: &str) -> Result<Option<Arc<UserModel>>, UserError> {
        check_user_id(user_id)?;
        let dir = self.user_dir(user_id);
        let mtime = weights_mtime(&dir);
        if let Some((loaded_mtime, found)) = locked(&self.models).get(user_id) {
            if *loaded_mtime == mtime {
                return Ok(Some(Arc::clone(found)));
            }
        }
        // not loaded yet, or the file was replaced since
        let loaded = load_from(&dir).map_err(|err| (500, err))?;
        Ok(loaded.map(|m| {
            let model = Arc::new(m);
            locked(&self.models).insert(user_id.to_string(), (mtime, Arc::clone(&model)));
            model
        }))
    }

    /// The state of the last training of a user, as the HTTP API shows it (see `TrainStatus::to_value`).
    pub fn status(&self, user_id: &str) -> Result<Value, UserError> {
        self.train_status(user_id).map(|s| s.to_value())
    }

    /// The state of the last training of a user.
    pub fn train_status(&self, user_id: &str) -> Result<TrainStatus, UserError> {
        check_user_id(user_id)?;
        let trained = self.user_dir(user_id).join(WEIGHTS_FILE).is_file();
        let controls = locked(&self.controls).get(user_id).cloned();
        // a running job shows the metrics so far
        let job = locked(&self.jobs).get(user_id).cloned().map(|j| match (&controls, j.state) {
            (Some(ctl), JobState::Running) => Job { metrics: ctl.metrics(), ..j },
            _ => j,
        });
        let running = job.as_ref().is_some_and(|j| j.state == JobState::Running);
        let (epoch, epoch_loss) = match (&controls, running) {
            (Some(ctl), true) => {
                let (epoch, loss) = ctl.progress();
                (Some(epoch), Some(loss).filter(|_| epoch > 0))
            }
            _ => (None, None),
        };
        Ok(TrainStatus {
            user_id: user_id.to_string(),
            trained,
            epoch,
            epoch_loss,
            // every finished epoch's loss (also after the job ended), so a watcher that polls slower than the epochs misses none
            epoch_losses: job.as_ref().and(controls.as_ref()).map(|ctl| ctl.epoch_losses()),
            job,
        })
    }

    /// Starts training the model of `user_id` on the graph documents (each with its `"class"`) in the background; `validation`
    /// (may be empty) are graphs the model is not trained on, scored after the training (`val_accuracy`, `val_loss`).
    /// The data is checked first (400 for a bad document); 409 if this user is already training.
    pub fn start(
        self: &Arc<Self>,
        user_id: &str,
        docs: &[Value],
        validation: &[Value],
        opts: TrainOptions,
    ) -> Result<Value, UserError> {
        check_user_id(user_id)?;
        let (samples, val_samples, classes) = samples_from_split(docs, validation).map_err(|err| (400, err))?;
        let job = self.start_samples(user_id, samples, val_samples, classes, opts)?;
        Ok(json!({"user_id": user_id, "job": job.to_value()}))
    }

    /// Like `start`, for samples that are already built (no JSON): the training and validation samples and the class names their labels index.
    pub fn start_samples(
        self: &Arc<Self>,
        user_id: &str,
        samples: Vec<Sample>,
        val_samples: Vec<Sample>,
        classes: Vec<String>,
        opts: TrainOptions,
    ) -> Result<Job, UserError> {
        check_user_id(user_id)?;
        let job = Job {
            state: JobState::Running,
            task: Task::Classify,
            graphs: samples.len(),
            validation_graphs: val_samples.len(),
            classes: classes.clone(),
            epochs: opts.epochs,
            encoder: None,
            from_current: None,
            started_unix: now_unix(),
            finished_unix: None,
            error: None,
            outcome: None,
            metrics: None,
        };
        self.launch(user_id, job, move |dir, ctl| run_training(dir, &samples, &val_samples, classes, &opts, ctl))
    }

    /// Starts the link-prediction training of the model of `user_id` (see `link_train.rs`): the graphs need no `class` unless
    /// `opts.class_weight` > 0. With `from_current` it starts from the user's trained model (404 if there is none), which keeps what it learned
    /// and gets a link head; the job reports `link_eval` (both ways to predict links, on the training graphs) and `val_link_eval`.
    pub fn start_link(
        self: &Arc<Self>,
        user_id: &str,
        docs: &[Value],
        validation: &[Value],
        opts: LinkOptions,
        from_current: bool,
    ) -> Result<Value, UserError> {
        check_user_id(user_id)?;
        let needs_class = opts.class_weight > 0.0;
        let (docs, validation) = (with_default_class(docs, needs_class), with_default_class(validation, needs_class));
        let (samples, val_samples, classes) = samples_from_split(&docs, &validation).map_err(|err| (400, err))?;
        let job = self.start_link_samples(user_id, samples, val_samples, classes, opts, from_current)?;
        Ok(json!({"user_id": user_id, "job": job.to_value()}))
    }

    /// Like `start_link`, for samples that are already built (no JSON; the labels index `classes`, any label when `opts.class_weight` is 0).
    pub fn start_link_samples(
        self: &Arc<Self>,
        user_id: &str,
        samples: Vec<Sample>,
        val_samples: Vec<Sample>,
        classes: Vec<String>,
        opts: LinkOptions,
        from_current: bool,
    ) -> Result<Job, UserError> {
        check_user_id(user_id)?;
        let init = if from_current {
            Some(
                self.get(user_id)?
                    .ok_or((404, format!("user {user_id} has no trained model to start the link training from")))?,
            )
        } else {
            None
        };
        let job = Job {
            state: JobState::Running,
            task: Task::Link,
            graphs: samples.len(),
            validation_graphs: val_samples.len(),
            classes: classes.clone(),
            epochs: opts.epochs,
            encoder: Some(format!("{:?}", opts.encoder).to_lowercase()),
            from_current: Some(from_current),
            started_unix: now_unix(),
            finished_unix: None,
            error: None,
            outcome: None,
            metrics: None,
        };
        self.launch(user_id, job, move |dir, ctl| {
            run_link_training(dir, &samples, &val_samples, classes, &opts, init, ctl)
        })
    }

    /// Registers the job (409 if the user is already training) and runs `work` on a background thread.
    fn launch<F>(self: &Arc<Self>, user_id: &str, job: Job, work: F) -> Result<Job, UserError>
    where
        F: FnOnce(&Path, &TrainControl) -> Result<Trained, String> + Send + 'static,
    {
        {
            let mut jobs = locked(&self.jobs);
            if jobs.get(user_id).is_some_and(|j| j.state == JobState::Running) {
                return Err((409, format!("a training for user {user_id} is already running")));
            }
            jobs.insert(user_id.to_string(), job.clone());
        }
        let ctl = Arc::new(TrainControl::default());
        locked(&self.controls).insert(user_id.to_string(), Arc::clone(&ctl));
        let running = job.clone();
        let (this, user, dir) = (Arc::clone(self), user_id.to_string(), self.user_dir(user_id));
        std::thread::spawn(move || {
            let outcome = catch_unwind(AssertUnwindSafe(|| work(&dir, &ctl))).unwrap_or_else(|_| Err("training panicked".to_string()));
            this.finish(&user, running, outcome, ctl.metrics());
        });
        Ok(job)
    }

    /// Stops the running training of `user_id`: it ends (status `cancelled`) at its next batch, and the user's previous model, if any,
    /// is left as it was. 409 if the user is not training. Returns the status as the HTTP API shows it.
    pub fn cancel(&self, user_id: &str) -> Result<Value, UserError> {
        self.cancel_training(user_id).map(|s| s.to_value())
    }

    /// `cancel`, with the typed status.
    pub fn cancel_training(&self, user_id: &str) -> Result<TrainStatus, UserError> {
        check_user_id(user_id)?;
        let running = locked(&self.jobs).get(user_id).is_some_and(|j| j.state == JobState::Running);
        match locked(&self.controls).get(user_id) {
            Some(ctl) if running => ctl.cancel.store(true, std::sync::atomic::Ordering::Relaxed),
            _ => return Err((409, format!("user {user_id} is not training"))),
        }
        self.train_status(user_id)
    }

    /// Records the outcome of a training: swaps in the new model and updates the job.
    fn finish(&self, user_id: &str, job: Job, outcome: Result<Trained, String>, metrics: Option<Metrics>) {
        let finished_unix = Some(now_unix());
        let job = Job { metrics, ..job };
        let finished = match outcome {
            Ok((model, outcome)) => {
                let mtime = weights_mtime(&self.user_dir(user_id));
                locked(&self.models).insert(user_id.to_string(), (mtime, Arc::new(model)));
                Job {
                    state: JobState::Done,
                    finished_unix,
                    outcome: Some(outcome),
                    ..job
                }
            }
            Err(err) if err == CANCELLED => Job {
                state: JobState::Cancelled,
                finished_unix,
                ..job
            },
            Err(err) => {
                eprintln!("gcnii training of user {user_id} failed: {err}");
                Job {
                    state: JobState::Failed,
                    error: Some(err),
                    finished_unix,
                    ..job
                }
            }
        };
        locked(&self.jobs).insert(user_id.to_string(), finished);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    fn docs() -> Vec<Value> {
        (3..8)
            .flat_map(|n| {
                let path: Vec<Value> = (0..n - 1).map(|i| json!([i, i + 1])).collect();
                let clique: Vec<Value> = (0..n).flat_map(|i| (i + 1..n).map(move |j| json!([i, j]))).collect();
                vec![
                    json!({"n": n, "edges": path, "class": "path"}),
                    json!({"n": n, "edges": clique, "class": "clique"}),
                ]
            })
            .collect()
    }

    fn wait_done(models: &UserModels, user: &str) -> Value {
        let start = Instant::now();
        loop {
            let status = models.status(user).unwrap();
            if status["job"]["status"] != "running" || start.elapsed() > Duration::from_secs(60) {
                return status;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    #[test]
    fn cancel_stops_a_training_and_keeps_the_old_model() {
        let dir = std::env::temp_dir().join(format!("sargo_gcnii_cancel_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let models = Arc::new(UserModels::new(&dir).unwrap());
        assert_eq!(models.cancel("alice").unwrap_err().0, 409, "nothing to cancel");
        let opts = options_from_value(&json!({"epochs": 100000, "hidden": 4, "depth": 2, "seed": 1})).unwrap();
        models.start("alice", &docs(), &[], opts).unwrap();
        models.cancel("alice").unwrap();
        let status = wait_done(&models, "alice");
        assert_eq!(status["job"]["status"], "cancelled", "{status}");
        assert_eq!(status["trained"], false, "a cancelled training saves nothing");
        assert_eq!(models.cancel("alice").unwrap_err().0, 409, "it is over");
    }

    #[test]
    fn a_measuring_training_has_metrics_on_its_job() {
        let dir = std::env::temp_dir().join(format!("sargo_gcnii_metrics_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let models = Arc::new(UserModels::new(&dir).unwrap());
        let opts = TrainOptions { metrics: true, ..options_from_value(&json!({"epochs": 3, "hidden": 4, "depth": 2, "seed": 1})).unwrap() };
        models.start("alice", &docs(), &[], opts).unwrap();
        wait_done(&models, "alice");
        let job = models.train_status("alice").unwrap().job.unwrap();
        let c: std::collections::HashMap<_, _> = job.metrics.expect("measured").counters().into_iter().collect();
        assert_eq!(c["examples"], (3 * docs().len()) as f64);
        let opts = options_from_value(&json!({"epochs": 1, "hidden": 4, "depth": 2, "seed": 1})).unwrap();
        models.start("bob", &docs(), &[], opts).unwrap();
        wait_done(&models, "bob");
        assert_eq!(models.train_status("bob").unwrap().job.unwrap().metrics, None);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn trains_per_user_and_reloads_from_disk() {
        let dir = std::env::temp_dir().join(format!("sargo_gcnii_users_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let models = Arc::new(UserModels::new(&dir).unwrap());
        assert!(models.get("alice").unwrap().is_none());
        let opts = options_from_value(&json!({"epochs": 5, "hidden": 4, "depth": 2, "seed": 1})).unwrap();
        models.start("alice", &docs(), &[], opts).unwrap();
        let status = wait_done(&models, "alice");
        assert_eq!(status["job"]["status"], "done", "{status}");
        assert_eq!(status["trained"], true);
        assert!(models.get("alice").unwrap().is_some());
        assert!(models.get("bob").unwrap().is_none(), "the model of alice is not bob's");
        // a file written by someone else (a restore from the other instance of a cluster) replaces the loaded model
        let before = models.get("alice").unwrap().unwrap();
        std::thread::sleep(Duration::from_millis(20));
        let file = models.user_dir("alice").join(WEIGHTS_FILE);
        let mut bytes = fs::read(&file).unwrap();
        let last = bytes.len() - 4;
        bytes[last..].copy_from_slice(&0.5f32.to_le_bytes());
        fs::write(&file, &bytes).unwrap();
        let after = models.get("alice").unwrap().unwrap();
        assert!(!Arc::ptr_eq(&before, &after), "the replaced file was not reloaded");
        assert_eq!(*after.model.params.last().unwrap().last().unwrap(), 0.5);
        assert!(Arc::ptr_eq(&after, &models.get("alice").unwrap().unwrap()), "an unchanged file is loaded again");
        // a fresh process (empty cache) finds the saved model and its classes
        let reloaded = UserModels::new(&dir).unwrap().get("alice").unwrap().unwrap();
        assert_eq!(reloaded.classes, vec!["clique", "path"]);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn scores_the_validation_graphs() {
        let dir = std::env::temp_dir().join(format!("sargo_gcnii_users3_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let models = Arc::new(UserModels::new(&dir).unwrap());
        let opts = options_from_value(&json!({"epochs": 3, "hidden": 4, "depth": 2, "seed": 1})).unwrap();
        let all = docs();
        let (train, val) = all.split_at(8);
        let job = models.start("carol", train, val, opts).unwrap();
        assert_eq!(job["job"]["validation_graphs"], 2);
        let status = wait_done(&models, "carol");
        assert_eq!(status["job"]["status"], "done", "{status}");
        assert!(status["job"]["val_accuracy"].is_number() && status["job"]["val_loss"].is_number(), "{status}");
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn link_training_starts_from_the_classifier_and_keeps_it() {
        let dir = std::env::temp_dir().join(format!("sargo_gcnii_users4_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let models = Arc::new(UserModels::new(&dir).unwrap());
        let link = |extra: Value| {
            let mut body = json!({"epochs": 4, "hidden": 4, "depth": 2, "seed": 1});
            body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            link_options_from_value(&body).unwrap()
        };
        let (opts, from_current) = link(json!({}));
        assert!(from_current, "frozen by default from the current model");
        assert_eq!(models.start_link("dave", &docs(), &[], opts, from_current).unwrap_err().0, 404, "nothing to start from");
        let opts = options_from_value(&json!({"epochs": 3, "hidden": 4, "depth": 2, "seed": 1})).unwrap();
        models.start("dave", &docs(), &[], opts).unwrap();
        assert_eq!(wait_done(&models, "dave")["job"]["status"], "done");
        let before = models.get("dave").unwrap().unwrap();
        assert!(before.model.link.is_none());
        let (opts, from_current) = link(json!({}));
        let unlabeled: Vec<Value> = docs().into_iter().map(|mut d| { d.as_object_mut().unwrap().remove("class"); d }).collect();
        models.start_link("dave", &unlabeled, &[], opts, from_current).unwrap();
        let status = wait_done(&models, "dave");
        assert_eq!(status["job"]["status"], "done", "{status}");
        assert_eq!(status["job"]["task"], "link");
        assert!(status["job"]["link_eval"]["head"]["auc"].is_number() && status["job"]["link_eval"]["cosine"]["auc"].is_number(), "{status}");
        let after = models.get("dave").unwrap().unwrap();
        assert!(after.model.link.is_some());
        assert_eq!(after.model.params, before.model.params, "the classifier is unchanged");
        assert_eq!(after.classes, before.classes);
        // from scratch needs the encoder trained
        assert!(link_options_from_value(&json!({"init": false, "encoder": "frozen"})).is_err());
        assert!(link_options_from_value(&json!({"encoder": "frozen", "class_weight": 1})).is_err());
        let (_, from_current) = link(json!({"init": false}));
        assert!(!from_current);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn typed_training_reports_a_typed_status() {
        let dir = std::env::temp_dir().join(format!("sargo_gcnii_typed_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let models = Arc::new(UserModels::new(&dir).unwrap());
        assert_eq!(models.train_status("erin").unwrap().job, None);
        let (samples, val, classes) = samples_from_split(&docs(), &[]).unwrap();
        let opts = options_from_value(&json!({"epochs": 3, "hidden": 4, "depth": 2, "seed": 1})).unwrap();
        check_train_options(&opts).unwrap();
        let job = models.start_samples("erin", samples, val, classes, opts).unwrap();
        assert_eq!((job.state, job.task, job.epochs), (JobState::Running, Task::Classify, 3));
        let start = Instant::now();
        let status = loop {
            let s = models.train_status("erin").unwrap();
            if s.job.as_ref().unwrap().state != JobState::Running || start.elapsed() > Duration::from_secs(60) {
                break s;
            }
            std::thread::sleep(Duration::from_millis(20));
        };
        let done = status.job.as_ref().unwrap();
        assert_eq!(done.state, JobState::Done, "{status:?}");
        assert!(matches!(done.outcome, Some(Outcome::Classify { validation: None, .. })));
        assert_eq!(status.epoch_losses.as_ref().map(Vec::len), Some(3));
        assert_eq!(status.to_value()["job"]["status"], "done");
        assert!(models.cancel_training("erin").is_err(), "it is over");
        let bad = TrainOptions { epochs: 0, ..options_from_value(&json!({})).unwrap() };
        assert_eq!(check_train_options(&bad).unwrap_err().0, 400);
        assert!(link_mode(Some(Encoder::Frozen), Some(false), 0.0).is_err());
        assert_eq!(link_mode(None, Some(false), 1.0).unwrap(), (Encoder::Train, false));
        assert_eq!(link_mode(None, None, 0.0).unwrap(), (Encoder::Frozen, true));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn rejects_bad_input() {
        let dir = std::env::temp_dir().join(format!("sargo_gcnii_users2_{}", std::process::id()));
        let models = Arc::new(UserModels::new(&dir).unwrap());
        let opts = || options_from_value(&json!({})).unwrap();
        assert_eq!(models.start("", &docs(), &[], opts()).unwrap_err().0, 400);
        assert_eq!(models.start("u", &[], &[], opts()).unwrap_err().0, 400);
        assert_eq!(models.start("u", &[json!({"n": 1, "edges": []})], &[], opts()).unwrap_err().0, 400);
        assert!(options_from_value(&json!({"epochs": 0})).is_err());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn the_model_is_chosen_by_name_or_by_attention() {
        let kind = |body: Value| options_from_value(&body).map(|o| o.kind).map_err(|e| e.0);
        assert_eq!(kind(json!({})), Ok(Kind::Gcnii));
        assert_eq!(kind(json!({"model": "gcnii"})), Ok(Kind::Gcnii));
        assert_eq!(kind(json!({"model": "gatii"})), Ok(Kind::Gatii));
        assert_eq!(kind(json!({"model": "graphgps"})), Ok(Kind::GraphGps));
        assert_eq!(kind(json!({"attention": true})), Ok(Kind::Gatii));
        assert_eq!(kind(json!({"model": "gatii", "attention": true})), Ok(Kind::Gatii));
        assert_eq!(kind(json!({"model": "graphgps", "attention": false})), Ok(Kind::GraphGps));
        assert!(kind(json!({"model": "graphgps", "attention": true})).is_err());
        assert!(kind(json!({"model": "transformer"})).is_err());
        assert!(kind(json!({"model": 3})).is_err());
        assert!(kind(json!({"attention": "yes"})).is_err());
    }
}
