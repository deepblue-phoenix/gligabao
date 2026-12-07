//! The typed API of the graph models (GCNII*, GATII*, GraphGPS), with no JSON and no HTTP: what the HTTP router (`router.rs`, feature `server`)
//! and the Python binding (`sargo_py`) both run on.
//!
//! `Gcnii` holds what a caller may ask a model of: the one global model of `[gcnii] weights` and the per-user models of `[gcnii] models_dir`.
//! The operations themselves are plain functions of the modules: `gcnii::train::classify`, `gcnii::embed::embed`, `gcnii::link::rank`,
//! `gcnii::link_eval::compare_typed`, and `UserModels::start_samples` / `start_link_samples` / `train_status` / `cancel_training`.
//!
//! MEMORY NOTE: `Gcnii` owns the global model and shares the user models as `Arc<UserModels>`. A user's model comes out as an `Arc` (shared,
//! never copied); the global one is borrowed. Nothing in it changes after construction.

use crate::config::Config;
use crate::error::RouterError;
use crate::gcnii::link_train::{Encoder, LinkOptions};
use crate::gcnii::model::{GcniiStar, DEFAULT_DEPTH, DEFAULT_HIDDEN};
use crate::gcnii::engine::Kind;
use crate::gcnii::train::TrainOptions;
use crate::gcnii::users::{default_seed, UserError, UserModel, UserModels};
use crate::gcnii::weights;
use std::path::Path;
use std::sync::Arc;

pub struct Gcnii {
    /// A loaded model and its class names; `None` = no global model.
    global: Option<(GcniiStar, Vec<String>)>,
    /// The per-user models; `None` = `user_id` requests and training are disabled (no `[gcnii] models_dir`).
    users: Option<Arc<UserModels>>,
}

/// The model a request runs on: a user's (shared, not copied) or the global one (borrowed).
pub enum ModelRef<'a> {
    User(Arc<UserModel>),
    Global(&'a GcniiStar, &'a [String]),
}

impl ModelRef<'_> {
    pub fn model(&self) -> &GcniiStar {
        match self {
            ModelRef::User(m) => &m.model,
            ModelRef::Global(model, _) => model,
        }
    }

    /// The class names the model has by default.
    pub fn classes(&self) -> &[String] {
        match self {
            ModelRef::User(m) => &m.classes,
            ModelRef::Global(_, classes) => classes,
        }
    }
}

pub fn user_error((status, message): UserError) -> RouterError {
    RouterError::new(status, &message)
}

impl Gcnii {
    pub fn new(global: Option<(GcniiStar, Vec<String>)>, users: Option<Arc<UserModels>>) -> Gcnii {
        Gcnii { global, users }
    }

    /// What `[gcnii]` of the config says: the global model of `weights` (with `classes`) and the user models of `models_dir`.
    pub fn from_config(config: &Config) -> Result<Gcnii, String> {
        let global = match config.gcnii.weights.as_str() {
            "" => None,
            path => Some((weights::load(Path::new(path))?, config.gcnii.classes.clone())),
        };
        let users = match config.gcnii.models_dir.as_str() {
            "" => None,
            dir => Some(Arc::new(UserModels::new(Path::new(dir))?)),
        };
        Ok(Gcnii::new(global, users))
    }

    pub fn with_global(self, model: GcniiStar, classes: Vec<String>) -> Gcnii {
        Gcnii {
            global: Some((model, classes)),
            ..self
        }
    }

    pub fn with_users(self, users: Arc<UserModels>) -> Gcnii {
        Gcnii {
            users: Some(users),
            ..self
        }
    }

    /// The per-user models; 503 if there is no `models_dir`.
    pub fn users(&self) -> Result<&Arc<UserModels>, RouterError> {
        self.users
            .as_ref()
            .ok_or_else(|| RouterError::new(503, "per-user gcnii is not configured (set [gcnii] models_dir)"))
    }

    /// The model of `user_id` when given (404 if that user has none), else the global one (503 if there is none).
    pub fn model(&self, user_id: Option<&str>) -> Result<ModelRef<'_>, RouterError> {
        match user_id {
            Some(user_id) => {
                let found = self.users()?.get(user_id).map_err(user_error)?;
                found
                    .map(ModelRef::User)
                    .ok_or_else(|| RouterError::new(404, &format!("user {user_id} has no trained gcnii model")))
            }
            None => self
                .global
                .as_ref()
                .map(|(model, classes)| ModelRef::Global(model, classes))
                .ok_or_else(|| RouterError::new(503, "gcnii is not configured (set [gcnii] weights, or pass a user_id)")),
        }
    }
}

impl Default for TrainOptions {
    /// What the HTTP API uses when a key is left out (the seed is the time).
    fn default() -> TrainOptions {
        TrainOptions {
            epochs: 30,
            lr: 0.01,
            batch: 4,
            hidden: DEFAULT_HIDDEN,
            depth: DEFAULT_DEPTH,
            kind: Kind::Gcnii,
            seed: default_seed(),
            grad_stats: None,
            grad_map: None,
            metrics: false,
        }
    }
}

impl Default for LinkOptions {
    /// The training defaults, `holdout` 0.2, a frozen encoder and no class weight.
    fn default() -> LinkOptions {
        let base = TrainOptions::default();
        LinkOptions {
            epochs: base.epochs,
            lr: base.lr,
            batch: base.batch,
            hidden: base.hidden,
            depth: base.depth,
            kind: base.kind,
            seed: base.seed,
            holdout: 0.2,
            encoder: Encoder::Frozen,
            class_weight: 0.0,
            metrics: false,
        }
    }
}
