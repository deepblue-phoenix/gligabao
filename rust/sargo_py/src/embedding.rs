//! `Qwen3Embedding`: the Qwen3-Embedding-0.6B (Q8_0) text embedding model, one method: `embed(text)`.

use crate::convert::bad_request;
use numpy::ToPyArray;
use pyo3::prelude::*;
use qwen3_emb::embedder::Embedder;
use qwen3_emb::exec;
use qwen3_emb::model::ModelFile;
use qwen3_emb::tokenizer::{self, Tokenizer};
use qwen3_emb::core::model::ActMode;
use qwen3_emb::core::{EOS_ID, HIDDEN};
use std::path::Path;
use std::sync::Mutex;

/// The model: `Qwen3Embedding(model="qwen3-emb-0.6b-q8.bin", tokenizer="Qwen3-Embedding-0.6B", max_tokens=512)`. `model` is the quantized file
/// (`qwen3-emb quantize`), `tokenizer` the directory with `vocab.json`, `merges.txt` and `tokenizer.json`. A text longer than `max_tokens`
/// tokens is cut. Calls from several threads run one after the other.
///
/// The model file stays mapped for the life of the process (the loaded weights borrow it).
#[pyclass(frozen, module = "gligabao_sargo")]
pub struct Qwen3Embedding {
    tokenizer: Tokenizer,
    embedder: Mutex<Embedder<'static>>,
    max_tokens: usize,
}

/// The token ids of `text` cut to `max_tokens`, the last one always `<|endoftext|>`.
fn token_ids(tokenizer: &Tokenizer, text: &str, max_tokens: usize) -> Result<Vec<u32>, String> {
    tokenizer.encode(text).map(|ids| {
        ids.into_iter()
            .filter(|id| *id != EOS_ID)
            .take(max_tokens - 1)
            .chain(std::iter::once(EOS_ID))
            .collect()
    })
}

fn load(model: &str, tokenizer_dir: &str, max_tokens: usize) -> Result<(Tokenizer, Embedder<'static>), String> {
    if max_tokens < 2 {
        return Err("max_tokens must be >= 2".to_string());
    }
    let tokenizer = tokenizer::load(Path::new(tokenizer_dir))?;
    let file: &'static ModelFile = Box::leak(Box::new(ModelFile::open(Path::new(model))?));
    let loaded = Box::leak(Box::new(file.load()?));
    let embedder = Embedder::new(loaded.weights(), max_tokens, ActMode::Q8, exec::best())?;
    Ok((tokenizer, embedder))
}

#[pymethods]
impl Qwen3Embedding {
    #[new]
    #[pyo3(signature = (model, tokenizer, max_tokens=512))]
    fn new(py: Python<'_>, model: &str, tokenizer: &str, max_tokens: usize) -> PyResult<Qwen3Embedding> {
        py.allow_threads(|| load(model, tokenizer, max_tokens))
            .map(|(tokenizer, embedder)| Qwen3Embedding {
                tokenizer,
                embedder: Mutex::new(embedder),
                max_tokens,
            })
            .map_err(|message| bad_request(py, &message))
    }

    /// The L2-normalized embedding of `text` as a float32 numpy array of `dim` values (default and maximum 1024; a smaller `dim` is the
    /// Matryoshka prefix of the full embedding, already normalized).
    #[pyo3(signature = (text, dim=None))]
    fn embed<'py>(&self, py: Python<'py>, text: &str, dim: Option<usize>) -> PyResult<Bound<'py, numpy::PyArray1<f32>>> {
        let dim = dim.unwrap_or(HIDDEN);
        if dim == 0 || dim > HIDDEN {
            return Err(bad_request(py, &format!("dim must be in 1..={HIDDEN}, not {dim}")));
        }
        py.allow_threads(|| {
            let ids = token_ids(&self.tokenizer, text, self.max_tokens)?;
            let mut out = vec![0.0f32; dim];
            self.embedder
                .lock()
                .map_err(|_| "embedder: poisoned lock".to_string())?
                .embed(&ids, &mut out)
                .map(|_| out)
        })
        .map(|out| out.to_pyarray(py))
        .map_err(|message| bad_request(py, &message))
    }
}
