//! `node_features`: the input encoding of the models, exposed for debugging (the type vocabulary and the initial matrix X).

use crate::graph::Graph;
use numpy::PyArray2;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyAnyMethods;
use sargo::gcnii::features::{TypeVocab, MAX_TYPES};

/// What `node_features` returns.
///
/// `vocab`: the node types, in the order of their rows in X. `row_names`: the label of every row of X (`"const"`, `"ln_degree"`,
/// `"type=<t>"` for each type, `"type=<unknown>"`). `x`: one float32 array of shape `(width, n)` per graph.
#[pyclass(frozen, module = "gligabao_sargo")]
pub struct NodeFeatures {
    vocab: Vec<String>,
    x: Vec<Py<PyArray2<f32>>>,
}

#[pymethods]
impl NodeFeatures {
    #[getter]
    fn vocab(&self) -> Vec<String> {
        self.vocab.clone()
    }

    /// The number of rows of X (`2 + len(vocab) + 1`, the `in_features` of the models).
    #[getter]
    fn width(&self) -> usize {
        2 + self.vocab.len() + 1
    }

    #[getter]
    fn row_names(&self) -> Vec<String> {
        ["const".to_string(), "ln_degree".to_string()]
            .into_iter()
            .chain(self.vocab.iter().map(|t| format!("type={t}")))
            .chain(std::iter::once("type=<unknown>".to_string()))
            .collect()
    }

    #[getter]
    fn x(&self, py: Python<'_>) -> Vec<Py<PyArray2<f32>>> {
        self.x.iter().map(|a| a.clone_ref(py)).collect()
    }

    fn __repr__(&self) -> String {
        format!("NodeFeatures(vocab={:?}, width={}, graphs={})", self.vocab, self.width(), self.x.len())
    }
}

/// The encoding of the nodes the models receive, for inspection.
///
///     f = node_features(graph)                    # one Graph or a sequence of them
///     f.vocab, f.row_names, f.x[0]                # the types, the label of every row, X of shape (width, n)
///     node_features(other, vocab=f.vocab)         # encode with a given vocabulary (as inference does)
///
/// Without `vocab` it is built from the graphs the way training builds it: the `max_types` (default 32) most frequent node types, ties by name,
/// empty types not counted. Types outside the vocabulary share the "unknown" row.
#[pyfunction]
#[pyo3(signature = (graphs, *, vocab=None, max_types=MAX_TYPES))]
pub fn node_features(py: Python<'_>, graphs: &Bound<'_, PyAny>, vocab: Option<Vec<String>>, max_types: usize) -> PyResult<NodeFeatures> {
    let items: Vec<Py<Graph>> = match graphs.extract::<Py<Graph>>() {
        Ok(one) => vec![one],
        Err(_) => graphs
            .try_iter()
            .map_err(|_| PyValueError::new_err("graphs must be a Graph or a sequence of Graph"))?
            .map(|g| g.and_then(|g| g.extract::<Py<Graph>>()))
            .collect::<PyResult<_>>()?,
    };
    let cores: Vec<_> = items.iter().map(|g| g.get().inner.clone()).collect();
    let vocab = match vocab {
        Some(types) => TypeVocab::new(types),
        None => TypeVocab::build(cores.iter().map(|g| g.as_ref()), max_types),
    };
    let x = cores
        .iter()
        .map(|g| {
            let flat = vocab.initial_matrix(g);
            PyArray2::from_vec2(py, &flat.chunks(g.n).map(<[f32]>::to_vec).collect::<Vec<_>>())
                .map(|a| a.unbind())
                .map_err(|err| PyValueError::new_err(err.to_string()))
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok(NodeFeatures { vocab: vocab.types().to_vec(), x })
}
