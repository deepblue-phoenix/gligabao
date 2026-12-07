//! `Graph` and `NewNode`: the inputs of the models.

use crate::convert;
use numpy::{PyArray2, ToPyArray};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use sargo::gcnii::graph::Graph as CoreGraph;
use sargo::gcnii::link::NewNode as CoreNewNode;
use std::sync::Arc;

/// An undirected graph with optional node names and node types (the types are input features of the models).
///
///     Graph(3, [(0, 1), (1, 2)])
///     Graph(3, np.array([[0, 1], [1, 2]]), types=["a", "b", "a"])
///
/// It is built once (the normalized adjacency is computed here) and can be used for any number of calls. Duplicate edges are merged and a
/// self loop is ignored. `base` marks an enriched graph (see the `base` property) for the enrichment task.
#[pyclass(frozen, module = "gligabao_sargo")]
pub struct Graph {
    pub inner: Arc<CoreGraph>,
}

#[pymethods]
impl Graph {
    /// `edges`: a list of `(a, b)` pairs or an integer array of shape `(E, 2)`; `names` and `types`: one string per node.
    #[new]
    #[pyo3(signature = (n, edges, names=None, types=None, base=None))]
    fn new(py: Python<'_>, n: usize, edges: &Bound<'_, PyAny>, names: Option<Vec<String>>, types: Option<Vec<String>>, base: Option<usize>) -> PyResult<Graph> {
        let edges = convert::edges(py, edges)?;
        let per_node = |what: &str, items: Option<Vec<String>>| match items {
            None => Ok(vec![String::new(); n]),
            Some(items) if items.len() == n => Ok(items),
            Some(items) => Err(PyValueError::new_err(format!("{what} has {} entries for n = {n}", items.len()))),
        };
        let (names, types) = (per_node("names", names)?, per_node("types", types)?);
        if base.is_some_and(|b| b < 1 || b >= n) {
            return Err(convert::bad_request(py, &format!("base must be a whole number in 1..{n}")));
        }
        let graph = CoreGraph::new(n, &edges).map_err(|err| convert::bad_request(py, &err))?;
        Ok(Graph {
            inner: Arc::new(CoreGraph { names, types, base, ..graph }),
        })
    }

    /// The graph of `edges`, with `n` the largest node index + 1 (or the given `n`).
    #[staticmethod]
    #[pyo3(signature = (edges, n=None, names=None, types=None, base=None))]
    fn from_edges(py: Python<'_>, edges: &Bound<'_, PyAny>, n: Option<usize>, names: Option<Vec<String>>, types: Option<Vec<String>>, base: Option<usize>) -> PyResult<Graph> {
        let parsed = convert::edges(py, edges)?;
        let n = n.unwrap_or_else(|| parsed.iter().map(|&(a, b)| a.max(b) + 1).max().unwrap_or(0));
        Graph::new(py, n, edges, names, types, base)
    }

    /// The number of nodes.
    #[getter]
    fn n(&self) -> usize {
        self.inner.n
    }

    /// The number of edges (each undirected edge once).
    #[getter]
    fn n_edges(&self) -> usize {
        self.inner.degree.iter().sum::<usize>() / 2
    }

    /// The edges as an int64 array of shape `(E, 2)`, `a < b`, sorted.
    #[getter]
    fn edges<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i64>>> {
        let rows: Vec<Vec<i64>> = self.inner.edges().into_iter().map(|(a, b)| vec![a as i64, b as i64]).collect();
        if rows.is_empty() {
            Ok(PyArray2::zeros(py, (0, 2), false))
        } else {
            PyArray2::from_vec2(py, &rows).map_err(|err| PyValueError::new_err(err.to_string()))
        }
    }

    /// The number of concepts of an enriched graph (nodes `0..base` are the concepts, the rest come from an ontology, the edges between the
    /// two parts are the grounding), or None for a plain graph.
    #[getter]
    fn base(&self) -> Option<usize> {
        self.inner.base
    }

    /// The name of every node ("" = none).
    #[getter]
    fn names(&self) -> Vec<String> {
        self.inner.names.clone()
    }

    /// The type of every node ("" = none).
    #[getter]
    fn types(&self) -> Vec<String> {
        self.inner.types.clone()
    }

    /// The number of neighbours of every node.
    #[getter]
    fn degree<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<i64>> {
        self.inner.degree.iter().map(|&d| d as i64).collect::<Vec<_>>().to_pyarray(py)
    }

    fn __len__(&self) -> usize {
        self.inner.n
    }

    fn __repr__(&self) -> String {
        format!("Graph(n={}, edges={})", self.inner.n, self.n_edges())
    }
}

/// A node that is not in the graph yet, to place in it by link prediction: optional name and type, and the nodes it is known to be
/// connected to (`neighbors`: a list or an integer array of node indices).
#[pyclass(frozen, module = "gligabao_sargo")]
pub struct NewNode {
    pub name: String,
    pub node_type: String,
    pub neighbors: Vec<usize>,
}

#[pymethods]
impl NewNode {
    #[new]
    #[pyo3(signature = (name=None, r#type=None, neighbors=None))]
    fn new(py: Python<'_>, name: Option<String>, r#type: Option<String>, neighbors: Option<&Bound<'_, PyAny>>) -> PyResult<NewNode> {
        Ok(NewNode {
            name: name.unwrap_or_default(),
            node_type: r#type.unwrap_or_default(),
            neighbors: match neighbors {
                Some(items) => convert::indices(py, "neighbors", items)?,
                None => Vec::new(),
            },
        })
    }

    #[getter]
    fn name(&self) -> String {
        self.name.clone()
    }

    #[getter]
    fn r#type(&self) -> String {
        self.node_type.clone()
    }

    #[getter]
    fn neighbors(&self) -> Vec<usize> {
        self.neighbors.clone()
    }

    fn __repr__(&self) -> String {
        format!("NewNode(name={:?}, type={:?}, neighbors={:?})", self.name, self.node_type, self.neighbors)
    }
}

impl NewNode {
    pub fn core(&self) -> CoreNewNode {
        CoreNewNode {
            name: self.name.clone(),
            node_type: self.node_type.clone(),
            neighbors: self.neighbors.clone(),
        }
    }
}
