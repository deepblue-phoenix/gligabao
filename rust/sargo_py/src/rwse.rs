//! `random_walk`: the random walk encoding GraphGPS computes from a graph (RWSE), with the matrices it comes from, for debugging.

use crate::graph::Graph;
use graph_core::common::graph::Graph as CsrGraph;
use graph_core::graphgps::{rwse, K};
use numpy::PyArray2;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// What `random_walk` returns, all float32 numpy arrays.
///
/// `adjacency`: A, `(n, n)`, 0/1, no self loops. `transition`: P = D⁻¹A, `(n, n)`, rows sum to 1 (an isolated node has a zero row).
/// `returns`: `(K, n)`, entry `[k - 1, i]` = (Pᵏ)ᵢᵢ, the probability that a walk from node i is back at i after k steps.
/// `rwse`: `returns` standardized per step over the nodes (zero mean, unit variance), the values the MLP of the model receives.
#[pyclass(frozen, module = "gligabao_sargo")]
pub struct RandomWalk {
    adjacency: Py<PyArray2<f32>>,
    transition: Py<PyArray2<f32>>,
    returns: Py<PyArray2<f32>>,
    rwse: Py<PyArray2<f32>>,
}

#[pymethods]
impl RandomWalk {
    #[getter]
    fn adjacency(&self, py: Python<'_>) -> Py<PyArray2<f32>> {
        self.adjacency.clone_ref(py)
    }

    #[getter]
    fn transition(&self, py: Python<'_>) -> Py<PyArray2<f32>> {
        self.transition.clone_ref(py)
    }

    #[getter]
    fn returns(&self, py: Python<'_>) -> Py<PyArray2<f32>> {
        self.returns.clone_ref(py)
    }

    #[getter]
    fn rwse(&self, py: Python<'_>) -> Py<PyArray2<f32>> {
        self.rwse.clone_ref(py)
    }

    /// The number of walk steps K.
    #[getter]
    fn steps(&self) -> usize {
        K
    }

    fn __repr__(&self) -> String {
        format!("RandomWalk(steps={K})")
    }
}

fn matrix(py: Python<'_>, flat: &[f32], width: usize) -> PyResult<Py<PyArray2<f32>>> {
    PyArray2::from_vec2(py, &flat.chunks(width).map(<[f32]>::to_vec).collect::<Vec<_>>())
        .map(|a| a.unbind())
        .map_err(|err| PyValueError::new_err(err.to_string()))
}

/// The random walk encoding of a graph, as GraphGPS computes it (the same code), with A and P.
///
///     w = random_walk(graph)
///     w.adjacency, w.transition                   # A and P = D^-1 A, (n, n)
///     w.returns                                   # (K, n), (P^k)_ii before the standardization
///     w.rwse                                      # (K, n), standardized: the input of the RWSE MLP
#[pyfunction]
pub fn random_walk(py: Python<'_>, graph: &Graph) -> PyResult<RandomWalk> {
    let g = &graph.inner;
    let n = g.n;
    let adjacency: Vec<f32> = (0..n)
        .flat_map(|i| {
            let row = &g.rows[i];
            (0..n).map(move |j| if j != i && row.iter().any(|&(c, _)| c == j) { 1.0 } else { 0.0 })
        })
        .collect();
    let transition: Vec<f32> = adjacency
        .chunks(n)
        .flat_map(|row| {
            let d = row.iter().sum::<f32>().max(1.0);
            row.iter().map(move |v| v / d)
        })
        .collect();
    let row_ptr: Vec<u32> = std::iter::once(0)
        .chain(g.rows.iter().scan(0u32, |end, row| {
            *end += row.len() as u32;
            Some(*end)
        }))
        .collect();
    let col: Vec<u32> = g.rows.iter().flatten().map(|&(j, _)| j as u32).collect();
    let val: Vec<f32> = g.rows.iter().flatten().map(|&(_, v)| v).collect();
    let csr = CsrGraph::new(&row_ptr, &col, &val).map_err(|_| PyValueError::new_err("graph without nodes"))?;
    let (mut returns, mut scratch) = (vec![0.0f32; K * n], vec![0.0f32; 2 * n]);
    rwse::returns(&csr, &mut returns, &mut scratch);
    let mut standardized = returns.clone();
    rwse::standardize(&mut standardized, n);
    Ok(RandomWalk {
        adjacency: matrix(py, &adjacency, n)?,
        transition: matrix(py, &transition, n)?,
        returns: matrix(py, &returns, n)?,
        rwse: matrix(py, &standardized, n)?,
    })
}
