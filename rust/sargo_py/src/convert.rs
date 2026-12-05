//! Python -> Rust conversions and the error mapping.

use numpy::{PyArray1, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyAnyMethods;

/// The exception of `gligabao_sargo.errors` for an HTTP-like status (400 BadRequest, 404 ModelNotFound, 409 TrainingConflict, 503 NotConfigured,
/// anything else SargoError).
pub fn error(py: Python<'_>, status: u16, message: &str) -> PyErr {
    let class = match status {
        400 => "BadRequest",
        404 => "ModelNotFound",
        409 => "TrainingConflict",
        503 => "NotConfigured",
        _ => "SargoError",
    };
    let made = py
        .import("gligabao_sargo.errors")
        .and_then(|module| module.getattr(class))
        .and_then(|class| class.call1((message, status)));
    match made {
        Ok(value) => PyErr::from_value(value),
        Err(err) => err,
    }
}

/// An exception of `gligabao_sargo.errors` by class name.
pub fn error_named(py: Python<'_>, class: &str, message: &str) -> PyErr {
    py.import("gligabao_sargo.errors")
        .and_then(|module| module.getattr(class))
        .and_then(|class| class.call1((message, 500)))
        .map(PyErr::from_value)
        .unwrap_or_else(|err| err)
}

pub fn bad_request(py: Python<'_>, message: &str) -> PyErr {
    error(py, 400, message)
}

pub fn from_router(py: Python<'_>, err: sargo::error::RouterError) -> PyErr {
    error(py, err.status, &err.message)
}

pub fn from_user(py: Python<'_>, (status, message): (u16, String)) -> PyErr {
    error(py, status, &message)
}

/// An integer array (any list, tuple or numpy array of integers, any integer dtype) as `i64`s with its shape. Non-integers are an error.
pub fn int_array(py: Python<'_>, what: &str, obj: &Bound<'_, PyAny>) -> PyResult<(Vec<i64>, Vec<usize>)> {
    let np = py.import("numpy")?;
    let arr = np.call_method1("asarray", (obj,))?;
    let shape: Vec<usize> = arr.getattr("shape")?.extract()?;
    let size: usize = shape.iter().product();
    if size == 0 {
        return Ok((Vec::new(), shape));
    }
    let kind: String = arr.getattr("dtype")?.getattr("kind")?.extract()?;
    if kind != "i" && kind != "u" {
        return Err(PyValueError::new_err(format!("{what} must be integers, not dtype kind {kind:?}")));
    }
    let flat = arr.call_method1("astype", (np.getattr("int64")?,))?.call_method0("ravel")?;
    let values = flat.downcast::<PyArray1<i64>>()?.readonly().as_slice()?.to_vec();
    Ok((values, shape))
}

/// Node indices (>= 0) of a 1-D integer array or list.
pub fn indices(py: Python<'_>, what: &str, obj: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    let (values, shape) = int_array(py, what, obj)?;
    if shape.len() > 1 {
        return Err(PyValueError::new_err(format!("{what} must be 1-dimensional, got shape {shape:?}")));
    }
    values
        .into_iter()
        .map(|i| usize::try_from(i).map_err(|_| PyValueError::new_err(format!("{what}: negative index {i}"))))
        .collect()
}

/// Edges: a list of pairs or an integer array of shape (E, 2).
pub fn edges(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Vec<(usize, usize)>> {
    let (values, shape) = int_array(py, "edges", obj)?;
    if values.is_empty() {
        return Ok(Vec::new());
    }
    if shape.len() != 2 || shape[1] != 2 {
        return Err(PyValueError::new_err(format!("edges must have shape (E, 2), got {shape:?}")));
    }
    values
        .chunks(2)
        .map(|pair| match (usize::try_from(pair[0]), usize::try_from(pair[1])) {
            (Ok(a), Ok(b)) => Ok((a, b)),
            _ => Err(PyValueError::new_err(format!("edges: negative node index in ({}, {})", pair[0], pair[1]))),
        })
        .collect()
}
