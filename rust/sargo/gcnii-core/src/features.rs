//! The input stage: the initial matrix X (the raw node features); X is not H0.
//!
//! Rows of X ([width][n], row-major), per node: 0 the constant 1; 1 ln(1 + degree) (degree without the self loop); 2 .. 2+K the one-hot of
//! the node type among K known types; 2+K "unknown type". `width = BASE + K + 1` is `Dims::in_features`. Mapping type names to indices is
//! the caller's.

/// Rows of X that do not depend on the types.
pub const BASE: usize = 2;

/// `degree[i]`: neighbours of node i; `type_idx[i]`: the type of node i in `0..types`, or `types` when it is unknown; `x`: `(BASE + types + 1) * n`.
pub fn initial_matrix(degree: &[u32], type_idx: &[usize], types: usize, x: &mut [f32]) {
    let n = degree.len();
    for row in 0..BASE + types + 1 {
        for i in 0..n {
            x[row * n + i] = match row {
                0 => 1.0,
                1 => libm::log1pf(degree[i] as f32),
                r if type_idx[i] == r - BASE => 1.0,
                _ => 0.0,
            };
        }
    }
}
