//! Fixtures of the tests of the models.

use super::graph::{normalize, Graph};
use std::vec;
use std::vec::Vec;

/// The path 0-1-2-3-4 plus the edges 0-4 and 1-3: CSR with the self loops, normalized.
pub fn graph() -> (Vec<u32>, Vec<u32>, Vec<f32>) {
    let edges = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 4), (1, 3)];
    let rows: Vec<Vec<u32>> = (0..5u32)
        .map(|i| {
            let mut r: Vec<u32> = edges.iter().filter_map(|&(a, b)| if a == i { Some(b) } else if b == i { Some(a) } else { None }).collect();
            r.push(i);
            r.sort();
            r
        })
        .collect();
    let row_ptr = core::iter::once(0).chain(rows.iter().scan(0, |e, r| { *e += r.len() as u32; Some(*e) })).collect::<Vec<u32>>();
    let col: Vec<u32> = rows.concat();
    let mut val = vec![0.0; col.len()];
    normalize(&row_ptr, &col, &mut val);
    (row_ptr, col, val)
}

pub fn graph_of<'a>(g: &'a (Vec<u32>, Vec<u32>, Vec<f32>)) -> Graph<'a> {
    Graph::new(&g.0, &g.1, &g.2).unwrap()
}

pub fn params(len: usize) -> Vec<f32> {
    (0..len).map(|i| (((i * 7919) % 211) as f32 / 211.0 - 0.5) * 0.8).collect()
}

pub fn x(in_features: usize, n: usize) -> Vec<f32> {
    (0..in_features * n).map(|i| ((i * 31) % 17) as f32 / 17.0).collect()
}
