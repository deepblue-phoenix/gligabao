//! The CSR builder of the embedding guide (docs/graph_algo/graph-core-embedding.md): no allocation, edges unique, no self edges.
use graph_core::common::graph::Graph;

pub fn csr(n: usize, edges: &[(u32, u32)], row_ptr: &mut [u32], col: &mut [u32], val: &mut [f32]) {
    row_ptr.fill(0);
    for &(a, b) in edges {
        row_ptr[a as usize + 1] += 1;
        row_ptr[b as usize + 1] += 1;
    }
    for i in 0..n {
        row_ptr[i + 1] += 1; // the self loop
        row_ptr[i + 1] += row_ptr[i];
    }
    col.fill(u32::MAX);
    let mut put = |i: usize, j: u32| {
        let r = row_ptr[i] as usize..row_ptr[i + 1] as usize;
        let slot = col[r.clone()].iter().position(|&c| c == u32::MAX).unwrap();
        col[r.start + slot] = j;
    };
    for i in 0..n {
        put(i, i as u32);
    }
    for &(a, b) in edges {
        put(a as usize, b);
        put(b as usize, a);
    }
    graph_core::common::graph::normalize(row_ptr, col, val);
}

#[test]
fn builds_the_normalized_csr_of_a_path() {
    let (n, edges) = (3, [(0u32, 1u32), (1, 2)]);
    let nnz = 2 * edges.len() + n;
    let (mut row_ptr, mut col, mut val) = ([0u32; 4], [0u32; 7], [0f32; 7]);
    csr(n, &edges, &mut row_ptr, &mut col, &mut val);
    assert_eq!(row_ptr, [0, 2, 5, 7]);
    let g = Graph::new(&row_ptr, &col[..nnz], &val[..nnz]).unwrap();
    let at = |i: usize, j: u32| g.row(i).find(|&e| g.col[e] == j).map(|e| g.val[e]).unwrap();
    assert!((at(0, 1) - 1.0 / (2.0f32 * 3.0).sqrt()).abs() < 1e-6);
    assert!((at(0, 1) - at(1, 0)).abs() < 1e-7);
    assert!((at(1, 1) - 1.0 / 3.0).abs() < 1e-6);
}
