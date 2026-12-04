//! Tests of both models through the public API: the gradients against finite differences, the buffers, the errors, the C ABI.

use super::*;
use std::vec;
use std::vec::Vec;

fn dims(kind: Kind) -> Dims {
    Dims { in_features: 4, hidden: 6, depth: 3, classes: 3, kind }
}

/// The path 0-1-2-3-4 plus the edges 0-4 and 1-3: CSR with the self loops, normalized.
fn graph() -> (Vec<u32>, Vec<u32>, Vec<f32>) {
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

const KINDS: [Kind; 3] = [Kind::Gcnii, Kind::Gatii, Kind::GraphGps];

fn params(d: &Dims) -> Vec<f32> {
    (0..d.params_len()).map(|i| (((i * 7919) % 211) as f32 / 211.0 - 0.5) * 0.8).collect()
}

fn x(d: &Dims, n: usize) -> Vec<f32> {
    (0..d.in_features * n).map(|i| ((i * 31) % 17) as f32 / 17.0).collect()
}

fn loss(d: &Dims, p: &[f32], g: &Graph, x: &[f32], label: usize) -> f32 {
    let mut buf = vec![0.0; workspace_len(d, g.n, g.nnz(), false)];
    let mut ws = Workspace::new(*d, g.n, g.nnz(), false, &mut buf).unwrap();
    ws.forward(Input { params: p, graph: *g, x }).unwrap();
    let mut probs = [0.0; 3];
    probs.copy_from_slice(ws.logits());
    softmax(&mut probs);
    -libm::logf(probs[label])
}

#[test]
fn gradients_match_finite_differences() {
    for kind in KINDS {
        let d = dims(kind);
        let (rp, col, val) = graph();
        let g = Graph::new(&rp, &col, &val).unwrap();
        let (p, x) = (params(&d), x(&d, g.n));
        let mut buf = vec![0.0; workspace_len(&d, g.n, g.nnz(), true)];
        let mut grads = vec![0.0; d.params_len()];
        let mut probes = vec![0.0; (d.depth + 1) * d.hidden * g.n];
        let mut ws = Workspace::new(d, g.n, g.nnz(), true, &mut buf).unwrap();
        let (l, _) = ws.example_grads(Input { params: &p, graph: g, x: &x }, 1, 1.0, Gradients { params: &mut grads, probes: Some(&mut probes) }).unwrap();
        assert!((l - loss(&d, &p, &g, &x, 1)).abs() < 1e-5);
        assert!(probes.iter().any(|v| *v != 0.0));
        let eps = 1e-3;
        for i in (0..p.len()).step_by(3) {
            let at = |delta: f32| {
                let mut q = p.clone();
                q[i] += delta;
                loss(&d, &q, &g, &x, 1)
            };
            let num = (at(eps) - at(-eps)) / (2.0 * eps);
            assert!((num - grads[i]).abs() < 2e-3 + 0.05 * num.abs(), "{kind:?}, param {i}: numeric {num}, analytic {}", grads[i]);
        }
    }
}

#[test]
fn inference_and_training_buffers_agree_and_the_small_one_is_small() {
    for kind in KINDS {
        let d = dims(kind);
        let (rp, col, val) = graph();
        let g = Graph::new(&rp, &col, &val).unwrap();
        let (p, x) = (params(&d), x(&d, g.n));
        let run = |training: bool| {
            let mut buf = vec![0.0; workspace_len(&d, g.n, g.nnz(), training)];
            let mut ws = Workspace::new(d, g.n, g.nnz(), training, &mut buf).unwrap();
            ws.forward(Input { params: &p, graph: g, x: &x }).unwrap();
            (ws.logits().to_vec(), ws.last_h().to_vec())
        };
        assert_eq!(run(true), run(false));
        assert!(workspace_len(&d, g.n, g.nnz(), false) * 2 < workspace_len(&d, g.n, g.nnz(), true));
    }
}

#[test]
fn errors() {
    let d = dims(Kind::Gcnii);
    let (rp, col, val) = graph();
    let g = Graph::new(&rp, &col, &val).unwrap();
    let (p, x) = (params(&d), x(&d, g.n));
    let need = workspace_len(&d, g.n, g.nnz(), false);
    assert_eq!(Workspace::new(d, g.n, g.nnz(), false, &mut vec![0.0; need - 1]).err(), Some(Error::Buffer));
    let mut buf = vec![0.0; need];
    let mut ws = Workspace::new(d, g.n, g.nnz(), false, &mut buf).unwrap();
    assert_eq!(ws.forward(Input { params: &p[1..], graph: g, x: &x }), Err(Error::Shape));
    let mut grads = vec![0.0; p.len()];
    assert_eq!(ws.example_grads(Input { params: &p, graph: g, x: &x }, 0, 1.0, Gradients { params: &mut grads, probes: None }).err(), Some(Error::Inference));
    assert!(Graph::new(&[0, 1], &[3], &[1.0]).is_err(), "column outside the graph");
    assert!(Graph::new(&[], &[], &[]).is_err(), "no node");
}

#[test]
fn the_c_abi_gives_the_same_numbers() {
    let d = dims(Kind::Gatii);
    let (rp, col, val) = graph();
    let g = Graph::new(&rp, &col, &val).unwrap();
    let (p, x) = (params(&d), x(&d, g.n));
    let mut work = vec![0.0f32; ffi::gcnii_workspace_len(&d, g.n, g.nnz(), true)];
    let (mut logits, mut emb, mut grads, mut l) = ([0.0f32; 3], [0.0f32; 6], vec![0.0f32; p.len()], 0.0f32);
    unsafe {
        let r = ffi::gcnii_forward(&d, p.as_ptr(), rp.as_ptr(), g.n, col.as_ptr(), val.as_ptr(), x.as_ptr(), work.as_mut_ptr(), work.len(), logits.as_mut_ptr(), emb.as_mut_ptr());
        assert_eq!(r, 0);
        let r = ffi::gcnii_example_grads(&d, p.as_ptr(), rp.as_ptr(), g.n, col.as_ptr(), val.as_ptr(), x.as_ptr(), work.as_mut_ptr(), work.len(), 1, 1.0, grads.as_mut_ptr(), &mut l);
        assert_eq!(r, 0);
    }
    assert!((l - loss(&d, &p, &g, &x, 1)).abs() < 1e-5);
    assert!(grads.iter().any(|v| *v != 0.0));
    assert!(emb.iter().any(|v| *v != 0.0));
}
