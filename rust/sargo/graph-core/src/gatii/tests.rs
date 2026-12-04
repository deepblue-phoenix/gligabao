//! Tests of GATII* through its public API: the gradients against finite differences, the buffers, the errors, the C ABI.

use super::*;
use crate::common::error::Error;
use crate::common::graph::Graph;
use crate::common::input::{Gradients, Input};
use crate::common::math::softmax;
use crate::common::test_support::{graph, graph_of, params, x};
use std::vec;

fn dims() -> Dims {
    Dims { in_features: 4, hidden: 6, depth: 3, classes: 3 }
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
fn attention_vectors_follow_the_shared_tensors_one_per_layer() {
    let d = dims();
    assert_eq!(d.att(1).start, d.bo().end);
    assert!((1..d.depth).all(|l| d.att(l).end == d.att(l + 1).start));
    assert_eq!(d.att(d.depth).end, d.params_len());
    assert_eq!(d.att_len(), d.depth * 2 * d.hidden);
}

#[test]
fn init_touches_the_attention_vectors() {
    let d = dims();
    let mut p = vec![0.0; d.params_len()];
    init_params(&d, &mut crate::common::rng::Rng::new(1), &mut p);
    assert!(p[d.att(1).start..].iter().all(|v| *v != 0.0));
}

#[test]
fn gradients_match_finite_differences() {
    let d = dims();
    let gr = graph();
    let g = graph_of(&gr);
    let (p, x) = (params(d.params_len()), x(d.in_features, g.n));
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
        assert!((num - grads[i]).abs() < 2e-3 + 0.05 * num.abs(), "param {i}: numeric {num}, analytic {}", grads[i]);
    }
}

#[test]
fn inference_and_training_buffers_agree_and_the_small_one_is_small() {
    let d = dims();
    let gr = graph();
    let g = graph_of(&gr);
    let (p, x) = (params(d.params_len()), x(d.in_features, g.n));
    let run = |training: bool| {
        let mut buf = vec![0.0; workspace_len(&d, g.n, g.nnz(), training)];
        let mut ws = Workspace::new(d, g.n, g.nnz(), training, &mut buf).unwrap();
        ws.forward(Input { params: &p, graph: g, x: &x }).unwrap();
        (ws.logits().to_vec(), ws.last_h().to_vec())
    };
    assert_eq!(run(true), run(false));
    assert!(workspace_len(&d, g.n, g.nnz(), false) * 2 < workspace_len(&d, g.n, g.nnz(), true));
}

#[test]
fn errors() {
    let d = dims();
    let gr = graph();
    let g = graph_of(&gr);
    let (p, x) = (params(d.params_len()), x(d.in_features, g.n));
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
    let d = dims();
    let gr = graph();
    let g = graph_of(&gr);
    let (p, x) = (params(d.params_len()), x(d.in_features, g.n));
    let mut work = vec![0.0f32; ffi::gatii_workspace_len(&d, g.n, g.nnz(), true)];
    let (mut logits, mut emb, mut grads, mut l) = ([0.0f32; 3], [0.0f32; 6], vec![0.0f32; p.len()], 0.0f32);
    let (rp, col, val) = (&gr.0, &gr.1, &gr.2);
    unsafe {
        let r = ffi::gatii_forward(&d, p.as_ptr(), rp.as_ptr(), g.n, col.as_ptr(), val.as_ptr(), x.as_ptr(), work.as_mut_ptr(), work.len(), logits.as_mut_ptr(), emb.as_mut_ptr());
        assert_eq!(r, 0);
        let r = ffi::gatii_example_grads(&d, p.as_ptr(), rp.as_ptr(), g.n, col.as_ptr(), val.as_ptr(), x.as_ptr(), work.as_mut_ptr(), work.len(), 1, 1.0, grads.as_mut_ptr(), &mut l);
        assert_eq!(r, 0);
    }
    assert!((l - loss(&d, &p, &g, &x, 1)).abs() < 1e-5);
    assert!(grads.iter().any(|v| *v != 0.0));
    assert!(emb.iter().any(|v| *v != 0.0));
}
