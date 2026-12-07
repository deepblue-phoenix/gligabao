//! Tests of GCNII* through its public API: the gradients against finite differences, the buffers, the errors, the C ABI.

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
fn has_no_tensors_beyond_the_shared_ones() {
    assert_eq!(dims().params_len(), dims().bo().end);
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
    let mut work = vec![0.0f32; ffi::gcnii_workspace_len(&d, g.n, g.nnz(), true)];
    let (mut logits, mut emb, mut grads, mut l) = ([0.0f32; 3], [0.0f32; 6], vec![0.0f32; p.len()], 0.0f32);
    let (rp, col, val) = (&gr.0, &gr.1, &gr.2);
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

//--------------------------------------------------------------------------------------------------------------------
// METRICS
use core::sync::atomic::{AtomicU64, Ordering};

static CLOCK_CALLS: AtomicU64 = AtomicU64::new(0);

fn fake_clock() -> u64 {
    1000 * CLOCK_CALLS.fetch_add(1, Ordering::SeqCst)
}

#[test]
fn metrics_are_off_unless_enabled_and_do_not_change_the_results() {
    let d = dims();
    let gr = graph();
    let g = graph_of(&gr);
    let (p, x) = (params(d.params_len()), x(d.in_features, g.n));
    let run = |on: bool| {
        let mut buf = vec![0.0; workspace_len(&d, g.n, g.nnz(), true)];
        let mut grads = vec![0.0; d.params_len()];
        let mut ws = Workspace::new(d, g.n, g.nnz(), true, &mut buf).unwrap();
        if on {
            ws.enable_metrics(None);
        }
        let r = ws.example_grads(Input { params: &p, graph: g, x: &x }, 1, 1.0, Gradients { params: &mut grads, probes: None }).unwrap();
        (r, grads, ws.metrics().copied())
    };
    let (off, on) = (run(false), run(true));
    assert_eq!(off.2, None);
    assert_eq!((off.0, &off.1), (on.0, &on.1));
    assert!(on.2.is_some());
}

#[test]
fn metrics_count_what_ran_and_the_gradients() {
    let d = dims();
    let gr = graph();
    let g = graph_of(&gr);
    let (p, x) = (params(d.params_len()), x(d.in_features, g.n));
    let mut buf = vec![0.0; workspace_len(&d, g.n, g.nnz(), true)];
    let mut grads = vec![0.0; d.params_len()];
    let mut ws = Workspace::new(d, g.n, g.nnz(), true, &mut buf).unwrap();
    ws.enable_metrics(None);
    let (loss, _) = ws.example_grads(Input { params: &p, graph: g, x: &x }, 1, 1.0, Gradients { params: &mut grads, probes: None }).unwrap();
    let m = *ws.metrics().unwrap();
    assert_eq!((m.encode_calls, m.backward_calls, m.examples), (1, 1, 1));
    assert_eq!((m.nodes, m.edges, m.layers), (g.n as u64, g.nnz() as u64, d.depth as u64));
    assert_eq!(m.forward_flops, metrics::encode_flops(&d, g.n, g.nnz()) + 2 * (d.hidden * d.classes) as u64);
    assert_eq!(m.backward_flops, metrics::backward_flops(&d, g.n, g.nnz()));
    assert!((m.loss_sum - loss as f64).abs() < 1e-9);
    // no clock: no time
    assert_eq!((m.encode_ns, m.backward_ns), (0, 0));
    // the statistics are of the gradient written
    let all = m.grads().iter().fold(crate::common::metrics::GradStat::default(), |s, (_, g)| s.merge(*g));
    assert!(all.count > 0 && all.non_finite == 0 && all.l2() > 0.0);
    let total = grads.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>();
    assert!(all.sum_sq <= total * (1.0 + 1e-9) + 1e-12);
    // a second pass adds up
    ws.forward(Input { params: &p, graph: g, x: &x }).unwrap();
    assert_eq!(ws.metrics().unwrap().encode_calls, 2);
}

#[test]
fn metrics_time_the_passes_only_with_a_clock_and_never_more_than_twice_a_pass() {
    let d = dims();
    let gr = graph();
    let g = graph_of(&gr);
    let (p, x) = (params(d.params_len()), x(d.in_features, g.n));
    let mut buf = vec![0.0; workspace_len(&d, g.n, g.nnz(), true)];
    let mut grads = vec![0.0; d.params_len()];
    let mut ws = Workspace::new(d, g.n, g.nnz(), true, &mut buf).unwrap();
    let before = CLOCK_CALLS.load(Ordering::SeqCst);
    ws.example_grads(Input { params: &p, graph: g, x: &x }, 1, 1.0, Gradients { params: &mut grads, probes: None }).unwrap();
    assert_eq!(CLOCK_CALLS.load(Ordering::SeqCst), before, "no metrics: the clock is not read");
    ws.enable_metrics(Some(fake_clock));
    let before = CLOCK_CALLS.load(Ordering::SeqCst);
    ws.example_grads(Input { params: &p, graph: g, x: &x }, 1, 1.0, Gradients { params: &mut grads, probes: None }).unwrap();
    // encode and backward_encoder: a start and an end each, whatever the depth or the size of the graph
    assert_eq!(CLOCK_CALLS.load(Ordering::SeqCst) - before, 4);
    let m = ws.metrics().unwrap();
    assert!(m.encode_ns > 0 && m.backward_ns > 0);
}
