//! End to end: a dataset of 100 labelled graphs (jsonl on disk) -> load -> train -> evaluate on held-out graphs ->
//! save / load the weights file -> inference, for GCNII*, GATII* (attention) and GraphGPS, then the link head on top.

use serde_json::{json, Value};
use sargo::gcnii::dataset::{load_dataset, Sample};
use sargo::gcnii::graph::Graph;
use sargo::gcnii::link::{predict, NewNode};
use sargo::gcnii::link_train::{train_link, Encoder, LinkOptions};
use sargo::gcnii::train::{evaluate, infer, train, TrainOptions};
use sargo::gcnii::weights;
use sargo::gcnii::engine::Kind;
use std::fs;

const CLASSES: [&str; 3] = ["path", "star", "clique"];

/// Edges of graph `i`: three shapes with sizes 5..=15 (the class is `i % 3`), 100 graphs in all.
fn doc(i: usize) -> Value {
    let n = 5 + (i / 3) % 11;
    let edges: Vec<[usize; 2]> = match i % 3 {
        0 => (0..n - 1).map(|a| [a, a + 1]).collect(),
        1 => (1..n).map(|a| [0, a]).collect(),
        _ => (0..n).flat_map(|a| (a + 1..n).map(move |b| [a, b])).collect(),
    };
    json!({"n": n, "edges": edges, "class": CLASSES[i % 3]})
}

fn options(kind: Kind) -> TrainOptions {
    TrainOptions { epochs: 150, lr: 0.05, batch: 8, hidden: 8, depth: 3, kind, seed: 11, grad_stats: None, grad_map: None, metrics: false }
}

fn dataset_file(name: &str) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!("sargo_e2e_{name}_{}.jsonl", std::process::id()));
    let lines: Vec<String> = (0..100).map(|i| doc(i).to_string()).collect();
    fs::write(&path, lines.join("\n")).unwrap();
    path
}

/// (train, held-out): every 5th graph is held out, so both sets have all the classes and unseen shapes.
fn split(all: Vec<Sample>) -> (Vec<Sample>, Vec<Sample>) {
    let (held, rest): (Vec<_>, Vec<_>) = all.into_iter().enumerate().partition(|(i, _)| i % 5 == 4);
    (rest.into_iter().map(|x| x.1).collect(), held.into_iter().map(|x| x.1).collect())
}

fn train_and_infer(kind: Kind) {
    let file = dataset_file(&format!("{kind:?}"));
    let (all, classes) = load_dataset(&file).unwrap();
    assert_eq!(all.len(), 100);
    assert_eq!(classes, vec!["clique", "path", "star"]);
    let (train_set, held) = split(all);
    assert_eq!((train_set.len(), held.len()), (80, 20));

    let model = train(&train_set, &classes, &options(kind));
    assert_eq!(model.cfg.kind, kind);
    let (train_acc, _) = evaluate(&model, &train_set).unwrap();
    let (held_acc, held_loss) = evaluate(&model, &held).unwrap();
    assert!(train_acc > 0.95, "train accuracy {train_acc}");
    assert!(held_acc > 0.9 && held_loss.is_finite(), "held-out accuracy {held_acc}, loss {held_loss}");

    // the weights file: same model after a save / load, same answers
    let wfile = file.with_extension("gcnii");
    weights::save(&model, &wfile).unwrap();
    let back = weights::load(&wfile).unwrap();
    assert_eq!(back.cfg.kind, kind);
    assert_eq!(back.params, model.params);

    // inference on fresh graphs built from JSON documents, as the HTTP endpoint gets them
    for i in 0..6 {
        let d = doc(100 + i); // not in the dataset
        let graph = Graph::from_value(&d).unwrap();
        let out = infer(&back, &graph, &classes);
        assert_eq!(out["class"], d["class"], "{d}");
        assert_eq!(out, infer(&model, &graph, &classes), "the reloaded model answers the same");
        let p: f64 = out["probabilities"].as_object().unwrap().values().map(|v| v.as_f64().unwrap()).sum();
        assert!((p - 1.0).abs() < 1e-4, "probabilities sum {p}");
    }
    let _ = fs::remove_file(file);
    let _ = fs::remove_file(wfile);
}

#[test]
fn gcnii_star_trains_and_infers_on_100_graphs() {
    train_and_infer(Kind::Gcnii);
}

#[test]
fn attention_gatii_star_trains_and_infers_on_100_graphs() {
    train_and_infer(Kind::Gatii);
}

#[test]
fn graphgps_trains_and_infers_on_100_graphs() {
    train_and_infer(Kind::GraphGps);
}

#[test]
fn link_head_on_the_100_graphs_with_attention() {
    let file = dataset_file("link");
    let (all, classes) = load_dataset(&file).unwrap();
    let (train_set, _) = split(all);
    let opts = LinkOptions {
        epochs: 30,
        lr: 0.02,
        batch: 8,
        hidden: 8,
        depth: 2,
        kind: Kind::Gatii,
        seed: 3,
        holdout: 0.3,
        encoder: Encoder::Train,
        class_weight: 1.0,
        metrics: false,
    };
    let model = train_link(&train_set, &classes, None, &opts, None).unwrap().unwrap();
    assert!(model.link.is_some() && model.cfg.kind == Kind::Gatii);
    let wfile = file.with_extension("link.gcnii");
    weights::save(&model, &wfile).unwrap();
    let model = weights::load(&wfile).unwrap();
    assert!(model.link.is_some(), "the head survives the weights file");

    // a new node of a star: which of its nodes does it link to? The reply is sorted, in 0..1, one score per node.
    let graph = Graph::from_value(&doc(1)).unwrap();
    let node = NewNode { neighbors: vec![0], ..Default::default() };
    let out = predict(&model, &graph, &node, None, None).unwrap();
    assert_eq!(out["method"], "head");
    let scores: Vec<f64> = out["scores"].as_array().unwrap().iter().map(|s| s["score"].as_f64().unwrap()).collect();
    assert_eq!(scores.len(), graph.n);
    assert!(scores.windows(2).all(|w| w[0] >= w[1]) && scores.iter().all(|s| (0.0..=1.0).contains(s)), "{scores:?}");
    // the classifier trained jointly still works
    let (acc, _) = evaluate(&model, &train_set).unwrap();
    assert!(acc > 0.6, "joint classification accuracy {acc}");
    let _ = fs::remove_file(file);
    let _ = fs::remove_file(wfile);
}
