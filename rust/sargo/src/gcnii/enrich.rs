//! The enrichment task on the `std` side: a graph of concepts, an ontology it is grounded with, and a model that learns to ground graphs
//! that never were. All the logic (examples, pairs, scoring) is `graph_core::common::enrich`; this file only prepares the data for it.
//!
//! Training data are enriched graphs (`Graph::base`, the document field `"base"`): the nodes `0..base` are the concepts, the rest come from the
//! ontology, the edges between the two parts are the grounding. They train through `train-link` (`link_train.rs` calls `make_example` for a
//! graph with a `base`): every grounding edge is hidden, the encoder runs on the two parts as separate components, and the link loss is on the
//! concept-ontology pairs. At use, `merge` puts an ungrounded graph next to the ontology and `rank` scores every pair.
//! `evaluate` tests a model on enriched graphs with the grounding hidden.

use super::dataset::Sample;
use super::graph::Graph;
use super::link::Method;
use super::link_eval::{case_metrics, Metrics};
use super::link_train::LinkExample;
use super::math::Rng;
use super::model::GcniiStar;
use graph_core::common::enrich;
use serde_json::{json, Value};

/// The example of an enriched graph for this epoch (`None` without a grounding edge or a free pair): the graph without its grounding edges,
/// X, and the pairs.
pub fn make_example(model: &GcniiStar, g: &Graph, base: usize, rng: &mut Rng) -> Option<LinkExample> {
    let mut edges: Vec<(u32, u32)> = g.edges().into_iter().map(|(a, b)| (a as u32, b as u32)).collect();
    let mut pairs = vec![(0, 0, 0.0); enrich::max_pairs(g.n, base, edges.len())];
    let made = enrich::example(g.n, base, &mut edges, rng, &mut pairs).ok().filter(|e| e.pairs > 0)?;
    let kept: Vec<(usize, usize)> = edges[..made.kept].iter().map(|&(a, b)| (a as usize, b as usize)).collect();
    let seen = Graph {
        names: g.names.clone(),
        types: g.types.clone(),
        base: Some(base),
        ..Graph::new(g.n, &kept).ok()?
    };
    pairs.truncate(made.pairs);
    let x = model.vocab.initial_matrix(&seen);
    Some(LinkExample { graph: seen, x, pairs })
}

/// The graph `g` (the concepts) and the ontology `onto` side by side, no edge between them: `g` first, `base` = `g.n`.
pub fn merge(g: &Graph, onto: &Graph) -> Result<Graph, String> {
    let edges: Vec<(usize, usize)> = g
        .edges()
        .into_iter()
        .chain(onto.edges().into_iter().map(|(a, b)| (a + g.n, b + g.n)))
        .collect();
    Ok(Graph {
        names: g.names.iter().chain(&onto.names).cloned().collect(),
        types: g.types.iter().chain(&onto.types).cloned().collect(),
        base: Some(g.n),
        ..Graph::new(g.n + onto.n, &edges)?
    })
}

/// The score of every concept-ontology pair of the enriched graph `g` (its grounding edges, if any, are not looked at; the caller has taken them
/// out): `scores[u * (n - base) + (v - base)]`.
pub fn score(model: &GcniiStar, g: &Graph, method: Method) -> Result<Vec<f32>, String> {
    let base = g.base.ok_or("the graph has no base (concepts / ontology split)")?;
    let head = match method {
        Method::Head => Some(model.link_head()?),
        Method::Cosine => None,
    };
    let hidden = model.cfg.hidden;
    let embeddings = model.node_embeddings(g);
    let mut unit = vec![0.0; hidden * g.n];
    let mut out = vec![0.0; base * (g.n - base)];
    enrich::score_cross(head, &embeddings, hidden, g.n, base, &mut unit, &mut out).map_err(|err| err.to_string())?;
    Ok(out)
}

/// What to propose: for each concept, the `top_k` ontology nodes with the best score, and only those scoring at least `threshold`.
#[derive(Clone, Copy, Debug)]
pub struct Proposal {
    pub top_k: usize,
    pub threshold: f32,
}

/// The proposals for an ungrounded graph `g` and an ontology: `{"method", "concepts", "ontology", "links": [{"concept", "name"?, "ontology",
/// "name"?, "score"}, ..]}`, by concept, best first; `concept` is a node of `g` and `ontology` a node of `onto` (their own indices).
pub fn rank(model: &GcniiStar, g: &Graph, onto: &Graph, method: Option<Method>, proposal: Proposal) -> Result<Value, String> {
    let method = method.unwrap_or_else(|| Method::default_for(model));
    let merged = merge(g, onto)?;
    let scores = score(model, &merged, method)?;
    let named = |name: &String| Some(name.clone()).filter(|n| !n.is_empty());
    let links: Vec<Value> = (0..g.n)
        .flat_map(|u| {
            let mut row: Vec<(usize, f32)> = scores[u * onto.n..(u + 1) * onto.n].iter().copied().enumerate().collect();
            row.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            row.into_iter()
                .take(proposal.top_k)
                .filter(|&(_, s)| s >= proposal.threshold)
                .map(|(v, s)| {
                    let mut link = json!({"concept": u, "ontology": v, "score": s});
                    named(&g.names[u]).into_iter().for_each(|n| link["name"] = json!(n));
                    named(&onto.names[v]).into_iter().for_each(|n| link["ontology_name"] = json!(n));
                    link
                })
                .collect::<Vec<_>>()
        })
        .collect();
    Ok(json!({"method": method.name(), "concepts": g.n, "ontology": onto.n, "links": links}))
}

/// The graph without its grounding edges, and the grounding as `(concept, ontology node - base)` pairs.
fn hide_grounding(g: &Graph, base: usize) -> Result<(Graph, Vec<(usize, usize)>), String> {
    let (cross, kept): (Vec<(usize, usize)>, Vec<(usize, usize)>) = g.edges().into_iter().partition(|&(a, b)| a < base && b >= base);
    Ok((
        Graph {
            names: g.names.clone(),
            types: g.types.clone(),
            base: Some(base),
            ..Graph::new(g.n, &kept)?
        },
        cross.into_iter().map(|(a, b)| (a, b - base)).collect(),
    ))
}

/// The metrics of `method` over the concepts of the enriched graphs of `samples` (the others are skipped) that have a grounding edge and an
/// ontology node it does not reach: for each such concept the ontology nodes are ranked and the grounded ones are the targets
/// (`link_eval::case_metrics`: `auc`, `mrr`, `hits_at_10`); `cases` counts the concepts. Errors without any such concept.
pub fn measure(model: &GcniiStar, samples: &[Sample], method: Method) -> Result<Metrics, String> {
    let per_concept: Vec<(f32, f32, f32)> = samples
        .iter()
        .filter_map(|s| s.graph.base.map(|base| (&s.graph, base)))
        .map(|(g, base)| -> Result<Vec<(f32, f32, f32)>, String> {
            let (hidden, truth) = hide_grounding(g, base)?;
            let scores = score(model, &hidden, method)?;
            let m = g.n - base;
            Ok((0..base)
                .filter_map(|u| {
                    let targets: Vec<usize> = truth.iter().filter(|t| t.0 == u).map(|t| t.1).collect();
                    case_metrics(&scores[u * m..(u + 1) * m], &[], &targets)
                })
                .collect())
        })
        .collect::<Result<Vec<_>, String>>()?
        .into_iter()
        .flatten()
        .collect();
    if per_concept.is_empty() {
        return Err("no enriched graph (\"base\") with a concept that is grounded to some, but not all, ontology nodes".to_string());
    }
    let mean = |pick: fn(&(f32, f32, f32)) -> f32| per_concept.iter().map(pick).sum::<f32>() / per_concept.len() as f32;
    Ok(Metrics {
        cases: per_concept.len(),
        auc: mean(|r| r.0),
        mrr: mean(|r| r.1),
        hits_at_10: mean(|r| r.2),
    })
}

/// Both ways to score on the same concepts: `{"cases", "cosine": {...}, "head": {...} | null}` (`head` is null for a model without a head).
pub fn evaluate(model: &GcniiStar, samples: &[Sample]) -> Result<Value, String> {
    let cosine = measure(model, samples, Method::Cosine)?;
    let head = model.link.as_ref().map(|_| measure(model, samples, Method::Head)).transpose()?;
    Ok(json!({
        "cases": cosine.cases,
        "cosine": cosine.to_value(),
        "head": head.map_or(Value::Null, |h| h.to_value()),
    }))
}

#[cfg(test)]
mod tests {
    use super::super::features::TypeVocab;
    use super::super::link_train::{train_link, Encoder, LinkOptions};
    use super::super::model::{GcniiStar, ModelConfig};
    use super::super::engine::Kind;
    use super::*;
    use std::collections::HashSet;

    /// The ontology: 3 categories (nodes 0..3 of it, types "cat0".."cat2"). A graph of `k` concepts, each of type "c<i % 3>" and grounded to the
    /// category of the same number: the type tells the grounding.
    fn enriched(k: usize) -> Graph {
        let n = k + 3;
        let ground: Vec<(usize, usize)> = (0..k).map(|i| (i, k + i % 3)).collect();
        let chain: Vec<(usize, usize)> = (0..k - 1).map(|i| (i, i + 1)).collect();
        Graph {
            types: (0..k).map(|i| format!("c{}", i % 3)).chain((0..3).map(|i| format!("cat{i}"))).collect(),
            base: Some(k),
            ..Graph::new(n, &chain.into_iter().chain(ground).collect::<Vec<_>>()).unwrap()
        }
    }

    const LR_GPS: f32 = 0.1;

    fn samples() -> Vec<Sample> {
        [7, 8, 9, 10]
            .iter()
            .map(|&k| Sample {
                path: format!("g{k}"),
                graph: enriched(k),
                label: 0,
            })
            .collect()
    }

    fn model(kind: Kind, graphs: &[Sample]) -> GcniiStar {
        let vocab = TypeVocab::build(graphs.iter().map(|s| &s.graph), 16);
        GcniiStar::new(ModelConfig { classes: 1, hidden: 8, depth: 2, kind }, vocab, &mut Rng::new(3))
    }

    #[test]
    fn the_example_hides_the_grounding_and_asks_for_it() {
        let g = enriched(6);
        let ex = make_example(&model(Kind::Gcnii, &samples()), &g, 6, &mut Rng::new(1)).unwrap();
        assert!(ex.graph.edges().iter().all(|&(a, b)| !(a < 6 && b >= 6)), "no grounding edge is left");
        assert_eq!(ex.graph.edges().len(), 5);
        let truth: HashSet<(usize, usize)> = (0..6).map(|i| (i, 6 + i % 3)).collect();
        assert!(ex.pairs.iter().filter(|p| p.2 > 0.5).all(|p| truth.contains(&(p.0, p.1))));
        assert!(ex.pairs.iter().filter(|p| p.2 < 0.5).all(|p| !truth.contains(&(p.0, p.1))));
        let plain = Graph::new(3, &[(0, 1), (1, 2)]).unwrap();
        assert!(!super::super::link_train::make_example(&model(Kind::Gcnii, &samples()), &plain, 0.3, &mut Rng::new(1)).is_none(), "a plain graph is as before");
    }

    #[test]
    fn merge_puts_the_ontology_after_the_concepts_without_a_link() {
        let g = Graph::new(2, &[(0, 1)]).unwrap();
        let onto = Graph::new(3, &[(0, 2)]).unwrap();
        let merged = merge(&g, &onto).unwrap();
        assert_eq!((merged.n, merged.base), (5, Some(2)));
        assert_eq!(merged.edges(), vec![(0, 1), (2, 4)]);
    }

    #[test]
    fn a_model_learns_to_ground_graphs_it_has_not_seen_with_every_model() {
        let (train, unseen) = (samples(), vec![Sample { path: "new".into(), graph: enriched(12), label: 0 }]);
        for kind in [Kind::Gcnii, Kind::Gatii, Kind::GraphGps] {
            let opts = LinkOptions {
                epochs: 300,
                lr: if kind == Kind::GraphGps { LR_GPS } else { 0.2 },
                batch: 2,
                hidden: 8,
                depth: 2,
                kind,
                seed: 5,
                holdout: 0.3,
                encoder: Encoder::Train,
                class_weight: 0.0,
                metrics: false,
            };
            let trained = train_link(&train, &["_".to_string()], None, &opts, None).unwrap().unwrap();
            let metrics = evaluate(&trained, &unseen).unwrap();
            assert_eq!(metrics["cases"], 12);
            assert!(metrics["head"]["auc"].as_f64().unwrap() > 0.8, "{kind:?}: {metrics}");
            // the same graph without its grounding, through the public ranking
            let chain: Vec<(usize, usize)> = (0..11).map(|i| (i, i + 1)).collect();
            let concepts = Graph { types: unseen[0].graph.types[..12].to_vec(), ..Graph::new(12, &chain).unwrap() };
            let onto = Graph { types: (0..3).map(|i| format!("cat{i}")).collect(), ..Graph::new(3, &[]).unwrap() };
            let out = rank(&trained, &concepts, &onto, None, Proposal { top_k: 1, threshold: 0.0 }).unwrap();
            let right = out["links"].as_array().unwrap().iter().filter(|l| l["ontology"].as_u64().unwrap() as usize == l["concept"].as_u64().unwrap() as usize % 3).count();
            assert!(right >= 10, "{kind:?}: {right} of 12 right");
        }
    }

    #[test]
    fn errors() {
        let m = model(Kind::Gcnii, &samples());
        assert!(score(&m, &Graph::new(3, &[]).unwrap(), Method::Cosine).is_err(), "no base");
        assert!(score(&m, &enriched(4), Method::Head).is_err(), "no head");
        let plain = vec![Sample { path: "p".into(), graph: Graph::new(3, &[(0, 1)]).unwrap(), label: 0 }];
        assert!(evaluate(&m, &plain).is_err());
        let all_grounded = Graph { base: Some(1), ..Graph::new(3, &[(0, 1), (0, 2)]).unwrap() };
        assert!(evaluate(&m, &[Sample { path: "a".into(), graph: all_grounded, label: 0 }]).is_err());
    }
}
