//! The enrichment task: learn from graphs that were grounded to an ontology how to fill in the grounding of graphs that never were.
//!
//! A training graph is the enriched graph G⁺: the nodes `0..base` are the concepts of the input graph G, the nodes `base..n` come from the
//! ontology, and the edges are of three kinds: inside G, inside the ontology part (its own structure, e.g. is-a), and the **cross edges**
//! between a concept and an ontology node (the grounding). A cross edge is the answer: the task is link prediction on exactly those pairs.
//!
//!   training    `example` hides **every** cross edge from the encoder (the graph it runs on has the two parts as separate components, as
//!               an ungrounded graph next to the ontology will have at use) and gives them as the positive pairs, with as many random
//!               concept-ontology pairs that are not grounded as the negatives. The pairs go to the `link_grads` of any of the models
//!               (`LinkTask`), so the loss, the head and the backward pass are the ones of the link task: nothing model-specific here.
//!   inference   put G′ (a graph without grounding) and the ontology part side by side (concepts first, no cross edge), encode that graph,
//!               and `score_cross` scores every concept-ontology pair; what to attach (a threshold, the top k) is the caller's choice.
//!
//! Everything is on slices of the caller, nothing allocates. The caller builds the CSR of `edges[..Example::kept]` (see `graph.rs`).

use super::error::Error;
use super::link;
use super::rng::Rng;

/// True for an edge between a concept (`< base`) and an ontology node (`>= base`).
pub fn is_cross(base: usize, a: u32, b: u32) -> bool {
    (a as usize) < base && (b as usize) >= base || (b as usize) < base && (a as usize) >= base
}

/// What `example` made: `edges[..kept]` are the edges the encoder sees, `pairs[..pairs]` the pairs to train on (`pairs / 2` positives).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Example {
    pub kept: usize,
    pub pairs: usize,
}

/// The most pairs `example` can write for a graph of `n` nodes with `base` concepts and `edges` edges: the size of the `pairs` buffer.
pub fn max_pairs(n: usize, base: usize, edges: usize) -> usize {
    2 * edges.min(base.saturating_mul(n.saturating_sub(base)))
}

/// Moves the cross edges of `edges` to the end, each written as (concept, ontology node), sorted and without duplicates; returns how many
/// edges stay in front (`edges[..kept]`, in any order) and how many cross edges there are (`edges[kept..kept + cross]`). What is after
/// that is not defined. `Error::Shape` for an edge outside the graph or a loop, or a `base` that is not in `1..n`.
fn split(n: usize, base: usize, edges: &mut [(u32, u32)]) -> Result<(usize, usize), Error> {
    if base == 0 || base >= n || edges.iter().any(|&(a, b)| a == b || a as usize >= n || b as usize >= n) {
        return Err(Error::Shape);
    }
    // partition: the edges inside one part first
    let kept = (0..edges.len()).fold(0, |kept, i| {
        let (a, b) = edges[i];
        if is_cross(base, a, b) {
            kept
        } else {
            edges.swap(kept, i);
            kept + 1
        }
    });
    let cross = &mut edges[kept..];
    cross.iter_mut().for_each(|e| *e = if (e.0 as usize) < base { *e } else { (e.1, e.0) });
    cross.sort_unstable();
    let unique = (0..cross.len()).fold(0, |unique, i| {
        if unique == 0 || cross[unique - 1] != cross[i] {
            cross[unique] = cross[i];
            unique + 1
        } else {
            unique
        }
    });
    Ok((kept, unique))
}

/// One training example of a graph (see the module docs). `edges` is the edge list of the full graph G⁺ (each edge once, any order; it is
/// rearranged); `pairs` must hold `max_pairs(n, base, edges.len())`. Writes `(concept, ontology node, label)` into `pairs`: `k` negatives
/// (random pairs that are not a cross edge, distinct) and `k` positives (cross edges picked at random), `k` being the number of cross edges
/// or, for a graph with fewer free pairs than that, the number of free pairs. A graph with no cross edge or no free pair gives `pairs: 0`:
/// skip it. Errors: `Shape` (see `split`), `Buffer` (`pairs` too short).
pub fn example(n: usize, base: usize, edges: &mut [(u32, u32)], rng: &mut Rng, pairs: &mut [(usize, usize, f32)]) -> Result<Example, Error> {
    let (kept, cross) = split(n, base, edges)?;
    if pairs.len() < max_pairs(n, base, edges.len()) {
        return Err(Error::Buffer);
    }
    let cross_edges = &mut edges[kept..kept + cross];
    let free = base * (n - base) - cross;
    let want = cross.min(free);
    // negatives into pairs[..found]: rejection sampling against the sorted cross edges and the negatives already found
    let found = (0..want * 30 + 30).fold(0, |found, _| {
        let u = (rng.next_u64() % base as u64) as u32;
        let v = base as u32 + (rng.next_u64() % (n - base) as u64) as u32;
        let seen = cross_edges.binary_search(&(u, v)).is_ok() || pairs[..found].iter().any(|p| (p.0, p.1) == (u as usize, v as usize));
        if found < want && !seen {
            pairs[found] = (u as usize, v as usize, 0.0);
            found + 1
        } else {
            found
        }
    });
    rng.shuffle(cross_edges);
    cross_edges.iter().take(found).enumerate().for_each(|(i, &(u, v))| pairs[found + i] = (u as usize, v as usize, 1.0));
    Ok(Example { kept, pairs: 2 * found })
}

/// The score of every concept-ontology pair of a graph of `n` nodes, the first `base` being the concepts: `out[u * (n - base) + (v - base)]`
/// for the concept `u` and the ontology node `v`. `raw` is the [hidden][n] node embeddings of the encoder; `head` the link head (`hidden`
/// weights and a bias: the probability of the head), or `None` for the cosine of the embeddings. `unit` is scratch of `hidden * n` floats.
/// Errors: `Shape` (`base` not in `1..n`, wrong lengths), the head and `raw` as in `link`.
pub fn score_cross(head: Option<link::LinkHead>, raw: &[f32], hidden: usize, n: usize, base: usize, unit: &mut [f32], out: &mut [f32]) -> Result<(), Error> {
    let ok = base > 0 && base < n && raw.len() == hidden * n && unit.len() == hidden * n && out.len() == base * (n - base) && head.is_none_or(|h| h.hidden() == hidden);
    if !ok {
        return Err(Error::Shape);
    }
    link::unit_columns(raw, hidden, n, unit);
    (0..base).for_each(|u| {
        (base..n).for_each(|v| {
            out[u * (n - base) + (v - base)] = match head {
                Some(h) => h.probability(unit, n, u, v),
                None => link::cosine(raw, n, hidden, u, v),
            }
        })
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec;
    use std::vec::Vec;

    /// 3 concepts (0..3), 3 ontology nodes (3..6): one edge inside each part, 4 grounding edges (one written the other way round, one twice).
    fn edges() -> Vec<(u32, u32)> {
        vec![(0, 1), (3, 4), (0, 3), (4, 1), (2, 5), (2, 5), (1, 5)]
    }

    #[test]
    fn every_cross_edge_is_hidden_and_the_rest_stays() {
        let mut e = edges();
        let mut pairs = vec![(0, 0, 0.0); max_pairs(6, 3, e.len())];
        let ex = example(6, 3, &mut e, &mut Rng::new(1), &mut pairs).unwrap();
        assert_eq!(ex.kept, 2);
        assert!(e[..ex.kept].iter().all(|&(a, b)| !is_cross(3, a, b)));
        let (pos, neg): (Vec<&(usize, usize, f32)>, Vec<&(usize, usize, f32)>) = pairs[..ex.pairs].iter().partition(|p| p.2 > 0.5);
        assert_eq!((pos.len(), neg.len()), (4, 4), "the duplicate counts once");
        let truth = [(0, 3), (1, 4), (2, 5), (1, 5)];
        assert!(pos.iter().all(|p| truth.contains(&(p.0, p.1))));
        assert!(neg.iter().all(|p| p.0 < 3 && p.1 >= 3 && !truth.contains(&(p.0, p.1))));
        let distinct: std::collections::BTreeSet<_> = pairs[..ex.pairs].iter().map(|p| (p.0, p.1)).collect();
        assert_eq!(distinct.len(), ex.pairs, "no pair twice");
    }

    #[test]
    fn few_free_pairs_cut_the_positives_too() {
        // 1 concept, 2 ontology nodes, both grounded: no free pair
        let mut e = vec![(0, 1), (0, 2)];
        let mut pairs = vec![(0, 0, 0.0); max_pairs(3, 1, 2)];
        assert_eq!(example(3, 1, &mut e, &mut Rng::new(1), &mut pairs).unwrap().pairs, 0);
        // no cross edge
        let mut e = vec![(1, 2)];
        assert_eq!(example(3, 1, &mut e, &mut Rng::new(1), &mut pairs).unwrap().pairs, 0);
        // 2 concepts, 2 ontology nodes, 3 grounded: 1 free pair, so 1 negative and 1 positive
        let mut e = vec![(0, 2), (0, 3), (1, 2)];
        let mut pairs = vec![(0, 0, 0.0); max_pairs(4, 2, 3)];
        let ex = example(4, 2, &mut e, &mut Rng::new(3), &mut pairs).unwrap();
        assert_eq!(ex.pairs, 2);
        assert_eq!(pairs[..ex.pairs].iter().filter(|p| p.2 == 0.0).map(|p| (p.0, p.1)).collect::<Vec<_>>(), [(1, 3)]);
    }

    #[test]
    fn the_same_seed_gives_the_same_example_and_errors() {
        let run = |seed| {
            let mut e = edges();
            let mut pairs = vec![(0, 0, 0.0); max_pairs(6, 3, e.len())];
            let ex = example(6, 3, &mut e, &mut Rng::new(seed), &mut pairs).unwrap();
            pairs.truncate(ex.pairs);
            pairs
        };
        assert_eq!(run(5), run(5));
        let mut e = edges();
        let mut pairs = vec![(0, 0, 0.0); 3];
        assert_eq!(example(6, 3, &mut e, &mut Rng::new(1), &mut pairs), Err(Error::Buffer));
        let mut pairs = vec![(0, 0, 0.0); 14];
        assert_eq!(example(6, 0, &mut e, &mut Rng::new(1), &mut pairs), Err(Error::Shape));
        assert_eq!(example(6, 6, &mut e, &mut Rng::new(1), &mut pairs), Err(Error::Shape));
        assert_eq!(example(5, 3, &mut e, &mut Rng::new(1), &mut pairs), Err(Error::Shape), "an edge outside the graph");
        assert_eq!(example(6, 3, &mut [(1, 1)], &mut Rng::new(1), &mut pairs), Err(Error::Shape), "a loop");
    }

    #[test]
    fn scores_every_concept_ontology_pair() {
        // [hidden = 2][n = 4]: concepts 0, 1; ontology nodes 2, 3. Node 0 looks like 2, node 1 like 3.
        let raw = [1.0, 0.0, 2.0, 0.0, 0.0, 1.0, 0.0, 3.0];
        let (mut unit, mut out) = ([0.0; 8], [0.0; 4]);
        score_cross(None, &raw, 2, 4, 2, &mut unit, &mut out).unwrap();
        assert_eq!(out, [1.0, 0.0, 0.0, 1.0]);
        let head = [6.0, 6.0, -3.0];
        score_cross(link::LinkHead::new(&head), &raw, 2, 4, 2, &mut unit, &mut out).unwrap();
        assert!(out[0] > 0.9 && out[1] < 0.1 && out[2] < 0.1 && out[3] > 0.9, "{out:?}");
        assert_eq!(score_cross(None, &raw, 2, 4, 4, &mut unit, &mut out), Err(Error::Shape));
        assert_eq!(score_cross(link::LinkHead::new(&head[1..]), &raw, 2, 4, 2, &mut unit, &mut out), Err(Error::Shape));
    }
}
