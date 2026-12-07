# Learning to ground graphs: the enrichment task (GCNII\*, GATII\*, GraphGPS)

A graph of concepts can be **grounded** to an ontology: nodes and edges of the ontology are added to it, and the concepts are linked to the ontology nodes they mean. This page is about the reverse use: train a model on graphs that were grounded, so that it can propose the grounding of graphs that never were. It is a task of the three models alike (`gcnii`, `gatii`, `graphgps`); the maths lives in `graph-core` (`common/enrich.rs`), `sargo` only prepares the data. For the link head it reuses see [gcnii-link-head.md](gcnii-link-head.md); for the crate see [gcnii-core.md](gcnii-core.md).

## 1. The two states

| State | What it is | Where it is used |
| --- | --- | --- |
| G | the plain graph of concepts | the input, at use |
| G⁺ | G plus the ontology nodes and edges it was grounded with, and the **cross edges** between a concept and an ontology node | the training data |

The model never sees G⁺ at use. It is trained so that, given G and the ontology next to it, it ranks the pairs *(concept, ontology node)* the way the grounding did. So the task is **link prediction on the cross edges**: the existing link loss, with positives and negatives taken from the grounding.

A training graph is a normal graph document with one more field, `"base": B` (`1 <= B < n`): the nodes `0..B` are the concepts of G, the nodes `B..n` come from the ontology, and the edges between the two parts are the grounding.

```json
{"n": 6, "base": 3,
 "nodes": [{"name": "dog", "type": "c0"}, {"name": "cat", "type": "c0"}, {"name": "car", "type": "c1"},
           {"name": "Animal", "type": "cat0"}, {"name": "Mammal", "type": "cat0"}, {"name": "Vehicle", "type": "cat1"}],
 "edges": [[0, 1], [3, 4], [0, 4], [1, 4], [2, 5]]}
```

Edges inside a part (`[0,1]` among the concepts, `[3,4]` the structure of the ontology, e.g. is-a) are ordinary edges; `[0,4]`, `[1,4]`, `[2,5]` are the grounding. The node `type` is a feature of the model (see [node-input.md](node-input.md)), so give the ontology nodes their own types (or names that encode them) and the concepts the types they have in the data to ground.

## 2. How an example is made

`graph_core::common::enrich::example` (one call per graph and epoch):

1. **Hide every cross edge.** The encoder runs on the graph without any of them: the concepts and the ontology are two separate components, exactly what an ungrounded graph next to the ontology is at use. Hiding all of them (and not a fraction, as the link training does) is what keeps training and use alike.
2. **Positives**: the cross edges (written once, concept first).
3. **Negatives**: as many random concept-ontology pairs that are not a cross edge, distinct. If there are fewer free pairs than cross edges, both are cut to that number; a graph with no cross edge or no free pair gives no example (it is skipped).
4. The `(concept, ontology node, label)` pairs go to the `Workspace::link_grads` of the model, which does the encoder, the loss (mean binary cross-entropy of the link head on the unit-length embeddings), and the gradients: the same code as the link training. Nothing in the core is specific to a model.

The randomness is the `Rng` the caller gives (sargo: the seed, the epoch and the graph's index, as in the link training).

## 3. Using it

### Train

A dataset (dir of `.json`, or `.jsonl`, one graph per line) of enriched graphs. The graphs need a `class` only for the classification, so give any (`"_"`), as in the link training.

```
sargo gcnii train-link DS --save enrich.w --encoder train --epochs 300 --lr 0.2 --hidden 8 --depth 2 --model graphgps
```

`train-link` sees a `base` and makes enrichment examples for that graph (a dataset can mix those with plain graphs, which train as before). `--encoder frozen --init cls.w` trains only the head over a classification model; the other flags are those of [the link training](gcnii-link-head.md#3-how-the-head-is-trained) (`--holdout` does not apply to an enriched graph). A graph with no grounding edge is skipped, a dataset with none is an error.

### Test

```
sargo gcnii eval-enrich DS --load enrich.w
```

On the enriched graphs of `DS` (use graphs the training never saw), the grounding is hidden, every concept-ontology pair is scored, and each concept that has at least one grounded and one not grounded ontology node is a case: its ontology nodes are ranked and the grounded ones are the targets. Metrics averaged over the cases (`cases` counts concepts), for the `cosine` of the embeddings and the `head`, on the same concepts: `auc` (a grounded node scores above a not grounded one; 0.5 is random), `mrr` and `hits_at_10` (of the best grounded node). `head` is `null` for a model without one. The cosine of a model that did not train for this is a weak baseline: always compare.

### Ground a graph that never was

```
sargo gcnii enrich G.json --ontology ONTO.json --load enrich.w --top-k 3 --threshold 0.5
```

`G.json` is a plain graph document, `ONTO.json` the ontology part as a graph document too (its nodes and edges, with names and types). The two are put side by side (`enrich::merge`: concepts first, no edge between them), encoded, and every pair is scored. The answer:

```json
{"method": "head", "concepts": 5, "ontology": 3,
 "links": [{"concept": 0, "name": "x0", "ontology": 0, "ontology_name": "Cat0", "score": 0.96}, ...]}
```

per concept (its index in `G`) the `top-k` ontology nodes (their index in `ONTO`) that score at least `threshold`, best first. The score is a probability in the sense of the training (balanced positives and negatives), not calibrated to how common a grounding is: rank with it and choose `top-k` and `threshold` on data you have.

## 4. Choosing the model

- **gcnii**: the layers mix only neighbours, and the two parts are separate components, so a concept is embedded from its own neighbourhood and an ontology node from its own. What it can learn is "this kind of neighbourhood goes with that kind of ontology neighbourhood".
- **graphgps**: the global self-attention lets a concept see the ontology (and the other concepts) in the same pass, the same as at use, where both are in one graph. The better fit when the grounding depends on the whole graph. On a toy task it needed a lower learning rate than gcnii/gatii (0.1 against 0.2 in the tests); a rate that is too high collapses the embeddings to zero (an AUC of exactly 0.5).
- **gatii**: in between.

The head is a diagonal bilinear form on the unit embeddings: the encoder has to put a concept and the ontology node it is grounded to in the same direction. That is learned, but it takes many epochs; the first run to check is `eval-enrich` against the cosine on graphs held out of the training.

## 5. Limits

- The model **ranks** the ontology nodes it is given; it does not invent nodes. The candidate set is the ontology (or the part of it) you pass to `enrich`.
- It predicts concept-to-ontology edges only. The edges *inside* the ontology part are the ontology's own, and are used as context, not predicted.
- Training and use must see alike ontologies: the same node types, the same kind of structure. A model trained on one ontology does not transfer to another.
- Only the CLI is wired (`train-link`, `eval-enrich`, `enrich`). The per-user HTTP routes and the Go client do not have an `enrich` call; see `leftover_tasks/`.
- No C ABI for the task: `Workspace::link_grads` has none either. The functions of `enrich.rs` are plain Rust on slices.

## 6. Where it lives

| What | Where |
| --- | --- |
| `is_cross`, `max_pairs`, `example` (hide the grounding, positives and negatives), `score_cross` (every concept-ontology pair) | `rust/sargo/graph-core/src/common/enrich.rs` (`no_std`, no allocation, tests included) |
| the loss and the gradients | `Workspace::link_grads` of each model, `common/link.rs` (unchanged) |
| the document field `base` | `rust/sargo/src/gcnii/graph.rs` (`Graph::base`) |
| the example for the trainer, `merge`, `score`, `rank`, `measure`, `evaluate` | `rust/sargo/src/gcnii/enrich.rs` |
| the training loop (picks the example by `base`) | `rust/sargo/src/gcnii/link_train.rs` |
| the commands | `rust/sargo/src/gcnii/cli.rs` (`eval-enrich`, `enrich`) |

## 7. Next step (not built): a concept head

The task above reuses the pair score of the link head, so an ontology node is a candidate only if it is in the graph. A second task would give each concept a direct prediction, "which ontology nodes does it attach to", as a multi-label output over a fixed ontology vocabulary of `V` nodes. In the core it would follow the same pattern, as a task next to `link`:

- `common/enrich.rs` (or a new `common/concept.rs`): `concept_loss_and_grads(head, raw, hidden, n, base, targets, scale, ..)`, the mean binary cross-entropy of `sigmoid(W ĥ_u + b)` over the concepts `u < base` and the `V` outputs, with `W` as `V * hidden` weights and the gradient through the unit normalization as `link::loss_and_grads` does it. `targets` is a `[base][V]` slice of 0 and 1 (the grounding as a matrix), given by the caller.
- A `ConceptTask` and `ConceptGradients` in `common/input.rs` (like `LinkTask` and `LinkGradients`), and one method `Workspace::concept_grads` per model, a copy of `link_grads` that calls the new loss (the models share no code outside `common/`).
- The ontology is then not in the input graph at all (G alone is encoded), which removes the train/use difference of this page, and the output is a fixed-size vector per concept. It needs `V` fixed at training time and costs `V * hidden` weights in the file (a new magic, as `GCNL` is for the link head).

It was left out of the first version because it changes the weights file and the vocabulary handling; the pair task needs neither.
