# Outputs of the graph models (sargo)

An overview of what the graph models of [sargo](../../rust/sargo/README.md) can output. It holds for **all three models** (GCNII*, GATII*, GraphGPS, chosen with `--model gcnii|gatii|graphgps`): classification, embeddings and link prediction work the same way whichever model is used, because they share the same shape: an input projection, `depth` graph layers that give one embedding per node (`H_depth`, `hidden` floats per node), then a read-out. The code is in `rust/sargo/src/gcnii/` (the std side; the directory is named after the first model but serves all three) and `rust/sargo/graph-core/` (the maths, `no_std`, no allocation).

For the details see [gcnii.md](gcnii.md) (model, training, per-user storage), [gcnii-link.md](gcnii-link.md) and [gcnii-link-head.md](gcnii-link-head.md) (link prediction), [gatii.md](gatii.md), [graphgps.md](graphgps.md).

## The outputs

| Output | What it is | Needs | Entry point |
| --- | --- | --- | --- |
| Classification | `classes` logits, softmax probabilities, the best class of a graph | a trained model (any of the 3) | `infer` |
| Graph embedding | the mean of `H_depth` over the nodes, `hidden` floats, optionally L2-normalised | any model | `embed` |
| Node embeddings | `H_depth`, `[hidden][n]`, before the pooling | any model | internal, used by link prediction |
| Link score, `cosine` | cosine of two node embeddings, in `[0, 1]` | any model | `link --method cosine` |
| Link score, `head` | `sigmoid(w · (ĥ_u ⊙ ĥ_v) + b)`, a probability | a model with a link head | `link --method head` |

```
graph -> input projection -> depth layers -> H_depth (one embedding per node)
                                              |-> mean pooling -> graph embedding -> classification head -> class logits
                                              |-> pair of nodes -> cosine or link head -> link score
```

## Classification (the standard output)

- One label per graph, from its `class` (or the name of the parent dir of a `.json` file).
- Loss: softmax cross-entropy. Training: plain mini-batch SGD (`batch` graphs per step, default 4; `lr` 0.01; 30 epochs).
- The raw features of a node are its type (a vocabulary stored in the weights file; unknown types share one feature).
- CLI `sargo gcnii infer`, HTTP `POST /v1/gcnii/infer`: `{"class", "index", "logits", "probabilities", "nodes", "edges"}`.

## Embeddings

- The graph embedding is the pooled vector before the classification head. It has the same length for graphs of any size, so it can be used for similarity search.
- CLI `sargo gcnii embed DIR|graph.json --out e.jsonl [--normalize]`, HTTP `POST /v1/gcnii/embed`: `{"embedding", "dim"}`. With `normalize` the vector has unit length (the dot product is then the cosine).

## Link prediction

Question: a new node arrives in a graph (a cluster), with a type and maybe some known links. How likely is it connected to each existing node?

1. The new node is appended as node `n`, with its type and an edge to each of its `neighbors`.
2. The model encodes the augmented graph (one embedding per node).
3. Each pair (new node, node `i`) is scored by one of two methods.

| Method | Score | Training |
| --- | --- | --- |
| `cosine` | cosine of the two embeddings | none: uses the classification model as is. A heuristic ranking ("looks like that node in this graph"), not a calibrated probability |
| `head` | `sigmoid(b + Σ_f w_f ĥ_u[f] ĥ_v[f])` on unit-length embeddings | `train-link`. `hidden + 1` parameters, symmetric. Starts as a scaled cosine scorer (`w ≈ 6`, `b = -3`), so it starts where `cosine` is |

The default method is the head if the model has one, else the cosine.

### Training the head

Each epoch, for each graph: a `holdout` fraction of the edges (default 0.2, at least 1) is taken out and becomes the positive pairs; the encoder runs on the graph **without** them; as many random non-edges are the negative pairs; the loss is the binary cross-entropy of the pairs.

| `encoder` | Trained | Result |
| --- | --- | --- |
| `frozen` (default) | only the head, on top of a classification model (`init`) | the model classifies exactly as before, and has a head |
| `train` | the head and the encoder | with `class_weight` > 0 the classification loss is added (both heads train at once); with 0 the model is only good for links |

### Testing

`eval-link` imitates the use: up to `nodes` nodes per graph (at least 2 neighbours) are taken out; a `reveal` fraction (default 0.5) of their neighbours is given as known and the rest are the targets to rank first. Metrics: `auc` (0.5 = random), `mrr`, `hits_at_10`. Both methods run on the same cases. Test on graphs the model was not trained on, or the numbers are in-sample.

### Limits

- A new node without `neighbors` only has its type as a feature, so it mostly ranks nodes of the same type first.
- Deep models smooth the embeddings: scores of a cluster can be close together. Use the order, not the absolute values.
- The head is trained on held-out edges but tested on held-out nodes, on purpose.

### Entry points

- CLI: `sargo gcnii link GRAPH.json --load w.bin --type T --neighbors 0,3 --top-k 5 [--method cosine|head]`, `train-link DIR --save out.w [--init cls.w] [--encoder frozen|train] [--class-weight X]`, `eval-link DIR --load w.bin`.
- HTTP (sargo): `POST /v1/gcnii/link`, `POST /v1/gcnii/link/eval`, `POST /v1/gcnii/train` with `"task": "link"`.
- gligabao: `POST /v1/gb/training/gcnii/link` and `/link/eval` (see [gcnii-link.md](gcnii-link.md)).

## Which outputs a model has: the weights file

The magic of the file says the model and whether it has a link head:

| Model | No link head | With link head |
| --- | --- | --- |
| GCNII* (`gcnii`) | `GCN*` | `GCNL` |
| GATII* (`gatii`) | `GAT*` | `GATL` |
| GraphGPS (`graphgps`) | `GPS*` | `GPSL` |

A link head is `hidden + 1` floats after the parameters, the same for every model (`--model` also applies to `train-link` for a new model; with `init` the model of the file is kept). Every model has the classification output; the link head is optional. A later classification training replaces the model and drops its link head. The `GCN*` format is the one of the deepblue engine.

## The three models

| Model (`--model`) | Layer | Extra parameters |
| --- | --- | --- |
| `gcnii` (default) | GCNII* with the fixed propagation Â | none |
| `gatii` | GCNII* with learned graph attention (one GAT head per layer) | an attention vector per layer |
| `graphgps` | RWSE input, GCNII* layer + global self-attention, LayerNorm, FFN | RWSE MLP, and attention and FFN tensors per layer |

All of them run through `graph-core` (`no_std`, no allocation, C ABI per model); `src/gcnii/engine.rs` picks the model by `Kind`.

## Other things around the outputs

- **Per-user models:** with `[gcnii] models_dir` each `user_id` has its own model, trained on a background thread (`train`, `train/status`, `train/cancel`).
- **Diagnostics of the training:** `--grad-stats`, `--grad-map`, `--export-embeddings`.
