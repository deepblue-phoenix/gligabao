# gligabao-sargo: the graph models in Python, in process

`gligabao-sargo` (`pip install gligabao-sargo`, import `gligabao_sargo`) loads the graph models of [sargo](../rust/sargo/README.md) into the Python interpreter as a Rust extension module (PyO3). There is no server, no HTTP and no JSON: a graph is built once from Python lists or numpy arrays, a call runs the Rust code directly, and the results are Python objects and numpy arrays. It has only the graph models: **GCNII\*** and **GraphGPS** (see [graph_algo/](graph_algo/)); the LLM provider router of sargo is not in it.

Where the code is:

| Path | What |
|---|---|
| `rust/sargo/src/api.rs` | the typed API of the models (`Gcnii`: the global model and the per-user models, the default options) that the HTTP router and the binding both run on |
| `rust/sargo` feature `server` (default) | the HTTP server, the LLM providers and the router; the binding builds sargo with `default-features = false`, so none of it (nor `ureq`) is linked |
| `rust/sargo_py/` | the PyO3 crate (`convert.rs`, `graph.rs`, `results.rs`, `engine.rs`, `features.rs`, `rwse.rs`), built as `gligabao_sargo._native` |
| `clients/py_sargo/` | the Python side: `errors.py`, `__init__.py`, the `.pyi` stubs, the tests, the maturin `pyproject.toml` |

Build and release: [pypi.md](pypi.md#gligabao-sargo) (Linux and macOS, one `abi3` wheel per platform, version = the repo `VERSION`). Development: `cd clients/py_sargo && maturin develop --release && pytest`.

## Graphs

```python
import numpy as np
from gligabao_sargo import Graph

Graph(4, [(0, 1), (1, 2), (2, 3)])                              # a list of pairs
Graph(4, np.array([[0, 1], [1, 2], [2, 3]]), types=["a", "b", "b", "a"])   # an integer array (any integer dtype), shape (E, 2)
Graph.from_edges([(0, 4)])                                      # n = largest index + 1
```

`base=B` (optional) marks an enriched graph: nodes `0..B` are concepts, the rest come from an ontology (see [graph_algo/gcnii-enrich.md](graph_algo/gcnii-enrich.md)); `graph.base` reads it back. `names` and `types` hold one string per node; the types are input features of the models. Duplicate edges are merged and self loops ignored. A bad edge (out of range, negative, not an integer, wrong shape) raises `BadRequest` (a `ValueError`). A `Graph` is immutable and built once (its normalized adjacency is computed there): reuse it for any number of calls. `graph.edges` (int64 `(E, 2)` array), `.n`, `.n_edges`, `.names`, `.types` and `.degree` read it back.

## Models

```python
from gligabao_sargo import Sargo

Sargo(models_dir="models")                       # one trained model per user id, saved in this directory (created if missing)
Sargo(weights="model.weights", classes=[...])    # one global model, used when a call has no user_id
Sargo("config.toml")                             # what [gcnii] weights / classes / models_dir of a sargo config say
Sargo(config_toml="[gcnii]\nmodels_dir = 'm'\n") # the same from text
```

The keyword arguments override the config. The models directory has the same layout as sargo's (`<hex of the user id>/model.weights` and `classes.json`), so a directory trained over HTTP by sargo can be used here and the other way round; a model replaced on disk by someone else is loaded again on the next call. Without any of them every call raises `NotConfigured`.

| Call | Returns |
|---|---|
| `infer(graph, *, user_id=None, classes=None)` | `Inference`: `class_name`, `class_index`, `probs` and `logits` (float32 arrays), `classes`, `probabilities` (dict), `nodes`, `edges` |
| `embed(graph, *, user_id=None, normalize=False)` | a float32 numpy array of `hidden` values (the same length for every graph of the model) |
| `link(graph, node=None, *, user_id=None, top_k=None, method=None)` | `LinkPrediction`: the scores of a new node (`NewNode(name, type, neighbors)`, neighbors a list or an int array) against every node, best first: `indices`, `scores`, `connected` arrays, `method` (`"cosine"` or `"head"`, by default the head if the model has one); a sequence of `LinkScore` |
| `link_eval(graphs, *, user_id=None, nodes=5, reveal=0.5, seed=1)` | `LinkEval`: `cosine` and `head` (`Metrics`: `auc`, `mrr`, `hits_at_10`, `cases`) on nodes held out of the graphs |
| `train(user_id, graphs, labels, *, validation=None, validation_labels=None, model=None, epochs, lr, batch, hidden, depth, seed, wait=False)` | the `Job` (running, or finished with `wait=True`) |
| `train_link(user_id, graphs, *, labels=None, ..., holdout=0.2, encoder=None, class_weight=0.0, init=None, wait=False)` | the `Job` of a link-prediction training |
| `train_enrich(user_id, graphs, *, validation=None, model=None, epochs, lr, batch, hidden, depth, seed, wait=False)` | the `Job` of an enrichment training on graphs with `base` (the grounding is hidden and learned, the encoder trains) |
| `enrich(graph, ontology, *, user_id=None, top_k=3, threshold=0.0, method=None)` | `Enrichment`: `method`, `concepts`, `ontology`, `links` (`EnrichLink`: `concept`, `ontology`, `score`, `name`, `ontology_name`): per concept the best `top_k` ontology nodes that score at least `threshold` |
| `enrich_eval(graphs, *, user_id=None)` | `LinkEval` (`cosine`, `head`) on enriched graphs, the grounding hidden |
| `train_status(user_id)` / `train_cancel(user_id)` / `wait(user_id, timeout=None)` | `TrainStatus` |
| `has_model(user_id)`, `classes(user_id=None)` | bool, the class names |

`model` is `"gcnii"` (the default) or `"graphgps"`; the options have the defaults of the HTTP API (30 epochs, lr 0.01, batch 4, hidden 16, depth 16, a random seed). `labels` is one class name per graph (strings); the classes are the sorted distinct names, over the training and validation graphs together. Training runs on a Rust thread: `train` returns at once with the running `Job` unless `wait=True` (it then returns the finished job, raises `TrainingFailed` if it failed, and Ctrl-C works while it waits); poll with `train_status` (`epoch`, `epoch_loss`, `epoch_losses`) or `wait`. A finished model replaces the user's previous one, a cancelled or failed training leaves it as it was. The link training and its `encoder` / `init` rules are those of the HTTP `task: "link"` (see [graph_algo/](graph_algo/)).

The GIL is released while a model runs or a training starts, so threads call it in parallel (one training at a time per user).

## Metrics (opt-in)

`infer(..., metrics=True)` fills `Inference.metrics`; `embed(..., metrics=True)` returns `(embedding, metrics)`; `train`, `train_link` and `train_enrich` take `metrics=True` and fill `Job.metrics` (live in `train_status`). A `RunMetrics` has `model`, `counters` (calls, nodes, edges, estimated FLOPs, time), `grads` (statistics per tensor group) and `to_dict()`. Without the flag nothing is measured. See [graph_algo/metrics.md](graph_algo/metrics.md) and [graph_algo/metrics-training.md](graph_algo/metrics-training.md).

## Qwen3Embedding

`Qwen3Embedding(model, tokenizer, max_tokens=512)` loads the Qwen3-Embedding-0.6B model (`Q8_0` file made by `qwen3-emb quantize`, and the tokenizer files) in process. Its one method, `embed(text, dim=None)`, returns the L2-normalized float32 numpy embedding (1024 values, or a shorter `dim`). The engine is described in [inference/qwen3_embedding_0.6B/](inference/qwen3_embedding_0.6B/) (in progress).

## Debugging the input of the models

Two functions return what the models compute before any weight is applied, as float32 numpy arrays:

```python
from gligabao_sargo import node_features, random_walk

nf = node_features([g1, g2], max_types=32)   # vocab=[...] to use a given vocabulary
nf.vocab, nf.width, nf.row_names, nf.x        # the vocabulary, the rows of X, one (width, n) matrix X per graph
rw = random_walk(g1)
rw.adjacency, rw.transition, rw.returns, rw.rwse, rw.steps
```

- `node_features(graphs, *, vocab=None, max_types=32)` returns `NodeFeatures`: the node type vocabulary (built from the graphs the way training builds it, or the one given), the labels of the rows of X and X itself, the input encoding described in [graph_algo/node-input.md](graph_algo/node-input.md).
- `random_walk(graph)` returns `RandomWalk`: the adjacency `A`, the transition matrix `P = D^-1 A`, the return probabilities `(P^k)_ii` for k = 1..16 (`returns`) and the standardized RWSE that the MLP of [GraphGPS](graph_algo/graphgps.md) receives (`rwse`); `steps` is K (16). In `graph-core`, `graphgps::rwse::compute` is `returns` followed by `standardize`.

## Errors

All derive from `SargoError` (with `.status`, the status the same error has over HTTP): `BadRequest` (also a `ValueError`: bad graph, option out of range, label count, unknown model or method), `ModelNotFound` (the user has no model), `TrainingConflict` (already training, or not training on cancel), `NotConfigured` (no `models_dir` / `weights`), `TrainingFailed`.

## Same code as the HTTP API

`POST /v1/gcnii/*` of sargo and this package run the same functions (`gcnii::train::classify`, `embed`, `link::rank`, `link_eval::compare_typed`, `UserModels::start_samples` / `start_link_samples` / `train_status` / `cancel_training`); the HTTP side only parses JSON into them and serialises their typed results (`Inference`, `LinkPrediction`, `LinkEval`, `TrainStatus`, `Job` have a `to_value`), so both give the same numbers.
