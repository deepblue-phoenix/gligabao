# Node input: how a node's name, type and attributes reach the model

The three sargo models ([GCNII*](gcnii.md), [GATII*](gatii.md), [GraphGPS*](graphgps.md)) share **one input encoding**. It is not model-specific; the models only differ in what they do after it. The code is in `rust/sargo/src/gcnii/` (`graph.rs`, `features.rs`) and `rust/sargo/graph-core/src/common/` (`graph.rs`, `features.rs`, `input.rs`).

## Graph document

```json
{"n": 3, "edges": [[0,1],[1,2]], "nodes": [{"name": "a", "type": "user"}, {"type": "doc"}, {}]}
```

`nodes` is optional, with one entry per node (its length must be `n`). Only two fields are read per node, both strings: `name` and `type`. A missing or `null` value becomes `""`. A non-string value is an error. `class` is only used by datasets.

**Arbitrary key/value attributes are not supported**: any other key in a node object is ignored.

## What the algorithm receives

The core crate gets `Input { params, graph, x }` (`common/input.rs`):

1. **Structure, `Graph`** (`common/graph.rs`): a CSR adjacency (`row_ptr`, `col`, `val`) with self loops. `val` is the renormalized Â = D^-1/2 (A+I) D^-1/2. It holds no name, no type, no attribute.
2. **Node features, X**: shape `[width][n]`, row-major, `width = 2 + K + 1` (this is `Dims::in_features`). Per node:

| Row | Content |
|---|---|
| 0 | constant 1 |
| 1 | `ln(1 + degree)` (degree without the self loop) |
| 2 .. 2+K | one-hot of the node `type` over the K types of the vocabulary |
| 2+K | "unknown type": 1 when the type is empty or not in the vocabulary |

X is the raw input, not H0. Each model projects it with its own W0 (`hidden × in_features`). It is built by `TypeVocab::initial_matrix` (`features.rs`), which calls `graph_core::common::features::initial_matrix`.

## Type vocabulary

`TypeVocab::build` keeps the `MAX_TYPES = 32` most frequent types of the training graphs (ties by name; empty types are not counted). It is saved in the weights file, so inference and eval map types to rows exactly as training did. Mapping type names to indices is done by the caller (the `sargo` crate), not by `graph-core`.

## Name and other attributes

- `name` is metadata only, not a feature. It is kept in `Graph.names` and echoed in the embedding export (`embed.rs`, `names`, only when at least one node has a name).
- A key/value attribute set has no path into X today. Supporting it would mean adding rows to `initial_matrix` (and a vocabulary per key), which grows `Dims::in_features`.

## Looking at it from Python

`gligabao_sargo.node_features(graphs, vocab=None, max_types=32)` returns the vocabulary, the labels of the rows of X and X itself for each graph, for debugging; see [sargo-python.md](../sargo-python.md).
