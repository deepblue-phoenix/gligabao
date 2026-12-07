# The heads of the graph models (graph-core)

The three models (GCNII*, GATII*, GraphGPS) share two heads on top of the node embeddings. Both are defined once in `rust/sargo/graph-core/src/common/`; no model has its own copy. For the crate see [gcnii-core.md](gcnii-core.md); for what the link head is trained on see [gcnii-link-head.md](gcnii-link-head.md).

| Head | What it does | Where its floats live | Type | File |
| --- | --- | --- | --- | --- |
| Classification | mean pooling of the node embeddings, then `logits = Wo · pooled + bo` (softmax cross-entropy) | inside the flat `params` (and the gradients, same layout) | `ClsHead` | `common/layer.rs` |
| Link | scores a pair of nodes: `sigmoid(w · (û_u ⊙ û_v) + b)` on unit-length embeddings | a separate `hidden + 1` floats, outside `params` | `LinkHead` | `common/link.rs` |

(The attention heads of GraphGPS, `graphgps::dims::heads`, are unrelated.)

## `ClsHead`: where the classification head is

```rust
pub struct ClsHead { pub hidden: usize, pub classes: usize, pub wo: Range<usize>, pub bo: Range<usize> }
```

- `ClsHead::at(start, hidden, classes)`: `wo` is `classes * hidden` floats from `start` (`[classes][hidden]`), `bo` the `classes` floats right after.
- `forward(params, pooled, logits)`: `logits = Wo · pooled + bo`.
- `backward(params, pooled, dlogits, grads, dpooled)`: writes `dbo` and `dWo` into `grads` (at the same ranges) and `dpooled = Woᵀ · dlogits`.
- The softmax cross-entropy (`classify_backward`), `pool` and `unpool` stay free functions in `layer.rs`.

Each model's `Dims` has `cls_head()`, which places the head after the layers (`b0().end + 2 * depth * hidden²`); `Dims::wo()` and `Dims::bo()` are `cls_head().wo` and `.bo`. The workspaces call `d.cls_head().forward(p, ...)` and `d.cls_head().backward(p, ..., out.params, ...)`, so nobody slices `wo` and `bo` by hand. Where the head sits in the flat parameters is unchanged (see the layout in each model's `dims.rs`).

## `LinkHead`: the link head

```rust
pub struct LinkHead<'a>(&'a [f32]);   // hidden weights, then the bias
```

A borrowed, `Copy` view; the owner keeps the floats (the model's `link: Option<Vec<f32>>`, the weights file `GCNL`/`GATL`/`GPSL`). The only constructor is `LinkHead::new(&[f32]) -> Option<LinkHead>`, which is `None` unless there is at least one weight and a bias, so `hidden()` (`len - 1`) is always valid.

| Method | Meaning |
| --- | --- |
| `hidden()`, `weights()`, `bias()`, `as_slice()` | the parts of the floats |
| `logit(unit_h, n, u, v)` | `b + Σ_f w_f · û_u,f · û_v,f` on the unit embeddings `unit_h` (`[hidden][n]`) |
| `probability(unit_h, n, u, v)` | `sigmoid(logit)` |
| `LinkHead::len_for(hidden)` | `hidden + 1`, the floats of a head |

Where it is used:

- `LinkTask { head: LinkHead, pairs }` (`common/input.rs`) is what `Workspace::link_grads` of every model takes; `LinkGradients.head` is the `hidden + 1` gradient it writes.
- `link::loss_and_grads` and `link::shapes_ok` take a `LinkHead`; `shapes_ok` checks `head.hidden() == hidden`, the gradient length and the pairs.
- `enrich::score_cross(head: Option<LinkHead>, ...)`: `Some` scores with the head, `None` with the cosine of the embeddings; the width of the head is checked against `hidden` (`Error::Shape`).
- `GcniiStar::link_head() -> Result<LinkHead, String>` (`src/gcnii/model.rs`) returns the head of the model, or an error for a model without one. `with_new_link_head` creates one with `link::init_link_head` (a scaled cosine scorer: every weight `LINK_INIT_SCALE` plus a little noise, bias `-LINK_INIT_SCALE / 2`).

## Why two types and no common trait

The heads differ in input and output: the classification head maps a pooled graph vector to class logits, the link head maps a pair of node embeddings to one score. A shared trait would be forced; two small concrete types give each one a single place for its layout and its checks.
