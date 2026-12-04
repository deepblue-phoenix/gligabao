# GATII*: GCNII* with graph attention

GATII* is the attention variant of [GCNII*](gcnii.md), trained and run on the CPU by [sargo](../../rust/sargo/README.md). It is the same model, with one change: the fixed propagation matrix P̃ of every layer is replaced by **learned attention weights** (one GAT head per layer, Veličković et al., ICLR 2018). The code is in `rust/sargo/src/gcnii/` (`rust/sargo/gcnii-core/src/gatii/attention.rs`, see [gcnii-core.md](gcnii-core.md), is new, `model.rs`, `weights.rs`, `train.rs`, `link_train.rs`, `cli.rs`, `users.rs` were extended).

## What changes

GCNII* mixes the neighbours with a fixed, symmetric, degree-normalized matrix: `A_l = (1-α) P̃ H_{l-1}`. GATII* lets the model decide how much each neighbour counts, per node and per layer:

```
s_j   = a_srcᵀ h_j          d_i = a_dstᵀ h_i
e_ij  = LeakyReLU(d_i + s_j)                 (slope 0.2, j in the neighbourhood of i)
α_ij  = softmax_j(e_ij)
A_l   = (1-α) Σ_j α_ij h_j
```

The neighbourhood of a node is the same as in GCNII*: its neighbours and the node itself (the self loop). Everything else is unchanged: the input projection, the initial residual `α H0`, the identity mapping `β_l = ln(λ/l + 1)`, the separate weights W1 (neighbours) and W2 (residual), the ReLU, the mean pooling and the heads (classification, link).

Each layer `l` has one extra parameter, the attention vector `a_l = [a_src, a_dst]` (`2 * hidden` values). These learned **parameters** are saved in the weights file; the per-edge **coefficients** `α_ij` computed from them are not stored, they are recomputed on every forward pass (see [gatii_limits.md](gatii_limits.md)). It starts small (normal, std 0.1), so the attention starts close to a plain mean over the neighbourhood. The backward pass is written by hand like the rest of the model (`attention::backward`: through the weighted sum, the softmax and the LeakyReLU), and a finite-difference test checks it.

Cost: the attention costs about as much as the sparse product it replaces (`O(edges * hidden)` per layer), so training time stays in the same order as GCNII*.

## Using it

| Where | How |
|---|---|
| `sargo gcnii train DIR --save w.bin` | add `--model gatii` (or the older `--attention`) |
| `sargo gcnii train-link DIR --save out.w` | add `--model gatii` (only for a new model; with `--init` the model of the file is kept) |
| `POST /v1/gcnii/train` (sargo) | `"model": "gatii"` in the body (or the older `"attention": true`; a boolean, `400` otherwise) |

The model kinds are `gcnii` (the default), `gatii` and `graphgps` (see [graphgps.md](graphgps.md)). `attention: true` is only ever GATII*: with `model` set to another kind it is a `400`.

`eval`, `infer`, `embed`, `link` and `eval-link` need no flag: the model is read from its weights file, which says which kind it is. The training log shows `GATII* layers` instead of `GCNII* layers`.

Through gligabao: `POST /v1/gb/training/jobs` with `"model_type": "gcnii"` takes `"model": "gatii"` (or `"attention": true`) in its params. It is forwarded to sargo (`go/internal/sargo/gcnii.go` `GCNIITrainRequest.Model`, `go/internal/training/gcnii`) and kept in the run's meta (`model`, and `attention` for the rows written before), in the `gcnii.v1` meta and in the `TrainParams` of the history. In the web UI (`gloflow_emergence`, `gf_solo_neo`, training modal) the GCNII* form has a `network` select: *GCNII\** or *GATII\**.

## Weights file

The file layout is the one of GCNII* (see `weights.rs`), with two differences:

- the magic is `GAT*` (`GATL` when the model also has a link head) instead of `GCN*` (`GCNL`; GraphGPS has `GPS*` / `GPSL`);
- the parameters end with the `depth` attention vectors, so the file is `depth * 2 * hidden` f32 longer.

The parameter order is: `w0, b0, W1 (layers 1..depth), W2 (layers 1..depth), wo, bo, att (layers 1..depth)`; the attention tensors are named `L01.att`, `L02.att`, ... in the gradient metrics (`--grad-stats`, `--grad-map`). `GCN*` and `GCNL` files still load unchanged and give a GCNII* model. A `GAT*` file is **not** readable by deepblue (it only knows `gcnii_star`).

## Limits

See [gatii_limits.md](gatii_limits.md), which also explains the difference between the attention parameters (saved in the weights file) and the attention coefficients `α_ij` (never stored or returned).
