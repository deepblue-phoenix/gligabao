# GraphGPS: GCNII* with global attention and positional encodings

GraphGPS (Rampášek et al., NeurIPS 2022, "Recipe for a General, Powerful, Scalable Graph Transformer") is the third graph model of [sargo](../../rust/sargo/README.md), next to [GCNII*](gcnii.md) and [GATII*](gatii.md). It is the minimal variant: a local message passing layer and a global self-attention layer in parallel, per layer. Trained and run on the CPU; the maths is in `rust/sargo/graph-core/src/graphgps/`.

## What changes

GCNII* only looks at the neighbours of a node. GraphGPS adds two things: a **positional encoding** of every node from its structure, and a **global branch** where every node attends to every other node of the graph.

```
RWSE_i  = (P_ii, P²_ii, ..., P^K_ii)          K = 16, the return probabilities of a random walk
H0      = ReLU(W0 X + b0 + MLP(RWSE))           MLP = Linear(K, hidden) - ReLU - Linear(hidden, hidden)

per layer l = 1..depth, with H = H_{l-1}:
  local  = the GCNII* layer of H (Â propagation, initial residual H0, identity mapping β_l)
  global = Wp · MHA(H)                           every node attends to every node, heads = 4, 2 or 1
  Y      = LayerNorm(local + global + H)
  H_l    = Y + W_b GELU(W_a Y + b_a)             the FFN, 2x expansion, with its residual

out     = Wo · mean_nodes(H_depth) + bo          the same head as GCNII*
```

The input X, the pooling, the head, the link head and the training loop are the same as for GCNII*. The number of heads is 4 when `hidden` is divisible by 4, else 2, else 1.

## Using it

| Where | How |
|---|---|
| `sargo gcnii train DIR --save w.bin` | add `--model graphgps` |
| `sargo gcnii train-link DIR --save out.w` | add `--model graphgps` (only for a new model; with `--init` the model of the file is kept) |
| `POST /v1/gcnii/train` (sargo) | `"model": "graphgps"` in the body (`400` for an unknown model) |
| gligabao training job | `POST /v1/gb/training/jobs` with `"model_type": "gcnii"` and `"model": "graphgps"` in the params |

`eval`, `infer`, `embed`, `link` and `eval-link` need no flag: the model is read from its weights file. The training log shows `GraphGPS layers`.

The model kind is kept in the run's meta (`model`, in the `gcnii.v1` meta) and in the `TrainParams` of the history.

## Weights file

- the magic is `GPS*` (`GPSL` when the model also has a link head); the header is the same as for GCNII* (`in_features`, `classes`, `hidden`, `depth`, the type vocabulary);
- the parameters are the shared ones (`in.W0`, `in.b0`, `L01.W1`..., `out.Wo`, `out.bo`), then the RWSE MLP (`gps.rwse.W1`, `gps.rwse.b1`, `gps.rwse.W2`, `gps.rwse.b2`), then the block of every layer: `Wq`, `Wk`, `Wv`, `Wp`, `gamma`, `beta`, `Wa`, `ba`, `Wb`, `bb` (named `L01.Wq`, ..., `L01.bb` in the gradient metrics);
- `GCN*`, `GCNL`, `GAT*` and `GATL` files do not change; a `GPS*` file is not readable by deepblue (it only knows `gcnii_star`).

## Limits

- **Memory and time.** The global attention is dense: time `O(n² · hidden)` per layer, memory `O(n · hidden)` (the attention works row by row, an `n × n` matrix is never built). The RWSE costs `O(n · K · edges)`. Meant for graphs up to about 2000 nodes; GCNII* and GATII* stay linear in the edges.
- **No sparse global branch.** Every node sees every node, so the model cannot tell a long-range link from no link by the graph alone; the structure enters through the RWSE and the local branch.
- **Not checked on real data yet.** The tests check the gradients against finite differences and that the model learns a toy problem (`cargo test --workspace` in `rust/sargo`); the quality on the gligabao datasets is not measured.
