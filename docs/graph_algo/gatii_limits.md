# GATII* limits

Known limits of [GATII*](gatii.md) (the attention variant of [GCNII*](gcnii.md), in sargo).

- One head, attention over the layer input `H` (not over `W H` as in the original GAT).
- The attention coefficients `α_ij` are not returned by the API (see the difference below); only `infer`, `embed` and `link` outputs are.
- A `GAT*` weights file is not readable by deepblue (it only knows `gcnii_star`).
- Attention can overfit small graphs; whether it beats GCNII* depends on the data, so compare both on the same validation split. No benchmark of GATII* against GCNII* on real data is documented yet.

## Attention parameters vs attention coefficients

Two different things are both called "attention weights"; this page and [gatii.md](gatii.md) keep them apart:

| | Attention **parameters** `a_l = [a_src, a_dst]` | Attention **coefficients** `α_ij` |
|---|---|---|
| What | one learned vector per layer (`2 * hidden` values) | the softmax weight of neighbour `j` for node `i`, per edge and per layer |
| Depends on | nothing, they are model weights | the input graph and its node features |
| Trained | yes | no, computed in every forward pass from the parameters |
| In the weights file | **yes** (end of a `GAT*` / `GATL` file) | no |
| Returned by the API / CLI | no (only through the weights file; their gradients show as `L01.att`, ... in `--grad-stats` / `--grad-map`) | **no** (limit above) |
