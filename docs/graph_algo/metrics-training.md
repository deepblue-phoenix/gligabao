# Training metrics (sargo, sargo_py)

How to measure a training run of the graph models (GCNII*, GraphGPS; GATII* has no metrics yet): throughput, estimated FLOPs, time per pass and the gradient statistics, summed over all the steps of the run. For what the numbers mean and the rules they follow (off by default, never in a loop, the clock is given by the embedder) see [metrics.md](metrics.md).

## Turning it on

```python
job = sargo.train("alice", graphs, labels, metrics=True, wait=True)   # also train_link, train_enrich
job.metrics.counters["examples"]
```

- `metrics=False` (the default): nothing is measured, no clock call, `Job.metrics` is `None`.
- With `metrics=True` the weights that come out are the same as without (tested).
- In Rust: `TrainOptions::metrics` and `LinkOptions::metrics`. The HTTP API and the CLI do not take it yet (they set it to false).

## Where the numbers come from

1. Each example runs in its own `graph-core` workspace with the metrics enabled (`GcniiStar::example_grads_with`, `GcniiStar::link_grads`). The clock is `engine::now_ns`, read twice per `encode` and twice per `backward_encoder`.
2. The metrics of the examples of a **batch** are added together and given once to the run's `TrainControl::add_metrics` (one lock per batch, never per element or per layer).
3. `TrainControl::metrics()` is the total so far. The job copies it: `users::Job::metrics`.

| Training | What one example is | Passes counted per example |
| --- | --- | --- |
| `train` (classification) | one graph | `encode` + head + `backward_encoder`: 1 each |
| `train_link`, frozen encoder | one graph with held-out pairs | link pass: `encode` + `backward_encoder`; only the link head gradient is filled |
| `train_link`, `encoder="train"` | same | same, and the encoder gradients too |
| `train_link` with `class_weight` > 0 | same, plus the classification example of the graph | the link pass and the classification pass: 2 encodes, 2 backwards, 1 `examples` |
| `train_enrich` | a link training with a trainable encoder, `class_weight` 0 | as `train_link` with `encoder="train"` |

`examples`, `correct` and `loss_sum` count the classification examples only (`example_grads`); a link example has no class loss.

## While it runs, and after

- `sargo.train_status(user_id).job.metrics` is the total so far (live). A watcher can poll it next to `epoch` and `epoch_losses`.
- When the job ends it is final, for `done`, `cancelled` and `failed` alike (a cancelled run keeps what it measured up to the stop).
- A new training of the same user replaces the job and starts from zero.

## Reading the numbers

```python
c, g = job.metrics.counters, job.metrics.grads

c["examples"] / (c["encode_ns"] + c["backward_ns"]) * 1e9     # examples per second in the passes
c["backward_flops"] / c["backward_ns"]                         # estimated GFLOP/s of the backward
c["forward_flops"], c["backward_flops"]                        # estimates from the shapes
c["loss_sum"] / c["examples"]                                   # the mean training loss over the whole run

g["head"]["l2"], g["w1"]["max_abs"], g["head"]["non_finite"]
```

- Times are the time inside the passes only. The SGD step, the batching and the graph preparation are not in it, so wall-clock time of the job is larger; use `Job.started_unix` / `finished_unix` for it.
- **Gradient statistics are over the whole run**, not per step: `count` is the number of gradient values seen, `mean`, `l2` and `rms` are over all of them, `max_abs` is the largest. The gradients are as written, with the `1 / batch size` scale. Compare two runs with the same data and options, or look at `max_abs` and `non_finite` for a divergence: any `non_finite` > 0 means a NaN or an infinity reached a gradient. For one line per K steps use the CLI `--grad-stats K`.
- GraphGPS groups: `input`, `local`, `rwse`, `attention`, `norm`, `ffn`, `head`. GCNII*: `w0`, `b0`, `w1`, `w2`, `head`. In a link training the `head` group is the link head's gradient.
- FLOPs are estimates (matrix products, propagation, attention, RWSE walks), so use them for trends and for comparing runs, not as exact figures.

## Cost

Measuring adds the two clock calls per pass and one sweep over the gradient per `backward_encoder` (the statistics), plus one lock per batch. It does not touch the kernels. The sweep reads the gradient vector once, which is small next to the backward pass it follows.

## Not done yet

- Per-epoch snapshots (the totals are cumulative; a client can take differences of two polls).
- The HTTP `"metrics"` option and the CLI flag.
- GATII* metrics.
- Metrics of the evaluation at the end of a training (`evaluate`, `compare_typed`); only the training passes are counted.

## Files

`rust/sargo/src/gcnii/train.rs` (`TrainOptions::metrics`, `train_batch`, `TrainControl::{add_metrics, metrics}`), `link_train.rs` (`LinkOptions::metrics`, `train_link`), `model.rs` (`example_grads_with`, `link_grads`), `users.rs` (`Job::metrics`, `train_status`, `finish`), `engine.rs` (`Metrics`, `merge_opt`, `now_ns`), `rust/sargo_py/src/engine.rs` (the `metrics` argument), `results.rs` (`Job.metrics`, `RunMetrics`).
