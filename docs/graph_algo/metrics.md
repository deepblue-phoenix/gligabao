# Metrics of the graph models (graph-core, sargo_py)

For measuring a training run see [metrics-training.md](metrics-training.md).

Opt-in metrics for GCNII* and GraphGPS: counters, estimated FLOPs, time and gradient statistics. They are off unless asked for, never run inside a loop or a kernel, and do not change the results of a pass. GATII* has no metrics yet. For the crate see [gcnii-core.md](gcnii-core.md).

## Rules

- **Off by default.** A workspace without metrics pays one `Option` check per pass (`encode`, `backward_encoder`) and nothing else.
- **Never in loops.** Counters (FLOPs, nodes, edges, layers) are computed from the shapes at the end of a pass. The gradient statistics are one sweep over a finished gradient, after the backward loops. Nothing is recorded in the kernels.
- **Time comes from the embedder.** `graph-core` is `no_std` and has no clock. The caller gives a function `fn() -> u64` (nanoseconds, monotonic). It is read twice per `encode` and twice per `backward_encoder`, whatever the depth or the graph size. With no clock there is no timing and no clock call.
- **Per model.** Each model has its own `Metrics` struct (`gcnii::Metrics`, `graphgps::Metrics`); they share only the clock type and `GradStat` (`common/metrics.rs`).
- **Plain data.** `Metrics` is `Copy`, with no allocation. Its update methods return a new `Metrics`; the `Workspace` keeps it. `merge` adds two (for example one per thread).

## graph-core API

```rust
ws.enable_metrics(Some(clock));   // fresh Metrics; None = no timing
ws.encode(input)?; ws.example_grads(input, label, scale, out)?;
let m: Option<&Metrics> = ws.metrics();   // None if never enabled
```

`type Clock = fn() -> u64` and `GradStat` are in `graph_core::common::metrics`. `GradStat { count, sum, sum_sq, max_abs, non_finite }` is a streaming statistic (`of(&[f32])`, `merge`, `mean()`, `l2()`, `rms()`). Non-finite values are counted, not summed.

### Counters (both models)

| Name | Meaning |
| --- | --- |
| `encode_calls`, `backward_calls` | calls of `encode` (a `forward` is one) and of `backward_encoder` (an `example_grads` is one) |
| `examples`, `correct`, `loss_sum` | training examples of `example_grads`, those classified right, the sum of their losses (mean = `loss_sum / examples`) |
| `nodes`, `edges`, `layers` | summed over the `encode` calls (`edges` = entries of the CSR graph) |
| `forward_flops`, `backward_flops` | estimated, see below |
| `encode_ns`, `backward_ns` | time in `encode` and `backward_encoder`; 0 without a clock |

`counters()` returns them by name as `(&'static str, f64)`.

### Estimated FLOPs

Computed from the shapes (a multiply-add counts 2), not measured. Only the matrix products, the propagation, the attention and the RWSE walks count; element-wise work is left out. The backward counts the matrix products twice (input and weight gradients); the GraphGPS attention backward is a rough 2x of its forward. Use them for throughput trends (`forward_flops / encode_ns`), not as exact numbers.

### Gradient statistics

One `GradStat` per tensor group, merged over layers and over passes, filled after `backward_encoder` (the head's after the head gradient). `grads()` returns them by name.

| Model | Groups |
| --- | --- |
| GCNII* | `w0`, `b0`, `w1`, `w2` (all layers), `head` |
| GraphGPS | `input` (`w0`, `b0`), `local` (`w1`, `w2`), `rwse`, `attention` (`wq wk wv wp`), `norm` (`gamma beta`), `ffn`, `head` |

The statistics are of the gradients as written, so they include the `scale` of the call (1 / batch size). A growing `non_finite` count or a `max_abs` spike is the sign of a diverging training. For a link example the `head` group is the link head's gradient.

## sargo (std side)

- `gcnii::engine::now_ns()`: the clock handed to graph-core (nanoseconds since the first call, monotonic).
- `gcnii::engine::Metrics`: an enum over the GCNII* and GraphGPS metrics (`model()`, `counters()`, `grads()`, `merge()`); `merge_opt` adds two optional ones. `Workspace::metrics()` is `None` for GATII*.
- Inference: `train::classify_measured` and `embed::embed_measured` are `classify` and `embed` plus `Option<Metrics>`. Only these measure; the plain functions never do.
- Training: `TrainOptions::metrics` and `LinkOptions::metrics` (default false). When set, every example's passes are measured (`GcniiStar::example_grads_with`, `GcniiStar::link_grads`) and the metrics of each **batch** are added (one lock per batch, not per element) to `TrainControl::metrics()`. A link example is one workspace, so its `encode` and `backward_encoder` are both counted; with `class_weight` the classification example is counted too. Measuring does not change the trained weights (tested).
- `users::Job::metrics`: the `TrainControl` metrics, live while the job runs (`train_status`) and final when it ends, also for a cancelled or failed job. `None` if the training did not measure, or for GATII*.
- Not exposed over HTTP or the CLI yet (`options_from_value` and the CLI set `metrics: false`).

## Python (`gligabao_sargo`)

```python
r = sargo.infer(graph, user_id="alice", metrics=True)
r.metrics.counters["forward_flops"], r.metrics.counters["encode_ns"]

emb, m = sargo.embed(graph, user_id="alice", normalize=True, metrics=True)   # a tuple, only with the flag

job = sargo.train("alice", graphs, labels, metrics=True)     # also train_link, train_enrich
sargo.train_status("alice").job.metrics                       # live while running
job.metrics.counters["backward_flops"] / job.metrics.counters["backward_ns"]   # FLOPs per ns
job.metrics.grads["head"]["l2"], job.metrics.grads["w1"]["max_abs"]
```

- `metrics=False` (the default): nothing is measured, `Inference.metrics` and `Job.metrics` are `None`, `embed` returns the array.
- `RunMetrics`: `model` (`"gcnii"` or `"graphgps"`), `counters` (dict name -> number), `grads` (dict group -> `count`, `mean`, `l2`, `rms`, `max_abs`, `non_finite`; empty for an inference, which has no backward pass), `to_dict()`.
- A training's `grads` are summed over all its steps: `mean`, `l2` and `rms` are over every gradient value of the whole run, and `max_abs` is the largest. They are not per step. For a per-step view use the `grad_stats` option of the CLI.
- For a GATII* model `metrics` is `None` even with the flag.

## Not done yet

- GATII* metrics.
- Per-epoch metrics (the totals are cumulative).
- Metrics in the HTTP API and the CLI.
- Consumers outside `sargo_py` (the booter).

## Files

`graph-core/src/common/metrics.rs`, `gcnii/metrics.rs`, `graphgps/metrics.rs` (the types; the passes that fill them are in each model's `workspace.rs`), `rust/sargo/src/gcnii/engine.rs` (`now_ns`, `Metrics`), `train.rs` (`TrainControl::metrics`), `users.rs` (`Job::metrics`), `rust/sargo_py/src/results.rs` (`RunMetrics`).
