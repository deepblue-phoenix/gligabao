# Wire the GCNII* enrichment task into the HTTP routes and the Go side, and add the concept head

**Date** 2026-12-07
**Version** 0.267.0
**Status** open

## Context

The enrichment task (learn the grounding of a concept graph to an ontology from grounded graphs) was added to `graph-core` (`common/enrich.rs`) and to the sargo CLI: graph documents with `"base"`, `train-link` (picks enrichment examples for them), `eval-enrich`, `enrich`. See `docs/graph_algo/gcnii-enrich.md`. It was kept to the CLI so the task stayed scoped.

## Remaining work

- [ ] HTTP in `rust/sargo/src/router.rs` / `users.rs`: a route like `POST /v1/gcnii/enrich` (`{"graph", "ontology", "top_k"?, "threshold"?, "method"?, "user_id"?}`) calling `gcnii::enrich::rank`, and `POST /v1/gcnii/enrich/eval` calling `enrich::evaluate`. Check that `"task": "link"` training with graphs that have `base` works through `users.rs` (the documents are read by `Graph::from_value`, but nothing tests it there).
- [ ] Go: `go/internal/sargo/gcnii.go`, `go/internal/api/model`, `go/internal/training/gcnii` and the Python client (`gligabao_sargo`) for the routes above; docs of the routes in `docs/graph_algo/gcnii.md`.
- [ ] The concept head (section 7 of `docs/graph_algo/gcnii-enrich.md`): `ConceptTask` / `ConceptGradients`, a loss in `common/`, `Workspace::concept_grads` in each of the three models, a weights file magic.

## How to pick it up

`cargo test --workspace` in `rust/sargo`. The tests of `src/gcnii/enrich.rs` show a full train / eval / rank on a toy task for the three models. Mind that GraphGPS collapses with a too high learning rate. Done when the routes answer like the CLI and the doc's "Limits" section no longer says only the CLI is wired.
