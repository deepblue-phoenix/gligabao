# Finish GraphGPS support: core docs, C ABI notes, the web training form

**Date** 2026-12-05, **Version** 0.263.0, **Status** open

## Context

0.263.0 makes GraphGPS selectable like GCNII* and GATII*: sargo's `src/gcnii/` takes `model` / `--model` (`graphgps`), the weights file has
the magics `GPS*` / `GPSL` (`rust/sargo/src/gcnii/weights.rs`), `ModelConfig::kind` replaces `attention: bool`, and gligabao's training
job takes `"model"` (`go/internal/training/gcnii/gcnii.go`, `go/internal/sargo/gcnii.go`). The user-facing doc is
`docs/graph_algo/graphgps.md`. Left out of scope: the core crate's own docs (they still describe the pre-0.262 `attention` field and
do not mention GraphGPS), and the web training form, which lives in the other repo `../gloflow_emergence`.

## Remaining work

- [ ] `docs/graph_algo/gcnii-core.md`: the crate's `Dims` is `kind: Kind` (`Gcnii`, `Gatii`, `GraphGps`), not `attention: bool` (renamed in 0.262.0). Update the layout section, the example `Dims { ... }` (line ~54), the C struct description (line ~73, the `Dims` is now `size_t` x4 and an enum), and add the GraphGPS part (`graphgps/`, its tensors and buffers, `common/dispatch.rs`).
- [ ] `docs/graph_algo/gcnii-core-embedding.md`: step 2 "Make `Dims`" says `attention` (true for `GAT*`); it must say `kind` from the magic (`GCN*`/`GCNL` Gcnii, `GAT*`/`GATL` Gatii, `GPS*`/`GPSL` GraphGPS), and the checklist item at line ~107 likewise. The magic list in step 1 is already updated.
- [ ] `rust/sargo/graph-core/src/common/ffi.rs`: check that a C caller can pass GraphGPS (the `Dims` it gets carries `kind`), and document the enum values in `docs/graph_algo/gcnii-core-embedding.md`.
- [ ] `rust/sargo/graph-core/src/common/mod.rs` and `lib.rs` docs say the crate has three parts; check the paragraph on the C ABI mentions GraphGPS buffers (`graphgps::buffers`) and the Memory section.
- [ ] Web training form `../gloflow_emergence/web/src/gf_solo_neo/src/ts/training/gf_training_modal.ts` (around lines 248, 353, 375): the GCNII* form has a `network` select with *GCNII\** and *GATII\** only. Add *GraphGPS* and send `"model": "graphgps"` (or `"model": "gatii"` instead of `"attention": true`) in the params. Lives in another repo: commit there.

## How to pick it up

- Rust: `cd rust/sargo && cargo test --workspace` (the GraphGPS gradient check is `graphgps_gradients_match_finite_differences` in `src/gcnii/model.rs`; the 100-graph end to end test `graphgps_trains_and_infers_on_100_graphs` is in `tests/gcnii_e2e.rs`).
- Go: `cd go && go test ./internal/sargo/... ./internal/training/gcnii/...`.
- Rebuild the embedded sargo after any Rust change: `./run_build_rust.sh --embed` (needs musl-tools), then `go build`.
- Done when: the docs name the current `Dims::kind` everywhere, and the web form can start a GraphGPS training that ends `done` on a dev instance.
- Gotcha: the GraphGPS attention is dense (`O(n² · hidden)` per layer); `docs/graph_algo/graphgps.md` says up to about 2000 nodes. A UI option should not suggest it for big graphs.
