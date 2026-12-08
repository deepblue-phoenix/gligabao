# Changelog

All notable changes to gligabao are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and the project uses [Semantic Versioning](https://semver.org/) (while below 1.0.0: a minor bump may break things).

Newest entry first; its version must equal the contents of `VERSION` (repo root) (checked by `go test`). See [AGENTS.md](AGENTS.md).

## [0.279.0] - 2026-12-10

### Added
- `gligabao_sargo` (`rust/sargo_py`): `Qwen3Embedding(model, tokenizer, max_tokens=512)` exposes the Qwen3-Embedding-0.6B (Q8_0) model in process, with one method, `embed(text, dim=None)`, that returns the L2-normalized float32 numpy embedding (1024 values, or a shorter `dim`).

## [0.278.0] - 2026-12-10

### Added
- `qwen3-emb`: reusable `Embedder` (buffers allocated once, 0 heap allocations per embedding), a `criterion` benchmark, and the phase 6 gates (allocations, SciFact nDCG@10 against BF16, latency); `run_qwen3_container.sh bench` and `retrieval-baseline`.

### Changed
- `qwen3-emb` runs its kernels on its own thread pool instead of `rayon` (`QWEN3_THREADS` sets the size; `RAYON_NUM_THREADS` no longer applies).

## [0.277.0] - 2026-12-09

### Added

- sargo `qwen3-emb`: phase 5 of the Qwen3-Embedding-0.6B engine (in progress), x86-64 SIMD and parallelism. `qwen3-emb-core` has runtime CPU dispatch (SSE4.1, AVX2+FMA, AVX-512 VNNI; scalar fallback), SIMD `Q8_0` dot product / quantizer / RMSNorm / SwiGLU, an online-softmax attention and chunked layers (memory grows 12 KB per token, no `[t, t]` scores), and a `Parallel` trait implemented with `rayon` in `qwen3-emb`. Gate: `./run_qwen3_container.sh gate 5` (the end-to-end "cosine vs scalar > 0.99999" is not reachable for `W8A8`, see `progress.md`).

### Changed

- `Workspace::f32_len` / `block_len` are smaller for long inputs; `Workspace::with_exec` selects instruction set and threads (default scalar).

## [0.276.0] - 2026-12-09

### Added

- sargo `qwen3-emb`: phase 4 of the Qwen3-Embedding-0.6B engine, the scalar forward pass. `qwen3-emb-core` has the 28-layer model (QK-Norm, RoPE, GQA, causal attention, SwiGLU), last-token pooling, final RMSNorm, L2 norm with optional Matryoshka cut, a caller-buffer `Workspace`, and `W8A32` / `W8A8` modes (`matmul_q8_0_f32`); `qwen3-emb` has `ModelFile::load()`. Gate (`./run_qwen3_container.sh gate 4`, `W8A8`, criteria relaxed to layer 0 > 0.9998, final > 0.999 vs BF16 and > 0.9995 vs the Python `Q8_0` check): final cosine 0.9991-0.9993 vs BF16, 0.9996 vs Python, passed on 3 cases.
- `gate 1` also writes `phase1_q8_final.json` (Python `Q8_0` embeddings).

## [0.275.0] - 2026-12-08

### Added

- sargo `qwen3-emb`: phase 3 of the Qwen3-Embedding-0.6B engine, the scalar `Q8_0` math kernels. `qwen3-emb-core` has `quantize_row_q8_0`, `vec_dot_q8_0` / `matmul_q8_0` (`W8A8`), RMSNorm, RoPE (split-half, theta 1e6), causal softmax and SwiGLU (the core now depends on `libm`); `qwen3-emb` has a zero-copy `mmap` loader of the quantized model (`memmap2`). The gate (scalar `Q8_0` matmul against `F32` on synthetic `[64,1024] x [3072,1024]`: max relative error 1.07% < 1.5%, row cosine 0.999958 > 0.9998) passed: `./run_qwen3_container.sh gate 3`.

## [0.274.0] - 2026-12-08

### Added

- sargo `qwen3-emb`: phase 2 of the Qwen3-Embedding-0.6B engine, the byte-level BPE tokenizer. `qwen3-emb-core` (`no_std`, no allocator) has the tokenizer over caller-given tables (the pre-tokenizer of Qwen3's regex written by hand with generated Unicode `\p{L}` / `\p{N}` tables, the BPE merge loop, special tokens, the final `<|endoftext|>`, a left-padding helper); `qwen3-emb` loads `vocab.json`, `merges.txt` and `tokenizer.json`, and has the CLI `qwen3-emb tokenize <model dir> <text>`. The gate (bit-exact token ids against the Hugging Face tokenizer on 27 strings: English, Serbian, Greek, CJK, Hindi/Thai/Arabic, emoji, whitespace, code, special tokens) passed 27/27: `./run_qwen3_container.sh gate 2`.
- `oracle.py` has token-only cases (`oracle.py tokens` adds them to an existing `oracle.bin` without running the model); the wrapper has `oracle tokens` and `phase2`.

## [0.273.0] - 2026-12-08

### Added

- sargo `qwen3-emb`: phase 1 of the Qwen3-Embedding-0.6B engine. The `Q8_0` block and `f16` conversions in `qwen3-emb-core`; an offline quantizer (`qwen3-emb quantize <model.safetensors> <out.bin>`) that writes the 64-byte aligned `qwen3-emb-0.6b-q8.bin` (format in `docs/inference/qwen3_embedding_0.6B/format.md`); a Python reference oracle (`oracle.bin`) and the phase 1 gate (final cosine >= 0.9995 against the BF16 model on 4 inputs: passed, 0.99954 to 0.99959) in `rust/sargo/qwen3-emb/tools/`.
- Dedicated Docker images for that work (`rust/sargo/docker/Dockerfile.qwen3-rust`, `Dockerfile.qwen3-oracle`) and the wrapper `run_qwen3_container.sh` (`build`, `test`, `fetch`, `oracle`, `quantize`, `gate <phase>`, `phase1`, `shell`).

## [0.272.0] - 2026-12-08

### Added

- sargo: scaffolding for a Qwen3-Embedding-0.6B inference engine (8-bit `Q8_0`, inference only): crates `qwen3-emb-core` (`no_std`, no allocator) and `qwen3-emb` (std, I/O only). No functionality yet; the plan, phases and progress are in `docs/inference/qwen3_embedding_0.6B/` (`instruction.md`, `progress.md`).

## [0.271.0] - 2026-12-07

### Added

- sargo: two new crates, `gfs-core` (`no_std`, no allocator, no dependencies) and `gfs` (std, used by sargo). gfs is a minimal append-only journal format for nodes, edges, node attributes and embedding vectors, readable by byte range (S3). Updates and deletes are appended records (tombstones, label updates, embedding overrides); every commit appends its blocks, the directory entries of only those blocks and a 16 byte footer linking to the previous commit, so no directory or trailer is left behind. `gfs::compact` rewrites a long journal into one commit (record ids stay stable). Docs and an SVG report with binary layout diagrams: `docs/gfs/`.

## [0.270.0] - 2026-12-09

### Removed

- GATII* (GCNII* with learned graph attention) is gone, from sargo and from gligabao; it will not be used or experimented with any more. sargo: the `graph-core` module `gatii/` (and its C ABI `gatii_*`), `Kind::Gatii`, the model name `gatii` (`--model`, the `model` of a request, `gligabao_sargo.MODELS`), the `--attention` flag and the `attention` request key, and the weights file magics `GAT*` / `GATL` (such files no longer load). gligabao: `GCNIIModelGATII`, the `attention` field of the GCNII training request, of the job params and of the run history/meta (old runs keep a stale `attention` key in their stored JSON, now ignored), and the pages `docs/graph_algo/gatii.md` and `gatii_limits.md`. The remaining models are GCNII* and GraphGPS.

## [0.269.0] - 2026-12-08

### Added

- sargo `graph-core`: opt-in metrics for GCNII* and GraphGPS (`Workspace::enable_metrics(clock)`, `Workspace::metrics()`; `gcnii::Metrics`, `graphgps::Metrics`). Off by default (one `Option` check per pass). Counters (calls, nodes, edges, layers, examples, loss), estimated FLOPs from the shapes, time only if the embedder gives a clock function (read twice per `encode` and per `backward_encoder`, never in a loop), and streaming gradient statistics (count, mean, L2, RMS, max, non-finite) per tensor group, computed in one sweep after the backward pass. The results of the passes do not change. GATII* has no metrics yet.
- `gligabao_sargo`: `Sargo.infer(..., metrics=True)` fills `Inference.metrics` and `Sargo.embed(..., metrics=True)` returns `(embedding, metrics)`; both give a `RunMetrics` (`model`, `counters`, `grads`, `to_dict()`). Without the flag nothing is measured. Trainings too: `train`, `train_link` and `train_enrich` take `metrics=True`, and `Job.metrics` (live in `train_status` while running, final when over) sums the counters, estimated FLOPs, time and gradient statistics of all the steps. Measuring does not change the trained weights.
- `docs/graph_algo/metrics.md` and `metrics-training.md`: new pages on the metrics and on measuring a training; linked from `gcnii-core.md`.

## [0.268.3] - 2026-12-07

### Changed

- sargo `graph-core`: the two heads of the graph models are now types. `LinkHead` (a validated view of the link head floats, with `logit` and `probability`) replaces the loose `&[f32]` and the functions `pair_logit` and `link_probability`; `ClsHead` (the place of `wo` and `bo` in the parameters, with `forward` and `backward`) replaces `layer::head` and `layer::head_backward` and the copied `wo()`/`bo()` logic of the three models (`Dims::cls_head()`). No change in behaviour or in the weights files.
- `docs/graph_algo/gcnii-heads.md`: new page on the heads; `gcnii-core.md` updated.

## [0.268.2] - 2026-12-07

### Changed

- `docs/sargo-python.md`: the enrichment functions of `gligabao_sargo` (`Graph(base=)`, `train_enrich`, `enrich`, `enrich_eval`).

## [0.268.1] - 2026-12-07

### Added

- `docs/graph_algo/graph-outputs.md`: an overview of what the graph models of sargo (GCNII\*, GATII\*, GraphGPS) can output.

## [0.268.0] - 2026-12-07

### Added

- `gligabao_sargo` enrichment: `Graph(..., base=B)` / `Graph.base` mark an enriched graph; `Sargo.train_enrich(user_id, graphs, ...)` trains on such graphs (the grounding is hidden and learned, the encoder trains), `Sargo.enrich(graph, ontology, top_k=, threshold=, method=)` proposes the ontology nodes for each concept (`Enrichment` of `EnrichLink`) and `Sargo.enrich_eval(graphs)` scores a model on enriched graphs with the grounding hidden.

## [0.267.0] - 2026-12-07

### Added

- Enrichment task for GCNII\*, GATII\* and GraphGPS: train on graphs that were grounded to an ontology and ground graphs that never were. A graph document may have `"base": B` (nodes `0..B` are the concepts, the rest come from the ontology, the edges between them are the grounding); `sargo gcnii train-link` hides every grounding edge from such a graph and trains the link head on them, `sargo gcnii eval-enrich DIR --load w` tests it, and `sargo gcnii enrich G.json --ontology ONTO.json --load w [--top-k K] [--threshold X]` proposes the ontology nodes for each concept. The logic (examples and scoring) is `graph_core::common::enrich`, `no_std` and without allocation. Docs: `docs/graph_algo/gcnii-enrich.md`.

## [0.266.0] - 2026-12-06

### Added

- `gligabao_sargo.random_walk(graph)`: for debugging, returns the random walk encoding (RWSE) GraphGPS computes, with the matrices it comes from: the adjacency `A`, the transition matrix `P = D^-1 A`, the return probabilities `(P^k)_ii` for k = 1..16 and the standardized RWSE the model's MLP receives (float32 numpy arrays).

### Changed

- `graph-core` `graphgps::rwse` splits `compute` into `returns` (the raw return probabilities) and `standardize`; the result of `compute` is the same.

## [0.265.0] - 2026-12-06

### Added

- `gligabao_sargo.node_features(graphs, *, vocab=None, max_types=32)`: for debugging, returns the input encoding the models receive: the node type vocabulary (built from the graphs as training builds it, or the given one), the labels of the rows of X and the initial matrix X (`(width, n)` float32 array per graph). Docs: `docs/graph_algo/node-input.md`.

## [0.264.0] - 2026-12-05

### Added

- A third PyPI package, `gligabao-sargo` (`clients/py_sargo`, Rust crate `rust/sargo_py`): the graph models of sargo (GCNII\*, GATII\*, GraphGPS) as a Rust extension called in the Python process (PyO3 + numpy). No server, no HTTP, no JSON: `Graph` is built from Python lists or numpy arrays and `Sargo(models_dir=... | weights=... | config=...)` has `infer`, `embed`, `link`, `link_eval`, `train`, `train_link`, `train_status`, `train_cancel` and `wait`, returning Python objects and numpy arrays. Per-user models use the same directory layout as sargo. `ops/pypi.py --build_sargo_py` builds the wheel of the machine it runs on (Linux and macOS; Windows fails early; one `abi3` wheel per platform, tested in a fresh virtual environment) and the default release builds it on Linux and macOS. Docs: `docs/sargo-python.md`, `docs/pypi.md`.
- sargo has a typed Rust API for the graph models (`sargo::api`, `gcnii::train::classify`, `gcnii::link::rank`, `gcnii::link_eval::compare_typed`, typed `Job` / `TrainStatus` and `UserModels::start_samples` / `start_link_samples` / `train_status` / `cancel_training`, `dataset::samples_from_graphs`), with defaults for the options.

### Changed

- sargo: the HTTP server, the LLM providers and the router are now behind the default cargo feature `server` (`ureq` is optional); the `sargo` binary needs it (the default build is unchanged). The HTTP handlers of the graph models are thin wrappers over the typed API; the JSON they answer is unchanged.

## [0.263.0] - 2026-12-05

### Added

- GraphGPS can be trained, and then used, like GCNII* and GATII*: sargo `POST /v1/gcnii/train` and `train-link` take `"model": "gcnii" | "gatii" | "graphgps"` (default `gcnii`), `sargo gcnii train|train-link` take `--model` (`--attention` still means `gatii`), and gligabao's training job (`model_type` `gcnii`) takes `"model"` in its params and sends it to sargo. A GraphGPS model is saved as `GPS*` (`GPSL` with a link head) in the weights file; infer, embed, link and eval read the kind from the file. The run's meta has the `model` (the `attention` field stays for older rows). Docs: `docs/graph_algo/graphgps.md`.

### Changed

- A `model` that is not one of the three, or `attention: true` with another model, is refused (`400` from sargo, a validation error from gligabao's client).

## [0.262.0] - 2026-12-05

### Added

- GraphGPS, the third graph model of the sargo core (`rust/sargo/graph-core/src/graphgps/`): RWSE input (random-walk return probabilities, 16 steps), then per layer the GCNII* layer (local) in parallel with multi-head self-attention over all the nodes (global), `LayerNorm(local + global + input)` and a 2x GELU FFN with residual. Selected with `Dims { kind: Kind::GraphGps, .. }`; forward, backward (checked against finite differences) and the C ABI work like for the other two models. The attention works row by row, so memory stays O(n * hidden) (time O(n^2 * hidden)); meant for graphs up to about 2000 nodes. Not yet selectable from the sargo CLI, the HTTP API or the weights files.

### Changed

- The crate `gcnii-core` is renamed `graph-core` (`rust/sargo/graph-core`, Rust name `graph_core`), since it now holds more than the GCNII family. **Breaking for Rust code that uses the crate directly:** `Dims::attention: bool` is replaced by `Dims::kind: Kind` (`Gcnii`, `Gatii`, `GraphGps`; `Kind` is `repr(C)`). The C function names (`gcnii_*`) are unchanged. Docs under `docs/graph_algo/` still use the old name until the next docs update.

## [0.261.2] - 2026-12-04

### Changed

- The `gcnii-core` crate (`rust/sargo/gcnii-core`) is laid out by model. `common/` holds what GCNII* and GATII* share (the graph, the features, the RNG, the initial weights, the size and parameter layout, the work buffer and the layer loop, the link head, the C ABI); `gcnii/` holds GCNII* (its propagation `Â h`); `gatii/` holds GATII* (the graph attention in `gatii/attention.rs`, its attention vectors and its buffers). `common/dispatch.rs` is the only place of `common/` that calls into the two models. The long argument lists are grouped in structs: `Workspace::encode`, `forward`, `example_grads`, `backward_encoder` and `link_grads` take an `Input { params, graph, x }` (and `Gradients`, `LinkTask`, `LinkGradients` for what they write) instead of separate slices (**breaking for Rust code that calls `gcnii-core` directly**; the C ABI is unchanged). Same maths, bit for bit. The public API is unchanged, so sargo and the C ABI need no change; the maths and the weights files are unchanged. `docs/graph_algo/gcnii-core.md` lists the new files.

## [0.261.1] - 2026-12-04

### Changed

- `VERSION` is back in the repo root (it is repo-wide, not part of the Go module). It is no longer embedded with `go:embed` (which cannot reach outside `go/`); the build stamps it into the server, agent and worker with `-ldflags -X` (`ops/build.py`, `Dockerfile`). A binary built without the stamp (`go run`, `go test`, an embedding program's own build) reports the version `local`. `AGENTS.md` and the docs say where the file lives.

## [0.261.0] - 2026-12-04

### Changed

- **All the Go code moved into the `go/` directory** (the repo also holds Rust, Python and TypeScript code). **Breaking for programs that embed gligabao:** the Go module is now `github.com/deepblue-phoenix/gligabao/go`, so the import paths are `github.com/deepblue-phoenix/gligabao/go`, `.../go/gbruntime`, `.../go/monitoring` and so on (the package names are unchanged). `go.mod`, `go.sum` and `VERSION` are now in `go/`; `CHANGELOG.md` stays at the root. A `go.work` at the root keeps `go build ./go/...` working from there.
- The embedded assets moved with it: the admin UI is still built into `admin_ui/dist`, and the build copies it into `go/adminui/dist`, which the package `go/adminui` embeds (was `admin_ui/embed.go`; `go:embed` cannot reach outside `go/`), and the embedded sargo (config and binary) is the package `go/sargoembed` (was `rust/sargo`); `ops/build.py sargo --embed` copies the binary and `rust/sargo/config.toml` there. The build scripts, the Dockerfiles and the docs follow the new paths.

## [0.260.1] - 2026-12-03

### Changed

- **The GCNII\* / GATII\* maths is now its own crate, `gcnii-core`** (`rust/sargo/gcnii-core`, a cargo workspace member of sargo). It is `no_std`, never allocates, and works on buffers given by the caller (Rust or C), so the model can be embedded in environments with no OS. Sargo uses it for all the model computation, in inference and in training: layers, loss, gradients, input features, initial weights, SGD, graph normalization and the link head. Behaviour is unchanged (same outputs and gradients as before, to float rounding); the weights files are unchanged. See `docs/graph_algo/gcnii-core.md` and the embedders guide `docs/graph_algo/gcnii-core-embedding.md`.
- Sargo: `src/gcnii/attention.rs` moved into the crate; `Dockerfile.builder` copies the crate manifest for `cargo fetch`.

## [0.260.0] - 2026-11-28

### Added

- **GATII\* (graph attention) for the graph classifier.** The GCNII\* model of sargo can be trained with learned graph attention (one GAT head per layer) instead of the fixed propagation: `--attention` on `sargo gcnii train` and `train-link`, `"attention": true` in `POST /v1/gcnii/train`, and in the params of a `gcnii` job of `POST /v1/gb/training/jobs`. It is forwarded to sargo and kept in the run's meta and history. Weights files of such models start with `GAT*` (`GATL` with a link head); `GCN*` files load as before and the other commands detect the kind from the file. See `docs/graph_algo/gatii.md`.

## [0.259.0] - 2026-12-04

### Added

- **Synthetic evals.** An LLM writes the cases of an eval from a definition the user gives: a prompt that describes the dataset, an optional prompt for the data corpus the cases run on, the model, the number of cases, and the mode (one case per call, or several per call in bulk). The definition is versioned (every change of its settings is a new version), the cases can be generated again from it (keeping the cases the user edited or added, or replacing all), and each case can be edited by the user. Generation runs in the background and is followed through its record (status, counts, tokens, cost). The shape of the expected case is part of the system prompt, and every generated case is validated like a user eval's.
- Routes under `/v1/gb/evals/synth`: `GET` and `POST /synth`, `GET` and `PUT /synth/{name}`, `POST /synth/generate/{name}`, `PUT /synth/cases/{name}/{case}`. `synth` is now a reserved eval name. See `docs/evals/synthetic-evals.md`.
- `GET /v1/gb/evals` tells the `origin` of each eval (`human` or `synthetic`) and, for a synthetic one, its `synth` summary.
- Schema: the tables `gb_synth_defs`, `gb_synth_def_versions`, `gb_synth_generations` and `gb_synth_cases` (new, created on start; no existing table changes). Go: package `internal/evals/synth`, `core.SynthDef` and friends, the `db.Store` functions `*Synth*`.

### Changed

- `DELETE /v1/gb/evals/{name}` also deletes an eval that has a def but no file (a synthetic eval whose first generation has not finished), and answers `409` while a generation of the eval is active.

## [0.258.0] - 2026-12-04

### Added

- **The parameters of functions and methods are entities of the code graph.** Every extractor (Python, TypeScript, JavaScript, Go) adds an entity of type `argument` for each named parameter, named after its function (`Class.method.name`), and a `has_argument` edge from the function to it. They are clearly tagged by type so they are easy to leave out: `memory_code.IsArgument(type)` and `memory_code.WithoutArguments(graph)` drop them (and their edges) for computations that only need the symbols. `self`/`cls` of a Python method, `this` of TypeScript, `_` and destructured parameters are not arguments. The `entities_by_type` and `edges_by_relation` stats of the `code` info count them too.

## [0.257.0] - 2026-12-03

### Changed

- **The language of the code of `remember` is classified by Jev.** With `content_type` `code` and Jev configured (`jev_api_key`), the first 30 lines of the code (at most 2 KiB) go to Jev (one `choice` question: `python`, `typescript`, `javascript`, `css`, `go` or `unsupported`). The call is recorded as an inference (stage `classify_language`). Code Jev calls `unsupported` is a `400`; a failed Jev call is a `503` (the language is not guessed behind its back). Without Jev the heuristic `memory_code.DetectContent` is still used. `code.detected` in the response is `jev` or `content`.
- Go: `jev.Client.ClassifyLanguage`, `memory_core.Classifier.ClassifyLanguage`; `memory_code.Resolve(lang)` and `memory_code.Describe(lang, detected, text)` take the language that was detected instead of detecting it.

## [0.256.0] - 2026-12-03

### Added

- **`remember` of code detects the language from the code.** With `content_type` `code` the language is always detected from the code (`memory_code.DetectContent`: Go, Python, TypeScript, JavaScript or CSS; Python if nothing else fits) instead of always being Python. The `filename` of the request is no longer used for the language, and code with an unsupported extension is no longer a 400. The code is stored under the default file name of the detected language (`snippet.py`, `snippet.ts`, ...).
- The response of a `remember` of code has `code`: the detected `language`, the `filename`, `detected` (always `content`), `lines`, `bytes` and the statistics of the syntax tree (`entities`, `edges`, `entities_by_type`, `edges_by_relation`, `type_decls`, `annotations`, `style_rules`).
- Code with no `dataset` is stored in the dataset `code` (not `main`), apart from other knowledge.

## [0.255.0] - 2026-12-02

### Added

- **Go code extraction** (`.go`), the third supported language family next to Python and TypeScript/JavaScript/CSS. It uses the Go standard library (`go/parser`, `go/ast`), so it is always built in (no `tsjs_css` tag). Structs are `class` entities, interfaces `interface`, other named types `type_alias`, package level `var`/`const` `variable`, functions `function` and methods `method` named `Recv.Method`; the module `defines` them and `imports` the import paths; embedded types are `inherits` edges; calls are `calls` edges (a call through the receiver, `s.run()`, is a call of `Recv.run`). Doc comments are the descriptions. Code without a file name is still taken as Python unless it has a `package` clause (then Go).

### Changed

- A `.go` file name is no longer rejected by `remember` with content type `code`.

## [0.254.0] - 2026-12-01

### Added

- **TypeScript is parsed with typescript-go, the official TypeScript parser, and no longer with esbuild.** esbuild drops all the type syntax while it parses (a type declaration is an empty `STypeScript` statement in its tree), so it cannot give types. One walk of the typescript-go tree now gives the whole graph of a TypeScript file: the same `defines`, `inherits`, `calls`, `imports` (static, `import()`, `require`, `import x = require`, `export ... from`) as before, plus interfaces and type aliases as entities (`interface`, `type_alias`), `implements` edges (class to interface), `inherits` edges between interfaces, `uses_type` edges (from a function, method, class, interface or alias to the types its annotations name; imports resolved), and the signature of a function or method as the description of its entity. Code is parsed as TypeScript, and as TSX if that has syntax errors; a syntax error in both fails the call. JavaScript (`.js`, `.jsx`, `.mjs`, `.cjs`) stays on esbuild.
- **CSS code extraction** (`.css`, esbuild's parser): selectors, custom properties and `@keyframes` as entities; `defines`, `uses` (`var(--x)`, `animation`) and `imports` (`@import`) as edges.
- `memory_code.Parse` / `ParseAuto` return one `Result` for TypeScript, JavaScript, CSS and Python: the `Graph`, the `Types` (interfaces, aliases, enums with members), the `Annotations` (parameter, return, variable and property types) and the CSS `Styles` (rules with selectors, context and declarations). `Extract` / `ExtractAuto` still give only the graph.
- The parser of typescript-go is a copy of its `internal/` packages (which cannot be imported), made into `internal/memory/memory_code/tsparser` (not committed, git-ignored) by `go run ./internal/memory/memory_code/gen_tsgo`. It is behind the new build tag `tsjs_css` (TypeScript, JavaScript, CSS; it replaces `esbuild`); `ops/build.py`, the Dockerfile and `run_tests.sh` run it next to `gen_esbuild` (and `python3 ops/build.py esbuild` runs both). `go.mod` gets the third party modules that typescript-go needs (`go-json-experiment/json`, `zeebo/xxh3`, `klauspost/cpuid`). Without the tag `go build` still works, and TypeScript/JavaScript/CSS are reported as unsupported.

### Changed

- `gen_esbuild` also copies the CSS parser of esbuild, and remakes its copy when the list of packages changes.

## [0.253.0] - 2026-11-30

### Added

- **TypeScript and JavaScript code extraction.** `remember` with `content_type: "code"` now reads the graph of TypeScript (`.ts`, `.tsx`, `.mts`, `.cts`) and JavaScript (`.js`, `.jsx`, `.mjs`, `.cjs`) with the parser of esbuild: classes (with `extends`), functions, arrow functions bound to a name, methods, namespaces and enums as entities; `defines`, `inherits`, `calls` and `imports` (static, dynamic `import()` and `require`) as edges. Imported names are resolved (`import {a} from "m"; a()` calls `m.a`). Interfaces and type aliases are not in the graph (esbuild drops them). It needs the Go build tag `esbuild`: the parser is a copy of esbuild's `internal/` packages (which cannot be imported), made into `internal/memory/memory_code/esparser` (not committed, git-ignored) by `go run ./internal/memory/memory_code/gen_esbuild`. `ops/build.py` (all commands, so also `ops/pypi.py`), the Dockerfile and `run_tests.sh` generate it and build with `-tags esbuild`; new command `python3 ops/build.py esbuild` only generates. A plain `go build` / `go get` works without the tag but reports TypeScript/JavaScript as unsupported (400 for a request with such a `filename`).
- New optional request field `filename` of `POST /v1/gb/remember` (and `RememberRequest.Filename` of the Go client, `WithFilename`, `GraphExtractRequest.Filename`): the extension picks the language of the code. Without it the code is taken as Python, as before. Code with an unsupported extension is a `400`.

### Changed

- `memory_code` has a language table (`Language`: name, extensions, extractor) instead of a fixed switch; `Detect` and `ExtractAuto` take the file name. A TypeScript/JavaScript syntax error fails the call.

## [0.252.1] - 2026-11-29

### Added

- Tests: 13 realistic Python programs (10 of about 100 lines, 3 of 230 to 250 lines; classes, inheritance, metaclasses, decorators, closures, nested functions, generators, async) in `internal/memory/memory_code/testdata/python/`. The tests check that the lexer and parser report no syntax error and that the extracted graph has the expected entities and edges.

## [0.252.0] - 2026-11-28

### Added

- **Code extraction** (`internal/memory/memory_code`): `remember` of content with `content_type: "code"` no longer goes through the LLM for the graph. After the graph extractor hook (if the hook handles the call, nothing else runs), code is parsed and its graph is read from the parse tree: classes, functions, methods and imported modules/names as entities; `defines`, `inherits`, `calls` and `imports` as edges. Other content types still use the LLM. The parser is pure Go (no cgo): generated with ANTLR4 from the `antlr/grammars-v4` Python 3 grammar (pinned commit) by `go run ./internal/memory/memory_code/gen`, which downloads the grammar and the ANTLR tool once into the user cache dir (needs Java, only to regenerate; the generated `pyparser/` is committed). Python is supported; Go is next (code that looks like Go fails with an "unsupported language" error for now).

## [0.251.0] - 2026-11-27

### Added

- **Graph extractor hook** (`ServeOptions.GraphExtractor`): the `extract_graph` stage of `remember` calls it, before the LLM, with the text and its content type. It either returns the graph itself (e.g. from AST parsing of code), in which case the LLM extraction does not run, or passes (`GraphExtractResult.Pass`) and the LLM extracts as before. Without the hook nothing changes. See `docs/hooks.md#graph-extractor`.
- **`content_type`** on `POST /v1/gb/remember`: `text` (default) or `code`, handed to the graph extractor hook (`400` for anything else or with an image). Also in the Go client's `RememberRequest`.

## [0.250.0] - 2026-11-26

### Added

- **`POST /v1/gb/training/gcnii/link`**: link prediction with the user's trained GCNII* model. Given a graph (a cluster) and a new node (`type`, optional `name` and known `neighbors`), it scores the new node against every node of the graph (the cosine of their node embeddings, 0 to 1, best first, `top_k` to cut). No extra training. Also `POST /v1/gcnii/link` in sargo and `sargo gcnii link` on the command line. See `docs/gcnii-link.md` and, for the head and the tests in detail, `docs/gcnii-link-head.md`.
- **A link-prediction head**, the second way to predict links, trained next to the classification: `POST /v1/gb/training/jobs` with `"model_type": "gcnii"` takes `"task": "link"` (with `holdout`, `encoder` `frozen`/`train`, `class_weight`, `init`). `frozen` trains only the head on top of the user's classification model (which keeps classifying as before), `train` trains the encoder too (with `class_weight` > 0 both heads train at once). Graphs sent in the body need no class for it. A model with a head is saved as a `GCNL` weights file (the `GCN*` layout plus the head); `sargo gcnii train-link` does the same on the command line.
- **`method`** (`cosine` or `head`) on `POST /v1/gb/training/gcnii/link` (default: the head if the model has one); the answer says which method scored.
- **`POST /v1/gb/training/gcnii/link/eval`** (and `POST /v1/gcnii/link/eval`, `sargo gcnii eval-link`): tests both methods on the same nodes held out of the given graphs (AUC, MRR, hits@10). A link job reports `link_eval` and `val_link_eval` too (in the run meta and the model row `params`).

## [0.249.0] - 2026-11-26

### Added

- **`GET /v1/gb/training/jobs/{id}/meta`**: the configuration and results of a training run (the row of `gb_training_job_runs_meta`: hyperparameters, the split of the data, the final validation loss, and the model-specific `meta` told by `meta_schema`). `404` for an unknown run, a run of another user, and a run made before the meta existed. Go: `training.GetJobRunMeta`, `api/training.GetJobMetaOf`.

## [0.248.0] - 2026-11-26

A table for the configuration and results of each training run.

### Added

- **`gb_training_job_runs_meta`**: one row per training run (deleted with it), made when the run starts and completed when it ends. It holds what the run was configured with and what it measured, apart from the job itself (`gb_training_job_runs`): typed columns for what every model has (epochs, learning rate, batch size, seed, the dataset digest, the sizes of the training and validation sets, the validation fraction and split seed, the final validation loss), and a JSON `meta` for what only one kind of model has, told apart by `meta_schema` (`gcnii.v1`: hidden size, depth, the dataset options, the classes and the graphs per class in each set, accuracy, validation accuracy and the loss of every epoch; `lora.v1`: model size and dataset file). Both the SQLite and Postgres backends have it; databases get the table when they are opened. Runs made before have no row. Go: `trainingdb.UpsertTrainingJobRunMeta` and `GetTrainingJobRunMeta`; the GCNII* and LoRA backends fill it. There is no API for it yet.

## [0.247.0] - 2026-11-26

GCNII* trainings go through the one training pipeline of the LoRA jobs: the same endpoints, run records, monitor, events and feed. **Breaking** for clients of the old GCNII* training routes and for programs that embed gligabao and use `training.StartJob`, `StopJob`, `NewMonitor` or `api/model`.

### Added

- **Training backends** (`internal/training`, `Backend`, `Backends`): where a kind of job runs. `MLSidecarBackend` is the LoRA fine-tuning on the ML sidecar (as before), `internal/training/gcnii` is the GCNII* classifier on sargo. The monitor, `StartJob`, `StopJob`, the run rows and the SSE feed are one for both; a GCNII* job's events (`provider_type` `sargo`: a `status` running, one `progress` per finished epoch with its loss, and the end as `completed` with the scores in its `data`, `failed` or `cancelled`) arrive on `GET /v1/gb/training/events` and the hooks like the LoRA ones.
- **`POST /v1/gb/training/jobs` takes `model_type`** (`lora`, the default, or `gcnii`) and the fields of that type: for `gcnii` the dataset options and training settings of the old `gcnii/train/dataset`, or labelled `graphs` (and `validation`) like the old `gcnii/train`. `GET /v1/gb/training/jobs` takes `model_type` to list one type; every run has `model_type`. `POST /v1/gb/training/jobs/{id}/stop` stops a GCNII* job too. A backend that is not on answers `503` (`training.KindUnavailable`).
- **Cancel in sargo:** `POST /v1/gcnii/train/cancel` (`{"user_id"}`, `202`; `409` if the user is not training) stops a training at its next batch; the job ends `cancelled`, the user's previous model is kept. A running job also reports `epoch` and `epoch_loss`. Client: `sargo.Client.GCNIICancel`.
- `gb_training_job_runs` has the columns `model_type` (default `lora`) and `info` (what the backend needs to follow the job); added to existing databases.

### Removed

- The GCNII* training routes `POST` and `GET /v1/gb/training/gcnii/train`, `POST /v1/gb/training/gcnii/train/dataset` and `GET /v1/gb/training/gcnii/train/dataset/runs` (no aliases). Start with `POST /v1/gb/training/jobs`, follow with `GET /v1/gb/training/jobs?model_type=gcnii` and the events feed. `/gcnii/infer` and `/gcnii/embed` stay. The history of the trainings on datasets is still written (its run id is in the model's `params`), it is not listed by an endpoint any more.
- `api/model`: `Train`, `TrainStatus`, `TrainDataset`, `TrainDatasetRuns` and the `Recorder`; their work is the GCNII* backend (`internal/training/gcnii`).

### Changed

- `training.StartJob`, `StopJob` and `NewMonitor` take the `Backends` instead of the ML sidecar and the dataset store; `api/training.StartJobOf`, `StopJobOf` and `ListJobsOf` take them too. `model.Register` takes a `Syncer` instead of the database and the classifying hook.

## [0.246.0] - 2026-11-25

Provider events and training events are one thing: the training events. **Breaking** for programs that embed gligabao and use `Hooks.ProviderEvents`.

### Changed

- **One event type for the training jobs: `TrainingEvent`** (`monitoring.TrainingEvent`, also `gligabao.TrainingEvent`). The events of the ML sidecar's log (`status`, `progress`, `log`, `system`) and the events gligabao makes itself (`started`, `stop_requested`, `model_recorded`, `stream_error`; they were provider events) have the same struct, completed with the job (`run_id`, `job_id`, and `user_id` for the hooks) and `provider_type` (`modal`: the compute provider the event is about). `ml_sidecar.TrainingEvent` is now an alias of it, and `FeedEvent` is gone.
- **`GET /v1/gb/training/events` carries all of them.** The events of gligabao itself are on the feed too, as `event: started|stop_requested|model_recorded|stream_error`. They are live only: `seq` is `-1` (`monitoring.NoSeq`), they have no `id:` (a reconnect resumes after the last stored event) and they are not stored or replayed. `model_recorded` is passed on before the `completed` status event of the job. A client that listens to the event names it knows ignores the new ones.
- **`Hooks.ProviderEvents` is now `Hooks.TrainingEvents`** (`func(rt, <-chan TrainingEvent)`; `monitoring.TrainingEventsHook`, depth `TrainingEventsBuffer`; `monitoring.EmitTrainingEvent`). The channel gets every training event, the same ones the feed carries, not only what the provider does: a hook that wants only the provider's keeps those with a `ProviderType`.
- `training.StopJob` and `api/training.StopJobOf` take the `Monitor`, which passes the `stop_requested` event on to the feed.

### Removed

- `monitoring.ProviderEvent`, `ProviderEventsHook`, `EmitProviderEvent`, `ProviderEventsBuffer`, the `Kind*` constants (`kind` is gone: it follows from `Type`) and the `Data` map of an event: its fields are fields of `TrainingEvent` now (`status`, `step`, `loss`, `error`, `model_id`, ...). `provider_job_id`, `dataset` and `model_size` are not on the event any more (the run has them: `run_id`).

## [0.245.0] - 2026-11-25

System events of the Modal training jobs as provider events.

### Added

- **System events** (`kind` `system`, `monitoring.KindSystem`) in `Hooks.ProviderEvents`: what happens around a training job, not in it. The training container reports them (`ml_sidecar/ai_train/ai_train_core/system_events.py`) and the server emits each as `training_job.<name>`: `container.started` (cold or warm start, container id, region, cloud, Python), `image.ready` (the cached image id), `gpu.info`, `libraries.importing` / `.imported`, `dataset.loading` / `.loaded`, `model.loading` / `.loaded`, `lora.adding` / `.added`, `trainer.building` / `.ready`, `training.started`, `adapters.saving` / `.saved` and `job.stop_observed`; stages carry their `seconds`. They are stored with the job's other events (event type `system`).

## [0.244.0] - 2026-11-24

Every hook gets the `Runtime`, and there is a startup hook. **Breaking** for programs that embed gligabao.

### Added

- **`gligabao.Runtime`** (package `gbruntime`): the clients gligabao assembles when the server starts, handed to the hooks so they reuse them. For now: `Relational` (`*sql.DB`, the database of the `gb_*` tables) and `DBBackend` (`sqlite` or `postgres`).
- **`Hooks.OnStart`** (`func(ctx, rt) error`): called once by `Serve` and `Mount`, after everything is set up and before the server accepts requests (before it listens). An error or a panic aborts the start.

### Changed

- **Breaking: every hook takes `rt *gligabao.Runtime` right after `ctx`**: `Hooks.SystemEvent`, `Hooks.ProviderEvents` (`func(rt, events)`), `Authenticator`, `GraphEmbedder`, `ClassifyingTrainingHook`, `TimeseriesProvider.Fetch`, `TrainedModelInferenceHook.Infer`, `TrainedModelDeployer.Deploy` and `GeoResolver.Resolve`. `TimeseriesProvider`, `TrainedModelDeployer`, `TrainedModelInferenceHook` and `GeoResolver` are now types of gligabao itself (not aliases of internal ones) with the same fields. The admin extension `Handler` (a plain `http.Handler`) does not get it.
- **`ProviderEvent.UserID`**: the user an event belongs to (the owner of the training job) is a field of the event, for its provenance, set on every event of a job (it was `Data["user_id"]`, which is gone).
- `Hooks.ProviderEvents` is called at startup, after the `OnStart` hooks (it was called when the hooks were installed); events emitted before wait in the channel.

## [0.243.0] - 2026-11-24

Provider events: the embedding program can receive what the compute provider (Modal) does for the training jobs.

### Added

- **`Hooks.ProviderEvents`** (`monitoring.Hooks`): a callback that is called once when `Serve` starts, with a channel (`<-chan ProviderEvent`, depth 1000) that the provider events arrive on, so the program reads them asynchronously, whenever it likes. Each callback has its own channel; the channel is closed when `Serve` returns. An event that finds the channel full is dropped (with a warning), so a slow consumer never slows the server.
- **`ProviderEvent`** (`provider_type`, `type`, `kind`, `time`, `data`): every event says which provider it belongs to (`provider_type` is `modal` for now; other providers will emit their own). Emitted for training jobs: `training_job.started`, `.status` (running, training, completed, failed, cancelled), `.progress` (step, loss, learning rate, epoch), `.log`, `.model_recorded`, `.stop_requested` and `.stream_error`; `kind` is `lifecycle`, `progress` or `log`.

## [0.242.0] - 2026-11-23

The ML sidecar is packaged in the server's container image, and its log is forwarded.

### Added

- **`ml_sidecar_forward_logs`** (default `true`): the stdout and stderr of the ML sidecar the server started are forwarded to the server's own stdout and stderr. Temporary; `false` drops them.

### Changed

- **The `Dockerfile` contains the ML sidecar** (Python, a venv with its requirements at `/app/ml_sidecar/.venv`, its code, and the research agent for Modal at `/app/ml_sidecar/`), so the server starts it inside the same container. `docker-compose.yml` runs only the server (pass `MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET`).

### Removed

- `Dockerfile.ml_sidecar` and `run_build_ml_sidecar.sh`: there is no dedicated ML sidecar image for now.

## [0.241.0] - 2026-11-23

The Python sidecar is now called the **ML sidecar**, and the server starts it in training mode.

### Added

- **The server starts the ML sidecar** when `training = true`, nothing answers at `ml_sidecar_url` and that URL is local: it runs `ml_sidecar/main_ml_sidecar.py` as a child process, waits for its health check and stops it with the server. A URL on another machine is never started. New settings `ml_sidecar_autostart` (default `true`) and `ml_sidecar_dir` / `ML_SIDECAR_DIR` (default: `ml_sidecar` next to the binary, in the working directory, or `../gligabao/ml_sidecar`). The training preflight message now says so.

### Changed

- **Breaking: everything named `sidecar` is now `ml_sidecar`** (the code sandbox's own Monty child process keeps the name sidecar). Directory `sidecar/` -> `ml_sidecar/` (`main_ml_sidecar.py`, `ml_sidecar_config.py`, `requirements_ml_sidecar.txt`); `Dockerfile.sidecar` -> `Dockerfile.ml_sidecar`; `run_build_sidecar.sh` / `run_server_sidecar_local.sh` -> `run_build_ml_sidecar.sh` / `run_server_ml_sidecar_local.sh`; Go package `internal/sys/sidecar` -> `internal/sys/ml_sidecar`; the config key `sidecar_url` -> `ml_sidecar_url`; every environment variable `SIDECAR_*` -> `ML_SIDECAR_*` (`ML_SIDECAR_URL`, `_HOST`, `_PORT`, `_BACKEND`, `_APP_NAME`, `_MODAL_WEB_URL`, `_GPU`, `_AGENT_*`, ...); the admin routes `/v1/gb/admin/api/sidecar/...` -> `/v1/gb/admin/api/ml_sidecar/...` and the status fields `sidecar_up` / `sidecar_active` of `GET /v1/gb/status` and the admin status -> `ml_sidecar_up` / `ml_sidecar_active`; the `-sidecar` flag of the training evals runner -> `-ml-sidecar`; the Docker image `gligabao-sidecar` and the compose service -> `gligabao-ml-sidecar` / `ml-sidecar`; `docs/training/sidecar.md` -> `docs/training/ml_sidecar.md`. The old names are not read any more: rename them in deployments (Nomad packs, compose files, scripts).

## [0.240.0] - 2026-11-26

Training mode refuses to start without the credentials training needs.

### Changed

- With `training = true` (or `serve --training`), startup now checks that everything training needs is accessible, and halts with one error that lists every problem: the Anthropic API key (judge of the training evals and audits), the sidecar (reachable, and every backend configured and healthy, which proves the provider credentials such as the Modal tokens work), and the AWS credentials for each configured S3 bucket (training datasets, evals). Before, a missing piece only made the training endpoints answer 503. Without training mode nothing changes.

## [0.239.0] - 2026-11-25

A dataset can be summarized with one call.

### Added

- **`GET /v1/gb/datasets/{name}/stats`**: the graph counts (entities, edges, current and expired edges, entity types, relations) and the artifact counts (total, roots, chunks, summaries, per kind) of a dataset, with the maximum and average depth of its artifact hierarchy. Backed by `graph.DatasetStats` (SQLite and Postgres) and `memory.DatasetStats`.

## [0.238.0] - 2026-11-24

The training datasets of the LLM/LoRA fine-tuning can be kept in S3, a second choice next to the directories.

### Added

- **Training datasets in S3.** New settings `training_datasets_s3_bucket`, `training_datasets_s3_region`, `training_datasets_s3_prefix` (default `training_datasets`) and `training_datasets_s3_endpoint` (env `TRAINING_DATASETS_S3_BUCKET`, `_REGION`, `_PREFIX`, `_ENDPOINT`). With a bucket (normally the meta bucket) the datasets are the objects `<prefix>/<name>/dataset.toml` and `<prefix>/<name>/<file>`; listing, preview, upload (`POST /v1/gb/training/datasets`), starting a job and the training audits work the same as with the directories. Without a bucket nothing changes (the directories `datasets_training_dirs`, default). It is one or the other, with no mix and no fallback; a bucket the server cannot open stops it at start. The GCNII\* models are not affected.
- `userfiles.NewS3Client` and `userfiles.IsS3Missing` (the S3 client and the "no such key" check, shared with the new store).

### Changed

- Inside: the datasets go through a `training.DatasetStore` (`DirStore` for the directories, `S3Store` for S3) instead of a list of directories: `ListDatasets`, `FindDataset`, `LoadTrainingDataset`, `SaveDataset`, `PreviewDataset`, `StartJob`, `training_audits.NewManager` and `LoadDataset`, and the handlers `StartJobOf`, `ListDatasetsOf`, `UploadDatasetOf`, `PreviewDatasetOf` take one (`DirStore{dirs...}` is the old behaviour). `training.Dirs` has `DatasetsS3` and `DatasetStore`.
- The audit error for a missing dataset says "not in the training datasets" (it said "... directory").

## [0.237.0] - 2026-11-23

Training is per user: jobs, models, evals, audits and the progress feed belong to the user of the request.

### Changed

- **Breaking: every `/v1/gb/training/...` route except the datasets works on the data of the user of the request.** A training job, a trained model (LoRA too), a deployment, an inference, an eval, an experiment and an audit of another user is as unknown as one that does not exist (`404`). `GET /training/jobs` and `GET /training/models` list the user's own. The training datasets stay shared files on disk (they move to S3 later). User `system` (the reserved owner of the evals of the command line) is refused by the eval routes.
- **The progress feed knows the user:** `GET /training/events` only carries the events of the user's jobs; with `run_id` of another user's job it is a `404`. The monitor's subscriptions take a user.
- **Trained models of the LoRA type get the user of the job** that made them (`gb_trained_models.user_id`, which was `''` for them).
- **Evals and audits are tracked by user:** an eval of a trained model is recorded under the user who started it (its eval definition, run, cases and experiments are that user's; before, the owner was always `system`), and audit runs have a `user_id`.

### Added

- Schema: `gb_training_job_runs.user_id` and `gb_training_audit_runs.user_id` (with an index on the first). Existing SQLite and PostgreSQL databases get the columns when the server starts; nothing is filled in, so rows made before belong to no user and are not visible through the API.
- `ListUserTrainedModels` with an empty type lists every type of the user; `ListUserTrainingJobRuns`.

## [0.236.0] - 2026-11-23

One set of training and model endpoints: the GCNII* routes are part of `/v1/gb/training/`, and every training route needs a user.

### Changed

- **Breaking: the GCNII\* routes moved from `/v1/gb/model/...` into the training endpoints**, which are on with `training = true` (`serve --training`) and no longer depend on the `training` flag being off. `POST|GET /v1/gb/model/train` is `/v1/gb/training/gcnii/train`, `/model/train/dataset` is `/training/gcnii/train/dataset`, `/model/train/dataset/runs` is `/training/gcnii/train/dataset/runs`, `/model/infer` is `/training/gcnii/infer` and `/model/embed` is `/training/gcnii/embed`. The old `/v1/gb/model/` paths are gone. The `model_type` in a body (and in the query of the status) is optional now (the path says it); if sent it must be `gcnii`.
- **The trained models of every type are one list:** `GET /v1/gb/training/models` lists LoRA and GCNII\* models, `?model_type=lora|gcnii` narrows it (it replaces `GET /v1/gb/model/models`). Only the GCNII\* models of the user of the request are listed.
- **Breaking: every `/v1/gb/training/...` route is authenticated like the other routes of users**: an API key (`Authorization: Bearer`) with the `Auth` hook, or the `gb-user-id` header without it (`400` without). Before they had no check of their own. They are registered on their own mux behind `httputil.Authenticate`, so a route added to `registerTraining` is covered automatically.
- Parts of the training endpoints that need an optional backend are mounted by a function that mounts nothing without it (`model.Register` for sargo): with training mode on and sargo off the rest of the training endpoints are there and the GCNII\* routes are not. The pattern is written down in `registerTraining`.
- Admin UI: the calls to the training endpoints send the fixed user `admin` (`gb-user-id`), which is enough for gligabao run on a local machine. The live event streams use a fetch based reader (`admin_ui/src/training_api.ts`) because the browser's `EventSource` cannot send a header. The admin UI does not work with an `Auth` hook yet.

## [0.235.0] - 2026-11-23

The weights of the GCNII* models are kept in S3 and tracked in `gb_trained_models`, the table of the LoRA models.

### Added

- Every finished GCNII* training (`POST /v1/gb/model/train` and `/train/dataset`) now copies its model (`model.weights`, `classes.json`) into a weights store and records it as a row of `gb_trained_models` with `model_type = "gcnii"`, the `user_id`, `storage`, the files with their sha256, the dataset, graphs, epochs, loss and scores. The weights are objects of the meta bucket under their own subdirectory per model type, `model_weights/<model_type>/<user>/<job id>/` (for example `model_weights/gcnii/<user>/<job id>/model.weights`), never overwritten. New settings `model_weights_s3_bucket`, `model_weights_s3_region`, `model_weights_s3_prefix` (default `model_weights`), `model_weights_s3_endpoint` (also `MODEL_WEIGHTS_S3_*`) and `model_weights_local_dir` (without a bucket the same layout is written in a local directory, default `model_weights`).
- Works with several gligabao instances behind a load balancer: the new table `gb_model_train_jobs` has one row per GCNII* training, claimed before sargo is asked, beaten by the instance that runs it, and ended when its weights are stored and recorded. A unique index allows one running training per user in the whole cluster (a second `POST` is `409` on any instance), `GET /v1/gb/model/train` shows the job from the table so every instance answers the same, and a job whose instance stopped beating for 90 seconds becomes `lost` (shown as `failed`) so the user can train again.
- Before a status, `/infer` or `/embed`, an instance makes the model in its sargo directory the latest recorded one of the user (a `model_id` marker file says which row it holds): a model that another instance trained, or a directory lost with its machine, is written back from the store (checked against the recorded sha256) instead of answering with an old model or `404`.
- Sargo reloads a user's weights file when it changes on disk (its modification time is checked on each use), so a model written by the sync above is used at once.
- `GET /v1/gb/model/models?model_type=gcnii` lists the trained models of the user.
- `gb_trained_models` has the new columns `model_type` (`lora` or `gcnii`), `user_id` and `storage` (`modal_volume`, `s3` or `local`). An existing database gets them at start; its rows are `lora` / `""` / `modal_volume`.

### Changed

- Inference, evals, audits and deployment of a trained model through the sidecar answer `409` for a model that is not a LoRA model (a `gcnii` row has no weights on the sidecar).

## [0.234.0] - 2026-11-24

Better training sets for `POST /v1/gb/model/train/dataset` (ideas taken from the `gligabao_int` graph training hook), and a history of the trainings.

### Added

- New request fields of `POST /v1/gb/model/train/dataset`: `top_classes` (keep the N most given classes, at most 1000) with `other_class` (train the graphs of the other classes as `other` instead of leaving them out), `min_edges` and `class_pick` (`majority`, the default, or `latest`: the first class of the most recent model run of the graph).
- History of the trainings on datasets: each one is saved in `<sargo_gcnii_dir>/_history/<user>/<dataset>/<run id>/` (`run.json` with the options, the settings, the classes, the graphs per class of each set and the artifacts of each set; `classes.json`). The answer has the `run` ID, and `GET /v1/gb/model/train/dataset/runs?dataset=` lists the runs of the user, newest first. The weights stay in sargo, one model per user.

### Changed

- The training set now needs graphs of at least 2 classes (`422` otherwise, with the counts found) and, by default, graphs with at least one edge (`min_edges`, default 1; graphs without an edge are left out).
- A fact whose source or target is not among the entities of the artifact graph now adds that endpoint as a node (named after it) instead of being dropped. Self loops and repeated facts are still dropped.

## [0.233.0] - 2026-11-24

Train the GCNII* model of a user on a dataset, from the classes an LLM gave to its graphs.

### Added

- `POST /v1/gb/model/train/dataset` (with `sargo = true`): body `{"model_type": "gcnii", "dataset"?, "classes"?, "min_graphs_per_class"?, "validation_fraction"?, "split_seed"?, "epochs"?, "lr"?, "batch"?, "hidden"?, "depth"?, "seed"?}`. It reads the graphs of the dataset and the classes the `classify_graph` stage gave them (from `gb_artifact_classes`), picks one class per graph (the one given most often; or what the classifying training hook returns, if set), partitions the graphs per class into a training and a validation set (default `validation_fraction` 0, deterministic for `split_seed`) and starts the training in sargo. Answers `202` with the job and the sizes of both sets; `404` no dataset, `422` no classified graph. New package `internal/modeltrain`.
- sargo: `POST /v1/gcnii/train` takes an optional `validation` list of graphs (each with a `class`) that the model is not trained on; the finished job has `val_accuracy` and `val_loss`, and `validation_graphs` while running. `POST /v1/gb/model/train` accepts `validation` too. The classes are those of both sets together.

## [0.232.0] - 2026-11-23

Per-user GCNII* training and inference, run by sargo and driven by gligabao over HTTP.

### Added
- sargo: `POST /v1/gcnii/train` starts the training of the GCNII* model of a `user_id` on the graphs in the request, in the background (`202`; `409` if that user is already training), and `POST /v1/gcnii/train/status` reports it (`running`, `done` with accuracy and loss, `failed`). `POST /v1/gcnii/infer` and `/v1/gcnii/embed` take an optional `user_id` to use that user's model. The models are saved per user in `[gcnii] models_dir` (also set by `$SARGO_GCNII_MODELS_DIR`); without it the per-user endpoints answer `503`.
- gligabao: the model routes `POST /v1/gb/model/train`, `GET /v1/gb/model/train?model_type=...`, `POST /v1/gb/model/infer` and `POST /v1/gb/model/embed` (with `sargo = true`); the type of model is the `model_type` argument, `"gcnii"` for now, which act as the user of the request and pass the user ID on to sargo. New config `sargo_gcnii_dir` (default `gcnii_models` in the working directory). See `docs/gcnii.md`.
- `internal/sargo`: the client methods `GCNIITrain`, `GCNIITrainStatus`, `GCNIIInfer` and `GCNIIEmbed`.

### Changed
- The sargo client accepts any 2xx reply (a started training answers `202`). sargo is still started once, at startup, and then only talked to over HTTP.

## [0.231.3] - 2026-11-22

`./run_pypi.sh` has a default release.

### Changed
- With no build or upload flag, `./run_pypi.sh` (`ops/pypi.py`) builds the client and the Linux amd64 server (with sargo) and uploads them, after the usual confirmation (`--yes` skips it, `--test` uploads to TestPyPI). Any build or upload flag turns the default off.

## [0.231.2] - 2026-11-22

The PyPI packaging moved into `ops/pypi.py`, and the Linux server wheels now include sargo.

### Added
- `ops/pypi.py`: the whole pipeline of `run_pypi.sh` (tests, staging, wheels, `twine check`, upload) as portable Python that runs on Linux, macOS and Windows, with one function per platform for the server wheels (`build_server_linux`, `build_server_macos`, `build_server_windows`). New flags: `--build_server_host` (the wheels of the platform it runs on), `--sargo` and `--no-sargo`.
- The Linux server wheels embed sargo (a static musl build, for the architecture of the build machine); the macOS and Windows wheels hold only the Go server unless `--sargo` is given on that OS. A request this machine cannot build (e.g. sargo for linux/arm64 on amd64) fails before anything is built.

### Changed
- `run_pypi.sh` is a wrapper that calls `ops/pypi.py` with the same flags.
- `clients/py_server/hatch_build.py` is now `ops/pypi_wheel_platform_tag_hook.py` (copied into each staging directory).

## [0.231.1] - 2026-11-22

The build logic moved into one Python program, `ops/build.py`, with a pipeline for each of Linux, macOS and Windows.

### Added
- `ops/build.py` (Python standard library only): the admin UI (npm), sargo (cargo) and the Go binaries (`go build`) are built from there. It has `build_linux`, `build_macos` and `build_windows` pipelines, picked with `--os`/`--arch` (default `GOOS`/`GOARCH`, then this machine). Go binaries cross-compile to any of the 3 OSes (`.exe` on Windows); sargo is built on its own OS (Linux: static musl, macOS: `<arch>-apple-darwin`, Windows: MSVC with a static C runtime) and embedded with `--sargo`. Run `python3 ops/build.py --help`. It is meant to run natively on each platform (a Windows user builds the Windows package with `python ops/build.py all --sargo`, no bash needed); `AGENTS.md` records this as a requirement, and `docs/build.md` documents the program with a section per platform.

### Changed
- `run_build.sh`, `run_build_rust.sh` and `run_pypi.sh` (admin UI and server binary steps) are thin wrappers that call `ops/build.py`; their flags and outputs are unchanged.
- The embedded sargo is extracted as `sargo.exe` on Windows.

## [0.231.0] - 2026-11-22

`gligabao serve` can start the embedded sargo server.

### Added
- Config keys `sargo` (default `false`) and `sargo_config` (a sargo config file used instead of the embedded default; relative to the config file), and the flag `serve --sargo`. With it on, `serve` (and `gligabao.Mount`) starts the sargo that is embedded in the binary as a child process, gives it the Anthropic and OpenAI keys of the config, and stops it when the server stops. The server does not start if the binary was built without sargo (`./run_build.sh --sargo`) or sargo fails to start.

## [0.230.0] - 2026-11-22

The sargo binary can be packaged into the gligabao binary and run from it as a server, with its default config embedded too.

### Added
- `./run_build.sh --sargo` (or `BUILD_SARGO=true`) builds sargo as a static binary and embeds it, and the default `rust/sargo/config.toml`, into `build/gligabao`. `./run_build_rust.sh --embed` is the step that builds it and copies it to `rust/sargo/bin/sargo`. Without the flag nothing changes: the binary has no sargo (the default config is always embedded).
- `gligabao sargo serve` runs the embedded sargo server in the foreground; `--sargo-config FILE` (env `SARGO_CONFIG`) uses a config file of the user instead of the embedded default. `gligabao sargo config` prints the embedded default config.
- Go: `sargo.StartServer` (`internal/sargo/server.go`) extracts the embedded binary and config to a temporary directory, runs sargo as a child process, waits until `/health` answers and returns a `Server` with a ready `Client`; `Stop` (or the end of the context) kills it and removes the files.

## [0.229.0] - 2026-11-22

GCNII* in sargo gets the gradient probes, the gradient statistics and the graph embeddings of the deepblue engine.

### Added
- `sargo gcnii train --grad-stats K` prints `@gradnames` and one `@grad` line per K steps (gradient histogram and mean norm of every parameter tensor and of the probes `in.dH0` / `Lxx.dH0`), and `--grad-map K` prints `@gradmapshapes` and `@gradmap` lines (mean |gradient| of every element, plus the `dH0.map`). Same line formats as deepblue. Off by default; then nothing extra is computed.
- `sargo gcnii embed DIR|GRAPH.json --load W --out FILE [--normalize]` writes the graph embeddings (the pooled vector before the head, `hidden` floats) as JSON lines, and `sargo gcnii train --export-embeddings FILE [--normalize]` exports those of the training data after saving the weights.
- `POST /v1/gcnii/embed` (`{"graph": {...}, "normalize": bool?}` -> `{"embedding", "dim"}`), served with the same `[gcnii] weights` model as `/v1/gcnii/infer`.

## [0.228.0] - 2026-11-22

The sargo Rust binary has the GCNII* graph classifier, ported from the deepblue engine of baby_thinker, for both inference and training.

### Added
- `sargo gcnii train DIR --save FILE` trains a GCNII* model (CPU, mini-batch SGD) on a dataset of graph documents (`.json` / `.jsonl`, each with a `class`), `sargo gcnii eval DIR --load FILE` reports accuracy and loss, and `sargo gcnii infer GRAPH.json --load FILE` prints the class and probabilities as JSON. Flags: `--epochs`, `--lr`, `--batch`, `--seed`, `--hidden`, `--depth`, `--num-classes`, `--classes`.
- `POST /v1/gcnii/infer` in the sargo server (body `{"graph": {...}, "classes": [...]}`), enabled by the new `[gcnii]` config section (`weights` file, optional `classes` names). sargo can now start with only the GCNII* model and no model provider key.
- The weights file is the same format as the `gcnii_star` files of deepblue, so weights trained there load here and the other way round.

## [0.227.0] - 2026-11-22

Eval results can be bookmarked, at any level of the evals data model, to review them later.

### Added
- Table `gb_eval_bookmarks` (SQLite and PostgreSQL): a user's bookmark of an experiment run, an eval run, a case, a case run or a fact (an edge of a case run's graph, with a snapshot of its source, relation and target). It has a `kind`, the ids of the object and of the levels above it (so a fact knows its case run, eval run and case), an optional note, and is unique per user and object. Deleting a run or case deletes its bookmarks.
- `POST /v1/gb/evals/bookmarks` (`{kind, target_id, edge_id?, fact?, note?}`; bookmarking an object again updates its note), `GET /v1/gb/evals/bookmarks` (the user's bookmarks, newest first, with the case, eval and experiment names, verdict and run params) and `DELETE /v1/gb/evals/bookmarks/{id}`.

## [0.226.0] - 2026-11-22

The knowledge evals no longer simulate HTTP: they call the remember and query pipeline through the same typed functions the HTTP handlers use.

### Changed
- `internal/api/remember` has `Remember(ctx, mgr, d, userID, Request, opts)` and `internal/api/query` has `Run(ctx, d, llm, userID, Request, opts)`: they validate a request (the same `Request` struct the JSON body decodes into), assemble the options of the call, run it and record the monitoring events. `POST /v1/gb/remember` and `POST /v1/gb/query` are now a decoding of the body, a call of these and a mapping of their errors (`*InvalidError` is a 400, `*UnavailableError` and `ErrNotQueued` a 503, ...); their responses are unchanged. The `reasoning` of a query request is a `query.Reasoning`, which reads from JSON as a level or as an object per stage, as before.
- The knowledge eval executor (CLI, run manager, rerun) calls `remember.Remember` and `query.Run` directly, with the options of the API (`api.RememberOptions`, `api.QueryOptions`) plus `memory_core.WithEval()` and the trajectory store of the case. There is no private mux, no `httptest`, no JSON round trip and no `gb-user-id` header any more. A case's error is now the error of the pipeline (`remember #1: <cause>`), not `status 502: ...`; the query of an eval now also records its tracked errors in `gb_errors`, as the API does.
- `memory_core.WithEval()` passed to `remember.Handler` or `query.Handler` now has the effects the eval handlers had: the trajectory in the response, `classify_graph` off by default, the cause in a 502.
- `knowledge/caller.go` is `knowledge/calls.go`; the chunk reported by a remember call is a `memory_remember.ChunkResult`.

### Removed
- `api.RegisterEval`, `api.WithTrajectoryStore`, `remember.EvalHandler`, `query.EvalHandler`, `knowledge.Caller` and `knowledge.MuxCaller` (the private eval mux and its routes `POST /v1/gb/eval/remember` and `POST /v1/gb/eval/query`, which were never mounted on the server).

## [0.225.2] - 2026-11-22

### Changed
- Refactor: `runner.Runner.SyncEval` is now `UpsertEvalDef` (it creates the eval def or brings the stored one up to date; it does not reconcile both ways), and `runner/sync.go` is `runner/upsert.go`. Likewise in `usereval`: `Env.Sync` is `Env.Upsert`, `SyncFunc` is `UpsertFunc` and `ErrSync` is `ErrUpsert`. No behaviour change; the errors of `UpsertEvalDef` now start with "upsert eval def".

## [0.225.1] - 2026-11-22

Step 9 of the per-user evals refactor (`gloflow_emergence/docs/evals/eval-refactor.md`): the docs.

### Added
- `docs/evals/user-evals.md`: the user evals (files in the meta bucket, validation, the `/v1/gb/evals` API, runs, limits, heartbeat and recovery, eval datasets and retention, owners in the database, the admin API).

### Changed
- `docs/evals/knowledge.md`, `docs/evals/experiments.md`, `docs/hooks.md`, `docs/images.md`, `docs/remember/remember-manager.md`, `README.md`: no longer describe the removed eval mode (`serve --eval`, `eval = true`, `--eval-db`, the public `/v1/gb/eval/remember` and `/v1/gb/eval/query`); they describe the private eval mux, the owner of the runs, the eval datasets (`r<eval run id>-<case>`), the admin Evals block on the main database and the rerun on the server's own database.
- The roadmap row of the eval refactor is Done.

## [0.225.0] - 2026-11-21

Step 6 of the per-user evals refactor (`gloflow_emergence/docs/evals/eval-refactor.md`): the configuration and the CLI. The evals are always on, and the switches for them are gone.

### Added
- The `evals_*` settings of `gligabao.toml` (and `EVALS_S3_BUCKET`, `EVALS_S3_REGION`, `EVALS_S3_PREFIX`, `EVALS_S3_ENDPOINT`): the meta bucket of the eval files (`evals_s3_bucket`, with the prefix `evals` and one directory per user); without a bucket the files are in the local directory `evals_local_dir` (default: `evals_user` next to the database). Also `evals_trajectory_dir` (the trajectories of the eval runs, default: `atif` next to the database), the limits of an eval (`evals_max_cases`, `evals_max_file_bytes`, `evals_max_text_bytes`), the runs in progress (`evals_max_runs_per_user`, `evals_max_runs`), the cost caps (`evals_max_run_cost_usd`, `evals_max_user_cost_usd_per_day`), the retention of the eval datasets (`evals_dataset_retention_days`) and the heartbeat of a run (`evals_heartbeat_interval`, `evals_heartbeat_stale`, durations such as `"15s"`). Values that are not positive, or a stale time that is not longer than the heartbeat, stop the server at startup. The template `build/gligabao.toml` documents them.
- The eval files and the trajectories of the eval runs are read from and written to the configured places: before, the meta bucket was never used and the files always went to the local directory.

### Changed
- **Breaking:** the evals are always on: `/v1/gb/evals` is served by every server (the user routes, under the same `gb-user-id` / API key rule as the others).
- The knowledge eval runner (`./run_evals.sh`, `internal/evals/knowledge/cmd`) only needs `-user` (required) and any SQLite file as `-db`: the server does not read that file.

### Removed
- **Breaking:** the `eval` setting (`gligabao.toml`, `config.Config.EvalModeEnable`, `server.Options.EvalModeEnable`, `gligabao.ServeOptions`), `serve --eval`, `serve --eval-db`, `ServeOptions.EvalDBPath` and `server.Options.EvalDBPath` (ignored since 0.224.0). A config file that still has `eval` or `eval_db` fails to load with a message that says the setting was removed.
- The public routes `POST /v1/gb/eval/remember` and `POST /v1/gb/eval/query` (they were registered by `eval = true`). The knowledge eval runner calls the same handlers in-process, through its own private mux, as before.
- `run_server_local.sh` no longer passes `--eval-db`.

## [0.224.0] - 2026-11-22

Step 5 of the per-user evals refactor (`gloflow_emergence/docs/evals/eval-refactor.md`): the API. The evals are mounted in the server (the
run manager is plugged in through a hook); the config settings and the removal of the old flags come with step 6.

### Added
- The user routes of the evals, under the same `gb-user-id`/API key rule as the other user routes (package `internal/api/evals`): `GET /v1/gb/evals`, `PUT|GET|DELETE /v1/gb/evals/{name}`, `PUT|DELETE /v1/gb/evals/{name}/files/{path...}`, `POST|GET /v1/gb/evals/{name}/runs`, `GET /v1/gb/evals/{name}/history?case=`, `GET|DELETE /v1/gb/evals/runs/{id}`, `POST /v1/gb/evals/runs/{id}/cancel`, `GET /v1/gb/evals/case_runs/{id}` with `/graph`, `/temporal`, `/debug`, `/commentary`, `/rerun`, and `GET /v1/gb/evals/trajectories/{id}`. Every object is read as the user of the request: an unknown id or one of another user is `404`; `409` for deleting an eval or a run that is going, `429` over the limits of runs or of the cost of the day, `410` for the graph of a run whose eval datasets were deleted (retention). A commentary counts in the cost cap of the day (`SumCostSince`).
- `api.WithEvals`, `server.Options.EvalManager` (injected hook, like the old rerunner, because the run manager imports packages the server imports) and `server.EvalEnv`; the root package plugs in `runmanager` (`evals_manager.go`). The files of the users are in `userfiles.Default` or, without it, in an `evals_user` directory next to the database.
- `evals/db`: `DeleteEvalRun`, `AdminOwnerOf` and `AdminTrajectoryOwner` (the admin API looks the owner of an object up, then reads it as that owner).
- The admin API lists the evals of all users with an optional `?user_id=` filter and a `user_id` in each row; the admin UI has a user filter.

### Changed
- **Breaking:** the admin evals API (`/v1/gb/admin/api/evals/**`) reads the main database and is about evals, not experiments: `GET /evals` (evals of all users), `GET /evals/defs/{id}` (an eval with its cases and runs), `GET /evals/defs/{id}/history?case=`, `GET /evals/runs/{id}` (the run's case runs are `cases`), `.../runs/{id}/web-searches`, `.../case_runs/{id}/{graph,temporal,debug,commentary,rerun}`, `.../trajectories/{id}`. The handlers and views moved to `internal/api/evals` (the admin ones are thin wrappers). The admin UI follows.
- **Breaking:** a rerun is an eval run of its own of the same eval (its debug view lists the reruns of the eval's runs), and `rerun`/`debug` take no experiment run.
- `knowledge.Rerunner` always uses the shared database (`NewRerunnerWith`); `server.EvalRerunEnv` is `server.EvalEnv`.

### Removed
- The separate eval database of the admin UI: `admin.Named` has no `EvalStore`, `TrajectoryDir`, `EvalRerunner` or `OpenVectors` (it has `Evals`), `server.EvalDBName` and `server.Options.EvalRerunner` are gone, `--eval-db` is ignored with a warning (the flag goes in step 6), `knowledge.NewRerunner` and `admin.EvalRerunner` are deleted.

## [0.223.0] - 2026-11-21

Step 4 of the per-user evals refactor (`gloflow_emergence/docs/evals/eval-refactor.md`): the executor and the run manager. Library only: the
manager is not wired into the server yet (the API of step 5 does it), and the config settings come with step 6.

### Added
- `internal/evals/runmanager`: starts the eval runs of a user (limits of runs in progress per user and per server, daily and per-run cost caps, supported models only; the eval file is re-read, validated and synced; the run is recorded `pending`, then claimed), executes them in the background with a heartbeat and a cancel that other servers can request, ends them `cancelled` (`server shutdown`) when the server stops, fails the runs a crash left behind (`FailStale`, at start and every minute), deletes the eval datasets (and vectors) of the runs that ended more than the retention ago (hourly), and reruns case runs under the same limits. It uses a remember manager of its own, so evals never delay the interactive `remember` calls.
- `knowledge.Caller` and `knowledge.MuxCaller`: the executor calls the eval endpoints through a private in-process mux (`httptest.NewRecorder`), as the owner; no listener is opened and the routes are not mounted anywhere else.
- `Executor` fields `Owner`, `Remember` (shared remember manager), `Trajectories` (store; the case runs reference the location it returned, e.g. an `s3://` key under the user's directory), `ReadText` (corpus files of a user) and `MaxCostUSD` (the run ends `errored` with `cost cap reached`); `knowledge.ErrCostCap`, `ValidateModels`, `ValidateReasoning`.
- `runner.CreateRun` and `EvalOptions.Run`: a run is recorded `pending` and run later; `evals/db` `ListRunsWithEvalDatasetsBefore` (retention); `graph.ListEdgesOfDataset`; `api.WithTrajectoryStore` and `memory_core.WithTrajectoryStore`; `server.StartGeoManager`.

### Changed
- **Breaking:** eval datasets of a run are named `r<eval run id>-<case>` (were `<case>_run<id>`), are of kind `eval` and belong to the owner of the eval (the fixed user `eval` is gone: `knowledge.EvalUser` is deleted). The checks read them by dataset id.
- **Breaking:** the knowledge runner (`./run_evals.sh`) needs `-user` (the owner of its evals, runs and datasets; not `system`).
- `Rerunner` reruns as an owner (`Rerun(ctx, owner, ...)`, also in `admin.EvalRerunner`), uses the shared database when it has one (`EvalRerunEnv.DB`; the separate eval database of the admin UI is still opened by path until step 5), and allows one rerun at a time per user instead of one per server.
- An eval run whose last case was cancelled now ends `cancelled`, not `completed`.

## [0.222.0] - 2026-11-21

Step 3 of the per-user evals refactor (`gloflow_emergence/docs/evals/eval-refactor.md`): user eval files. Library only; no route, setting or
server wiring yet.

### Added
- `internal/evals/userfiles`: the store of the files of the user evals (`evals/<user>/<name>.json` and corpus files), with `S3` (the meta bucket, default prefix `evals`) and `FS` (local directory; refuses any path that leaves `<dir>/<user>`, symlinks included) behind one `Store` interface (`Put`, `Get`, `Delete`, `List`), `ErrNotFound` and `ErrBadPath`, and `Default`.
- `evalfile.ValidateUser(data, name, limits)`: validates a user eval file and returns every problem (name rules and reserved words, case names, limits, `text`/`text_file`, `text_file` paths, `reference_time`, `models`/`reasoning` values and stages, `chunk_size`); plus `ParseUser` (strict), `TextFiles`, `ValidName`, `ValidTextFile`, `Limits` and `DefaultLimits`.
- `internal/evals/usereval`: the save/get/list/delete logic of an eval and of its corpus files, and `Prepare` (re-read, validate and sync at the start of a run). A failed database sync undoes the write (a new JSON is deleted, an old one restored).
- `internal/sys/userpath`: the shared encoding of a user id into one path segment.

### Changed
- `atifstore` uses `userpath.Segment` instead of its own copy.

## [0.221.0] - 2026-11-21

Step 2 of the per-user evals refactor (`gloflow_emergence/docs/evals/eval-refactor.md`): eval datasets. Nothing user-facing is exposed yet.

### Added
- **Eval datasets (`gb_datasets.kind = 'eval'`).** `relational.{CreateEvalDataset, EnsureEvalDataset, EvalDatasetID, ListEvalDatasets, DeleteEvalDatasets}` (SQLite and PostgreSQL) and `memory_dataset.{WithEval, EnsureEvalDataset, DeleteEvalDatasets}`. A context made with `memory_dataset.WithEval(ctx, evalRunID)` makes the remember and query pipelines (`memory_core.DatasetID` / `memory_core.EnsureDataset`) resolve and create the eval datasets of that run; `DeleteEvalDatasets` soft-deletes them and removes their vectors.
- `relational.ListAllDatasetsAnyKind` (both kinds), used by the admin API and the vector accounting; `model.Dataset` has `kind` and `eval_run_id`.

### Changed
- **Regular dataset functions only see `data` datasets.** `relational.{CreateDataset, ListDatasets, ListAllDatasets, DatasetID, EnsureDataset, DeleteDataset}` are restricted to kind `data`, so the dataset API never lists or deletes an eval dataset, and a regular name can exist next to an eval one. Datasets in API answers now include `kind` (`data`). The admin overview and its dataset-by-id lookups show both kinds.
- The remember pipeline resolves its dataset through `memory_core.DatasetID`/`EnsureDataset` instead of calling `relational` directly.

## [0.220.0] - 2026-11-21

Step 1 of the per-user evals refactor (`gloflow_emergence/docs/evals/eval-refactor.md`): the evals tables and store have owners. Nothing user-facing is exposed yet.

### Added
- **Owners in the evals tables (breaking).** `gb_eval_defs`, `gb_experiment_defs`, `gb_experiment_runs`, `gb_eval_runs` and `gb_case_runs` have a `user_id` (never empty; `core.SystemUser` = `system` owns the training evals). Names of evals and experiments are unique per owner, not globally; composite foreign keys make the database refuse a run whose owner differs from its parent's. `gb_eval_runs` also has the run bookkeeping columns `runner_id`, `heartbeat_at` and `cancel_requested`.
- **`gb_datasets.kind` and `eval_run_id`.** A dataset is `data` (all existing ones) or `eval` (for the datasets of eval runs, built in a later step); the live names are unique per user and kind. Databases made before are upgraded in place (`sql/upgrade_dataset_kind.sql`, run once).
- **Store functions of the user API**: `ListEvalDefs`, `ListEvalRunsOfDef`, `CountActiveEvalRuns`, `SumCostSince`, `ListCaseHistoryOfEval`, `DeleteEvalDef`; the run bookkeeping `ClaimRun`, `Heartbeat`, `RequestCancel`, `FailStale` (never fails a CLI run, which has no `runner_id`); and the admin reads `AdminListEvalDefs` and `AdminListEvalRuns` (all users, optional `user_id` filter).
- `evals.Open` guard: when the evals tables have the old shape (no owner) it drops and recreates them if they are all empty, and fails with an instruction to drop them by hand if one has rows.
- Isolation test suite (`readstest.RunIsolation`, SQLite and PostgreSQL).

### Changed
- **Every owner-scoped read of the evals store takes the owner** (`userID` after the database): an empty owner is `ErrInvalidOwner`, and a record of another user is `ErrNotFound`. `runner.SyncEval`, `EnsureExperiment`, `EnsureExperimentWith` and `ResumeExperimentRun` take the owner. The training evals use `core.SystemUser`; the knowledge CLI, the rerunner and the admin API keep the fixed owner `eval` until the next steps.

## [0.219.1] - 2026-11-21

### Fixed
- **`GET /v1/gb/remember/runs` and `/runs/{id}` no longer return the internal error of a failed run or stage.** The `error` of a run or stage that failed is now the generic `failed to process text` (the same message as the `502` of `POST /v1/gb/remember`); the stored cause stays in the run log and the admin API.

## [0.219.0] - 2026-11-20

### Added
- **The `params` of a remember run now hold every flag the pipeline supports, set or not** (`web_search`, `classify_graph`, `graph_classes`, `ontology_grounding`, `ontology_grounding_mode`, `ontologies`, `geo`, `geo_sync`, `graph_index`, `timeseries`, `timeseries_fetch`, `timeseries_observations`, `chunked`, `chunk_size`, `chunk_overlap_percent`, `models`, `reasoning`), with `false` or empty for a flag that was not set; before only the flags that were on were stored (a run from before 0.219.0 lacks the missing ones). The trajectory input of evals is unchanged. The REST endpoints below remove `user_id` from the params they return.
- **`GET /v1/gb/remember/runs` and `GET /v1/gb/remember/runs/{id}`**: the remember runs of the user of the request (newest first; `limit`, `offset`, `dataset`), each with its `params` (the flags the call was made with), its stages and `cost_usd` (the sum of the cost of all its inferences). A run of another user is a `404`. They are not admin endpoints, so they can be proxied to a UI.
- The graph of an artifact (`GET /v1/gb/datasets/{name}/artifacts/{id}/graph`) gives a grounded entity its `ontology` (`class`, `version`, `valid`, `origin_type`).

## [0.218.0] - 2026-11-19

### Added
- **Ontology grounding adds the neighborhood of what matched.** With `ontology_grounding`, besides tagging the extracted nodes and edges (unchanged), `remember` now writes the immediate ontology subgraph of the matched classes into the graph: an `ontology_class` entity for each matched class and its ancestors, `is_a` edges from the matched entities to their class, `subclass_of` edges up the hierarchy, and the ontology relations between two of those classes. Only matched classes are brought in, never the whole ontology. New nullable column `origin_type` on `gb_entities` and `gb_edges` (`extracted` or `ontology`; added at startup to existing databases) separates what the LLM extracted from what the enrichment added; the added edges carry the grounding tags too. See `docs/ontologies/ontologies.md`.

## [0.217.0] - 2026-11-19

### Added
- **Admin UI: ontologies view.** A new "ontologies" view shows an ontology as a force-directed d3 graph: the classes are the nodes (coloured by their root class, laid out by depth in the hierarchy), solid arrows are `subClassOf` and dashed arrows are the relations (from each class of the domain to each of the range). It has toggles for the relations and their names, and clicking a class shows its description, aliases, properties (inherited ones too) and relations. It is fed by the new `GET /v1/gb/admin/api/ontologies` (the ontologies of every user, with their specs).

## [0.216.1] - 2026-11-19

### Changed
- Internal rename of the compiled form of an ontology: `ontospec.Registry` is now `ontospec.CompiledOntology`, and the in-memory store of them (`memory_ontology.Registries`) is `CompiledOntologies`, of type `CompiledOntologyStore`. The docs say "compiled ontology" instead of "registry". No change in behaviour or API.

## [0.216.0] - 2026-11-19

### Added
- **Ontology grounding in `remember`.** With `ontology_grounding: true` (default `false`) the entities and edges the LLM extracts are checked against the user's ontologies before they are stored: an entity's type must be a class, an edge's relation a relation, its source and target of the domain and range (or subclasses), and the `properties` valid (type, `enum`, `pattern`, required). Two new request fields: `ontologies` (the names to use, merged into one for the call; default all of the user's) and `ontology_grounding_mode` (`annotate`, the default, tags what matches, flags the rest and drops nothing; `strict` drops what does not conform). `400` for fields without the flag, an unknown ontology or mode, ontologies that define the same class or relation differently, and an image. The extraction prompt describes the ontology (in strict mode with its JSON Schema, as the LLM client has no structured output; the validation afterwards is the guarantee), and the call has a new `ground_graph` stage in the run log (no model). The response has `ontology_grounding`, an annotate summary (`matched_percent`, `matched_classes`, `violations`) or a strict one (`dropped_ratio`, a signal that the ontology does not cover the corpus, `violations`). The Python client has `ontology_grounding=`, `ontologies=` and `ontology_grounding_mode=`; the Go client the matching fields.
- **The ontology language**: classes (with `subClassOf`, `aliases` and typed `properties`), relations (`domain`, `range`, `temporal`, properties, aliases), written in YAML or JSON; invalid ontologies are a `400` that lists the problems (parent cycles, unknown classes, bad types or patterns, name and alias collisions, properties redefined by a subclass). Ontologies are compiled into an in-memory registry (class hierarchy, alias lookup, validators, extraction JSON Schema) that is swapped atomically when one is saved.
- **Versions**: every save bumps the `version` of an ontology; the documents of all versions are kept (`gb_ontology_versions`).
- **`GET /v1/gb/ontologies`** (list), **`GET /v1/gb/ontologies/{name}`** (with the spec) and **`GET /v1/gb/ontologies/{name}/events`** (`artifact_id`, `outcome`, `limit`): the grounding events.
- **`gb_ontology_events`**: one row per grounded node and edge (outcome `matched`, `matched_via_alias`, `unmatched`, `violation` or `dropped`, a reason code and a detail), written in the transaction that stores the artifact. `gb_entities` and `gb_edges` get the nullable columns `ontology_version`, `ontology_class` and `ontology_valid`.
- `build/ontology/market.yaml`, the market ontology in the new language.

### Changed
- **Breaking: OWL is gone.** The RDF/XML parser, the `gb_onto_classes` and `gb_onto_edges` tables and `build/ontology/market.owl` are removed. `POST /v1/gb/ontologies` and `PUT /v1/gb/ontologies/{name}` take a YAML or JSON ontology (`content`, `spec` or `file`; `format` is `yaml` or `json`, `rdfxml` is refused), the response has `version`, `relations` and `properties` instead of `iri`, `title` and `edges`, and a `PUT` replaces the whole ontology as its next version (no merge, no `replace`). Documents in S3 are stored as `<timestamp>_<create|update>.<yaml|json>`.
- Existing databases: at startup the old OWL ontologies are dropped (they cannot be converted; load them again in the new format), the new tables are created and the three columns are added to `gb_entities` and `gb_edges`. The `ground_graph` stage is accepted by the stage tables of the run log of a new database.

## [0.215.1] - 2026-11-19

### Changed
- The ontologies docs now live in `docs/ontologies/` (`ontologies.md`, moved from `docs/ontologies.md`), next to a new design plan for grounding `remember` graphs with YAML/JSON ontologies (`ontology-grounding-plan.md`). Nothing changes in behaviour.

## [0.215.0] - 2026-11-22

### Changed
- **Breaking: the research S3 settings are renamed**, as they describe one research bucket shared by all the research agents (each kind of data in its own subdirectory), not only the notes: `research_notes_s3_bucket` is now `research_s3_bucket` (`RESEARCH_S3_BUCKET`), `research_notes_s3_region` is `research_s3_region` (`RESEARCH_S3_REGION`) and `research_notes_s3_prefix` is `research_s3_notes_prefix` (`RESEARCH_S3_NOTES_PREFIX`; the default is unchanged, `research/investigative_notes`). Other research assets can get their own subdirectory in the same bucket. Set the new names in the config and environment.

## [0.214.0] - 2026-11-22

### Added
- **Ontology documents in S3.** With `ontology_s3_bucket` (`ONTOLOGY_S3_BUCKET`, plus `ontology_s3_region` and `ontology_s3_prefix`, default `ontologies`) set, every loaded or updated ontology document is also stored in that bucket, in a directory per user: `<prefix>/<user>/<name>/<timestamp>_<load|merge|replace>.owl`. Documents are never overwritten. A failed S3 write is logged and does not fail the request. Without a bucket nothing changes.

### Changed
- The images, the ATIF traces and the ontology documents each have their own dedicated S3 client (`imagestore`, `atifstore`, `memory_ontology`); the traces and the ontologies no longer borrow the image client. Nothing changes for users: the same bucket settings and the same per-user key layout.
- **Breaking: the ATIF trace store has no switch any more.** `atif_store` (`ATIF_STORE`) is removed: traces go to S3 when `atif_s3_bucket` is set, and to the trajectory directory when it is not.
- **Breaking: no S3 setting falls back to the research bucket any more.** `atif_s3_bucket` no longer defaults to `research_notes_s3_bucket` (and its region); a deployment that relied on it must set `atif_s3_bucket` itself.

## [0.213.0] - 2026-11-22

### Changed
- **Breaking: the default S3 prefixes** of the research notes and the ATIF traces follow a common layout of one bucket with a subdirectory per kind of data. `research_notes_s3_prefix` (`RESEARCH_NOTES_S3_PREFIX`) defaults to `research/investigative_notes` (was `investigative_notes`), and `atif_s3_prefix` (`ATIF_S3_PREFIX`) to `traces/atif` (was `atif_traces`). Objects already stored under the old prefixes are not moved: set the old prefix explicitly to keep reading them.

## [0.212.0] - 2026-11-22

### Added
- **Geo resolution no longer blocks `remember`.** The server has one **geo manager** (`memory_geo.Manager`): a single goroutine, with a context of its own, that asks the geo resolver for one place at a time. `remember` still detects the places with the LLM (one call, synchronous), but then only records them as pending and queues them; the manager asks the resolver later and stores the coordinates in `gb_entity_geo`. The remember queue holds 10000 jobs (a full queue leaves the place pending), and a place already queued (same entity ID) is not queued twice.
- **`query` goes through the same manager, first.** The manager has a separate query queue (1000 requests) and always serves it before the remember queue (a request being resolved is not interrupted). Query only asks the resolver when the call asks for the proximity search (`geo_nearby`/`geo_radius_km`, off by default).
- `geo_sync` (default `false`) in the `remember` request (Go: `memory_core.WithGeoSync`, `RememberRequest.GeoSync`): wait until the places of the call are resolved and stored, so their coordinates are in the response. The knowledge evals set it, so they need no change.
- Without `geo_sync` the places in the `remember` response (`geo`) have `pending: true` and no coordinates. **`GET /v1/gb/geo`** (`dataset`, optional `entity_id`) returns the resolved places of a dataset and `pending`, how many are still to be resolved.
- New table `gb_geo_pending` (created at startup): the entities judged to be places whose coordinates are not resolved. It is removed when the place is resolved or the resolver does not know it; a failing resolver counts attempts (5 at most). The **geo sweeper** of the server queues the pending places at startup and every two minutes, so work lost to a restart, a full queue or a resolver outage is picked up again.

### Changed
- The worker (`gligabao_worker`) has no geo manager: with geo on its `remember` only detects the places and records them as pending (`memory_core.WithGeoDeferred`), and the server that shares the database resolves them through its sweeper. The worker's `query` still asks the resolver directly.
- A plain resolver given to `memory_core.WithGeoResolver` (not the manager: embedding programs, `gligabao_agent`) is still asked inline, as before. The server wraps its resolver (`ServeOptions.GeoResolver` or Nominatim) in the manager itself.

## [0.211.0] - 2026-11-21

### Added
- **ATIF traces can be stored in an Amazon S3 bucket** instead of the trajectory directory: set `atif_store = "s3"` (default `fs`; environment `ATIF_STORE`). The bucket is `atif_s3_bucket` (`ATIF_S3_BUCKET`); when it is not set the **research bucket** (`research_notes_s3_bucket`, and its region) is reused, so no new bucket is needed, and the traces live under their own prefix, `atif_traces` (`atif_s3_prefix`, `ATIF_S3_PREFIX`; also `atif_s3_region`, `atif_s3_endpoint`). The config is rejected if `atif_store` is `s3` and neither bucket is set.
- Each user has a directory of their own in the bucket, so traces are segregated: `<prefix>/<user>/<creation timestamp>_<trajectory_id>.json`, the timestamp being the UTC time of the trace's first step (`20260304T050607Z`), so a user's traces list in creation order. The user isolation is that of the image store (the user is one encoded path segment; a user cannot reach another's directory). The file system layout (`<dir>/<trajectory_id>.json`) is unchanged.
- With the S3 store the server's research agents record a trace of every research (the sub-agents merged into the main agent's), stored in the directory of the user who started it; the remember/query eval endpoints store theirs there too. The admin UI reads a trace by its `s3://` location.
- New package `internal/atif/atifstore` (`Store`, `FS`, `S3`, `ObjectName`).

### Changed
- Internal: `memory_core.StartTrace` takes the user, and the `agent_research.TrajectoryFunc` gets the user ID of the research.

## [0.210.0] - 2026-11-20

### Added
- **Image files can be stored in an Amazon S3 bucket** instead of the image directory: set `image_store = "s3"` and `image_s3_bucket` (also `image_s3_region`, `image_s3_prefix`, `image_s3_endpoint`; environment `IMAGE_STORE`, `IMAGE_S3_BUCKET`, `IMAGE_S3_REGION`, `IMAGE_S3_PREFIX`, `IMAGE_S3_ENDPOINT`). The default stays `fs` (the directory). The config is rejected if `image_store` is `s3` without a bucket. In S3 each user has a directory of their own (`<prefix>/<user id>/<dataset id>/<sha256>.<ext>`), and every store operation names its owner and can only reach that owner's directory, so users cannot access each other's images; the file system layout is unchanged.

### Changed
- Image storage is abstracted behind `imagestore.Store` (`internal/db/imagestore`, with `FS` and `S3`; `Put`/`Read`/`Remove` take the owner user id), kept in `db.DB.ImageStore`; the image pipeline, the admin image statistics, the database export and the research import all use it. Go: `memory_image.WithImageStore(store)`; `memory_image.WithImageDir` still works. `dbexport.Source`, `dbimport.Target` and `admin.Named` get an `Images` store field next to `ImageDir`.

## [0.209.0] - 2026-11-16

### Added
- `POST /v1/gb/research/{id}/stop`: a user stops their own working research (sub-agents too). It answers `200` with the run (status `stopped`, `error` "the user"), `404` for an unknown or another user's run, `409` if it has ended. The admin route keeps stopping any user's research.

## [0.208.0] - 2026-11-19

### Changed
- **One name for the limit of model calls: `max_steps`, in both loops.** The investigative loop no longer has `investigate.max_iterations` (the `[investigate]` key and the field of the `investigate` request object are gone, and a file or request that still has it is rejected as an unknown key): its limit is the same `max_steps` as the simple loop's, in the definition and in the request (`POST /v1/gb/research`, CLI `--max-steps`, MCP `max_steps`). Only the range differs by loop: 1 to 40 (default 20) for the simple one, 2 to 300 (default 60) for the investigative one; a value outside the range of the agent's loop is a `400` that names the range. `max_steps` in a request for an investigative agent used to be an error, and now sets its steps.
- The breaker that ends exploration on the step limit is now `steps` (it was `iterations`): `stop_reason` is `breaker:steps` (runs made before keep `breaker:iterations`), and so is the text of the cut in the notes and the error. Go: `investigate_core.Limits.MaxIterations` is `MaxSteps`, `StopIterations` is `StopSteps`, `agent_defs.Investigate.MaxIterations` is removed (use `Def.MaxSteps`); `agent_defs.StepsRange(loop)` gives the lowest, default and highest steps of a loop.
- A definition of the investigative loop that leaves `max_steps` out now has 60 (it had 20, which that loop ignored), so the hash of such definitions, the built-in `investigator` included, changes.

### Added
- `GET /v1/gb/research/agents` (and the admin list) has `steps_min` and `steps_max` for each agent: the range its `max_steps` may have, so that a client (a UI slider) takes the bounds from the server instead of hard-coding them; `max_steps` there is the default.

## [0.207.0] - 2026-11-18

### Added
- **Summary of the report of a research.** `GET /v1/gb/research/{id}` (and the list, the stream, the admin routes) now has `summary` next to `report`: a shorter, higher-level text that one separate model call, with no tools and none of the agent's context, writes at the end of a research that completed (also for the `modal` runner). Its tokens and cost are added to the run's totals. If the call fails the run completes with an empty summary.
- **Table `gb_agent_research_reports`** (`run_id`, `report`, `summary`, `created_at`) holds the report of a run (a worker's findings too). New in both schema files.

### Changed
- **The report is no longer a column of `gb_agent_research_runs`.** `report` is gone from the runs table of new databases. In an existing database a one-off migration (`internal/agent_research/migrate_reports.go`, started in the background by `NewManager`) runs while the column exists: it copies every report into the new table, makes the summary of each research with the model, and drops the column. It needs the Anthropic client (without one it waits for the next start), and stops without dropping the column if a summary call fails. The REST, MCP and CLI outputs keep `report`. Go: `db.Store.FinishRun` takes a `summary` argument; `core.Run` has `Summary`.
- The importer of the research agent's export (`dbimport`) imports `gb_agent_research_reports` (the report of the main agent stays the server's own).

## [0.206.1] - 2026-11-17

### Changed
- **Docs: states of a research run.** New page `docs/agents/states.md` explains the states of a research (what each state means, the investigative-loop states, the columns of `gb_agent_research_states`, how to read them over REST, MCP, the CLI, the SSE stream and the progress events, and how they differ from frontier questions). `docs/agents/research.md` links to it.

## [0.206.0] - 2026-11-17

### Added
- **Tokens spent by the web search of a deep research.** Anthropic's web search tool charges per token, so the output tokens it spends are now recorded: `tokens` on every state of a run (`gb_agent_research_states.tokens`, in `states[]` of `GET /v1/gb/research/{id}`; non-zero for the `searching` states) and `search_tokens` on the run (`gb_agent_research_runs.search_tokens`, the part of `output_tokens` the searches spent). The other search providers do not report tokens, so they stay 0. Existing databases get the two columns with `ALTER TABLE` at start. Runs of the Modal runner do not report them yet (0).

## [0.205.0] - 2026-11-16

### Added
- **`GET /v1/gb/research/{id}/stream`** follows a research over Server-Sent Events: a `snapshot` event (the run with its states and report, its sub-agents and its investigation) at once and again whenever something changed, then `done` when the run ends (a finished research is replayed). The research of another user is a 404. Documented in `docs/agents/research.md`.

### Changed
- The admin investigation route shares its reading code with the stream (`admin.LoadInvestigation`, `admin.ResearchInvestigation`); its response is unchanged.

## [0.204.0] - 2026-11-16

### Added
- **Streaming progress of an image call.** `POST /v1/gb/remember` with an `image` and `"stream": true` answers with Server-Sent Events: a `progress` event for every step of the pipeline (`received_image`, `find_existing_image`, `extract_image`, `image_store`, `image_graph`, and the stages of the text pipeline that builds the graph), then a `result` event with the usual response, or an `error` event. Go: `memory_core.WithProgress`, `memory_core.ProgressEvent` and `CallOptions.Report`. Documented in `docs/images.md`.

## [0.203.0] - 2026-11-15

### Added
- **The graph of an image.** The vision model of the image pipeline now also writes a `description` of what the image shows and how its parts relate (every link of a graph or diagram, what a plot or chart says). That description is remembered as a `knowledge` text artifact by the text pipeline, so the entities, edges and vectors of the image are extracted, reconciled and stored like those of any text (same session, models, reasoning and vector options as the call). The response of `POST /v1/gb/remember` with an `image` gains `description`, `artifact_id` (the text artifact that owns the graph; `GET /v1/gb/datasets/{name}/artifacts/{id}/graph` returns it) and, for a new image, `entities` and `edges`. A repeated image returns `artifact_id` and `description`; if an earlier call stored the image but failed on the graph step, the repeat retries just the graph step.
- New table `gb_image_graphs` (extraction, description, artifact), created on startup in both backends, and imported by `dbimport`. `graph.GetImageGraph` and `graph.SetImageGraphArtifact` read and write it.

### Changed
- The image system prompt asks for the `description`; an image with nothing to relate (a photo of a scene) has an empty one and no graph step. `query` now sees the graph of images.

## [0.202.1] - 2026-11-13

### Changed
- Every Go test file is named `t_<name>_test.go`, so the test files group together in directory listings. Test behaviour is unchanged. `AGENTS.md` documents the rule.

## [0.202.0] - 2026-11-13

### Added
- **`GET /v1/gb/datasets/{name}/artifacts/{id}/graph`** returns the graph of one artifact: the entities linked to it and the edges it created or restated (expired ones included), with the models that inferred them. For a long text, the graph of its chunks is included by default (`include_children=false` returns only what is linked to the artifact itself). 404 for an unknown dataset or an artifact that is not in it.

## [0.201.0] - 2026-11-13

### Added
- **Keenable is a fetch provider.** `fetch_provider = "keenable"` (request field, `--fetch-provider`, `research_fetch_provider`) reads pages with Keenable's `GET /v1/fetch`: the page as markdown, navigation and boilerplate stripped, cut to the page limit (sent as `max_chars`). Keyless calls go to `/v1/fetch/public`; with a key (`web.Deps.KeenableKey`) to `/v1/fetch`, which bills the call (paid credits only, as for search). The domain lists are checked on the requested host before the call and on the final host after the redirects, so text from a blocked site is never returned. The config does not read a Keenable key yet.

## [0.200.0] - 2026-11-13

### Added
- **Keenable is a search provider.** `search_provider = "keenable"` (request field, `--search-provider`, `research_search_provider`) runs `web_search` on Keenable's `POST /v1/search`, with the results and their text (no written answer; snippets capped at 2000 characters, the cards of Keenable left out so that the cited URLs keep working). Without a key it uses the keyless `/v1/search/public` endpoint, which is rate limited per IP address; `KeenableKey` in `web.Deps` switches to the keyed endpoint (the config does not read a Keenable key yet). `allowed_domains` become the `site` of the search (one domain) or `site:` operators of the query (several), `blocked_domains` become `exclude_domains` (at most 1000). The cost is what a paid credit costs at the list price ($0.004 each); the free allowance and keyless calls cost nothing. Keenable fetch is not available yet.

### Fixed
- `web.Search` with the `local` provider reports that search is not implemented, instead of an unknown provider.


### Changed
- The Linkup key is part of the config like the other API keys: `linkup_api_key` in the TOML file or `LINKUP_API_KEY` (the file wins). `web.Deps` no longer reads the environment. The server and `gligabao_agent` pass it to the research agents; a start (or the config, for `research_*_provider`) that names the `linkup` provider without a key is refused.

### Added
- **Linkup is a search provider.** `search_provider = "linkup"` (request field, `--search-provider`, `research_search_provider`) runs `web_search` on Linkup's `POST /v1/search` with depth `standard` and output `sourcedAnswer`: a cited answer plus the sources with a snippet each ($0.006 per call, returned as `CostUSD`). `allowed_domains` / `blocked_domains` map to `includeDomains` / `excludeDomains` (at most 100 each); the location is not used. The key is `linkup_api_key` / `LINKUP_API_KEY`, as for fetch.

## [0.198.0] - 2026-11-13

### Added
- **Linkup is a fetch provider.** `fetch_provider = "linkup"` (request field, `--fetch-provider`, `research_fetch_provider`) reads pages with Linkup's `POST /v1/fetch`: clean markdown of HTML and PDF pages, JavaScript rendered (`mode` standard, `renderJs` true; $0.005 per call, returned as `CostUSD`). The key is read from `LINKUP_API_KEY` (a missing key is an error at the first fetch). The allowed/blocked domain lists are checked on the requested host (Linkup follows redirects on its side). Linkup search is still not implemented.

## [0.197.0] - 2026-11-13

### Added
- **The web tools of the research agents have a provider each.** `web_search` and `fetch_url` now go through one wrapper, the new package `internal/sys/web` (`web.Search`, `web.Fetch`, both taking a `web.Provider`). Search: `anthropic` (Anthropic's cloud web search, the default). Fetch: `local` (a plain HTTP GET with the domain lists, the default). `linkup` and `keenable` are named in the code but not implemented yet (see `leftover_tasks/2026-11-13-web-providers-linkup-keenable.md`); choosing them is a `400`.
- `POST /v1/gb/research` (and the MCP tool `research_start`, `gligabao research start`, `gligabao_agent`) take `search_provider` and `fetch_provider` (`--search-provider`, `--fetch-provider`); the sub-agents use the same. The `modal` runner supports only the defaults.
- Server config `research_search_provider` and `research_fetch_provider` set the defaults for requests that name none (an invalid or unavailable value stops the server at start).

### Changed
- `fetch_url` counts a call against `max_calls` before its domain check (a blocked URL used to cost no call).
- `agent.FromDef` and `agent.FromDefInvestigative` take an optional `agent.WithWebProviders(search, fetch)`.

## [0.196.3] - 2026-11-13

### Changed
- Docs only: the package comment of `cli` now says why the package is public (outside `internal/`), so embedding programs can import it, as `monitoring` already does.

## [0.196.2] - 2026-11-12

### Changed
- Docs only: brought `docs/` up to date with 0.189.0 to 0.196.1 (investigative sub-agents with `run_code`, the agent definitions modal of the admin UI, tracked errors `GBerror` / `gb_errors`, the `internal/llm`, `internal/atif` and `internal/agent/code_sandbox` package moves).

## [0.196.1] - 2026-11-12

### Changed
- Internal: the `internal/monty` package (run_code sandbox client, bridge and host functions) moved to `internal/agent/code_sandbox` (package `code_sandbox`). No behaviour change.

## [0.196.0] - 2026-11-12

### Added
- The memory pipelines now track their key failures as GBerrors (table `gb_errors`): a remember run whose pipeline failed (`remember.pipeline`), a failed commit or unwritten vectors while storing (`remember.store.commit`, `remember.store.vectors`), a remember run that panicked (`remember.panic`), a request lost because its run log could not be created (`remember.submit.create_run`), and a query whose pipeline failed (`query.pipeline`). Cancelled calls are not tracked. New options `memory_core.WithErrSink` and `memory_remember.WithErrSink`; the server, worker and agent commands set them.

## [0.195.3] - 2026-11-12

### Changed
- The struct, function definition and function call layout rules of `AGENTS.md` are applied to all Go code: keyed struct literals have one key/value per line; function definitions with 2 or more arguments, and calls with 3 or more, have one argument per line (the first stays on the name's line). Calls with 1 or 2 arguments stay on one line. Formatting only, no behaviour change.

## [0.195.2] - 2026-11-12

### Changed
- Function definitions with 2 or more arguments, and calls with 3 or more, are split one argument per line in the research agents (`internal/agent_research`); calls with 1 or 2 arguments stay on one line. Formatting only, no behaviour change. The coding rule is in `AGENTS.md`.

## [0.195.1] - 2026-11-12

### Changed
- Struct literals in the research agents (`internal/agent_research`) are pretty printed: every key/value has its own line instead of the whole struct on one line. Formatting only, no behaviour change.

## [0.195.0] - 2026-11-13

### Added
- The agent package (`internal/agent`) now records a `GBerror` in `gb_errors` for its key failures: `agent.tool.panic` (a tool panicked; the run goes on with the failure as the tool's result), `agent.trajectory.store` (the ATIF trajectory of a run could not be written; the run still succeeds) and, in `internal/agent/agent_memory`, `agent.remember.async` (a `remember` call that did not wait failed, so its text is lost and nobody is told). `Agent` and `agent_memory.Memory` have a new `ErrSink`; the research agents, the server, `gligabao_agent` and `gligabao_worker` set it.

## [0.194.0] - 2026-11-13

### Added
- The research agents (`internal/agent_research`) now record a `GBerror` in `gb_errors` for their key failures: `research.create` and `research.remote.create` (the run could not be recorded), `research.recover` (restart cleanup failed), `research.agent` (the agent ended with an error), `research.panic`, `research.finish` (the run's end could not be written), and for runs in Modal `research.remote.panic`, `.timeout`, `.lost` and `.finish`. `Ops` has a new `ErrSink`.

### Changed
- The `gb_errors` table is now created by `errors.Init` (package `internal/sys/errors`), called by `db.Open`, so the server, `gligabao_agent`, `gligabao_worker` and the eval runners always have it. `errors.SinkFor(backend, db)` makes the sink. The subpackage `internal/sys/errors/db` (`Open`, `Sink`) is removed, and the `Insert` of the backends takes a `Row` instead of a `*GBerror`.

### Fixed
- The Postgres schema lock of the `gb_errors` table no longer shares its key (`0x67620008`) with the evals schema; it is `0x6762000a`.

## [0.193.0] - 2026-11-13

### Added
- `GBerror` (package `internal/sys/errors`): a unified error for failures that are key to track. It holds the package, function and stack trace where it happened, an `Op` (symbolic operation name, one word or several separated by `.`) and a small `Meta` map of debugging parameters (limited to 16 keys and 512 bytes per string value). `errors.New` / `errors.Newf` create it and store it through a `Sink`.
- New table `gb_errors` (SQLite and PostgreSQL, created at start by `dbfull.Open`) and `Insert` functions for it (`internal/sys/errors/sqlite`, `.../postgres`; `.../db` has `Open` and `Sink`).
- `AGENTS.md` note: create GBerrors only for the most important errors that are key to be tracked.

## [0.192.0] - 2026-11-12

### Added
- Investigative deep-research agents now remember their final report into the knowledge base when the run ends (an explicit, waiting call through the `remember` pipeline, into the research's `dataset`), so knowledge builds up. The `remember` tool and its logic in the loop are unchanged.
- `POST /v1/gb/research` takes `no_remember` (and the CLI `research start --no-remember`) to turn that final remember off.

## [0.191.2] - 2026-11-12

### Changed
- The research database schemas (`internal/agent_research/db/sqlite/sql/schema.sql` and `db/postgres/sql/schema.sql`) document each table above its definition: what it holds, what it enables, and its main users. Comments only; no schema change.

## [0.191.1] - 2026-11-11

### Changed
- Admin UI, agent definitions modal: each definition is a card with badges (version, loop, schedule), the settings in titled panels, tools as pills, and the system prompt and skills rendered as Markdown.

## [0.191.0] - 2026-11-11

### Added
- Admin UI, research view: a "definitions" button opens a modal with the details of every loaded agent definition (loop, model, tools, limits, search/knowledge/investigate/code/schedule settings, system prompt and skills). New endpoint `GET /v1/gb/admin/api/research/agent-defs`.

## [0.190.0] - 2026-11-13

### Added
- Workers (sub-agents) of the investigative loop get `run_code` too, when their agent definition has `[code]` enabled and Monty is installed. Same sandbox and limits as the supervisor's (`max_calls` counts per worker). Their programs can call `web_search`, `fetch_page`, `kb_query` and `log` (through the worker's own tools); the functions that read the supervisor's state (`notes_read`, `frontier_*`, `claims_list`) are not offered. The worker prompt gets a short code section.

## [0.189.0] - 2026-11-13

### Added
- Sub-agents for the investigative loop ([subagents.md](docs/agents/subagents.md)). An agent with `loop = "investigative"` and `investigate.max_parallel` above 1 hands independent questions of its frontier (pending, dependencies resolved, with criteria) to worker sub-agents: the code of the loop marks them in progress (new transition trigger `delegated`), runs one worker per question at the same time (states `delegating` and `waiting`), and reduces what they hand back. A worker is a lean tool loop on one question, with a brief (the question, the queries already tried and a slice of the notes) and a last step forced to the new terminal tool `submit_findings` (claims with sources, a short answer, the queries tried, gaps found, caveats). The supervisor's reducer records the claims as `UNVERIFIED` (a worker cannot verify), the queries as attempts, the gaps as new questions, and resolves the question, returns it to the frontier (`partial`, `unresolvable` at the attempt cap) or leaves it in progress for the supervisor's own challenge. A worker that fails does not fail the run. Workers are runs with `parent_id`, `name` (the question id) and `reason`, their cost counts for the supervisor's breakers and the research's cost cap (each worker gets a share of what exploration may still spend), and their trajectories are merged into the supervisor's.
- Knobs of `[investigate]` (and of the run options): `max_parallel` (1 to 8, default 1: no delegation), `worker_max_steps` (12), `worker_context_tokens` (1500), `max_workers` (20) and `min_priority_to_delegate` (0). `GET /v1/gb/research/agents` gives each agent's `max_parallel`.
- `Agent.Terminal` and `Result.Final` in `internal/agent`: a tool that ends the run when it succeeds, with the last step forced to call it.

### Changed
- The `max_parallel` knob accepted only 1 before; it now takes 1 to 8. A definition with `loop = "investigative"` and `[spawn]` used to be refused with another message.
- `GET /v1/gb/research/agents`: the `subagents` field (the roles) is replaced by `max_parallel`.
- The agent definition in `build/agent_defs/news_scanner.toml` no longer starts regional scouts (`regional_scout.toml` stays as an agent of its own).

### Removed
- **Breaking:** the sub-agents of the simple loop. The tools `spawn_subagent` and `wait_subagents`, the `[spawn]` table of agent definitions (`enabled`, `max_depth`, `max_per_agent`, `max_per_tree`, `[[spawn.roles]]` with `on_demand`/`on_start`, `task_template` and the checks of roles and role cycles), the sub-agent parts of the prompt (`spawn.md`, `spawn_roles.md`, `subagent.md`) and the roles in bundles are gone. A definition file that still has `[spawn]` does not load (`spawn: sub-agents of the simple loop were removed; ...`); remove the table, or use `loop = "investigative"` with `investigate.max_parallel`. The built-in `default` agent works alone. The simple loop's request is shorter (no sub-agent tools in its first request).
- The state `spawning` is not entered any more; runs made before keep it, and keep their sub-agent runs (`parent_id`, `name`, `reason`), which are read, listed and shown as before. There is no schema change.

## [0.188.1] - 2026-11-13

### Changed
- Docs: `docs/agents/research.md` says that the list of agent definitions (`GET /v1/gb/research/agents`) gives each agent's `loop`.

## [0.188.0] - 2026-11-13

### Changed
- The code execution (`run_code`) subsystem of the investigative agents is now checked at startup (the server and `gligabao_agent`): if Monty is installed it is set up as before; if it is not, the sandbox is not created at all, a line is logged, and agents with `[code] enabled` run without the `run_code` tool (before, their run failed at its start).

## [0.187.0] - 2026-11-12

### Added
- The `run_code` tool for the investigative agent ([monty-code-execution.md](docs/agents/monty-code-execution.md)): an agent whose definition has `[code] enabled = true` (with `loop = "investigative"`) can run a short Python program in a sandbox (Pydantic Monty) for exact arithmetic, conversions, counting and parsing, and read back only what it prints. The program can call a fixed registry of Go host functions (`notes_read`, `frontier_get`, `frontier_list`, `claims_list`, `fetch_page`, `web_search`, `kb_query`, `log`); the fetch ones run the agent's own tools, so their limits, cost and attempt log apply; none of them changes the frontier, the notes or the claims. It is offered in the exploration and planning turns only.
- The `[code]` table of the agent definition (`enabled`, `timeout_s`, `max_memory_mb`, `max_recursion`, `max_output_chars`, `max_calls`, `max_host_calls`, `max_result_chars`, `functions`, `type_check`); it is an error with the simple loop or without `enabled = true`.
- `gligabao.toml` settings `monty_python`, `monty_bin`, `monty_workers`, `monty_request_timeout_s` (also `GLIGABAO_MONTY_PYTHON` and `MONTY_BIN`, which `gligabao_agent` uses). The sandbox runs in a sidecar process that the server (or `gligabao_agent`) starts at the first `run_code` and stops with the research manager; a run of an agent with `[code]` enabled fails at its start, naming the missing piece, when it is not installed.
- The trajectory step of a model call that used `run_code` records the code, the output and the host function calls in `extra.code_runs`.
- The example agent `build/agent_defs/numeric_investigator.toml`.

### Changed
- The Docker image installs Pydantic Monty (pinned by the build argument `MONTY_VERSION`, default 0.0.21) in a venv at `/opt/monty`, with `python3`. Nothing changes for an agent that does not set `[code] enabled`.

## [0.186.4] - 2026-11-11

### Changed
- The struct definitions of the subpackages of `internal/agent_research` (`core`, `db/sqlite`, `db/postgres`, `investigate`, `investigate_core`) are at the top of their files, above the functions. No behaviour change.

## [0.186.3] - 2026-11-11

### Changed
- The struct definitions of `internal/agent_research` are at the top of their files, above the functions. No behaviour change.

## [0.186.2] - 2026-11-11

### Changed
- The pure core of the investigative loop (state, frontier, notes, claims, challenges, tools, prompt, gates, breakers, effects and the store interfaces) moved from `internal/agent_research/investigate` to the new package `internal/agent_research/investigate_core`. The loop runner and the notes files stay in `investigate`. No behaviour change.

## [0.186.1] - 2026-11-11

### Changed
- The SQL schema, upgrade and optional files of each database package (`internal/**/db/{sqlite,postgres}`) are in a `sql/` subdirectory, next to the Go files that embed them. No behaviour change.

## [0.186.0] - 2026-11-11

### Changed
- Admin UI, research view: the report of an agent is rendered as Markdown in its Details modal (headings, lists, tables, code, links open in a new tab), cleaned as HTML so that text from the web cannot run scripts.
- A research run now records the model it runs on when none was named: the server's default model (`claude-haiku-5-5`), not an empty model. The Details modal shows that model instead of `(server default)`. Runs made before this show `unknown`.

## [0.185.0] - 2026-11-11

### Added
- A built-in `investigator` agent (the investigative loop, 2 USD cap), always available next to `default`; a file called `investigator.toml` replaces it.
- Admin UI, research view: an investigative run's details now show its loop, phase and stop reason, and an **Investigation** block with the frontier tree of questions, the challenges and the latest notes. A dropdown next to **start agent** picks investigative (default, the new built-in `investigator` agent) or simple (`default`); an investigative agent runs locally only.
- `GET /v1/gb/admin/api/research/{id}/investigation` and `GET /v1/gb/admin/api/research/agents`; `GET /v1/gb/research/agents` and the MCP/CLI listing now say each agent's `loop`.

## [0.184.1] - 2026-11-13

### Changed
- Docs: `docs/worker_binary.md` names the right default `--user` of the worker, `worker`.

## [0.184.0] - 2026-11-13

### Changed
- **Breaking: `gligabao_pipelines` is now `gligabao_worker`** (binary `build/gligabao_worker`, source `cmd/gligabao_worker/`, docs `docs/worker_binary.md`). The default `--user` is now `worker` (was `pipelines`): pass `--user pipelines` to keep using an existing knowledge base.
- **The worker works only on PostgreSQL and a remote vector store (Pinecone or S3 Vectors)**, the ones of the main gligabao instance, so it needs no syncing. A config that selects `sqlite` or `chromem` is refused (exit code 2). Without `--config`, it uses PostgreSQL from `POSTGRES_DSN`, and S3 Vectors if `S3_VECTORS_BUCKET` is set, else Pinecone.

### Removed
- SQLite and the chromem vector store from the worker, with the flags `--db` and `--vector-dir` and the variable `GLIGABAO_DB`.
- The `--export` flag of the worker (the archive of the newly extracted data that was then loaded into the main instance).

## [0.183.1] - 2026-11-11

### Added
- Docs: `docs/remember/remember-data-access.md` lists what each stage of the `remember` pipeline reads from and writes to the database and the vector store.

### Changed
- Docs: the `remember` pages moved to `docs/remember/` (`remember.md`, `remember-manager.md`, `remember-data-access.md`); every link and code comment that points at them was updated.
- Docs: `docs/query.md` moved to `docs/query/query.md`, with its links and code comments updated.

## [0.183.0] - 2026-11-12

### Changed
- **Breaking: `gligabao_lambda` is now `gligabao_pipelines`, and it only runs the `remember` and `query` pipelines.** The binary is `build/gligabao_pipelines` (source `cmd/gligabao_pipelines/`, docs `docs/pipelines_binary.md`, `--export` archives name it as their source). The default `--user` is now `pipelines` (was `lambda`): pass `--user lambda` to keep using an existing knowledge base.

### Removed
- The `research` command of the binary and its flags (`--agent`, `--agent-defs-dir`, `--model`, `--max-steps`, `--max-cost-usd`). Use `gligabao_agent` or the server for research. The research tables are no longer created by this binary, and the research manager is not linked into it.

## [0.182.3] - 2026-11-12

### Changed
- Internal refactor, no change in behaviour: the packages `internal/agent_memory` and `internal/agent_defs` moved to `internal/agent/agent_memory` and `internal/agent/agent_defs` (the package names are unchanged). The docs name the new path.

## [0.182.2] - 2026-11-12

### Fixed
- **Docs: a broken anchor.** The link to the investigative-loop section of the agent definitions in `docs/agents/research.md` now points at `#loop-and-investigate-the-investigative-loop`.

## [0.182.1] - 2026-11-12

### Added
- **Docs: influences of the deep-research loop.** New page `docs/agents/deep-research-loop-influences.md` summarizing the systems that separate a question frontier from a knowledge workspace (Stanford STORM, LangChain Open Deep Research, DualGraph, GPT-Researcher), what they share and how they map to the loop.

## [0.182.0] - 2026-11-12

### Added
- **Notes of the investigative loop in S3.** New server config `research_notes_s3_bucket` (also `RESEARCH_NOTES_S3_BUCKET`), with `research_notes_s3_region` and `research_notes_s3_prefix` (default `investigative_notes`). When the bucket is set, every write of a notes file is also put to `s3://<bucket>/<prefix>/<user>/notes_<user>_<run>_<notes_id>.md` (one research bucket common to all the research agents, a subdirectory per user), and a notes file missing locally is read back from the bucket. The local file stays the working copy; a failed S3 write is logged and does not stop the run. Off by default. New file `internal/agent_research/investigate/notes_s3.go` (AWS SDK `service/s3`).

## [0.181.0] - 2026-11-11

### Added
- **The investigative research loop (stage 2 of the deep-research loop).** An agent definition with `loop = "investigative"` runs the [deep-research loop](docs/agents/deep-research-loop.md): an exploration phase on the question frontier (the loop selects the next question, the model searches, reads, extracts into the notes, challenges its claims and resolves questions) and a separate synthesis phase that writes the report from the notes and the frontier, with no search tools, ended by `finalize_report`. The prompt of every turn is rebuilt from the task, the notes, the frontier summary and the last `keep_turns` (2) turns, so a run can have many more turns than `max_steps`: results above `extraction_threshold` (4000 characters) force an extraction turn (notes tools only), uncommitted results are never dropped, the notes are consolidated when over `notes_max_tokens`, and a missing notes file is rebuilt from its latest stored version (`restore`). `finish_exploration` and `finalize_report` run the exploration and finalization gates in code and return what is missing. Circuit-breakers (turns, tokens, cost) are checked before every model call: in exploration a breaker moves the run to synthesis with a note of the cut and the open questions as gaps (the run is not failed); a `synthesis_reserve` (15%) of each limit is not spendable by exploration; a breaker that fires in synthesis fails the run and names it; the last turn is forced to `finalize_report`. **`loop = "simple"` is still the default and its behaviour is unchanged** (a golden test on its first request). New package files in `internal/agent_research/investigate/` (`loop_state.go`, `prompt.go`, `evict.go`, `gates.go`, `breakers.go`, `finish_tools.go`, `loop.go`) and `internal/agent_research/investigative.go`.
- **Knobs.** `loop` and an `[investigate]` table in the agent definition (`max_iterations` 60, `max_total_tokens`, `synthesis_reserve`, `max_depth`, `max_attempts`, `max_questions`, `keep_turns`, `extraction_threshold`, `notes_max_tokens`, `min_sources`, `min_domains`, `min_independent_sources`, `min_challenges`, `max_challenges_per_target`, `gate_priority`, `max_reopens`, `max_parallel`) and an `investigate` object in `POST /v1/gb/research` that overrides it. They are an error with the simple loop (not a silent no-op); `max_steps` is an error with the investigative loop (`max_iterations` replaces it) and so are `[spawn] enabled` and `runner: "modal"`.
- **`gb_agent_research_runs.phase` and `stop_reason`** (`''` for the simple loop and for runs made before): `exploration`/`synthesis`, and `finalized`, `frontier_exhausted`, `breaker:iterations`, `breaker:tokens`, `breaker:cost`. Added to existing databases on start (`ALTER`, SQLite `Upgrade` list and `upgrade_columns.sql`) and in both `schema.sql`; `Store.SetPhase` writes them. New research states: `planning`, `selecting`, `extracting`, `verifying`, `challenging`, `consolidating`, `synthesizing`.
- **`fetch_page`** is the name of `fetch_url` for the investigative loop (same tool, same result; the simple loop keeps `fetch_url`). Every search, page read and query made for a question is logged in `gb_agent_frontier_attempts` and the search of a challenge is linked to it.
- **Observability.** The ATIF trajectory of an investigative run has one step per model call with the turn, kind, state, phase and question id; `docs/agents/research.md` has an example SQL query for the frontier tree, the transition history, challenges per target and strategy, the outcome distribution, the effects of challenges, the notes at each write and the stop reasons (tested on SQLite).

### Changed
- `steps` of an investigative run counts turns (model calls); its limit is `max_iterations`.
- `resolve_question(reason)` stores the reason with the answer (`(reason: ...)`), so that the exploration gate can see it.
- `research_notes_dir` is now used: the investigative loop writes its notes files there.

## [0.180.0] - 2026-11-11

### Added
- **State, storage and tools of the deep-research loop (stage 1; the loop is not connected yet).** New package `internal/agent_research/investigate`: the question frontier, the notes (claims, datapoints, sources, contradictions, assumptions), the claim ledger with its `VERIFIED` rule and the challenges (adversarial queries) as immutable values with pure transitions (`Add`, `Select`, `Resolve`, `Retry`, `Reopen`, `SetPriority`, `PruneBranch`, `Reblock`, `Append`, `Update`, `Open`, `Close`, ...), the compact frontier `Summary`, a status-change log (one transition per change, the latest always equals the status), a parser and renderer of the fixed `notes.md` grammar, and 15 tools (`frontier_next`, `frontier_view`, `add_question`, `retry_question`, `resolve_question`, `reopen_question`, `set_priority`, `prune_branch`, `notes_read`, `notes_append`, `notes_update`, `notes_scratch`, `challenge`, `record_challenge_result`, `challenges_view`) in a registry (`InvestigativeRegistry`) that no agent definition uses. The tools return effects; an effect layer (`Execute`, `Session`) runs them in one store transaction, and the notes file is written after the commit (temp file and rename). Design defaults are Go constants (`DefaultLimits`).
- **Ten new tables** in both backends: `gb_agent_frontier_questions`, `gb_agent_frontier_deps`, `gb_agent_frontier_attempts`, `gb_agent_frontier_transitions`, `gb_agent_sources`, `gb_agent_claims`, `gb_agent_claim_sources`, `gb_agent_challenges`, `gb_agent_challenge_sources` and `gb_agent_notes_versions` (created on start, see `docs/listings/db-tables.md`), with the store (`NewInvestigateStore` in `db/sqlite` and `db/postgres`).
- **`gb_agent_research_runs.notes_id`** (random 128-bit id, 32 hex characters, made when a run is created) for the name of the notes file; runs made before have `''` and no notes file. It is added to existing databases on start (`ALTER`, SQLite `Upgrade` list and `upgrade_columns.sql`).
- **`research_notes_dir`** (server config; default a `research_notes` directory next to the binary, a relative path is relative to the config file): the directory of the notes files `notes_<user>_<run>_<notes_id>.md`. Nothing writes there until the loop is connected.

## [0.179.2] - 2026-11-11

### Fixed
- **Broken links after the docs reorganization.** Links in the docs, the README and the roadmap that pointed at the moved pages (`docs/agents/` and `docs/temporal/`) now point at the new paths, and one anchor (`graph.md#entities`) is fixed. Comments, help text and the build config that named the old paths now name the new ones. Older changelog entries keep their original links.

## [0.179.1] - 2026-11-11

### Changed
- **Docs reorganized.** The agent pages moved into `docs/agents/` (`agent-defs.md`, `agent-scheduler.md`, `research.md`, `subagents.md`) and the temporal pages into `docs/temporal/` (`temporal.md`, `temporal-edge-cases.md`). Some links in other pages still point to the old paths.
- **Design and implementation plans for the deep-research loop.** New `docs/agents/deep-research-loop.md` (frontier, notes, challenges, two-phase research, schema), split into two implementation stages: `docs/agents/deep-research-loop-stage-1.md` (state, storage and tools, no loop change) and `docs/agents/deep-research-loop-stage-2.md` (the investigative loop, gates, breakers, observability and evals). Not implemented yet.

## [0.179.0] - 2026-11-08

### Added
- **Amazon S3 vector buckets as a vector store.** `vector_store = "s3vectors"` keeps the embeddings in an S3 vector bucket, next to the local `chromem` store and `pinecone`. New settings `s3_vectors_bucket` (required, the bucket must exist), `s3_vectors_region` and `s3_vectors_prefix` (also `S3_VECTORS_BUCKET`, `S3_VECTORS_REGION`, `S3_VECTORS_PREFIX`); credentials come from the standard AWS chain. Datasets are separated like subdirectories of the bucket: each vector dataset is one index named `<prefix>.<dataset>`, so deployments can share a bucket by prefix. The wrapper is `vector.S3Vectors` (`internal/db/vector/s3vectors.go`). See `docs/s3-vectors.md`.

## [0.178.0] - 2026-11-06

### Added
- **Top classes in the Go API: `KnowledgeDataset.TopClasses(ctx, n)`.** The knowledge dataset a `ClassifyingTrainingHook` gets (and the `TrainingDataset` that embeds it) can now answer the same question as `GET /v1/gb/datasets/{name}/classes`, in process and with no HTTP call: the `n` classes most given to the artifact graphs of the whole dataset (also the graphs a hook filters out), as `[]gligabao.ClassCount` (`Class`, `Count`), most frequent first. It returns an error on a dataset that gligabao did not load.

## [0.177.0] - 2026-11-06

### Added
- **Top classes of a dataset: `GET /v1/gb/datasets/{name}/classes?n=N`.** Returns the N classes most given to the artifact graphs (the subgraphs deduced from each artifact) over the whole dataset, most frequent first, each with the number of artifacts it was given to (`n` defaults to 10, at most 1000). It reads `gb_artifact_classes` only and makes no LLM call; meant to find the classes of interest of a dataset (fixed classifiers, analytics).

## [0.176.0] - 2026-11-05

### Changed
- **Graph classification is on by default.** `POST /v1/gb/remember` now classifies the graph of each artifact of a text (`classify_graph`) unless the request sends `classify_graph: false`; it costs one more LLM call (the `classify_graph` stage, advisory) per artifact. `graph_classes` alone now turns it on (before it was a `400` without `classify_graph: true`); it is a `400` with `classify_graph: false`. An image is never classified, and the eval endpoint (`/v1/gb/eval/remember`) keeps `false` as its default. The Go client's `RememberRequest.ClassifyGraph` is now a `*bool`; in the Python client `classify_graph` is `None` (server default) unless set.
- **`graph_classes` makes the LLM pick the closest class.** When a `remember` request restricts the classes (`graph_classes`, with `classify_graph`), the classification prompt now tells the LLM to choose exactly one of them, the one that fits the graph closest, and only the first class of its answer is kept (so one class per graph). Without `graph_classes` nothing changes: the LLM chooses freely, one to three classes. The docs say what the classifier sees (the graph of each artifact, not the raw text).

## [0.175.0] - 2026-11-04

### Changed
- **The stages of a remember run are rows, not columns.** The table `gb_remember_runs` no longer has the four columns (`<stage>_status`, `<stage>_error`, `<stage>_started_at`, `<stage>_finished_at`) and the `<stage>_inference_ids` of each stage. Its stages are in the new table `gb_remember_run_stages`: one row per stage of a run, keyed by `run_id` and `stage_type` (the name of the stage), with `status`, `error`, `started_at`, `finished_at` and `inference_ids` (the JSON list of the inferences of the stage, `[]` for a stage that runs no model). A new stage is a new `stage_type`, so the schema no longer changes when a stage is added. The run's own columns (`status`, `error`, `started_at`, `finished_at`, ...) are unchanged, and so is the API and the JSON of a run. SQLite and PostgreSQL. There is no migration: an existing database has to be recreated. The archive import (`dbimport`) reads the new table; `gb_query_runs` keeps its per-stage columns for now.

## [0.174.2] - 2026-11-04

### Changed
- **The database schema is in `.sql` files.** The `CREATE TABLE` statements (and their comments) that were Go strings in the `db_schema.go` / `schema.go` files of each backend are now plain SQL files next to them, embedded into the binary with `go:embed` (`schema.sql` for each of `internal/db/relational`, `internal/db/graph`, `internal/training/db`, `internal/evals/db`, `internal/training_audits/db` and `internal/agent_research/db`, in `sqlite/` and `postgres/`; `schema_remember_runs.sql` and `schema_query_runs.sql` for the run tables; the PostGIS / R*Tree geo index in `optional_geo_index.sql`; the upgrades of older research-agent databases in `upgrade_*.sql`). The tables of `gb_remember_runs` and `gb_query_runs` are now written out in full instead of being generated from the stage lists; a test (`schema_test.go`) checks them against `model.RememberStages` and `model.QueryStages`. The SQL itself is unchanged: a fresh SQLite database has the same tables as before. No behaviour change.

## [0.174.1] - 2026-11-03

### Changed
- **Docs in code: the `gb-user-id` header.** The comments where the header is set and read now say that it is inbound only: it is never written to the response (the end-user does not get it back) and not copied to downstream calls. No behaviour change.

## [0.174.0] - 2026-11-03

### Added
- **`GET /v1/gb/status`: a status endpoint.** It answers the version and commit of gligabao (as `GET /version` does), `status` (`ok`, or `unavailable` with HTTP `503` when the database does not answer), `db` (`ok` or `unavailable`), `sidecar_up` (a live check of the sidecar, as the admin UI's badge) and `sidecar_active` (whether a sidecar is configured for this server). `commit` is the full git hash the binary was built from (`+dirty` is not appended; `gligabao.commit` has the short one). A sidecar that is down is reported but does not change `status`. It is part of the API, so it is also served when gligabao is mounted into a host (see `Mount`).

## [0.173.0] - 2026-11-03

### Added
- **`gligabao_lambda`: one `remember`, `query` or `research` per process, no server.** A new small static binary (`cmd/gligabao_lambda`, built by `./run_build.sh` as `build/gligabao_lambda`) for places that start for one job and are thrown away, such as an AWS Lambda. `gligabao_lambda remember TEXT|-`, `query QUESTION|-` and `research TOPIC|-` open the databases in process (SQLite and the chromem vector store, or PostgreSQL / Pinecone with `--config`), run the operation, close the databases and exit; there is no daemon, HTTP API or admin UI, and nothing else needs to run. `remember` waits until the text is absorbed, so it is stored when the process ends. Flags: `--db` (or `$GLIGABAO_DB`; its directory is created if missing), `--vector-dir`, `--user`, `--dataset`, `--timeout`, `--json`, `--verbose`, `--config`, `--export FILE` (the whole local state in one archive, also if the operation failed), and per command `--kind`, `--at`, `--session` (remember), `--session` (query), `--agent`, `--agent-defs-dir`, `--model`, `--max-steps`, `--max-cost-usd` (research). The result goes to stdout, logs and totals to stderr; exit code `0` ok, `1` the operation failed, `2` bad input or setup. Getting the SQLite file and the vector directory in before the run and out after it is the caller's job. Details: [docs/lambda.md](docs/lambda.md).

## [0.172.1] - 2026-11-03

### Changed
- **Docs: the agent scheduler.** New page [docs/agent-scheduler.md](docs/agent-scheduler.md) explains how the server starts agents on their CRON `[schedule]` (the loop, the skip while the previous run works, what is not remembered across restarts). A roadmap note, [docs/roadmap/agent-scheduler-lock.md](docs/roadmap/agent-scheduler-lock.md), records that several servers on one database each start their own runs and that a Postgres lock is needed.

## [0.172.0] - 2026-11-03

### Added
- **Export a dataset as a git repository.** `GET /v1/gb/datasets/{name}/git` returns a `tar.gz` with a bare git repository whose history is the dataset's: one commit per `remember` call, dated with the call's creation time, that adds the text (chunks, summaries, web searches and observations under it), the new entities and the new facts as Markdown files, and edits the files of facts the call confirmed, ended or invalidated (from the edge events), so `git log -p edges/` is the history of the facts. The commit message says what the call did (`+2 entities, +3 edges, 1 facts changed`) and carries the artifact ID, kind, session and `valid_at`. The output is deterministic (the same dataset gives the same commit IDs), needs no `git` binary on the server, and reads the databases only. Entity descriptions are only approximate (no history is stored); timeseries, geo, images and embeddings are not exported. `gligabao dataset git NAME [DIR]` downloads and unpacks it. Details: [docs/git-export.md](docs/git-export.md). New package `internal/memory/memory_gitexport`, `memory.LoadGitExport`, `datasets.Git`.
- **The git export has the graph classes and the run logs.** In `GET /v1/gb/datasets/{name}/git` (and `gligabao dataset git`), the classes of the `classify_graph` stage are the `classes` of the front matter of their artifact. The log of each remember call (parameters, stages with their status and the models, tokens and cost of their LLM calls, and the stage outputs) is `runs/remember/<run id>.json` in the call's commit, which gets a `Remember-Run-Id` trailer. Each query is a commit of its own, `query #<id>: <question>`, that adds `runs/query/<run id>.json` and changes nothing else; a remember call that stored no artifact is a commit of its own too. Commits are in time order. The runs of an earlier deleted dataset of the same name, and of other users, are not included. Details: [docs/git-export.md](docs/git-export.md#run-logs). New `memory_gitexport.RememberRunLog` and `QueryRunLog`, and `Input.Classes`, `Input.RememberRuns`, `Input.QueryRuns`.

## [0.170.0] - 2026-11-03

### Added
- **Agent definitions can run on a CRON schedule.** A new `[schedule]` section (`cron`, `timezone`, `topic`, `user`, `paused`) makes the server start a research with that agent every time the expression matches: five fields (`30 7 * * 1-5`) with lists, ranges, steps, month and day names, or a macro (`@hourly`, `@daily`, `@weekly`, `@monthly`, `@yearly`). The expression is read in `timezone` (default UTC); `topic` is a template with `{{.Date}}` and `{{.Time}}`; the runs belong to `user` (default `scheduler`). A run is skipped while the previous scheduled run of the same agent still works, and times the server was down are not caught up. A schedule that runs more often than every 5 minutes, never matches, has an unknown time zone, or lacks `cron` or `topic` stops the server at startup, like any other invalid definition. The schedule is not part of `agent_hash`. `GET /v1/gb/research/agents` shows `schedule` with the next run. `build/agent_defs/news_scanner.toml` has a paused example. Details: [docs/agent-defs.md](docs/agent-defs.md#schedule-running-on-a-schedule). New `agent_defs.ParseCron`, `agent_defs.Schedule` and `agent_research.Manager.RunSchedules`.

## [0.169.0] - 2026-11-02

### Removed
- **Message passing between agents.** Sub-agents can no longer message their siblings: the tools `send_message`, `read_messages` and `list_siblings`, the sibling prompt, the `messaging` run state and the `Messenger` (channel inboxes) are gone. A sub-agent now only gets its task, works alone and hands its report to its parent (`spawn_subagent` / `wait_subagents` are unchanged). The `[spawn] messaging` key of agent definitions is removed too: a definition that still sets it is rejected as an unknown key, so delete the line (`build/agent_defs/news_scanner.toml` already has). `waiting` is now only for `wait_subagents`.

## [0.168.0] - 2026-11-02

### Added
- **Agent definitions: research agents are now described by TOML or JSON files.** A definition sets an agent's `name`, `version`, `description`, system prompt (inline or a Markdown file), `model`, `max_steps`, `max_tokens`, `tools` (`web_search`, `fetch_url`), skills, search preferences, knowledge-base access, cost caps, and when and which sub-agents it starts. The files are read once when the server starts from the `agent_defs/` directory next to the binary (`agent_defs_dir` in `gligabao.toml`, `serve --agent-defs-dir`, `ServeOptions.AgentDefsDir`), so they can be versioned with git. A file that is not valid stops the server, with every problem of every file in one error (unknown keys, missing prompt or skill files, paths that leave the directory, unknown tools, roles that point nowhere or loop, limits over their ceilings). One file per name; `version` is metadata. A built-in `default` definition is today's research agent (a file called `default` replaces it). Examples are in `build/agent_defs/`. Details: [docs/agent-defs.md](docs/agent-defs.md). New package `internal/agent_defs`; `agent.FromDef` builds the agent of a definition.
- **Choosing the agent.** `POST /v1/gb/research` (and the MCP tool `research_start`, `gligabao research start --agent`, `gligabao_agent --agent`) take `agent` (default `default`) and `agent_version` (a constraint such as `1.2.0`, `>=1.0`, `^1.2`; a mismatch is a `400`). New `GET /v1/gb/research/agents` and `gligabao research agents` list the definitions. Every run records `agent_name`, `agent_version` and `agent_hash` (SHA-256 of the resolved content); the three columns are added to `gb_agent_research_runs` when the server starts. The ATIF trajectory names the agent `gligabao-<name>` with its version.
- **Skills.** `skills = ["citation_style"]` loads `agent_defs/skills/citation_style.md` into the agent's system prompt (a missing file is a warning; `required_skills` makes it an error).
- **`[search]`**: `allowed_domains` / `blocked_domains` (enforced: web_search sends them to Anthropic's tool, fetch_url checks every URL and redirect), `preferred_domains`, `recency`, `language`, `instructions` (told to the agent), `location` (web_search's `user_location`), `max_uses_per_call`, `max_calls`, and `[search.fetch]` (`allowed_domains`, `blocked_domains`, `max_page_chars`, `max_calls`).
- **`[knowledge]`**: `access` (`read_write`, `read_only`, `none`) decides the `query` and `remember` tools, `dataset` and `dataset_locked`, `query_first`, `instructions`.
- **Cost caps.** `[limits] max_cost_usd` (one agent) and `max_tree_cost_usd` (the whole research, sub-agents included; the root's definition counts); `max_cost_usd` in the request (`--max-cost`, `--max-cost-usd`) and `research_max_cost_usd` in `gligabao.toml` (a ceiling for the server) can only lower them. When a cap is reached the agent's next model call is its last (no tools, it is told to write the report), no more sub-agents can be started, and **the report ends with a note that it was stopped early because of the cost cap**. In Modal the server also ends a job that reports a cost 25% over the cap. New `agent.Agent.OutOfBudget` hook and `Result.OutOfBudget`.
- **Sub-agent roles.** `[[spawn.roles]]` say which definition each kind of sub-agent runs and when it starts: `on_demand` (the model chooses the role in `spawn_subagent`, guided by the role's `when`) or `on_start` (the runtime starts it before the parent's first model call, with a task from `task_template`). Limits per role (`max_instances`, `max_steps`, `max_steps_limit`) and per definition (`spawn.max_depth`, `max_per_agent`, `max_per_tree`, which can only lower the ceilings). A sub-agent runs on the model of its own definition, else its parent's (the parent cannot choose it).
- **Modal.** The server sends the chosen definition and the ones its roles start to the container as a bundle (`agent`, `agent_bundle`, `max_cost_usd` in `POST /research/job_start`; `gligabao_agent --agent-bundle FILE`); the hashes are checked.
- `gligabao_agent`: new flags `--agent`, `--agent-defs-dir`, `--agent-bundle`, `--max-cost-usd`.

### Changed
- `max_steps` and `model` of a research now default to those of the agent's definition (20 steps and the server's model for `default`, as before). `gligabao_agent --max-steps` defaults to 0, which means the agent's.
- `agent.Team.Spawn` takes the `role` as its first argument after the context; `agent.TeamTools` has `Wait`, `Roles` and `Prompt`; `fetch_url` and `web_search` are built from the settings of a definition. The limits `MaxSubagentDepth`, `MaxSubagentsPerAgent`, `MaxSubagentsPerTree` and `MaxMaxSteps` of `agent_research` are now aliases of the ceilings in `internal/agent_defs`.

## [0.167.0] - 2026-11-02

### Added
- **What an agent learns in Modal now comes back to the server that started it.** A research run with the `modal` runner used to lose everything the agent remembered when its container ended (its knowledge base, its model-call log, its embeddings). The container now starts the agent with `--export` (0.166.0) and hands the archive back with the final event of the job, also for a job that failed or was stopped; the server downloads it and **loads it into its own databases**, as the new state `importing` of the run, before the run ends (so when the run says `completed`, the knowledge is in). A failed download (it is tried 3 times, and checked against the size and SHA-256 the job reported) or import does not change how the run ends: the report is the result, and the `importing` state carries the error.
- **How it is loaded** (package `internal/db/dbimport`, one transaction for the rows of the relational database): the datasets are matched by name under the user that started the research (created if missing; a dataset that was deleted in the container is left out) and every `user_id` becomes that user's. Entities and time series are **merged** into those the dataset already has (an entity by name and type, a series by provider, key and field): the stored row is kept and what the agent found about it (the artifacts and facts that mention it, its place, the new points of the series, whose summary is recomputed) is added. The artifacts, facts, classes, images (rows and files), the model calls with their costs (`gb_inferences`, `gb_models`), the remember and query runs with their stage outputs and the log of what went into prompts are added with new IDs, every reference remapped (also the IDs inside the `*_inference_ids` and `params` of the pipeline runs). The embeddings go to the server's vector store under the new IDs (and with the IDs in their metadata mapped); the vector of an entity that was merged is not copied over the stored one, and vectors are only copied when the embedding size is the server's. The image files go to the directory of the dataset they now belong to.
- **The sub-agents of a research in Modal are now runs of their own on the server**: the runs of the agents under the main one (with their states, reports and costs) are imported as children of the server's run (`GET /v1/gb/research?parent_id=` lists them; the main agent's own run and states are the server's, recorded from the events, and are not duplicated). A sub-agent that was still working when the container ended is imported as `failed`. The sessions `research-<id>` of what each agent remembered (artifacts, entities, facts, remember and query runs) are renamed to the IDs the runs have on the server, so **provenance and the temporal plot of the admin UI now work for a research in Modal** as for a local one.
- **Sidecar:** new route `GET /research/job_export?job_id=` (forwarded to the Modal app) streams the archive of a job (`404` if it has none). The container stores the file in the job's event log (the Modal Dict) in 4 MiB chunks, before the final event of the job, which has an `export` field (`bytes`, `sha256`); a file over 256 MiB is not stored (a `log` event says so). The sidecar tests and the Go client (`DownloadResearchExport`, `ResearchEvent.Export`) cover it.
- Internal: package `internal/db/dbimport` (`Import(ctx, *dbexport.Reader, Target, Options) (*Result, error)`); `agent_research.Importer` and `Manager.UseImporter` (implemented by `internal/sys/server` over the server's databases), `agent_research.Remote.Export`, `RemoteEvent.Export`, `core.StateImporting`; `EventLog.put_export` / `export_meta` / `read_export_chunk` in `sidecar/ai_train/ai_train_core/event_log.py`. `TestMinimalDependencies` now also keeps `internal/db/dbimport` out of `gligabao_agent`.

### Changed
- The Modal function now passes `--export` to the binary. If the research ended with a report but the binary exits with an error because the export could not be written, the job is `completed` with that report (it used to be reported as failed, losing the report); a `log` event says the export is missing.
- The research agents of the `modal` runner still work with a knowledge base of their own while they run (empty at the start: it is not a copy of the user's), but it is no longer lost: see above. The `dataset` option of a research now names the dataset the knowledge lands in for a `modal` run too.

## [0.166.0] - 2026-11-02

### Added
- **`gligabao_agent --export FILE` writes what the agent has locally to one archive file.** An agent that runs where its storage is thrown away (in Modal the container, its SQLite file and its Chromem vector store are gone when it ends) can now hand its state over: after the research, also if it failed or was stopped, the file has the whole SQLite database (the knowledge base: artifacts, entities, facts, places, images, timeseries; the runs of the agent and its sub-agents with their states and reports; the model calls and their costs; the remember runs), every embedding of the Chromem vector store with its metadata, the image files, and the ATIF trajectory of the research (`extra/trajectory.json`). Only what is local is exported: with PostgreSQL the tables are not, and with Pinecone the vectors are not, because those servers persist their data themselves; the archive says what it left out (`skipped` in the manifest) and so does the agent (stderr and the `skipped` list of the `export` object of `--json`). The agent says what it wrote on stderr, `--json` has an `export` object (path, bytes, tables, rows, vectors, images, skipped), and a failed export makes the agent exit with code 1. Nothing changes without the flag. Wiring it into the Modal runner and merging the archive into the server's databases are not part of this change.
- **The archive is made to be iterated over and loaded elsewhere.** It is a ZIP file (every language reads it, and the manifest can be read without going through the data) with `manifest.json`, one `tables/<table>.jsonl` per table (one JSON object per row, in primary-key order; the empty tables too), one `vectors/<dataset>.jsonl` per vector dataset (`{"id", "values", "metadata"}` per line, in ID order) and the files of the image directory under `images/`. The manifest lists the tables parents first, with the columns and their types, the primary key and the foreign keys of each, so a loader can remap the IDs without knowing the schema; it says which gligabao dataset and index each vector dataset is (`dataset-<id>-<index>`), and the backend, vector store and embedding size the archive comes from. Only the `gb_` tables are in it; the R*Tree of the geo index is rebuilt by the database that loads the rows.
- Internal: package `internal/db/dbexport` (`Write`/`WriteFile` to write an archive, `Open`/`NewReader` and `Reader.Rows`, `Reader.Vectors`, `Reader.Images`, `Reader.Extra` to read one, the format in its package documentation); `vector.Exporter` (`Datasets` and `Export`, implemented by `Chromem` only); `memory_dataset.ParseVectorDataset`, the inverse of `VectorDataset`.

## [0.165.0] - 2026-11-02

### Added
- **A research agent can now run in Modal instead of in the server.** A research has a **runner**: `local` (the default, in the server's process, as before) or `modal` (the `gligabao_agent` binary, with its sub-agents, in a Modal container, started through the sidecar the way training jobs are). Pick it when you start the agent: `"runner": "modal"` in `POST /v1/gb/research` (and the admin UI's `POST /v1/gb/admin/api/research`), `runner` in the MCP tool `research_start`, `gligabao research start ... --runner modal`, or the new **Where it runs** choice of the admin UI's start dialog. Without it nothing changes. A bad value is a `400`. Runs have a new `runner` field (REST, admin UI details) and a `runner` column in `gb_agent_research_runs` (added to existing SQLite and PostgreSQL databases on start; old runs are `local`).
- A run in Modal is recorded like any other: the server follows the job's event stream and writes the states the agents enter (the sub-agents' ones named in the detail, `[worker] ...`), the usage of the whole tree of agents (live) and the report. Stopping it from the admin UI cancels the job in Modal (the run ends as `stopped`); a server that stops cancels it too. Differences: the knowledge base the agents work with is the container's own (empty, and gone with it), the sub-agents are not runs of their own on the server, the keys are those of the Modal secret `SIDECAR_AGENT_SECRET`, and the jobs are not followed again after a server restart. See `docs/research.md`.
- **Sidecar:** new routes `POST /research/job_start`, `GET /research/job_events` (SSE) and `POST /research/job_cancel`, forwarded to the Modal app like the training ones, which run a new Modal function `run_agent` (`sidecar/ai_train/ai_train_core/agent_run.py`) in a CPU container that has the Linux `gligabao_agent` binary baked in. It reports to a job event log with the same protocol, watchdog and cancel flag as training jobs. New settings: `SIDECAR_AGENT_BINARY` (the binary baked into the image, found by default), `SIDECAR_AGENT_SECRET` (a Modal secret with `ANTHROPIC_API_KEY` and `OPENAI_API_KEY`), `SIDECAR_AGENT_TIMEOUT_S` (default 1800). A Modal app deployed without the binary has no agent: starting a `modal` research answers `503` and says to build it and deploy again. `modal run app.py --action agent --prompt "..."` runs the agent by hand.
- `gligabao_agent --events` writes the progress to stderr as JSON lines (`state` of every agent, `usage` of the tree): the protocol the Modal function reads. Not together with `--verbose`.
- `./run_build.sh` also builds `build/gligabao_agent_linux_amd64` (static Linux x86-64, whatever the host), and `Dockerfile.sidecar` builds it in a Go stage and puts it next to `ai_train/`, so the sidecar can deploy the agent.
- Internal: `agent_research.Manager.UseRemote` and the `agent_research.Remote` interface (implemented over the sidecar client in `internal/sys/server`); `sidecar.Client` has `StartResearchJob`, `CancelResearchJob` and `StreamResearchJobEvents`; `providers.ImageSpec` can bake single files and environment variables into an image.

### Changed
- The server no longer needs an Anthropic key to start a research with the `modal` runner (the keys are the Modal secret's); a `local` research still answers `503` without one. Options are now checked before the key, so a bad request is a `400` even without a key.

## [0.164.0] - 2026-11-02

### Added
- **The agent (`internal/agent`) can record a run as an ATIF trajectory**, set up like in `remember` / `query`: it is opt-in (`Agent.Trajectory`, off by default, nothing is recorded without it) and `Run` returns it in `Result.Trajectory`. It has the system prompt and the prompt, then one agent step per model call with its text, the tool calls it asked for (with the model's call IDs and arguments), their results, the model's tokens, cost and latency, and what the tools themselves spent (`tools_usage`, the failed calls in `failed_tool_calls`, the time of each in `tool_latency_ms`). The run's totals (the tools' spending included) and its answer are in the trajectory's `extra.result`. A run that fails also gets a trajectory (returned with the error, the error in its `notes`).
- `Agent.TrajectoryDir` also stores the trajectory as `<trajectory_id>.json` there (`Result.TrajectoryPath`); empty (the default) only returns it, so a Lambda writes nothing. `Agent.Name` names the agent in it (`gligabao-research` for the research agent) and `Agent.SessionID` sets its session ID.
- **The trajectories of a research's sub-agents are merged into the main agent's.** `agent_research.Manager.UseTrajectories(fn)` makes the agents of the researches started from then on record trajectories (off by default). When a research ends, `fn(runID, trajectory)` gets one trajectory, the main agent's, that holds the steps of every sub-agent, at every depth (each sub-agent's own sub-agents are merged into it first). The steps are in the order they started and numbered again, the final metrics are those of all of them, and each step says in its `extra` which agent took it (`agent`, `"main"` or the sub-agent's name; `run_id`, `parent_run_id`, `depth`). The trajectory's `extra.agents` lists the agents with their status, steps, tool calls, tokens and cost. It is also given for a research that failed or was stopped. The session ID is `research-<run id>`.
- `gligabao_agent --atif` adds that trajectory to the `--json` output (`trajectory`), and `--atif-dir DIR` stores it as `<trajectory_id>.json`, also when the research failed. The server, its REST API and the MCP tools do not use it yet.
- Internal: `atif.Trajectory.ComputeFinalMetrics`.

## [0.163.0] - 2026-11-02

### Added
- **`gligabao_agent`, a second binary with the research agent, its sub-agents and the knowledge base, for Lambdas and other stripped-down places** (`cmd/gligabao_agent`), an additional deployment option. It has no server, HTTP API, admin UI, training or evals, but it runs what a research job of the server has, in process: the research manager (the agent with its sub-agents, every run and state recorded in `gb_agent_research_runs` and `gb_agent_research_states`) and the knowledge base (the databases are opened in process: a SQLite file with the chromem vector store next to it, or PostgreSQL/Pinecone with `--config`; the agents use them through `remember` and `query`). `ANTHROPIC_API_KEY=... OPENAI_API_KEY=... gligabao_agent "topic"` (or `-` for stdin) prints the report to stdout (the totals of the whole tree of agents and the logs go to stderr). Flags: `--max-steps`, `--model`, `--timeout`, `--json`, `--verbose` (follows the states of every agent), `--config`, `--db` (or `GLIGABAO_DB`), `--vector-dir`, `--user`, `--dataset`, `--version`. After the research it waits for the text the agents remembered without `sync`, so nothing queued is lost. A test (`TestMinimalDependencies`) keeps the server, API, training and evals out of the binary.
- `./run_build.sh` now builds `build/gligabao_agent` next to `build/gligabao` (pure Go, stripped, with the version of `VERSION`).
- Internal: `agent_research.NewManager` takes options; `agent_research.KeepActiveRuns()` makes it leave the running runs alone instead of marking them failed (the server keeps the default; the binary uses it because the running runs of a shared database are other processes').

### Changed
- Internal: `internal/db.Open` now creates only the tables of the knowledge base; the tables of training, evals, training audits and research runs are created by the new `Config.Schemas` hook, and `internal/db/dbfull.Open` (used by the server and the eval runners) adds all of them, so a server database has the same tables as before.
- Internal: the knowledge base of the research agents (`Memory`, the `remember` and `query` tools' backend) moved from `internal/agent_research` to the new `internal/agent_memory` (`agent_research.Memory` is an alias); a `remember` call that does not wait is now tracked so it can be waited for (`Memory.Drain`). `config.Config.AIPrices` replaces the private conversion of the configured prices.

## [0.162.0] - 2026-11-01

### Changed
- **Breaking: the user comes from the `gb-user-id` header only.** The routes of users (remember, query, datasets, timeseries, ontologies, research, geo/nearby) no longer read `user_id` from the query string or the JSON body at all: the field is gone from the request bodies and anything sent there is ignored. With the `Auth` hook registered the API key is authenticated and the user is the one the hook returns (the header is set to it, whatever the caller sent). Without the hook the request acts as the user in `gb-user-id`, trusted as is; a request without the header gets 400. The `user_id` argument of the MCP tools is unchanged (the tool sends it to the handler as the header); the admin UI query button sends the dataset owner in the header, and the admin API keeps its own `user_id` filters.
- The Go client (`clients/go`) sends the user ID (`WithUserID`, `GLIGABAO_USER`) in the `gb-user-id` header instead of the body (new constant `UserIDHeader`).
- The CLI sends `--user` in the `gb-user-id` header instead of `user_id` in the body or query; a `user_id` in `--json` or in the path of `gligabao api` is ignored by the server.

## [0.161.0] - 2026-11-04

### Added
- **Go client** (`clients/go`, module `github.com/deepblue-phoenix/gligabao/clients/go`, standard library only): `Client.Remember` and `Client.Query` wrap `POST /v1/gb/remember` and `POST /v1/gb/query` with typed requests and responses, an optional API key (`Authorization: Bearer`) or user ID, `GLIGABAO_URL` / `GLIGABAO_API_KEY` / `GLIGABAO_USER` through `NewFromEnv`, and errors as `*gligabao.Error` with the HTTP status.

## [0.160.0] - 2026-11-03

### Added
- **Graph classes** (`classify_graph`): `remember` accepts `classify_graph` (default `false`), which has an LLM classify the graph of each artifact the call stores (the text, or each chunk of a chunked text) in a new `classify_graph` stage that runs once the text is stored. The LLM picks one to three classes (lowercase `snake_case`); `graph_classes` restricts the choice to a list of names (without it the LLM is told the classes the dataset already uses, to reuse them). The stage is advisory: a graph that cannot be classified does not fail the call. The response lists what was stored under `classes`. Also in the Python client (`classify_graph=`, `graph_classes=`). See [docs/remember.md](docs/remember.md#graph-classes).
- **`gb_artifact_classes`**, a table of its own for the classes of artifacts (SQLite and Postgres): one record per class, so an artifact has any number of them, each referencing the run (`inference_id` → `gb_inferences`) of the model call that gave it, so the model, reasoning level, tokens and cost of the call can be fetched later. It is created in existing databases.
- `classify_graph` takes a model (`models`) and a reasoning level (`reasoning`) like the other LLM stages, and has its own stage in the run log and in its outputs (admin UI help included).
- **The classifying training hook gets the classes:** `ArtifactGraph.Classes` (`[]gligabao.ArtifactClass`) holds the class records of each graph, so the hook can train on the classes the LLM gave.

### Changed
- The knowledge evals (`build/evals_knowledge`) set the reasoning of `classify_graph` to `none` too, like every stage.
- Schema: `gb_remember_runs` has the columns of the new stage and `gb_remember_run_stage_outputs` accepts it. There is no migration: an existing database has to be recreated.

## [0.159.0] - 2026-11-03

### Added
- **Classifying training hook** (`ServeOptions.ClassifyingTrainingHook`), a training hook next to the graph embedder (which is for embeddings). `POST /v1/gb/datasets/{name}/training` (body `{"user_id": ...}`) loads the whole dataset, every artifact and the graph that comes with each (its entities and facts), and passes it to the hook as a `KnowledgeDataset`. The hook returns a `TrainingDataset`, which wraps the knowledge dataset (all of it, or a filtered subset) and adds the class of each of its graphs. gligabao checks that the result only contains artifacts and graphs of the dataset and that every graph has a class, and answers with a summary (counts, the class of each graph, how many graphs per class). An error or panic of the hook, or an invalid result, is a `502`. The route exists only when the hook is set. See [docs/hooks.md](docs/hooks.md#classifying-training-hook).
- **Nothing is stored yet:** gligabao only calls the hook and reports what it returned; training on the result, and keeping the training dataset, come next. For now this is the only kind of training hook.

## [0.158.0] - 2026-11-03

### Added
- **Index name for the graph embedder hook.** `remember` and `query` accept an optional `graph_index` field that names the graph embedding index the call is for; the [graph embedder hook](docs/hooks.md#the-index-name) gets it as `GraphEmbedRequest.Index`, so a hook that keeps several indexes (per model, size bin, tenant, ...) knows which one to embed into or search. It is 1-64 letters, digits, `.`, `_` or `-`, starting with a letter or digit; empty means none given and the hook picks its default. `400` if it is malformed, if the server has no graph embedder hook, or (remember) with an `image`. The MCP tools do not carry it yet.

## [0.157.0] - 2026-11-03

### Added
- **Graph embedder hook** (`ServeOptions.GraphEmbedder`): a callback that returns one embedding for a whole graph, meant to connect a custom model that embeds graphs (see [docs/hooks.md](docs/hooks.md#graph-embedder)). `remember` calls it once the graph of the text is fully constructed (with the entities and facts the text yielded, the IDs of the run and the artifact), and `query` calls it once the initial graph context of the question is fetched. An error or panic of the hook is logged and never fails the call; with no hook nothing changes.
- **IMPORTANT: the embeddings are not stored yet.** For now gligabao only invokes the hook and discards the result. They must be stored in the vector store before anything can use them; the places to do it are marked in the code and listed in the docs.

## [0.156.0] - 2026-11-03

### Added
- **Query button in the admin UI.** A big **query** button in the top bar, outside of any view, opens a modal to ask the knowledge base a question from any view: a large question box and pickers for the dataset (of the standard database, any user's), the model and the thinking level. The answer appears in the same modal, with the ID of the query run, which is a link that opens the details of that run. See [docs/query.md](docs/query.md#admin-ui).
- Admin API: `POST /v1/gb/admin/api/query` (the same handler as `POST /v1/gb/query`, without the API key check) and `GET /v1/gb/admin/api/query-options` (the LLM models, the default model and the thinking levels).

## [0.155.0] - 2026-11-02

### Added
- **In-context use in the admin UI.** The [in-context log](docs/remember.md#schema) (0.154.0) is now shown in three ways:
  - The **knowledge graph** view (a dataset's graph, an eval case's graph) writes over every node and edge the number of times it went into the context of an LLM call (nothing for 0; edges as `relation ×N`; nodes are a bit bigger to hold the number). An **in context** menu in the header picks which pipelines are counted (all, `query` only or `remember` only), and the tooltip and the details of a clicked node or fact give both counts.
  - A new **histograms** modal, opened by the new bars button on each dataset of the main view or by the **histograms** button of the graph view, draws a small d3 histogram of the counts per entity and then per edge (how many items were in a context 0, 1, 2, ... times; the bar of the ones that never were is grey), the share that never were, and the ten most used entities and edges with their `query` and `remember` counts.
  - `GET /v1/gb/admin/api/graph` (and the eval case run's graph) now also answer with `in_context`: `entities` and `edges`, each a map from ID to `{query, remember}` (items that never were in a context are absent). The public `GET /v1/gb/datasets/{name}/graph` is unchanged.
- `graph.InContextCounts` (SQLite and PostgreSQL): the counts per item and pipeline of a dataset, grouped in SQL, so a dataset's usage is shown without loading every row of the log.

## [0.154.0] - 2026-11-02

### Added
- **In-context log** of entities and edges, in the new table `gb_graph_in_ctx_counters` (created on start, on SQLite and PostgreSQL): a row **every time** an entity or an edge went into the context of an LLM call, so how often a node or edge came up is the number of its rows. Each row has the time (`created_at`), the `pipeline` (`query` or `remember`, kept apart so that the use of a node while answering a user is not mixed with its use while ingesting), the `stage` that had it in its context and the `run_id` of the run it was part of (`gb_query_runs.id` or `gb_remember_runs.id`, by pipeline), so each use can be traced to a run, and through it to who started the call. The rows show which nodes and edges contribute a lot to what the LLM reasons from, and which hardly do. Every place that puts stored entities or edges into a prompt logs them, right before the call:
  - `query`, stage `query`: everything in the graph the answering LLM is given (the entities and edges around the matched ones, the ones found by similarity, and the geo entities near the places of the question).
  - `query`, stage `evidence_only`: a retrieval-only call (`evidence_only`) calls no LLM, but the entities and edges it returns to the caller are logged too, as the context it hands over.
  - `remember`: the stored facts the `resolve_edges` LLM compares the new ones with (only when it is called), and the entities that the `detect_geo`, `resolve_series` and `web_search` prompts hold; the stage is that of the prompt.
  - An item is logged once per call, however many times it appears in the prompt. A failure to log is itself logged and never fails the call. Nothing shows the log yet (no API or admin UI view).

## [0.153.1] - 2026-11-01

### Changed
- Docs: brought up to date with the admin UI and the refactor of 0.143.4 to 0.153.0. The research agents page (`docs/research.md`) describes the start button, the dock, the temporal plot and the new endpoints; `docs/evals/experiments.md` the re-runs table, the thinking levels of a re-run, the warnings and the new fields of the debug and re-run endpoints; `docs/pipeline.md` the bookmarks and the `remember-run` and `query-run` endpoints; `docs/remember.md` the retry of a model that refuses the thinking level and its warning; `docs/evals/knowledge.md` the cause in the `502` of the eval endpoints and the warnings of a trajectory. The temporal pages, `docs/pipeline.md` and `docs/listings/go-structs.md` name the new package `internal/memory/memory_temporal` and the new structs.

## [0.153.0] - 2026-11-01

### Added
- Admin UI, **temporal plot**: an **Expand** button under the plot makes it wider (the modal takes the whole window and the plot scrolls sideways) and taller; **Collapse** brings it back.
- Admin UI, **temporal plot of an eval case**: a **Checks layer**, shown or hidden with the button at the side of the plot. For each fact the case expects (`expect_edges`) a lane under the stored fact's row shows the expected span next to what was stored, with a teal diamond for each check that held and a magenta one for each that failed (`stored`, `valid_at`, `invalid_at`, `ended`, `superseded`), and a bold magenta stretch for the gap between the expected and the stored time. An expected fact that was never stored gets a row of its own. The colours are not the ones of the facts and the layer is drawn under them, so no dot or line is covered. The tooltip of a lane lists its checks.

## [0.152.1] - 2026-11-01

### Changed
- Admin UI, **Bookmarks** view: the type badge of each bookmark has its own colour (eval case, remember run, query run), the **Saved** column shows a relative time (*5 mins ago*, *3 days ago*; the exact UTC time is in the tooltip), and a long bookmark title is cut with an ellipsis (the whole title is in the tooltip).

## [0.152.0] - 2026-11-01

### Added
- A model that refuses the **thinking level** a call asked for no longer fails the call. When Anthropic answers `400` that the thinking request is not supported (e.g. `"thinking.type.enabled" is not supported for this model. Use "thinking.type.adaptive" and "output_config.effort"...`), the call is retried the way the provider says it takes (adaptive thinking, with the level as its effort), or without thinking when it names none, and the model is remembered for the next calls. A Claude 3 / 3.5 model that is asked for thinking is also reported now, not only silently called without it. The inference records the level the call really ran with (`none` when thinking was dropped).
- The response of such a call carries a **warning** (`ai.Response.Warning`), kept in the `warnings` of the call's ATIF trajectory (and in the `warning` of the step) and shown in the admin UI: the **case modal** of the Evals view has a **Warnings** section, and the trace of the call shows it in the step. `GET .../evals/case_runs/{id}/debug` returns `warnings`.

### Fixed
- Admin UI, **Evals** view: a case that errored because the LLM provider refused a request showed no reason (only a generic `failed to process text`). The eval endpoints (`/v1/gb/eval/remember`, `/v1/gb/eval/query`) now put the cause in their `502` message, and the runner records it without the JSON around it, so the case modal says why the case could not run to the end (e.g. the provider's own error text).

### Changed
- Admin UI, **Evals** view: in the **Re-run this case** section of the case modal, the model and the thinking level of a pipeline are now one under the other in a tight column, one column for **remember** and one for **query**, instead of four fields in a row.

## [0.151.1] - 2026-11-01

### Fixed
- Admin UI, **bookmarks** view: opening a bookmarked eval case now opens only the **case modal**, on top of the bookmarks view. Before, it also opened the run's modal behind it, so closing the case modal left you in the run (the evals view) instead of in the bookmarks view.

### Changed
- Admin UI: the case modal (and the rerun modal) is now independent of the evals view (`admin_ui/src/case_modal.ts`, shared types and helpers in `eval_common.ts`), so any view can open it and closing it leaves you where you were. A rerun still refreshes the run's modal, but only if that one is open.

## [0.151.0] - 2026-11-01

### Added
- Admin UI, **Evals** view: the **Re-run this case** section of the case modal now also lets you pick the **thinking** (reasoning) level, `none`, `low`, `medium` or `high`, for the **remember** pipeline and for the **query**, next to their models (*as it ran* keeps the levels the case run had). As with models, one level per pipeline is used for every LLM stage of it, and it wins over the `reasoning` of the case and of the run. `none` is a choice of its own (no thinking). The Re-runs table, the rerun modal and the rerun's tag show the thinking level next to the model.
- `POST /v1/gb/admin/api/evals/case_runs/{id}/rerun` also takes `remember_reasoning` and `query_reasoning` (each optional; `400` for an unknown level). The rerun's eval run `params` have `remember_reasoning` and `query_reasoning`; `GET .../case_runs/{id}/debug` returns them in `rerun` and in each item of `reruns`, and `rerun_options` has `reasoning`, the levels that can be picked.

## [0.150.0] - 2026-11-04

### Added
- Admin UI, **Evals** view: when a case has been re-run, its case modal shows a **Re-runs** table above the LLM commentary, one row per re-run (including re-runs of re-runs): the model used for the **remember** pipeline and for the **query** (*as it ran* when that pipeline kept its models) and the final pass or fail (the status instead while it has none: running, errored, cancelled). **Open** opens the re-run as a case of its own. The section is not shown when there are none.
- `GET /v1/gb/admin/api/evals/case_runs/{id}/debug` also returns `reruns`: the re-runs of the case run (and of those re-runs), oldest first, each `{case_run_id, of, remember_model, query_model, status, verdict, cost_usd}`; empty when there are none (or when the case run is not in an experiment run).

## [0.149.0] - 2026-10-31

### Added
- Admin UI, **Evals** view: the case modal of a case that has ended has a **Re-run this case with another model** section above the LLM commentary. Pick a model for the **remember** pipeline and/or for the **query** from the LLM models of the price table (the built-in prices plus the `[prices]` of the config; *as it ran* keeps that pipeline's models) and press **Re-run case**. One model per pipeline is enough: it is used for every LLM stage of that pipeline (it wins over the case's own `models`), so stages are not set one by one. Everything else stays as the original run had it.
- The rerun is recorded as a new eval run with that one case, in the experiment run that owns the case run: it is listed with the experiment's runs (tagged *rerun* in the run modal, with the models used), its case run is in the DB list of the experiment, and the experiment run's counts and cost include it. Its `params` say `rerun_of`, `remember_model` and `query_model`. It runs in the background on the server, from the input the case was given the first time.
- A new **rerun modal** opens on top of the case modal and follows the rerun while it runs, then shows its result next to the case run it repeated (models, verdict, cost, duration), its checks, answer, traces, and the graph and temporal plot it built.
- New admin endpoint `POST /v1/gb/admin/api/evals/case_runs/{id}/rerun` with `{"remember_model": "", "query_model": ""}` (each optional): `202` with the new `case_run_id`, `eval_run_id` and `experiment_run_id`; `400` for a model that is not in the price table, `404` for an unknown case run, `409` for a case run that cannot be rerun (it has not ended, its experiment run is still running, its case is gone) or when another rerun is in progress (one at a time), `503` when the server has no LLM.
- `GET /v1/gb/admin/api/evals/case_runs/{id}/debug` also returns `cost_usd`, `started_at`, `finished_at`, `rerun` (when the case run is a rerun) and `rerun_options` (the models a rerun can pick); the case runs of `GET /v1/gb/admin/api/evals/runs/{id}` have `rerun` too.

## [0.148.0] - 2026-11-03

### Added
- Admin UI, **bookmarks**: a **☆ Bookmark** button on an eval case (in the run's case details and in the case modal), on a remember run and on a query run (in the run's details). Once bookmarked the button turns green with black text (★ Bookmarked), with a short fade and a small pop; press it again to remove the bookmark.
- Admin UI, new **bookmarks** view: lists everything bookmarked (filter by type: eval case, remember run, query run), newest first. Click a bookmark to go straight to it: an eval case opens its case modal on top of its run, a run opens in its own modal; the trash icon at the end of a row removes it. Bookmarks are kept in the browser (localStorage), not on the server.
- New admin endpoints `GET /v1/gb/admin/api/remember-run?run_id=<id>[&db=<name>]` and `GET /v1/gb/admin/api/query-run?run_id=<id>[&db=<name>]`: one run (`run`, as an item of the list) with the stage names in order (`stages`); `404` for an unknown run.

## [0.147.0] - 2026-11-02

### Added
- Admin UI, **Research** view: the details modal of an agent has a **Temporal plot** button (next to **Knowledge**) that opens the same temporal plot as a remember run's: what the agent did to the facts over time (created, confirmed, ended, invalidated, superseded). It covers the whole session `research-<run id>`, in whichever dataset the agent remembered, and the sub-agents' sessions too when the agent has any.
- New admin endpoint `GET /v1/gb/admin/api/research/{id}/temporal[?include_subagents=true]` (same `artifacts` and `events` as `GET /v1/gb/admin/api/remember-run-temporal`).

### Changed
- The artifacts of a temporal plot are looked up in the dataset of each event, so a plot can span several datasets.

## [0.146.1] - 2026-11-02

### Fixed
- Admin UI, **Research** view: the details modal of a working agent redraws itself every few seconds, which closed the **States** section and scrolled the modal back to the top. It now stays open and keeps its scroll position.

## [0.146.0] - 2026-11-02

### Added
- Admin UI, **Research** view: a green **start agent** button that starts a deep-research agent. It opens a modal with a tall text box for the task (at most 2000 characters; Ctrl+Enter submits); the agent is started as the user `admin`.
- A block on the right of the screen (fixed, so it stays while the page scrolls) for every research agent that works, with its state, topic, running time and steps. It is green while the agent is healthy (working or completed) and red when it failed, was stopped, or the server cannot be reached. An agent that ends while its block is shown keeps the block (with its final status) until it is dismissed; clicking a block opens the agent's details.
- New admin endpoint `POST /v1/gb/admin/api/research` with `{"topic": "", "user_id": "admin", "max_steps": 20, "model": "", "dataset": ""}` (only `topic` is required): starts an agent like `POST /v1/gb/research` and answers `202` with the agent (`400`, `409` and `503` as there).

## [0.145.0] - 2026-11-01

### Added
- Admin UI, **Research** view (new button in the nav): how many [research agents](docs/research.md) work now, the active agents with a **Stop** button each, and the agents that ended (completed, failed or stopped, filterable). Every row shows the agent's number of sub-agents, its running time (it ticks while the agent works) and how long ago it started (minutes, hours, days or months). The list refreshes itself every few seconds while the view is open.
- Each agent has a **Details** modal: whether it spawned sub-agents (with their reason, status and a link to open or stop each), its parent, its states, and its report. A failed agent has a red **failed** button in its row that opens the error it failed with and the state it failed in.
- Agent provenance: the **Knowledge** button of an agent (or of the details modal) lists what it put in the knowledge base, whichever dataset it went to: the artifacts it stored (texts, chunks, web search results), the entities and the facts (edges) it discovered, and whether it created a fact or only restated one. It can include its sub-agents' (each item says which agent it comes from), open the graph of the dataset, or draw a graph of just what the agent contributed. It is read from the agent's session `research-<run id>`, which the `remember` tool already attached to everything it stores.
- Stopping an agent: a new status `stopped` (with the terminal state `stopped`; `error` says who stopped it). Stopping interrupts the model call or tool of the agent at once, writes no report, and stops its sub-agents too; stopping a sub-agent leaves its parent working (its `wait_subagents` is told it did not finish). The server has no public route for it yet: it is `POST /v1/gb/admin/api/research/{id}/stop`, in the admin UI only.
- New admin endpoints `GET /v1/gb/admin/api/research` (counts by status, and the agents with `status=running|completed|failed|stopped|finished`, `user_id`, `roots_only`, `limit`), `GET /v1/gb/admin/api/research/{id}` (an agent with its states, report, parent and sub-agents), `POST /v1/gb/admin/api/research/{id}/stop` and `GET /v1/gb/admin/api/research/{id}/provenance[?include_subagents=true]`.
- `GET /v1/gb/research?status=stopped` is accepted, like the `research_list` tool and `gligabao research ls --status stopped`.

### Changed
- `gb_agent_research_runs.status` allows `stopped` (SQLite: the table is rebuilt once when the database is opened, keeping the runs, the states and the IDs; Postgres: the CHECK is replaced). No manual migration.
- New store functions: `CountRuns` and `ChildCounts` (research), and `ListArtifactsBySessions`, `ListEntitiesBySessions` and `ListEdgesBySessions` (graph; they read what a session stored, in any dataset).

## [0.144.0] - 2026-11-01

### Added
- Admin UI, **Evals** view: a failed or errored case can be sent to the LLM for a commentary, as the runner's `-commentary` does but without a terminal. Each case has a new button (**Debug & commentary**, or **Case details** for a case that passed) that opens a case modal: on the left the checks that failed and the ones that held, the error and the answer, what the case was given and what its definition expects, and its traces; on the right the LLM's commentary and recommendation (**Ask LLM for commentary**, with the model to use, `claude-sonnet-5-5` by default; **Ask again** adds another). The head of the modal has **Knowledge graph** and **Temporal plot** buttons for the case's dataset, so all the context of a failure and the advice on it are in one place.
- New endpoints `GET /v1/gb/admin/api/evals/case_runs/{id}/debug` (the checks, input, expectations and commentaries of a case run) and `POST /v1/gb/admin/api/evals/case_runs/{id}/commentary` (makes, stores and returns a commentary; it needs the server's LLM, so it answers `503` without an Anthropic API key).
- New table `gb_case_run_commentaries` (SQLite and Postgres; created when the eval database is opened, so existing ones need no migration) keeps the commentaries with their model, tokens and cost; the cost is not part of the case's or the run's cost.
- Roadmap: the feature's entry, in `docs/roadmap/ROADMAP.md`.

### Changed
- The prompt and the LLM call of the eval commentary moved from `internal/evals/knowledge` to a new package `internal/evals/commentary`, shared by the runner and the admin UI. The runner's `-commentary` behaves as before.

## [0.143.4] - 2026-10-31

### Changed
- Refactor, no change in behaviour: the temporal logic of `remember` moved from `internal/memory/memory_remember/temporal.go` and `remember.go` to a new package `internal/memory/memory_temporal`: `ResolveEdges` and `EdgePlan` (duplicates and contradictions, with the resolve prompt), `LoadCandidates` and `MergeCandidates` (the stored facts a call compares with; the search of aliases by similarity stays in `memory_remember` and is passed in as a function), `StoreEdges` (with the invalidation rule and the edge events) and `ApplyReference` / `FixSpan` (the validity span of an extracted edge). Their tests moved with them.

## [0.143.3] - 2026-10-31

### Changed
- Docs: `docs/evals/experiments.md` describes the **View temporal changes** button of an eval case in the admin UI and its endpoint `GET /case_runs/{id}/temporal`; `docs/evals/knowledge.md` mentions the manifest of the `temporal` eval and that every knowledge eval is to have one.

## [0.143.2] - 2026-10-31

### Fixed
- Two evals can now have a case with the same name (for example `temporal` and an eval with the same cases in another directory). Case names only have to be unique within their eval; before, loading the evals failed with `duplicate case name` (knowledge and training evals). A case named alone on the command line (`./run_evals.sh case-name`) that more than one eval has is rejected as ambiguous: add `-eval NAME` (`--eval`) to pick the eval.

## [0.143.1] - 2026-10-31

### Changed
- `rust/sargo` is now a library as well as the `sargo` binary: its modules moved to a new `src/lib.rs` (all `pub mod`), and `src/main.rs` only does the start-up using `sargo::...`. Behaviour and the binary are unchanged; other Rust crates can now depend on `sargo` with a path dependency instead of including its files.

## [0.143.0] - 2026-10-31

### Changed
- The knowledge eval runner no longer puts every run without `-experiment` in a shared experiment called `default`. Without the flag, a run that picks one eval with `-eval` makes (or reuses) an experiment named after that eval, and any other run gets an experiment named with its start time (`YYYY-MM-DD_HH-MM-SS`), so it is unique. `-experiment NAME` still names it, and `-experiment ""` still runs without an experiment. See [docs/evals/experiments.md](docs/evals/experiments.md#runner).
- The training eval runner (`internal/evals/training/cmd`) is now a run of an experiment too: it has `-experiment` and `-experiment-desc`, and without `-experiment` the experiment is named with the start time. `-experiment ""` runs the eval on its own. (Evals started through the API still are in an experiment only when the request names one.)

## [0.142.2] - 2026-10-31

### Added
- Manifest `build/evals_knowledge/temporal.md` for the `temporal` knowledge eval: name, creation date, summary and the eval dataset generation skill (how the dataset was generated, the rules of its cases, how to add or regenerate cases). `AGENTS.md` now requires such a manifest next to every eval file of `build/evals_knowledge/`.

## [0.142.1] - 2026-10-31

### Changed
- Knowledge eval `temporal`: the made-up symbolic relations (Σ-link, Ω-lease, Ψ-seal, Ψ-pass, Λ-grant, Λ-charter, Θ-permit, Ξ-mandate, Δ-token, Φ-guild/council/board) are now everyday words (partnership, lease, suspension, access badge, sublicense, master license, permit, mandate, baton, guild/council/board), so the eval texts are easier to read when debugging. Six cases were renamed (`temporal_partnership_swap`, `temporal_lease_expiry`, `temporal_baton_relay`, `temporal_suspension_lifted_reimposed`, `temporal_badge_regranted`, `temporal_partner_crosswise_swap`) and the one-word answer `SEALED` is now `SUSPENDED`. See [docs/evals/knowledge.md](docs/evals/knowledge.md#the-temporal-eval).

## [0.142.0] - 2026-10-30

### Added
- Admin UI, evals: an opened case now has a **View temporal changes** button (next to **View graph**), the same plot as the **Temporal changes** of a remember run: what the remember calls of the case did to the facts over event time (created, confirmed, ended, invalidated, superseded), with the reference times of the texts and the table of events. The data is the new `GET /v1/gb/admin/api/evals/case_runs/<built-in function id>/temporal`: `case_run_id`, `artifact_ids` (those the remember calls of the case stored), `artifacts` and `events` (as in the remember run endpoint, for all the calls of the case together, oldest first); 404 for a case without a dataset.

## [0.141.2] - 2026-10-30

### Changed
- Roadmap: new planned item, route all Go LLM calls through one inference wrapper (and optionally sargo).

## [0.141.1] - 2026-10-30

### Changed
- New doc [docs/edge-events.md](docs/edge-events.md): the edge event log `gb_edge_events` (columns, the five events and when each is written, an example, how to read it, limitations). The section of [docs/temporal.md](docs/temporal.md) about it is now a short pointer to it, and [docs/remember.md](docs/remember.md) and the README link to it.

## [0.141.0] - 2026-10-30

### Added
- Admin UI, remember runs: a **Temporal changes** button on every run that stored an artifact opens an SVG plot of what the call did to the facts on a time axis. Each fact is a row above the axis, with a solid line down to the axis where it was established (`valid_at`), a dotted line where it was invalidated (`invalid_at`), an arrow when it still stands, and a faint dashed bar for what was believed before the call; a table lists the events. The data is `GET /v1/gb/admin/api/remember-run-temporal?run_id=<id>[&db=<name>]`.
- New table `gb_edge_events`, an append-only log written in the transaction of every `remember`: one row for each fact the call created, confirmed (stated again), ended (the text gave a stored fact its end), invalidated (closed by a contradicting new fact) or superseded (the new fact was itself closed because it is about an earlier time), with the fact's `invalid_at` before and after and the contradicting fact. It is created automatically in existing databases (no migration); calls made before have no events. See [docs/temporal.md](docs/temporal.md#what-a-call-did-to-the-facts).

## [0.140.1] - 2026-10-30

### Added
- New knowledge eval `temporal` (`build/evals_knowledge/temporal.json`, 20 cases) for temporal reasoning and state changes. Entities (`Entity A`, `Entity B`, ...) and actions (Σ-link, Ω-lease, Ψ-seal, ...) are symbols written as plain prose. The cases cover facts that end, expire by date or duration, end on an event, are superseded, renewed, restated, corrected, only announced or reported late, and relative dates; each asks a question as of an explicit date. See [docs/evals/knowledge.md](docs/evals/knowledge.md#the-temporal-eval).

## [0.140.0] - 2026-10-30

### Fixed
- `remember` no longer loses the end of a fact when the extracted `invalid_at` is not after its `valid_at`. Before, such an end was silently discarded (for instance "moved from Wiesbaden to Darmstadt" stored the Wiesbaden fact as still true, and "Alice left Acme in June 2024" with no stated start lost its end because the start defaulted to the later reference time). Now the end is kept and `valid_at` is moved back to `invalid_at`.

### Changed
- Eval `expect_edges`: `"ended": true` now only requires the edge to have an `invalid_at`. It used to also require an `expired_at`, which is set only when a later text supersedes the fact, so a case with a single text could never pass (every fact that ends in its own text has no `expired_at`). The new `"superseded": true` requires the `expired_at` (the `job_change` case of `build/evals_knowledge/basic.json` uses it).
- New doc [docs/temporal-edge-cases.md](docs/temporal-edge-cases.md): the temporal special cases of `remember` and `query` in one place.
- The extraction prompt now says that a move, replacement or departure ends the old fact at that date, that a merely planned future change does not, and that a fact with a stated end but no start gets `valid_at` equal to `invalid_at`.

## [0.139.0] - 2026-10-30

### Changed
- Eval commentary: after the `Suggestion` block (which still lists several possibilities), the commentary now ends with a `Final advice:` of one single piece of advice, the one most likely to resolve the failure. If the case definition is the problem (input, expected values or params need to change, or it is invalid or contradictory), the advice says so and gives the concrete change; otherwise it is the single most likely fix of the cause. The commentary may now be up to about 400 words.

## [0.138.0] - 2026-10-30

### Added
- Eval commentary for the knowledge eval runner (`go run ./internal/evals/knowledge/cmd`, `./run_evals.sh`): with `-commentary`, a case that fails or errors asks `Run commentary on this failure? [y/N]`. On `y`, the failure (failed checks, error, answer, the case's expectations) and the ATIF trajectories of the case are sent to an LLM, which says what most likely caused the failure. The commentary is printed under the failure log, and the run waits for Enter before the next case, so it can be read. It is off by default and needs a terminal on stdin (the runner refuses to start with `-commentary` otherwise), so automated runs are never held up.
- Under each commentary the runner prints its tokens, its cost and the running total of the commentaries of the run, and the run summary ends with that total.
- Prices for `claude-sonnet-5-5` ($2 in / $10 out per 1M tokens), `claude-opus-5-5` ($4 / $20) and `claude-fable-5-1` ($10 / $50) in the built-in price table and in `build/gligabao.toml` (cache writes are priced at the 5-minute rate; the 1-hour rate is not modelled).
- `-commentary-model` sets the model that writes the commentary (default `claude-sonnet-5-5`).

## [0.137.0] - 2026-11-02

### Added
- `internal/sargo`: a Go client package for the `rust/sargo` server (`New`, `Client.Infer` for `POST /v1/infer`, `Client.Health`). Its request and reply types follow `rust/sargo/inference.schema.json`; requests are checked against the schema's rules before they are sent, and server errors come back as `*sargo.APIError` (`Retryable()` is true for 502). Tests check the JSON the client produces against the schema file. It is not used anywhere yet.

## [0.136.0] - 2026-11-02

### Added
- `run_build_rust.sh --static`: builds a fully static `rust/sargo` binary (musl libc, libraries embedded) at `rust/sargo/target/<arch>-unknown-linux-musl/release/sargo`. It needs `musl-tools` (`musl-gcc`) on Ubuntu.
- `run_build_rust.sh -h` / `--help` prints the usage; unknown options are rejected.

## [0.135.0] - 2026-11-02

### Added
- `rust/sargo/inference.schema.json`: a JSON Schema (draft 2020-12) of the sargo inference interface for client authors. The root is the `POST /v1/infer` request; `$defs` also holds the reply, error and health bodies, and `x-endpoints` maps each endpoint to its schemas. A unit test keeps its property names in step with the Rust structs.

## [0.134.0] - 2026-11-02

### Added
- `rust/sargo` reads a `config.toml` (path from the first argument, `SARGO_CONFIG`, or `./config.toml`; built-in defaults if the default file is missing). It sets the listen address, the client read timeout, the maximum request body size, the provider call timeout, and for each provider its base URL and the name of the environment variable that holds its API key. Unknown keys are rejected.

### Changed
- `rust/sargo`: `SARGO_ADDR`, `ANTHROPIC_BASE_URL` and `OPENAI_BASE_URL` are no longer read; set them in `config.toml`. The API keys still come from the environment variables.

## [0.133.0] - 2026-11-02

### Added
- `run_server_sargo.sh`: starts the compiled `rust/sargo` server (`rust/sargo/target/release/sargo`, built with `./run_build_rust.sh`). Extra arguments are passed to the binary.

## [0.132.0] - 2026-11-02

### Added
- New Rust project `rust/sargo`: a small model request router. It has an HTTP server (standard library only, behind an `HttpServer` trait so it can be swapped), takes a provider-neutral inference request on `POST /v1/infer`, forwards it to Anthropic or OpenAI, and returns the reply in the same neutral format. Tool calling is supported (`tool_use` and `tool_result` blocks; the caller runs the tool loop). No streaming yet.

### Changed
- `run_build_rust.sh` prints how to install Rust on Ubuntu when `cargo` is not found.

## [0.131.0] - 2026-11-02

### Added
- A sub-agent has a **reason**: `spawn_subagent` now requires a `reason` (one sentence, at most 300 characters) saying why the sub-agent has to exist. It is stored with the run (new field `reason` in the run JSON, new column `reason` of `gb_agent_research_runs`, added to existing databases when the server starts), shown in the `spawning` state, and told to the sub-agent in its own prompt.
- New tool `list_siblings` for sub-agents: it lists the siblings the agent can message, each with its name, its reason and whether it is still working or has ended, so that the agent decides on the spot whether someone can help it. The prompt of a sub-agent tells it that it may message its siblings if it helps, and when it is worth it.

### Changed
- The prompts of the research agents are now in their own Markdown files, embedded in the binary: `internal/agent/prompts/` (`research.md`, `knowledge.md`, `spawn.md`, `subagent.md`, `messaging.md`, `web_search.md`), instead of strings in the Go code.
- The prompt of a research agent that can spawn sub-agents is rewritten: it says that the default is **not** to spawn, that the agent must decide first whether spawning is really warranted (independent parts, each needing research of its own, too much for its own steps), and how to spawn if it is (a reason for each, as few as possible, narrow non-overlapping tasks, all in one step, then wait and combine).
- `agent.Team.Spawn` takes the reason, and the interface has a new method `Siblings`. `agent.SubagentSystem` is replaced by `prompts.Subagent(name, reason)`.

## [0.130.0] - 2026-11-02

### Added
- Research agents can spawn sub-agents (see `docs/subagents.md`). A new tool `spawn_subagent` (a `name` the agent chooses, a `task`, optional `max_steps`) starts another research agent in the background on a sub-task and returns at once; `wait_subagents` blocks until the sub-agents end and returns their reports. Sub-agents are tracked like every other agent: each is a run in `gb_agent_research_runs`, with its own states, usage and report, shown by the list and get endpoints. Limits: 5 sub-agents per agent, 10 per research, 2 levels deep; they do not count in the 3 researches a user may have working at once. When an agent ends, its sub-agents still working are cancelled.
- Runs have a parent: new fields `parent_id` (the run that spawned it, `null` for a research a user started) and `name` (the name the parent gave it, unique among the sub-agents of a parent) in the run JSON and new columns of `gb_agent_research_runs` (added to existing databases when the server starts). `GET /v1/gb/research` takes `parent_id` to list the sub-agents of a run.
- Sibling sub-agents (those with the same parent, not their children) can exchange messages with two tools: `send_message` (to a sibling, by name) and `read_messages` (with an optional wait). Messages travel in Go channels, behind the `Messenger` interface and the `SendMessage` function, so that another message system can be swapped in (`Manager.Messenger`).
- New states in the history of a run: `spawning`, `waiting` and `messaging`.

## [0.129.0] - 2026-11-02

### Added
- Research agents now work with the internal knowledge base. They have two new tools: `remember`, with which the agent submits the important snippets it finds while it searches the web and reads pages (with their URL as the source), and `query`, with which it asks the knowledge base what it knows already, besides web searches and page reads. The prompt tells the agent to use both.
- `remember` of the research agent takes a `sync` flag that toggles blocking. By default (`sync=false`) it only queues the text in the remember manager and returns at once, so the agent goes on without waiting for the text to be absorbed; with `sync=true` it waits until the text is in the knowledge base (for example to query for it right away) and returns what was stored.
- New option `dataset` of a research (`POST /v1/gb/research`, `research_start`, `gligabao research start -d`; default `main`): the dataset of the user's knowledge base the agent queries and remembers into. It is not stored with the run.
- Two new states in the history of a run: `querying` (detail: the question) and `remembering` (detail: `async`/`sync` and the start of the text).

### Changed
- `agent.ResearchAgent` takes the knowledge base (`agent.Knowledge`, may be `nil`) as a third argument. `agent_research.Manager.UseMemory` gives the agents the knowledge base; `api.Register` and `api.RegisterMCP` do it when research is enabled. Without it the agents have only the web tools, as before.
- A tool of the agent that panics no longer takes the run down: the model gets the error like any other failed tool.
- The cost of the LLM calls of `remember` and `query` is not part of the `cost_usd` of the run (they are recorded as inferences).

## [0.128.1] - 2026-11-02

### Changed
- Research agents: each agent now keeps everything it is and everything that changes while it works in one struct of its own (the agent loop with its conversation and totals, the state it is in, the page reader), and runs on its own goroutine. Agents share only the database and LLM clients. Each one also has its own HTTP client for `fetch_url` (own transport and connections), closed when it ends. No change to the API, CLI or stored data. `agent.ResearchAgent` takes the HTTP client as a second argument (`agent.NewHTTPClient()` makes one; `nil` makes one too).

## [0.128.0] - 2026-11-01

### Added
- Research agents: the deep-research agent can now be started on a topic and followed while it works. It runs in the background (a user can have 3 working at once), and every run is stored in the database (`gb_agent_research_runs`: the topic, the status `running`/`completed`/`failed`, the state it is in, the steps, tokens and cost so far, and the report or the error). Each time the agent moves from one state to the next (`starting`, `thinking`, `searching` a query, `reading` a URL, `writing_report`, then `completed` or `failed`) a row is inserted in a second table, `gb_agent_research_states`, with what it was about, its error if the work failed (a page that cannot be read is a failed state, not a failed run) and when it began and ended, so the progress can be tracked in detail. Runs that a restart interrupted are marked `failed`. See `docs/research.md`.
- REST: `POST /v1/gb/research` (starts an agent: `topic`, optional `max_steps` and `model`; answers `202` with the run), `GET /v1/gb/research` (lists the user's agents, newest first; `active=true` for the ones working now, or `status=`) and `GET /v1/gb/research/{id}` (a run with all its states, and the report once completed). They are user routes, under the `Auth` hook like `remember` and `query`; a user cannot read another user's run.
- MCP: the tools `research_start`, `research_list` and `research_get` (with the other tools, so with `mcp = true`).
- CLI: `gligabao research start TOPIC` (`--max-steps`, `--model`, `--wait` to wait for the end and print the finished run, `--raw` for only the report), `research ls` (`--active`, `--status`, `--limit`) and `research get ID` (`--raw`).
- `agent.Observer`, set on an `agent.Agent`, is told before and after every model call and every tool run, and `agent.ReportUsage` lets a tool that calls a model add its tokens and cost to the run.

### Fixed
- The cost and tokens of the web searches of the deep-research agent (`agent.Research`) were not counted in its result; now they are.

## [0.127.0] - 2026-10-31

### Added
- A very simple deep-research agent in Go (`internal/agent`): a plain tool-calling loop with no agent framework. `agent.Research(ctx, client, question)` lets the model search the web (Anthropic's web search tool) and read pages (`fetch_url`) over several steps, and returns a report with its sources, the token counts and the cost. The last step cannot call tools, so a run always ends with an answer. It is a Go package only for now: no API endpoint or CLI command uses it yet.
- `ai.Client.Raw`: sends a Messages API payload as it is (tools, tool results) and returns the content blocks, tokens and cost.

## [0.126.0] - 2026-10-30

### Added
- CLI commands that use the API, so an agent can use gligabao without HTTP calls: `gligabao remember`, `query`, `dataset ls|create|rm|graph`, `api METHOD PATH` (any other endpoint), `status` and `stop`. They send the same requests as the REST API and print the JSON response; errors are JSON on stderr, with exit codes (2 usage/400, 3 not found, 4 conflict, 5 not available, 1 other). The request can be given as flags or as the exact REST body (`--json`, `@file` or `-`). See `docs/cli.md`.
- Local daemon: the commands talk to a `gligabao serve` that the first command starts in the background (on `127.0.0.1`, no authentication) if none answers on the port, and that later commands reuse. `--server URL` (or `GLIGABAO_URL`) targets another server instead. The default user of the CLI is `local_user` (`--user`, `GLIGABAO_USER`).
- Stable data directory for the CLI: without a `gligabao.toml` in the current directory (or `--config`), the daemon uses `~/.gligabao` (`GLIGABAO_HOME`) for its config, database, log and pid file.
- Retrieval-only `query`: `evidence_only: true` in the request (`gligabao query --evidence-only`) skips the LLM call that writes the answer; the response has an empty `answer` and, as evidence, everything that was retrieved. See `docs/query.md`.
- `serve --host` and `host` in the config: the address to listen on (default: every interface, as before).

### Fixed
- The server panicked, instead of returning the error, when it failed to start after opening the databases (e.g. no `OPENAI_API_KEY`).

## [0.125.2] - 2026-10-29

### Changed
- Code naming: every variable, argument and field of type `error` is now named `err` or ends with `Err` (`parseErr`, `updateErr`, `causeErr`, ...), so the type is clear at a glance. The rule is in `AGENTS.md`. Renames only; no change in behaviour.

## [0.125.1] - 2026-10-29

### Changed
- Code navigation: every use of `memory_pipeline` and of `memory_dataset` in the code (including tests) is now wrapped in a block marked `//------------------` / `// MEMORY PIPELINE` or `// MEMORY DATASET`, so the uses can be found at a glance (`rg "MEMORY PIPELINE"`). The rule for new code is in `internal/memory/AGENTS.md`. Comments only; no change in behaviour.

## [0.125.0] - 2026-10-29

### Added
- Admin UI: a **query** view lists the runs of `query` (`GET /v1/gb/admin/api/query-runs`) like the **remember** view does for `remember`: the counts by status (click one to filter), the runs newest first, and for each the question, the session, the parameters and a table with the status, time, inferences and error of every stage, with a **?** button that describes it. A query run keeps no stage outputs, so it has no **Outputs** button. The view is `query_runs` for the slots of [admin extensions](docs/admin-extensions.md).
- Docs: `docs/pipeline.md` describes the pipeline pattern that `remember` and `query` share: the list of stages, the policies and `Stop`/`Each`, what the runner tells the run log, how inferences are filed under their stage, the run log, and how to add a stage or an operation.

### Changed
- Admin UI: the code of the remember runs view (`remember_runs.ts`) is now `runs.ts`, shared by the remember and query views. No change in what the remember view shows.

## [0.124.0] - 2026-10-29

### Added
- Query run log: every `query` call is recorded in the new table `gb_query_runs`, one row per execution, like `gb_remember_runs` is for `remember`: the question, how the call was made, its status and error, and for each stage of the pipeline (`retrieve_graph`, `detect_geo`, `nearby_geo`, `query`) its status, error, start and end times and the IDs of the inferences it made. The response has the new field `query_run_id`. A request that is rejected before the pipeline starts (a `400`, an unknown dataset) has no row. See `docs/query.md#run-log`.
- Admin API: `GET /v1/gb/admin/api/query-runs` lists the query runs, with the counts by status, like `remember-runs`.
- Run logs: a stage that a call does not use (no web search was asked for, the text is not a document, there is no geo resolver, a query with nothing to answer from, ...) is now recorded as `skipped`, a new stage status next to `not_started`, `started`, `succeeded` and `failed`. A run that succeeded no longer has stages left `not_started`; `not_started` now means that the pipeline never reached the stage.

### Changed
- The stages of `remember` and `query` are now declared as a list (`rememberPipeline` in `memory_remember/remember_pipeline.go`, `queryPipeline` in `memory_query/query.go`) and run by the new package `internal/memory/memory_pipeline`, which tells the run log when each stage starts, ends (with its error) or is skipped, and files the inferences of each stage by itself (`memory_core.WithInferenceSink`), instead of every stage doing it. A stage that never fails the call is `Advisory`. The behaviour of `remember` and `query` does not change; in the run log of `remember`, the error of `chunk_text` now includes the `memory: chunk text:` prefix, and the `store` stage of a document also covers the check of its session ID.
- Admin UI, remember runs view: a `skipped` stage has no **Outputs** button.
- Schema: `gb_remember_runs` accepts the status `skipped` for its stages, and `gb_query_runs` is new. There is no migration: an existing database has to be recreated.

## [0.123.2] - 2026-10-29

### Changed
- Code layout: in `internal/memory/memory_remember` and `internal/memory/memory_query`, the struct types are now declared at the top of their files. No change in behaviour or API.

## [0.123.1] - 2026-10-29

### Changed
- The geo resolvers package moved from `internal/geo` to `internal/memory/memory_geo` (package name `memory_geo`). No change in behaviour or API.
- The chunker package moved from `internal/chunk` to `internal/memory/memory_chunk` (package name `memory_chunk`). No change in behaviour or API.
- The timeseries endpoints package moved back from `internal/timeseries` to `internal/api/timeseries`, next to the other endpoint packages. No change in behaviour or API.

## [0.123.0] - 2026-10-29

### Added
- Admin UI, remember runs view: the stages table has a new narrow last column, without a title, with a **?** button for each stage. Clicking it opens a tooltip that describes what the stage does (click it again, click elsewhere or press Esc to close it).

## [0.122.3] - 2026-10-29

### Removed
- Admin UI, remember runs view: the **Only this dataset** button under the stages of an opened run.

## [0.122.2] - 2026-10-29

### Changed
- Admin UI, remember runs view: the **Outputs** button of a stage now opens the outputs in a modal instead of inline under the stage row, and the JSON is colour coded (keys yellow, values green). While the modal is open the rest of the admin panel does not scroll.

## [0.122.1] - 2026-10-29

### Changed
- The eval runners (`./run_evals.sh`, also the one of `gligabao_int`) colour their output when it goes to a terminal: passed cases green, failed cases red, eval names and the `answer:` label yellow, and the passed/failed totals green/red. `NO_COLOR` turns the colours off, `FORCE_COLOR` turns them on when the output is piped.

## [0.122.0] - 2026-10-29

### Added
- Stage outputs of the remember pipeline, for debugging: every stage now files what it produced in a new table, `gb_remember_run_stage_outputs` (one row per output: `run_id`, `stage`, `name`, `label`, `output` JSON, `created_at`), as it takes each step. That includes the entities and facts the LLM extracted together with its raw answer (so a malformed answer is visible), the candidate facts and how each was found, what `resolve_edges` decided, the summaries, the places the geo resolver returned, the web searches and what the timeseries providers returned. A failed step files what it has. The table is separate from `gb_remember_runs` so it can be cleared or garbage collected on its own; deleting a run deletes its outputs, and an output over 64 KiB is replaced by a stub. See docs/remember.md#stage-outputs.
- Admin UI: in the remember runs view, each stage of an opened run that ran has an **Outputs** button; clicking it fetches (only then) and shows the outputs of that stage as collapsible JSON. Backed by `GET /v1/gb/admin/api/remember-run-outputs?run_id=<id>[&stage=<name>]`.
- `relational.AddRememberStageOutput`, `ListRememberStageOutputs` (of a run, or of one stage of it) and `DeleteRememberStageOutputs` (delete those made before a time, or all), for SQLite and PostgreSQL.

## [0.121.0] - 2026-10-28

### Added
- Knowledge evals: the `text` of an entry of a case's `remember` can be a list of strings as well as a string. The strings are joined with a single space, so a long text can be split over several lines of the eval file and be read by a human. See docs/evals/knowledge.md.

## [0.120.1] - 2026-10-28

### Changed
- Docs: the query trajectory in docs/evals/knowledge.md now lists the `search_vectors` step (the embedding of the question and what the indexes returned) before `retrieve_graph`, which now also holds the passages; docs/artifacts.md no longer says `query` never uses artifact text (the best chunks of long texts are given to the LLM as passages); the Query sections of the README describe the similarity retrieval, the passages and that superseded facts are not retrieved.

## [0.120.0] - 2026-10-28

### Added
- `query` now reads the embeddings `remember` writes. It embeds the question once and searches the four vector indexes of the dataset: similar entities are added to the seeds of the subgraph (next to the keyword matches), similar facts are added directly with their endpoints (so the `relation` and `description` of an edge are searched now), and the chunks and summaries of long texts that are close to the question become *passages*. See docs/query.md and docs/vectors.md.
- Passages: the best 3 are given to the LLM with the text of the chunk (and its summary, if found), and up to 5 more with their summary only, in a new `<passages>` section of the prompt. The LLM cites the ones it used (`"passages": [ids]`) and the response has them in `evidence.passages` (`artifact_id`, `parent_id`, `index`, `summary`, `text`); the list is always an array.
- The embedding request of a query is recorded as an inference (type `query`, stage `embed`) and as the `search_vectors` step of the trajectory.
- `graph.EdgesByID` and `graph.ArtifactsByID` (SQLite and PostgreSQL).

### Changed
- The embedder (`OPENAI_API_KEY` / `openai_api_key`) and the vector store are now required: the server and the knowledge eval runner do not start without the key (they used to start and skip the vectors), and `memory_query.Query` needs `memory.WithVectors`. Vector retrieval is always on; there is no request field for it.
- A query that finds no entity, fact or passage still answers without calling the LLM; with only passages it now calls it.
- The similarity threshold is a cosine of 0.75 for every index (the value `remember` uses to tell that two names are the same entity); it and the numbers of matches taken are a first guess, not yet tuned with the evals (see the roadmap).
- `query` no longer puts expired facts (superseded ones, with an `expired_at`) in the context, however they are found (`graph.EdgesAround` and `graph.EdgesByID` return live edges only); facts that ended without being superseded (`invalid_at` only) are still given, with it. The prompt no longer mentions superseded edges.

## [0.119.2] - 2026-10-28

### Changed
- Roadmap: added the planned Python SDK `Start()` in `gligabao-server`: it launches the Go server from Python with named args and returns a server object, which the `gligabao` package can take instead of the host string.

## [0.119.1] - 2026-10-28

### Changed
- Roadmap: added the planned async `remember` (`remember_job`): an `async` flag that returns a job ID right away, runs the pipeline in the background with per-stage status, and a REST/MCP endpoint to read the job status.

## [0.119.0] - 2026-10-28

### Added
- Admin UI: a new **vectors** view. Per database it lists the vector indexes of every live memory dataset (not training datasets): the backend store, the number of vectors, the storage the index occupies and how long ago (minutes, hours, days, months) the last vector was written. Served by `GET /v1/gb/admin/api/vectors/all?db=` (`memory.VectorStatsAll`).
- `vector.Stats` has two new fields, `disk_bytes` (the size of the index's files in the store; 0 if the store cannot say) and `last_write` (absent if not known). Chromem reports both for a persisted store (`last_write` is the newest modification time of the vector files); Pinecone reports neither, and the view shows `n/a` for its last write and an estimate (`~`) for its storage. The vector DB modal of the main view shows the two new columns as well. See docs/vectors.md.

### Changed
- Admin UI: the nav order is now main, vectors, remember, inferences, evals, timeseries, training, geo. The vectors view has no user column (the user is in the tooltip of the dataset name).
- Admin UI: fetching and formatting of vector index statistics is shared between the vector DB modal (main view) and the new view (`admin_ui/src/vectors.ts`); byte and age formatting moved to `admin_ui/src/format.ts`.

## [0.118.0] - 2026-10-27

### Added
- `GET /v1/gb/geo/nearby?user_id=&dataset=&entity_id=|latitude=&longitude=[&radius_km=]`: the geo entities near a stored geo entity or a point, with no question and no LLM. It runs the same search as the proximity step of `query` (same radius rules, limits and order), so the two select the same entities; the server's `geo_radius_km` is its default radius. It needs an API key when the server has authentication. Go: `memory_query.NearbyEntityOf`, `NearbyPoint`, `query.NearbyHandler`.
- Admin UI, geo view: clicking a geo entity now opens an interactive map (Leaflet on OpenStreetMap tiles) that shows the entity, the search radius and the geo entities near it, as the query pipeline would select them, with a radius field and a list of them. The place's box and the radius circle light up when the pointer is over them (the circle also explains itself in a tooltip). The "Open in OpenStreetMap" link of the old modal is gone. Served by `GET /v1/gb/admin/api/geo/nearby`. Leaflet is bundled with the admin UI (`admin_ui/dist/leaflet`).

## [0.117.3] - 2026-10-28

### Changed
- `internal/remember` and `internal/query` moved back into `internal/api` (`internal/api/remember`, `internal/api/query`): they are part of the API. This undoes that part of 0.117.1; `internal/sys/httputil` stays. No change in behaviour or API. The docs point at the paths.

## [0.117.2] - 2026-10-28

### Changed
- The memory dataset logic (`CreateDataset`, `ListDatasets`, `DeleteDataset`, `ErrDatasetExists`, `Dataset`, the vector indexes and `VectorDataset`, `EntityDataset`, `EdgeDataset`, `ChunkDataset`, `SummaryDataset`) moved from `internal/memory/memory_core` to the new package `internal/memory/memory_dataset`. No change in behaviour or API. The docs refer to the new names.

## [0.117.1] - 2026-10-27

### Changed
- Three packages moved out of `internal/api`: `internal/api/remember` to `internal/remember`, `internal/api/query` to `internal/query`, and `internal/api/httputil` to `internal/sys/httputil`. No change in behaviour or API. The docs (`docs/images.md`, `docs/query.md`, `docs/listings/go-structs.md`) point at the new paths.

## [0.117.0] - 2026-10-27

### Added
- `query` can give the LLM that answers the geo entities that lie near the places of the question. **It is off by default**: the request asks for it with `geo_nearby: true`, or by setting `geo_radius_km` (which turns it on by itself; `geo_nearby: false` with a radius is a `400`). It needs geo on in the server (`400` otherwise). The `query` MCP tool has both arguments. Go: `memory_core.WithGeoNearby`.
- The places are the entities that matched the question and have coordinates, and the places the `detect_geo` stage finds in the question. For each, the geo index finds the geo entities of the dataset within a radius (SQLite: the R*Tree; PostgreSQL: PostGIS `ST_DWithin` on the GiST index; both fall back to the latitude/longitude index when there is none), the nearest 20 per place and 30 in all. They and the edges around them are added to the graph the LLM reads, with a `<nearby>` section that gives each one's distance from the place. The response has a new `nearby` field (the radius, the places searched around and the entities found; omitted when there was no place) and the trajectory a `nearby_geo` step. The step never fails the query.
- **Places of the question are stored.** A place of the question that is not an entity with coordinates is looked up with the geo resolver, and one it finds is stored: as the coordinates (`gb_entity_geo`) of the entity of that name if the dataset has one (not a person, concept, product or event), else as a new entity of the type `place`. The next question with the same place finds it in the database (no resolver call), and it can show up as a nearby entity in later searches, not only places that `remember` stored. This is the one write of `query`; it happens only with the nearby search on, and a failure only means the place is not stored. The anchor in `nearby.anchors` has `"stored": true` for a place stored by this call.
- The radius is 50 km by default. `geo_radius_km` in `gligabao.toml` sets the server's default (it does not turn the search on; Go: `server.Options.GeoRadiusKm`, `api.WithGeoRadius`, `memory_core.WithGeoRadius`), and `geo_radius_km` in the request overrides it for one call. It must be greater than 0 and at most 20015 km (`400` otherwise).
- Go: `graph.NearbyEntityGeo` (proximity query, exact: bounding box from the index refined with the haversine distance, antimeridian and poles handled), `geo.DistanceKm`, `geo.BoundingBox` and `geo.NotPlaceTypes`.

### Changed
- With geo on and the nearby search asked for, `query` may call the geo resolver (for the places of the question that are not entities with coordinates), not only `remember`.

## [0.116.0] - 2026-10-30

### Added
- Geo entities are geo indexed when `remember` stores them, ready for the proximity queries planned for `query`. SQLite: the R*Tree table `gb_entity_geo_rtree`, kept in step with `gb_entity_geo` by triggers (store, move, and removal with the entity). PostgreSQL: when PostGIS is enabled, the generated column `gb_entity_geo.geo` (`geography(Point, 4326)`) with the GiST index `idx_gb_entity_geo_gist`. The index is created at startup only when geo is on (`geo = true`, `--geo` or a `GeoResolver`; Go: `db.Config.Geo`, `graph.EnableGeoIndex`), never with geo off. There is no backfill: places stored before the index existed are not indexed on SQLite. On PostgreSQL without PostGIS startup logs a warning and the places are stored without an index (restart with geo on after `CREATE EXTENSION postgis`). The `-geo` flag of the knowledge evals does the same. See [docs/geo.md](docs/geo.md#the-geo-index).

## [0.115.0] - 2026-10-29

### Added
- The in-process server of the knowledge evals has a geo resolver: with it `remember` finds the places among the entities of a text and stores their coordinates (`gb_entity_geo`), and `query` finds the places of the question, so the trajectories of the evals have the `select_geo_entities`, `detect_geo`, `resolve_geo` and `store_geo` steps. The runner turns it on by default with the public Nominatim geocoder of OpenStreetMap (cached; needs internet; one more LLM call per text); `-geo=false` turns it off, and the setting is recorded in the experiment run's `params.geo`. Go: `knowledge.Executor.Geo`; without it geo stays off. The `detect_geo` model and reasoning of `-models`, `-reasoning` and the cases now take effect.

- A knowledge case has a new check, `expect_geo`: places that must be stored for entities of the dataset (`gb_entity_geo`), each with the entity's name and, optionally, `kind`, `country_code` and `latitude`/`longitude` with `radius_km` (default 100 km). Go: `core.KnowledgeExpectGeo`; the column `expect_geo` of `gb_case_def_meta_knowledge` (SQLite and PostgreSQL). A case with it errors when geo is off.
- The `geo` eval, `build/evals_knowledge/geo.json`, with five cases: a city, a city and its country, a landmark, two cities and a mountain. Each remembers a sentence, asks a question and checks the facts and the stored places.

### Changed
- Schema: `gb_case_def_meta_knowledge` has the column `expect_geo`. There is no migration: an existing eval database has to be recreated.
- `server.NewHandler` takes the geo resolver (after the web searcher; nil: geo off).

## [0.114.0] - 2026-10-29

### Added
- The admin UI has a `geo` view: how many entities are geo entities (have coordinates) out of all entities, per database, and a table of the 100 most connected geo entities (by live facts, as source or target). Clicking an entity opens a modal with its place on an OpenStreetMap map (the embedded map of openstreetmap.org: the browser needs internet access), with the details of the place and a link to the full map. New endpoint `GET /v1/gb/admin/api/geo[?db=<name>]` (Go: `admin.GeoOf`, `graph.GeoStatistics`).

## [0.113.0] - 2026-10-28

### Added
- The admin UI shows whether the database has a geo index, as a `geo index` badge in the top bar: R*Tree for SQLite, PostGIS for PostgreSQL. Geo queries (proximity) need it. SQLite always has R*Tree (it is compiled into gligabao); for PostgreSQL the badge is red until `CREATE EXTENSION postgis` has been run in the database, and its tooltip says if PostGIS is installed on the server but not enabled. New endpoint `GET /v1/gb/admin/api/geo-index[?db=<name>]` (a live probe; Go: `admin.GeoIndexOf`, `admin.CheckGeoIndex`). It only reports: nothing creates the index or enables the extension, and nothing uses it yet.

## [0.112.0] - 2026-10-27

### Added
- With geo on (`geo = true`, `serve --geo`, or a `GeoResolver`: the same switch as for `remember`), `query` finds the places the question mentions. It is one more LLM call, separate from the one that answers (the `detect_geo` stage, on the question alone), made after the graph is retrieved and not at all for an empty dataset. For now the places are only extracted, not used: retrieval and the answer do not change, the geo resolver is not asked, and they are not in the response. They are in the eval trajectory (a `detect_geo` step) and in `memory_query.QueryResult.Geo` for Go callers. A failure of the step never fails the query.
- `query` takes `models` (also a `models` argument of the MCP tool and of the Python client's `query`): the model of each stage, `query` (the answer) and `detect_geo`. A stage left out uses the default model. Any other stage, including those of `remember`, is `400`. Go: `memory_core.ResolveQueryModels`, `memory_core.QueryStages`; the options are the same `WithModels`.
- `reasoning` of `query` takes a level per stage, an object like that of `remember`: `{"query": "medium", "detect_geo": "low"}`. The string form (the level of the answering call) still works. A stage left out runs with `none`; another stage is `400`. The MCP tool and the Python client's `query` take both forms. Go: `memory_core.ResolveQueryReasoningStages`, `memory_core.QueryReasoningStages`.
- The calls of `query` that find the places are recorded as inferences of type `query`, stage `detect_geo`.
- The knowledge eval runner sets models and reasoning for the query pipeline too. `-models` and a case's `"models"` take `query` (the answering call) next to the stages of `remember` (`knowledge.ParseModels`, `knowledge.ModelStages`), and are sent as `models` of the query request; the query's reasoning is sent as a per-stage object (`query` and `detect_geo`). `detect_geo` is a stage of both pipelines, so one setting applies to both; the in-process server of the evals has no geo resolver, so it has no effect there yet. Cases and the shipped evals need no change.

### Changed
- Docs: `docs/geo.md`, `docs/query.md`, `docs/mcp.md`, `docs/evals/knowledge.md` and the roadmap describe the above. `query.Handler` and `query.EvalHandler` take options (`memory_core.Option`), as `api.Register` passes `WithGeoResolver` to them.

## [0.111.1] - 2026-10-27

### Changed
- Docs: the README describes gligabao as a self-hosted MCP/HTTP server (it said HTTP service) and points at the MCP section.

## [0.111.0] - 2026-10-27

### Added
- MCP (Model Context Protocol) support: with `mcp = true` in the config (or `serve --mcp`) the server serves `remember` and `query` as MCP tools at `/v1/gb/mcp` (streamable HTTP, stateless, JSON answers), built on [`modelcontextprotocol/go-sdk`](https://github.com/modelcontextprotocol/go-sdk) v1.6.1. Each tool runs the handler of the matching REST endpoint in process, so validation, monitoring events and results are the same; an error status of the endpoint becomes a tool error (`isError`). `remember` takes `user_id`, `text`, `dataset`, `kind`, `session_id` and `reference_time` (no image, `models`, `reasoning`, `web_search` or `timeseries` yet); `query` takes `user_id`, `query`, `dataset`, `session_id` and `reasoning`.
- New config key `mcp` (default `false`, so nothing changes unless it is turned on) and flag `serve --mcp`; `ServeOptions` follows `Config.MCP`.
- There is no authentication yet: callers choose the `user_id`, and the `Auth` hook does not cover the endpoint (a warning is logged at startup when MCP is on, and another if `Auth` is set as well). `MountOptions.Wrap` does cover it.
- Docs: [docs/mcp.md](docs/mcp.md); README, [docs/identity.md](docs/identity.md), [docs/hooks.md](docs/hooks.md) and the roadmap mention it.

## [0.110.1] - 2026-10-27

### Changed
- Docs: [docs/geo.md](docs/geo.md) gets the trajectory steps of the geo stage (`select_geo_entities`, `detect_geo`, `resolve_geo`, `store_geo`); [docs/remember.md](docs/remember.md) describes the geo step of the pipeline (4c) and the `geo` list of the response; [docs/evals/knowledge.md](docs/evals/knowledge.md) lists the geo steps of a remember trajectory; the table `gb_entity_geo` and the geo structs are in `docs/listings/`.

## [0.110.0] - 2026-10-27

### Added
- New package `internal/geo`: geo resolvers that turn the name of a place into coordinates (`geo.Resolver`; `geo.NewNominatim` for OpenStreetMap's Nominatim, with its one request per second and a User-Agent; `geo.Cached`; `geo.Func`), the kinds of place (country, region, city, place) and `geo.ErrNotFound`.
- `remember` finds the places among the entities it extracts and stores their coordinates. After the text is stored, a new stage (`resolve_geo`) asks an LLM (the new `detect_geo` stage, which takes a model and a reasoning level like the others) which entities are places (a city, a country, a region, a landmark, ...) and what to ask the resolver, asks the geo resolver, and stores the result. Entities that already have geo metadata are not looked up again. It never fails the call; the response has a new `geo` list with the outcome for each place.
- New table `gb_entity_geo` (SQLite and PostgreSQL): one row per geo entity keyed by `entity_id` (latitude, longitude, kind, display name, country, country code, region, bounding box, provider, ...), deleted with its entity. Go: `graph.GetEntityGeo`, `graph.ListEntityGeo`, `Tx.UpsertEntityGeo`, `Tx.GetEntityGeo`.
- Geo is off by default (it costs one more LLM call per text and sends place names to the geocoder). `geo = true` in the config or `serve --geo` turns it on with Nominatim; `ServeOptions.GeoResolver` (`gligabao.GeoResolver`) supplies another resolver and turns it on. Go callers: `memory_core.WithGeoResolver`, `api.WithGeoResolver`.
- Docs: [docs/geo.md](docs/geo.md); the roadmap lists what is left (`query` using geo, geo for more than the text's entities).

### Changed
- Schema: `gb_remember_runs` has the columns of the new `resolve_geo` stage, and the knowledge evals in `build/evals_knowledge/` set the reasoning of `detect_geo` to `none` like the other stages. There is no migration: an existing database has to be recreated.

## [0.109.3] - 2026-10-27

### Changed
- Docs: the roadmap lists OpenAI as a planned main reasoning provider for `remember` and `query` (today it is used for embeddings only).

## [0.109.2] - 2026-10-27

### Changed
- Docs: the README and `docs/hooks.md` point at the new `gligabao_int` locations (`gligabao_int/gligabao_int`, `gligabao_int/gligabao_int_embed`, `gligabao_int/gligabao_int/options.go`) instead of `gligabao_int/cmd`.

## [0.109.1] - 2026-10-27

### Changed
- The timeseries endpoints package moved from `internal/api/timeseries` to its own package `internal/timeseries`. No change in behaviour or API.

## [0.109.0] - 2026-10-26

### Changed
- The `bin/` directory is now `build/`: the default config (`build/gligabao.toml`), database, eval database, vectors, images, trajectories and trained models, the built binary (`./run_build.sh` builds `build/gligabao`), and the bundled `datasets_training/`, `evals_knowledge/`, `evals_training/` and `ontology/` directories. The Go defaults (`DefaultConfigPath`, `DefaultSQLitePath`, `DefaultEvalDir`, `TrajectoryDir`, `ImageDir`), the scripts, the Dockerfile, `.gitignore`, `.dockerignore` and the docs use the new paths. `build/pypi/` (the `run_pypi.sh` staging directories) lives in the same directory.
- Migration: move your state files from `bin/` to `build/`, or pass `--config`, `--db` and the other path flags; other programs that point at `gligabao/bin/...` (for example the `*_dirs` lists of a config) need `build/`.

## [0.108.1] - 2026-11-08

### Added
- A roadmap: `docs/roadmap/ROADMAP.md` is the main list of planned features and plans, and `AGENTS.md` says all roadmap material belongs in `docs/roadmap/`.

## [0.108.0] - 2026-11-07

### Added
- A second PyPI package, `gligabao-server` (`clients/py_server`): `pip install gligabao-server` installs the server, as a platform-specific wheel with the prebuilt binary (admin UI embedded) and the default `gligabao.toml`, and the commands `gligabao-server` and `gligabao` that run it. `pip install gligabao` still installs only the Python client. The sidecar is not part of the package. Wheels are built for Linux, macOS and Windows on amd64 and arm64. See `docs/pypi.md`.
- `run_pypi.sh` builds one platform at a time: `--build_client`, `--build_server`, `--build_server_linux`, `--build_server_darwin`, `--build_server_windows`, narrowed with `--arch amd64|arm64`.

### Changed
- `run_pypi_upload.sh` is now `run_pypi.sh`, and uploading is a flag, `--upload` (with `--test` for TestPyPI and `--yes` to skip the confirmation). It no longer builds unless build flags are given, and it uploads every built file of the current versions (all platforms), not only what the same call built. `--dry-run` is gone: building without `--upload` is the dry run.

## [0.107.0] - 2026-11-06

### Added
- The `Auth` hook (`ServeOptions.Auth`, type `gligabao.Authenticator`): when set, the user routes (`remember`, `query`, datasets, timeseries, ontologies) require an API key sent as `Authorization: Bearer <key>`; gligabao calls the hook with it, and the hook returns the ID of the user the key belongs to. The request then acts as that user (a `user_id` the caller sent is replaced), and a missing or rejected key is a `401`. Without the hook nothing changes. See `docs/hooks.md` and `docs/identity.md`.
- Python client: the API key is read from the `GLIGABAO_API_KEY` environment variable (or passed as `Client(api_key=...)`) and sent as the bearer token. It replaces the `user_id` of `remember`, `query` and `attach_timeseries`, which no longer take one. `Client.query()` is new.

## [0.106.0] - 2026-11-05

### Changed
- Breaking: `recall` is now called `query`, everywhere. The endpoints are `POST /v1/gb/query` and (with `--eval`) `POST /v1/gb/eval/query`; the docs page is `docs/query.md`; the Go packages are `internal/memory/memory_query` (`memory_query.Query`, `QueryResult`) and `internal/api/query`; `memory_core.StageQuery`, `DefaultQueryReasoning` and `ResolveQueryReasoning` replace the `Recall` names.
- The values `recall` became `query` in: the monitoring events (`query.completed`, `query.failed`), the type and stage of inferences (`gb_inferences.type` / `stage`), the `reasoning` key of an eval case and of the runner's `-reasoning` flag, the ATIF agent name (`gligabao-query`), and the eval's trajectory kind.
- Schema: in the eval database, `gb_eval_runs_meta_knowledge.recall_calls` and `recall_cost_usd` are `query_calls` and `query_cost_usd` (JSON `query_calls`, `query_cost_usd`), and the trajectory `kind` check accepts `'query'` instead of `'recall'`. There is no migration: an existing database has to be recreated (or altered by hand).
- "Precision and recall" in the docs is unchanged. Older changelog entries keep the old name.

## [0.105.0] - 2026-11-04

### Changed
- Breaking: what was called *exporting* a trained model is now called *deploying* it, since it is a deployment of the weights that happens. Renamed throughout: the hook `ServeOptions.TrainedModelExporters` is `ServeOptions.TrainedModelDeployers` (`gligabao.TrainedModelDeployer{Name, Description, Deploy}`; types `DeployTrainedModelRequest` (`DeployID` instead of `ExportID`), `DeployTrainedModelResult` and `DeployTrainedModelFunc`); the endpoints are `POST|GET /v1/gb/training/models/{id}/deployments` (body `{"deployer", "options"?}`, answer `{"deployments": [...]}` with a `deployer` field) and `GET /v1/gb/training/deployers`; the config key `trained_model_export_dir`, the flag `--trained-model-export-dir` and `ServeOptions.TrainedModelExportDir` are `trained_model_deploy_dir`, `--trained-model-deploy-dir` and `ServeOptions.TrainedModelDeployDir`; the system events are `training.model_deploy.completed` / `.failed` (with `deploy_id` and `deployer`). Docs: `docs/model-exporting.md` is now [docs/model-deploying.md](docs/model-deploying.md).
- Admin UI, training view: the **Export** button and dialog are **Deploy**, the **Exporters** block is **Deployers**.
- Schema: the table `gb_trained_model_exports` is `gb_trained_model_deployments` (column `exporter` is `deployer`). There is no migration: an existing database has to be recreated (or the old table renamed by hand).


## [0.104.0] - 2026-11-04

### Added
- Inference hooks for trained models: `gligabao.ServeOptions.TrainedModelInferenceHooks` is a list of `gligabao.TrainedModelInferenceHook{Name, Description, Model, Infer}` that bypass the sidecar (Modal). `Model` is the name of the trained model the hook targets; when a trained model with that name is prompted, gligabao calls the hook's `Infer` callback (it gets the model, the prompt, and the max tokens and temperature if the caller chose them, and returns the response and optionally the token counts) and does not call the sidecar. A model without a hook still runs on the sidecar. Several hooks can be supplied, each for a different model. It applies to the prompt dialog of the admin UI and `POST /v1/gb/training/models/{id}/infer` only: the training evals and audits of a model always run on the sidecar (Modal), where the models are trained, hooked or not. The requests are stored in `gb_trained_model_inferences` as before. A hooked model can be prompted without an active sidecar. A failing or panicking hook fails the request (`502`, with its message). Hooks are validated at startup. New types: `InferTrainedModelFunc`, `InferTrainedModelRequest`, `InferTrainedModelResult`. See [docs/hooks.md](docs/hooks.md#trained-model-inference-hooks).
- The answer of `POST /v1/gb/training/models/{id}/infer` has a new `hook` field (the hook that ran it, `""` for the sidecar). New `GET /v1/gb/training/inference-hooks` lists the hooks. The admin UI's prompt dialog says "Runs on inference hook <name> (not on Modal)" for a hooked model, and shows no Modal container status for it.

### Changed
- Internal: `server.NewHandler` takes a `training.Hooks` (exporters and inference hooks) in place of the list of exporters; the infer endpoint takes a `training.InferRouter`.

## [0.103.0] - 2026-11-03

### Added
- Trained model exporters can report progress: `gligabao.ExportTrainedModelRequest` has a new `Update func(message string)` (never nil, safe for concurrent use) that every exporter gets. The messages are kept in memory only, not stored: while an export runs they are returned as `updates` (`[{"time", "message"}]`, at most the newest 200 messages of at most 500 characters) by `GET /v1/gb/training/models/{id}/exports`, and the answer of `POST .../exports` has them when it ends. gligabao adds its own messages (fetching the files, running the exporter, completed or failed). See [docs/model-exporting.md](docs/model-exporting.md#progress-updates).
- Admin UI, training view: while an export runs, its row in the Export dialog shows the progress messages as they arrive (the same for every exporter) and keeps them under the outcome when it ends, also for a failed export.

## [0.102.1] - 2026-11-03

### Changed
- Admin UI, training view: each exporter (in the **Exporters** block and in the Export dialog) is one line with just its name; its description opens in a dialog from a **?** button next to the name. The hint text in the Exporters block ("Registered through hooks...") is gone; the "no exporter is registered" and load error messages remain.

## [0.102.0] - 2026-11-02

### Added
- `gligabao.Mount(ctx, cfg, opts, gligabao.MountOptions{Mux: mux})`: a program that already runs its own HTTP server can mount gligabao's handlers on its `*http.ServeMux` instead of letting gligabao start a server on `port`. All routes are registered as one subtree, `/v1/gb/` (`gligabao.MountPrefix`): the API and, when enabled by the config, the admin UI, eval and training endpoints. `Mount` does the whole setup (databases, sidecar check, providers, exporters, admin extensions), returns when the handlers are registered and gives back a `release` function that stops the remember manager and closes the databases (idempotent, and also called when `ctx` is cancelled; after it the mounted routes answer `503`). It does not handle SIGINT/SIGTERM, the host owns the process. gligabao's own `/`, `/health` and `/version` are not registered (they belong to the host), and `port` is not used. `MountOptions.Wrap` wraps the handler, e.g. with the host's authentication (gligabao has no access control of its own). A conflict with a route of the host under `/v1/gb/` is an error, not a panic.
- `server.Mount` and `NewHandler`'s internals: the routes are registered per method (`GET /v1/gb/`, `POST /v1/gb/`, ...) so that they do not conflict with a host's `GET /`.

### Changed
- Internal: `server.Run` is split into the setup (`prepare`) and the listening part; `Serve` and the standalone CLI behave exactly as before.

## [0.101.0] - 2026-10-29

### Added
- Admin UI, training view: every trained model's action box has an **Export** button, after Audit. It opens a dialog that lists the registered trained model exporters (the hooks of `ServeOptions.TrainedModelExporters`) with their descriptions, each with its own **Export** button; pressing one exports the model with that exporter and shows the outcome (status, ref, duration, or the error) in its row.
- Admin UI, training view: a new **Exporters** block at the bottom lists the exporters registered through hooks, with their descriptions (or says that none is).
- `TrainedModelExporter` has an optional `Description` field: what the exporter does and where the model goes. The admin UI shows it.
- `GET /v1/gb/training/exporters`: `{"exporters": [{"name": "...", "description": "..."}]}`, the registered trained model exporters, sorted by name (empty list if none).

## [0.100.1] - 2026-10-28

### Changed
- Admin UI, training view, datasets table: long dataset names and file paths are shortened to first 14 letters + `...` + last 14 (the full text is the tooltip), so they no longer overflow; "Updated" shows how long ago (minutes/hours/days) with the UTC time as tooltip; the Size column is a little wider.

## [0.100.0] - 2026-10-28

### Added
- Content directories are lists, set in the configuration file, so a program that embeds gligabao can keep its own datasets, evals and ontologies next to gligabao's: `datasets_training_dirs`, `evals_training_dirs`, `evals_knowledge_dirs` and `ontology_dirs` in `gligabao.toml`. The directories are searched in order and the first one wins when a name (a training dataset, an eval) is in more than one. Relative paths are relative to the config file, not to the working directory. `bin/gligabao.toml` lists gligabao's own.
- Training datasets: uploads are saved in the first directory of `datasets_training_dirs`; the others are only read (an upload named like a dataset of another directory is a `409`). When there are several directories, a dataset problem's `dir` is the full path of its subdirectory.
- Ontologies: `POST /v1/gb/ontologies` and `PUT /v1/gb/ontologies/{name}` take `"file": "market.owl"` instead of `content`, a file of the `ontology_dirs` (the first directory that has it). Nothing is scanned or loaded at startup, the file is named in the request, and the ontology belongs to the `user_id` of the request. `file` must be a plain file name (`400` otherwise, or when no directories are configured), `404` if no directory has it.
- `serve --training-dataset-dir` and `--training-eval-dir` can be repeated, and `serve --ontology-dir` is new (also repeatable). All of them override the config file's lists. `ServeOptions` has `TrainingDatasetDirs`, `TrainingEvalDirs` and `OntologyDirs` for embedding programs; they too override the config.
- The eval runners read their directories from the config file: `-config` (default `bin/gligabao.toml`) is read for `evals_knowledge_dirs` (knowledge) or `evals_training_dirs` (training). `-evals` can be repeated and still overrides the config; with neither, the directory is the old default. `./run_evals.sh` passes `-config` (`GLIGABAO_CONFIG` changes the file). A case's `text_file` is looked up in the eval directories in order.

### Changed
- Embedding programs: `ServeOptions.TrainingDatasetDir` and `TrainingEvalDir` (strings) are now `TrainingDatasetDirs` and `TrainingEvalDirs` (lists). The run params the knowledge and training runners store with a run have `evals_dirs` (a list) instead of `evals_dir`.
- The server's training evals skip a directory of `evals_training_dirs` that does not exist (it has no evals) instead of failing to load the evals, so a list can name directories that exist only in some deployments.
- The container image copies `bin/ontology` to `/app/ontology` (so `"file"` works with the config's `ontology_dirs`), and its `CMD` passes `--training-dataset-dir /data/datasets_training`, so uploaded datasets stay on the `/data` volume (the config's `datasets_training_dirs` would resolve to `/app/datasets_training`, not writable there).
- Internal: `training.Dirs.Datasets` and `Evals` are lists, as are the directory arguments of the training dataset and eval functions; `api.Register` takes `api.WithOntologyDirs(...)`.

## [0.99.0] - 2026-10-27

### Added
- The directory of trained models' exports can be set in the configuration file: `trained_model_export_dir` in `gligabao.toml` (the same as `serve --trained-model-export-dir`, which still overrides it, and `ServeOptions.TrainedModelExportDir` for embedding programs). Default: a `trained_models` directory next to the database file.

### Changed
- Internal: the directories of the training endpoints (datasets, evals, exported models) are no longer part of the database configuration (`db.Config` / `db.DB`, which only stored them for the server to read back). They are a `training.Dirs` value that the server takes in `server.Options.TrainingDirs`, with the defaults (next to the SQLite file) resolved in one place, `Dirs.WithDefaults`. No change in behaviour, flags or defaults.

## [0.98.0] - 2026-10-26

### Added
- The command-line interface is now a public package, `github.com/deepblue-phoenix/gligabao/cli` (it was `internal/cli`). A program that embeds gligabao builds its command tree with `cli.New(cli.Options{...})` and gets `serve`, `version`, `--config` and every flag of `gligabao serve` without redefining them; it only adds its own flags and commands (on the returned `Root` and `Serve` commands) and customizes `ServeOptions` through `Options.ServeOptions`. A flag added to `gligabao serve` later reaches such programs with no change on their side.

## [0.97.0] - 2026-10-25

### Added
- Admin UI extensions: a program that embeds gligabao can add views (each with a button in the nav on the left) and buttons, modals and blocks inside the existing views to the admin UI, with plain JavaScript and no build step. `ServeOptions.AdminExtensions` takes a list of `gligabao.AdminExtension{Name, Assets, Handler}`: `Assets` is an `fs.FS` with an `index.js` ES module (and optionally `style.css`), `Handler` an optional `http.Handler` that is the extension's own backend. They are validated at startup and served only with the admin UI on: `GET /v1/gb/admin/api/extensions` lists them, `/v1/gb/admin/ext/<name>/` serves the files, `/v1/gb/admin/ext/<name>/api/` is the handler. The admin page loads them before it draws and gives each a `gb` object (`addView`, `slot`, `api`, `json`, `button`, `modal`, `confirm`, `alert`, `escape`); one that fails to load is reported and skipped.
- Slots, the places in the existing admin UI that extensions can add to: `training.model.actions` (the box that opens on a click on a trained model: add buttons, given the model), and a `.top` and `.bottom` block in every built-in view (`main`, `evals`, `timeseries`, `inferences`, `remember_runs`, `training`) and `topbar` next to the health badges.
- The admin UI's palette is available as CSS variables (`--gb-bg`, `--gb-surface`, `--gb-border`, `--gb-text`, `--gb-muted`, `--gb-accent`, `--gb-ok`, `--gb-err`) for the stylesheets of extensions.
- [docs/admin-extensions.md](docs/admin-extensions.md): how to write an extension (quick start, registering it, the `gb` API, views, slots, a backend, styling, how it works, caveats), and `admin_ui/gligabao-admin.d.ts`, the types of `gb` for editor autocomplete.

### Changed
- Admin UI: the view switching moved from `main.ts` to a new `views.ts` and also handles views and buttons added after the page was built; the page starts after the extensions have loaded (a few milliseconds with none).

## [0.96.1] - 2026-10-24

### Changed
- New page [docs/model-exporting.md](docs/model-exporting.md): how model exporting works inside (the flow of an export request, fetching and verifying the weights, the `gb_trained_model_exports` record, the HTTP API and its statuses, system events, limits) and the contract of the exporter hook. [docs/hooks.md](docs/hooks.md#trained-model-exporters) links to it and its example uses a neutral exporter name.

## [0.96.0] - 2026-10-24

### Added
- Trained model exporters, a new hook: `ServeOptions.TrainedModelExporters` takes a list of `gligabao.TrainedModelExporter{Name, Export}`. `POST /v1/gb/training/models/{id}/exports` with `{"exporter", "options"?}` fetches the model's files from the sidecar to a local directory and calls the named exporter's `Export` callback with it (`ExportTrainedModelRequest`: the trained model, `Dir`, the options, an export ID; result: `Ref` and `Details`), waits for it (synchronous) and answers with the stored export; `502` if fetching or the exporter failed. What an exporter does with the files (upload them to a third party, ...) is up to the embedding program. Exporters are validated at startup. Documented in [docs/hooks.md](docs/hooks.md#trained-model-exporters).
- `GET /v1/gb/training/models/{id}/exports`: the exports of a model, newest first, failed ones too. They are stored in the new table `gb_trained_model_exports` (exporter, options, status running/completed/failed, directory, ref, details, error, duration), created automatically; a system event `training.model_export.completed` / `.failed` is emitted for each.
- The files of an exported model are fetched into `<trained model export dir>/<job id>` (`serve --trained-model-export-dir`, `ServeOptions.TrainedModelExportDir`, default `trained_models` next to the database file). Every file is checked against the size and sha256 recorded for the model; files already there and intact are reused by the next export. gligabao never deletes the directory.
- Sidecar: `GET /models/file?model_path=trained/<job id>&file=<path>` streams one file of a trained model from the Modal models volume (`ai_train/providers/modal/read_model_file.py`), so the Go server can fetch weights; `400` for an invalid path, `404` for a missing file, `502` if it cannot be read. Redeploy nothing on Modal: the sidecar reads the volume itself.

## [0.95.0] - 2026-10-24

### Added
- Gemma 4 31B (`google/gemma-4-31B-it`) as a third model size, `31b`: train and infer functions on the sidecar (`train_31b`, `infer_31b`, default GPU `a100-80gb`), accepted by the training API (`model_size`) and offered in the admin UI training size picker.

## [0.94.3] - 2026-10-23

### Fixed
- Admin UI, audit Open dialog: the little square of a case scored 0 / 5 in the top strip, and the left border of its card, are magenta too (only the score text was).

## [0.94.2] - 2026-10-23

### Changed
- Admin UI, audit dialog: a case scored 0 / 5 in an audit is shown in bold magenta, in the Open view too (it was only in the inline answers table).

## [0.94.1] - 2026-10-23

### Changed
- Admin UI, audit dialog: the past audits no longer have the "Answers, lowest score first" expander; their answers are viewed with the Open button. Evals keep it.

## [0.94.0] - 2026-10-23

### Changed
- Admin UI, training view: the per-model Prompt, Audit and Eval columns are gone. Clicking a trained model's row opens a small box next to the click with the actions: info, prompt, eval, audit (in that order). It closes on an outside click, Escape, scroll or after picking an action.

## [0.93.0] - 2026-10-23

### Changed
- Admin UI, training view: the "Training details and files" block moved out of the trained model's eval dialog into its own dialog, opened by an info-icon button next to the `Prompt` button.

## [0.92.3] - 2026-10-23

### Changed
- Admin UI, training view: trained models get a `Prompt` button (new column) that opens a separate Prompt dialog with the warm indicator, the inference form and the past requests. The model's own dialog now only holds its training details, files and evals.

## [0.92.2] - 2026-10-23

### Changed
- Admin UI, training view: the `Eval` button of a trained model no longer starts an eval right away. It opens the model's dialog at its Evals section, and the eval only runs when you click `Run` (the form's button, formerly `Eval`).

## [0.92.1] - 2026-10-23

### Changed
- Admin UI, training view, datasets: only the right-aligned `Upload` button is shown; it opens a small modal with the file chooser (and `Upload` / `Cancel`). Upload errors show in the modal.
- Admin UI: the native `Choose file` button of file inputs is now styled like the other buttons.

## [0.92.0] - 2026-10-23

### Added
- Admin UI, audit dialog: a square in the dialog's head shows the state of the Modal inference container of the audited model. It blinks while the container starts and loads the model (an audit is running but has no answer yet), is green once the model is loaded, amber when a container holds another model and grey when none is up.

### Changed
- Admin UI: the `Cancel` / `Cancel audit` / `Cancel eval` buttons of audit and eval runs are now just `Stop`.
- Admin UI, audit dialog: the help text under `Training data audit` is now behind a `?` button that opens a small modal.

## [0.91.1] - 2026-10-23

### Changed
- `run_tests.sh` now runs the Go tests and then the Python tests (sidecar and `clients/py`). `-g`/`--go` and `-p`/`--py` select only one of them; without flags both run.

## [0.91.0] - 2026-10-23

### Changed
- Admin UI, training view: the help texts of `Trained models` and `Datasets` are now behind a `?` button that opens a small modal, instead of a block of text under the heading.
- Admin UI, training view: the `Selected job` section is hidden until a job is picked from the list. The newest or running job is no longer selected automatically when the list loads.

## [0.90.0] - 2026-10-23

### Changed
- **`internal/evals_neo` is now `internal/evals`** (package `evals`, import path `.../internal/evals`), and the `gb_neo_*` tables are `gb_*` (e.g. `gb_neo_eval_runs` is `gb_eval_runs`; the indexes lose `neo` too). The `neo` part only marked the migration from the old evals, which is complete. **Breaking:** the eval database must be rebuilt, nothing is migrated. `./run_evals.sh`, the docs and the comments follow.

## [0.89.0] - 2026-10-23

### Changed
- The default keep-alive of the GPU inference containers (`SIDECAR_INFER_IDLE_TIMEOUT_S`) is now `60` seconds instead of `300`: a container shuts down 1 minute after its last request, which costs less idle GPU time, and a request after that pays the model load again. Set `SIDECAR_INFER_IDLE_TIMEOUT_S` to keep the old behaviour. Redeploy the Modal app for the change to take effect. (The training container is not kept warm.)

## [0.88.1] - 2026-10-23

### Changed
- Docs and comments no longer point at the removed `internal/evals`: `docs/evals/experiments.md` and `docs/evals/training.md` describe the `gb_neo_*` tables, statuses (`pending`, `running`, `completed`, `errored`, `cancelled`) and verdicts of `internal/evals_neo` (and its runner and manager in place of the old `experiments` package and `evalsdb` functions), `docs/listings/db-tables.md` lists only the current tables, and the links in `README.md`, `docs/remember.md`, `docs/web-search.md`, `docs/evals/knowledge.md` and `docs/training/audit.md` lead to `internal/evals_neo`. The package comments of `internal/evals_neo`, `internal/training_audits`, `internal/training/db` and `internal/db/relational` are updated the same way.

## [0.88.0] - 2026-10-23

### Removed
- **The old evals package `internal/evals`** (`db` with its sqlite and postgres backends, `experiments`, `knowledge`, `training`, and their READMEs), which nothing of the server used any more; `internal/evals_neo` replaces it. **Breaking:** `internal/db.Open` (and the server and the test helper `dbtest`) no longer create the old tables (`gb_experiments_defs`, `gb_experiment_*`, `gb_knowledge_case_meta`, `gb_training_eval_run_meta`, `gb_training_case_meta`); an existing database keeps them with their data, and they can be dropped by hand. The docs and listings point to `internal/evals_neo`.

## [0.87.0] - 2026-10-23

### Changed
- **Admin UI: the evals views show neo's status and verdict as they are**, not statuses derived from them (`passed`/`failed`/`error`). **Breaking (the JSON of `/v1/gb/admin/api/evals`):** a run and a case run have `status` (`pending`, `running`, `completed`, `errored`, `cancelled`), a case run also `verdict` (`pass`, `fail`, absent if none), `score` and `error`, and a run has `error` and `counts` (`core.Counts`) in place of `total_cases`, `passed_cases`, `failed_cases`, `error_cases` and `judged_cases`. The overview has `totals.counts` in place of `executions`, `passed`, `failed`, `errors` and `judged`, and an experiment has `runs_by_status` in place of `runs_passed` and `runs_failed`. The tables show a status badge and (for a case) a verdict badge, the counts in neo's words (`3 pass · 1 fail · 1 errored of 5`), and a case's detail has its status, verdict and score. The history of a case plots its verdict (or its status if it has no verdict). 
- **Admin UI and training API: the training views use neo's status and verdict too.** **Breaking (the JSON of the evals under `/v1/gb/training`):** a run's `status` is `pending`, `running`, `completed`, `errored` or `cancelled` (was `error` for errored), and the run has `counts` (`core.Counts`) in place of `num_examples` and `num_errored`; a case's `status` is `completed`, `errored` or (live feed only, an answer the judge has not scored yet) `running` (was `judged`, `error`, `answered`), and a completed case has `verdict` (`pass` if the score is at least `core.TrainingPassScore`, else `fail`). `training.RunRunning` and the other `Run*`/`View*` status constants are gone: the views use `core.Status`. The experiment runs' `status` is the same. The live view and the lists of evals and audits in the models dialog show the status badge, the verdict badge and the score as they come (an audit has no verdict, only a score); the audits' JSON already had these statuses, so the UI no longer converts them.

## [0.86.0] - 2026-10-23

### Changed
- **The admin UI and the training API use `internal/evals_neo`.** The evals views of the admin UI (`/v1/gb/admin/api/evals/*`, the web-search totals of the eval database) read the `gb_neo_*` tables, so the runs of `./run_evals.sh` show in it again. An experiment is an `ExperimentDef`, its run an `ExperimentRun`, and a run's cases are those of its knowledge eval runs; the JSON the UI reads is unchanged (the statuses `passed`/`failed`/`error` are made from the status and verdict of the case run). Eval runs that were run on their own (`-experiment ""`) belong to no experiment and are not listed. The evals of trained models (the **Eval** button, `POST /v1/gb/training/models/{id}/evals` and the other eval and experiment endpoints under `/v1/gb/training`) are run and stored through the `training` runner of `internal/evals_neo`; the JSON of the endpoints is unchanged. An eval started with `experiment` is an experiment def with its own experiment run; the experiments listed are those that have a training eval. **Breaking:** the old tables are no longer read, so the eval runs made before this version do not show.
- `internal/evals_neo/runner`: `EvalOptions.OnCreated` (called when the eval run is recorded) and `EnsureExperimentWith` (stores the experiment's params).
- `internal/evals_neo/db`: the reads of the runs, written once for both backends (`db.Reads`, in `db.Store`): the experiment defs, eval defs and case defs, the runs of an experiment, the eval runs (with their metadata) of an experiment run, an experiment or a trained model, the case runs of an eval run (with their metadata and trajectories), the history of a case, trajectories by ID, and `FailRunning`.

### Added
- New package `internal/evals_neo/training` `Manager` (with `feed.go`, `view.go`, `options.go`) and `internal/evals_neo/training/api` (the handlers), which replace the eval manager of `internal/training` and `internal/api/training`.

### Removed
- From `internal/training`: the old run manager (`RunManager`, `RunEvent`, `JoinExperiment`, `HasEval`), and from `internal/api/training` the eval handlers. The old eval runner command `internal/evals/training/cmd` (`./run_evals.sh` runs the one of `evals_neo`). The rest of the old `internal/evals` is still in the tree and used by nothing of the server.

## [0.85.0] - 2026-10-22

### Added
- **`internal/evals_neo`: the runners.** New packages: `runner` (puts the evals of the JSON files in the database as defs, `SyncEval` and `EnsureExperiment`, and records experiment runs, eval runs and case runs as they go: `RunEval`, `EvalRecorder`, `ExperimentRecorder`), `evalfile` (reads the eval files), `knowledge` (the executor of the knowledge evals, ported from the old runner: the checks of the stored facts, chunks, web searches and timeseries, and of the answer), `training` (the executor of the training evals: the engine that asks the model and has the LLM judge the answers in batches), and the commands `knowledge/cmd` and `training/cmd`. `internal/evals_neo/db` got the functions the runners need, in both backends and as `db.Store`: the updates of defs and runs, and the reads of an eval def (with its cases and their metadata) and of an experiment def. A run is stored when it starts and rewritten as its cases finish. The runners do not use anything of `internal/evals` (the old code is still in the tree, to be removed).
- **`internal/evals_neo` is the primary evals package.** `internal/db.Open` (and so every database of the server and of the runners) applies its schema (the `gb_neo_*` tables) next to the old one, `./run_evals.sh` runs its commands, and it has a `README.md`. The tables are listed in `docs/listings/db-tables.md`.

### Changed
- **`./run_evals.sh` runs the new runners**: `go run ./internal/evals_neo/knowledge/cmd` and `go run ./internal/evals_neo/training/cmd`. The flags are those of the old ones, except: the knowledge runner's `-experiment ""` runs the evals on their own (an eval run needs no experiment), and the training runner has no `-no-store` (a run is always stored); the dataset of a knowledge case is named after the eval run (`<case>_run<eval run id>`, was the experiment run's id). **Breaking:** the runs are stored in the `gb_neo_*` tables, which the admin UI's evals views and the Eval button of the server do not read yet (they still use the old tables, which the runners no longer write): a run of `./run_evals.sh` does not show in the admin UI until those move over.
- The old evals code (`internal/evals`, its READMEs and the docs of its tables) is marked as old.

## [0.84.0] - 2026-10-22

### Added
- **`internal/evals_neo`: the verdict of a training case.** A training case run now has a pass/fail verdict: pass if the judge's score (0 to 5) is at least `core.TrainingPassScore` (4), fail if it is below; a case that was not judged has none. The score stays as the detail. The pass/fail counts of a training eval run agree with its `TrainingEvalRunMeta` (`Passed` = `NumCorrect`, `Failed` = `NumPartial` + `NumIncorrect`). This is documented in `core`; nothing enforces or uses it yet.

## [0.83.0] - 2026-10-22

### Changed
- **`internal/evals_neo`: one naming pattern for the per-type tables.** They are all `gb_neo_<kind>_meta_<type>` now: `gb_neo_case_def_meta_<type>` (unchanged), `gb_neo_eval_runs_meta_<type>` (was `gb_neo_eval_runs_<type>_meta`) and `gb_neo_case_runs_meta_<type>` (was `gb_neo_<type>_case_run_meta`). The knowledge trajectories table is `gb_neo_case_runs_meta_knowledge_trajectories` (was `gb_neo_knowledge_case_run_trajectories`), and the indexes follow (`idx_gb_neo_eval_runs_meta_training_model`, `idx_gb_neo_case_runs_meta_knowledge_trajectories_tid`). **Breaking:** data in the old tables is not read any more. Nothing uses these tables yet.

## [0.82.0] - 2026-10-22

### Changed
- **The audit tables lose the `neo` part of their names:** `gb_neo_training_audit_runs` is now `gb_training_audit_runs` and `gb_neo_training_audit_case_runs` is `gb_training_audit_case_runs` (and the index `idx_gb_neo_training_audit_runs_model` is `idx_gb_training_audit_runs_model`). **Breaking:** audits stored in the old `gb_neo_*` tables are not read any more (copy them over or drop them). An existing database that still has the tables of the removed old audit code, also called `gb_training_audit_runs`, must have them dropped first, or `CREATE TABLE IF NOT EXISTS` will keep their old columns.

## [0.81.1] - 2026-10-22

### Changed
- **Docs: the listings have a `TRAINING_AUDIT` section.** `docs/listings/go-structs.md` and `docs/listings/db-tables.md` now list the structs and tables of the training data audits (`internal/training_audits`) in a section of their own instead of among the other training entries.

## [0.81.0] - 2026-10-22

### Changed
- **Admin UI: audits have their own dialog.** The **Audit** button in each row of the trained models list now opens an `audit` dialog for that model (the form with the number of questions and the judge's batch size, and the list of its past audits, with their live view), so a model is audited in place. The audit section is no longer in the trained model's dialog, which keeps the inference and the evals. The **Eval** button is unchanged.

## [0.80.0] - 2026-10-22

### Removed
- **The old training data audits are removed**: the package `internal/training/audits`, the `AuditManager` and the audit endpoints of `internal/api/training`, the audit functions of `internal/evals/db` (`RecordTrainedModelAuditRun`, ... in both backends), `evalsdb.TrainedModelKindAudit`, the `Dataset` and `DatasetSHA256` fields of `evalsdb.TrainedModelRun`, and `trainingeval.ParseExamples`. The audits are those of `internal/training_audits` (see 0.79.0). The schema of the evals no longer creates the tables `gb_training_audit_runs` and `gb_training_audit_cases`; an existing database keeps them with the audits made before 0.79.0 (the server does not read them), and they can be dropped by hand. The docs (`docs/training/audit.md`, the listings) describe the new audits.

## [0.79.0] - 2026-10-22

### Changed
- **The server and the admin UI now use the new training data audits of `internal/training_audits`.** The routes are the same (`POST/GET /v1/gb/training/models/{id}/audits`, `GET /v1/gb/training/audits/{id}`, `.../events`, `.../cancel`), but they are served by `training_audits/api`, and the audits are stored in the new tables `gb_neo_training_audit_runs` and `gb_neo_training_audit_case_runs` (created when the database is opened, `training_audits.Open`). **The audits that were run before this version stay in the old `gb_training_audit_*` tables and no longer show in the admin UI.** The JSON of an audit changed: counts are in `counts` (`total`, `errored`, ...), the cost is `cost_usd`, a failed audit is `errored`, and the case runs are `case_runs` with `judge_score` and `judge_reason`. The admin UI turns this into the shape it shows evals in (`auditRun`, `auditCase` in `eval_live.ts`). The evals are unchanged. The old audit code (`internal/training/audits`, `AuditManager`) is no longer used by the server.

## [0.78.0] - 2026-10-22

### Added
- **`internal/training_audits`: the engine, the manager, the live feed and the HTTP handlers of the new training data audits.** `Run` is the engine: it asks the trained model the dataset's examples one at a time, has the LLM judge grade them in batches (one call per batch, a retry for what it missed), and reports each batch as `core.AuditCaseRun`s and a `Progress` (the run's `Counts`, `AuditStats` and cost); it gives up after repeated batches of only failures, and when it is cancelled it hands over the cases it had reached as `cancelled`. `Manager` starts an audit (`Start`, with `Options`), runs it in the background, one at a time per trained model, writes every batch (its case runs and the run's updated progress) in one transaction, and lists, reads (`GetRun`, `GetRunWithCaseRuns`), cancels and watches (`Watch`) the audits; audits that a restart interrupted are marked errored when it is made. `Ops` (`SQLiteOps`, `PostgresOps`, `OpsFor`) is the database backend it works over. `Feed` and `Event` are the live feed: a snapshot, an `answer` per question as the model answers it, a `batch`, an `end`. The package `training_audits/api` has the handlers (`StartOf`, `ListOf`, `GetOf`, `CancelOf`, `EventsOf` and `Register` to put them on a mux under a path prefix); `GET /audits/{id}` answers the `AuditRun` with its `case_runs`.
- **`internal/training_audits/db`: update, finish, get and list, in both `db/sqlite` and `db/postgres`.** `UpdateAuditRun` (status, counts, statistics, cost, times), `FinishAuditRun`, `FailRunningAuditRuns` (also ends the pending ones), `GetAuditRun`, `ListAuditRuns` and `ListAuditCaseRuns`, plus `db.ErrNotFound` and `db.Store`, the functions of a backend as one value (`sqlite.Store`, `postgres.Store`). `db.Execer` gains `QueryContext`. Case runs are append-only, so there is no update of a case run.
- `internal/training_audits/audittest`: databases per backend (SQLite, and PostgreSQL with `POSTGRES_TEST_DSN`), a fake sidecar, a fake judge and a dataset directory for the tests. Nothing in the server uses the package yet, and the old audits keep working unchanged.

## [0.77.0] - 2026-10-22

### Added
- **`internal/training_audits`: new package for the training data audits of trained models, detached from the evals.** Built like `internal/evals_neo` (same vocabulary, rules and layout) but sharing no types, tables or code with it or with `internal/evals`. `core` has the data model: `AuditRun` (one audit of a trained model over one dataset, with its `AuditStats` and `Counts`) and `AuditCaseRun` (one dataset example, asked and judged; `Status` is a lifecycle, the judge's `JudgeScore` is the outcome). `db/sqlite` and `db/postgres` have the schema (tables `gb_neo_training_audit_runs` and `gb_neo_training_audit_case_runs`, next to the old `gb_training_audit_*` ones) and `CreateAuditRun` and `CreateAuditCaseRun`. The dataset loader of `internal/training/audits` is ported as `LoadDataset` (with its own `Example` and `ParseExamples`). Only creation for now; nothing uses the package yet, and the old audits keep working unchanged.

## [0.76.0] - 2026-10-22

### Added
- **`internal/evals_neo`: eval runs have type-specific metadata, like case runs.** The statistics of an eval run as a whole differ between the eval types, so each type has its own struct and table keyed by the eval run, reached through `EvalRun.Meta`: `KnowledgeEvalRunMeta` (`gb_neo_eval_runs_knowledge_meta`: chunks, ATIF steps, remember and recall calls and their cost, checks passed and failed) and `TrainingEvalRunMeta` (`gb_neo_eval_runs_training_meta`: trained model, judge model, answered, judged, correct, partial and incorrect counts, score sum, judge batches, calls, tokens and cost). New `CreateKnowledgeEvalRunMeta` and `CreateTrainingEvalRunMeta` in both `db/sqlite` and `db/postgres`.

### Changed
- **`internal/evals_neo`: `EvalRun` has a `Type`, tied by composite keys.** `gb_neo_eval_runs` has a `type` column that must be that of its eval def, and a case run must have the type of its eval run. `CreateEvalRun` writes it, so callers must set `EvalRun.Type`.

## [0.75.0] - 2026-10-22

### Added
- **`internal/evals_neo/db`: functions that create the records of each table, in both `db/sqlite` and `db/postgres`.** `CreateEvalDef`, `CreateCaseDef`, `CreateKnowledgeCaseDefMeta`, `CreateTrainingCaseDefMeta`, `CreateExperimentDef`, `CreateExperimentDefEval`, `CreateExperimentRun`, `CreateEvalRun`, `CreateCaseRun`, `CreateKnowledgeCaseRunMeta`, `CreateKnowledgeTrajectory` and `CreateTrainingCaseRunMeta`. Each writes one table, takes a `*sql.DB` or a `*sql.Tx` (`db.Execer`), and sets the generated ID and the times on the record. Only creation for now; nothing uses them yet.

## [0.74.0] - 2026-10-22

### Changed
- **`internal/evals_neo`: the type-specific parts of cases move out of the universal case tables into one metadata table per eval type.** `CaseDef` and `CaseRun` (tables `gb_neo_case_defs`, `gb_neo_case_runs`) keep only what every eval shares, plus a `type` column tied to the eval's type by a composite key; their `Input`, `Expected`, `Params`, `Output` and `Details` payloads are gone (so is `core.Payload`). Each type has its own structs and tables keyed by the case def or case run: `gb_neo_case_def_meta_knowledge`, `gb_neo_case_def_meta_training`, `gb_neo_knowledge_case_run_meta` (with `gb_neo_knowledge_case_run_trajectories`) and `gb_neo_training_case_run_meta`, reached through `CaseDef.Meta` and `CaseRun.Meta`. A new eval type adds its own tables. Nothing uses them yet.

## [0.73.0] - 2026-10-22

### Added
- **`internal/evals_neo/core`: the case structs of the knowledge and training evals (`KnowledgeCase`, `TrainingCase`).** They mirror the JSON cases of `bin/evals_knowledge` and `bin/evals_training`, and are split into the parts a `CaseDef` stores in `Input`, `Expected` and `Params` (`KnowledgeInput`, `KnowledgeExpected`, `KnowledgeParams`, `TrainingInput`, `TrainingExpected`). The Types are `TypeKnowledge` and `TypeTraining`. Nothing uses them yet.

## [0.72.0] - 2026-10-22

### Added
- **`internal/evals_neo/db`: the schema of the rewritten evals data model, as `db/sqlite` (`sqlite.Schema`) and `db/postgres` (`postgres.Schema`).** It has tables `gb_neo_eval_defs`, `gb_neo_case_defs`, `gb_neo_experiment_defs`, `gb_neo_experiment_def_evals` (the ordered eval list of an experiment), `gb_neo_experiment_runs`, `gb_neo_eval_runs` and `gb_neo_case_runs`. Nothing applies it yet.

### Changed
- **The structs of `internal/evals_neo` are moved to the subpackage `internal/evals_neo/core`.** Nothing used them yet.

## [0.71.0] - 2026-10-22

### Added
- **New package `internal/evals_neo`: the data model of the rewritten evals system (structs only, no DB tables or logic yet).** It defines `ExperimentDef`, `ExperimentRun`, `EvalDef`, `EvalRun`, `CaseDef` and `CaseRun`, with one ID type per record, a run lifecycle `Status` kept apart from the case `Verdict`, and `Counts`/`Timing` shared by the runs. Nothing uses it yet; the existing `internal/evals` is unchanged.

## [0.70.0] - 2026-10-21

### Changed
- **The `gb_experiment_case_results` table is renamed `gb_experiment_case_runs` (breaking: SQLite and PostgreSQL eval databases must be rebuilt, nothing is migrated).** It holds one row per case in a run (the outcome of that case execution); its indexes are renamed `idx_gb_experiment_case_runs_run` and `idx_gb_experiment_case_runs_training_case` too. The `case_result_id` columns of the tables that reference it are now `case_run_id`. The admin API follows: the `case_results` JSON fields are `case_runs`, `case_result_id` is `case_run_id`, and `GET /v1/gb/admin/api/evals/case_results/{id}/graph` is `.../evals/case_runs/{id}/graph` (the admin UI is updated). In Go, `ExperimentCaseResult` is `ExperimentCaseRun` (and `RecordExperimentCaseResult`, `GetExperimentCaseResultDataset`, `experiments.CaseResultDataset`, `Run.CaseResults` are renamed alike). The queries and the docs use the new names.

## [0.69.0] - 2026-10-21

### Changed
- **The `gb_experiment_trajectories` table is renamed `gb_experiment_case_runs_trajectories` (breaking: SQLite and PostgreSQL eval databases must be rebuilt, nothing is migrated).** It holds the ATIF trajectory references of one case result (one case in one run); its index is renamed `idx_gb_experiment_case_runs_trajectories_tid` too. The queries and the docs use the new name.

## [0.68.0] - 2026-10-21

### Changed
- **The `gb_experiments` table is renamed `gb_experiments_defs` and `gb_experiment_cases` is renamed `gb_experiment_cases_defs` (breaking: SQLite and PostgreSQL eval databases must be rebuilt, nothing is migrated).** `gb_experiments_defs` holds the definition of an experiment (name, description, config) and `gb_experiment_cases_defs` the cases that belong to it (one row per distinct case); `gb_experiment_runs` and `gb_experiment_case_results` hold the executions. The foreign keys, the queries and the docs use the new names.

## [0.67.0] - 2026-10-20

### Changed
- **The training API works with one database (breaking).** `training.Database` (a named database with its datasets directory) and `training.Pick` are gone: the training code and the handlers take the `*sql.DB` and, where they need it, the training datasets directory (`StartJobOf(db, datasetDir, sc, mon)`, `UploadDatasetOf(db, datasetDir)`, `NewAuditManager(ctx, db, datasetDir, sc, llm)`, `training.NewMonitor(ctx, db, sc)`, ...). The `?db=` parameter of the `/v1/gb/training/` endpoints is removed (it was always the one main database; it is now ignored), and the feed events no longer carry a `db` field. A dedicated training database can be added back when it is needed.

## [0.66.3] - 2026-10-19

### Changed
- Internal reorganisation: everything in `internal/api/training` that is not HTTP moved to `internal/training` (package `training`, next to `internal/training/db`): the datasets directory and its manifests (`DiscoverDatasets`, `ListDatasets`, `SaveDataset`, `PreviewDataset`, `ValidateDataset`), starting and stopping jobs (`StartJob`, `StopJob`, `JobHistory`), the `Monitor`, inferences (`Infer`), and the evals and audits (`RunManager` with its `RunStream`, `Generator`, `CaseRow`, `RunProgress`, `LoadModelDataset`). Failures are `*training.Error` with a `Kind`, which the handlers turn into the HTTP status. `internal/api/training` now only holds the handlers (`StartJobOf`, `EvalManager`, ...), which read the request and write the response; they take `training.Database`, `*training.Monitor` and `training.Inferer` from the new package. Endpoints and behaviour are unchanged.

## [0.66.2] - 2026-10-19

### Changed
- Internal reorganisation: all database code for training moved from `internal/db/relational` to a new `internal/training/db` package (with `model`, `sqlite` and `postgres` subpackages): the training job runs and their events, the trained models and their inferences, and the training datasets. Their tables and types (`trainingdb.TrainedModel`, `trainingdb.TrainingJobRun`, ...) are no longer part of `relational`; `db.Open` applies the training schema after the relational and graph ones and before the eval ones. Tables, API and behaviour are unchanged.
- Internal reorganisation: all database code for evals moved from `internal/db/relational` to a new `internal/evals/db` package (with `model`, `sqlite` and `postgres` subpackages, like `internal/db/graph`): the experiments, runs and case results of the knowledge evals, and the eval and audit runs of trained models. Their tables and types (`evalsdb.TrainedModelRun`, `evalsdb.ExperimentRun`, ...) are no longer part of `relational`; `db.Open` applies the eval schema after the relational and graph ones. Tables, API and behaviour are unchanged.

## [0.66.1] - 2026-10-19

### Changed
- Internal reorganisation: the eval code now lives in one package tree, `internal/evals/` (`experiments/`, `knowledge/`, `training/` and the evals README). The top-level `evals/` directory and `internal/experiments` are gone. The eval runners are started as `go run ./internal/evals/knowledge` and `go run ./internal/evals/training/cmd` (`./run_evals.sh` already does this); behaviour is unchanged.

## [0.66.0] - 2026-10-19

### Removed
- The unused placeholder table `gb_items` (SQLite and PostgreSQL). Nothing read or wrote it. It is dropped from existing databases on startup.

## [0.65.1] - 2026-10-19

### Changed
- The ontology parser moved from `internal/ontology` to `internal/memory/memory_ontology`, as it is part of the memory subsystem. The package is now `memory_ontology`. No behaviour change.

## [0.65.0] - 2026-10-19

### Changed
- The example ontology moved from `ontology/` to `bin/ontology/`, next to the other static definitions (evals, datasets, config). Nothing reads it at runtime; docs and tests point to the new path.

## [0.64.1] - 2026-10-19

### Fixed
- Stale comments and the `-eval` flag help of `evals/knowledge` (and the `Eval` field comment in `internal/experiments`) said the eval is the JSON file name; they now say it is the `name` set in the file. No behaviour change.

## [0.64.0] - 2026-10-19

### Changed
- The eval files of `bin/evals_knowledge/` and `bin/evals_training/` are no longer a bare list of cases but a map: `name` is the name of the eval the file represents and `cases` the list of cases. The loaders (`evals/knowledge`, `evals/training`) read the eval name from `name` (required) instead of the file name; old list-style files are rejected.

## [0.63.1] - 2026-10-19

### Fixed
- Stale paths of the eval definitions in comments and READMEs (`evals/README.md`, `evals/training/README.md`, `evals/training/dataset.go`) now say `bin/evals_training/*.json`, and the admin UI's live-view comment names the real `/v1/gb/training/evals/<id>/events` URL. No behaviour change.

## [0.63.0] - 2026-10-19

### Changed
- `./run_evals.sh -t training` has defaults: without `-model` it evaluates the newest trained Gemma 4 4B model of the database (`evals/training/cmd` takes `-model 0`/no flag as "the newest 4b"), and it starts the sidecar the way `./run_server_local.sh` does (if nothing answers on the health endpoint and the URL is local; it is stopped when the run ends). Listing evals or models does not start it.

## [0.62.0] - 2026-10-19

### Changed
- **The eval definitions are static files in `bin/`, no longer embedded in the code (breaking for `go`-API users of `evals/training`, and for deployments of the server).** `evals/knowledge/evals/` is now `bin/evals_knowledge/` (the evals and `corpus/`) and `evals/training/evals/` is `bin/evals_training/`, next to `bin/datasets_training/`; both are tracked in git like it.
  - The knowledge runner reads `bin/evals_knowledge` by default (`-evals dir` for another one; it is relative to the working directory, so run it from the repository root, as `./run_evals.sh` does).
  - The training evals are read from disk by the server, from the new `serve --training-eval-dir` (`ServeOptions.TrainingEvalDir`, `db.Config.TrainingEvalDir`; default: `evals_training` next to `--db`, so `bin/evals_training`) and by the command (`-evals dir`, default `bin/evals_training`). The Docker image copies them to `/app/evals_training` and passes the flag. In Go, `trainingeval.LoadEvals`, `Evals` and `EvalNames` take the directory, and `training.NewEvalManager` and `DefinitionsOf` too.

## [0.61.0] - 2026-10-19

### Changed
- **The server's eval of a trained model now runs real evals, and evals and audits share their types, shapes and code (breaking for the eval database, the training API and the admin API: existing eval and audit databases must be recreated, nothing is migrated; SQLite and PostgreSQL).** The Eval button used to be the audit's twin: it only knew the `finetune_dataset` scheme (the model's own training dataset, what the audit does), through its own manager, tables and endpoints, while the embedded eval cases (`evals/training/evals/*.json`) were only run by the command line and never stored. An eval now asks the cases of an eval, which the model never saw; asking its own dataset is the audit's job alone.
  - **Evals have cases.** `POST /v1/gb/training/models/{id}/evals` takes `eval` (the name of an eval; default: the eval named like the model's training dataset) and `cases` (only the cases with these names), next to `limit`, `batch_size`, `judge_model`, `max_tokens`, `temperature` and `experiment`. `scheme` is gone (`finetune_dataset` is gone: use an audit), and so is the dependence on the training datasets directory: the cases are in the eval. `400` for an unknown eval or case, or when no eval is named like the model's dataset (and `eval` is not given). New `GET /v1/gb/training/eval-definitions` lists the evals the server can run, with their cases. The admin UI's Eval section has a choice of eval (the one named like the model's dataset is preselected), and shows each case's name.
  - **The command line stores its runs.** `./run_evals.sh -t training -model ID` does what the Eval button does (same eval choice, same questions, same judge) and stores the run, its cases and the judge's calls in the database, so the admin UI shows it; `-no-store` keeps the old print-only behaviour. Without `-e` it runs the eval named like the model's dataset. The stale claims in `evals/README.md` and the runner's comment that it works "as the Eval button does" are now true, and the README's description of an eval ("cases the model never saw") too.
  - **Names.** `case_name` of a training case result is now the case's name (as for a knowledge case), not the example's index in a dataset. The eval embedded as `world_knowledge_base.json` is `world-knowledge-base.json`: an eval is named after the training dataset it is about, so the eval and the dataset have the same name. `gb_training_eval_run_meta` has the run's `eval` instead of `scheme`, `dataset` (which repeated the eval column of the run's case results, with the dataset's name) and `dataset_sha256`; an eval run has no dataset any more (an audit still has `dataset` and `dataset_sha256`).
  - **One type and one set of field names for the two kinds of run.** `relational.TrainedModelEvalRun` and `TrainedModelAuditRun` are one `TrainedModelRun` (with `Kind` `eval` or `audit`, `Eval` for an eval and `Dataset`/`DatasetSHA256` for an audit), and `TrainedModelCaseResult` and `TrainedModelAuditCase` are one `TrainedModelCase` (with the case's `Name` for an eval's). The JSON of a case has `run_id` (was `eval_run_id` or `audit_run_id`), the run has `kind`. The detail endpoints answer `{"run": ..., "cases": [...]}` and the SSE events carry the run in `run`, for evals and for audits alike (was `eval` / `audit`; the lists stay `{"evals": [...]}` and `{"audits": [...]}`). `ListTrainedModelCaseResults` is `ListTrainedModelEvalCases`. In the Go API `training.EvalEvent` and `AuditEvent` are `RunEvent`; `EvalParams` and `AuditParams` are `RunParams`.
  - **One manager.** `EvalManager` and `AuditManager` are thin over one `runManager` (`internal/api/training/runs.go`, `runs_stream.go`) that holds the background runner, the list, detail, cancel and live-feed endpoints, which were two copies; only the endpoint that starts a run (where the cases come from) is specific to each. The judge calls are recorded as `training_eval_judge` (was `eval_judge`) and `training_audit_judge`, and their stage constants are one `StageJudge`; the log fields are `run_id` and `kind` (were `eval_run_id`, `audit_run_id`).
  - Docs: `docs/evals/training.md`, `docs/training/audit.md`, `evals/README.md`, `evals/training/README.md`, `docs/evals/experiments.md` and the schema comments describe the above.

## [0.60.0] - 2026-10-19

### Changed
- **Each status word and each counter of an eval means one thing (breaking for the eval database, the training API and the admin API: existing eval and audit databases must be recreated, nothing is migrated; SQLite and PostgreSQL).**
  - `failed` meant three things: a knowledge check did not hold, the model or the judge errored (training), or a run itself errored. Now `failed` is only a verdict about checks, so only the knowledge evals have it, and `error` means "could not be run to the end" everywhere. A training case is `judged` or `error` (was `failed`), a training eval or audit run is `running`, then `completed`, `error` or `cancelled` (was `failed`). The knowledge statuses are unchanged (case: `passed`, `failed`, `error`; run: `passed` or `failed`, `failed` when at least one case did not pass). The CHECKs of `gb_experiment_runs`, `gb_experiment_case_results`, `gb_training_audit_runs` and `gb_training_audit_cases` follow, so a database made by an older version rejects the new values. Runs that a restart interrupted are set to `error`.
  - Training counters: `num_failed` is `num_errored` (`gb_training_eval_run_meta`, `gb_training_audit_runs`, and `num_errored` in the eval and audit JSON of the API). Go: `TrainedModelRunFailed`/`TrainedModelCaseFailed` are `TrainedModelRunErrored`/`TrainedModelCaseErrored` (value `error`), `trainingeval.CaseFailed` is `CaseErrored`, `Progress.Failed` is `Errored`, `NumFailed` is `NumErrored`.
  - `passed_cases` of a training run was the number of *judged* cases (a count, not a pass) and `failed_cases` was "all the others", including the examples not reached after a cancel. `gb_experiment_runs` now has one count per case status and nothing else: `passed_cases`, `failed_cases`, `error_cases` and the new `judged_cases`, in `ExperimentRun` as `PassedCases`, `FailedCases`, `ErrorCases` and `JudgedCases` (JSON `error_cases`, `judged_cases`). Knowledge runs fill the first three, training runs the last two, the unused ones are 0. `total_cases` minus the four is the cases that were not reached. A knowledge run's `failed_cases` no longer includes the cases that errored (they are `error_cases`).
  - The admin API's eval totals have `errors` and `judged` next to `passed` and `failed`; the admin UI's run table has an *Errors* column, and the live view of an eval or audit shows `error` and "errored" where it showed `failed`.

## [0.59.1] - 2026-10-19

### Changed
- The status words of the runs and cases of a trained model are Go constants defined once, in `internal/db/relational/model/trained_model_status.go`, instead of one set for evals and another for audits: `TrainedModelRunRunning`, `TrainedModelRunCompleted`, `TrainedModelRunFailed`, `TrainedModelRunCancelled` (were `TrainedModelEvalRun...` and `TrainedModelAuditRun...`) and `TrainedModelCaseJudged`, `TrainedModelCaseFailed`, `TrainedModelCaseAnswered` (were also `TrainedModelAuditCase...`). The engine's `trainingeval.CaseJudged` and `CaseFailed` are those same constants, so evals, audits and the engine cannot use different words, and a typo does not compile. The words themselves, the API and the schema are unchanged.
- The admin UI's live view has the same words as TypeScript constants (`RunStatus`, `CaseStatus` in `eval_live.ts`) instead of string literals.

## [0.59.0] - 2026-10-19

### Changed
- **Evals and audits of trained models use the same statuses (breaking for the eval database and the training API: existing eval databases must be recreated, nothing is migrated; SQLite and PostgreSQL).** The two kinds of run share the engine and the admin UI's live view, but an eval's run ended `passed` and its cases were `passed` while an audit's run ended `completed` and its cases were `judged`. Now both use one vocabulary: a run is `running`, then `completed`, `failed` or `cancelled`, and a case is `judged` or `failed` (plus `answered` in the live feed, never stored).
  - Evals: the status of a finished eval and of a training experiment run is `completed` (was `passed`), and the status of a case is `judged` (was `passed`). The audits are unchanged. The CHECKs of `gb_experiment_runs` (training: `completed`, `failed`, `cancelled`) and `gb_experiment_case_results` (training: `judged`, `failed`) follow, so a database created by an older version rejects the new values.
  - Why: `passed` meant two things for training. In the database a case was `passed` when it was judged, even with a score of 0, while the eval CLI (`evals/training/cmd`) counted a case as passing only with a score of 4 or 5. The word now belongs to the knowledge evals alone, where it is a verdict; for training, `passed_cases` of a run is the number of `judged` cases (a count, not a verdict) and the share of correct answers is `correct_rate`.
  - Go: `TrainedModelEvalRunPassed` is `TrainedModelEvalRunCompleted` and `TrainedModelCasePassed` is `TrainedModelCaseJudged`. The statuses of the trained-model evals and audits are no longer described as `Experiment*` constants (those are the knowledge evals': `ExperimentRun.Status` and `ExperimentCaseResult.Status` list only them); `ExperimentFailed` and `ExperimentErrored` mean only what they mean for knowledge (a check did not hold; the case could not be run), and training has its own `...Failed` constants. The engine's statuses (`trainingeval.CaseJudged`, `CaseFailed`) are stored as they are (the conversion `judged` to `passed` in the eval path is gone), and a test checks that evals and audits agree on every status word. `trainingeval.PassScore` and `Progress.PassRate` are `CorrectScore` and `CorrectRate`: in the engine a score of 4 or 5 is "correct", not "passed".
  - The 0.57.0 entry mentions a status constant `ExperimentCompleted`; it does not exist (the training statuses are the `TrainedModelEvalRun...` ones above).

### Fixed
- **The live view of a training data audit showed no results.** `admin_ui/src/eval_live.ts` (shared by evals and audits) only recognised the eval's `passed`, so an audit's judged cases were skipped in the summary (0 judged, no mean score, no correct share), its `completed` badge was drawn as "active" and the "Finished." message never appeared. The view now handles the one vocabulary above, and `training.ts` no longer needs a badge that accepts both words.

## [0.58.0] - 2026-10-19

### Added
- **Training data audit of trained models, separate from evals.** Asking a trained model the questions of its *own* fine-tuning dataset is not an eval: every case is something the model was trained on, so the score says whether the training took (memorization / capacity, a too-low learning rate, prompt/format bugs) and, through the examples the model keeps failing, which training data is bad (label noise, contradictions); it says nothing about generalization, which is what an eval, with cases the model never saw, is for. The audit now has its own code, tables and API, apart from the evals, which are untouched and stay for the dedicated eval cases coming next.
  - Admin UI: a trained model has an **Audit** button (a column of the models table and a "Training data audit" section of the model's dialog) next to the existing **Eval** one; both open the same live view.
  - API: `POST /v1/gb/training/models/{id}/audits` (body: `limit`, `batch_size`, `judge_model`, `max_tokens`, `temperature`; no `scheme`, no experiments), `GET /v1/gb/training/models/{id}/audits`, `GET /v1/gb/training/audits/{id}`, `GET /v1/gb/training/audits/{id}/events` (SSE, the run is in the `audit` field of the events) and `POST /v1/gb/training/audits/{id}/cancel`.
  - Schema (SQLite and PostgreSQL, created on start-up, nothing existing is touched or migrated): `gb_training_audit_runs` (one row per audit: the model, status, dataset, judge, counters and score) and `gb_training_audit_cases` (one row per example). Deleting a trained model deletes its audits.
  - Go: `relational.TrainedModelAuditRun` and `TrainedModelAuditCase` with `RecordTrainedModelAuditRun`, `SaveTrainedModelAuditRunBatch`, `FinishTrainedModelAuditRun`, `FailRunningTrainedModelAuditRuns`, `GetTrainedModelAuditRun`, `ListTrainedModelAuditRuns` and `ListTrainedModelAuditCases`; `training.AuditManager` in `internal/api/training`. The judge's calls are recorded in `gb_inferences` as type `training_audit_judge` (the evals' stay `eval_judge`). The audit reuses the engine of `evals/training` (one question at a time to the model, judged in batches).
  - Docs: `docs/training/audit.md` (what an audit is for, how it differs from an eval, the API and the tables).

### Changed
- The model dialog and the models table of the admin UI call the two checks by their names: *Training data audit* and *Evals* (the eval section says that the server's eval still reads the model's training dataset until evals have cases of their own). The shared UI code (`admin_ui/src/training.ts`, `eval_live.ts`) handles both kinds of run.
- The eval code is unchanged: `POST /v1/gb/training/models/{id}/evals` and the `finetune_dataset` scheme still work as before.

## [0.57.0] - 2026-10-19

### Changed
- **A training eval has one case result per example (breaking for the eval database and the training API: the tables must be rebuilt, nothing is migrated; SQLite and PostgreSQL).** "Case result" now means the same for both kinds of eval: one row of `gb_experiment_case_results` per case. Before, a training eval run was ONE such row (`case_name ''`) and its examples were in `gb_training_case_results`.
  - Schema: a training case is a `gb_experiment_case_results` row (`eval` = the dataset, `case_name` = the example's index, unique per run through a partial unique index; `status` `passed` when judged (whatever the score), `failed` otherwise; `error`) with a `gb_training_case_meta` row (`idx`, `batch`, `instruction`, `input`, `reference`, `response`, `score`, `reason`, tokens, `duration_ms`), the counterpart of `gb_knowledge_case_meta`. `gb_training_case_results` is gone. The eval run is now just the run: `gb_training_eval_run_meta` is keyed by `run_id` (was `case_result_id`) and also holds the `judge_cost_usd` and the `error` that were columns of the whole-eval result row; the status and times are the run's. `gb_experiment_cases` lists an experiment's training cases (one per example) instead of the whole eval with `case_name ''`.
  - Go: the ID of a `TrainedModelEvalRun` is the ID of its `gb_experiment_runs` row (was that of the whole-eval result row); `TrainedModelCaseResult.ID` is the ID of its case result row and `EvalRunID` that of the run. `TrainingExperimentRun.EvalRunID` is gone (`ID` is the eval run's). New status constant `ExperimentCompleted`.
  - Training API: the IDs of evals and training experiment runs are the run IDs, and a training experiment run has no `eval_run_id` (its `id` is the eval's).

## [0.56.0] - 2026-10-19

### Changed
- **A set of cases is an eval; there are no suites (breaking for the eval database: the tables must be rebuilt, nothing is migrated; SQLite and PostgreSQL).** An *eval case* (a *case*) is one input/output combination, plus metadata, to be evaluated; cases are grouped into *evals*; a *run* executes cases (or a whole eval) once; an *experiment* is a named series of runs. What was an "eval suite" is now an **eval**, and "suite" is no longer a concept anywhere (nothing groups evals together). The word eval keeps meaning the whole activity too.
  - Schema: the column `suite` of `gb_experiment_cases` and `gb_experiment_case_results` is `eval`; `gb_training_suite_run_meta` is `gb_training_eval_run_meta` (and its index and delete trigger/function follow), and `suite_run_id` of `gb_training_case_results` is `eval_run_id`.
  - Go: `CaseRef.Suite`, `ExperimentCaseResult.Suite`, `experiments.CaseOutcome.Suite` and `experiments.CaseResult.Suite` are `Eval`; `TrainedModelSuiteRun` is `TrainedModelEvalRun` (with `RecordTrainedModelEvalRun`, `GetTrainedModelEvalRun`, `ListTrainedModelEvalRuns`, `SaveTrainedModelEvalRunBatch`, `FinishTrainedModelEvalRun`, the `TrainedModelEvalRunRunning/Completed/Failed/Cancelled` statuses, ...), `TrainedModelCaseResult.SuiteRunID` is `EvalRunID`, `TrainingExperimentRun.SuiteRun` / `SuiteRunID` are `EvalRun` / `EvalRunID`.
  - Admin API (`/v1/gb/admin/api/evals/...`): the `suite` of a case result and of an experiment's cases is `eval`, and `GET /experiments/{id}/history?suite=..&name=..` is `?eval=..&name=..` (its answer has `eval`). Training API: `suite_run_id` (of a case and of a training experiment run) is `eval_run_id`. The URLs of the training evals (`/v1/gb/training/models/{id}/evals`) are unchanged: the API and the UI call an eval run of a trained model just an eval.
  - Eval runner (`go run ./evals/knowledge`): the directory `evals/knowledge/suites/` is `evals/knowledge/evals/`; the flags `-suites dir`, `-suite name` and `-list-suites` are `-evals dir`, `-eval name` and `-list-evals`; the run's `params` keys `suites_dir` and `suite` are `evals_dir` and `eval`. `run_evals.sh` takes `-e|--eval NAME` (was `-s|--suite NAME`).
  - Admin UI: the Evals block has an *Eval* column and "eval/case" labels where it said suite.
  - Docs, schema comments and READMEs say eval where they said eval suite, suite or "suite run" (now *eval run*).


## [0.55.0] - 2026-10-19

### Changed
- **The outcome of a case in a run is a case result, everywhere (breaking for the eval database: the tables must be rebuilt, nothing is migrated; SQLite and PostgreSQL).** The table `gb_experiment_results` is `gb_experiment_case_results`, and the column that points to it, `result_id`, is `case_result_id` (in `gb_knowledge_case_meta`, `gb_training_suite_run_meta` and `gb_experiment_trajectories`). A training suite run is still one row of that table (`case_name ''`) until training evals have cases of their own.
  - Go: `ExperimentResult` is `ExperimentCaseResult` (`experiments.Result` is `experiments.CaseResult`), `ExperimentRun.Results` is `CaseResults`, `ExperimentTrajectory.ResultID` is `CaseResultID`, `RecordExperimentResult` and `GetExperimentResultDataset` are `RecordExperimentCaseResult` and `GetExperimentCaseResultDataset`, `experiments.ResultDataset` is `experiments.CaseResultDataset`.
  - Admin API (`/v1/gb/admin/api/evals/...`): a run's `results` is `case_results`, a trajectory's `result_id` is `case_result_id`, `GET /runs/{id}/web-searches` answers `case_results` (each with `case_result_id`) and `GET /results/{id}/graph` is `GET /case_results/{id}/graph`.

## [0.54.0] - 2026-10-19

### Changed
- **A case's history is made of its results.** `ExperimentCasePoint` is gone: `ListExperimentCaseHistory` and `experiments.CaseHistory` return the case's `ExperimentResult`s over the runs of the experiment (oldest run first, without trajectories), the same type a run's cases have.
- The admin API's `GET /v1/gb/admin/api/evals/experiments/{id}/history` sends each point with only what the UI plots (`run_id`, `run_started_at`, `status`, `problems`, `passed_checks`, `error`, `steps`, `started_at`, `finished_at`); `result_id`, `run_status` and `cost_usd` are no longer in it.

## [0.53.0] - 2026-10-19

### Changed
- **Eval terminology: an eval case is one input/output combination (plus metadata) to be evaluated, and cases are part of an eval suite.** What the code, schema, API and docs called an "eval" when it meant one case of a suite is now a **case** everywhere (**breaking for the eval database: the tables must be rebuilt, nothing is migrated**; SQLite and PostgreSQL):
  - tables and columns: `gb_experiment_evals` is `gb_experiment_cases`, `eval_name` is `case_name`, `total_evals` / `passed_evals` / `failed_evals` are `total_cases` / `passed_cases` / `failed_cases`, `gb_knowledge_eval_meta` is `gb_knowledge_case_meta`;
  - Go: `EvalRef` is `CaseRef`, `Experiment.Evals` is `Experiment.Cases`, `ExperimentRun.TotalEvals` / `PassedEvals` / `FailedEvals` are `TotalCases` / `PassedCases` / `FailedCases`, `ExperimentEvalPoint` is `ExperimentCasePoint`, `experiments.EvalHistory` and `ListExperimentEvalHistory` are `CaseHistory` and `ListExperimentCaseHistory`, `admin.EvalHistory` is `admin.EvalCaseHistory`;
  - admin API (`/v1/gb/admin/api/evals/...`, URLs unchanged): `evals` is `cases` in the overview (`totals.cases`, each experiment's `cases`) and in an experiment's detail, and a run's `total_evals` / `passed_evals` / `failed_evals` are `total_cases` / `passed_cases` / `failed_cases`;
  - admin UI: the Evals block says case, cases and "Case history" where it said eval.
- **Training evals: an eval of a trained model is a suite run, its items are cases.** An eval asks the model the cases of an eval suite; the suite is the model's fine-tuning dataset and each example is a case. In the code the eval is a `TrainedModelSuiteRun` (was `TrainedModelEval`) and its per-example outcomes are `TrainedModelCaseResult` (was `TrainedModelEvalItem`; `evals/training` has `CaseResult` for `Item`). Tables: `gb_training_eval_meta` is `gb_training_suite_run_meta` and `gb_training_eval_items` is `gb_training_case_results` (its `eval_id` is `suite_run_id`). A training eval's result row now has `suite` = the dataset's name and `case_name` = `''` (the whole suite); it had `suite = ''` and the dataset as the name. The run's `total_cases` / `passed_cases` / `failed_cases` count the suite's cases (all of them, the judged ones, the others). The HTTP and UI name of the thing stays "eval" (`/v1/gb/training/models/{id}/evals`).
- Training API: the `items` of `GET /v1/gb/training/evals/{id}` and of the live feed events are now `cases`; `eval_id` (of a case, and of a training experiment run) is `suite_run_id`. The judge's prompt says "cases" where it said "items".

### Added
- **Eval schemes for trained models.** A training eval has a `scheme`, which says how its suite and cases are made. The only one is `finetune_dataset` (`TrainingSchemeFineTuneDataset`): the model is tested with its own fine-tuning dataset and the judge scores whether it returns the dataset's expected outputs, which shows its error rate on what it was trained on. `POST /v1/gb/training/models/{id}/evals` accepts `scheme` (default and only value `finetune_dataset`, others answer `400`), and evals carry it (column `gb_training_suite_run_meta.scheme`). A second scheme, like the knowledge evals' (cases with inputs and expected outputs never seen in training), is not implemented yet.

## [0.52.0] - 2026-10-26

### Changed
- **One set of eval tables for knowledge and training evals** (SQLite and PostgreSQL; **breaking: the tables must be rebuilt, nothing is migrated**). The universal tables `gb_experiments`, `gb_experiment_evals`, `gb_experiment_runs` and `gb_experiment_run_evals` now hold both kinds, each with a `type` column (`knowledge` or `training`). Composite foreign keys keep the type the same from experiment to run to eval, and an experiment name is unique per type. What only one kind has moved to a metadata table with one row per eval: `gb_knowledge_eval_meta` (answer, problems, passed checks, dataset, steps) and `gb_training_eval_meta` (trained model, dataset, judge model, counters, judge tokens), plus `gb_training_eval_items` for the per-question outcomes. `gb_trained_model_evals`, `gb_trained_model_eval_items`, `gb_training_experiments` and `gb_training_experiment_runs` are gone.
- **Renamed `gb_experiment_run_evals` to `gb_experiment_results`**, because a row is the outcome of one eval in one run, not an eval. Everything follows: the column `run_eval_id` is `result_id` (in `gb_experiment_trajectories`, `gb_knowledge_eval_meta` and `gb_training_eval_meta`); the Go type `ExperimentRunEval` is `ExperimentResult` (`experiments.RunEval` is `experiments.Result`, the input of `Tracker.Record` is `experiments.CaseOutcome` instead of `EvalResult`); `RecordExperimentRunEval`, `GetExperimentRunEvalDataset` and `experiments.RunEvalDataset` are `RecordExperimentResult`, `GetExperimentResultDataset` and `experiments.ResultDataset`; `ExperimentRun.Evals` is `Results`. **Admin API:** a run's `evals` is `results`, `run_eval_id` is `result_id` (trajectories, history points and `/runs/{id}/web-searches`, whose list is also `results`), and `GET /v1/gb/admin/api/evals/run-evals/{id}/graph` is `.../results/{id}/graph`. The admin UI is updated.
- A training eval is now a run (of type `training`) with one eval in it. Its ID is that of its `gb_experiment_run_evals` row (it was the ID in `gb_trained_model_evals`); its settings are the run's `params`, its status, error, times and judge cost are the eval row's, and a run in no experiment (`experiment_id` NULL) is an eval started without an experiment name. The run is totalled and takes the eval's status when the eval ends. Deleting a trained model still deletes its evals and their runs.
- Both kinds have **suites** in the schema: `suite` and `eval_name` on `gb_experiment_evals` and `gb_experiment_run_evals`. Training evals have no suites yet and store `suite = ''` with the dataset's name as `eval_name`.
- The `Experiment`, `ExperimentRun` and `ExperimentRunEval` structs (and so the admin evals API) have a `type` field. The HTTP API of the training evals and experiments is unchanged.

## [0.51.0] - 2026-10-25

### Added
- **Training experiments.** Evals of trained models can be tracked as experiments: start an eval with `"experiment": "<name>"` (and optionally `experiment_description`, `experiment_config`) and it becomes a run of that named experiment, made on first use. Each run links to its eval, so it shows the eval's status, progress, mean score, share of correct answers and judge cost, and the trained model that was evaluated (base model, steps, final loss, training settings), to compare training recipes. API: `GET /v1/gb/training/experiments` and `GET /v1/gb/training/experiments/{id}`. They have their own tables, apart from the knowledge-extraction experiments: `gb_training_experiments` and `gb_training_experiment_runs` (SQLite and PostgreSQL, created on start-up). Details: [docs/training/EVALS.md](docs/evals/training.md#experiments).

## [0.50.0] - 2026-10-24

### Added
- **Live view of an eval in the admin UI.** Starting an eval opens a dialog that streams it as it runs, and every eval in the model's dialog has a **Watch live** button (**Open** once it is over). Each question appears as soon as the model answers it, with the dataset's answer beside the model's, and gets its score and the judge's reason when its batch is judged (the judge still grades a batch per call, so a score arrives per batch while the answers arrive one by one). It also has a progress bar with running totals (answered, judged, failed, mean score, % correct, average answer time), a strip with one square per question coloured by outcome (click one to jump to it), an **only problems** filter, a **follow** toggle and a Cancel button. Closing the dialog leaves the eval running; opening it on a running or finished eval shows everything so far.
- API: `GET /v1/gb/training/evals/{id}/events`, a Server-Sent Events feed (`snapshot`, `answer`, `batch`, `end`); see [docs/training/EVALS.md](docs/evals/training.md#api).
- `evals/training`: `Config.OnAnswer`, called with each item as soon as the model has answered it, before the batch is judged.

## [0.49.1] - 2026-10-24

### Changed
- Docs: `docs/evals/training.md` has a new section, **Why one question per prompt**: the trained model is asked one question per prompt because Gemma 4 4B and 12B were fine-tuned on single turns (several questions in one prompt are a shape they never saw, interfere with each other at that size, share one output budget and make scores depend on the batching), what is *not* the same (batching at the inference engine, parallel calls) and why batching the judge's items is different, with a way to check it. `docs/training/model_internals.md` links to it.

## [0.49.0] - 2026-10-24

### Added
- **Evals of trained models, with an LLM as the judge.** Every trained model in the admin UI's training view has an **Eval** button (in the models table, and in the model's dialog, which also takes the number of questions and the judge batch size). An eval asks the model the questions of its **training dataset** (the instruction, plus the input as context, as in training) through the sidecar, and has the external LLM that gligabao uses for knowledge ingestion score each answer from 0 to 5 against the dataset's answer (4 and 5 correct, 2 and 3 partial, 0 and 1 incorrect). The trained model is asked **one question at a time**; the question/answer pairs go to the judge **in batches** (10 per LLM call by default, up to 25), not one call each. It runs in the background: the dialog shows the progress, the mean score, the correct/partial/incorrect split, the judge's tokens and cost, and every question with the dataset's answer, the model's answer, the score and the judge's reason, lowest score first. An eval can be cancelled (the batches done are kept). It stops by itself when the model or the judge keeps failing. Details: [docs/training/EVALS.md](docs/evals/training.md).
- API: `POST /v1/gb/training/models/{id}/evals` (options `limit`, `batch_size`, `judge_model`, `max_tokens`, `temperature`), `GET /v1/gb/training/models/{id}/evals`, `GET /v1/gb/training/evals/{id}` (with the items) and `POST /v1/gb/training/evals/{id}/cancel`. One eval per model runs at a time.
- New tables `gb_trained_model_evals` and `gb_trained_model_eval_items` (SQLite and PostgreSQL, created on start-up); evals that a restart of the server interrupted are marked failed. The judge's LLM calls are recorded in `gb_inferences` as type `eval_judge`.

### Changed
- **The two eval systems are separate in `evals/`.** The knowledge-extraction runner (`main.go`, its tests, `suites/` and its README) moved to `evals/knowledge/`; the new trained-model eval is `evals/training/` (a library the server uses, with its own README and tests); `evals/README.md` explains both. `go run ./evals` is now `go run ./evals/knowledge` (`./run_evals.sh` is unchanged; update scripts that call the runner directly, as `../gligabao_int/run_evals.sh` did).

## [0.48.0] - 2026-10-24

### Changed
- **Training jobs list in the admin UI.** The *Started* column shows how long ago the job started ("5 minutes ago", "3 hours ago", "2 days ago"; the UTC time is in the tooltip), and a new *Duration* column shows start to finish (a running job counts up every second). Completed jobs have a slight green background (opacity 0.5).
- The blinking cube next to a running job: the first cube blinks while the job sets up (container, model load) and goes still once the steps start; from then a second, brighter blue cube blinks to the right of it while training.

## [0.47.0] - 2026-10-23

### Added
- **Training datasets are found by manifests in a training datasets directory.** A dataset is a subdirectory of `bin/datasets_training/` with a `dataset.toml` manifest (`name`, `description`, `format`, `file`, `version`, `generator`); the server scans the directory for manifests, and reads `file` to learn where the dataset's JSONL file is. It does so every time it lists the datasets or starts a job, so a dataset added by hand (or a regenerated data file) is available at once. Subdirectories whose manifest cannot be used (a TOML error, no `file`, a bad name, a missing data file, a duplicate name) are not datasets and are reported as `problems` in `GET /v1/gb/training/datasets` and under the datasets table of the admin UI. See `docs/training/datasets.md`.
- `bin/datasets_training/world-knowledge-base/`: the world knowledge base dataset (500 examples) with its manifest and `generate_dataset.py`, moved here from `sidecar/ai_train/finetune_data/`. `bin/datasets_training/` is tracked in git (the rest of `bin/` is still ignored); the generated data files are ignored by a `.gitignore` in the dataset's subdirectory.
- The Modal CLI reads the same manifests (`training_data.py`): `modal run app.py --action datasets` lists them (`GLIGABAO_DATASETS_TRAINING_DIR` overrides the directory).

### Changed
- **A job needs a dataset, by name.** `POST /v1/gb/training/jobs` takes the dataset's `name` in the now **required** `dataset` field (it used to be a file name, and optional); a missing or unknown name is a `400`. The sidecar's `POST /training/job_start` requires `dataset` too (the file name `<name>.jsonl` on its data volume). There is no default dataset any more: `modal run app.py --action sync|validate|train` need `--dataset <name>`.
- `GET /v1/gb/training/datasets` answers `{"datasets": [...], "problems": [...]}`; each dataset has the manifest's `name`, `description`, `format`, `file`, `version`, `generator` and `dir` besides its record. `GET /v1/gb/training/datasets/preview` takes `name=` instead of `filename=`.
- The default training datasets directory is `datasets_training` next to the database (`bin/datasets_training`; `/data/datasets_training` in the Docker image) instead of `<db>.training_datasets`. `serve --training-dataset-dir` and `ServeOptions.TrainingDatasetDir` set it as before. Datasets in an old `<db>.training_datasets` directory are not found: move each file into a subdirectory of the new one with a manifest (or upload it again).
- An uploaded file becomes a dataset of its own: the subdirectory named like the file (without `.jsonl`) with a manifest the server writes. Uploading a name again replaces its file; a dataset of that name with a manifest of its own (naming another data file) answers `409`.
- `gb_training_datasets` rows are made from the files the server finds (when it first sees one or sees it changed), keyed by `<name>.jsonl`; the table is unchanged.
- `modal run app.py --action sync` uploads a dataset only when its content differs from the file on the volume (it compared modification times, with a `.metadata.json`, for the one default dataset).
- Admin UI, training view: the datasets table shows each dataset's name and file, the picker has no "sidecar default dataset" entry, `Run` needs a dataset, and the unusable ones are listed.

### Removed
- The sidecar's default dataset (`gemma4_tool_calling_news_finance_v1.jsonl`), `finetune_data/`, `get_local_paths()` and the sidecar's `.metadata.json` bookkeeping.

## [0.46.1] - 2026-10-23

### Fixed
- **Trained models did not stop: replies ran to `max_tokens` and invented further turns.** The training text (`sidecar/ai_train/ai_train_core/prompt_format.py`) used Gemma 2/3's turn markers `<start_of_turn>` / `<end_of_turn>`, which are not in Gemma 4's vocabulary (they were tokenized as plain text), so the model learned to write those characters after an answer instead of Gemma 4's end-of-turn token `<turn|>` (id 106, one of the base model's stop ids `[1, 106, 50]`). The text now uses Gemma 4's own markers (`<|turn>user\n…<turn|>\n<|turn>model\n…<turn|>`), for training and inference. **Adapters trained before this version must be retrained.**
- `<bos>` is handled explicitly: the Gemma 4 tokenizer does not necessarily add it, so `bos_prefix(tokenizer)` prepends it to the training text and the inference prompt only when the tokenizer does not (one `<bos>` in both).
- Inference passes `eos_token_id` (`<turn|>` and `<eos>`) to `generate`, and decodes only the newly generated tokens, so replies no longer come back starting with the echoed prompt (`user\n…\nmodel\n…`).

### Added
- Tests: the format with the new markers, no Gemma 3 markers, one `<bos>`, stop ids, and (against the real Gemma 4 tokenizer from the Hugging Face Hub, skipped when unavailable) that `<turn|>` / `<|turn>` are single tokens, the Gemma 3 markers are not, and the encoded training text ends with id 106.

### Changed
- Docs (`docs/training/training_data_format.md`, `docs/training/model_internals.md`): the real Gemma 4 markers, where the end-of-turn token comes from (the dataset file has no EOS; `format_instruction` adds it), BOS handling, the stop chain (now verified, no longer marked *Unverified*) and the base model's sampling defaults.

## [0.46.0] - 2026-10-22

### Added
- **Timing of each trained-model inference in the admin UI.** Every request in the history of the trained-model dialog now shows whether it was a cold start (and how long the model load took) or found the model already loaded, the time without the load, and the input / output token counts. The "Done in …" line after a request also shows the token counts.
- `cold_start` and `load_seconds` are stored with each request in `gb_trained_model_inferences` (new columns, added to existing SQLite and PostgreSQL databases on start-up; `cold_start` is NULL for requests made before, failed ones, or answered by a sidecar that does not report it) and returned by `GET /v1/gb/training/models/{id}/inferences`. In Go, `FinishTrainedModelInference` takes the two values.

### Changed
- Docs (`docs/training/modal.md`, `docs/training/sidecar.md`): a **Cold and warm starts** section (`modal.md#cold-and-warm-starts`) with what a cold request does in the GPU inference container, step by step (container start, volume reload, cache check, adapter lookup, 4-bit load of the base model from the HF cache or Hugging Face, adapter attach, generation), what `load_seconds` does and does not include, how to read the numbers, and how to get fewer cold requests. `docs/training/sidecar.md` no longer says that every request loads the model (true before 0.39.0) and lists the new fields of the answer.
- Docs: new page `docs/training/model_internals.md` on how the Gemma-4 models work in gligabao: the prompt format, how generation stops (and why a reply that does not stop runs to `max_tokens`), sampling and the returned text, where the time of a request goes (prefill, decode, tokens per second) with a table for diagnosing slow warm requests, and a short training summary. What is not verified about Gemma 4 itself is marked.

## [0.45.0] - 2026-10-21

### Added
- **Inference container indicator** in the admin UI's trained-model dialog: a small dot above the prompt field (upper right) is green when a warm Modal inference container holds this model (prompts run right away), amber when one is up with another model, grey when none is up. It refreshes every 15 s while the dialog is open and after each request.
- `POST /v1/gb/training/models/{id}/infer` also answers `cold_start` and `load_seconds` (as reported by the sidecar), and the dialog shows whether a request loaded the model or found it already loaded.

### Changed
- The "the first request loads the model on a GPU: this can take minutes" notice is shown only when the container is not known to be warm.

## [0.44.0] - 2026-10-20

### Changed
- **Training progress no longer goes through a Modal volume.** The training container appends each job's events to an *event log* in a Modal Dict named `<SIDECAR_APP_NAME>-events` (one request per event; the log keeps all of them, and entries expire 7 days after last use) instead of a `.jsonl` file on the `/progress` volume with a commit after every write. The web container reads the Dict instead of reloading the volume and re-reading the file, polls every second instead of every two, and `POST /training/job_cancel` sets a flag in the Dict instead of writing a stop file. The sidecar and Go protocol is unchanged: the same SSE events with the same ids, so a Go server or sidecar that was offline while a job trained resumes with `from=<last id + 1>` and gets everything it missed.
- A job cancelled right after it started (before its container wrote an event) is now cancelled instead of answering 404.
- `GET /training/job_progress` requires `job_id`.

### Added
- A watchdog in the sidecar's Modal web API: when a training container dies without reporting (out of memory, timeout), the idle event stream notices that the job's Modal call is over and writes the `failed` event with Modal's error, so the Go server marks the job failed at once instead of after its 3 hour limit.

### Removed
- The progress volume and `SIDECAR_VOL_PROGRESS`. **Redeploy the Modal app** after upgrading; jobs running during the redeploy are not followed (they report to the old volume), and the `gligabao-train-progress` volume can be deleted with `modal volume delete`.

## [0.43.1] - 2026-10-19

### Changed
- The sidecar no longer logs successful `GET /health`, `GET /backends` and `GET /backends/{name}/apps` requests (polled constantly by the admin UI). Failed requests and all other requests are still logged.

## [0.43.0] - 2026-10-18

### Added
- `serve` prints the URL the server is reachable on under the startup ASCII art, and, if the admin UI is active, the admin UI URL on the next line. The URLs are yellow when stderr is a terminal and `NO_COLOR` is not set.

## [0.42.2] - 2026-11-06

### Changed
- Internal: the Modal-specific code of the sidecar moved into `sidecar/ai_train/providers/modal/`: `modal_provider.py` is `provider.py`, and the admin scripts `deploy_modal.py`, `stop_modal.py`, `list_apps.py`, `list_volumes.py` and `inference_containers.py` are `deploy.py`, `stop.py`, `list_apps.py`, `list_volumes.py` and `inference_containers.py`. The sidecar runs them as modules (`python -m providers.modal.deploy`, with `sidecar/ai_train/` as cwd). No change in behaviour.
- `sidecar/requirements.txt` is `sidecar/requirements_sidecar.txt`, to tell it from the `requirements_*.txt` of the Modal images in `sidecar/ai_train/`; `Dockerfile.sidecar` and the docs follow.

## [0.42.1] - 2026-10-17

### Changed
- Internal: the version code moved from `version.go` into `gligabao.go`, and the version/changelog test moved to `internal/buildinfo`, so the repo root has fewer files. No change in behaviour or in the public Go API.

## [0.42.0] - 2026-11-05

### Added
- **Token counts of trained-model inferences.** The sidecar's `POST /infer/query` answer now has `input_tokens` (the prompt as the model saw it, chat template and special tokens included) and `output_tokens` (the generated tokens, end-of-sequence included), counted by the model's tokenizer. They are stored with each inference of a trained model (0 for failed ones) and returned by `POST /v1/gb/training/models/{id}/infer` and by the list of inferences of a model. Redeploy the Modal app to get the counts from the sidecar.

### Changed
- **"Model run" is now "inference"**, the standard name. Databases created by an older version must be recreated (no migration):
  - the table `gb_model_runs` (every LLM call, embedding request, web search and Jev classification) is **`gb_inferences`**; its `id` is referenced as `inference_id` instead of `model_run_id` (`gb_artifacts.inference_id`, the `<stage>_inference_ids` of `gb_remember_runs`);
  - the table `gb_inference_requests` (a prompt run through a trained model), which an earlier development build had as `gb_model_trained_runs`, is **`gb_trained_model_inferences`**, with the two new columns `input_tokens` and `output_tokens`;
  - the admin endpoint `GET /v1/gb/admin/api/model-runs` is `GET /v1/gb/admin/api/inferences` (its `runs` lists are `inferences`), and the admin UI view and the docs page are *Inferences*;
  - in Go, `ModelRun` is `Inference` (`RecordInference`, `GetInference`, `ListInferences`, `InferenceStats`, `ai.Response.InferenceID`, ...) and the trained-model request is `TrainedModelInference` (`RecordTrainedModelInference`, `FinishTrainedModelInference`, which also takes the two counts, ...).
- The HTTP endpoints of the trained models (`/infer`, `/inferences`) are unchanged.

## [0.41.1] - 2026-11-04

### Changed
- Sidecar (Modal app): the `generate` naming is now `infer`, consistent with the `POST /infer/query` route. The Modal functions `generate`, `generate_4b` and `generate_12b` are `infer`, `infer_4b` and `infer_12b`, `modal run app.py --action generate` is `--action infer`, and `inference.generate_response` / the `create_api` argument `generate_response` are `infer_response`. The HTTP API is unchanged. The deployed app keeps working under the old names until you redeploy the Modal app.

## [0.41.0] - 2026-10-17

### Added
- **Inference requests are tracked in the database.** Every `POST /v1/gb/training/models/{id}/infer` is stored in the new table `gb_inference_requests` (SQLite and PostgreSQL; created on start-up): the trained model ID, prompt, response, status (`running`, `completed`, `failed`), error text, the model size and path sent to the sidecar, max tokens, temperature, duration and timestamps. Failed requests (and ones whose client gave up) are stored too; a row left `running` was interrupted by a restart. If the request cannot be stored, the inference is not started (500).
- `GET /v1/gb/training/models/{id}/inferences[?limit=]` lists the stored requests of a model, newest first. The infer answer now also carries `id`, `status` and `duration_ms`.

### Changed
- Admin UI: clicking a trained model opens it in a **modal** (training details and files, the inference form, and the **past requests** of the model with prompt, response, status and errors) instead of expanding under the table.

### Fixed
- Admin UI: the reply of an inference is shown to the user: after a run the history in the modal is reloaded from the server and the new request (response, or the error) is at its top; an empty reply is shown as such.

## [0.40.3] - 2026-11-03

### Fixed
- **Run inference** no longer fails with `502: sidecar failed to run the inference` (sidecar log: `sidecar POST /infer/query: status 303`) when the request takes more than ~150 s (a cold start). Modal answers such a request with `303 See Other` and a Location to poll for the result; the sidecar did not follow it and passed the bare 303 on. It now follows Modal's redirects (up to 50).

### Added
- The sidecar logs each forwarded request (method, URL, status, duration), every 303 redirect it follows, backend failures (with the 502 it answers) and the body of error answers (first 2000 bytes).

## [0.40.2] - 2026-11-02

### Changed
- Admin UI, trained models list: a model name is shortened to its first 10 and last 5 characters (`abcdefghij...vwxyz`) with the full name on hover; "Trained" shows how long ago (minutes, hours or days) with the exact UTC time on hover; the table no longer overflows the page (long dataset names are clipped, and the table scrolls horizontally if needed).

## [0.40.1] - 2026-11-02

### Fixed
- The Modal apps list in the training view no longer hangs on "Loading the Modal apps…" and then fails with `502: listing the Modal apps timed out after 30s`. `list_apps.py` (and the Stop inference script) made their Modal client in a separate event loop from the one the Modal SDK uses for Dicts, so reading the warm-containers Dict never returned. They now run on the SDK's own loop (`run_in_modal_loop` in `inference_containers.py`). No redeploy of the Modal app is needed.

## [0.40.0] - 2026-11-02

### Added
- **Inference-only image** for the Modal app (`sidecar/ai_train/requirements_infer.txt`, `INFER_IMAGE` in `app.py`): `generate_4b` and `generate_12b` no longer run in the Unsloth training image. It has only `torch`, `transformers`, `peft`, `accelerate`, `bitsandbytes` and `modal` (no Unsloth, `trl`, `datasets`, `torchao` or `torchvision`) and a Debian slim base without the CUDA toolkit, so it builds and cold-starts smaller than the training image.
- `ImageSpec.cuda_toolkit` (default `True`): with `gpu=True`, `False` selects a slim base with only the CUDA libraries the pip wheels bring instead of `nvidia/cuda:*-devel`.
- `ai_train_core/model_load_infer.py`: loads the base model 4-bit (nf4, `bitsandbytes`) and attaches the trained LoRA adapter with `peft`.

### Changed
- Inference loads through `transformers` + `peft` instead of Unsloth (`inference.py`); the Unsloth loader keeps only the training functions. Training is unchanged. Redeploy the Modal app to build the new image. Generated text can differ slightly from before (plain 4-bit nf4 of the base model instead of Unsloth's quantization and kernels); check an inference after redeploying.

## [0.39.0] - 2026-11-01

### Added
- **Stop inference** button in the apps list of the training view (action `stop_inference`, script `sidecar/ai_train/inference_containers.py`): ends the warm GPU inference containers of an app without touching the app, its web API or training jobs. The apps list shows how many are warm (`inference` in `GET /backends/modal/apps`).
- `SIDECAR_INFER_IDLE_TIMEOUT_S` (default `300`): how long an inference container stays up after its last request.
- The answer of `POST /infer/query` has `cold_start` and `load_seconds`.

### Changed
- Inference containers are kept around: the loaded model stays in memory and the container stays up for 5 minutes (`SIDECAR_INFER_IDLE_TIMEOUT_S`) after its last request, so only the first request pays the model load (before, every request loaded the base model and the adapter again). With no further request it shuts down by itself. Redeploy the Modal app for the change to take effect.
- A failing reload of the models volume before an inference no longer fails the request: the container uses what it sees.

## [0.38.0] - 2026-10-31

### Added
- **Trained models**: a new table `gb_trained_models` (SQLite and PostgreSQL) with one row per completed training job: the set of weights the job saved on the sidecar's models volume. Each row tracks the job (`run_id`, `job_id`), the base model and size, the dataset (name, sha256 of the file the job read, number of examples), the steps and final loss, the other training settings (`params`: LoRA rank and alpha, learning rate, batch size, ...), where the weights are (`path`) and the list of their files with sizes and sha256. Training again (other data, steps or size) always makes a new row; nothing is replaced.
- The training job's `completed` event carries the description of the saved weights (`model`); the Go monitor records it as a trained model (once, even if the event is replayed).
- `GET /v1/gb/training/models`, `GET /v1/gb/training/models/{id}` and `POST /v1/gb/training/models/{id}/infer` (runs a prompt through the chosen model's weights; Go client: `sidecar.Client.Infer`).
- Sidecar `POST /infer/query` takes `model_path` (`trained/<job id>`) to pick the weights; `modal run app.py --action generate --model-path ...` too.
- `docs/training/sidecar.md`, section Trained models: where the weights are saved (volume layout, what is and is not stored, who reads and writes it), how a model is recorded, how an inference request reaches the weights, and how to add an inference endpoint.
- Admin UI, training view: a **Trained models** table. Clicking a model shows its settings and files and a form to run a prompt through it.

### Changed
- Every training job now saves its adapter in `/models/trained/<job_id>` of the models volume instead of overwriting `/models/finetuned_model_<size>`. Inference without `model_path` still loads the legacy directory, so models trained by earlier versions remain usable that way (they are not in the table). Redeploy the Modal app (`Redeploy` in the training view) for the training and web containers to get the change; until then completed jobs record no trained model.

## [0.37.0] - 2026-10-30

### Added
- **Stop job** button in the admin UI's training view, and `POST /v1/gb/training/jobs/{id}/stop` (sidecar: `POST /training/job_cancel`, Go client: `CancelTrainingJob`). The job ends at its next step (or when the model load is done) with the new final status `cancelled`; the adapters of a stopped job are not saved. The stop request travels as a `.stop` file on the progress volume, which the training container checks between steps, so the training container stays the only writer of the progress file.
- `log` events (`{"type":"log","message"}`) say what a job is doing: importing the libraries, dataset loaded, model loaded, LoRA added, trainer set up, adapters saved. They show in the job's feed in the admin UI and in the server log.
- The training container prints every step to its own log (loss, learning rate, seconds per step and an estimate of the time left); the sidecar logs the events it sends, why a job's stream is quiet, and a failed volume reload.

### Changed
- The trainer logs every step (`logging_steps=1`, was 5), so the dashboard gets a progress event and a loss point per step.
- The sidecar's job event stream no longer ends when reloading the progress volume fails: it logs the error and tries again at the next poll.
- `cancelled` ends a job like `completed` and `failed` (the monitor stops following it, and it is not resumed at startup). Redeploy the Modal app (`Redeploy` in the training view) for the training and web containers to get the changes.

## [0.36.0] - 2026-10-29

### Changed
- Training image modernised (`sidecar/ai_train/requirements_train.txt`): `unsloth`/`unsloth_zoo` 2026.10.6, `torch>=2.10`, `torchao>=0.16`, `transformers` up to 5.17, `trl` up to 1.15. The old caps are gone. Base image and wheels are now CUDA 12.8 (`nvidia/cuda:12.8.1`, `cu128`), also for the 12B fallback requirements. Redeploy the Modal app to rebuild.
- The 12B model (`google/gemma-4-12B-it`, `gemma4_unified`) now trains and serves through Unsloth, in the same image as 4B; `train_12b` and `generate_12b` use the shared image.

### Removed
- The plain transformers + peft + trl path for 12B (`model_train_gemma4_12b.py`, `requirements_gemma4_12b.txt`) and the per-size `backend` key in `model_config.py`: training and inference always go through Unsloth.

### Fixed
- The training job failed in `get_peft_model` with `Found an incompatible version of torchao. Found version 0.13.0, but only versions above 0.16.0 are supported`: the previous `torchao<0.14` pin conflicted with the current `peft`.

## [0.35.0] - 2026-10-29

### Added
- The Modal backend lists the **active Modal apps of this system**: `GET /backends/modal/apps` (sidecar; read only, from `sidecar/ai_train/list_apps.py`, the equivalent of `modal app list`) returns the deployed / running apps named `SIDECAR_APP_NAME` or `SIDECAR_APP_NAME-<suffix>` (name, app id, state, running tasks, creation time) with the state of their actions. The configured app is always listed (as `not deployed` when it is not up) so that it can be deployed. Other apps of the Modal workspace are not shown and cannot be touched.
- Per-app action routes: `/backends/{name}/apps/{app}/actions/{action}[/events|/cancel]` (sidecar), and the same under `/v1/gb/admin/api/sidecar/backends/…` (server). Deploy and stop run with `SIDECAR_APP_NAME` set to that app, one run at a time per app and action. The plain `/backends/{name}/actions/…` routes keep acting on the configured app. `Backend.apps()` and `Backend.app_actions()` are the hooks for other backends.
- Admin UI, Training view: under the Modal backend, one row per app with its state and buttons **Redeploy** (**Deploy** if it is not up), **Last log** (**View log** while running; the log of the last action run on that app), **Stop** and **Volumes**.

### Changed
- Admin UI: the Deploy / Stop / Volumes buttons moved from the Modal backend line into the app rows.

### Fixed
- Starting a training job failed with `decode: invalid character '('`: the sidecar relayed Modal's zstd-compressed answer without its `Content-Encoding` header. It now asks the backend for an uncompressed answer and relays decoded bytes.
- The 4B training job failed with `cannot import name 'ScalingType' from 'torch.nn.functional'`: `torchao` (pulled in by `unsloth_zoo`) resolved to a release that needs torch 2.10+, but the image caps torch below 2.9. `requirements_train.txt` pins `torchao>=0.13.0,<0.14.0` (redeploy the Modal app to rebuild the image).
- A failed training job now logs an error on the Go server (`training: training job failed`, with the job's Python traceback), and the `failed` event carries the traceback (`traceback` field).

## [0.34.0] - 2026-10-28

### Added
- The Modal app can be deployed from the sidecar: `POST /backends/modal/actions/deploy` runs `sidecar/ai_train/deploy_modal.py` (the Modal SDK's `app.deploy()`, no `modal` CLI or `~/.modal.toml` needed; credentials come from `MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET`). One run at a time (`409` otherwise). `POST /backends/{name}/actions/{action}/cancel` stops a running one (SIGINT so it can clean up, killed after 10 s; `409` if not running). `GET /backends/{name}/actions/{action}` returns the state and log, `.../events` streams them live (SSE). Backends can offer more actions through `Backend.actions()` (`sidecar/backends/actions.py`); `GET /backends` lists them.
- `POST|GET /v1/gb/admin/api/sidecar/backends/{name}/actions/{action}[/events|/cancel]`: the server passes those routes on to the sidecar, flushing the SSE stream as it arrives.
- Admin UI, Training view: a **Deploy** / **Redeploy** button next to the Modal backend, and a live log dialog with the stages (starting, building images, creating functions, deployed), the state, the elapsed time and the timestamped build output, with follow-scroll. A **Cancel run** button stops it (`cancelled` state). Closing the dialog leaves the deploy running; **View log** reopens it, also after a page reload.

- Stop the Modal app from the sidecar: a `stop` action next to `deploy` (`POST /backends/modal/actions/stop`, same log, cancel and SSE routes) runs `sidecar/ai_train/stop_modal.py`, which does what `modal app stop` does (running containers, training jobs included, are terminated; the web API goes offline until the next deploy; volumes are kept). `deploy` and `stop` do not run at the same time (`409`). `GET /backends` leaves `stop` out while the app is not deployed.
- `GET /backends/{name}/volumes` (sidecar) and `GET /v1/gb/admin/api/sidecar/backends/{name}/volumes` (server): the Modal volumes the app uses (mount path, name, whether it exists in Modal, creation time, number of top-level entries), read only, from `sidecar/ai_train/list_volumes.py`.
- Admin UI, Training view: a red **Stop** button on the Modal backend (with a confirmation that names the consequences; shown while the app is deployed) and a **Volumes** button that lists the volumes in a small table.

- `docs/training/modal.md`: the Modal app lifecycle (what the admin UI shows, deploy and its stages, the live log, cancel, stop, volumes, the API, the container, troubleshooting); referenced from `docs/training/sidecar.md` and the README.

### Changed
- `Dockerfile.sidecar` now copies `sidecar/ai_train/` (the code the deploy uploads) into the image.

## [0.33.0] - 2026-10-28

### Added
- Sidecar: `GET /backends` lists the training backends with their status (`name`, `configured`, `healthy`, plus backend-specific fields). For `modal`: `deployed` (whether the app's web function is found in Modal; `null` if it could not be checked), `app` and, when unhealthy, `error`.
- `GET /v1/gb/admin/api/sidecar/backends` (and `sidecar.Client.Backends`): the same list for the admin UI; with the sidecar down it answers an empty list and an `error` text.
- Admin UI, Training view: a small list of the available backends with a healthy/unhealthy badge, and for Modal whether the app is deployed or still needs `modal deploy app.py`.

## [0.32.1] - 2026-10-27

### Changed
- Admin UI: the dataset preview modal colors each JSON line (keys, strings, numbers, true/false/null, punctuation).

## [0.32.0] - 2026-10-27

### Added
- `GET /v1/gb/training/datasets/preview?filename=<name>[&lines=<n>][&db=]`: the first lines (default 100, at most 1000) of a dataset's file, with the record count and whether the file has more. Only the start of the file is read.
- Admin UI, Training view: clicking a dataset in the list opens a modal with the first 100 lines of its file, so it can be inspected.

## [0.31.0] - 2026-10-26

### Removed
- The sidecar (FastAPI and the Modal web app) no longer has dataset endpoints: `POST /datasets/upload` and `GET /datasets/list` are gone (a request now gets 404). Training datasets are managed by the Go server and its database alone. The Go client lost `UploadTrainingDataset`, `ListTrainingDatasets` and the `sidecar.TrainingDataset` type.
- `GET /v1/gb/training/dataset-records`: use `GET /v1/gb/training/datasets`.

### Kept
- The Python `TrainingDataset` pydantic model (`sidecar/ai_train/api/models.py`) stays, as the sidecar's internal way to load and pass a dataset around (`payload()` decodes its base64 `content`; new `TrainingDataset.from_path`). It is no longer an endpoint body or answer.

### Changed
- `GET /v1/gb/training/datasets` now lists the datasets from the Go server's database (the records `dataset-records` returned) instead of asking the sidecar, so it works with the sidecar or Modal down. The admin UI's dataset picker uses it.
- A dataset reaches the sidecar inside the request that starts a job on it: `POST /training/job_start` takes an optional `dataset_content` (the jsonl file, base64) next to `dataset`, and the sidecar stores it on the data volume internally before it spawns the job (a plain `*.jsonl` name, else 400). The file is now sent with every job that uses the dataset; the record still becomes `synced` once a job has taken it.
- Starting a job on a dataset name the server has no record of now answers 400 (it used to be passed through to the sidecar). A job without a dataset still uses the sidecar's default dataset. A client cannot send `dataset_content` itself; the server adds it from its own copy.

## [0.30.0] - 2026-10-26

### Added
- **Training API under `/v1/gb/training/`**, served whether or not the admin UI is on: `POST` and `GET /v1/gb/training/jobs` (start and list training jobs), `GET /v1/gb/training/datasets` (the datasets on the sidecar), `POST /v1/gb/training/datasets` (upload a dataset), `GET /v1/gb/training/dataset-records[?db=]` (the datasets uploaded through the server) and `GET /v1/gb/training/events` (SSE feed of the jobs' progress). The training monitor, which resumes following unfinished jobs after a restart, runs without the admin UI too.
- Admin UI, training view: **upload JSONL training datasets**. Pick a `.jsonl` file (one JSON object per line with `instruction`, `output` and optionally `input`) and press `Upload`; the `Datasets` table lists what was uploaded (status, records, size). The dataset picker lists the uploaded datasets together with the ones on the sidecar, and still shows the uploaded ones when the sidecar cannot be reached.
- Uploading does not involve the sidecar: the Go server validates the file (UTF-8, every line a JSON object with string `instruction`/`output`, plain `*.jsonl` name, at most 64 MB), saves it as a file in a local directory (default `<db path without extension>.training_datasets`, e.g. `bin/gligabao.training_datasets`; `serve --training-dataset-dir`, `ServeOptions.TrainingDatasetDir`) and records it in the new `gb_training_datasets` table (SQLite and PostgreSQL; created automatically). Uploading a file name again replaces the dataset. It works with the sidecar or Modal down.
- A dataset uploaded through the server is sent to the sidecar when a training job that uses it is started, once per version of the file: the record's status goes from `stored` to `synced`, and uploading the name again makes it `stored` again. If the sidecar fails to take it the job is not started (502); if the file is gone from the directory the job answers 500 and asks for a new upload. A dataset name the server has no record of is passed through to the sidecar as it is.

### Changed
- The training endpoints moved out of the admin path: `/v1/gb/admin/api/training/{jobs,datasets,events}` are now `/v1/gb/training/{jobs,datasets,events}`; the old paths are gone. `GET /v1/gb/admin/api/sidecar/status` stays where it is (it is the admin UI's health indicator).
- The training HTTP handlers (jobs, datasets, the progress monitor and its SSE feed) moved from `internal/api/admin` to their own package, `internal/api/training` (`training.StartJobOf`, `training.UploadDatasetOf`, `training.NewMonitor`, `training.Database`, ...). `admin.SidecarStatusOf` takes a `bool` (whether the sidecar is active) instead of the sidecar.

## [0.29.4] - 2026-10-26

### Added
- `run_server_sidecar_local.sh` runs the Python sidecar locally (dev only), and `run_server_local.sh` now starts it first if nothing answers on its health endpoint, and stops it when the server ends. The sidecar needs `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`; without them the server still starts, with a warning.

### Changed
- Docs: `docs/training/sidecar.md` and the README now say that the Go server only ever talks to the sidecar and the sidecar proxies to Modal (with a diagram), no longer call the sidecar a skeleton, and document the startup health check and `GET /v1/gb/admin/api/sidecar/status`, the Go client's training methods and `StatusError`, that the container copies `routes.py` and `backends/`, that the sidecar needs the Modal tokens (and that `docker-compose.yml` does not pass them yet), and the new steps for adding an endpoint.

## [0.29.3] - 2026-10-26

### Added
- Admin UI: a **sidecar health indicator** in the top bar next to the server's own (`sidecar: up` / `sidecar: down`, refreshed every 15 s). It is a live check made by the server, so it shows when the sidecar goes down or comes back. If the sidecar is up but was down when the server started, it shows `sidecar: up (restart server)`.

### Changed
- The admin endpoint `GET /v1/gb/admin/api/training/status` (0.29.2) is now `GET /v1/gb/admin/api/sidecar/status` and answers `{"sidecar_up": bool, "sidecar_active": bool}`: `sidecar_up` is the live check, `sidecar_active` whether the server uses the sidecar (decided on startup). The training view's notice uses `sidecar_active`.

## [0.29.2] - 2026-10-26

### Added
- On startup the Go server pings the sidecar's `/health` (5 s timeout). If the sidecar is not operating correctly, the server still starts: it logs a warning, sets the `server.SidecarActive` flag to false and runs without a sidecar client, so everything that needs the sidecar answers 503 ("sidecar is not active") or does nothing instead of failing. The check runs once; restart the server after starting the sidecar.
- Admin endpoint `GET /v1/gb/admin/api/training/status` (`{"sidecar_active": bool}`). The admin UI's training view shows a "Sidecar not active" notice and disables `Run` when it is false.

### Changed
- The 503 the training endpoints answer without a sidecar now says "sidecar is not active" (was "not configured").

## [0.29.1] - 2026-10-26

### Added
- The sidecar now serves the training and dataset API itself (`POST /training/job_start`, `GET /training/job_progress`, `GET /training/job_events` (SSE), `POST /infer/query`, `POST /evals/add_to_dataset`, `GET /evals/get_dataset_count`, `POST /datasets/upload`, `GET /datasets/list`; `sidecar/routes.py`) and forwards each request to a pluggable **backend** (`sidecar/backends/`). The Go server only knows the sidecar API, not what runs behind it. Previously the local sidecar had only `/health`, so the admin UI's dataset list and training calls failed with 404. A backend that cannot be reached gives `502 {"error": ...}`.
- `modal` backend: forwards to the web API of the deployed Modal app (`modal deploy app.py` in `sidecar/ai_train`), whose URL it looks up through the Modal SDK on the first request. New settings: `SIDECAR_BACKEND` (default `modal`), `SIDECAR_APP_NAME` (default `gligabao-train`) and `SIDECAR_MODAL_WEB_URL` (skip the lookup, e.g. for `modal serve`).

### Changed
- The Modal credentials (`MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`) are required only when the backend is `modal`.
- The sidecar's `requirements.txt` adds `httpx` and `modal`; `Dockerfile.sidecar` copies `routes.py` and `backends/`.

## [0.29.0] - 2026-10-26

### Changed
- The sidecar's settings (`SIDECAR_HOST`, `SIDECAR_PORT`) are now held in one immutable pydantic struct, `SidecarConfig` (`sidecar/sidecar_config.py`), loaded once at startup with `SidecarConfig.from_env()` and passed to `create_app(config)` (kept on `app.state.config`). An invalid value (e.g. a non-numeric or out-of-range port) stops the sidecar at startup with a validation error. `Dockerfile.sidecar` copies the new file.
- The sidecar now requires Modal API credentials: `SidecarConfig` has `modal_token_id` and `modal_token_secret` (env `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`), and the sidecar refuses to start if either is missing or empty, instead of failing at the first training call. They are `SecretStr`s, so they do not appear in logs. Pass them to the container with `docker run -e MODAL_TOKEN_ID -e MODAL_TOKEN_SECRET ...`.

## [0.28.0] - 2026-10-26

### Added
- Admin UI **training** view: a `Run` button that starts a Gemma 4 fine-tuning job (model size 4B/12B, number of steps, and the training dataset, picked from the sidecar's datasets), the list of the training jobs in the database, and, for the selected job, a live feed of its events and a graph of its loss. Finished jobs show their stored history.
- Progress goes sidecar → Go → admin UI as Server-Sent Events. The sidecar writes status and progress events for each job (`running`, `training`, `completed` with the final loss, `failed` with the error, and a progress event per Trainer log) and streams them at `GET /training/job_events?job_id=[&from=]`. The Go server follows that stream for every job it starts (and resumes unfinished jobs after a restart), stores the events, keeps the job's row current, and forwards the events at `GET /v1/gb/admin/api/training/events[?db=][&run_id=]`, which replays a job's stored events before going live (`Last-Event-ID` is honoured). A job that never reports its end is marked `failed` 3 hours after it started.
- Admin endpoints `GET /v1/gb/admin/api/training/jobs[?db=][&limit=]` (the jobs, newest first) and `GET /v1/gb/admin/api/training/datasets` (the sidecar's training datasets).
- Training on a chosen dataset: `POST /training/job_start` (and `POST /v1/gb/admin/api/training/jobs`) take a `dataset` (file name on the sidecar's data volume; the sidecar answers 400 for an unknown one, which the admin endpoint passes on as 400). `modal run app.py --action train` takes `--dataset`.
- `gb_training_job_runs` gains `provider_job_id`, `dataset`, `last_step`, `last_loss`, `final_loss`, `error` and `finished_at`; new table `gb_training_job_events` (one row per event of a job). Go: `relational.ListTrainingJobRuns`, `UpdateTrainingJobRun`, `RecordTrainingJobEvent`, `ListTrainingJobEvents`, `NextTrainingJobEventSeq`; `sidecar.Client.StreamTrainingJobEvents`, `sidecar.TrainingEvent` and `sidecar.StatusError`.
- `GET /training/job_progress` takes an optional `job_id`.

### Changed
- `job_id` of a training job is now assigned by the sidecar (it names the job's progress file); the compute provider's id is the new `provider_job_id`. The job's `status` in `gb_training_job_runs` now follows the job (`started`, `running`, `training`, `completed`, `failed`) instead of staying `started`.
- The sidecar's `POST /datasets/upload` now stores the dataset under its own `filename` (a plain `*.jsonl` name; anything else is a 400) instead of always overwriting the default dataset, so several datasets can be kept and picked per job. The default dataset is still used when a job names none.
- The newest progress file (`GET /training/job_progress` without `job_id`) is the most recently modified one.
- `server.NewHandler` takes an `admin.TrainingSidecar` (adds dataset listing and event streaming to `admin.TrainingJobStarter`; `*sidecar.Client` is one) and `admin.StartTrainingJobOf` takes the `*admin.TrainingMonitor`.
- **Schema change**: existing SQLite database files are not migrated; delete the file and let the server recreate it (PostgreSQL: drop `gb_training_job_runs` first; it was added in 0.27.0).

## [0.27.0] - 2026-10-26

### Added
- `TrainingJob` struct on both sides: the sidecar's `POST /training/job_start` now returns it (`job_id`, `status`, `model_size`, `num_train_steps`, `started_at`, a timezone-aware UTC timestamp; `sidecar/ai_train/api/models.py`), and the Go sidecar client (`internal/sidecar`) decodes it with the new `Client.StartTrainingJob`. The earlier response fields are unchanged. The sidecar now also rejects a `num_train_steps` that is not a positive integer (400).
- `gb_training_job_runs` table (sqlite and postgres): one row for each training job the sidecar reported as started (job ID, status, model size, steps, when it started, when the row was made). Go: `relational.RecordTrainingJobRun` and `GetTrainingJobRun`.
- Admin endpoint `POST /v1/gb/admin/api/training/jobs[?db=<name>]`, body `{"num_train_steps"?, "model_size"?}` (`"4b"` or `"12b"`; omitted fields take the sidecar's defaults). It calls the sidecar's REST API through the Go client, records the job and answers 201 with the stored row. 400 for a bad body, 502 if the sidecar fails (nothing is recorded), 503 if no sidecar is set. Served with the admin UI.
- Config `sidecar_url` (env `SIDECAR_URL`, default `http://127.0.0.1:8787`): where the sidecar listens.

### Changed
- `server.NewHandler` takes the sidecar client (`admin.TrainingJobStarter`, may be nil) after `providers`.

## [0.26.2] - 2026-10-16

### Changed
- Sidecar HTTP API routes reorganised under prefixes (breaking for direct callers): `POST /training/job_start` and `GET /training/job_progress` (were `/start_training_job`, `/get_training_progress`), `POST /infer/query` (was `/generate_response`), `POST /evals/add_to_dataset` and `GET /evals/get_dataset_count` (were `/add_to_eval_dataset`, `/get_eval_dataset_count`). Docs updated.

### Removed
- The `/upload_dataset` and `/list_datasets` sidecar aliases; use `POST /datasets/upload` and `GET /datasets/list`.

## [0.26.1] - 2026-10-25

### Added
- Sidecar training datasets: a `TrainingDataset` pydantic model (`sidecar/ai_train/api/models.py`) used by the dataset endpoints, served at `POST /datasets/upload` and `GET /datasets/list`.
- The Go sidecar client (`internal/sidecar`) gains `UploadTrainingDataset` and `ListTrainingDatasets` and a `TrainingDataset` type, kept separate from the memory `Dataset`.

### Changed
- Dataset timestamps returned by the sidecar (`uploaded_at`, `modified_at`) are now timezone-aware UTC, so the Go client can parse them.

## [0.26.0] - 2026-10-25

### Added
- Gemma-4 fine-tuning and inference in `sidecar/ai_train/`, ported from `gloflow_phoenix/gf_phoenix/ai_train`: 4B (`google/gemma-4-E4B-it`, Unsloth, A10G) and 12B (`google/gemma-4-12B-it`, plain transformers + peft + trl, A100, because its `gemma4_unified` architecture cannot be loaded by Unsloth). Each size has its own image (`requirements_train.txt`, `requirements_gemma4_12b.txt`).
- `modal run app.py` actions `sync`, `validate`, `train --model-size 4b|12b` (replaces the stub) and `generate --prompt ...`; `modal serve app.py` serves the web API (`/training/job_start`, `/training/job_progress`, `/infer/query`, `/evals/*` and `/datasets/*` endpoints, `/healthz`).
- Live training progress written to the progress volume, adapters saved per size under `/models/finetuned_model_<size>`, the 325-example tool-calling dataset and its generator in `finetune_data/`, Gemma-4 docs in `docs/training/`, and local unit tests (`python -m unittest test_ai_train_core`).
- Provider interface gains `asgi_app`, `reload_volumes` and per-path `commit_volumes`; new config `SIDECAR_VOL_EVAL` and `SIDECAR_VOL_HF_CACHE`.

### Changed
- `SIDECAR_GPU` is now an optional override; by default 4b uses `a10g` and 12b uses `a100`.
- Fixed in the port: 12B inference now loads through transformers + peft (the original routed it through Unsloth, which cannot load that model).

## [0.25.0] - 2026-10-25

### Added
- Training bootstrap skeleton in `sidecar/ai_train/`, modelled on `gloflow_phoenix/gf_phoenix/ai_train`: `app.py` declares the remote functions (`ping`, a stub `train`) and a CLI entrypoint (`modal run app.py [--action ping|train]`); `config.py` holds provider-neutral settings (env overridable: `SIDECAR_PROVIDER`, `SIDECAR_GPU`, `SIDECAR_HF_SECRET`, volume names); `ai_train_core/bootstrap.py` is the code that runs inside the container.
- Compute providers sit behind `providers/base.py` (`Provider`, `FunctionSpec`, `ImageSpec`); Modal is the only implementation (`providers/modal_provider.py`, the only file importing `modal`), so others such as AWS can be added later.
- [docs/training/sidecar.md](docs/training/sidecar.md) gains a "Remote training bootstrap" section: layout, how to run it, the `SIDECAR_*` settings, the provider abstraction and how to add a provider.

## [0.24.1] - 2026-10-24

### Added
- `docker-compose.yml` runs the server and the Python sidecar together on one private network (`gligabao`). The server waits for the sidecar's health check, reaches it at `http://sidecar:8787`, keeps its data in the `gligabao-data` volume, and both ports are published on `127.0.0.1` only. `docker compose up --build` starts both (set `ANTHROPIC_API_KEY`, optionally `OPENAI_API_KEY`).

## [0.24.0] - 2026-10-24

### Added
- Python sidecar skeleton in `sidecar/`: `main_sidecar.py` is a minimal FastAPI server (`GET /health`) listening on `SIDECAR_HOST:SIDECAR_PORT` (default `127.0.0.1:8787`); dependencies in `sidecar/requirements.txt`.
- `Dockerfile.sidecar` packages the sidecar, and `run_build_sidecar.sh [image[:tag]]` builds the image (default `gligabao-sidecar:latest`).
- Go client for the sidecar in `internal/sidecar` (`sidecar.New`, `Client.Health`).
- [docs/training/sidecar.md](docs/training/sidecar.md): documents the sidecar, its container and the Go client, linked from the README.

## [0.23.1] - 2026-10-24

### Added
- [docs/hooks.md](docs/hooks.md): documents the hooks available to programs embedding gligabao (`ServeOptions.Hooks` system events with every event type and its fields, and the timeseries provider callback), linked from the README.

## [0.23.0] - 2026-10-15

### Added
- Remember manager. One goroutine now runs every run of the remember text pipeline, **one at a time** (runs are serialized for now). `POST /v1/gb/remember` and `POST /v1/gb/eval/remember` no longer run the pipeline themselves: they send the manager a request, get the ID of the run back at once, and wait for it to complete, so the HTTP behaviour is unchanged. Images are a different pipeline and are still remembered in the handler. See [docs/remember-manager.md](docs/remember-manager.md).
- A run is queued with its row in `gb_remember_runs` already created (status `started`, every stage `not_started`), so its ID is known before it starts and its status can be checked later; the row is overwritten when the run begins. A queued run that is cancelled (the client left) or never runs (shutdown) is marked `failed`.
- The queue is replaceable: by default a Go channel, or callbacks supplied with `memory_remember.WithQueue(QueueHooks{Enqueue, Dequeue})` so that an external queue system can be used. The queue carries run IDs only.
- Go: `memory_remember.NewManager`, `Manager.Submit`, `Manager.Status`, `Manager.Wait`, `Request`, `Outcome`, `QueueHooks`, `WithQueue`, `ErrManagerClosed`; `memory_core.WithRememberRunID`.

### Changed
- Go API: `remember.Handler`, `remember.EvalHandler`, `api.Register` and `api.RegisterEval` take the manager as an argument; `server.NewHandler` takes a context (it bounds the manager) and creates the manager. On shutdown the server stops the manager after the graceful HTTP shutdown.
- A remember request that fails before the pipeline starts, once queued, now leaves a `failed` row in `gb_remember_runs` (before, it left none).

## [0.22.0] - 2026-10-23

### Added
- Admin UI: a **remember runs** view with, per database, the number of runs of the remember pipeline in each status (`started`, `succeeded`, `failed`; click one to filter) and the list of the runs (newest first, paged). Clicking a run shows its parameters and, for each stage, its status, start, duration, model runs and error; a run that succeeded with a failed stage (web search, ...) is flagged in the list. Backed by `GET /v1/gb/admin/api/remember-runs`. See [docs/remember.md](docs/remember.md#admin-ui).

## [0.21.0] - 2026-10-22

### Added
- Remember run log. New table `gb_remember_runs`: one row per execution of the remember pipeline, the authoritative record of how it was executed. It has the `status` (`started`, `succeeded`, `failed`) and `error` of the call as a whole, so a run can be checked without looking at the stages, and for each stage of the pipeline (`classify_complexity`, `chunk_text`, `extract_graph`, `summarize_chunk`, `load_candidates`, `resolve_edges`, `store`, `store_series`, `web_search`, `fetch_series`, `observe_series`) a `<stage>_status` (`not_started`, `started`, `succeeded`, `failed`), an `<stage>_error` (`NULL` if none), `<stage>_started_at` / `<stage>_finished_at` and, for the stages that run a model, `<stage>_model_run_ids`: the IDs of their `gb_model_runs`. The row is written when the call starts and updated at every step. Also stored: the user, dataset, kind, `params` (how the call was made) and `artifact_id`. See [docs/remember.md](docs/remember.md#run-log).
- The `remember` response has `remember_run_id`, the ID of the call's row.
- Go: `relational.CreateRememberRun`, `SaveRememberRun`, `GetRememberRun`, `ListRememberRuns`, `RememberRun`, `RememberStage`, the status constants `RememberNotStarted`, `RememberStarted`, `RememberSucceeded`, `RememberFailed`, and `RememberStages`; In `memory_remember`, the pipeline keeps the log with single calls of `runLog` (`runlog.go`): `j.run.Start(stage)`, `j.run.Done(err, stage)` and `j.run.AddModelRun(stage, id)` for each model run; the calls never fail a call. `Extraction`, `EdgePlan` get a `ModelRunID` for that.
- **Schema change**: a new table; existing database files get it when the server starts (`CREATE TABLE IF NOT EXISTS`).

## [0.20.0] - 2026-10-21

### Added
- Admin UI: a **model runs** view with, per database, the totals of the recorded model runs (runs, tokens, cost), their breakdown by type, stage, model and thinking level, and the list of the runs (newest first, paged, filterable by clicking a breakdown row). Backed by `GET /v1/gb/admin/api/model-runs`. See [docs/model-runs.md](docs/model-runs.md#admin-ui).
- Go: `relational.ModelRunGroups`, `ListModelRuns`, `ModelRunGroup`, `ModelRunFilter`.

## [0.19.0] - 2026-10-20

### Added
- Model runs. New table `gb_model_runs`, the dynamic counterpart of the static `gb_models`: one row per invocation of a model, with `type` (`remember`, `remember_image`, `recall`), `stage` (`extract_graph`, `summarize_chunk`, `resolve_edges`, `resolve_series`, `extract_image`, `web_search`, `classify_complexity`, `embed`, `recall`), `model_id` (→ `gb_models`), `reasoning` (the thinking level it ran with: `none`, `low`, `medium`, `high`), `input_tokens`, `output_tokens`, `cost_usd` and `created_at`. **Every** model call is a run: each LLM call, each embedding request, each web search and each Jev classification. See [docs/model-runs.md](docs/model-runs.md).
- Thinking levels for every stage. `POST /v1/gb/remember`'s `reasoning` now takes any LLM stage (`extract_graph`, `summarize_chunk`, `resolve_edges`, `resolve_series`, `extract_image`), and `none` is kept as given. `POST /v1/gb/recall` takes `reasoning` too. `400` for `web_search` (it does not think) or an unknown level. Thinking is **off by default** (`none`) in both pipelines, so no thinking tokens are paid for unless a request asks for them.
- Eval runner: reasoning levels. A case takes `"reasoning"` (a level per stage, and `"recall"` for the recall's answer) and the runner `-reasoning extract_graph=low,recall=medium`, combined stage by stage like models (the case wins) and recorded in the experiment run's `params`. Every case of the suites now sets all of them explicitly to `none` (checked by a test), as the baseline for comparing levels.
- The chunk summary artifact references its run (`gb_artifacts.model_run_id`); `chunks[].summary` of the `remember` response gets `model_run_id`, and the `summarize_chunk` trajectory step too.
- A model without extended thinking (Claude 3 and 3.5) is called without a thinking budget, and its run records `none` (`ai.SupportsReasoning`, `ai.Response.Reasoning`).
- The Python client's `remember` accepts `reasoning` for any LLM stage and with an image (client version 0.7.0).
- Go: `relational.RecordModelRun`, `GetModelRun`, `ModelRunStats`, `ModelRun`, `ModelRunStat`; `memory_core.RecordRun`, `WithStage`, `StageOf`, `StageRecall`, `DefaultReasoning`, `ResolveRecallReasoning`; `ai.Response.ModelRunID`; `graph.Artifact.ModelRunID`, `graph.NewChunkSummaryArtifact.ModelRunID`.

### Changed
- `gb_llm_calls` is replaced by `gb_model_runs`; `relational.RecordLLMCall`, `LLMCallStats` and `LLMCallStat` are replaced by `RecordModelRun`, `ModelRunStats` and `ModelRunStat`; `memory_core.RecordCall` by `RecordRun`.
- A chunk summary artifact keeps only a reference to its run: `gb_artifacts.model_id` and `gb_artifacts.reasoning` (added in 0.18.0) are replaced by `gb_artifacts.model_run_id` (`graph.Artifact.ModelID` and `Reasoning` are removed; the run holds the model and the level, see `relational.GetModelRun`). `reasoning` is accepted with an `image` (stage `extract_image`).
- **Schema change**: existing database files are not migrated; delete the file and let the server recreate it.

## [0.18.0] - 2026-10-19

### Added
- Chunk summaries. `POST /v1/gb/remember` now also summarizes every chunk of a [chunked](docs/chunking.md#chunk-summaries) text with an LLM call of its own (new stage `summarize_chunk`, choosable in `models`; at most 512 output tokens; made with the extractions, before anything is stored, so a failed summary stores nothing). Each summary is stored as an artifact of its own, of kind `chunk_summary` (only the pipeline creates it), whose parent is the **chunk** (document, chunk, summary), with the session and times of the chunk. No entity or edge is extracted from it. A text that is not chunked has no chunk and so no summary.
- Each summary is embedded into a new vector index of its own, `dataset-<id>-summaries` (vector ID `summary-<artifact id>`, metadata `kind`, `artifact_id`, `chunk_id`, `parent_id`, `index`), in the same embeddings request as the chunk's. `VectorStats` (admin UI **View vec db**) lists it, and `DELETE /v1/gb/datasets/{name}` removes it.
- The model and the reasoning level that wrote each summary are tracked on its artifact: new columns `gb_artifacts.model_id` (→ `gb_models`, the model as the API reports it, registered if new) and `gb_artifacts.reasoning` (`none`, `low`, `medium` or `high`), both NULL for any other artifact.
- Reasoning levels. `POST /v1/gb/remember` takes `reasoning` (`{"summarize_chunk": "low"}`; levels `none`, `low`, `medium`, `high`; `400` for another stage, an unknown level, or with `image`). A level turns on extended thinking for the stage with a budget of 1024, 4096 or 16384 tokens on top of the answer's `max_tokens`. `summarize_chunk` is the only stage that takes one for now.
- The response of a chunked text gets `embedded_summaries` and, per entry of `chunks`, its `summary` (`artifact_id`, `text`, `model`, `reasoning`). Trajectories get a `summarize_chunk` step per chunk, and the `embed` step also embeds the summary.
- Go: `graph.ArtifactChunkSummary`, `graph.NewChunkSummaryArtifact`, `Tx.InsertChunkSummaryArtifact`, `Artifact.ModelID` / `Reasoning`, `Counts.Summaries`, `memory.VectorKindSummary`, `memory.SummaryVectorID`, `memory_core.IndexSummaries`, `memory_core.SummaryDataset`, `memory_core.StageSummarizeChunk`, `memory_core.Reasoning`, `WithReasoning`, `ResolveReasoning`, `ai.Request.Reasoning` and `ai.Reasoning*`, `Result.EmbeddedSummaries`, `ChunkResult.Summary`.
- The Python client's `remember` takes `reasoning` (client version 0.6.0).

### Changed
- `Artifact.IsDerived()` is also true for a chunk summary (so it is not a chunk), and a chunked text now stores two artifacts per chunk, so `Counts.Artifacts` is larger by the number of chunks. A chunked `remember` makes at least one more LLM call per chunk.
- **Schema change** (`gb_artifacts.model_id`, `gb_artifacts.reasoning`): existing database files are not migrated; delete the file and let the server recreate it. Chunks stored before this have no summary.

## [0.17.0] - 2026-10-18

### Added
- Admin UI, timeseries view: each series shows a small line plot (green/red/grey by trend) as a preview. `GET /admin/api/timeseries` returns a `preview` per series: at most 120 points as `[unix ms, value]`, downsampled keeping each bucket's min and max.

## [0.16.0] - 2026-10-15

### Added
- Eval runner: `-suite <name>` runs only the cases of that suite (unknown suite is an error listing the available ones) and `-list-suites` prints the suites with their cases. `run_evals.sh` takes `-s|--suite NAME` and `-h|--help`, which shows a formatted list of the eval suites.

## [0.15.1] - 2026-10-15

### Added
- Eval `timeseries_ingest_aapl` (suite `timeseries.json`): remembers a text with made-up Apple price and volume series and checks that they were stored (points, first/last values, anchors). The eval runner supports `timeseries` in a `remember` entry, `expect_series` in a case, and skips the recall for a case with no `query`.

## [0.15.0] - 2026-10-17

### Added
- Admin UI `timeseries` view, filled in: it lists the timeseries stored in each database (standard and eval), across the datasets of all users, newest update first. Per series it shows the period it covers (first to last point, UTC) and its length in minutes, hours or days (the largest unit that fits; hover for all three), the entities it belongs to (anchored directly, endpoints of an anchored fact, or mentioned by an anchored text), its name, key, field, unit, frequency, source and provider, point count, dataset and owner, last update, the change and min/max/mean of its values, and, folded, its anchors (with role and window) and the fetch definition.
- `GET /v1/gb/admin/api/timeseries?db=<name>[&include_deleted=true]` (admin UI only): the series of all datasets with their stats and labelled anchors, without points.

## [0.14.0] - 2026-10-16

### Added
- Admin UI views. Buttons stacked on the left of the page (always vertically centered on the screen, whatever the height of the view, and fixed while scrolling; their right edge on the left edge of the view) switch between the `main` view (the existing dashboard without evals), a new `evals` view (the evals block moved there from `main`) and a new `timeseries` view (an empty placeholder for now). The chosen view is kept in the URL hash. On narrow screens the buttons move into a row above the view.

## [0.13.0] - 2026-10-16

### Added
- `series_observation` artifacts. `POST /v1/gb/remember` takes `timeseries.observations: true` (with `series`, `fetch` or both; off by default). After the text, the web search and the fetch, `remember` derives a new kind of artifact from each series it stored (supplied or fetched, at most 10 per request): a text generated in Go, not by an LLM, from the series' stats (change, trend, high, low, average, largest move) over the period the request wrote, naming the entity the series is about. That text is extracted, reconciled and stored like any other, so what a series says reaches the graph as bi-temporal facts, deduplicated and embedded like all others. A failure never fails `remember`: it is reported per observation. The response gets `series_observations`. See [docs/timeseries.md](docs/timeseries.md#observations).
- An observation artifact has `kind` `series_observation`, the series it describes (`series_id`), a `query` saying which series and window, and as its parent the artifact that anchors the series (the call's artifact, or for a fetched series the artifact the entity came from). Its `valid_at` is the last point of the window. The provenance chain reads: fact, observation artifact, series, anchoring artifact. Like a web search it is not a chunk.
- Trajectories get the `timeseries_observations` input and an `observe_series` step per series.
- The Python client's `remember` takes `observe_timeseries` (client version 0.5.0).
- Go: `memory_core.WithSeriesObservations`, `Result.SeriesObservations`, `graph.ArtifactSeriesObservation`, `graph.Artifact.SeriesID` and `IsDerived`, `Tx.InsertSeriesObservationArtifact`, `memory_timeseries.ObservationText`.

### Changed
- Database schema: `gb_artifacts` gets a `series_id` column (→ `gb_series`, `ON DELETE SET NULL`). Existing SQLite database files are not migrated: delete the file (and the eval database) and the server recreates it. PostgreSQL adds the column by itself.
- `recall` is not changed: it does not follow observations to their series (on hold, see [docs/timeseries-design.md](docs/timeseries-design.md)).

## [0.12.0] - 2026-10-15

### Added
- Timeseries providers. A program embedding gligabao registers a list of providers when it starts the server (`gligabao.ServeOptions.TimeseriesProviders`). A provider (`gligabao.TimeseriesProvider`) has a `Name`, a natural-language `Description` of what it offers and **in which cases it should be used**, an optional `QueryFormat` (what identifies an entity to it, e.g. a ticker symbol) and a `Fetch` callback with the logic of fetching. The providers are validated at startup.
- `POST /v1/gb/remember` takes `timeseries.fetch` (`providers`, `before`, `after`; all optional; alone or with `series`). After the text is stored, an LLM (new stage `resolve_series`, choosable in `models`) reads the providers' descriptions and decides which provider fetches series for which entity of the text (for example a stock price provider for an entity that is a public company), and what to ask it. The callbacks then run in parallel for the period around the text's reference time (by default 30 days before it and nothing after it, so a memory never holds the future of its event), and the series are stored and anchored to the entity and to the artifact it came from, with the period as the window. Fetching again adds points to the same series. A failure in a provider, the LLM or the storage never fails `remember`: it is reported per fetch. The response gets `series_fetches`. `400` for an unknown provider or a malformed window, `503` if the server has no provider.
- Fetched series have `source` `fetched`, their `provider` and a `definition` (entity and query).
- Trajectories get the `timeseries_fetch` input and the steps `select_series_entities`, `resolve_series_providers` and `fetch_timeseries`.
- The Python client's `remember` takes `fetch_timeseries` (client version 0.4.0).
- Go: `memory_core.SeriesProvider`, `ResolveSeriesProviders`, `WithSeriesProviders`, `WithSeriesFetch`, `ResolveSeriesFetch`, `ParseFetchWindow`; `Result.SeriesFetches`.

### Changed
- `timeseries.fetch` is no longer a `400`; `timeseries` needs `series`, `fetch` or both.
- The stages that take a model (`models`) now include `resolve_series`.
- Go: `api.Register`, `api.RegisterEval` and `server.NewHandler` take the registered providers (nil for none).

## [0.11.0] - 2026-10-14

### Added
- Timeseries. `POST /v1/gb/remember` (and `/v1/gb/eval/remember`) takes an optional `timeseries` with `series`: a series has a `key` (and optional `field`, `name`, `unit`, `frequency`), `points` as `[time, value]` pairs and optional `anchors`. The series are stored next to the text, in the same transaction, and anchored to the artifact the request creates (the default) and to the entities and facts that their anchors select. The entities do not exist when the request is made, so an anchor is a selector (`entity: {name, type}`, `edge: {source, relation, target}`) that is looked up after the text has been extracted and stored; IDs of things already stored (`artifact_id`, `entity_id`, `edge_id`) work too. An anchor can have a `role`, a `window` and an `on_unmatched` (`create`, `ignore`, `error`). A series that cannot be anchored stores nothing (`422`). For a chunked text the series are stored after the chunks, anchored to the parent artifact. The response gets `series`. Not allowed with `image` (`400`); `timeseries.fetch` is reserved and is a `400`. See [docs/timeseries.md](docs/timeseries.md).
- `POST /v1/gb/timeseries` stores series in an existing dataset and anchors them to what it holds, for series that are known only after `remember` returned, that change later, or that are too big for a `remember` request (body up to 16 MiB). Sending a key again adds points to the stored series. `GET /v1/gb/timeseries` lists a dataset's series (stats and anchors, no points) and `GET /v1/gb/timeseries/{id}` reads one with its points between `from` and `to` (and the stats of that window).
- Every series has stats computed in Go whenever points are written: count, first, last, min, max, mean, change, percent change, trend and the largest move between two points.
- New tables `gb_series`, `gb_series_points` and `gb_series_anchors` (SQLite and PostgreSQL). Anchors are real foreign keys, so deleting an artifact, entity or edge removes only its anchors.
- Trajectories get the `timeseries` input and a `store_timeseries` step.
- The Python client's `remember` takes `timeseries`, and has `attach_timeseries` (client version 0.3.0).
- Go: `memory_core.WithSeries`, `ResolveSeries`, `SeriesSpec`; package `memory_timeseries` (`Store`, `Attach`, `Summarize`); `graph.ListSeries`, `GetSeries`, `SeriesPoints`, `ListSeriesAnchors`; new `Tx` methods (`UpsertSeries`, `UpsertSeriesPoints`, `ListSeriesPoints`, `UpdateSeriesSummary`, `AnchorSeries`, `FindEntity`, `FindEdgeID`, `CheckArtifact`); `Result.Series`.
- [docs/timeseries-design.md](docs/timeseries-design.md): the design, the changes made while building the first version, and what is left (fetching series from a data provider, derived observation artifacts, embedding, `recall`).

### Changed
- Database schema: three new tables (see above). Existing database files are not migrated: delete the file (and the eval database) and the server recreates it.
- `remember` returns `422` when a timeseries anchor that must match finds nothing.

## [0.10.0] - 2026-10-14

### Added
- Admin UI: web search. A new **Web search** card shows, per database, the totals of the web searches `remember` made: `web_search` artifacts, the datasets that hold them, sources, entities linked to a result (and those only known from the web), facts created or supported, and, for the eval database, the totals recorded in the eval trajectories (entity searches found / empty / failed, searches made by the search tool, entities and facts extracted, latency, cost). Each dataset with web searches has a **View** button.
- Admin UI: the runs of an experiment show how many web searches each eval made, and an eval that made some gets a **View web searches** button. The list shows, per search, its result, sources, the queries sent to the search engine, the entities and facts extracted from the result, its latency, model, tokens and cost (searches read from a dataset, not from a trajectory, lack the latency, cost and search-engine queries).
- Admin API: `GET /v1/gb/admin/api/web-searches`, `GET /v1/gb/admin/api/web-searches/dataset` and `GET /v1/gb/admin/api/evals/runs/{id}/web-searches`. See [docs/web-search.md](docs/web-search.md#admin-ui).

## [0.9.0] - 2026-10-14

### Added
- Web search for `remember`. `POST /v1/gb/remember` (and `/v1/gb/eval/remember`) takes an optional `web_search` flag (default `false`). When set, after the text is stored the key entities of the text (the extracted entities in the most facts, concepts excluded, at most 3) are searched for on the web, to get the latest world events about each. The search is Anthropic's cloud-based web search tool (`web_search_20250305`), so it is only available when an Anthropic API key is supplied: a request with `web_search` and no key returns `503` (and `400` together with an `image`). The server logs at startup whether web search is available. See [docs/web-search.md](docs/web-search.md).
- Each web search result is an artifact of its own, of the new kind `web_search` (a caller cannot ask for that kind). It saves the query that was issued (new column `gb_artifacts.query`) and its parent (`gb_artifacts.parent_id`) is the artifact from which the searched entity came (for a long text, the chunk). The graph is extracted from the result like from any text (reference time: now), reconciled with the stored facts, and stored: the entities discovered on the web are ordinary nodes, linked to the `web_search` artifact (and to the call's session), embedded when vectors are configured. The searched entities are not searched for in turn.
- The `remember` response gets `web_searches`: per entity searched, its query, the parent artifact, the `web_search` artifact, the sources and what the result yielded (`entities`, `edges`, `invalidated_edges`).
- New model stage `web_search` for `models` (the model that runs the web search tool; the results are extracted on `extract_graph`). The Python client's `remember` takes `web_search`.
- The web search is an enrichment that runs after the text is stored: a failure in it is logged, recorded in the trajectory and reported in the result, and never fails the request. It is billed by Anthropic ($0.01 per search, `ai.WebSearchRequestUSD`) on top of the tokens; that is included in the recorded cost (`gb_llm_calls`, trajectory totals). Trajectories get the steps `select_web_search_entities` and `web_search`.
- Eval: the suite `web_search.json` with one case, `web_search_companies`, that remembers a text about Apple, Microsoft and Nvidia with `web_search`; remember entries of a suite can set `"web_search": true`, and a case `expect_web_searches` (checks on the stored `web_search` artifacts).
- Go: `ai.Client.WebSearch`, `memory_core.WebSearcher`, `WithWebSearcher` (makes it available), `WithWebSearch` (asks for it per call), `ErrWebSearchUnavailable`, `StageWebSearch`, `graph.ArtifactWebSearch`, `Tx.InsertWebSearchArtifact`, `Artifact.Query` and `Artifact.IsChunk`, `Result.WebSearches`.

### Changed
- Database schema: `gb_artifacts` has a new column `query`. Existing database files are not migrated: delete the file (and the eval database) and the server recreates it.
- A child artifact is no longer always a chunk: `Counts.Chunks` counts the artifacts with a `chunk_index`, not those with a `parent_id`.
- Go: `server.NewHandler`, `api.Register` and `api.RegisterEval` take one more argument, the web searcher (nil for none; the server passes the Anthropic client).

## [0.8.0] - 2026-10-14

### Added
- Jev, TypeSafe's "system 1" model, as a small package (`internal/jev`) that wraps calls to its evaluation endpoint (`POST https://api.typesafe.ai/v1/systemone`, model `jev-latest`). It is only used when its API key is supplied: `jev_api_key` (default: the `JEV_API_KEY` environment variable). `jev_base_url` (`JEV_BASE_URL`) and `jev_model` are optional overrides. Without a key the server logs that Jev is off and nothing below runs. A call is one request and is not retried, so the measured latency is that of one request.
- First use, a new first stage of `remember`, `classify_complexity`: Jev answers one `choice` question that classifies the incoming text as `simple` (up to 5 entities), `medium` (6 to 20) or `complex` (more than 20) in the number of entities it is expected to yield, as a prediction of the compute needed per entity and edge. The `confidence` Jev returns with its answer, and the probability of each class, are tracked. For now the result is only logged (`jev: remember text complexity`, with `complexity`, `confidence`, `latency_ms`, text size). The stage is advisory: a Jev failure is logged and never fails `remember`. It always runs on Jev, so it is not part of `models`. At most the first 32 KiB of a text are sent to Jev.
- The stage is a step of the ATIF trajectory of the eval endpoints (`classify_complexity`) with its result (complexity, confidence, probabilities), the Jev model version and tokens, and `latency_ms` / `started_at` in the step's extra (also for a failed call), so Jev latency can be measured and compared across runs.
- Go: `jev.Client` (`Evaluate`, `Classify`), `memory_core.WithJev`, `memory_core.Classifier`, `Trace.TimedTool`.

### Changed
- Go: `server.NewHandler`, `api.Register` and `api.RegisterEval` take one more argument, the Jev classifier (nil for none).

## [0.7.0] - 2026-10-14

### Added
- Per-stage LLM models for `remember`. `POST /v1/gb/remember` (and `/v1/gb/eval/remember`) takes an optional `models` object that picks the model of each LLM-invoking stage: `extract_graph` (entities and edges), `resolve_edges` (duplicate/contradiction check) and `extract_image` (the image pipeline). It can be given with every call. A stage that is left out, or given as an empty string, uses the default model, so a call can change one stage and keep the others; without `models` nothing changes. An unknown stage or a malformed model name returns `400`.
- The model that runs the `extract_graph` stage is the one recorded as the `model_id` of the entities and edges it yields (the model name as the provider reports it), so the stored knowledge reflects the model chosen for that stage.
- Evals can vary the models too: `go run ./evals -models extract_graph=<model>,resolve_edges=<model>` sets them for a whole run (recorded in the experiment run's `params`), and a case of a suite can set `"models"` of its own, which wins stage by stage.
- Go: `memory_core.WithModels`, `memory_core.Models` (`ResolveModels`, `ParseModels`, `Merge`), the `memory_core.Stage*` constants and `CallOptions.ModelLLM`. Eval trajectories record the requested `models` in `extra.input`.
- The Python client's `remember` takes `models`.

## [0.6.1] - 2026-10-14

### Added
- New eval case `chunking_register` (suite `evals/suites/chunking.json`): remembers a ~3,700-word, 60-person register (`evals/suites/corpus/harbor_cooperative.txt`) that needs about 20 chunks, then checks that facts from the start, middle and end were extracted and recalled, and that the chunks are stored correctly (count, size, child artifacts, coverage and overlap of the text, provenance of the facts).
- Eval suites: a `remember` entry can take `text_file` (a file under the suites directory) instead of `text`; a case can set `chunk_size` and `expect_min_chunks` to turn on the chunking checks. See `evals/README.md`.

### Changed
- The eval runner waits up to 30 minutes (was 2) for a `remember` call, since a chunked text is extracted chunk by chunk in one request.

## [0.6.0] - 2026-10-14

### Added
- Chunking of long texts. `POST /v1/gb/remember` with a text of more than one chunk (`chunk_size`, 1024 tokens by default) no longer extracts it in one LLM call: the text is stored as an artifact (the parent), split into overlapping chunks, and every chunk is an artifact too, a child of the parent. See the new `docs/chunking.md`.
- The chunker (`internal/chunk`) sizes chunks in tokens (a pure-Go estimate of a BPE tokenizer by default; `chunk.Tokenizer` can be replaced from Go), cuts at paragraph boundaries (oversized paragraphs fall back to sentences, then words), and repeats the tail of each chunk at the start of the next one (`chunk_overlap_percent` of the chunk size, 20 by default, at most 50).
- Each chunk is processed individually: its own entity/edge extraction, candidate comparison against the facts the earlier chunks stored, storage, and embedding. Entities and edges link to the chunk they came from.
- Chunks are embedded into a dedicated vector dataset, `dataset-<id>-chunks` (vector ID `chunk-<chunk artifact id>`, metadata `kind`, `artifact_id`, `parent_id`, `index`), next to the entity and edge ones, using the same embeddings request as the chunk's entities and edges. It is listed by `VectorStats` (admin UI "View vec db") and removed with the dataset.
- Config: `chunk_size` (default 1024; 32 to 8000) and `chunk_overlap_percent` (default 20; 0 to 50), validated at startup. Go: `memory_core.WithChunking`, `gligabao.Config.ChunkSize` / `ChunkOverlapPercent`.
- The remember response gains `chunks` (artifact ID, index, tokens, overlap, byte range, number of entities and edges extracted per chunk) and `embedded_chunks`, only for a chunked text; `artifact_id` is then the parent's. Eval trajectories gain `chunk_text` and `store_parent_artifact` steps.
- Go: `graph.Tx.InsertChunkArtifact`, `graph.NewChunkArtifact`, `Artifact.ParentID` / `ChunkIndex` / `StartOffset` / `EndOffset` / `Tokens`, `Counts.Chunks`, `memory.ChunkVectorID`, `memory_core.ChunkDataset`, `memory_core.IndexChunks`.

### Changed
- DB schema: `gb_artifacts` gains `parent_id` (self-reference, `ON DELETE CASCADE`), `chunk_index`, `start_offset`, `end_offset` and `tokens`. There is no migration: existing databases (and vector directories) must be recreated.
- A text that is not larger than a chunk is processed exactly as before: no chunks and no chunk vector.
- A chunked text is not one transaction: the chunks go in one after the other (each chunk's candidates must see the previous ones), so a failure while storing chunk *k* leaves the parent and the chunks before it. An extraction failure still stores nothing, because every chunk is extracted before anything is written.
- `graph.Counts.Artifacts` counts chunk artifacts as well; `Counts.Chunks` says how many of them are chunks.
- Go: `graph.Tx` gained `InsertChunkArtifact` (implement it in custom backends); `memory_remember.Result` gained `Chunks` and `EmbeddedChunks`.

## [0.5.0] - 2026-10-14

### Added
- Optional `session_id` on `POST /v1/gb/remember` (text and image) and `POST /v1/gb/recall`: a string the caller chooses (at most 128 bytes, no control characters, else `400`) that labels one user/agent session. In Go it is the option `memory_core.WithSessionID`.
- `remember` attaches the session to the artifact (`gb_artifacts.session_id`, and `gb_image_artifacts.session_id` for images) and echoes it as `session_id` in the response.
- New tables `gb_entity_sessions` and `gb_edge_sessions` record which sessions each entity and each edge (fact) was discovered in. They are written for every entity and edge an artifact of a session mentions or states, including ones that already existed and were therefore not written again, so a session that only repeats known facts is still recorded. A call without a session adds no rows.
- `recall` echoes `session_id`, and sets it as the `session_id` of its eval trajectory (previously always the trajectory's own ID; `remember` trajectories do the same), so the calls of one session can be grouped. It does not change retrieval or the answer, and nothing about the recall is stored. The session ID is also in the `remember.*` / `recall.*` monitoring events and log lines.
- `docs/sessions.md`, and the session fields documented in `remember.md`, `recall.md`, `artifacts.md`, `images.md`, `evals.md` and the README.
- Go: `graph.ListEntitySessions`, `graph.ListEdgeSessions`, `Artifact.SessionID`, `ImageArtifact.SessionID`, `atif.Builder.SetSessionID`.

### Changed
- DB schema: new `session_id` columns and the two link tables. There is no migration: existing databases must be recreated.
- `graph.Tx.InsertArtifact` takes a `sessionID` argument; `Tx` gained `LinkEntitySession` and `LinkEdgeSession`.
- `docs/not-included.md`: the session memory entry now says that the `session_id` label is included and only the per-session cache of turns is left out.

## [0.4.5] - 2026-10-14

### Added
- `docs/not-included.md`: a list of things gligabao deliberately leaves out, starting with session memory (the Cognee-style per-conversation cache), why it is excluded, and the rationale around exact/keyword matching.

## [0.4.4] - 2026-10-14

### Changed
- Refactor, no behaviour change: the text pipeline moved out of `internal/memory` into two new subpackages. `internal/memory/memory_remember` has `Remember`, `Extract`, `Store`, `Result`, `ResolveKind`, `CallRemember` and the fact reconciliation, and `internal/memory/memory_recall` has `Recall`, `RecallResult`, the evidence types and `CallRecall`. What both share moved to `memory_core`: `Fact` (with `FactFromEdge`, `FactFromEvidence`), `Key`, `SynthStatement`, `DatasetID` and `ErrDatasetNotFound` (`memory.ErrDatasetNotFound` is still the same error). Go code that embeds gligabao must use the new import paths (e.g. `memory_remember.Remember`, `memory_recall.Recall`).

## [0.4.3] - 2026-10-14

### Changed
- Refactor, no behaviour change: the image pipeline (`RememberImage`, `LoadImage`, `ExtractImage`, `ImageDir`, `WithImageDir`, ...) moved from `internal/memory` to the new subpackage `internal/memory/memory_image`. What it shares with the text pipeline (the `LLM` interface and call recording, per-call options and the ATIF trace, user and dataset name validation, JSON extraction from LLM output) moved to the new subpackage `internal/memory/memory_core`. Go code that embeds gligabao must use the new import paths (e.g. `memory_core.LLM`, `memory_core.WithEval`, `memory_core.TrajectoryDir`, `memory_image.RememberImage`).

## [0.4.2] - 2026-10-14

### Changed
- Admin UI: the header is narrower and has no background or border; only the title and the health indicator are visible.

## [0.4.1] - 2026-10-14

### Added
- Admin UI: the lower right corner shows, in small text, the running gligabao version and a "github url" link to the commit the binary was built from (only when the binary was built inside a git checkout).
- `GET /version`: the `gligabao` object has a new `commit_url` field (GitHub URL of the full commit).

## [0.4.0] - 2026-10-13

### Added
- Entities and edges now record the model that inferred them: a new `model_id` column of `gb_entities` and `gb_edges`, a reference to the new `gb_models` table (NULL if unknown). It is the model the LLM API reported for the extraction call. An entity shared by several artifacts keeps the model that wrote its stored state: the one that created it, then the one that last replaced its description. The value is set by the pipeline, never taken from the LLM's output.
- New table `gb_models` (`id`, `name`, `provider`, `kind` = `llm` or `embedding`, `supported`, `created_at`). The ID is derived from the name alone (first 8 bytes of the SHA-256 of the trimmed, lowercased name, in hex), so a model has the same ID in every database.
- On every startup gligabao inserts the models it supports into `gb_models` and marks them `supported`: the default chat and embedding models and every key of the price table (built-in prices plus `[prices]` in the config). Models that are no longer supported keep their row with `supported` cleared. A model that is only seen in an API response (e.g. a dated snapshot like `claude-haiku-4-5-20251001`) is inserted, not supported, when something it inferred is stored.
- `model_id` appears in the graph JSON (`GET /v1/gb/admin/api/graph`, the eval graph endpoint), which also lists the referenced models (`models`: id, name, provider, kind, supported), in recall evidence and in the remember result.
- Admin UI (eval graph view): the model name is shown in the tooltips, in the details of the clicked entity and of each of its facts, and the status line lists the models that inferred the graph.

### Changed
- DB schema: new `gb_models` table and `model_id` columns. There is no migration: existing databases must be recreated.

## [0.3.0] - 2026-10-13

### Added
- Admin UI: paste an image (Ctrl+V) anywhere on the page to remember it. The image opens in an overlay over a tinted background; enter the user and dataset and press Remember to call `POST /v1/gb/remember` with the image. A spinning circle shows while the server works, and the extracted metadata (theme, title, text blocks, hashes, model, tokens, cost, cached or new) appears next to the image. Esc, the Close button or a click on the background closes it.
- Admin UI: an "Image store" card on the dashboard with the number and total size of the stored images, their extractions, LLM tokens and cost, counts by media type and by theme, and a comparison of the image directory with the database (files on disk, missing files, untracked files). It refreshes after an image is remembered from the UI.
- `GET /v1/gb/admin/api/images[?db=<name>]`: the statistics behind the card.

## [0.2.0] - 2026-10-13

### Added
- Image knowledge extraction: `POST /v1/gb/remember` (and the eval endpoint) accepts a base64 `image` (JPEG, PNG, GIF or WebP, up to 5 MiB) instead of `text`. It runs a separate image pipeline: one vision-LLM call (default model `claude-haiku-5-5`) reads the title and text blocks in the image (OCR) and classifies the whole image by a theme (`plot`, `chart`, `graph`, `diagram`, `table`, `document`, `screenshot`, `slide`, `map`, `photo`, `illustration`, `other`). See [docs/images.md](docs/images.md).
- Image files are stored on the file system, never in the database: in an image directory next to the SQLite file (`<name>.images`, e.g. `bin/gligabao.images`) as `<dataset id>/<sha256>.<ext>`. Set it with `serve --image-dir` or `ServeOptions.ImageDir`.
- New tables, created on startup in existing databases too: `gb_image_artifacts` (metadata only: media type, SHA-256, size and the file's path relative to the image directory), `gb_image_extractions` (theme, title, text, the model's raw output, tokens and cost) and `gb_image_text_blocks` (the text regions in reading order). Nothing is added to the graph, the vector store or `gb_artifacts` yet; grounding comes later.
- An image already in the dataset (same SHA-256) is not processed again: `remember` returns the stored extraction with `"cached": true`, without an LLM call or new rows. Only the same user's dataset is searched.
- Image calls are logged in `gb_llm_calls` with type `remember_image`, and emit the `remember_image.completed` / `remember_image.failed` system events.
- The LLM client can send images (`ai.Message.Images`).
- Python client: `Client.remember(user_id, image=<bytes or path>)`; `text` is now optional (exactly one of `text` and `image` is required).

### Changed
- A text larger than 1 MiB is still rejected with `400`, but the request body limit is now about 7 MiB, to fit images.

## [0.1.0] - 2026-10-13

First tracked version; summarizes everything built so far.

### Added
- Temporal knowledge graph memory: `POST /v1/gb/remember` extracts entities and facts (with validity intervals and artifact provenance) from text; `POST /v1/gb/recall` answers questions with evidence.
- Datasets owned by users, OWL ontologies, graph export (`GET /v1/gb/datasets/{name}/graph`).
- SQLite and PostgreSQL relational backends; chromem-go (default) and Pinecone vector stores; entities and edges embedded into per-dataset vector stores.
- Public Go API at the repo root for embedding gligabao, and the `gligabao` CLI (`serve`).
- Eval mode: endpoints returning ATIF trajectories, eval suites, experiments and runs kept in an eval database.
- Embedded admin UI at `/v1/gb/admin/`: datasets, graphs, vectors, evals and remember traces.
- System event hooks (`monitoring`), structured logging with logrus.
- Version tracking: `VERSION` embedded in the binary, this changelog, `gligabao version`, `--version`, `GET /version`.
