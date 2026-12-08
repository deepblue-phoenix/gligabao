# sargo

A small model request router. A caller POSTs one provider-neutral inference request; sargo forwards it
to Anthropic or OpenAI and returns the reply in the same neutral shape. Tool calling is supported.
No streaming yet. The server is blocking, one thread per connection.

## Library and binary

The package is both: `src/lib.rs` exposes the modules (`config`, `router`, `providers`, ...) and `src/main.rs` is the `sargo` binary, which only does the start-up. Other crates can depend on it (`sargo = { path = "..." }`) and build their own `main`.

## Run

```sh
ANTHROPIC_API_KEY=... OPENAI_API_KEY=... cargo run      # reads ./config.toml (optional)
cargo run -- path/to/config.toml                        # or SARGO_CONFIG=path/to/config.toml
cargo test
```

## GCNII* graph classifier

sargo also holds GCNII* (the untied GCNII variant), ported from the deepblue engine of baby_thinker (`src/gcnii/`), with training and inference on the CPU.

```sh
sargo gcnii train DIR --save w.bin [--epochs 30] [--lr 0.01] [--batch 4] [--hidden 16] [--depth 16] [--model gcnii|graphgps] [--seed N]
sargo gcnii eval DIR --load w.bin
sargo gcnii infer graph.json --load w.bin [--classes a,b]
sargo gcnii embed DIR|graph.json --load w.bin --out e.jsonl [--normalize]
# train also: [--grad-stats K] [--grad-map K] [--export-embeddings FILE] [--normalize]
```

`--grad-stats` / `--grad-map` print the gradient histograms and the per-element gradient map as `@grad` / `@gradmap` lines (format at the top of `src/gcnii/metrics.rs`). `embed` writes JSON lines `{"path", "class"?, "names"?, "embedding"}`.

`--model gcnii|graphgps` picks the model of a new one (default `gcnii`). `graphgps` is GraphGPS (`graph-core/src/graphgps`, see `docs/graph_algo/graphgps.md`): an RWSE input, then per layer a GCNII* step and a global self-attention, a LayerNorm and an FFN; its files start with `GPS*` (`GPSL`). The other commands detect the model from the file. `POST /v1/gcnii/train` takes `"model": "gcnii"|"graphgps"`. Same for `train-link` (new models).

DIR holds graph documents `{"n": N, "edges": [[a,b],...], "nodes": [{"name", "type"}, ...], "class": "..."}` as `.json` files or `.jsonl` lines (a `.json` without `class` takes its parent dir name). The weights file stores the size and node types and is compatible with the `gcnii_star` files of deepblue. To serve it, set `[gcnii] weights = "w.bin"` (and optionally `classes`) in `config.toml`, then `POST /v1/gcnii/infer` with `{"graph": {"n": 4, "edges": [[0,1],[1,2]]}}` answers `{"class", "index", "logits", "probabilities", "nodes", "edges"}`; `POST /v1/gcnii/embed` with `{"graph": {...}, "normalize": true}` answers `{"embedding", "dim"}`. `POST /v1/gcnii/link` is link prediction: `{"graph": {...}, "node": {"name"?, "type"?, "neighbors"?: [idx]}, "top_k"?}` adds the new node to the graph, and answers `{"node", "nodes", "scores": [{"node", "name"?, "score", "connected"}]}`, the cosine (0..1) of the new node's embedding with each existing node, best first. It uses the trained model as is (no extra training); a node with no `neighbors` is scored from its `type` alone. CLI: `sargo gcnii link GRAPH.json --load w.bin --type T --neighbors 0,3 --top-k 5 [--method cosine|head]`. A second way to score is a trained link head (`method` `head`, the default when the model has one): `sargo gcnii train-link DIR --save out.w [--init cls.w] [--encoder frozen|train] [--class-weight X]` trains it (or `POST /v1/gcnii/train` with `"task": "link"`), and `sargo gcnii eval-link DIR --load w.bin` / `POST /v1/gcnii/link/eval` tests both methods on nodes held out of the graphs. See `docs/gcnii-link.md`. **Enrichment** (learn from graphs grounded to an ontology, ground new ones): graph documents with `"base": B` (nodes `0..B` the concepts, the rest from the ontology, the edges between them the grounding) train with `train-link` as they are (every grounding edge is hidden and is a positive pair; `graph-core/src/common/enrich.rs`); `sargo gcnii eval-enrich DIR --load w.bin` tests with the grounding hidden, and `sargo gcnii enrich G.json --ontology ONTO.json --load w.bin [--top-k 3] [--threshold X]` proposes the ontology nodes for each concept of a graph that was never grounded. See `docs/graph_algo/gcnii-enrich.md`.

### Per-user training and inference over HTTP

With `[gcnii] models_dir` set (gligabao sets it, through `$SARGO_GCNII_MODELS_DIR`, to `sargo_gcnii_dir`), sargo trains and serves one GCNII* model **per user id**, saved in `<models_dir>/<hex of the user id>/` (`model.weights`, `classes.json`) and loaded on first use:

- `POST /v1/gcnii/train` with `{"user_id", "graphs": [{"n", "edges", "nodes"?, "class"}, ...], "epochs"?, "lr"?, "batch"?, "hidden"?, "depth"?, "model"?, "seed"?}` checks the data and starts the training on a background thread: `202 {"user_id", "job"}`. `400` bad data, `409` if that user is already training, `503` without `models_dir`.
- `POST /v1/gcnii/train/status` with `{"user_id"}` answers `{"user_id", "trained", "job"}`; `job.status` is `running` (with `epoch` and `epoch_loss`, the last finished epoch and its mean loss), `done` (with `accuracy` and `loss` on the training graphs), `failed` (with `error`) or `cancelled`.
- `POST /v1/gcnii/train/cancel` with `{"user_id"}` stops that user's training at its next batch (`202`, the job ends `cancelled`, the user's previous model is kept; `409` if the user is not training). A finished training replaces the user's model.
- `POST /v1/gcnii/infer`, `/embed` and `/link` take an optional `"user_id"`: with it they use that user's model (`404` if the user has none), without it the global `[gcnii] weights` model.

gligabao's Go side (`go/internal/sargo/gcnii.go`, `go/internal/api/model`) starts sargo once at startup and then only calls these endpoints; see `docs/gcnii.md`.

## graph-core: the model for environments without an OS

`graph-core/` (a cargo workspace member, the crate `graph-core`) holds the maths of two independent models, each in its own directory with its own `Dims`, parameter layout, `Workspace`, C ABI and tests: `gcnii/` (GCNII*) and `graphgps/` (GraphGPS). A model uses `common/` (small pure functions and plain types: `Graph`, features, `Rng`, scalar helpers, the link head, and the GCNII* kernels GraphGPS also runs in `common/layer.rs`) and nothing of the other models; the crate has no model dispatch (`src/gcnii/engine.rs` here picks the model by `Kind`). It is `#![no_std]`, never allocates, and its only dependency is `libm`. Everything it uses is given by the caller as slices: the flat parameters (`Dims::params_len`), the graph in CSR form (`common::graph::Graph`, with the self loops; `normalize` fills Â), X, and one work buffer of `workspace_len(..)` floats that `Workspace::new` carves up (a Rust `Vec` or array, or a C buffer; nothing is kept between calls). A workspace made for inference needs about `4 * hidden * n` floats whatever the depth; one made for training keeps every layer (`example_grads`, `backward_encoder`). Each model has its own `ffi.rs` with the C ABI (`gcnii_workspace_len`, `gcnii_forward`, `gcnii_example_grads`, and the same with the prefix `graphgps_`); the embedder of the static library provides the panic handler. The rest of this crate (`src/gcnii/`) is the `std` side: JSON, the type vocabulary, weights files, RNG, SGD, batches, per-user models; `model.rs` calls the core with `Vec` buffers. **All** the model computation goes through the core, for inference and training: layers, loss, gradients, X (`common/features.rs`), initial weights and RNG (each model's `init.rs`, `common/rng.rs`), SGD, graph normalization, and the link head and cosine scorer (`common/link.rs`). `src/gcnii/` only prepares data, calls it, and post-processes (L2-normalized embeddings, metrics). Tests: `cargo test --workspace`.

## Embedded in the gligabao binary

`./run_build.sh --sargo` (in the repo root) builds sargo as a static musl binary (`./run_build_rust.sh --embed`: needs cargo and
`musl-tools`), copies it to `bin/sargo` and builds gligabao, which embeds it with `embed.go` (package `sargoembed`) together with
this directory's `config.toml`, the default config (`gligabao sargo config` prints it). The binary is for the architecture of the
build machine; without `--sargo`, `bin/` only holds `.gitkeep` and the gligabao binary has no sargo.

- `gligabao sargo serve [--sargo-config FILE]` extracts both to a temporary directory and runs the server in the foreground until
  interrupted. With `--sargo-config FILE` (or `$SARGO_CONFIG`) that file is used instead of the embedded default config. The API
  keys come from the environment.
- `gligabao serve` starts it too, as a child process stopped with the server, when `sargo = true` in `gligabao.toml` (or `serve --sargo`);
  `sargo_config = "file.toml"` uses a config of yours instead of the embedded default (relative to `gligabao.toml`). The server does not
  start if the binary has no sargo or sargo fails to start. sargo gets the `anthropic_api_key` / `openai_api_key` of the config as
  `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` (so keys from a secret store work); it listens on `server.address` of its config
  (default `127.0.0.1:8431`). The same for `gligabao.Mount`.
- In Go, `sargo.StartServer(ctx, sargo.ServerOptions{ConfigPath: ...})` (`go/internal/sargo/server.go`) does the same in the
  background: it waits for `GET /health` and returns a `*Server` with a ready `Client`; `Stop` kills the child and removes the files.
  The address of the client is `server.address` of the config in use.

## Config

`config.toml` (all keys optional, the shipped file lists the defaults): `[server]` address, read timeout and
max body size; `[http_client]` provider timeout; `[providers.anthropic]` / `[providers.openai]` base URL and the
name of the env var holding the API key (keys are never in the file); `[gcnii]` the weights file, class names and `models_dir` (per-user models; `$SARGO_GCNII_MODELS_DIR` overrides it). Unknown keys are rejected.
It is loaded once in `src/main.rs` into the `Config` struct (`src/config.rs`) and passed by reference to the
server and the providers. If no config path is given and `./config.toml` does not exist, defaults are used.

## API

`GET /health` -> `{"status":"ok"}`

`POST /v1/infer`

```json
{
  "provider": "anthropic",
  "model": "claude-sonnet-4-5",
  "system": "You are helpful.",
  "messages": [{"role": "user", "content": [{"type": "text", "text": "Weather in Oslo?"}]}],
  "tools": [{"name": "weather", "description": "Get weather",
             "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}],
  "max_tokens": 1024
}
```

Reply:

```json
{
  "provider": "anthropic", "model": "claude-sonnet-4-5",
  "content": [{"type": "tool_use", "id": "tu_1", "name": "weather", "input": {"city": "Oslo"}}],
  "stop_reason": "tool_use",
  "usage": {"input_tokens": 50, "output_tokens": 20}
}
```

`stop_reason`: `end_turn`, `tool_use`, `max_tokens` (or the provider's raw value).

### Tool calling

sargo is stateless; the caller runs the loop. When `stop_reason` is `tool_use`, run the tools, then send the
same request again with two messages appended: an `assistant` message with the returned `content` unchanged,
and a `user` message with one `{"type": "tool_result", "tool_use_id": "<id>", "content": "<result>"}` block
per tool call (add `"is_error": true` if the tool failed). Repeat until `stop_reason` is `end_turn`.

Errors: `{"error": "..."}` with 400 (bad request), 502 (provider failed), 503 (provider not configured).

## JSON Schema

`inference.schema.json` (JSON Schema draft 2020-12) describes the whole API for clients: the root schema is the
`POST /v1/infer` request body; `$defs` holds `InferenceResponse`, `ErrorResponse` and `HealthResponse`, and the
top-level `x-endpoints` lists each endpoint with its request and reply schemas. Validate requests against it
before sending. A unit test in `src/types.rs` checks that the schema's property names match the Rust structs.

## Swapping parts

- HTTP server: implement `HttpServer` (`src/http_server.rs`), change one line in `src/main.rs`.
- HTTP client: only `src/http_client.rs` calls out.
- New provider: implement `Provider` in a new file in `src/providers/` (and register it in `providers/mod.rs`), add a field and a match arm in `src/router.rs`.

## qwen3-emb: Qwen3-Embedding-0.6B inference (in progress)

`qwen3-emb-core/` (`no_std`, no allocator) holds the `Q8_0` inference engine of Qwen3-Embedding-0.6B (inference only); `qwen3-emb/` is its `std` side (file loading, quantizer, CLI). Phases 1 to 3 are done: the `Q8_0` block and `f16` conversions in the core, and the offline quantizer (`qwen3-emb quantize <model.safetensors> <out.bin>`) in `qwen3-emb`; the Python oracle and the gate are in `qwen3-emb/tools/`; the byte-level BPE tokenizer is `qwen3-emb-core/src/tokenizer.rs` (tables loaded by `qwen3-emb/src/tokenizer.rs`, CLI `qwen3-emb tokenize <model dir> <text>`); the scalar kernels (`Q8_0` quantize/dot/matmul, RMSNorm, RoPE, causal softmax, SwiGLU) are `qwen3-emb-core/src/kernels.rs` and `qwen3-emb/src/model.rs` maps the model file zero-copy; phase 5 adds the x86-64 SIMD kernels (SSE4.1, AVX2, AVX-512 VNNI, `qwen3-emb-core/src/{isa,simd}.rs`), chunked online-softmax attention and thread-pool parallelism (`qwen3-emb/src/exec.rs`; in progress, see `progress.md`); phase 6 adds the allocation-free `Embedder` (`qwen3-emb/src/embedder.rs`), a `criterion` benchmark (`./run_qwen3_container.sh bench`) and the retrieval/latency/allocation gates (`gate 6`; in progress); and the whole toolchain runs in the Docker images of `docker/` through `../../run_qwen3_container.sh`. See `docs/inference/qwen3_embedding_0.6B/instruction.md` and `progress.md`.
