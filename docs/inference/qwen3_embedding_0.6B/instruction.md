# Qwen3-Embedding-0.6B in sargo: project instructions

Point an agent at this file to make progress on the project. Do **one phase at a time**, and never start a phase before the previous one passed its gate.

## Goal

A Rust, CPU-only, **inference-only** (no training) engine for `Qwen/Qwen3-Embedding-0.6B`, designed around 8-bit weights (`Q8_0`, `W8A8`), living in `rust/sargo/`.

## Guidance documents (read before working)

- [guidence.md](guidence.md): the overall design, the model's pitfalls (QK-Norm, causal mask, left-padding, BPE regex).
- [guidence_8bit.md](guidence_8bit.md): the `Q8_0` scheme, what is quantized and what stays `F32`, the SIMD kernels, the file format.
- [guidence_stages.md](guidence_stages.md): **the 6 phases**, each with deliverables, a verification gate and pass criteria. These are the phases to follow.
- [progress.md](progress.md): what is done so far, one section per phase.

## Where the code lives

Two crates, members of the workspace in `rust/sargo/Cargo.toml`:

- `rust/sargo/qwen3-emb-core/`: `#![no_std]`, **no allocator**, no dependencies (add `libm` only if really needed, as `graph-core` does). Everything that can be written without `std` goes here, so it embeds easily: the model dimensions, the `Q8_0` block and the binary file format parser (over a `&[u8]`), the tokenizer (over caller-given tables), scalar and SIMD kernels (`core::arch` with runtime dispatch only where `core` allows it, otherwise a feature-gated hook), RMSNorm, RoPE, attention, SwiGLU, the layer loop, pooling, L2 normalization, the `Workspace` carved from one caller-given buffer, and a C ABI (`ffi.rs`) if needed. All buffers are slices given by the caller.
- `rust/sargo/qwen3-emb/`: the `std` side, **I/O only**: `mmap` of the model file, reading `vocab.json` / `merges.txt`, the offline quantizer, a CLI, the thread pool (`rayon`) and benchmarks. No model maths here; it calls the core.

Rule of thumb: if a piece of code does not need `std`, it goes in `qwen3-emb-core`. Put in `qwen3-emb` only what needs files, threads, the OS or the heap.

The Python parts (oracle script, Python `Q8_0` check) go in `rust/sargo/qwen3-emb/tools/`. Golden data (`oracle.bin`) and the quantized model are big: do not commit them; document how to regenerate them.

## Rules

- Follow `AGENTS.md` of the repo: functional style (pure functions, immutable data, state passed in and returned), fail fast with clear errors (`Result`, no hidden fallbacks), and the argument-splitting layout for long signatures/calls. In the core there is no heap, so "no mutation" means: output buffers are explicit `&mut [T]` arguments, no hidden state.
- Correctness first: scalar before SIMD, every SIMD kernel keeps a scalar fallback and is tested against it.
- Every phase's gate is a **test or a script that can be rerun** (put it in the crate's `tests/` or `tools/`), not a one-off manual check.
- Only the scope of the current phase: do not run ahead. Things knowingly left out go to `leftover_tasks/` (see `AGENTS.md`).
- Versioning: follow `AGENTS.md` (`VERSION` + `CHANGELOG.md`) for every commit.
- Docs: when a phase lands, document the user-visible result in `docs/` and mention the crates in `rust/sargo/README.md`.
- Toolchain in containers: the whole build and test toolchain for the `qwen3-emb*` crates and the phase gates lives in a Docker image that can be built locally, so a developer does not need Rust, Python or the ML stack installed on the host. Requirements:
  - Dedicated Dockerfiles for this work, not the gligabao `Dockerfile` or `Dockerfile.builder` (those build the server and release binaries). Put them in `rust/sargo/docker/`: `Dockerfile.qwen3-rust` holds Rust stable (with `cargo`, `rustfmt`, `clippy`) and a C toolchain, for building and testing the crates; `Dockerfile.qwen3-oracle` holds Python 3 with the pinned oracle stack (`torch` CPU, `transformers==4.57.3`, `huggingface_hub<1.0`, `safetensors`, `numpy`, installed from a `requirements` file in `rust/sargo/qwen3-emb/tools/`) for the oracle and the quantizer. The versions are pinned, not floating.
  - Build and run from the repo root with one wrapper script (e.g. `run_qwen3_container.sh`, with `build`, `test` and `gate <phase>` subcommands). It builds the image with `docker build`, then runs the command inside, with the repo mounted at `/src`.
  - The image holds no model weights and no `oracle.bin`: the Hugging Face cache and the generated artifacts come from a mounted volume (e.g. `-v qwen3-hf-cache:/root/.cache/huggingface`, and the `artifacts/` dir of the repo), so they are not baked into the image and not committed.
  - Every gate and test named in `progress.md` must be runnable through the container with the same command as on the host, so a result can be reproduced in the container.
  - The image is a Linux image, built for the host architecture (x86_64 and arm64); Docker Desktop on macOS and Windows runs it too. Numbers written in `progress.md` come from the container unless marked as host-only.

## How to work (each session)

1. Read this file, the three guidance files, then [progress.md](progress.md).
2. Find the first phase that is not `done`. If one is `in progress`, continue it from its notes. Do not skip phases.
3. Re-read that phase in `guidence_stages.md` (deliverables, gate, pass criteria).
4. Implement the deliverables. Run `cargo test --offline -p qwen3-emb-core -p qwen3-emb` from `rust/sargo/` (plus the phase's own gate script).
5. **Update `progress.md` as you go**: set the phase status (`not started` / `in progress` / `done`), tick the deliverables, write the measured gate numbers against the pass criteria, the commands to rerun the gate, decisions taken, and open problems. A phase is `done` only when every pass criterion is met and the numbers are written there.
6. If a pass criterion cannot be met, say so in `progress.md` with the numbers and stop; do not relax the criteria silently, ask the user.
7. Commit (with the version bump and changelog) when a phase, or a coherent part of one, is done.
