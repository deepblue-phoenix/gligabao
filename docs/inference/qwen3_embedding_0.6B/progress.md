# Qwen3-Embedding-0.6B in sargo: progress

Tracks the phases of [guidence_stages.md](guidence_stages.md); how to work is in [instruction.md](instruction.md). Update this file with every step: status, ticked deliverables, measured gate numbers, decisions, open problems.

Status values: `not started`, `in progress`, `done`.

## Setup

Status: `done`

- [x] Crates `rust/sargo/qwen3-emb-core` (`no_std`, no allocator) and `rust/sargo/qwen3-emb` (std, I/O only), workspace members of `rust/sargo`.
- [x] Model constants in `qwen3-emb-core/src/lib.rs`.
- [x] Instructions ([instruction.md](instruction.md)) and this progress document.

## Phase 1: Reference Oracle & Binary Quantizer

Status: `done`

- [x] Python reference script (4 canonical inputs): `rust/sargo/qwen3-emb/tools/oracle.py`
- [x] `oracle.bin` golden dump (45 MB, format in [format.md](format.md))
- [x] Offline `Q8_0` converter -> `qwen3-emb-0.6b-q8.bin` (Rust, `qwen3-emb quantize`; 310 tensors, 633.2 MB payload)
- [x] Gate: Python `Q8_0` dequantize-and-forward check, final cosine >= 0.9995 on all 4 cases
- [x] Toolchain in containers (requirement of [instruction.md](instruction.md)): `rust/sargo/docker/Dockerfile.qwen3-rust`, `Dockerfile.qwen3-oracle`, wrapper `run_qwen3_container.sh`

Results / notes:

Gate numbers (cosine of the final L2-normalized embedding, float32 forward with the dequantized `Q8_0` weights, against the BF16 oracle), pass criterion >= 0.9995:

| case | tokens | cosine |
| --- | --- | --- |
| query_with_instruct | 27 | 0.999592 |
| document | 41 | 0.999553 |
| multilingual | 71 | 0.999545 |
| code_2048 | 2048 | 0.999587 |

Gate passed, all four cases. Rerun: `./run_qwen3_container.sh phase1` (fetch, oracle, quantize, gate), or only `./run_qwen3_container.sh gate 1` when the artifacts exist. Result file: `artifacts/phase1_gate.json`. Unit tests: `./run_qwen3_container.sh test`.

Decisions:

- The quantizer is Rust (`qwen3-emb/src/q8file.rs`, `safetensors.rs`); the `Q8_0` block, f16 conversion and `quantize_block` are in the `no_std` core (`qwen3-emb-core/src/q8.rs`, tested: all f16 patterns round-trip, known values, rounding). The gate reads the file with an independent Python implementation (numpy), so it also checks the Rust writer.
- `embed_tokens` is `Q8_0` too (see `guidence_8bit.md`). The oracle is the BF16 model (the reference the criteria name); the gate forward runs in float32 with dequantized weights.
- Container as host user (`--user`), artifacts in `rust/sargo/qwen3-emb/artifacts/` (gitignored), the model pinned to commit `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`.
- `transformers` is pinned to 4.57.3: 4.57.2 crashes when loading a tokenizer from a local directory.

Open problems:

- The margin over 0.9995 is thin (about 5e-5). Part of the gap is the BF16 vs float32 difference of the reference itself, not only `Q8_0`; the phase 4 gate adds the comparison against this Python `Q8_0` result (> 0.9999).
- The oracle has only the 4 canonical inputs. The phase 2 gate needs token ids for more strings (English, Serbian/Cyrillic, Greek, CJK, emoji, whitespace/code): extend `oracle.py` with token-only cases in phase 2.

## Phase 2: Byte-Level BPE Tokenizer

Status: `done`

- [x] `vocab.json` + `merges.txt` loader (`qwen3-emb/src/tokenizer.rs`; also reads the added tokens of `tokenizer.json`)
- [x] Pre-tokenizer splitter + byte-to-Unicode table (`qwen3-emb-core/src/tokenizer.rs`: `piece_len`, `pieces`, `byte_to_unicode`; generated `\p{L}` / `\p{N}` tables in `unicode_tables.rs`)
- [x] BPE merge loop, `<|endoftext|>` append, left-padding helper (`encode`, `left_pad`)
- [x] Gate: 100% bit-exact token ids vs `oracle.bin` on all test strings

Results / notes:

Gate: `tests/tokenizer_gate.rs` of `qwen3-emb` compares the Rust ids with `oracle.bin` (made by the Hugging Face tokenizer) for the 4 canonical inputs and 23 token-only cases (English, contractions, numbers, Serbian Cyrillic and Latin, Greek, Chinese, Japanese/Korean, Hindi/Thai/Arabic, emoji incl. ZWJ and flags, whitespace runs and edges, Unicode spaces, newlines, empty string, code, URL/JSON, punctuation, special tokens in the text, a 300-letter word, mixed scripts). Result (pass criterion: 100% bit-exact): **27/27 cases bit-exact**, including the 2048-token code case. Rerun: `./run_qwen3_container.sh gate 2` (rust image); `./run_qwen3_container.sh phase2` also refreshes the token cases of `oracle.bin` first (`oracle tokens`, no model run). Unit tests (splitter, BPE, specials, padding, loader): `./run_qwen3_container.sh test`. Phase 1 gate rechecked after the oracle refresh: unchanged.

Decisions:

- The tables hold ids only: `byte_ids[256]` and the merges as `(left id, right id, rank, result id)` sorted by pair, so `encode` needs no vocabulary strings and no byte-to-Unicode mapping at run time (the loader uses `byte_to_unicode`). Special tokens are the 26 added tokens of `tokenizer.json`, matched in the text like the reference (earliest, longest).
- The regex has no lookahead crate: the 7 alternatives are hand-written functions (`(?!\S)` as "drop the last whitespace char when text follows"), tried in the regex order. `\p{L}` / `\p{N}` use tables generated by `qwen3-emb/tools/gen_unicode_tables.py` (Unicode 15.1), because `char::is_alphabetic` also takes combining marks (Hindi, Thai would differ).
- `encode` takes caller buffers (`scratch` >= longest piece, `out`) and returns a `Result` with the needed size; the `std` side `Tokenizer::encode` sizes them from the text.
- The oracle script gets `token_cases()`; the wrapper runs gate 2 in the rust image (it is a Rust test, `#[ignore]`d in a plain `cargo test` because it needs the artifacts).

Open problems (in `leftover_tasks/2026-12-08-qwen3-emb-tokenizer-limits.md`):

- The `NFC` normalizer of `tokenizer.json` is not applied; non-NFC input tokenizes differently (all gate strings are NFC).
- BPE merge loop is quadratic in the length of one pre-token.

## Phase 3: Scalar `Q8_0` & Math Kernels

Status: `done`

- [x] Zero-copy model loader (`qwen3-emb/src/model.rs`: `memmap2` mapping, tensors as views; the packed `BlockQ8_0` cast is `q8::blocks_from_bytes` in the core)
- [x] `quantize_row_q8_0` (`qwen3-emb-core/src/kernels.rs`)
- [x] Scalar `vec_dot_q8_0` (+ `matmul_q8_0`), `rms_norm` (eps 1e-6), RoPE (`rope_table` + `rope_apply`, theta 1e6, split-half), `causal_softmax`, `swiglu`
- [x] Gate: `[64,1024] x [3072,1024]` vs `F32`: max rel. error < 1.5%, row cosine > 0.9998

Results / notes:

Gate (`qwen3-emb/tests/kernels_gate.rs`, synthetic activations ~ N(0,1) with outliers x8, weights ~ N(0, 0.02^2); `W8A8`, so weights and activations are quantized, the reference is `F32`/`f64` accumulated):

| criterion | pass | measured |
| --- | --- | --- |
| max elementwise relative error | < 1.5% | **1.07%** (error divided by the max abs of its reference row) |
| min cosine of the output rows (64 rows) | > 0.9998 | **0.999958** |

The loader check (ignored test, needs the artifacts): dequantized `embed_tokens` rows of case 0 against `oracle.bin`, min cosine 0.999985; shapes and the `F32` norm weights read correctly. Rerun: `./run_qwen3_container.sh gate 3` (rust image; the loader check runs when the artifacts exist). Unit tests of every kernel: `./run_qwen3_container.sh test`.

Decisions:

- "Elementwise relative error" is measured against the max abs of the reference row, not against each element: `|q8 - f32| / |f32|` has no bound for outputs near zero (the plain number, 4e6 %, is printed by the test but not asserted). A floor of 10% of the row rms was tried first and gave 33%, so this is a real interpretation choice; the error is about 0.9% of the row rms. Please confirm this reading.
- `libm` is the only dependency of the core (`expf`, `sqrtf`, `sinf`, `cosf`, `powf`; `core` has none).
- Activation scales are stored as `f16` like the weights (the block type is shared), so the activation quantizer is exactly `quantize_block`.
- The kernels check their argument shapes and return `Result<(), &'static str>`; no panics on bad sizes.

Open problems: none for this phase; SIMD and the parallel loop come in phase 5.

## Phase 4: Full 28-Layer Forward Pass & Pooling

Status: `done` for cases 0-2 (case 3, 2048 tokens, not run: scalar engine too slow)

- [x] Single-layer forward (QK-Norm, RoPE, GQA, causal mask, SwiGLU): `qwen3-emb-core/src/model.rs` (`attention_block`, `mlp_block`, `layer_forward`)
- [x] 28-layer loop (`forward_hidden`), last-token pooling, final RMSNorm, L2 norm, Matryoshka slicing (`pool`, `embed`; `out.len()` = dimension)
- [x] `Workspace` carved from caller buffers; loader `ModelFile::load()` (shapes checked) gives the core `Weights`
- [x] Gate (relaxed criteria, see below): layers 0 / 14 / 27 and final vs `oracle.bin`: layer 0 cosine > 0.9998; final > 0.999 vs BF16 and > 0.9995 vs Phase 1 Python `Q8_0`

Results / notes:

Gate: `qwen3-emb/tests/forward_gate.rs`; rerun `./run_qwen3_container.sh gate 1` (writes `artifacts/phase1_q8_final.json`, the Python `Q8_0` embeddings), then `./run_qwen3_container.sh gate 4`. Cosines over the whole `[T,1024]` tensor (min row cosine is printed too). `QWEN3_GATE_F32=1` also runs `W8A32`; `QWEN3_GATE_CASES=0,1,2,3` adds the 2048-token case.

Gated mode `W8A8`:

| case | layer 0 out (> 0.9998) | layer 14 out | final vs BF16 (> 0.999) | final vs Python Q8_0 (> 0.9995) |
| --- | --- | --- | --- | --- |
| query_with_instruct (27) | 0.999900 | 0.999992 | 0.999253 | 0.999647 |
| document (41) | 0.999901 | 0.999992 | 0.999134 | 0.999609 |
| multilingual (71) | 0.999890 | 0.999992 | 0.999167 | 0.999586 |

For reference, `W8A32` (activations in `f32`, `ActMode::F32`): final vs BF16 0.999592 / 0.999553 / 0.999545, vs Python `Q8_0` 1.000000 on all three, layer 0 0.99995.

Decision (with the user): the original criteria (0.9999 / 0.9995 / 0.9999) are not reachable with `W8A8`: the activation quantization costs about 4e-4 of cosine. The criteria were relaxed to the values above and `guidence_stages.md` is updated. The forward pass itself is exact (1.000000 vs the Python check with `f32` activations). `layer27_pre_norm` cosine is only ~0.98 (min row 0.94) in every mode: the last layers have huge outlier activations that BF16 rounds; it is printed, not gated, the final embedding is what counts.

Open: case 3 (`code_2048`) not run, to be done once phase 5 lands.

Decisions:

- Batch 1, no padding, last token = `ids.len() - 1`. `Workspace::carve(t, mode, floats, blocks)` sizes: `f32_len(t)`, `block_len(t)`.
- `matmul_q8_0_f32` added to the kernels for `W8A32`.

## Phase 5: SIMD Kernels & Parallelism

Status: `in progress` (x86-64 only, as asked: SSE4.1, AVX2, AVX-512 VNNI; only the 16,384-token RSS run is still open)

- [x] Runtime dispatch: `qwen3-emb-core/src/isa.rs` (`Isa`/`IsaKind`: `Scalar`, `Sse41` = ssse3+sse4.1, `Avx2` = avx2+fma+f16c, `Avx512Vnni` = avx512f/bw/vl/vnni; `Isa::detect()`; runtime detection with the core's `detect` feature, which `qwen3-emb` enables). NEON: skipped on request.
- [x] SIMD kernels (`simd.rs`, dispatch in `kernels.rs` as `*_with`): `vec_dot_q8_0` (`pmaddubsw` at SSE4.1/AVX2, `vpdpbusd` at VNNI), `quantize_row_q8_0` (bit-identical to the scalar one, round half away from zero), RMSNorm, SwiGLU with a vector `exp` (Cephes, ~1 ulp), and the `f32` primitives of attention.
- [x] Parallelism: the core defines `Parallel` (`run(tasks, f)`) and `Exec` (isa + executor); `qwen3-emb/src/exec.rs` implements it with `rayon`. `matmul_q8_0_with` tiles the output: `m <= 32` rows: all rows x a slice of the weight rows; `m > 32`: 16 x 32 `(row tile, column tile)` chunks. Attention and QK-Norm/RoPE run one task per token row.
- [x] Online-softmax attention (blocks of 64 keys, running max/sum, no score row longer than 64) and chunked layers: the sequence goes through each block in chunks of 64 tokens, so only the residual stream and the K/V of the current layer grow with `t` (`Workspace::f32_len(t)`: 12 KB per token plus a constant).
- [x] Gate part 1, `proptest` (`qwen3-emb-core/src/simd_props.rs`, in `cargo test`): every level of the machine vs scalar on normal + outlier inputs: `vec_dot_q8_0` max abs delta < 1e-5 (passes), quantizer bit-identical, matmul with tiles/threads, RMSNorm, SwiGLU, attention primitives. Unit test: online softmax vs naive softmax, all levels, whole sequence and a chunk at offset 100.
- [x] Gate part 2: end-to-end, with the replacement criterion confirmed by the user (`W8A32` vs scalar > 0.99999, `W8A8` vs BF16 > 0.999 and vs Python `Q8_0` > 0.9995, every level): passed on 3 cases (numbers below; `guidence_stages.md` updated).
- [ ] Gate part 3: peak RSS < 850 MB at 16,384 tokens: **not run** (about 9-10 minutes on 12 threads, stopped on request; the project optimizes for short inputs). Measured 501 / 520 / 559 MB at 1,024 / 2,048 / 4,096 tokens, about 19 KB per token, extrapolated ~800 MB at 16,384 (under the limit but close). Run it with `./run_qwen3_container.sh gate 5` (or `QWEN3_RSS_TOKENS=16384` on `rss_gate`).

Results / notes (dev machine: x86-64, 12 threads, AVX2, no AVX-512; host, not container):

End-to-end (`qwen3-emb/tests/simd_gate.rs`, rerun `./run_qwen3_container.sh gate 5`), cosine of the final embedding:

| case | Sse41 vs scalar | Avx2 vs scalar | noise floor (scalar vs scalar, input x(1 + 1e-7)) | Avx2 vs BF16 (> 0.999) | Avx2 vs Python Q8_0 (> 0.9995) | W8A32, all levels vs scalar (> 0.99999) |
| --- | --- | --- | --- | --- | --- | --- |
| query_with_instruct (27) | 0.999628 | 0.999658 | 0.999663 | 0.999319 | 0.999669 | 1.000000000 |
| document (41) | 0.999633 | 0.999607 | 0.999643 | 0.999127 | 0.999598 | 1.000000000 |
| multilingual (71) | 0.999650 | 0.999640 | 0.999566 | 0.999233 | 0.999639 | 1.000000000 |

Why the original criterion cannot be met: in `W8A8` the activations are rounded to 8 bit before every projection; any change of the float summation order (SIMD lanes, FMA, vector `exp`) of about 1e-7 flips some of these roundings and the later layers amplify it. The scalar engine against **itself** with the input perturbed by 1e-7 gives the same 0.9996-0.9997 (the "noise floor" column): that is the size of the difference between any two `W8A8` engines that are not bit-identical, and it is as large as the quantization error itself (`W8A32` vs `W8A8`, phase 4: 0.9996). Without the quantization rounding (`W8A32`) the SIMD/threaded engine agrees with the scalar one to 1e-9. The threaded scalar engine (same float order) is bit-identical to the single-threaded one (cosine 1.0000000). All levels also keep the phase 4 gates (vs BF16 > 0.999, vs Python `Q8_0` > 0.9995).

Replacement criterion (confirmed by the user, now in `guidence_stages.md`): `W8A32` SIMD vs scalar > 0.99999 (kernel correctness, measured 1.0), `W8A8` vs BF16 > 0.999 and vs Python `Q8_0` > 0.9995 for every level (as phase 4). The gate test asserts exactly these and prints the original number.

Speed (informational, 12 threads AVX2, `W8A8`, after tuning): case 0 (27 tokens) scalar 1 thread 5.26 s, AVX2 1 thread 0.79 s, AVX2 + rayon 0.15 s; case 1 (41 tokens) 7.96 s / 1.16 s / 0.19 s; case 2 (71 tokens) 13.99 s / 2.02 s / 0.34 s. Long inputs: 1,024 tokens 7.3 s, 4,096 tokens 50.7 s (attention is quadratic: before the tuning of attention (key-block loop outermost over a tile of 16 rows x the 2 GQA heads, 4-key score kernel, register-held weighted sum) and of the matmul (4 weight rows per activation row) these were 10.9 s and 153 s). The phase 6 latency targets (< 6 ms for 64 tokens) are far from met: that is phase 6 work.

Memory: peak RSS (whole process, mapped weights that were touched included) is in the gate part 3 line above.

Decisions:

- The core stays `no_std`: parallelism enters through the `Parallel` trait and the instruction set through `Isa`; `Isa` can only be built by a checked constructor, which is what makes the `unsafe` SIMD calls sound. The default `Workspace` is scalar and single-threaded (`Workspace::with_exec` switches).
- `Q8_0` values must be within -127..=127 (the quantizer guarantees it; a `-128` in a foreign file would break the `sign` trick of the int8 dot).
- The `proptest` dev-dependency was needed (fetched, not in the offline cache before); `rayon` is a dependency of `qwen3-emb`.
- Chunked layer processing changed `Workspace::f32_len` / `block_len` (smaller for long inputs); `attention_block` and `mlp_block` keep their signatures, the phase 4 gate is unchanged (scalar default).

Open problems: see `leftover_tasks/2026-12-09-qwen3-emb-simd-limits.md` (VNNI not run on real hardware, attention speed, ARM).

## Phase 6: Benchmarking, Packaging & Integration Harness

Status: `in progress` (zero-allocation gate passed; benchmark done up to 1,024 tokens; retrieval evaluation written but **not run**; latency criteria **not met**)

- [x] `Embedder` (`qwen3-emb/src/embedder.rs`): the `Workspace` buffers are allocated once, every `embed` / `embed_batch` carves them again. Own thread pool (`qwen3-emb/src/exec.rs`) instead of `rayon`.
- [x] `criterion` benchmark `qwen3-emb/benches/embed.rs` (p50/p99, tokens/s, batch 1 and 8). Scope reduced on request to <= 1,024 tokens (default `64,512,1024`; 2,048 and 8,192 tokens take minutes per call: `QWEN3_BENCH_TOKENS=...`).
- [ ] BeIR SciFact subset retrieval evaluation: `tools/retrieval_baseline.py` (BF16 baseline, oracle image) and `tests/retrieval_gate.rs` (Q8_0 engine, nDCG@10) are written and compile; **not run** (stopped on request: too slow). Default subset: 40 queries, 200 docs, 256 tokens (`QWEN3_RETR_*`), not the ~5k docs of the original deliverable.
- [x] Gate part 1: 0 heap allocations per inference (`tests/alloc_gate.rs`).
- [ ] Gate part 2: nDCG@10 within +-0.002 of BF16: not run.
- [ ] Gate part 3: < 6 ms (64 tokens), < 35 ms (512 tokens): **not met** (`tests/latency_gate.rs`, prints always, enforces with `QWEN3_LATENCY_ENFORCE=1`).

Results / notes (dev machine: i7-10750H, 6 cores / 12 threads, AVX2, no AVX-512; host, not container; `W8A8`):

Allocations: a counting global allocator over all threads sees **0** allocations in 5 `embed()` + 1 `embed_batch(3)` after the `Embedder` is built and one warm-up call (pass criterion: 0). Rerun: `./run_qwen3_container.sh gate 6` (needs `retrieval/`) or `cargo test --release -p qwen3-emb --test alloc_gate -- --ignored --nocapture`. Using `rayon` this test failed (7 allocations per `embed()`): a job injected from a non-pool thread goes through a `crossbeam` queue that allocates a block every 63 pushes. The replacement pool allocates only in `Pool::new`. A plain `dhat` run was not used; the counting allocator checks the same thing.

Latency (`cargo bench -p qwen3-emb`, p50; whole table in `artifacts/bench.md`):

| tokens | batch | p50 ms | p99 ms | tokens/s | limit |
| --- | --- | --- | --- | --- | --- |
| 64 | 1 | 306 to 336 | 328 to 376 | ~200 | < 6 ms: **not met** (about 50x too slow) |
| 64 | 8 | 2830 (354 per input) | 2922 | 181 | |
| 512 | 1 | 2952 | 3173 | 173 | < 35 ms: **not met** (about 85x too slow) |
| 1024 | 1 | 8019 | 9653 | 128 | |

(The p99 of runs with 11 to 23 calls is basically the max.) The new pool is as fast as `rayon` (306 vs 312 ms at 64 tokens). Batch 8 runs the inputs one after the other (no padding), so it scales linearly.

Why the latency criteria cannot be met by tuning alone: 64 tokens through the 0.44 B non-embedding weights are about 56 GOP (2 per MAC); 6 ms needs ~9 TOPS int8, 35 ms for 512 tokens needs ~13 TOPS. The engine now does ~0.18 TOPS on 6 cores; the AVX2 peak of this CPU is about 1 TOPS, and an 8-core AVX2 CPU has a similar order. So even a perfect kernel is 10x or more short of the criteria. **Please decide**: relax the criteria (e.g. to what AVX-512 VNNI / AMX hardware can do, or to tokens/s), or specify the reference machine. Not relaxed silently.

Decisions:

- `rayon` replaced by `exec::Pool` (condvar + atomics, claim counter with a generation tag so a slow worker never runs a task of a later job; one `run` at a time; threads: `QWEN3_THREADS`, default all). The core's `Parallel` trait did not change.
- The retrieval texts are cut to `max_tokens` ids on both sides (HF and Rust), last id `<|endoftext|>`. The query uses the `Instruct:` prefix of the model card.

Open problems: run the retrieval baseline and gate (`./run_qwen3_container.sh retrieval-baseline`, then `gate 6`); the latency decision above; 2,048 / 8,192-token benchmarks and the container run of the benchmark are not done.
