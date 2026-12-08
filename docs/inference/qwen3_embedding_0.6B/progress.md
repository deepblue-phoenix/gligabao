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

Status: `not started`

- [ ] `vocab.json` + `merges.txt` loader
- [ ] Pre-tokenizer splitter + byte-to-Unicode table
- [ ] BPE merge loop, `<|endoftext|>` append, left-padding helper
- [ ] Gate: 100% bit-exact token ids vs `oracle.bin` on all test strings

Results / notes:

## Phase 3: Scalar `Q8_0` & Math Kernels

Status: `not started`

- [ ] Zero-copy model loader (`BlockQ8_0`)
- [ ] `quantize_row_q8_0`
- [ ] Scalar `vec_dot_q8_0`, RMSNorm, RoPE, causal softmax, SiLU(gate)*up
- [ ] Gate: `[64,1024] x [3072,1024]` vs `F32`: max rel. error < 1.5%, row cosine > 0.9998

Results / notes:

## Phase 4: Full 28-Layer Forward Pass & Pooling

Status: `not started`

- [ ] Single-layer forward (QK-Norm, RoPE, GQA, causal mask, SwiGLU)
- [ ] 28-layer loop, last-token pooling, final RMSNorm, L2 norm (optional Matryoshka slicing)
- [ ] Gate: layers 0 / 14 / 27 and final vs `oracle.bin`: layer 0 cosine > 0.9999; final > 0.9995 vs BF16 and > 0.9999 vs Phase 1 Python `Q8_0`

Results / notes:

## Phase 5: SIMD Kernels & Parallelism

Status: `not started`

- [ ] Runtime dispatch (avx512vnni / avx2 / neon / scalar)
- [ ] SIMD quantize, RMSNorm, SiLU
- [ ] `rayon` row/tile parallelism
- [ ] Online-softmax attention
- [ ] Gate: `proptest` SIMD vs scalar delta < 1e-5; end-to-end cosine vs scalar > 0.99999; peak RSS < 850 MB at 16,384 tokens

Results / notes:

## Phase 6: Benchmarking, Packaging & Integration Harness

Status: `not started`

- [ ] `Workspace` arena (zero heap allocations per `embed()`)
- [ ] `criterion` benchmarks (64 / 512 / 2,048 / 8,192 tokens, batch 1 and 8)
- [ ] BeIR subset retrieval evaluation (nDCG@10)
- [ ] Gate: 0 allocations after init; nDCG@10 within +-0.002 of BF16; < 6 ms (64 tokens), < 35 ms (512 tokens)

Results / notes:
