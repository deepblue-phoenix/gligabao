# Qwen3-Embedding-0.6B in sargo: progress

Tracks the phases of [guidence_stages.md](guidence_stages.md); how to work is in [instruction.md](instruction.md). Update this file with every step: status, ticked deliverables, measured gate numbers, decisions, open problems.

Status values: `not started`, `in progress`, `done`.

## Setup

Status: `done`

- [x] Crates `rust/sargo/qwen3-emb-core` (`no_std`, no allocator) and `rust/sargo/qwen3-emb` (std, I/O only), workspace members of `rust/sargo`.
- [x] Model constants in `qwen3-emb-core/src/lib.rs`.
- [x] Instructions ([instruction.md](instruction.md)) and this progress document.

## Phase 1: Reference Oracle & Binary Quantizer

Status: `not started`

- [ ] Python reference script (4 canonical inputs)
- [ ] `oracle.bin` golden dump
- [ ] Offline `Q8_0` converter -> `qwen3-emb-0.6b-q8.bin`
- [ ] Gate: Python `Q8_0` dequantize-and-forward check, final cosine >= 0.9995 on all 4 cases

Results / notes:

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
