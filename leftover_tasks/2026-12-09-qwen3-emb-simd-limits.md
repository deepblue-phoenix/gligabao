# qwen3-emb SIMD / parallelism: what phase 5 left out

**Date** 2026-12-09, **Version** 0.277.0, **Status** open

## Context

Phase 5 of `docs/inference/qwen3_embedding_0.6B/` (`qwen3-emb-core/src/{isa,simd,kernels,model}.rs`, `qwen3-emb/src/exec.rs`) covers x86-64 only (SSE4.1, AVX2+FMA+F16C, AVX-512 VNNI). Knowingly left out:

## Remaining work

- [ ] ARM (`neon`, `vdotq_s32`) and anything non-x86: `Isa::new` refuses it, the engine runs scalar there. Asked to be skipped for now.
- [ ] The AVX-512 VNNI kernel (`dot_vnni`) is compiled and dispatched but was **not run on real hardware** (the dev machine has AVX2 only): run `cargo test -p qwen3-emb-core simd_props` and `gate 5` on a `t3`/`m5` EC2 instance. Only the dot product has a VNNI variant (256-bit vectors); the other kernels use the AVX2 versions at that level; no 512-bit-wide kernels.
- [ ] The W8A32 matmul (`matmul_q8_0_f32`, reference mode) is still scalar and single-threaded.
- [ ] Short-input latency (the main use): 27 tokens take 0.15 s, 71 tokens 0.34 s on 12 threads (target of phase 6: < 6 ms for 64 tokens). Ideas: the two GQA heads share K/V loads in the score kernel, a register-blocked matmul with several activation rows per weight load (`m` is 20-70 here), AVX-512 VNNI untested, fewer fork-joins per layer (one task per call today), a pre-converted `f32` scale table instead of `f16` conversions per block.
- [ ] The 16,384-token RSS gate was not run (about 10 minutes; attention is quadratic).

## Phase 6 (2026-12-10)

- [ ] Latency criteria (< 6 ms for 64 tokens, < 35 ms for 512) are not met (306 ms / 2.95 s on 6 cores AVX2); they need ~9 to 13 TOPS int8, above what such a CPU can do. Decision needed, see `progress.md`.
- [ ] SciFact nDCG@10 gate written but not run; benchmarks at 2,048 / 8,192 tokens not run.
