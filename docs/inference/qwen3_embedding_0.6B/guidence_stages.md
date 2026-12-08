Implementing a from-scratch **`Q8_0` (`W8A8`) CPU inference engine in Rust** for `Qwen3-Embedding-0.6B` breaks down cleanly into six verifiable milestones. Each stage builds an isolated primitive and verifies it against an exact mathematical invariant or golden oracle before moving to the next layer.

---

### Phase 1: Reference Oracle & Binary Quantizer

Build the ground-truth baseline and convert weights into a zero-copy, 32-byte-aligned binary format so your Rust runtime never needs to parse `safetensors` or convert `BF16` at startup.

* **Deliverables:**
* Python reference script running official `Qwen/Qwen3-Embedding-0.6B` (Hugging Face `transformers`) on 4 canonical test inputs (short query with `Instruct:` prefix, raw document, multilingual text, and a 2,048-token code file).
* Golden artifact dump (`oracle.bin`): exact token IDs, `embed_tokens` output, Layer 0 post-attention & post-MLP hidden states, Layer 27 pre-norm output, and final L2-normalized `1024`-d vectors.
* Offline `Q8_0` converter producing `qwen3-emb-0.6b-q8.bin`: magic header, JSON/binary tensor directory (`offset`, `shape`, `dtype`), and 64-byte aligned tensor payloads (`Q8_0` blocks of `{ d: f16, qs: [i8; 32] }` for 2D weights; `F32` for 1D RMSNorm/QK-Norm weights).


* **Verification Gate:**
* Run a 30-line Python `Q8_0` dequantize-and-forward check on the quantized file against `oracle.bin`.
* **Pass criteria:** Final embedding cosine similarity **$\ge 0.9995$** across all 4 test cases.



---

### Phase 2: Byte-Level BPE Tokenizer

Implement standalone tokenization matching Qwen3's `tokenizer.json` without pulling in heavy C++ bindings.

* **Deliverables:**
* Loader for `vocab.json` (`151,643` base tokens + special tokens) and `merges.txt`.
* GPT-4-style pre-tokenizer splitter (handling contractions, Unicode letters/numbers, punctuation, and whitespace runs) + byte-to-Unicode mapping table.
* Greedy BPE merge loop + automatic appending of `<|endoftext|>` (`151643`) and left-padding helper for batched sequences.


* **Verification Gate:**
* Unit test comparing Rust token ID arrays against `oracle.bin` token IDs across English, Serbian/Cyrillic, Greek, CJK, emojis, and edge-case whitespace/code strings.
* **Pass criteria:** **100% bit-exact** token ID sequence match on all test strings.



---

### Phase 3: Scalar `Q8_0` & Math Kernels (Correctness First)

Write pure, safe scalar Rust implementations of every mathematical operation before touching `unsafe` SIMD intrinsics.

* **Deliverables:**
* `memmap2` zero-copy model loader mapping `#[repr(C, packed)] struct BlockQ8_0 { d: u16, qs: [i8; 32] }`.
* Dynamic per-row activation quantizer (`quantize_row_q8_0(&[f32], &mut [BlockQ8_0])`).
* Scalar `vec_dot_q8_0`, `RMSNorm` ($\epsilon = 10^{-6}$), RoPE ($\theta = 1,000,000$, split-half rotation), causal softmax, and `SiLU(gate) * up`.


* **Verification Gate:**
* Differential unit tests comparing scalar `Q8_0` matmul against `F32` reference matmul on synthetic `[64, 1024] x [3072, 1024]` matrices.
* **Pass criteria:** Max elementwise relative error **$< 1.5\%$**; cosine similarity of output rows **$> 0.9998$**.



---

### Phase 4: Full 28-Layer Forward Pass & Pooling

Assemble the complete transformer graph and validate layer-by-layer activations against the Python oracle.

* **Deliverables:**
* Single-layer forward pass: Pre-RMSNorm $\rightarrow$ `Q/K/V` projections $\rightarrow$ **per-head QK-Norm (`dim=128`)** $\rightarrow$ RoPE $\rightarrow$ GQA (`16` Q heads, `8` KV heads, `2x` group repeat) with causal mask $\rightarrow$ `O` projection + residual $\rightarrow$ Post-Attention RMSNorm $\rightarrow$ SwiGLU (`Gate/Up/Down`) + residual.
* 28-layer loop $\rightarrow$ extract last-token hidden state (`seq_len - 1`) $\rightarrow$ final `RMSNorm` $\rightarrow$ `L2` normalization (plus optional Matryoshka dimension slicing).


* **Verification Gate:**
* Compare intermediate tensors against `oracle.bin` at Layer 0, Layer 14, Layer 27, and final output.
* **Pass criteria:** Layer 0 cosine similarity **$> 0.9998$**; final `1024`-d embedding cosine similarity **$> 0.999$** against `BF16` oracle and **$> 0.9995$** against Phase 1 `Q8_0` Python check (relaxed from $0.9999$ / $0.9995$ / $0.9999$: `W8A8` activation quantization alone costs that much; with `F32` activations the engine matches the Python check exactly).



---

### Phase 5: SIMD Kernels (`AVX2` / `AVX-512 VNNI` / `NEON`) & Rayon Parallelism

Replace the hot inner loops with architecture-specific intrinsics and multi-threaded row/tile parallelism while preserving scalar fallbacks.

* **Deliverables:**
* Runtime CPU dispatch (`is_x86_feature_detected!` / `is_aarch64_feature_detected!`) selecting `avx512vnni`, `avx2` (`_mm256_maddubs_epi16` + `_mm256_madd_epi16`), `neon` (`vdotq_s32`), or scalar fallback.
* SIMD `quantize_row_q8_0` (horizontal max abs + vectorized reciprocal multiply/round) and SIMD `RMSNorm` / `SiLU`.
* `rayon` parallel outer-loop scheduling across output rows (`out_dim`) for `seq_len == 1..32` and cache-blocked `(row_tile, col_tile)` chunks for longer sequences (`seq_len > 32`).
* Online-softmax (FlashAttention-style) inner loop so `8k–32k` token documents do not allocate `[16, seq_len, seq_len]` score matrices.


* **Verification Gate:**
* Property-based fuzz test (`proptest`) asserting SIMD kernels match scalar kernels across randomized normal/outlier inputs.
* **Pass criteria:** SIMD vs. scalar `vec_dot_q8_0` max absolute delta **$< 10^{-5}$**; end-to-end: `W8A32` embedding cosine vs. the scalar engine **$> 0.99999$** (kernel correctness; `W8A8` cannot reach this against a non-bit-identical engine, the activation rounding amplifies 1e-7 float differences), and for `W8A8` the phase 4 gates for every SIMD level (final vs BF16 **$> 0.999$**, vs Python `Q8_0` **$> 0.9995$**); peak RSS RAM **$< 850\text{ MB}$** even at `16,384` tokens.



---

### Phase 6: Benchmarking, Packaging & Integration Harness

Wrap the engine into a clean, zero-allocation steady-state library/binary and verify latency and retrieval quality under realistic workloads.

* **Deliverables:**
* Reusable `Workspace` arena buffer (pre-allocated scratchpad for quantized activations, `Q/K/V`, and MLP intermediates) so steady-state `embed()` calls perform **zero heap allocations**.
* `criterion` benchmark suite measuring p50/p99 latency and tokens/sec at `64`, `512`, `2,048`, and `8,192` tokens (batch sizes `1` and `8`).
* End-to-end retrieval evaluation on a small BeIR subset (e.g., `SciFact` or `NFCorpus`, ~5k docs) comparing `nDCG@10` against the Hugging Face `BF16` baseline.


* **Verification Gate:**
* Run `dhat` / allocation counter on steady-state `embed()` call and evaluate `nDCG@10`.
* **Pass criteria:** **0 heap allocations** per inference after `Workspace` init; `nDCG@10` delta within **$\pm 0.002$** of `BF16` reference; `< 6 ms` for 64-token queries and `< 35 ms` for 512-token chunks on an 8-core AVX2/NEON CPU.