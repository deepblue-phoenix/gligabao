




Implementing **`Qwen3-Embedding-0.6B` with 8-bit quantization (`Q8_0` / `W8A8`)** on CPU in Rust actually **reduces** engineering complexity compared to raw `BF16` while doubling memory-bandwidth efficiency and cutting RAM footprint to **~640 MB**.

On modern CPUs, integer SIMD dot products (`VNNI` on x86, `SDOT`/`I8MM` on ARM) are the fastest instructions on the chip—and even without VNNI, plain AVX2 `vpmaddubsw` + `vpmaddwd` is dramatically simpler to write than custom `BF16` unpacking.

---

### 1. Choose Your 8-Bit Scheme: `W8A32` (`Q8_0`) vs. `W8A8`

For an embedding model (where batch sizes are usually `1` to `16` sequences), **block-wise `Q8_0` weights with `F32` or dynamic `Q8` activations** is the sweet spot:

* **Memory layout (`Q8_0`, block size = 32):**
Every 32 weights share one `f16` (or `f32`) scale factor $d = \frac{\max(\vert{}w\vert{})}{127}$ and 32 signed bytes `i8` ($q_i = \text{round}(w_i / d)$).
* **Size:** `34 bytes` per 32 weights (`1.0625 bytes/weight` $\rightarrow$ **~635 MB total** for `0.6B`).
* **Accuracy:** Virtually lossless (**> 0.9995 cosine similarity** against `BF16` reference embeddings, `< 0.1%` MTEB recall drop).


* **Activation quantization (`W8A8` dynamic per-row):**
During a linear projection $Y = X W^T$, quantize each input row $X[t, :]$ on-the-fly into `Q8_0` blocks (`i8` + block scale $d_x$) once per layer, then run pure integer `i8 x i8 -> i32` dot products across all output columns. Because $X$ has shape `[seq_len, 1024]` and $W$ has shape `[out_dim, 1024]`, you amortize quantizing $X$ across `1024` to `3072` output rows.

---

### 2. What Should (and Shouldn't) Be Quantized

Do **not** quantize every tensor blindly—keeping sensitive 1D/small tensors in `F32` costs almost zero RAM (< 15 MB) and prevents numerical drift:

| Tensor Group | Params | Precision | Why |
| --- | --- | --- | --- |
| **Token Embeddings (`embed_tokens`)** | ~155M | `Q8_0` (or `F16`) | Pure lookup table (`O(1)` row copy + dequantize 1024 floats per token). |
| **Attention & MLP Projections (`Q, K, V, O, Gate, Up, Down`)** | ~440M | **`Q8_0`** | 99% of FLOPs and memory traffic; runs via SIMD `i8` dot products. |
| **RMSNorm & QK-Norm Weights** | ~0.1M | **`F32`** | Tiny 1D vectors; keeping `F32` prevents variance scaling drift. |
| **RoPE `cos`/`sin` Tables & Attention Softmax** | — | **`F32`** | Softmax exponentiation and RoPE rotations degrade if quantized to 8-bit. |

*(Note: `Qwen3-Embedding-0.6B` ties `lm_head` to `embed_tokens` and discards `lm_head` at inference, so `embed_tokens` is only indexed once per input token at step 0.)*

---

### 3. The Core SIMD `Q8_0 x Q8_0` Kernel (Why It’s Simple in Rust)

You do not need a complex BLAS-style `6x16` register-blocked `F32` micro-kernel. With block-quantized `Q8_0`, an inner loop processing **32 elements at a time** fits cleanly into a single SIMD register load per operand:

#### On x86_64 (AVX2 — works on every x86 CPU since 2013)

AVX2 lacks a signed×signed `i8` instruction, so you use the classic sign-flip trick with `_mm256_maddubs_epi16`:

1. Load 32 bytes of `x` (`__m256i`) and 32 bytes of `w` (`__m256i`).
2. Take `abs(x)` (`_mm256_abs_epi8(x)`) and transfer `x`'s sign onto `w` (`_mm256_sign_epi8(w, x)`).
3. Multiply-add unsigned×signed pairs to `i16`: `prod16 = _mm256_maddubs_epi16(abs_x, signed_w)`.
4. Horizontally add adjacent `i16` pairs into `i32`: `sum32 = _mm256_madd_epi16(prod16, _mm256_set1_epi16(1))`.
5. Accumulate `sum32` across the `K / 32` blocks in an `i32` vector register, reduce horizontally once per block (`hsum_i32`), multiply by `(scale_x * scale_w)`, and add to an `f32` scalar accumulator.

*(If AVX-512 VNNI is available via `is_x86_feature_detected!("avx512vnni")`, steps 2–4 collapse into a single `_mm512_dpbusd_epi32` instruction.)*

#### On ARM64 (Neoverse / Apple Silicon / Graviton)

ARM64 has native signed `i8` dot product instructions (`vdotq_s32` under `std::arch::aarch64` with `+dotprod`):

1. Load two `int8x16_t` vectors each for `x` and `w` (32 bytes total).
2. Execute two `vdotq_s32(acc, x_vec, w_vec)` instructions (8 cycles total, 32 MACs per cycle).
3. Multiply reduced `i32` sum by `(scale_x * scale_w)` and accumulate in `f32`.

This entire SIMD kernel—including runtime CPU feature dispatch (`is_x86_feature_detected!` / `is_aarch64_feature_detected!`) and scalar fallback—is **~120 lines of self-contained Rust**.

---

### 4. Quantization Pipeline & File Format

You don't need to write a GGUF parser unless you want compatibility with `llama.cpp` models:

1. **Offline Quantizer (~80 lines of Python or Rust):** Load the official `Qwen3-Embedding-0.6B` `.safetensors`, quantize the 2D weight matrices (`[out, in]`, where `in = 1024` or `3072`—both are exact multiples of `32`!) into contiguous `(f16_scale, [i8; 32])` blocks, and write your own flat binary file (header + aligned tensor offsets).
2. **Zero-Copy `mmap` Load:** At startup, `mmap` your ~635 MB `.bin` file (`memmap2`), cast slices directly to `#[repr(C, packed)] struct BlockQ8_0 { d: u16, qs: [i8; 32] }`, and run immediately with **zero startup conversion time** and **< 5 ms cold-start latency**.

---

### 5. Realistic `Q8_0` Performance & LOC Estimate

* **Total Codebase Size:** **~1,100–1,500 lines of Rust** (smaller than `BF16` because `Q8_0` dot products eliminate complex cache-packing transposes).
* **CPU Throughput (8-core AVX2 or ARM64 `dotprod`):**
* **64-token query:** **~3–6 ms**
* **512-token document:** **~20–35 ms**
* **2,048-token document:** **~90–140 ms**


* **Subtle Detail to Watch:** Because `Qwen3-Embedding-0.6B` has `hidden_size = 1024` and `intermediate_size = 3072`, **every single matrix dimension in the entire model is divisible by 32** (`1024 = 32 * 32`, `3072 = 96 * 32`, `head_dim = 128 = 4 * 32`). You will never have remainder tail loops in your SIMD kernels.