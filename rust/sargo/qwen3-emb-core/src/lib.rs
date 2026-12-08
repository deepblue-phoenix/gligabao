//! qwen3-emb-core: Q8_0 (W8A8) inference of Qwen3-Embedding-0.6B. Inference only, no training.
//! `no_std`, no allocator: weights, token ids and every work buffer are slices given by the caller, so it embeds anywhere.
//! As much of the engine as possible lives here (format, tokenizer, kernels, model, pooling); the `qwen3-emb` crate only does I/O (mmap, files, CLI).
//!
//! Project instructions and phases: `docs/inference/qwen3_embedding_0.6B/instruction.md`. Progress: `progress.md` next to it.

#![no_std]
#[cfg(any(test, feature = "detect"))]
extern crate std;

pub mod isa;
pub mod kernels;
pub mod model;
pub mod q8;
#[cfg(target_arch = "x86_64")]
pub mod simd;
#[cfg(all(test, target_arch = "x86_64"))]
mod simd_props;
pub mod tokenizer;
pub mod unicode_tables;

/// Model dimensions of Qwen3-Embedding-0.6B (every one is a multiple of `Q8_BLOCK`).
pub const HIDDEN: usize = 1024;
pub const INTERMEDIATE: usize = 3072;
pub const LAYERS: usize = 28;
pub const Q_HEADS: usize = 16;
pub const KV_HEADS: usize = 8;
pub const HEAD_DIM: usize = 128;
pub const VOCAB: usize = 151_669;
pub const RMS_EPS: f32 = 1e-6;
pub const ROPE_THETA: f32 = 1_000_000.0;
/// `<|endoftext|>`, appended to every input; its hidden state is the embedding.
pub const EOS_ID: u32 = 151_643;
/// Q8_0 block: 32 weights share one scale.
pub const Q8_BLOCK: usize = 32;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dims_are_multiples_of_block() {
        assert!([HIDDEN, INTERMEDIATE, HEAD_DIM].iter().all(|d| d % Q8_BLOCK == 0));
    }
}
