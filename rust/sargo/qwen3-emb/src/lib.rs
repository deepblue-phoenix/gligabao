//! qwen3-emb: the std side of the engine (I/O only). All computation belongs in `qwen3-emb-core`.
//! See `docs/inference/qwen3_embedding_0.6B/instruction.md`.
//!
//! - `safetensors`: reads the header and single tensors of the official `model.safetensors` (no whole-file load).
//! - `q8file`: the offline quantizer, writes `qwen3-emb-0.6b-q8.bin` (format in `docs/inference/qwen3_embedding_0.6B/format.md`).

pub use qwen3_emb_core as core;

pub mod q8file;
pub mod safetensors;
