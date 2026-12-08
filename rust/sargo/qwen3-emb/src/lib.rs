//! qwen3-emb: the std side of the engine (I/O only). All computation belongs in `qwen3-emb-core`.
//! See `docs/inference/qwen3_embedding_0.6B/instruction.md`.
//!
//! - `safetensors`: reads the header and single tensors of the official `model.safetensors` (no whole-file load).
//! - `container`: reads `oracle.bin` / the quantized model container (header, JSON directory, tensor bytes).
//! - `tokenizer`: loads `vocab.json`, `merges.txt`, `tokenizer.json` into the tables of the core tokenizer (phase 2).
//! - `exec`: the `rayon` thread pool as the core's `Parallel`, and the best `Exec` of this CPU (phase 5).
//! - `model`: zero-copy `mmap` loader of the quantized model (phase 3).
//! - `q8file`: the offline quantizer, writes `qwen3-emb-0.6b-q8.bin` (format in `docs/inference/qwen3_embedding_0.6B/format.md`).

pub use qwen3_emb_core as core;

pub mod container;
pub mod exec;
pub mod model;
pub mod q8file;
pub mod safetensors;
pub mod tokenizer;
