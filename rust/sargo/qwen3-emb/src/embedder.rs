//! The reusable engine of phase 6: the `Workspace` buffers are allocated once (`Embedder::new`) and every `embed` call carves them again, so
//! a steady-state call performs no heap allocation (checked by `tests/alloc_gate.rs`).

use qwen3_emb_core::isa::Exec;
use qwen3_emb_core::model::{embed, ActMode, Weights, Workspace};
use qwen3_emb_core::q8::BlockQ8_0;
use qwen3_emb_core::HIDDEN;

/// Weights, the buffers for up to `max_tokens` tokens and the executor (instruction set + threads).
pub struct Embedder<'a> {
    weights: Weights<'a>,
    floats: Vec<f32>,
    blocks: Vec<BlockQ8_0>,
    max_tokens: usize,
    mode: ActMode,
    exec: Exec<'a>,
}

impl<'a> Embedder<'a> {
    /// Allocates the arena for sequences of up to `max_tokens` tokens (this is the only allocation).
    pub fn new(weights: Weights<'a>, max_tokens: usize, mode: ActMode, exec: Exec<'a>) -> Result<Embedder<'a>, String> {
        if max_tokens == 0 {
            return Err("embedder: max_tokens must be > 0".to_string());
        }
        Ok(Embedder {
            weights,
            floats: vec![0.0; Workspace::f32_len(max_tokens)],
            blocks: vec![BlockQ8_0 { d: 0, qs: [0; 32] }; Workspace::block_len(max_tokens)],
            max_tokens,
            mode,
            exec,
        })
    }

    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    /// The L2-normalized `out.len()`-dimensional embedding of `ids` (`out.len()` in `1..=1024`; the ids must already end with `<|endoftext|>`).
    pub fn embed(&mut self, ids: &[u32], out: &mut [f32]) -> Result<(), String> {
        if ids.len() > self.max_tokens {
            return Err(format!("embedder: {} tokens, the arena holds {}", ids.len(), self.max_tokens));
        }
        let mut ws = Workspace::carve(ids.len(), self.mode, &mut self.floats, &mut self.blocks)?.with_exec(self.exec);
        embed(&self.weights, ids, &mut ws, out).map_err(String::from)
    }

    /// One embedding per input, back to back in `out` (`inputs.len() * dim` values, `dim = out.len() / inputs.len()`). The inputs run one
    /// after the other (no padding, so the result of an input never depends on the others).
    pub fn embed_batch(&mut self, inputs: &[&[u32]], out: &mut [f32]) -> Result<(), String> {
        if inputs.is_empty() || out.len() % inputs.len() != 0 || out.len() / inputs.len() > HIDDEN {
            return Err("embedder: out must hold inputs.len() embeddings of 1..=1024 values".to_string());
        }
        let dim = out.len() / inputs.len();
        inputs.iter().zip(out.chunks_exact_mut(dim)).try_for_each(|(ids, o)| self.embed(ids, o))
    }
}
