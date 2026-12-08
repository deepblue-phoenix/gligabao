//! Zero-copy loader of `qwen3-emb-0.6b-q8.bin`: the file is `mmap`ed and the tensors are views into the mapping (no startup conversion).

use std::fs::File;
use std::path::Path;

use memmap2::Mmap;
use qwen3_emb_core::model::{LayerWeights, Weights};
use qwen3_emb_core::q8::{blocks_from_bytes, BlockQ8_0};
use qwen3_emb_core::{HEAD_DIM, HIDDEN, INTERMEDIATE, KV_HEADS, LAYERS, Q8_BLOCK, Q_HEADS, VOCAB};

use crate::container::Container;

/// The mapped model file.
pub struct ModelFile {
    map: Mmap,
}

/// A `Q8_0` matrix: `rows` rows of `cols / 32` blocks, row-major.
pub struct Q8Matrix<'a> {
    pub rows: usize,
    pub cols: usize,
    pub blocks: &'a [BlockQ8_0],
}

/// All tensors of the model as views of the mapping; `weights()` borrows them as the core's `Weights`.
pub struct LoadedModel<'a> {
    embed_tokens: &'a [BlockQ8_0],
    layers: Vec<LayerWeights<'a>>,
    final_norm: &'a [f32],
}

impl<'a> LoadedModel<'a> {
    pub fn weights(&self) -> Weights<'_> {
        Weights {
            embed_tokens: self.embed_tokens,
            layers: &self.layers,
            final_norm: self.final_norm,
        }
    }
}

impl<'a> Q8Matrix<'a> {
    /// The blocks of row `r`.
    pub fn row(&self, r: usize) -> &'a [BlockQ8_0] {
        let kb = self.cols / Q8_BLOCK;
        &self.blocks[r * kb..(r + 1) * kb]
    }
}

impl ModelFile {
    /// Maps the file and checks the header.
    pub fn open(path: &Path) -> Result<ModelFile, String> {
        let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        // SAFETY: the file is read-only data; the mapping is only valid while nobody truncates it, the usual `mmap` contract.
        let map = unsafe { Mmap::map(&file) }.map_err(|e| format!("mmap {}: {e}", path.display()))?;
        Container::parse(&map, b"QW3EMBQ8")?;
        Ok(ModelFile { map })
    }

    /// The parsed header and directory (cheap: a JSON of a few tens of KB).
    pub fn container(&self) -> Result<Container<'_>, String> {
        Container::parse(&self.map, b"QW3EMBQ8")
    }

    fn shape(container: &Container, name: &str, dtype: &str) -> Result<Vec<usize>, String> {
        let entry = container.meta["tensors"]
            .as_array()
            .and_then(|ts| ts.iter().find(|t| t["name"] == name))
            .ok_or_else(|| format!("model: no tensor {name}"))?;
        if entry["dtype"] != dtype {
            return Err(format!("model: tensor {name} has dtype {}, expected {dtype}", entry["dtype"]));
        }
        entry["shape"]
            .as_array()
            .map(|s| s.iter().filter_map(|d| d.as_u64().map(|d| d as usize)).collect())
            .ok_or_else(|| format!("model: tensor {name} has no shape"))
    }

    /// A 2D `q8_0` tensor as blocks of the mapping.
    pub fn q8_matrix(&self, name: &str) -> Result<Q8Matrix<'_>, String> {
        let container = self.container()?;
        let shape = Self::shape(&container, name, "q8_0")?;
        let [rows, cols] = shape[..] else { return Err(format!("model: tensor {name} is not 2D")) };
        let blocks = blocks_from_bytes(container.tensor_bytes(name)?).map_err(|e| format!("model: {name}: {e}"))?;
        if cols % Q8_BLOCK != 0 || blocks.len() != rows * (cols / Q8_BLOCK) {
            return Err(format!("model: tensor {name} has {} blocks, shape is {rows}x{cols}", blocks.len()));
        }
        Ok(Q8Matrix { rows, cols, blocks })
    }

    /// A 1D `f32` tensor (RMSNorm / QK-Norm weight) as a view of the mapping.
    pub fn f32_vector(&self, name: &str) -> Result<&[f32], String> {
        let container = self.container()?;
        let shape = Self::shape(&container, name, "f32")?;
        let values = qwen3_emb_core::q8::f32_from_bytes(container.tensor_bytes(name)?).map_err(|e| format!("model: {name}: {e}"))?;
        if shape.iter().product::<usize>() != values.len() {
            return Err(format!("model: tensor {name} has {} values, shape is {shape:?}", values.len()));
        }
        Ok(values)
    }

    /// A 2D `q8_0` tensor whose shape must be `rows x cols`; returns its blocks.
    fn matrix_blocks(&self, name: &str, rows: usize, cols: usize) -> Result<&[BlockQ8_0], String> {
        let m = self.q8_matrix(name)?;
        if (m.rows, m.cols) != (rows, cols) {
            return Err(format!("model: tensor {name} is {}x{}, expected {rows}x{cols}", m.rows, m.cols));
        }
        Ok(m.blocks)
    }

    /// A 1D `f32` tensor of exactly `len` values.
    fn vector_of(&self, name: &str, len: usize) -> Result<&[f32], String> {
        let v = self.f32_vector(name)?;
        if v.len() != len {
            return Err(format!("model: tensor {name} has {} values, expected {len}", v.len()));
        }
        Ok(v)
    }

    fn layer(&self, l: usize) -> Result<LayerWeights<'_>, String> {
        let p = format!("layers.{l}");
        let (q_dim, kv_dim) = (Q_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM);
        Ok(LayerWeights {
            input_norm: self.vector_of(&format!("{p}.input_layernorm.weight"), HIDDEN)?,
            q_proj: self.matrix_blocks(&format!("{p}.self_attn.q_proj.weight"), q_dim, HIDDEN)?,
            k_proj: self.matrix_blocks(&format!("{p}.self_attn.k_proj.weight"), kv_dim, HIDDEN)?,
            v_proj: self.matrix_blocks(&format!("{p}.self_attn.v_proj.weight"), kv_dim, HIDDEN)?,
            o_proj: self.matrix_blocks(&format!("{p}.self_attn.o_proj.weight"), HIDDEN, q_dim)?,
            q_norm: self.vector_of(&format!("{p}.self_attn.q_norm.weight"), HEAD_DIM)?,
            k_norm: self.vector_of(&format!("{p}.self_attn.k_norm.weight"), HEAD_DIM)?,
            post_attn_norm: self.vector_of(&format!("{p}.post_attention_layernorm.weight"), HIDDEN)?,
            gate_proj: self.matrix_blocks(&format!("{p}.mlp.gate_proj.weight"), INTERMEDIATE, HIDDEN)?,
            up_proj: self.matrix_blocks(&format!("{p}.mlp.up_proj.weight"), INTERMEDIATE, HIDDEN)?,
            down_proj: self.matrix_blocks(&format!("{p}.mlp.down_proj.weight"), HIDDEN, INTERMEDIATE)?,
        })
    }

    /// Every tensor of the model, shapes checked, as views of the mapping (nothing is copied).
    pub fn load(&self) -> Result<LoadedModel<'_>, String> {
        Ok(LoadedModel {
            embed_tokens: self.matrix_blocks("embed_tokens.weight", VOCAB, HIDDEN)?,
            layers: (0..LAYERS).map(|l| self.layer(l)).collect::<Result<Vec<_>, _>>()?,
            final_norm: self.vector_of("norm.weight", HIDDEN)?,
        })
    }
}
