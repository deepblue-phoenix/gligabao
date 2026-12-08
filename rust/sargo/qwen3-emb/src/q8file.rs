//! The offline quantizer: `model.safetensors` (BF16) to the flat `qwen3-emb-0.6b-q8.bin`.
//!
//! File layout (little endian), see `docs/inference/qwen3_embedding_0.6B/format.md`:
//! `magic "QW3EMBQ8"` (8) | `version u32` | `json_len u32` | `data_start u64` | JSON directory | zero padding to `data_start` | payloads.
//! Every payload starts at `data_start + offset`, both multiples of 64. 2D weights are `Q8_0` blocks (34 bytes: `f16` scale, 32 `i8`),
//! rows one after the other (`cols / 32` blocks per row); 1D weights (RMSNorm, QK-Norm) are `F32`.

use std::fs::File;
use std::io::Write;
use std::path::Path;

use qwen3_emb_core::q8::{quantize_block, BlockQ8_0, BLOCK_BYTES};
use qwen3_emb_core::{HEAD_DIM, HIDDEN, INTERMEDIATE, KV_HEADS, LAYERS, Q8_BLOCK, Q_HEADS, VOCAB};

use crate::safetensors::{open, read_f32, read_header, TensorInfo};

pub const MAGIC: &[u8; 8] = b"QW3EMBQ8";
pub const VERSION: u32 = 1;
pub const ALIGN: u64 = 64;
pub const PREAMBLE_BYTES: u64 = 24;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OutDtype {
    Q8_0,
    F32,
}

#[derive(Debug, Clone)]
pub struct Entry {
    pub name: String,
    pub dtype: OutDtype,
    pub shape: Vec<usize>,
    /// Relative to `data_start`.
    pub offset: u64,
    pub nbytes: u64,
}

fn align_up(n: u64) -> u64 {
    n.div_ceil(ALIGN) * ALIGN
}

/// The tensors the model must have, with their shapes.
pub fn expected_tensors() -> Vec<(String, Vec<usize>)> {
    let layer = |l: usize| {
        let p = format!("layers.{l}");
        vec![
            (format!("{p}.input_layernorm.weight"), vec![HIDDEN]),
            (format!("{p}.post_attention_layernorm.weight"), vec![HIDDEN]),
            (format!("{p}.self_attn.q_proj.weight"), vec![Q_HEADS * HEAD_DIM, HIDDEN]),
            (format!("{p}.self_attn.k_proj.weight"), vec![KV_HEADS * HEAD_DIM, HIDDEN]),
            (format!("{p}.self_attn.v_proj.weight"), vec![KV_HEADS * HEAD_DIM, HIDDEN]),
            (format!("{p}.self_attn.o_proj.weight"), vec![HIDDEN, Q_HEADS * HEAD_DIM]),
            (format!("{p}.self_attn.q_norm.weight"), vec![HEAD_DIM]),
            (format!("{p}.self_attn.k_norm.weight"), vec![HEAD_DIM]),
            (format!("{p}.mlp.gate_proj.weight"), vec![INTERMEDIATE, HIDDEN]),
            (format!("{p}.mlp.up_proj.weight"), vec![INTERMEDIATE, HIDDEN]),
            (format!("{p}.mlp.down_proj.weight"), vec![HIDDEN, INTERMEDIATE]),
        ]
    };
    let mut all = vec![("embed_tokens.weight".to_string(), vec![VOCAB, HIDDEN]), ("norm.weight".to_string(), vec![HIDDEN])];
    all.extend((0..LAYERS).flat_map(layer));
    all.sort();
    all
}

/// Name inside the file: the official checkpoint may prefix every tensor with `model.`.
fn canonical_name(name: &str) -> &str {
    name.strip_prefix("model.").unwrap_or(name)
}

/// Quantizes one row-major `[rows, cols]` matrix into `Q8_0` blocks (bytes).
pub fn quantize_matrix(values: &[f32], cols: usize) -> Result<Vec<u8>, String> {
    if cols % Q8_BLOCK != 0 || values.len() % cols != 0 {
        return Err(format!("{} values with {cols} columns are not whole Q8_0 rows", values.len()));
    }
    Ok(values
        .chunks_exact(Q8_BLOCK)
        .flat_map(|c| {
            let block: BlockQ8_0 = quantize_block(c.try_into().expect("chunk of 32"));
            let (d, qs) = (block.d, block.qs);
            d.to_le_bytes().into_iter().chain(qs.iter().map(|q| *q as u8)).collect::<Vec<u8>>()
        })
        .collect())
}

fn out_dtype(shape: &[usize]) -> OutDtype {
    if shape.len() == 2 { OutDtype::Q8_0 } else { OutDtype::F32 }
}

fn payload_bytes(dtype: &OutDtype, shape: &[usize]) -> u64 {
    let elems: usize = shape.iter().product();
    match dtype {
        OutDtype::Q8_0 => (elems / Q8_BLOCK * BLOCK_BYTES) as u64,
        OutDtype::F32 => (elems * 4) as u64,
    }
}

/// The directory of the output file for the given `(name, shape)` list (offsets 64-aligned, in list order).
pub fn plan(tensors: &[(String, Vec<usize>)]) -> Vec<Entry> {
    tensors
        .iter()
        .fold((Vec::new(), 0u64), |(mut entries, next), (name, shape)| {
            let dtype = out_dtype(shape);
            let nbytes = payload_bytes(&dtype, shape);
            entries.push(Entry { name: name.clone(), dtype, shape: shape.clone(), offset: next, nbytes });
            (entries, align_up(next + nbytes))
        })
        .0
}

fn directory_json(entries: &[Entry]) -> String {
    let tensors: Vec<serde_json::Value> = entries
        .iter()
        .map(|e| {
            serde_json::json!({
                "name": e.name,
                "dtype": match e.dtype { OutDtype::Q8_0 => "q8_0", OutDtype::F32 => "f32" },
                "shape": e.shape,
                "offset": e.offset,
                "nbytes": e.nbytes,
            })
        })
        .collect();
    serde_json::json!({
        "format": "qwen3-emb-q8",
        "version": VERSION,
        "block_size": Q8_BLOCK,
        "config": {
            "hidden": HIDDEN,
            "intermediate": INTERMEDIATE,
            "layers": LAYERS,
            "q_heads": Q_HEADS,
            "kv_heads": KV_HEADS,
            "head_dim": HEAD_DIM,
            "vocab": VOCAB,
        },
        "tensors": tensors,
    })
    .to_string()
}

fn check_tensors(found: &[(String, &TensorInfo)]) -> Result<(), String> {
    let expected = expected_tensors();
    let missing: Vec<&String> = expected.iter().map(|(n, _)| n).filter(|n| !found.iter().any(|(f, _)| f == *n)).collect();
    let unknown: Vec<&String> = found.iter().map(|(n, _)| n).filter(|n| !expected.iter().any(|(e, _)| e == *n)).collect();
    if !missing.is_empty() || !unknown.is_empty() {
        return Err(format!("tensor set differs from Qwen3-Embedding-0.6B: missing {missing:?}, unexpected {unknown:?}"));
    }
    expected.iter().try_for_each(|(name, shape)| {
        let (_, info) = found.iter().find(|(f, _)| f == name).expect("checked above");
        if &info.shape == shape {
            Ok(())
        } else {
            Err(format!("tensor {name} has shape {:?}, expected {shape:?}", info.shape))
        }
    })
}

/// Quantizes `input` (a `model.safetensors`) into `output`. Returns the directory that was written.
pub fn quantize_file(input: &Path, output: &Path) -> Result<Vec<Entry>, String> {
    let mut src = open(input)?;
    let header = read_header(&mut src)?;
    let found: Vec<(String, &TensorInfo)> = header.tensors.iter().map(|(n, t)| (canonical_name(n).to_string(), t)).collect();
    check_tensors(&found)?;
    let entries = plan(&expected_tensors());
    let json = directory_json(&entries);
    let data_start = align_up(PREAMBLE_BYTES + json.len() as u64);

    let tmp = output.with_extension("bin.tmp");
    let mut out = File::create(&tmp).map_err(|e| format!("cannot create {}: {e}", tmp.display()))?;
    let io = |e: std::io::Error| format!("write {}: {e}", tmp.display());
    out.write_all(MAGIC).map_err(io)?;
    out.write_all(&VERSION.to_le_bytes()).map_err(io)?;
    out.write_all(&(json.len() as u32).to_le_bytes()).map_err(io)?;
    out.write_all(&data_start.to_le_bytes()).map_err(io)?;
    out.write_all(json.as_bytes()).map_err(io)?;
    out.write_all(&vec![0u8; (data_start - PREAMBLE_BYTES) as usize - json.len()]).map_err(io)?;

    entries.iter().try_for_each(|e| {
        let (_, info) = found.iter().find(|(n, _)| *n == e.name).expect("checked above");
        let raw_name = header.tensors.iter().find(|(n, _)| canonical_name(n) == e.name).map(|(n, _)| n.as_str()).expect("checked above");
        let values = read_f32(&mut src, raw_name, info)?;
        let bytes = match e.dtype {
            OutDtype::Q8_0 => quantize_matrix(&values, e.shape[1])?,
            OutDtype::F32 => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        };
        if bytes.len() as u64 != e.nbytes {
            return Err(format!("tensor {}: wrote {} bytes, planned {}", e.name, bytes.len(), e.nbytes));
        }
        out.write_all(&bytes).map_err(io)?;
        out.write_all(&vec![0u8; (align_up(e.nbytes) - e.nbytes) as usize]).map_err(io)?;
        eprintln!("{:<50} {:?} {}", e.name, e.shape, if e.dtype == OutDtype::Q8_0 { "q8_0" } else { "f32" });
        Ok(())
    })?;
    out.flush().map_err(io)?;
    drop(out);
    std::fs::rename(&tmp, output).map_err(|e| format!("rename to {}: {e}", output.display()))?;
    Ok(entries)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expected_set_has_310_tensors() {
        assert_eq!(expected_tensors().len(), 2 + 28 * 11);
    }

    #[test]
    fn plan_offsets_are_aligned_and_disjoint() {
        let entries = plan(&expected_tensors());
        assert!(entries.iter().all(|e| e.offset % ALIGN == 0));
        assert!(entries.windows(2).all(|w| w[0].offset + w[0].nbytes <= w[1].offset));
        let total: u64 = entries.iter().map(|e| e.nbytes).sum();
        assert!(total > 600_000_000 && total < 700_000_000, "total {total}");
    }

    #[test]
    fn matrix_quantization_layout() {
        let values: Vec<f32> = (0..64).map(|i| i as f32 - 31.0).collect();
        let bytes = quantize_matrix(&values, 32).unwrap();
        assert_eq!(bytes.len(), 2 * BLOCK_BYTES);
        let d = qwen3_emb_core::q8::f16_bits_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]));
        assert!((d - 31.0 / 127.0).abs() < 1e-3);
        assert_eq!(bytes[2] as i8, -127);
        assert!(quantize_matrix(&values, 48).is_err());
    }
}
