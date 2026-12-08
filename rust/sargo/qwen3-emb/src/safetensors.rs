//! Minimal reader of a `.safetensors` file: the JSON header, then one tensor at a time (seek + read), so the 1.2 GB file is never held whole.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use qwen3_emb_core::q8::f16_bits_to_f32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F16,
    Bf16,
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    /// Absolute byte range in the file.
    pub start: u64,
    pub end: u64,
}

#[derive(Debug)]
pub struct Header {
    pub tensors: BTreeMap<String, TensorInfo>,
}

fn parse_dtype(name: &str) -> Result<Dtype, String> {
    match name {
        "F32" => Ok(Dtype::F32),
        "F16" => Ok(Dtype::F16),
        "BF16" => Ok(Dtype::Bf16),
        other => Err(format!("unsupported safetensors dtype {other}")),
    }
}

fn parse_tensor(name: &str, v: &serde_json::Value, data_start: u64) -> Result<TensorInfo, String> {
    let field = |k: &str| v.get(k).ok_or_else(|| format!("tensor {name}: missing {k}"));
    let dtype = parse_dtype(field("dtype")?.as_str().ok_or_else(|| format!("tensor {name}: dtype is not a string"))?)?;
    let shape = field("shape")?
        .as_array()
        .ok_or_else(|| format!("tensor {name}: shape is not an array"))?
        .iter()
        .map(|d| d.as_u64().map(|d| d as usize).ok_or_else(|| format!("tensor {name}: bad shape")))
        .collect::<Result<Vec<_>, _>>()?;
    let offsets = field("data_offsets")?
        .as_array()
        .ok_or_else(|| format!("tensor {name}: data_offsets is not an array"))?
        .iter()
        .map(|o| o.as_u64().ok_or_else(|| format!("tensor {name}: bad data_offsets")))
        .collect::<Result<Vec<_>, _>>()?;
    match offsets[..] {
        [a, b] => Ok(TensorInfo { dtype, shape, start: data_start + a, end: data_start + b }),
        _ => Err(format!("tensor {name}: data_offsets must have 2 entries")),
    }
}

/// Reads the header of the file.
pub fn read_header(file: &mut File) -> Result<Header, String> {
    let io = |e: std::io::Error| format!("safetensors header: {e}");
    let mut len = [0u8; 8];
    file.seek(SeekFrom::Start(0)).map_err(io)?;
    file.read_exact(&mut len).map_err(io)?;
    let json_len = u64::from_le_bytes(len);
    if json_len > 100 << 20 {
        return Err(format!("safetensors header of {json_len} bytes is not plausible"));
    }
    let mut json = vec![0u8; json_len as usize];
    file.read_exact(&mut json).map_err(io)?;
    let value: serde_json::Value = serde_json::from_slice(&json).map_err(|e| format!("safetensors header json: {e}"))?;
    let map = value.as_object().ok_or("safetensors header is not an object")?;
    let tensors = map
        .iter()
        .filter(|(k, _)| k.as_str() != "__metadata__")
        .map(|(k, v)| parse_tensor(k, v, 8 + json_len).map(|t| (k.clone(), t)))
        .collect::<Result<BTreeMap<_, _>, _>>()?;
    Ok(Header { tensors })
}

/// Reads one tensor and converts it to `f32` (row-major).
pub fn read_f32(file: &mut File, name: &str, info: &TensorInfo) -> Result<Vec<f32>, String> {
    let elems: usize = info.shape.iter().product();
    let width = match info.dtype {
        Dtype::F32 => 4,
        Dtype::F16 | Dtype::Bf16 => 2,
    };
    if (info.end - info.start) as usize != elems * width {
        return Err(format!("tensor {name}: {} bytes do not match shape {:?}", info.end - info.start, info.shape));
    }
    let mut bytes = vec![0u8; elems * width];
    file.seek(SeekFrom::Start(info.start)).map_err(|e| format!("tensor {name}: {e}"))?;
    file.read_exact(&mut bytes).map_err(|e| format!("tensor {name}: {e}"))?;
    Ok(match info.dtype {
        Dtype::F32 => bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        Dtype::F16 => bytes.chunks_exact(2).map(|c| f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
        Dtype::Bf16 => bytes.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
    })
}

pub fn open(path: &Path) -> Result<File, String> {
    File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_file(path: &Path, header: &str, data: &[u8]) {
        let mut f = File::create(path).unwrap();
        f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        f.write_all(header.as_bytes()).unwrap();
        f.write_all(data).unwrap();
    }

    #[test]
    fn reads_bf16_and_f32() {
        let path = std::env::temp_dir().join("qwen3_emb_test.safetensors");
        let header = r#"{"__metadata__":{"format":"pt"},"a":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]},"b":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}"#;
        let data = [0x80, 0x3f, 0x00, 0xc0, 0x00, 0x00, 0x00, 0x40];
        write_file(&path, header, &data);
        let mut f = open(&path).unwrap();
        let h = read_header(&mut f).unwrap();
        assert_eq!(read_f32(&mut f, "a", &h.tensors["a"]).unwrap(), vec![1.0, -2.0]);
        assert_eq!(read_f32(&mut f, "b", &h.tensors["b"]).unwrap(), vec![2.0]);
    }

    #[test]
    fn rejects_size_mismatch() {
        let path = std::env::temp_dir().join("qwen3_emb_test_bad.safetensors");
        write_file(&path, r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#, &[0; 4]);
        let mut f = open(&path).unwrap();
        let h = read_header(&mut f).unwrap();
        assert!(read_f32(&mut f, "a", &h.tensors["a"]).is_err());
    }
}
