//! Reader of the container files `oracle.bin` and `qwen3-emb-0.6b-q8.bin` (layout in `docs/inference/qwen3_embedding_0.6B/format.md`).

use serde_json::Value;

const PREAMBLE: usize = 24;

/// A parsed container over its bytes.
pub struct Container<'a> {
    pub meta: Value,
    bytes: &'a [u8],
    data_start: usize,
}

fn le<const N: usize>(bytes: &[u8], at: usize) -> Result<[u8; N], String> {
    bytes.get(at..at + N).and_then(|s| s.try_into().ok()).ok_or_else(|| "container: truncated header".to_string())
}

impl<'a> Container<'a> {
    /// Parses the header and the JSON directory; `magic` is `QW3ORACL` or `QW3EMBQ8`.
    pub fn parse(bytes: &'a [u8], magic: &[u8; 8]) -> Result<Container<'a>, String> {
        if bytes.get(..8) != Some(magic) {
            return Err(format!("container: bad magic, expected {:?}", String::from_utf8_lossy(magic)));
        }
        let version = u32::from_le_bytes(le(bytes, 8)?);
        let json_len = u32::from_le_bytes(le(bytes, 12)?) as usize;
        let data_start = u64::from_le_bytes(le(bytes, 16)?) as usize;
        if version != 1 {
            return Err(format!("container: unsupported version {version}"));
        }
        let json = bytes.get(PREAMBLE..PREAMBLE + json_len).ok_or("container: truncated directory")?;
        let meta = serde_json::from_slice(json).map_err(|e| format!("container directory: {e}"))?;
        Ok(Container { meta, bytes, data_start })
    }

    /// The payload bytes of the tensor `name`.
    pub fn tensor_bytes(&self, name: &str) -> Result<&'a [u8], String> {
        let entry = self.meta["tensors"]
            .as_array()
            .and_then(|ts| ts.iter().find(|t| t["name"] == name))
            .ok_or_else(|| format!("container: no tensor {name}"))?;
        let (offset, nbytes) = (entry["offset"].as_u64().unwrap_or(0) as usize, entry["nbytes"].as_u64().unwrap_or(0) as usize);
        let start = self.data_start + offset;
        self.bytes.get(start..start + nbytes).ok_or_else(|| format!("container: tensor {name} is out of the file"))
    }

    /// A `u32` tensor.
    pub fn tensor_u32(&self, name: &str) -> Result<Vec<u32>, String> {
        Ok(self.tensor_bytes(name)?.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().expect("4 bytes"))).collect())
    }
}
