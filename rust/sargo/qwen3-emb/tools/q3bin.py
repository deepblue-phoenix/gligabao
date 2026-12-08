"""Container format shared by `oracle.bin` and the quantized model (see docs/inference/qwen3_embedding_0.6B/format.md).

magic (8) | version u32 | json_len u32 | data_start u64 | JSON directory | zero padding | 64-aligned payloads (offsets relative to data_start).
"""
import json
import struct
from pathlib import Path

import numpy as np

ALIGN = 64
PREAMBLE = 24
DEFAULT_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
MODEL_REPO = "Qwen/Qwen3-Embedding-0.6B"
ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"
MODEL_DIR = ARTIFACTS / "Qwen3-Embedding-0.6B"
ORACLE_BIN = ARTIFACTS / "oracle.bin"
Q8_BIN = ARTIFACTS / "qwen3-emb-0.6b-q8.bin"


def align_up(n):
    return -(-n // ALIGN) * ALIGN


def write_container(path, magic, meta, tensors):
    """`tensors`: list of (name, np.ndarray). Dtypes: float32, int32, uint32."""
    names = {np.dtype("float32"): "f32", np.dtype("int32"): "i32", np.dtype("uint32"): "u32"}
    entries, offset = [], 0
    for name, arr in tensors:
        nbytes = arr.nbytes
        entries.append({"name": name, "dtype": names[arr.dtype], "shape": list(arr.shape), "offset": offset, "nbytes": nbytes})
        offset = align_up(offset + nbytes)
    js = json.dumps({**meta, "tensors": entries}).encode()
    data_start = align_up(PREAMBLE + len(js))
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:
        f.write(magic + struct.pack("<IIQ", 1, len(js), data_start) + js)
        f.write(b"\0" * (data_start - PREAMBLE - len(js)))
        for (name, arr), e in zip(tensors, entries):
            f.write(np.ascontiguousarray(arr).tobytes())
            f.write(b"\0" * (align_up(e["nbytes"]) - e["nbytes"]))
    tmp.replace(path)


def read_container(path, magic):
    """Returns (meta, {name: entry}, memmap of the whole file, data_start)."""
    with open(path, "rb") as f:
        head = f.read(PREAMBLE)
        assert head[:8] == magic, f"{path}: bad magic {head[:8]!r}, expected {magic!r}"
        version, json_len, data_start = struct.unpack("<IIQ", head[8:])
        assert version == 1, f"{path}: unsupported version {version}"
        meta = json.loads(f.read(json_len))
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    return meta, {e["name"]: e for e in meta["tensors"]}, mm, data_start


def load_array(mm, data_start, entry, dtype, reshape=True):
    start = data_start + entry["offset"]
    arr = np.frombuffer(mm, dtype=dtype, count=entry["nbytes"] // np.dtype(dtype).itemsize, offset=start)
    return arr.reshape(entry["shape"]) if reshape else arr
