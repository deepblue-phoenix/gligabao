"""Phase 1 gate: dequantize the Q8_0 file, run the full model in float32 with those weights and compare the final embedding of
every oracle case with the BF16 oracle. Pass: cosine >= 0.9995 on all cases. Writes artifacts/phase1_gate.json."""
import json
import sys

import numpy as np
import torch
from transformers import AutoConfig, AutoModel

from q3bin import ARTIFACTS, MODEL_DIR, ORACLE_BIN, Q8_BIN, load_array, read_container

THRESHOLD = 0.9995


def dequantize(mm, start, entry):
    if entry["dtype"] == "f32":
        return load_array(mm, start, entry, "<f4")
    raw = load_array(mm, start, entry, np.uint8, reshape=False).reshape(-1, 34)
    d = np.ascontiguousarray(raw[:, :2]).view("<f2")[:, 0].astype(np.float32)
    return (raw[:, 2:].view(np.int8).astype(np.float32) * d[:, None]).reshape(entry["shape"])


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    missing = [p for p in (ORACLE_BIN, Q8_BIN) if not p.exists()]
    if missing:
        sys.exit(f"missing {missing}: run ./run_qwen3_container.sh phase1 (fetch, oracle, quantize) first")
    _, qent, qmm, qstart = read_container(Q8_BIN, b"QW3EMBQ8")
    ometa, oent, omm, ostart = read_container(ORACLE_BIN, b"QW3ORACL")
    model = AutoModel.from_config(AutoConfig.from_pretrained(MODEL_DIR), torch_dtype=torch.float32).eval()
    params = dict(model.named_parameters())
    assert set(params) == set(qent), f"tensor names differ: {set(params) ^ set(qent)}"
    with torch.no_grad():
        for name, p in params.items():
            p.copy_(torch.from_numpy(np.array(dequantize(qmm, qstart, qent[name]))))
    results, embeddings = [], {}
    for i, case in enumerate(ometa["cases"]):
        ids = load_array(omm, ostart, oent[f"case{i}.token_ids"], "<u4").astype(np.int64)
        with torch.no_grad():
            h = model(input_ids=torch.tensor(ids)[None]).last_hidden_state[0, -1]
        emb = torch.nn.functional.normalize(h, dim=0).numpy()
        embeddings[case["name"]] = emb.tolist()
        ref = np.array(load_array(omm, ostart, oent[f"case{i}.final"], "<f4"))
        results.append({"case": case["name"], "tokens": int(len(ids)), "cosine_final": cosine(emb, ref)})
    ok = all(r["cosine_final"] >= THRESHOLD for r in results)
    out = {"threshold": THRESHOLD, "pass": ok, "cases": results}
    (ARTIFACTS / "phase1_gate.json").write_text(json.dumps(out, indent=2))
    # the final embeddings, the reference of the phase 4 gate (Rust W8A8 forward vs this float32 forward)
    (ARTIFACTS / "phase1_q8_final.json").write_text(json.dumps(embeddings))
    print(json.dumps(out, indent=2))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
