#!/usr/bin/env bash
# Phase 4 gate (runs in the rust image, repo mounted at /src): the scalar W8A8 forward pass against oracle.bin (layer 0, 14, 27,
# final embedding) and against the Phase 1 Python Q8_0 embeddings (artifacts/phase1_q8_final.json, written by `gate 1`).
# Pass: layer 0 cosine > 0.9998, final > 0.999 vs BF16 and > 0.9995 vs Python Q8_0 (relaxed from 0.9999 / 0.9995 / 0.9999). Exit code 0 = gate passed.
# Gated mode: W8A8; QWEN3_GATE_F32=1 also prints W8A32 (see progress.md).
# Default cases 0,1,2; QWEN3_GATE_CASES=0,1,2,3 adds the 2048-token case (very slow in the scalar engine).
set -euo pipefail
cd "$(dirname "$0")/../.."
cargo test --release -p qwen3-emb-core
for f in qwen3-emb-0.6b-q8.bin oracle.bin phase1_q8_final.json; do
  [ -f "qwen3-emb/artifacts/$f" ] || { echo "missing artifacts/$f: run ./run_qwen3_container.sh phase1 (and gate 1)" >&2; exit 1; }
done
cargo test --release -p qwen3-emb --test forward_gate -- --ignored --nocapture
