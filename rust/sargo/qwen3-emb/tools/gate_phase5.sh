#!/usr/bin/env bash
# Phase 5 gate (runs in the rust image, repo mounted at /src): SIMD kernels and parallelism.
#  1. proptest: every SIMD level of the CPU vs the scalar kernels (vec_dot_q8_0 max abs delta < 1e-5, quantizer bit-identical, ...).
#  2. simd_gate: end-to-end embeddings of every level vs the scalar engine / BF16 / Python Q8_0 (see the test's header for the criteria).
#  3. rss_gate: peak RSS at 16,384 tokens < 850 MB (slow: minutes to tens of minutes, attention is quadratic). QWEN3_GATE_SKIP_RSS=1 skips it.
# Exit code 0 = gate passed.
set -euo pipefail
cd "$(dirname "$0")/../.."
cargo test --release -p qwen3-emb-core
for f in qwen3-emb-0.6b-q8.bin oracle.bin phase1_q8_final.json; do
  [ -f "qwen3-emb/artifacts/$f" ] || { echo "missing artifacts/$f: run ./run_qwen3_container.sh phase1 (and gate 1)" >&2; exit 1; }
done
cargo test --release -p qwen3-emb --test simd_gate -- --ignored --nocapture
if [ -z "${QWEN3_GATE_SKIP_RSS:-}" ]; then
  cargo test --release -p qwen3-emb --test rss_gate -- --ignored --nocapture
fi
