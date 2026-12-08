#!/usr/bin/env bash
# Phase 6 gate (runs in the rust image, repo mounted at /src): zero allocations per embed(), nDCG@10 vs the BF16 baseline, latency.
#  1. alloc_gate: a counting allocator sees 0 allocations in steady-state embed() / embed_batch().
#  2. retrieval_gate: nDCG@10 of the Q8_0 engine on the SciFact subset within +-0.002 of BF16 (needs artifacts/retrieval/, made by
#     `./run_qwen3_container.sh retrieval-baseline`, oracle image).
#  3. latency_gate: p50 of 64 and 512 tokens vs 6 ms / 35 ms. Printed always; enforced only with QWEN3_LATENCY_ENFORCE=1 (reference machine: 8 cores).
# The benchmark (criterion, p50/p99, tokens/s): ./run_qwen3_container.sh bench. Exit code 0 = gate passed.
set -euo pipefail
cd "$(dirname "$0")/../.."
for f in qwen3-emb-0.6b-q8.bin retrieval/subset.json retrieval/baseline.bin; do
  [ -f "qwen3-emb/artifacts/$f" ] || { echo "missing artifacts/$f: run ./run_qwen3_container.sh quantize / retrieval-baseline" >&2; exit 1; }
done
cargo test --release -p qwen3-emb --test alloc_gate -- --ignored --nocapture
cargo test --release -p qwen3-emb --test retrieval_gate -- --ignored --nocapture
cargo test --release -p qwen3-emb --test latency_gate -- --ignored --nocapture
