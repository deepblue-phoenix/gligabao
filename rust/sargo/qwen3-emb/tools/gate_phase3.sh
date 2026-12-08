#!/usr/bin/env bash
# Phase 3 gate (runs in the rust image, repo mounted at /src): scalar Q8_0 matmul vs the F32 reference on synthetic
# [64,1024] x [3072,1024] matrices (max relative error < 1.5%, row cosine > 0.9998). With the artifacts present it also
# checks the mmap loader against oracle.bin. Exit code 0 = gate passed.
set -euo pipefail
cd "$(dirname "$0")/../.."
cargo test --release -p qwen3-emb-core
cargo test --release -p qwen3-emb --test kernels_gate -- --nocapture
if [ -f qwen3-emb/artifacts/qwen3-emb-0.6b-q8.bin ] && [ -f qwen3-emb/artifacts/oracle.bin ]; then
  cargo test --release -p qwen3-emb --test kernels_gate -- --ignored --nocapture
fi
