#!/usr/bin/env bash
# Phase 2 gate (runs in the rust image, repo mounted at /src): the Rust tokenizer must match the token ids of oracle.bin
# bit-exact on every case. Needs `./run_qwen3_container.sh oracle` (or `oracle tokens`) first. Exit code 0 = gate passed.
set -euo pipefail
cd "$(dirname "$0")/../.."
exec cargo test --release -p qwen3-emb --test tokenizer_gate -- --ignored --nocapture
