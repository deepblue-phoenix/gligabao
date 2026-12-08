#!/usr/bin/env bash
# Phase 1 gate (runs in the oracle image, repo mounted at /src): Python Q8_0 dequantize-and-forward check against oracle.bin.
# Needs artifacts made by `./run_qwen3_container.sh phase1` (fetch, oracle, quantize). Exit code 0 = gate passed.
set -euo pipefail
cd "$(dirname "$0")"
exec python3 gate_phase1.py
