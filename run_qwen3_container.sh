#!/usr/bin/env bash
# Builds and runs the Qwen3-Embedding-0.6B toolchain in Docker (rust/sargo/docker/). Needs docker.
#
#   ./run_qwen3_container.sh build [rust|oracle|all]   build the images (default: all)
#   ./run_qwen3_container.sh test                      cargo test of qwen3-emb-core and qwen3-emb (rust image)
#   ./run_qwen3_container.sh fetch                     download the pinned model into rust/sargo/qwen3-emb/artifacts/ (oracle image)
#   ./run_qwen3_container.sh oracle [tokens]           write artifacts/oracle.bin with the Hugging Face model (oracle image); `tokens`: only add/refresh the token-only cases of an existing oracle.bin
#   ./run_qwen3_container.sh quantize                  write artifacts/qwen3-emb-0.6b-q8.bin with the Rust quantizer (rust image)
#   ./run_qwen3_container.sh gate <phase>              the phase gate script (phase 1: oracle image, phases 2 to 6: rust image), e.g. gate 1
#   ./run_qwen3_container.sh retrieval-baseline        phase 6: SciFact subset + Hugging Face BF16 baseline embeddings into artifacts/retrieval/ (oracle image)
#   ./run_qwen3_container.sh bench                     phase 6: criterion benchmark (p50/p99, tokens/s), env QWEN3_BENCH_TOKENS / QWEN3_BENCH_BATCHES (rust image)
#   ./run_qwen3_container.sh phase1                    fetch, oracle, quantize, gate 1, in this order
#   ./run_qwen3_container.sh phase2                    oracle tokens, gate 2 (needs the artifacts of phase1)
#   ./run_qwen3_container.sh shell [rust|oracle]       interactive shell in the image, repo mounted at /src
#
# The repo is mounted at /src; the Hugging Face cache is the volume qwen3-hf-cache (/hf-cache) and the cargo output
# the volume qwen3-cargo-target, so model weights and build outputs stay out of the repo and out of the images.
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"
DOCKER_DIR="rust/sargo/docker"
RUST_IMAGE="qwen3-emb-rust:dev"
ORACLE_IMAGE="qwen3-emb-oracle:dev"

usage() {
  sed -n '2,/^set /p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
}

build_image() {
  local which="$1" image="$2"
  docker build -f "$DOCKER_DIR/Dockerfile.qwen3-$which" -t "$image" .
}

build_images() {
  case "$1" in
    rust) build_image rust "$RUST_IMAGE" ;;
    oracle) build_image oracle "$ORACLE_IMAGE" ;;
    all) build_image rust "$RUST_IMAGE"; build_image oracle "$ORACLE_IMAGE" ;;
    *) echo "unknown image: $1" >&2; exit 2 ;;
  esac
}

run_in() {
  local image="$1"; shift
  docker run --rm \
    --user "$(id -u):$(id -g)" \
    -v "$ROOT:/src" \
    -v qwen3-hf-cache:/hf-cache \
    -v qwen3-cargo-target:/cargo-target \
    -v qwen3-cargo-home:/cargo-home \
    -w /src \
    "$image" "$@"
}

TOOLS="/src/rust/sargo/qwen3-emb/tools"
ART="/src/rust/sargo/qwen3-emb/artifacts"

cmd_fetch() { build_images oracle; run_in "$ORACLE_IMAGE" bash -c "cd $TOOLS && python3 fetch_model.py"; }
cmd_oracle() { build_images oracle; run_in "$ORACLE_IMAGE" bash -c "cd $TOOLS && python3 oracle.py $*"; }
cmd_quantize() {
  build_images rust
  run_in "$RUST_IMAGE" bash -c "cd /src/rust/sargo && cargo run --release -p qwen3-emb -- quantize $ART/Qwen3-Embedding-0.6B/model.safetensors $ART/qwen3-emb-0.6b-q8.bin"
}
cmd_retrieval_baseline() { build_images oracle; run_in "$ORACLE_IMAGE" bash -c "cd $TOOLS && python3 retrieval_baseline.py"; }
cmd_bench() {
  build_images rust
  run_in "$RUST_IMAGE" bash -c "cd /src/rust/sargo && cargo bench -p qwen3-emb"
}
cmd_gate() {
  local phase="${1:?usage: gate <phase>}"
  local script="rust/sargo/qwen3-emb/tools/gate_phase${phase}.sh"
  [ -f "$script" ] || { echo "no gate script for phase $phase ($script)" >&2; exit 2; }
  case "$phase" in
    2|3|4|5|6) build_images rust; run_in "$RUST_IMAGE" bash "/src/$script" ;;
    *) build_images oracle; run_in "$ORACLE_IMAGE" bash "/src/$script" ;;
  esac
}

cmd="${1:-}"; shift || true
case "$cmd" in
  build) build_images "${1:-all}" ;;
  test)
    build_images rust
    run_in "$RUST_IMAGE" bash -c 'cd /src/rust/sargo && cargo test -p qwen3-emb-core -p qwen3-emb' ;;
  fetch) cmd_fetch ;;
  oracle) cmd_oracle "$@" ;;
  quantize) cmd_quantize ;;
  retrieval-baseline) cmd_retrieval_baseline ;;
  bench) cmd_bench ;;
  gate) cmd_gate "$@" ;;
  phase2) cmd_oracle tokens; cmd_gate 2 ;;
  phase1) cmd_fetch; cmd_oracle; cmd_quantize; cmd_gate 1 ;;
  shell)
    which="${1:-rust}"
    case "$which" in
      rust) build_images rust; image="$RUST_IMAGE" ;;
      oracle) build_images oracle; image="$ORACLE_IMAGE" ;;
      *) echo "unknown image: $which" >&2; exit 2 ;;
    esac
    docker run --rm -it --user "$(id -u):$(id -g)" -v "$ROOT:/src" -v qwen3-hf-cache:/hf-cache -v qwen3-cargo-target:/cargo-target -v qwen3-cargo-home:/cargo-home -w /src "$image" bash ;;
  -h|--help|help|"") usage ;;
  *) echo "unknown command: $cmd" >&2; usage >&2; exit 2 ;;
esac
