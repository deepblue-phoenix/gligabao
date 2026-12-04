#!/usr/bin/env bash
# Runs all the sargo (Rust) tests: the sargo package (unit tests + tests/ integration tests, incl. the GCNII* end to end test)
# and the graph-core workspace member. Extra arguments go to `cargo test` (e.g. ./run_tests_sargo.sh --release).
set -euo pipefail
cd "$(dirname "$0")/rust/sargo"
cargo test --workspace "$@"
