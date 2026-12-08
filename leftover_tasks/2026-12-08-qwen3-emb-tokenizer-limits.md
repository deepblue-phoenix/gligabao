# qwen3-emb tokenizer: NFC normalization and other known differences

**Date** 2026-12-08, **Version** 0.274.0, **Status** open

## Context

Phase 2 of `docs/inference/qwen3_embedding_0.6B/` (`qwen3-emb-core/src/tokenizer.rs`, `qwen3-emb/src/tokenizer.rs`) matches the Hugging Face tokenizer bit-exact on the 27 gate cases. Knowingly left out:

## Remaining work

- [ ] The `NFC` normalizer of `tokenizer.json` is not applied: text that is not already NFC (e.g. `e` + U+0301) tokenizes differently. Needs composition tables in the `no_std` core (or `unicode-normalization` in the `std` crate, not available offline at the moment).
- [ ] The contraction alternatives are ASCII case-insensitive; the regex `(?i:'s)` also matches the long s `ſ` (U+017F), and Kelvin sign for `k` is not relevant here.
- [ ] The `\p{L}` / `\p{N}` tables are generated from Python's Unicode 15.1 (`tools/gen_unicode_tables.py`); characters assigned in later Unicode versions can differ from the reference tokenizer.
- [ ] The BPE merge loop is quadratic in the length of one pre-token (a 100k-letter word is slow); the reference uses a priority queue.

## How to pick it up

`./run_qwen3_container.sh gate 2` after adding the case (with its text) to `token_cases()` in `qwen3-emb/tools/oracle.py` and `oracle tokens`.
