# Qwen3-Embedding-0.6B in sargo: file formats

Two files share one container layout: `qwen3-emb-0.6b-q8.bin` (the quantized model, written by `qwen3-emb quantize`) and `oracle.bin` (golden data, written by `tools/oracle.py`). Little endian everywhere.

```
offset 0   magic        8 bytes   "QW3EMBQ8" (model) or "QW3ORACL" (oracle)
offset 8   version      u32       1
offset 12  json_len     u32       length of the JSON directory
offset 16  data_start   u64       absolute offset of the payload area (multiple of 64)
offset 24  JSON directory (json_len bytes), zero padding up to data_start
data_start payloads: tensor i starts at data_start + offset_i, every offset is a multiple of 64
```

The JSON directory has a `tensors` list of `{ "name", "dtype", "shape", "offset", "nbytes" }` (`offset` relative to `data_start`), plus metadata.

## Quantized model (`QW3EMBQ8`)

- `dtype` is `q8_0` for every 2D weight and `f32` for every 1D weight (RMSNorm and QK-Norm).
- `q8_0`: row-major `[rows, cols]`, each row is `cols / 32` blocks of 34 bytes: `d` (`f16` bits, little endian) then `qs` (32 `i8`). `d = max(|w|) / 127` of the block, `q = round(w / d)` (halves away from zero), `d` stored rounded to `f16`. An all-zero block has `d = 0`.
- 310 tensors, named like the Hugging Face checkpoint without the `model.` prefix: `embed_tokens.weight`, `norm.weight`, and for `l` in `0..28`: `layers.l.{input_layernorm,post_attention_layernorm}.weight`, `layers.l.self_attn.{q_proj,k_proj,v_proj,o_proj}.weight`, `layers.l.self_attn.{q_norm,k_norm}.weight`, `layers.l.mlp.{gate_proj,up_proj,down_proj}.weight`. Sorted by name. The quantizer checks the names and shapes and fails on any difference.
- Metadata: `format`, `version`, `block_size` (32), `config` (hidden, intermediate, layers, q_heads, kv_heads, head_dim, vocab).
- Size: about 633 MB of payload.

## Oracle (`QW3ORACL`)

Metadata: `model`, `revision` (the pinned Hugging Face commit), `dtype` (`bfloat16`), `cases` (`name`, `text`, `n_tokens`). Per case `i`, batch 1, no padding, float32 copies of the BF16 run:

| tensor | dtype, shape | content |
| --- | --- | --- |
| `case{i}.token_ids` | `u32 [T]` | ids including the final `<|endoftext|>` (151643) |
| `case{i}.embed_tokens` | `f32 [T,1024]` | embedding lookup |
| `case{i}.layer0_post_attn` | `f32 [T,1024]` | hidden state after the attention residual of layer 0 |
| `case{i}.layer0_post_mlp` | `f32 [T,1024]` | output of layer 0 |
| `case{i}.layer14_out` | `f32 [T,1024]` | output of layer 14 |
| `case{i}.layer27_pre_norm` | `f32 [T,1024]` | output of layer 27, before the final RMSNorm |
| `case{i}.final_norm_last` | `f32 [1024]` | final RMSNorm of the last token, before L2 |
| `case{i}.final` | `f32 [1024]` | L2-normalized embedding |

Token-only cases (phase 2, no model run): metadata `token_cases` (`name`, `text`, `n_tokens`) and per case `i` the tensor `tok{i}.token_ids` (`u32 [T]`, ids including the final `<|endoftext|>`), 23 strings (English, Serbian, Greek, CJK, Hindi/Thai/Arabic, emoji, whitespace, code, special tokens). `python3 oracle.py tokens` refreshes only these.

Cases: `query_with_instruct` (27 tokens), `document` (41), `multilingual` (71: Serbian Cyrillic, Greek, Japanese, emoji), `code_2048` (a generated Python file cut to exactly 2048 tokens).

## Regenerating

Everything runs in containers (`./run_qwen3_container.sh help`), artifacts go to `rust/sargo/qwen3-emb/artifacts/` (not committed): `fetch` (pinned model), `oracle`, `quantize`, `gate 1`, or all four with `phase1`; `oracle tokens` and `gate 2` (or `phase2`) for the tokenizer.
