"""Reference oracle: runs the official Qwen3-Embedding-0.6B (Hugging Face transformers, BF16) on 4 canonical inputs and
dumps token ids, intermediate hidden states and the final embeddings to artifacts/oracle.bin.

Per case i (all float32 values of the BF16 run, batch 1, no padding):
  case{i}.token_ids [T] u32          ids including the final <|endoftext|>
  case{i}.embed_tokens [T,1024]      output of the embedding lookup
  case{i}.layer0_post_attn [T,1024]  hidden state after the attention residual of layer 0 (input of post_attention_layernorm)
  case{i}.layer0_post_mlp [T,1024]   output of layer 0
  case{i}.layer14_out [T,1024]       output of layer 14
  case{i}.layer27_pre_norm [T,1024]  output of layer 27, before the final RMSNorm
  case{i}.final_norm_last [1024]     final RMSNorm of the last token (before L2)
  case{i}.final [1024]               L2-normalized embedding (what the model returns)
"""
import sys

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from q3bin import DEFAULT_REVISION, MODEL_DIR, ORACLE_BIN, write_container

EOS_ID = 151643
TASK = "Given a web search query, retrieve relevant passages that answer the query"
CODE_TOKENS = 2048


def code_text():
    """A deterministic source file, much longer than 2048 tokens (cut to exactly 2048 tokens by `fit_tokens`)."""
    fn = (
        "def process_batch_{i}(items, limit={i}):\n"
        "    \"\"\"Filter and aggregate the items of batch {i}.\"\"\"\n"
        "    result = {{}}\n"
        "    for index, item in enumerate(items):\n"
        "        if item.get('score', 0) > limit and not item.get('skip'):\n"
        "            result[item['id']] = (index * {i} + 1) / max(len(items), 1)\n"
        "    return sorted(result.items(), key=lambda kv: (-kv[1], kv[0]))\n\n\n"
    )
    return "import json\nimport math\n\n\n" + "".join(fn.format(i=i) for i in range(1, 120))


def fit_tokens(tok, text, n_tokens):
    """The longest prefix of `text` whose tokenization (plus EOS) has exactly `n_tokens` ids."""
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    assert len(enc["input_ids"]) >= n_tokens, "text too short"
    for k in range(n_tokens - 1, n_tokens - 8, -1):
        prefix = text[: enc["offset_mapping"][k - 1][1]]
        if len(tok(prefix, add_special_tokens=False)["input_ids"]) == n_tokens - 1:
            return prefix
    raise AssertionError("cannot fit the text to the token count")


def cases(tok):
    return [
        ("query_with_instruct", f"Instruct: {TASK}\nQuery: What is the capital of France?"),
        ("document", "Paris is the capital and most populous city of France. Situated on the Seine River, in the north of the country, it is at the heart of the Île-de-France region."),
        ("multilingual", "Београд је главни град Србије. Η Αθήνα είναι η πρωτεύουσα της Ελλάδας. 東京は日本の首都です。 Hello 🌍, world! 🚀"),
        ("code_2048", fit_tokens(tok, code_text(), CODE_TOKENS)),
    ]


def token_ids(tok, text):
    ids = tok(text, add_special_tokens=False)["input_ids"] + [EOS_ID]
    default = tok(text)["input_ids"]
    assert default == ids or default[-1] != EOS_ID, "the tokenizer default and the explicit EOS differ"
    return ids


def run_case(model, ids):
    layers = model.layers
    cap = {}

    def pre(name):
        return lambda mod, args, kwargs=None: cap.__setitem__(name, (args[0] if args else kwargs["hidden_states"])[0].float().numpy())

    def post(name):
        return lambda mod, args, out: cap.__setitem__(name, (out[0] if isinstance(out, tuple) else out)[0].float().numpy())

    hooks = [
        model.embed_tokens.register_forward_hook(post("embed_tokens")),
        layers[0].post_attention_layernorm.register_forward_pre_hook(pre("layer0_post_attn")),
        layers[0].register_forward_hook(post("layer0_post_mlp")),
        layers[14].register_forward_hook(post("layer14_out")),
        layers[27].register_forward_hook(post("layer27_pre_norm")),
    ]
    with torch.no_grad():
        out = model(input_ids=torch.tensor([ids]))
    [h.remove() for h in hooks]
    last = out.last_hidden_state[0, -1].float()
    cap["final_norm_last"] = last.numpy()
    cap["final"] = torch.nn.functional.normalize(last, p=2, dim=0).numpy()
    return cap


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModel.from_pretrained(MODEL_DIR, torch_dtype=torch.bfloat16).eval()
    tensors, meta_cases = [], []
    for i, (name, text) in enumerate(cases(tok)):
        ids = token_ids(tok, text)
        print(f"case{i} {name}: {len(ids)} tokens", file=sys.stderr)
        cap = run_case(model, ids)
        tensors.append((f"case{i}.token_ids", np.array(ids, dtype=np.uint32)))
        tensors += [(f"case{i}.{k}", np.ascontiguousarray(v, dtype=np.float32)) for k, v in cap.items()]
        meta_cases.append({"name": name, "text": text, "n_tokens": len(ids)})
    meta = {"format": "qwen3-emb-oracle", "model": "Qwen/Qwen3-Embedding-0.6B", "revision": DEFAULT_REVISION, "dtype": "bfloat16", "cases": meta_cases}
    write_container(ORACLE_BIN, b"QW3ORACL", meta, tensors)
    print(f"wrote {ORACLE_BIN}")


if __name__ == "__main__":
    main()
