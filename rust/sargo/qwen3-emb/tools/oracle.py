"""Reference oracle: runs the official Qwen3-Embedding-0.6B (Hugging Face transformers, BF16) on 4 canonical inputs and
dumps token ids, intermediate hidden states and the final embeddings to artifacts/oracle.bin.

Token-only cases (phase 2, tokenizer gate): `tok{i}.token_ids [T] u32` for each entry of `token_cases` in the metadata (no model run).

Run `python3 oracle.py tokens` to add or refresh only the token-only cases of an existing oracle.bin (no model run).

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
import unicodedata

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from q3bin import DEFAULT_REVISION, MODEL_DIR, ORACLE_BIN, load_array, read_container, write_container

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


def token_cases():
    """Strings for the tokenizer gate only (English, Serbian Cyrillic/Latin, Greek, CJK, Hindi/Thai/Arabic, emoji, whitespace, code, special tokens).
    All are NFC (the Rust tokenizer does not normalize)."""
    return [
        ("english", "The quick brown fox jumps over the lazy dog. It's 5 o'clock; we'll see what they've done, I'm sure."),
        ("contractions", "DON'T you'LL I'M we'Ve She'S it'd 'tis rock'n'roll 'sup"),
        ("numbers", "Pi is 3.14159, the year 2024, 1,000,000 items, ٣٤٥ and ½ and ²³ and 1e-9."),
        ("serbian_cyrillic", "Српски језик је званични језик у Србији. Љубав, њива, ђак, џеп, Ћирило и Методије."),
        ("serbian_latin", "Srpski jezik: šuma, čaša, ćup, žaba, đak, Đorđe, dž, lj, nj."),
        ("greek", "Η ελληνική γλώσσα μιλιέται εδώ και πάνω από 3000 χρόνια. Αθήνα, Θεσσαλονίκη, ΣΑΣ."),
        ("chinese", "我爱北京天安门，天安门上太阳升。今天天气很好！"),
        ("japanese_korean", "東京は日本の首都です。ひらがな、カタカナ、漢字。한국어는 한글로 씁니다."),
        ("hindi_thai_arabic", "हिन्दी भाषा बहुत सुंदर है। ภาษาไทยไม่มีช่องว่างระหว่างคำ مرحبا بالعالم"),
        ("emoji", "Hello 🌍, world! 🚀🚀 👨\u200d👩\u200d👧 🇷🇸 ❤️ 😀😃😄 ✔"),
        ("whitespace_runs", "a  b   c    d\t\te \n f \n\n g\r\n\r\nh   \n   i      "),
        ("whitespace_edges", "   leading and trailing   "),
        ("unicode_spaces", "a\u00a0b\u3000c\u2003d\u200be\u2028f"),
        ("newlines_only", "\n\n\n"),
        ("single_space", " "),
        ("empty", ""),
        ("code_python", "def f(x, y=2):\n    if x >= y:\n        return {'a': [1, 2, 3], \"b\": x ** 2}  # comment\n    return None\n"),
        ("code_other", "<div class=\"a\">{{ user.name | upper }}</div>\nSELECT * FROM t WHERE id = 42 AND name LIKE '%x%';\n#include <stdio.h>\nint main(){return 0;}"),
        ("url_json", "https://example.com/a/b?c=d&e=f#g {\"k\": [true, false, null], \"n\": -1.5e3}"),
        ("punctuation", "!!! ??? ... --- ___ ((())) [[]] {{}} @#$%^&*~`|\\/ ,.;:"),
        ("special_tokens", "<|im_start|>user\nhi<|im_end|>\n<|endoftext|><think>x</think> <tool_call> <|fim_pad|> <|notspecial|>"),
        ("long_word", "a" * 300 + " " + "xyzzy" * 60),
        ("mixed_script", "Qwen3 модел 模型 μοντέλο モデル 😀 v1.2.3-beta"),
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


def token_case_tensors(tok):
    """(tensors, meta) of the token-only cases."""
    cs = token_cases()
    assert all(unicodedata.normalize("NFC", t) == t for _, t in cs), "token cases must be NFC"
    ids = [token_ids(tok, t) for _, t in cs]
    tensors = [(f"tok{i}.token_ids", np.array(x, dtype=np.uint32)) for i, x in enumerate(ids)]
    return tensors, [{"name": n, "text": t, "n_tokens": len(x)} for (n, t), x in zip(cs, ids)]


DTYPES = {"f32": np.float32, "u32": np.uint32, "i32": np.int32}


def refresh_tokens():
    """Rewrites oracle.bin with the token-only cases added or refreshed; every other tensor is kept."""
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    meta, entries, mm, data_start = read_container(ORACLE_BIN, b"QW3ORACL")
    kept = [(n, np.array(load_array(mm, data_start, e, DTYPES[e["dtype"]]))) for n, e in entries.items() if not n.startswith("tok")]
    tensors, token_meta = token_case_tensors(tok)
    meta = {k: v for k, v in meta.items() if k != "tensors"}
    write_container(ORACLE_BIN, b"QW3ORACL", {**meta, "token_cases": token_meta}, kept + tensors)
    print(f"wrote {ORACLE_BIN}: {len(token_meta)} token cases")


def main():
    if sys.argv[1:] == ["tokens"]:
        return refresh_tokens()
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
    token_tensors, token_meta = token_case_tensors(tok)
    meta = {"format": "qwen3-emb-oracle", "model": "Qwen/Qwen3-Embedding-0.6B", "revision": DEFAULT_REVISION, "dtype": "bfloat16", "cases": meta_cases, "token_cases": token_meta}
    write_container(ORACLE_BIN, b"QW3ORACL", meta, tensors + token_tensors)
    print(f"wrote {ORACLE_BIN}")


if __name__ == "__main__":
    main()
