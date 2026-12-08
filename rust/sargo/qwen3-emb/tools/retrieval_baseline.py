"""Phase 6: retrieval subset (BeIR SciFact) and the Hugging Face BF16 baseline.

Downloads BeIR/SciFact (corpus, queries, test qrels), picks a deterministic subset (the first QUERIES test queries that have relevant docs, all
their relevant docs, plus random distractor docs up to DOCS docs), cuts every text to MAX_TOKENS ids (the last one is `<|endoftext|>`), embeds
queries (with the `Instruct:` prefix of the model card) and docs with the BF16 model (batch 1, no padding, like `oracle.py`), and writes in
`artifacts/retrieval/`:
  subset.json   {task, max_tokens, queries:[{id,text}], docs:[{id,text}], qrels:{qid:{docid:rel}}, baseline_ndcg10}
  baseline.bin  float32 [n_queries + n_docs, 1024], the L2-normalized BF16 embeddings (queries first)
Env: QWEN3_RETR_QUERIES (default 40), QWEN3_RETR_DOCS (default 200), QWEN3_RETR_MAX_TOKENS (default 256).
The Rust gate (`tests/retrieval_gate.rs`) embeds the same texts with the Q8_0 engine and compares nDCG@10.
"""
import io
import json
import math
import os
import random
import urllib.request
import zipfile

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from q3bin import ARTIFACTS, MODEL_DIR

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
TASK = "Given a web search query, retrieve relevant passages that answer the query"
EOS_ID = 151643
OUT = ARTIFACTS / "retrieval"


def load_scifact():
    cache = OUT / "scifact.zip"
    OUT.mkdir(parents=True, exist_ok=True)
    if not cache.exists():
        cache.write_bytes(urllib.request.urlopen(URL).read())
    z = zipfile.ZipFile(io.BytesIO(cache.read_bytes()))
    jsonl = lambda name: [json.loads(l) for l in z.read(name).decode().splitlines()]
    corpus = {d["_id"]: (d.get("title", "") + " " + d["text"]).strip() for d in jsonl("scifact/corpus.jsonl")}
    queries = {q["_id"]: q["text"] for q in jsonl("scifact/queries.jsonl")}
    qrels = {}
    for line in z.read("scifact/qrels/test.tsv").decode().splitlines()[1:]:
        qid, did, score = line.split("\t")
        if int(score) > 0:
            qrels.setdefault(qid, {})[did] = int(score)
    return corpus, queries, qrels


def make_subset(corpus, queries, qrels, n_queries, n_docs):
    qids = sorted(qrels, key=int)[:n_queries]
    relevant = sorted({d for q in qids for d in qrels[q]})
    rest = sorted(set(corpus) - set(relevant), key=int)
    random.Random(0).shuffle(rest)
    doc_ids = sorted(relevant + rest[: max(0, n_docs - len(relevant))], key=int)
    return qids, doc_ids


def encode(tok, model, text, max_tokens):
    ids = tok(text, add_special_tokens=False)["input_ids"][: max_tokens - 1] + [EOS_ID]
    with torch.no_grad():
        last = model(input_ids=torch.tensor([ids])).last_hidden_state[0, -1].float()
    return torch.nn.functional.normalize(last, p=2, dim=0).numpy()


def ndcg10(scores, qids, doc_ids, qrels):
    """Mean nDCG@10 (BEIR: gain = relevance, log2(rank + 1) discount). `scores` [n_queries, n_docs]."""
    total = 0.0
    for qi, qid in enumerate(qids):
        top = np.argsort(-scores[qi], kind="stable")[:10]
        dcg = sum(qrels[qid].get(doc_ids[j], 0) / math.log2(r + 2) for r, j in enumerate(top))
        ideal = sorted(qrels[qid].values(), reverse=True)[:10]
        total += dcg / sum(g / math.log2(r + 2) for r, g in enumerate(ideal))
    return total / len(qids)


def main():
    n_queries, n_docs = int(os.environ.get("QWEN3_RETR_QUERIES", 40)), int(os.environ.get("QWEN3_RETR_DOCS", 200))
    max_tokens = int(os.environ.get("QWEN3_RETR_MAX_TOKENS", 256))
    corpus, queries, qrels = load_scifact()
    qids, doc_ids = make_subset(corpus, queries, qrels, n_queries, n_docs)
    q_texts = [f"Instruct: {TASK}\nQuery:{queries[q]}" for q in qids]
    d_texts = [corpus[d] for d in doc_ids]
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModel.from_pretrained(MODEL_DIR, torch_dtype=torch.bfloat16).eval()
    embs = np.stack([encode(tok, model, t, max_tokens) for t in q_texts + d_texts]).astype(np.float32)
    score = embs[: len(qids)] @ embs[len(qids):].T
    sub_qrels = {q: qrels[q] for q in qids}
    ndcg = ndcg10(score, qids, doc_ids, sub_qrels)
    meta = {
        "task": TASK,
        "max_tokens": max_tokens,
        "queries": [{"id": q, "text": t} for q, t in zip(qids, q_texts)],
        "docs": [{"id": d, "text": t} for d, t in zip(doc_ids, d_texts)],
        "qrels": sub_qrels,
        "baseline_ndcg10": ndcg,
    }
    (OUT / "subset.json").write_text(json.dumps(meta))
    embs.tofile(OUT / "baseline.bin")
    print(f"{len(qids)} queries, {len(doc_ids)} docs, max {max_tokens} tokens: BF16 nDCG@10 = {ndcg:.4f}")


if __name__ == "__main__":
    main()
