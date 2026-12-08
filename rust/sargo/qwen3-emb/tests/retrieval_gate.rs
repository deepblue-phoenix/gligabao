//! Phase 6 gate, part 2: nDCG@10 of the `Q8_0` engine on the SciFact subset against the Hugging Face BF16 baseline.
//! `tools/retrieval_baseline.py` writes `artifacts/retrieval/{subset.json, baseline.bin}`; this test tokenizes the same texts with the Rust
//! tokenizer (cut to `max_tokens` ids, the last one `<|endoftext|>`), embeds them (`W8A8`, best SIMD level, all threads) and compares.
//! Pass: |nDCG@10 (Q8_0) - nDCG@10 (BF16)| <= 0.002. Also printed: how many token sequences differ from the Python ones (none expected is
//! not checked: the baseline has no ids) and the mean cosine of the embeddings to the BF16 ones.
//! Run: `./run_qwen3_container.sh gate 6`.

use std::path::PathBuf;
use std::time::Instant;

use qwen3_emb::embedder::Embedder;
use qwen3_emb::exec;
use qwen3_emb::model::ModelFile;
use qwen3_emb::tokenizer;
use qwen3_emb_core::model::ActMode;
use qwen3_emb_core::{EOS_ID, HIDDEN};
use serde_json::Value;

fn artifacts() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("artifacts")
}

/// Mean nDCG@10 (BEIR: gain = relevance, discount log2(rank + 2) for 0-based rank); `scores[q][d]`.
fn ndcg10(scores: &[Vec<f32>], qids: &[String], doc_ids: &[String], qrels: &Value) -> f64 {
    let per_query = |(qi, qid): (usize, &String)| {
        let mut order: Vec<usize> = (0..doc_ids.len()).collect();
        order.sort_by(|a, b| scores[qi][*b].partial_cmp(&scores[qi][*a]).unwrap().then(a.cmp(b)));
        let rel = |d: &str| qrels[qid][d].as_f64().unwrap_or(0.0);
        let dcg: f64 = order.iter().take(10).enumerate().map(|(r, j)| rel(&doc_ids[*j]) / ((r + 2) as f64).log2()).sum();
        let mut ideal: Vec<f64> = qrels[qid].as_object().unwrap().values().map(|v| v.as_f64().unwrap()).collect();
        ideal.sort_by(|a, b| b.partial_cmp(a).unwrap());
        let idcg: f64 = ideal.iter().take(10).enumerate().map(|(r, g)| g / ((r + 2) as f64).log2()).sum();
        dcg / idcg
    };
    qids.iter().enumerate().map(per_query).sum::<f64>() / qids.len() as f64
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[test]
#[ignore = "needs artifacts (model + retrieval/ from tools/retrieval_baseline.py); minutes of CPU"]
fn ndcg10_is_within_0_002_of_bf16() {
    let dir = artifacts().join("retrieval");
    let subset: Value = serde_json::from_slice(&std::fs::read(dir.join("subset.json")).expect("run: ./run_qwen3_container.sh retrieval-baseline")).unwrap();
    let baseline: Vec<f32> = std::fs::read(dir.join("baseline.bin")).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let max_tokens = subset["max_tokens"].as_u64().unwrap() as usize;
    let texts = |key: &str| -> Vec<(String, String)> {
        subset[key].as_array().unwrap().iter().map(|x| (x["id"].as_str().unwrap().to_string(), x["text"].as_str().unwrap().to_string())).collect()
    };
    let (queries, docs) = (texts("queries"), texts("docs"));
    assert_eq!(baseline.len(), (queries.len() + docs.len()) * HIDDEN, "baseline.bin does not match subset.json");

    let tok = tokenizer::load(&artifacts().join("Qwen3-Embedding-0.6B")).unwrap();
    let model_file = ModelFile::open(&artifacts().join("qwen3-emb-0.6b-q8.bin")).expect("run: ./run_qwen3_container.sh quantize");
    let loaded = model_file.load().unwrap();
    let mut engine = Embedder::new(loaded.weights(), max_tokens, ActMode::Q8, exec::best()).unwrap();

    let started = Instant::now();
    let mut tokens = 0usize;
    let embeddings: Vec<Vec<f32>> = queries
        .iter()
        .chain(&docs)
        .map(|(_, text)| {
            let mut ids = tok.encode(text).unwrap();
            if ids.len() > max_tokens {
                ids.truncate(max_tokens - 1);
                ids.push(EOS_ID);
            }
            tokens += ids.len();
            let mut out = vec![0.0f32; HIDDEN];
            engine.embed(&ids, &mut out).unwrap();
            out
        })
        .collect();
    let elapsed = started.elapsed();

    let (qn, base): (usize, Vec<&[f32]>) = (queries.len(), baseline.chunks_exact(HIDDEN).collect());
    let scores = |embs: &[&[f32]]| -> Vec<Vec<f32>> { (0..qn).map(|q| (qn..embs.len()).map(|d| dot(embs[q], embs[d])).collect()).collect() };
    let mine: Vec<&[f32]> = embeddings.iter().map(|e| e.as_slice()).collect();
    let (qids, dids): (Vec<String>, Vec<String>) = (queries.iter().map(|q| q.0.clone()).collect(), docs.iter().map(|d| d.0.clone()).collect());
    let (n_q8, n_bf16) = (ndcg10(&scores(&mine), &qids, &dids, &subset["qrels"]), ndcg10(&scores(&base), &qids, &dids, &subset["qrels"]));
    let mean_cos = mine.iter().zip(&base).map(|(a, b)| dot(a, b) as f64).sum::<f64>() / mine.len() as f64;
    eprintln!(
        "{} queries, {} docs, {tokens} tokens in {elapsed:.1?} ({:.0} tokens/s): nDCG@10 Q8_0 {n_q8:.4}, BF16 (Rust recomputed) {n_bf16:.4}, BF16 (Python) {:.4}; delta {:+.4} (limit 0.002); mean cosine to BF16 {mean_cos:.5}",
        queries.len(),
        docs.len(),
        tokens as f64 / elapsed.as_secs_f64(),
        subset["baseline_ndcg10"].as_f64().unwrap(),
        n_q8 - n_bf16
    );
    assert!((n_bf16 - subset["baseline_ndcg10"].as_f64().unwrap()).abs() < 1e-4, "Rust and Python nDCG of the baseline differ: the metric code is wrong");
    assert!((n_q8 - n_bf16).abs() <= 0.002, "nDCG@10 delta {:+.4} is outside +-0.002", n_q8 - n_bf16);
}
