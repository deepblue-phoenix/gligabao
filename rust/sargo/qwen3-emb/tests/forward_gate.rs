//! Phase 4 gate: the scalar `W8A8` forward pass against `oracle.bin` (Hugging Face BF16) and against the Phase 1 Python `Q8_0` check.
//!
//! Layer outputs (layer 0 after attention and after the MLP, layer 14, layer 27 before the final norm) are compared as a whole
//! tensor (cosine over all `[T, 1024]` values; the minimum row cosine is printed). Pass: layer 0 output cosine > 0.9998;
//! final 1024-d embedding > 0.9995 vs the BF16 oracle and > 0.9999 vs `artifacts/phase1_q8_final.json` (written by gate 1).
//! Relaxed criteria (decided with the user, `W8A8` measured 0.9991-0.9993 vs BF16): layer 0 > 0.9998, final > 0.999 vs BF16 and
//! > 0.9995 vs the Python check. The gated mode is `W8A8` (`ActMode::Q8`); `QWEN3_GATE_F32=1` also runs `W8A32` (printed, not asserted).
//! Needs the artifacts, so the tests are `#[ignore]`d in a plain `cargo test`. Run: `./run_qwen3_container.sh gate 4`.
//! `QWEN3_GATE_CASES=0,1,2,3` picks the cases (default `0,1,2`: case 3 has 2048 tokens and takes very long in the scalar engine).

use std::path::PathBuf;

use qwen3_emb::container::Container;
use qwen3_emb::model::ModelFile;
use qwen3_emb_core::model::{attention_block, ActMode, embed_lookup, final_norm_last, layer_forward, mlp_block, pool, Workspace};
use qwen3_emb_core::q8::BlockQ8_0;
use qwen3_emb_core::HIDDEN;

fn artifacts() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("artifacts")
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
    let norm = |v: &[f32]| v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    dot / (norm(a) * norm(b))
}

fn min_row_cosine(a: &[f32], b: &[f32]) -> f64 {
    a.chunks_exact(HIDDEN).zip(b.chunks_exact(HIDDEN)).map(|(x, y)| cosine(x, y)).fold(1.0, f64::min)
}

#[test]
#[ignore = "needs artifacts/qwen3-emb-0.6b-q8.bin, oracle.bin and phase1_q8_final.json"]
fn forward_matches_the_oracle() {
    let model_file = ModelFile::open(&artifacts().join("qwen3-emb-0.6b-q8.bin")).expect("run: ./run_qwen3_container.sh quantize");
    let loaded = model_file.load().unwrap();
    let w = loaded.weights();
    let bytes = std::fs::read(artifacts().join("oracle.bin")).unwrap();
    let oracle = Container::parse(&bytes, b"QW3ORACL").unwrap();
    let py: serde_json::Value = serde_json::from_slice(&std::fs::read(artifacts().join("phase1_q8_final.json")).expect("run: ./run_qwen3_container.sh gate 1")).unwrap();
    let n_cases = oracle.meta["cases"].as_array().unwrap().len();
    let cases: Vec<usize> = std::env::var("QWEN3_GATE_CASES")
        .map(|s| s.split(',').map(|c| c.parse().unwrap()).collect())
        .unwrap_or_else(|_| (0..n_cases.min(3)).collect());

    let mut failures = Vec::new();
    for (i, mode) in cases.into_iter().flat_map(|i| {
            let f32_too = std::env::var("QWEN3_GATE_F32").is_ok();
            [(i, ActMode::Q8)].into_iter().chain(f32_too.then_some((i, ActMode::F32)))
        }) {
        let gated = mode == ActMode::Q8;
        let ids = oracle.tensor_u32(&format!("case{i}.token_ids")).unwrap();
        let t = ids.len();
        let (mut f, mut b) = (vec![0.0f32; Workspace::f32_len(t)], vec![BlockQ8_0 { d: 0, qs: [0; 32] }; Workspace::block_len(t)]);
        let mut ws = Workspace::carve(t, mode, &mut f, &mut b).unwrap();
        let want = |name: &str| f32s(oracle.tensor_bytes(&format!("case{i}.{name}")).unwrap());
        embed_lookup(w.embed_tokens, &ids, ws.hidden).unwrap();
        let mut report = |name: &str, got: &[f32], must: Option<f64>| {
            let reference = want(name);
            let (c, row) = (cosine(got, &reference), min_row_cosine(got, &reference));
            eprintln!("case {i} {mode:?} ({t} tokens) {name:>18}: cosine {c:.6}  min row cosine {row:.6}");
            if gated && must.is_some_and(|m| c <= m) {
                failures.push(format!("case {i} {name}: {c:.6} <= {}", must.unwrap()));
            }
        };
        attention_block(&w.layers[0], &mut ws).unwrap();
        report("layer0_post_attn", ws.hidden, None);
        mlp_block(&w.layers[0], &mut ws).unwrap();
        report("layer0_post_mlp", ws.hidden, Some(0.9998));
        (1..=14).for_each(|l| layer_forward(&w.layers[l], &mut ws).unwrap());
        report("layer14_out", ws.hidden, None);
        (15..28).for_each(|l| layer_forward(&w.layers[l], &mut ws).unwrap());
        report("layer27_pre_norm", ws.hidden, None);
        let mut normed = [0.0f32; HIDDEN];
        final_norm_last(ws.hidden, w.final_norm, &mut normed).unwrap();
        let reference = f32s(oracle.tensor_bytes(&format!("case{i}.final_norm_last")).unwrap());
        eprintln!("case {i} {mode:?} final_norm_last: cosine {:.6}", cosine(&normed, &reference));
        let mut emb = [0.0f32; HIDDEN];
        pool(ws.hidden, w.final_norm, &mut emb).unwrap();
        let (vs_bf16, name) = (cosine(&emb, &want("final")), oracle.meta["cases"][i]["name"].as_str().unwrap().to_string());
        let py_emb: Vec<f32> = py[&name].as_array().expect("case missing in phase1_q8_final.json").iter().map(|v| v.as_f64().unwrap() as f32).collect();
        let vs_py = cosine(&emb, &py_emb);
        eprintln!("case {i} {mode:?} final embedding: vs BF16 oracle {vs_bf16:.6} (> 0.999), vs Python Q8_0 {vs_py:.6} (> 0.9995)");
        if gated && vs_bf16 <= 0.999 {
            failures.push(format!("case {i} final vs BF16: {vs_bf16:.6}"));
        }
        if gated && vs_py <= 0.9995 {
            failures.push(format!("case {i} final vs Python Q8_0: {vs_py:.6}"));
        }
    }
    assert!(failures.is_empty(), "gate failed: {failures:#?}");
}
