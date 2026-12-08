//! Phase 5 gate, part 2: the end-to-end embedding of every SIMD level of this CPU (on all pool threads) against the scalar,
//! single-threaded engine and against the references of phase 4, on the oracle cases.
//!
//! The criterion of `guidence_stages.md` is "cosine vs the scalar engine > 0.99999". It is printed (`W8A8`, every level, `ORIGINAL`) but
//! cannot hold for `W8A8`: re-ordering float operations by 1e-7 flips activation roundings that the next layers amplify (the scalar engine
//! against itself with the input perturbed by 1e-7 gives the same ~0.9992, printed as `noise floor`). What is asserted instead:
//! - `W8A32` (activations in `f32`, no rounding to flip): every level vs scalar > 0.99999 (measured: 1.0000000). This checks norm, RoPE,
//!   attention, SwiGLU and the chunked layer loop; the `Q8_0` dot and quantizer are checked bit/1e-5 exactly by the `proptest` tests of the core.
//! - `W8A8`: every level keeps the phase 4 gates: final vs BF16 oracle > 0.999 and vs Python `Q8_0` (`phase1_q8_final.json`) > 0.9995.
//! Needs the artifacts, so it is `#[ignore]`d in a plain `cargo test`. Run: `./run_qwen3_container.sh gate 5`.
//! `QWEN3_GATE_CASES=0,1,2,3` picks the cases (default `0,1,2`; case 3 has 2048 tokens and takes minutes in the scalar engine).

use std::path::PathBuf;
use std::time::Instant;

use qwen3_emb::container::Container;
use qwen3_emb::exec;
use qwen3_emb_core::isa::Parallel;
use qwen3_emb::model::ModelFile;
use qwen3_emb_core::isa::{Exec, Isa};
use qwen3_emb_core::model::{embed, embed_lookup, layer_forward, pool, ActMode, Weights, Workspace};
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

fn run(w: &Weights, ids: &[u32], mode: ActMode, exec: Exec, perturb: bool) -> Vec<f32> {
    let t = ids.len();
    let (mut f, mut b) = (vec![0.0f32; Workspace::f32_len(t)], vec![BlockQ8_0 { d: 0, qs: [0; 32] }; Workspace::block_len(t)]);
    let mut ws = Workspace::carve(t, mode, &mut f, &mut b).unwrap().with_exec(exec);
    let mut out = vec![0.0f32; HIDDEN];
    if perturb {
        embed_lookup(w.embed_tokens, ids, ws.hidden).unwrap();
        ws.hidden.iter_mut().enumerate().for_each(|(i, h)| *h *= 1.0 + 1e-7 * (i % 3) as f32);
        w.layers.iter().for_each(|lw| layer_forward(lw, &mut ws).unwrap());
        pool(ws.hidden, w.final_norm, &mut out).unwrap();
    } else {
        embed(w, ids, &mut ws, &mut out).unwrap();
    }
    out
}

#[test]
#[ignore = "needs artifacts/qwen3-emb-0.6b-q8.bin, oracle.bin and phase1_q8_final.json"]
fn every_simd_level_matches_the_references() {
    let model_file = ModelFile::open(&artifacts().join("qwen3-emb-0.6b-q8.bin")).expect("run: ./run_qwen3_container.sh quantize");
    let loaded = model_file.load().unwrap();
    let w = loaded.weights();
    let bytes = std::fs::read(artifacts().join("oracle.bin")).unwrap();
    let oracle = Container::parse(&bytes, b"QW3ORACL").unwrap();
    let py: serde_json::Value = serde_json::from_slice(&std::fs::read(artifacts().join("phase1_q8_final.json")).expect("run: ./run_qwen3_container.sh gate 1")).unwrap();
    let cases: Vec<usize> = std::env::var("QWEN3_GATE_CASES")
        .map(|s| s.split(',').map(|c| c.parse().unwrap()).collect())
        .unwrap_or_else(|_| vec![0, 1, 2]);
    eprintln!("levels: {:?}, pool threads: {}", Isa::all_supported().map(|i| i.kind()).collect::<Vec<_>>(), qwen3_emb::exec::pool().threads());

    let mut failures = Vec::new();
    for i in cases {
        let ids = oracle.tensor_u32(&format!("case{i}.token_ids")).unwrap();
        let name = oracle.meta["cases"][i]["name"].as_str().unwrap().to_string();
        let bf16 = f32s(oracle.tensor_bytes(&format!("case{i}.final")).unwrap());
        let py_emb: Vec<f32> = py[&name].as_array().expect("case missing in phase1_q8_final.json").iter().map(|v| v.as_f64().unwrap() as f32).collect();
        let started = Instant::now();
        let scalar_q8 = run(&w, &ids, ActMode::Q8, Exec::scalar(), false);
        eprintln!("case {i} ({} tokens): scalar W8A8, 1 thread: {:.2?}", ids.len(), started.elapsed());
        let scalar_f32 = run(&w, &ids, ActMode::F32, Exec::scalar(), false);
        eprintln!("case {i} noise floor (scalar vs scalar, input perturbed by 1e-7): cosine {:.7}", cosine(&scalar_q8, &run(&w, &ids, ActMode::Q8, Exec::scalar(), true)));
        for isa in Isa::all_supported() {
            let started = Instant::now();
            let q8 = run(&w, &ids, ActMode::Q8, exec::with_isa(isa), false);
            let elapsed = started.elapsed();
            let f32_mode = run(&w, &ids, ActMode::F32, exec::with_isa(isa), false);
            let (vs_scalar, vs_bf16, vs_py, vs_scalar_f32) = (cosine(&q8, &scalar_q8), cosine(&q8, &bf16), cosine(&q8, &py_emb), cosine(&f32_mode, &scalar_f32));
            eprintln!(
                "case {i} {:?} + pool, W8A8 {elapsed:.2?}: vs scalar {vs_scalar:.7} (ORIGINAL criterion > 0.99999), vs BF16 {vs_bf16:.6} (> 0.999), vs Python Q8_0 {vs_py:.6} (> 0.9995); W8A32 vs scalar {vs_scalar_f32:.9} (> 0.99999)",
                isa.kind()
            );
            [(vs_bf16, 0.999, "vs BF16"), (vs_py, 0.9995, "vs Python Q8_0"), (vs_scalar_f32, 0.99999, "W8A32 vs scalar")]
                .into_iter()
                .filter(|(c, min, _)| c <= min)
                .for_each(|(c, min, what)| failures.push(format!("case {i} {:?} {what}: {c:.7} <= {min}", isa.kind())));
        }
        let started = Instant::now();
        let _ = run(&w, &ids, ActMode::Q8, Exec::new(Isa::detect(), &qwen3_emb_core::isa::Serial), false);
        eprintln!("case {i} {:?}, 1 thread: {:.2?}", Isa::detect().kind(), started.elapsed());
    }
    assert!(failures.is_empty(), "gate failed: {failures:#?}");
}
