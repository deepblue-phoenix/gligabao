//! Phase 6 gate, part 3: latency of `Embedder::embed` (median of 11 calls after a warm-up): < 6 ms for 64 tokens, < 35 ms for 512 tokens on an
//! 8-core AVX2/NEON CPU. The test prints the numbers and the machine (threads, SIMD level) and asserts the limits only when
//! `QWEN3_LATENCY_ENFORCE=1` (the limits are for the reference machine; see `progress.md` for the measured numbers on this one).
//! Run: `./run_qwen3_container.sh gate 6`. `QWEN3_LATENCY_CASES=64,512` picks the lengths.

use std::path::PathBuf;
use std::time::Instant;

use qwen3_emb::embedder::Embedder;
use qwen3_emb::exec;
use qwen3_emb::model::ModelFile;
use qwen3_emb_core::isa::Parallel;
use qwen3_emb_core::model::ActMode;
use qwen3_emb_core::{HIDDEN, VOCAB};

#[test]
#[ignore = "needs artifacts/qwen3-emb-0.6b-q8.bin; seconds to minutes of CPU"]
fn latency_of_64_and_512_tokens() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("artifacts/qwen3-emb-0.6b-q8.bin");
    let model_file = ModelFile::open(&path).expect("run: ./run_qwen3_container.sh quantize");
    let loaded = model_file.load().unwrap();
    let cases: Vec<(usize, f64)> = std::env::var("QWEN3_LATENCY_CASES").unwrap_or("64,512".to_string()).split(',').map(|s| s.parse().unwrap()).map(|t: usize| (t, if t <= 64 { 6.0 } else { 35.0 })).collect();
    let mut engine = Embedder::new(loaded.weights(), cases.iter().map(|c| c.0).max().unwrap(), ActMode::Q8, exec::best()).unwrap();
    let enforce = std::env::var("QWEN3_LATENCY_ENFORCE").is_ok_and(|v| v == "1");
    let mut out = vec![0.0f32; HIDDEN];
    for (t, limit_ms) in cases {
        let ids: Vec<u32> = (0..t as u64).map(|i| ((i * 7919 + 13) * 2654435761 % VOCAB as u64) as u32).collect();
        engine.embed(&ids, &mut out).unwrap();
        let mut ms: Vec<f64> = (0..11).map(|_| { let s = Instant::now(); engine.embed(&ids, &mut out).unwrap(); s.elapsed().as_secs_f64() * 1e3 }).collect();
        ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        eprintln!("{t} tokens: p50 {:.1} ms, max {:.1} ms (limit {limit_ms} ms; {} threads, {:?})", ms[5], ms[10], exec::pool().threads(), qwen3_emb_core::isa::Isa::detect().kind());
        assert!(!enforce || ms[5] < limit_ms, "{t} tokens: p50 {:.1} ms >= {limit_ms} ms", ms[5]);
    }
}
