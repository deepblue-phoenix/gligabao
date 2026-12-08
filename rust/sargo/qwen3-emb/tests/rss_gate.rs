//! Phase 5 gate, part 3: peak resident memory of a 16,384-token embedding. Pass: `VmHWM` < 850 MB (the mapped weights that were touched
//! count, so this is the whole process). It is its own test binary so the high-water mark is not polluted by other tests.
//! Token ids are synthetic (a fixed pseudo-random sequence over the vocabulary): memory does not depend on the text.
//! Run: `./run_qwen3_container.sh gate 5`. `QWEN3_RSS_TOKENS` changes the length (default 16384).

use std::path::PathBuf;
use std::time::Instant;

use qwen3_emb::exec;
use qwen3_emb::model::ModelFile;
use qwen3_emb_core::model::{embed, ActMode, Workspace};
use qwen3_emb_core::q8::BlockQ8_0;
use qwen3_emb_core::{HIDDEN, VOCAB};

fn status_kb(field: &str) -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .unwrap()
        .lines()
        .find_map(|l| l.strip_prefix(field).map(|r| r.trim().trim_end_matches("kB").trim().parse().unwrap()))
        .unwrap()
}

#[test]
#[ignore = "needs artifacts/qwen3-emb-0.6b-q8.bin, Linux (/proc), minutes of CPU"]
fn peak_rss_at_16k_tokens_is_below_850_mb() {
    let t: usize = std::env::var("QWEN3_RSS_TOKENS").map(|s| s.parse().unwrap()).unwrap_or(16_384);
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("artifacts/qwen3-emb-0.6b-q8.bin");
    let model_file = ModelFile::open(&path).expect("run: ./run_qwen3_container.sh quantize");
    let loaded = model_file.load().unwrap();
    let w = loaded.weights();
    let ids: Vec<u32> = (0..t as u64).map(|i| ((i * 7919 + 13) * 2654435761 % VOCAB as u64) as u32).collect();
    let (mut f, mut b) = (vec![0.0f32; Workspace::f32_len(t)], vec![BlockQ8_0 { d: 0, qs: [0; 32] }; Workspace::block_len(t)]);
    let mut ws = Workspace::carve(t, ActMode::Q8, &mut f, &mut b).unwrap().with_exec(exec::best());
    let mut out = vec![0.0f32; HIDDEN];
    let started = Instant::now();
    embed(&w, &ids, &mut ws, &mut out).unwrap();
    let hwm_mb = status_kb("VmHWM:") as f64 / 1024.0;
    eprintln!("{t} tokens in {:.1?}: peak RSS {hwm_mb:.0} MB (limit 850), workspace {:.0} MB", started.elapsed(), (Workspace::f32_len(t) * 4) as f64 / 1048576.0);
    assert!((out.iter().map(|v| v * v).sum::<f32>() - 1.0).abs() < 1e-3, "embedding is not unit length");
    assert!(hwm_mb < 850.0, "peak RSS {hwm_mb:.0} MB >= 850 MB");
}
