//! Phase 6 benchmark: latency (p50 / p99 over every timed call) and tokens/s of `Embedder::embed` / `embed_batch`, measured through
//! `criterion` (its own statistics are printed too). Needs `artifacts/qwen3-emb-0.6b-q8.bin`.
//! Env: `QWEN3_BENCH_TOKENS` (default `64,512,1024`; 2,048 and 8,192 take minutes per call on this engine), `QWEN3_BENCH_BATCHES` (default `1,8`), `QWEN3_BENCH_SAMPLES` (default 10; criterion
//! minimum), `QWEN3_BENCH_ISA` (`scalar|sse41|avx2|avx512vnni`, default the best of the CPU). `QWEN3_THREADS` sets the threads.
//! Run: `./run_qwen3_container.sh bench` (the table is also written to `artifacts/bench.md`).

use std::cell::RefCell;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use criterion::{black_box, Criterion, Throughput};
use qwen3_emb::embedder::Embedder;
use qwen3_emb::exec;
use qwen3_emb_core::isa::Parallel;
use qwen3_emb::model::ModelFile;
use qwen3_emb_core::isa::{Isa, IsaKind};
use qwen3_emb_core::model::ActMode;
use qwen3_emb_core::{HIDDEN, VOCAB};

fn env_list(name: &str, default: &str) -> Vec<usize> {
    std::env::var(name).unwrap_or_else(|_| default.to_string()).split(',').map(|s| s.trim().parse().expect(name)).collect()
}

fn ids(t: usize, seed: u64) -> Vec<u32> {
    (0..t as u64).map(|i| (((i + seed) * 7919 + 13) * 2654435761 % VOCAB as u64) as u32).collect()
}

/// Nearest-rank percentile of sorted durations.
fn percentile(sorted: &[Duration], p: f64) -> Duration {
    sorted[(((sorted.len() as f64) * p).ceil() as usize).clamp(1, sorted.len()) - 1]
}

fn main() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("artifacts/qwen3-emb-0.6b-q8.bin");
    let model_file = ModelFile::open(&path).expect("run: ./run_qwen3_container.sh quantize");
    let loaded = model_file.load().unwrap();
    let (sizes, batches) = (env_list("QWEN3_BENCH_TOKENS", "64,512,1024"), env_list("QWEN3_BENCH_BATCHES", "1,8"));
    let samples: usize = std::env::var("QWEN3_BENCH_SAMPLES").map(|s| s.parse().unwrap()).unwrap_or(10);
    let isa = match std::env::var("QWEN3_BENCH_ISA").as_deref() {
        Ok(name) => {
            let kind = [IsaKind::Scalar, IsaKind::Sse41, IsaKind::Avx2, IsaKind::Avx512Vnni]
                .into_iter()
                .find(|k| format!("{k:?}").eq_ignore_ascii_case(name))
                .expect("QWEN3_BENCH_ISA: scalar|sse41|avx2|avx512vnni");
            Isa::new(kind).expect("QWEN3_BENCH_ISA: not supported by this CPU")
        }
        Err(_) => Isa::detect(),
    };
    let mut engine = Embedder::new(loaded.weights(), *sizes.iter().max().unwrap(), ActMode::Q8, exec::with_isa(isa)).unwrap();
    let mut criterion = Criterion::default().sample_size(samples.max(10)).warm_up_time(Duration::from_millis(500)).measurement_time(Duration::from_secs(5)).configure_from_args();
    let rows = RefCell::new(Vec::new());
    let mut group = criterion.benchmark_group("embed");
    for &t in &sizes {
        for &n in &batches {
            let inputs: Vec<Vec<u32>> = (0..n as u64).map(|s| ids(t, s)).collect();
            let refs: Vec<&[u32]> = inputs.iter().map(|v| v.as_slice()).collect();
            let mut out = vec![0.0f32; n * HIDDEN];
            let times = RefCell::new(Vec::<Duration>::new());
            group.throughput(Throughput::Elements((t * n) as u64));
            group.bench_function(format!("{t}tok_batch{n}"), |b| {
                b.iter_custom(|iters| {
                    (0..iters)
                        .map(|_| {
                            let started = Instant::now();
                            engine.embed_batch(black_box(&refs), &mut out).unwrap();
                            let elapsed = started.elapsed();
                            times.borrow_mut().push(elapsed);
                            elapsed
                        })
                        .sum()
                })
            });
            let mut sorted = times.into_inner();
            sorted.sort();
            let (p50, p99) = (percentile(&sorted, 0.50), percentile(&sorted, 0.99));
            rows.borrow_mut().push(format!(
                "| {t} | {n} | {} | {:.2} | {:.2} | {:.2} | {:.0} |",
                sorted.len(),
                p50.as_secs_f64() * 1e3,
                p99.as_secs_f64() * 1e3,
                p50.as_secs_f64() * 1e3 / n as f64,
                (t * n) as f64 / p50.as_secs_f64()
            ));
        }
    }
    group.finish();
    let table = format!(
        "isa {:?}, {} threads\n\n| tokens | batch | calls | p50 ms (whole batch) | p99 ms | p50 ms per input | tokens/s (p50) |\n| --- | --- | --- | --- | --- | --- | --- |\n{}\n",
        isa.kind(),
        qwen3_emb::exec::pool().threads(),
        rows.borrow().join("\n")
    );
    println!("\n{table}");
    std::fs::write(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("artifacts/bench.md"), table).unwrap();
}
