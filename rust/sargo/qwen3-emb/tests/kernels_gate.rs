//! Phase 3 gate: the scalar `Q8_0` matmul (`W8A8`: weights and activations quantized) against an `F32` reference matmul on synthetic
//! `[64, 1024] x [3072, 1024]` matrices (activations ~ N(0,1), weights ~ N(0, 0.02^2), with a few outlier activations).
//!
//! Pass criteria: max elementwise relative error < 1.5%, cosine similarity of every output row > 0.9998.
//! "Relative error" of an element is `|q8 - f32| / max |f32| of its reference row` (error relative to the scale of the row): a plain
//! elementwise `|q8 - f32| / |f32|` is unbounded for outputs near zero (any absolute error divided by ~0; it is printed, not asserted).
//!
//! Run: `./run_qwen3_container.sh gate 3` (or `cargo test --release -p qwen3-emb --test kernels_gate -- --nocapture`).
//! The second test (`#[ignore]`d, needs the artifacts) checks the mmap loader against `oracle.bin`.

use std::path::PathBuf;

use qwen3_emb::container::Container;
use qwen3_emb::model::ModelFile;
use qwen3_emb_core::kernels::{dequantize_row_q8_0, matmul_q8_0, quantize_row_q8_0};
use qwen3_emb_core::q8::BlockQ8_0;

const M: usize = 64;
const K: usize = 1024;
const N: usize = 3072;
const ZERO: BlockQ8_0 = BlockQ8_0 { d: 0, qs: [0; 32] };

/// xorshift64* stream of uniform values in (0, 1).
fn uniform(seed: u64, count: usize) -> Vec<f32> {
    let step = |s: u64| {
        let s = s ^ (s >> 12);
        let s = s ^ (s << 25);
        s ^ (s >> 27)
    };
    std::iter::successors(Some(step(seed)), |s| Some(step(*s)))
        .take(count)
        .map(|s| ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 + 0.5) / (1u64 << 24) as f32)
        .collect()
}

/// `count` standard normal values (Box-Muller) scaled by `sigma`.
fn gaussian(seed: u64, count: usize, sigma: f32) -> Vec<f32> {
    let u = uniform(seed, count * 2);
    u.chunks_exact(2).map(|p| sigma * (-2.0 * p[0].ln()).sqrt() * (std::f32::consts::TAU * p[1]).cos()).collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
    let norm = |v: &[f32]| v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    dot / (norm(a) * norm(b))
}

fn quantized(values: &[f32]) -> Vec<BlockQ8_0> {
    let mut blocks = vec![ZERO; values.len() / 32];
    quantize_row_q8_0(values, &mut blocks).unwrap();
    blocks
}

#[test]
fn q8_matmul_matches_f32_reference() {
    // a few outlier activations (x8), as real hidden states have
    let x: Vec<f32> = gaussian(1, M * K, 1.0).iter().enumerate().map(|(i, v)| if i % 997 == 0 { v * 8.0 } else { *v }).collect();
    let w = gaussian(2, N * K, 0.02);

    let reference: Vec<f32> = (0..M)
        .flat_map(|i| {
            let (x, w) = (&x, &w);
            (0..N).map(move |j| x[i * K..(i + 1) * K].iter().zip(&w[j * K..(j + 1) * K]).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32)
        })
        .collect();

    let mut out = vec![0.0f32; M * N];
    matmul_q8_0(&quantized(&x), &quantized(&w), K, &mut out).unwrap();

    let (mut max_rel, mut max_rel_plain, mut min_cos) = (0.0f64, 0.0f64, 1.0f64);
    (0..M).for_each(|i| {
        let (got, want) = (&out[i * N..(i + 1) * N], &reference[i * N..(i + 1) * N]);
        let row_max = want.iter().fold(0.0f64, |m, v| m.max(v.abs() as f64));
        got.iter().zip(want).for_each(|(g, r)| {
            let err = (*g as f64 - *r as f64).abs();
            max_rel = max_rel.max(err / row_max);
            max_rel_plain = max_rel_plain.max(err / r.abs() as f64);
        });
        min_cos = min_cos.min(cosine(got, want));
    });
    eprintln!("phase 3 gate: max relative error {:.4}% (relative to the row max; plain elementwise {:.1}%), min row cosine {:.6}", max_rel * 100.0, max_rel_plain * 100.0, min_cos);
    assert!(max_rel < 0.015, "max relative error {max_rel} >= 1.5%");
    assert!(min_cos > 0.9998, "min row cosine {min_cos} <= 0.9998");
}

fn artifacts() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("artifacts")
}

#[test]
#[ignore = "needs artifacts/qwen3-emb-0.6b-q8.bin and oracle.bin"]
fn mmap_loader_reads_the_model() {
    let model = ModelFile::open(&artifacts().join("qwen3-emb-0.6b-q8.bin")).expect("run: ./run_qwen3_container.sh quantize");
    let embed = model.q8_matrix("embed_tokens.weight").unwrap();
    assert_eq!((embed.rows, embed.cols), (151_669, 1024));
    let q = model.q8_matrix("layers.0.self_attn.q_proj.weight").unwrap();
    assert_eq!((q.rows, q.cols), (2048, 1024));
    let norm = model.f32_vector("layers.27.post_attention_layernorm.weight").unwrap();
    assert_eq!(norm.len(), 1024);
    assert!(norm.iter().all(|v| v.is_finite()));

    // dequantized embed_tokens rows of case 0 against the oracle (float32 copy of the BF16 lookup)
    let bytes = std::fs::read(artifacts().join("oracle.bin")).unwrap();
    let oracle = Container::parse(&bytes, b"QW3ORACL").unwrap();
    let ids = oracle.tensor_u32("case0.token_ids").unwrap();
    let want: Vec<f32> = oracle.tensor_bytes("case0.embed_tokens").unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let min_cos = ids
        .iter()
        .enumerate()
        .map(|(t, id)| {
            let mut row = vec![0.0f32; 1024];
            dequantize_row_q8_0(embed.row(*id as usize), &mut row).unwrap();
            cosine(&row, &want[t * 1024..(t + 1) * 1024])
        })
        .fold(1.0, f64::min);
    eprintln!("mmap loader: min cosine of dequantized embed_tokens rows vs oracle: {min_cos:.6}");
    assert!(min_cos > 0.9999);
}
