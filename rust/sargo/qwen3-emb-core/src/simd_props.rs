//! Phase 5 gate, part 1: property tests (`proptest`) of every SIMD level this CPU has against the scalar kernels, on normal and
//! outlier-heavy random inputs (activations ~ N(0, 1)-like with 5% outliers x8, weights ~ 0.02-scale, as in the phase 3 gate).
//! Pass criterion: `vec_dot_q8_0` max absolute delta < 1e-5. Run: `cargo test -p qwen3-emb-core simd_props`.

use std::vec::Vec;

use proptest::prelude::*;

use crate::isa::{Exec, Isa, IsaKind, Parallel};
use crate::kernels::*;
use crate::q8::BlockQ8_0;

const EMPTY: BlockQ8_0 = BlockQ8_0 { d: 0, qs: [0; 32] };

/// Thread-per-task executor for the tests (the real pool is in the `std` crate).
struct Threads;

impl Parallel for Threads {
    fn threads(&self) -> usize {
        4
    }

    fn run(&self, tasks: usize, task: &(dyn Fn(usize) + Sync)) {
        std::thread::scope(|s| (0..tasks).for_each(|i| drop(s.spawn(move || task(i)))));
    }
}

fn levels() -> Vec<Isa> {
    Isa::all_supported().filter(|i| i.kind() != IsaKind::Scalar).collect()
}

fn activations(n: usize) -> impl Strategy<Value = Vec<f32>> {
    prop::collection::vec(prop_oneof![19 => -3.0f32..3.0, 1 => -24.0f32..24.0, 1 => Just(0.0f32)], n)
}

fn weights(n: usize) -> impl Strategy<Value = Vec<f32>> {
    prop::collection::vec(prop_oneof![19 => -0.06f32..0.06, 1 => Just(0.0f32)], n)
}

fn quantized(x: &[f32]) -> Vec<BlockQ8_0> {
    let mut b = std::vec![EMPTY; x.len() / 32];
    quantize_row_q8_0(x, &mut b).unwrap();
    b
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(300))]

    #[test]
    fn quantize_is_bit_identical(kb in 1usize..40, x in activations(32 * 40), grid in any::<bool>()) {
        // `grid`: values on a coarse grid, so the quotients hit exact .5 ties
        let x: Vec<f32> = x[..32 * kb].iter().map(|v| if grid { (v * 2.0).round() / 2.0 } else { *v }).collect();
        let want = quantized(&x);
        for isa in levels() {
            let mut got = std::vec![EMPTY; kb];
            quantize_row_q8_0_with(isa, &x, &mut got).unwrap();
            prop_assert_eq!(&got, &want, "{:?}", isa);
        }
    }

    #[test]
    fn vec_dot_delta_below_1e5(kb in 1usize..65, x in activations(32 * 64), w in weights(32 * 64)) {
        let (xb, wb) = (quantized(&x[..32 * kb]), quantized(&w[..32 * kb]));
        let want = vec_dot_q8_0(&xb, &wb);
        for isa in levels() {
            let got = vec_dot_q8_0_with(isa, &xb, &wb);
            prop_assert!((got - want).abs() < 1e-5, "{:?}: {} vs {}", isa, got, want);
        }
    }

    #[test]
    fn matmul_tiles_and_threads_match_scalar(m in 1usize..42, n in 1usize..40, kb in 1usize..9, seed in any::<u32>()) {
        let k = kb * 32;
        let gen = |len: usize, amp: f32, salt: u32| -> Vec<f32> {
            (0..len).map(|i| (((i as u32).wrapping_mul(2654435761).wrapping_add(seed ^ salt) >> 8) % 2001) as f32 / 1000.0 - 1.0).map(|v| v * amp).collect()
        };
        let (xb, wb) = (quantized(&gen(m * k, 3.0, 1)), quantized(&gen(n * k, 0.06, 2)));
        let mut want = std::vec![0.0f32; m * n];
        matmul_q8_0(&xb, &wb, k, &mut want).unwrap();
        for isa in levels().into_iter().chain([Isa::SCALAR]) {
            let mut got = std::vec![f32::NAN; m * n];
            matmul_q8_0_with(&Exec::new(isa, &Threads), &xb, &wb, k, &mut got).unwrap();
            prop_assert!(got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-5), "{:?}", isa);
        }
    }

    #[test]
    fn rms_norm_matches(n in 1usize..300, x in activations(300), w in prop::collection::vec(0.1f32..3.0, 300)) {
        prop_assume!(x[..n].iter().any(|v| *v != 0.0));
        let mut want = std::vec![0.0f32; n];
        rms_norm_default(&x[..n], &w[..n], &mut want).unwrap();
        for isa in levels() {
            let mut got = std::vec![0.0f32; n];
            rms_norm_default_with(isa, &x[..n], &w[..n], &mut got).unwrap();
            prop_assert!(got.iter().zip(&want).all(|(a, b)| (a - b).abs() <= 1e-5 * b.abs().max(1.0)), "{:?}", isa);
        }
    }

    #[test]
    fn swiglu_matches(n in 1usize..200, g in prop::collection::vec(prop_oneof![-12.0f32..12.0, -90.0f32..90.0], 200), u in activations(200)) {
        let mut want = std::vec![0.0f32; n];
        swiglu(&g[..n], &u[..n], &mut want).unwrap();
        for isa in levels() {
            let mut got = std::vec![0.0f32; n];
            swiglu_with(isa, &g[..n], &u[..n], &mut got).unwrap();
            prop_assert!(got.iter().zip(&want).all(|(a, b)| (a - b).abs() <= 2e-6 * b.abs().max(1e-3)), "{:?}", isa);
        }
    }

    #[test]
    fn attention_primitives_match(n in 1usize..140, a in activations(140), b in activations(140), alpha in -2.0f32..2.0) {
        let scores: Vec<f32> = a[..n].to_vec();
        let max = scores.iter().fold(f32::MIN, |m, v| m.max(*v));
        let (mut want_s, mut want_o) = (scores.clone(), b[..n].to_vec());
        let want_sum = exp_sub_sum_with(Isa::SCALAR, &mut want_s, max);
        let want_dot = dot_f32_with(Isa::SCALAR, &a[..n], &b[..n]);
        axpy_f32_with(Isa::SCALAR, alpha, &a[..n], &mut want_o);
        for isa in levels() {
            let (mut s, mut o) = (scores.clone(), b[..n].to_vec());
            let sum = exp_sub_sum_with(isa, &mut s, max);
            prop_assert!((sum - want_sum).abs() <= 1e-5 * want_sum, "{:?} exp sum", isa);
            prop_assert!(s.iter().zip(&want_s).all(|(x, y)| (x - y).abs() <= 1e-6), "{:?} exp", isa);
            let mag: f32 = a[..n].iter().zip(&b[..n]).map(|(x, y)| (x * y).abs()).sum();
            prop_assert!((dot_f32_with(isa, &a[..n], &b[..n]) - want_dot).abs() <= 1e-6 * mag + 1e-5, "{:?} dot", isa);
            axpy_f32_with(isa, alpha, &a[..n], &mut o);
            prop_assert!(o.iter().zip(&want_o).all(|(x, y)| (x - y).abs() <= 1e-5), "{:?} axpy", isa);
        }
    }

    #[test]
    fn strided_block_primitives_match(n in 1usize..70, d in prop::sample::select(std::vec![64usize, 128]), pad in 0usize..5, q in activations(128), buf in activations(11200), p in prop::collection::vec(0.0f32..1.0, 70)) {
        let stride = d + pad * 8;
        let (mut want_s, mut want_a) = (std::vec![0.0f32; n], std::vec![0.5f32; d]);
        dots_f32_with(Isa::SCALAR, &q[..d], &buf, stride, &mut want_s).unwrap();
        weighted_sum_f32_with(Isa::SCALAR, &p[..n], &buf, stride, &mut want_a).unwrap();
        for isa in levels() {
            let (mut s, mut a) = (std::vec![0.0f32; n], std::vec![0.5f32; d]);
            dots_f32_with(isa, &q[..d], &buf, stride, &mut s).unwrap();
            weighted_sum_f32_with(isa, &p[..n], &buf, stride, &mut a).unwrap();
            prop_assert!(s.iter().zip(&want_s).all(|(x, y)| (x - y).abs() <= 1e-2), "{:?} dots", isa);
            prop_assert!(a.iter().zip(&want_a).all(|(x, y)| (x - y).abs() <= 2e-3), "{:?} weighted sum", isa);
        }
    }
}

#[test]
fn each_level_is_tested_here() {
    // not a gate, only shows in `--nocapture` which levels this machine exercised
    std::eprintln!("simd levels under test: {:?}", levels().iter().map(|i| i.kind()).collect::<Vec<_>>());
}
