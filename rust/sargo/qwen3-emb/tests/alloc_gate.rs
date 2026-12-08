//! Phase 6 gate, part 1: 0 heap allocations per `embed()` after the `Embedder` (the `Workspace` arena) is built.
//! A counting global allocator counts every allocation of every thread (the pool workers included) between two points. It is its own
//! test binary so no other test allocates meanwhile. Needs the artifacts: `#[ignore]`d in a plain `cargo test`.
//! Run: `./run_qwen3_container.sh gate 6`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use qwen3_emb::embedder::Embedder;
use qwen3_emb::exec;
use qwen3_emb::model::ModelFile;
use qwen3_emb_core::model::ActMode;
use qwen3_emb_core::{HIDDEN, VOCAB};

struct Counting;

static ALLOCS: AtomicU64 = AtomicU64::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::SeqCst);
        System.alloc(layout)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::SeqCst);
        System.realloc(ptr, layout, new_size)
    }
}

#[global_allocator]
static A: Counting = Counting;

fn ids(t: usize, seed: u64) -> Vec<u32> {
    (0..t as u64).map(|i| (((i + seed) * 7919 + 13) * 2654435761 % VOCAB as u64) as u32).collect()
}

#[test]
#[ignore = "needs artifacts/qwen3-emb-0.6b-q8.bin"]
fn steady_state_embed_makes_no_heap_allocation() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("artifacts/qwen3-emb-0.6b-q8.bin");
    let model_file = ModelFile::open(&path).expect("run: ./run_qwen3_container.sh quantize");
    let loaded = model_file.load().unwrap();
    let mut engine = Embedder::new(loaded.weights(), 128, ActMode::Q8, exec::best()).unwrap();
    // inputs and output buffers are made before the counting starts: they belong to the caller
    let (a, b, c) = (ids(64, 1), ids(100, 2), ids(5, 3));
    let batch: [&[u32]; 3] = [&a, &b, &c];
    let (mut one, mut many) = (vec![0.0f32; HIDDEN], vec![0.0f32; 3 * 256]);
    engine.embed(&a, &mut one).unwrap(); // warm-up: starts the pool workers (their first call is not steady state)
    let before = ALLOCS.load(Ordering::SeqCst);
    (0..5).for_each(|_| engine.embed(&b, &mut one).unwrap());
    engine.embed_batch(&batch, &mut many).unwrap();
    let n = ALLOCS.load(Ordering::SeqCst) - before;
    eprintln!("heap allocations in 5 embed() + 1 embed_batch(3) after init: {n}");
    assert_eq!(n, 0, "steady-state embed() allocated {n} times");
}
