//! The thread pool side of the engine: a small persistent pool as the core's `Parallel`, and the best `Exec` (instruction set + threads) of
//! this CPU.
//!
//! Why not `rayon` (phase 5 used it): a `rayon` job injected from a non-pool thread is pushed on a `crossbeam` queue that allocates a
//! block every 63 pushes, which breaks the "0 heap allocations per `embed()`" gate of phase 6. This pool allocates only in `Pool::new`
//! (threads, shared state); `run` uses atomics, a mutex and condvars.
//!
//! One `run` at a time (calls from several threads are serialized), and a task must not call `run` of the same pool (it would deadlock).

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

use qwen3_emb_core::isa::{Exec, Isa, Parallel};

/// Spins before a worker (or the caller) parks on a condvar: the next `run` of a layer usually follows within microseconds.
const SPIN: u32 = 20_000;

/// The task of the job in progress, lifetime-erased (valid until `run` returns, see `Pool::run`).
#[derive(Clone, Copy)]
struct Job {
    task: Option<*const (dyn Fn(usize) + Sync)>,
    tasks: usize,
}

// SAFETY: the pointer is only dereferenced by `claim`ed tasks while `run` (which owns the closure) waits for them.
unsafe impl Send for Job {}

struct Shared {
    job: Mutex<Job>,
    wake: Condvar,
    done: Condvar,
    /// Generation of the published job (bumped under the `job` lock).
    generation: AtomicU64,
    /// `generation << 32 | next task index`: a claim only succeeds for the generation the claimer read, so a slow worker can never run a
    /// task of a later job with the pointer of an earlier one.
    claim: AtomicU64,
    completed: AtomicUsize,
    panicked: AtomicBool,
}

/// A persistent pool: `threads - 1` workers plus the calling thread.
pub struct Pool {
    shared: &'static Shared,
    threads: usize,
    serialize: Mutex<()>,
}

fn claim(claim: &AtomicU64, generation: u64, tasks: usize) -> Option<usize> {
    let mut cur = claim.load(Ordering::Acquire);
    loop {
        let index = (cur & 0xFFFF_FFFF) as usize;
        if cur >> 32 != generation || index >= tasks {
            return None;
        }
        match claim.compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return Some(index),
            Err(now) => cur = now,
        }
    }
}

impl Shared {
    /// Claims and runs tasks of job `generation` until none is left.
    fn work(&self, generation: u64, task: *const (dyn Fn(usize) + Sync), tasks: usize) {
        while let Some(i) = claim(&self.claim, generation, tasks) {
            // SAFETY: `i < tasks` was claimed for this generation, so `run` is still waiting and the closure is alive.
            if catch_unwind(AssertUnwindSafe(|| unsafe { (*task)(i) })).is_err() {
                self.panicked.store(true, Ordering::SeqCst);
            }
            if self.completed.fetch_add(1, Ordering::AcqRel) + 1 == tasks {
                drop(self.job.lock().unwrap());
                self.done.notify_all();
            }
        }
    }

    fn worker(&self) {
        let mut seen = 0;
        loop {
            (0..SPIN).take_while(|_| self.generation.load(Ordering::Acquire) == seen).for_each(|_| std::hint::spin_loop());
            let (generation, job) = {
                let mut guard = self.job.lock().unwrap();
                while self.generation.load(Ordering::Acquire) == seen {
                    guard = self.wake.wait(guard).unwrap();
                }
                (self.generation.load(Ordering::Acquire), *guard)
            };
            seen = generation;
            if let Some(task) = job.task {
                self.work(generation, task, job.tasks);
            }
        }
    }
}

impl Pool {
    /// Starts `threads - 1` workers (they live until the process ends).
    pub fn new(threads: usize) -> Pool {
        let threads = threads.max(1);
        let shared: &'static Shared = Box::leak(Box::new(Shared {
            job: Mutex::new(Job { task: None, tasks: 0 }),
            wake: Condvar::new(),
            done: Condvar::new(),
            generation: AtomicU64::new(0),
            claim: AtomicU64::new(0),
            completed: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
        }));
        (1..threads).for_each(|i| {
            std::thread::Builder::new().name(format!("qwen3-emb-{i}")).spawn(move || shared.worker()).expect("qwen3-emb: cannot start a worker thread");
        });
        Pool {
            shared,
            threads,
            serialize: Mutex::new(()),
        }
    }
}

impl Parallel for Pool {
    fn threads(&self) -> usize {
        self.threads
    }

    fn run(&self, tasks: usize, task: &(dyn Fn(usize) + Sync)) {
        if tasks <= 1 || self.threads == 1 {
            return (0..tasks).for_each(task);
        }
        let _one_at_a_time = self.serialize.lock().unwrap();
        let s = self.shared;
        // SAFETY: only the lifetime is erased; this function does not return before `completed == tasks`, and after that no worker
        // can claim a task of this generation, so the pointer is never used after the closure is gone.
        let ptr: *const (dyn Fn(usize) + Sync) = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), &'static (dyn Fn(usize) + Sync)>(task) };
        let generation = {
            let mut guard = s.job.lock().unwrap();
            let generation = s.generation.load(Ordering::Relaxed) + 1;
            s.completed.store(0, Ordering::Relaxed);
            s.panicked.store(false, Ordering::Relaxed);
            s.claim.store(generation << 32, Ordering::Release);
            *guard = Job { task: Some(ptr), tasks };
            s.generation.store(generation, Ordering::Release);
            generation
        };
        s.wake.notify_all();
        s.work(generation, ptr, tasks);
        (0..SPIN).take_while(|_| s.completed.load(Ordering::Acquire) < tasks).for_each(|_| std::hint::spin_loop());
        let mut guard = s.job.lock().unwrap();
        while s.completed.load(Ordering::Acquire) < tasks {
            guard = s.done.wait(guard).unwrap();
        }
        *guard = Job { task: None, tasks: 0 };
        drop(guard);
        if s.panicked.load(Ordering::SeqCst) {
            panic!("qwen3-emb: a parallel task panicked");
        }
    }
}

/// Threads of the global pool: `QWEN3_THREADS`, else the available parallelism.
fn configured_threads() -> usize {
    std::env::var("QWEN3_THREADS").ok().and_then(|s| s.parse().ok()).unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
}

/// The global pool, started on first use.
pub fn pool() -> &'static Pool {
    static POOL: OnceLock<Pool> = OnceLock::new();
    POOL.get_or_init(|| Pool::new(configured_threads()))
}

/// The best instruction set level of this CPU on all threads of the global pool.
pub fn best() -> Exec<'static> {
    Exec::new(Isa::detect(), pool())
}

/// The given level on all threads of the global pool.
pub fn with_isa(isa: Isa) -> Exec<'static> {
    Exec::new(isa, pool())
}
