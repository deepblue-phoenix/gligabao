//! The thread pool side of the engine (phase 5): `rayon` as the core's `Parallel`, and the best `Exec` (instruction set + threads) of this CPU.

use qwen3_emb_core::isa::{Exec, Isa, Parallel};
use rayon::prelude::*;

/// The global `rayon` pool (`RAYON_NUM_THREADS` sets its size).
pub struct RayonPar;

impl Parallel for RayonPar {
    fn threads(&self) -> usize {
        rayon::current_num_threads()
    }

    fn run(&self, tasks: usize, task: &(dyn Fn(usize) + Sync)) {
        (0..tasks).into_par_iter().for_each(task)
    }
}

static POOL: RayonPar = RayonPar;

/// The best instruction set level of this CPU on all `rayon` threads.
pub fn best() -> Exec<'static> {
    Exec::new(Isa::detect(), &POOL)
}

/// The given level on all `rayon` threads.
pub fn with_isa(isa: Isa) -> Exec<'static> {
    Exec::new(isa, &POOL)
}
