//! CPU feature levels (x86-64 only for now) and the execution context of the kernels (phase 5).
//!
//! `Isa` is the instruction set a kernel runs with. It can only be built through `Isa::new` / `Isa::detect`, which check the CPU, so a value of
//! this type is the proof that the `unsafe` SIMD kernels of that level are valid on this machine. `Exec` bundles an `Isa` with a `Parallel`
//! (the thread pool lives in the `std` crate; the core only knows this trait), and is the only "hidden state" of the engine: it is
//! passed explicitly (`Workspace::with_exec`).

/// Instruction set levels, weakest first. Every level above `Scalar` implies the ones before it (on the CPUs that exist).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum IsaKind {
    /// Portable Rust, the reference of every kernel.
    Scalar,
    /// `ssse3` + `sse4.1`: 128-bit integer dot products (`pmaddubsw`), `roundps`. Every x86-64 CPU since ~2008.
    Sse41,
    /// `avx2` + `fma` + `f16c`: 256-bit. AMD EPYC (EC2 `t3a`, `m5a`, ...), Intel Haswell and later.
    Avx2,
    /// `avx2` level + `avx512f/bw/vl` + `avx512vnni`: `vpdpbusd` int8 dot products (256-bit vectors). Intel Cascade Lake and later (EC2 `t3`, `m5`, `c5`, ...).
    Avx512Vnni,
}

/// A checked instruction set level, see the module docs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Isa(IsaKind);

/// All levels, best first.
const BEST_FIRST: [IsaKind; 4] = [IsaKind::Avx512Vnni, IsaKind::Avx2, IsaKind::Sse41, IsaKind::Scalar];

/// Is one named CPU feature available: compiled in (`-C target-feature`) or, with the `detect` feature, found at run time.
macro_rules! has {
    ($name:tt) => {{
        #[cfg(all(target_arch = "x86_64", any(feature = "detect", test)))]
        let rt = std::is_x86_feature_detected!($name);
        #[cfg(not(all(target_arch = "x86_64", any(feature = "detect", test))))]
        let rt = false;
        cfg!(target_feature = $name) || rt
    }};
}

#[cfg(target_arch = "x86_64")]
fn supported(kind: IsaKind) -> bool {
    match kind {
        IsaKind::Scalar => true,
        IsaKind::Sse41 => has!("ssse3") && has!("sse4.1"),
        IsaKind::Avx2 => has!("avx2") && has!("fma") && has!("f16c"),
        IsaKind::Avx512Vnni => supported(IsaKind::Avx2) && has!("avx512f") && has!("avx512bw") && has!("avx512vl") && has!("avx512vnni"),
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn supported(kind: IsaKind) -> bool {
    kind == IsaKind::Scalar
}

impl Isa {
    /// The scalar reference level.
    pub const SCALAR: Isa = Isa(IsaKind::Scalar);

    /// The level `kind`, or an error when this CPU (or this build, without the `detect` feature) does not have it.
    pub fn new(kind: IsaKind) -> Result<Isa, &'static str> {
        if supported(kind) {
            Ok(Isa(kind))
        } else {
            Err("isa: this CPU / build does not support the requested instruction set level")
        }
    }

    /// The best level of this CPU.
    pub fn detect() -> Isa {
        Isa(BEST_FIRST.into_iter().find(|k| supported(*k)).unwrap_or(IsaKind::Scalar))
    }

    /// Every level of this CPU, weakest first (always starts with `Scalar`); used by the tests to compare each level with the scalar one.
    pub fn all_supported() -> impl Iterator<Item = Isa> {
        BEST_FIRST.into_iter().rev().filter(|k| supported(*k)).map(Isa)
    }

    pub fn kind(self) -> IsaKind {
        self.0
    }
}

/// A fork-join executor: `run(n, task)` calls `task(0..n)` (in any order, possibly on several threads) and returns when all are done.
/// Tasks write to disjoint parts of the output (see `Shared`), so the core needs no locks and no allocation.
pub trait Parallel: Sync {
    /// Number of worker threads (a hint for the tile size; 1 for `Serial`).
    fn threads(&self) -> usize;
    fn run(&self, tasks: usize, task: &(dyn Fn(usize) + Sync));
}

/// Runs the tasks one after the other on the calling thread.
pub struct Serial;

impl Parallel for Serial {
    fn threads(&self) -> usize {
        1
    }

    fn run(&self, tasks: usize, task: &(dyn Fn(usize) + Sync)) {
        (0..tasks).for_each(task)
    }
}

static SERIAL: Serial = Serial;

/// How the kernels run: instruction set + executor.
#[derive(Clone, Copy)]
pub struct Exec<'a> {
    pub isa: Isa,
    pub par: &'a dyn Parallel,
}

impl Exec<'static> {
    /// The scalar, single-threaded reference engine.
    pub fn scalar() -> Exec<'static> {
        Exec {
            isa: Isa::SCALAR,
            par: &SERIAL,
        }
    }
}

impl<'a> Exec<'a> {
    pub fn new(isa: Isa, par: &'a dyn Parallel) -> Exec<'a> {
        Exec { isa, par }
    }
}

/// A mutable slice that parallel tasks write to at disjoint indices.
pub(crate) struct Shared<T> {
    ptr: *mut T,
    len: usize,
}

// SAFETY: `Shared` only hands out writes through `write`/`slice`, whose callers promise disjoint indices between tasks.
unsafe impl<T: Send> Sync for Shared<T> {}
unsafe impl<T: Send> Send for Shared<T> {}

impl<T: Copy> Shared<T> {
    pub(crate) fn new(s: &mut [T]) -> Shared<T> {
        Shared {
            ptr: s.as_mut_ptr(),
            len: s.len(),
        }
    }

    /// # Safety
    /// No other task writes or reads index `i` while this runs.
    pub(crate) unsafe fn write(&self, i: usize, v: T) {
        assert!(i < self.len, "Shared::write out of bounds");
        self.ptr.add(i).write(v)
    }

    /// # Safety
    /// No other task touches `start..start + n` while the returned slice lives.
    #[allow(clippy::mut_from_ref)]
    pub(crate) unsafe fn slice(&self, start: usize, n: usize) -> &mut [T] {
        assert!(start + n <= self.len, "Shared::slice out of bounds");
        core::slice::from_raw_parts_mut(self.ptr.add(start), n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_is_always_there_and_detect_is_the_best() {
        assert!(Isa::new(IsaKind::Scalar).is_ok());
        let all: std::vec::Vec<Isa> = Isa::all_supported().collect();
        assert_eq!(all[0], Isa::SCALAR);
        assert_eq!(*all.last().unwrap(), Isa::detect());
        assert!(all.windows(2).all(|w| w[0].kind() < w[1].kind()));
    }

    #[test]
    fn serial_runs_every_task_once() {
        let hits = std::sync::atomic::AtomicUsize::new(0);
        Serial.run(5, &|i| {
            hits.fetch_add(i + 1, std::sync::atomic::Ordering::Relaxed);
        });
        assert_eq!(hits.into_inner(), 15);
    }
}
