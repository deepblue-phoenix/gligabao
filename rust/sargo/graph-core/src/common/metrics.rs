//! What the models' metrics share: the clock, and the streaming statistics of a gradient. The counters of a model are in its own
//! `metrics.rs` (`gcnii::Metrics`, `graphgps::Metrics`).
//!
//! Rules every model follows:
//!   - Metrics are off unless the caller turns them on (`Workspace::enable_metrics`): a workspace without them pays one `Option` check
//!     per pass (encode, backward), nothing else.
//!   - Nothing is ever recorded inside a loop or a kernel. Counters (FLOPs, nodes, edges) are computed from the shapes at the start or the
//!     end of a pass; the gradient statistics are one sweep over a finished gradient, after the backward loops.
//!   - Time comes from a function the embedder gives (`Clock`); the crate is `no_std` and has no clock of its own. Without a clock
//!     there is no timing, and no clock call.

/// A monotonic clock in nanoseconds, given by the embedder (a plain function pointer: no allocation, no state in the crate).
pub type Clock = fn() -> u64;

/// The time now, only if metrics are `on` and there is a clock.
pub fn tick(on: bool, clock: Option<Clock>) -> Option<u64> {
    clock.filter(|_| on).map(|now| now())
}

/// Nanoseconds since `start` (a `tick`); 0 when there was no tick.
pub fn since(clock: Option<Clock>, start: Option<u64>) -> u64 {
    match (clock, start) {
        (Some(now), Some(t0)) => now().saturating_sub(t0),
        _ => 0,
    }
}

/// Streaming statistics of the values of one or more gradient tensors: enough to derive the mean, the L2 norm and the RMS, and to merge
/// (add) with another. Non finite values are counted, not summed.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GradStat {
    /// Finite values seen.
    pub count: u64,
    pub sum: f64,
    pub sum_sq: f64,
    pub max_abs: f32,
    /// NaN and infinite values seen.
    pub non_finite: u64,
}

impl GradStat {
    /// The statistics of `g`: one sweep.
    pub fn of(g: &[f32]) -> GradStat {
        g.iter().fold(GradStat::default(), |s, &v| {
            if v.is_finite() {
                GradStat {
                    count: s.count + 1,
                    sum: s.sum + v as f64,
                    sum_sq: s.sum_sq + (v as f64) * (v as f64),
                    max_abs: if libm::fabsf(v) > s.max_abs { libm::fabsf(v) } else { s.max_abs },
                    non_finite: s.non_finite,
                }
            } else {
                GradStat { non_finite: s.non_finite + 1, ..s }
            }
        })
    }

    /// The statistics of the values of both.
    pub fn merge(self, o: GradStat) -> GradStat {
        GradStat {
            count: self.count + o.count,
            sum: self.sum + o.sum,
            sum_sq: self.sum_sq + o.sum_sq,
            max_abs: if o.max_abs > self.max_abs { o.max_abs } else { self.max_abs },
            non_finite: self.non_finite + o.non_finite,
        }
    }

    /// The mean of the values (0 if none).
    pub fn mean(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            self.sum / self.count as f64
        }
    }

    /// The L2 norm of the values.
    pub fn l2(&self) -> f64 {
        libm::sqrt(self.sum_sq)
    }

    /// The root of the mean square (0 if none).
    pub fn rms(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            libm::sqrt(self.sum_sq / self.count as f64)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stats_of_a_gradient() {
        let s = GradStat::of(&[1.0, -3.0, f32::NAN, 2.0]);
        assert_eq!((s.count, s.non_finite, s.max_abs), (3, 1, 3.0));
        assert!((s.mean() - 0.0).abs() < 1e-12);
        assert!((s.l2() - libm::sqrt(14.0)).abs() < 1e-12);
    }

    #[test]
    fn merge_equals_the_stats_of_the_concatenation() {
        let (a, b) = ([1.0, 2.0], [-4.0, 0.5, 3.0]);
        let both = [1.0, 2.0, -4.0, 0.5, 3.0];
        assert_eq!(GradStat::of(&a).merge(GradStat::of(&b)), GradStat::of(&both));
    }

    #[test]
    fn tick_needs_both_the_switch_and_the_clock() {
        fn clock() -> u64 {
            7
        }
        assert_eq!(tick(true, Some(clock)), Some(7));
        assert_eq!(tick(false, Some(clock)), None);
        assert_eq!(tick(true, None), None);
        assert_eq!(since(Some(clock), None), 0);
    }
}
