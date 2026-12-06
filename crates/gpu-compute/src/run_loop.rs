//! C-183 G1 — the **long training loop** of a Kronos lab run, without a clock of its own (`docs/C-183_G1_BUCLA_LUNGA.md`).
//!
//! The specification is Kronos's loop (`cyberspace/module/model_trepte.py`: `bucla`, `rata_dupa_ceas`,
//! `secunde_bucati`), read as a specification; this code is ours. The caller (the OS) owns the clock and the board:
//! it asks [`LongRun::next`] with the seconds since the start, runs the optimizer step it is told to (with
//! [`LongRun::next`]'s rate written into `AdamW::lr` before the step's launch list is built), and reports the step's
//! loss and gradient norm to [`LongRun::after_step`]. Nothing here touches a device.
//!
//! The same decisions as Kronos, in the same order:
//! 1. before a step: stop when `now ≥ budget` or when `max_steps` (if not 0) steps are done;
//! 2. the phase: patches while `now < patch_seconds` (0 = no patch phase), otherwise tokens;
//! 3. the rate after the clock ([`ClockLr::at`]), in f64 with Python's `min` / `max`;
//! 4. after a step: the step counts; a loss that is not finite stops the run (after a last snapshot); otherwise a
//!    snapshot every `signal_every_s` seconds (the mean of the losses since the previous one);
//! 5. at the end, when nothing stopped the run and losses are left over, one last snapshot.

use alloc::string::String;

pub use crate::run_recipe::KronosArgs;

/// The learning rate after the clock: linear warm-up from 0 over `warmup_s`, constant, linear cool-down to 0 over the
/// last `cooldown_s` seconds of the budget (`rata_dupa_ceas`). 0 seconds = that part is absent.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClockLr {
    /// The peak rate (`rata_invatare`).
    pub peak: f64,
    pub warmup_s: f64,
    pub cooldown_s: f64,
}

/// Python's `min(a, b)`: `a` unless `b < a`.
fn py_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

impl ClockLr {
    /// The rate at `now` seconds of a run of `budget_s` seconds — the same f64 operations as Kronos's
    /// `rata_dupa_ceas`, so the same bits.
    pub fn at(&self, now: f64, budget_s: f64) -> f64 {
        let mut f = 1.0f64;
        if self.warmup_s > 0.0 {
            f = py_min(f, now / self.warmup_s);
        }
        if self.cooldown_s > 0.0 {
            f = py_min(f, (budget_s - now) / self.cooldown_s);
        }
        // Python's max(0.0, f): 0.0 unless f > 0.0.
        self.peak * if f > 0.0 { f } else { 0.0 }
    }
}

/// The two phases of a Kronos lab run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// Patch-level training (`bucati`, recipe 1, K > 1): G2, not in the engine yet.
    Patches,
    /// The ordinary next-token phase (`simboluri`).
    Tokens,
}

/// The settings of one run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RunConfig {
    pub budget_s: f64,
    /// 0 = no limit (`pasi_max`).
    pub max_steps: u64,
    pub lr: ClockLr,
    /// Seconds of the patch phase from the start: `min(minute_bucati · 60, budget)` when K > 1, else 0
    /// ([`RunConfig::patch_seconds`]).
    pub patch_s: f64,
    /// Micro-batches per optimizer step (`adunare_loturi`).
    pub micro: u64,
    /// Rows per micro-batch (`lot`).
    pub batch: u64,
    /// Context (`context`): the symbols a row counts for, in both phases (as Kronos counts them).
    pub ctx: u64,
    /// Seconds between snapshots (`secunde_intre_semnale`, 60 in the lab; 0 = after every step).
    pub signal_every_s: f64,
}

impl RunConfig {
    /// `secunde_bucati`: `min(minutes · 60, budget)` when `k > 1`, else 0.
    pub fn patch_seconds(patch_minutes: f64, k: u64, budget_s: f64) -> f64 {
        if k > 1 {
            py_min(patch_minutes * 60.0, budget_s)
        } else {
            0.0
        }
    }

    /// Symbols one optimizer step counts (`adunare_loturi · lot · context`).
    pub fn symbols_per_step(&self) -> u64 {
        self.micro * self.batch * self.ctx
    }
}

/// Why a run stopped.
#[derive(Clone, Debug, PartialEq)]
pub enum StopReason {
    /// `now ≥ budget` before a step.
    Budget,
    /// `max_steps` steps done.
    MaxSteps,
    /// The loss of step `step` (1, 2, …) was NaN or ±inf.
    NotFinite { step: u64, phase: Phase },
    /// The caller's guard (temperature, memory, a person): its own words.
    Guard(String),
}

/// What Kronos's `stare(...)` reports, with the same meaning.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Snapshot {
    pub seconds: f64,
    pub phase: Phase,
    pub steps: u64,
    pub lr: f64,
    pub steps_patches: u64,
    pub steps_tokens: u64,
    pub symbols_seen: u64,
    /// Mean of the step losses since the previous snapshot (NaN when there are none).
    pub loss: f64,
    pub last_loss: f32,
    pub last_grad_norm: f32,
}

/// The answer of [`LongRun::next`].
#[derive(Clone, Debug, PartialEq)]
pub enum Next {
    /// Run optimizer step `step` (1, 2, …) of `phase` with rate `lr` (written into `AdamW::lr` first).
    Step {
        step: u64,
        lr: f64,
        phase: Phase,
    },
    Stop(StopReason),
}

/// The answer of [`LongRun::after_step`].
#[derive(Clone, Debug, PartialEq)]
pub enum After {
    Continue,
    /// A snapshot is due (write the `progres.csv` row; the guard may then call [`LongRun::stop_guard`]).
    Signal(Snapshot),
    /// The run stopped on this step; the snapshot is the last one.
    Stop(StopReason, Snapshot),
}

/// Steps, symbols and seconds of one phase.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PhaseStats {
    pub steps: u64,
    pub symbols: u64,
    /// Seconds from each step's start (the `now` given to [`LongRun::next`]) to its report.
    pub seconds: f64,
}

/// The run's result (Kronos's `bucla` return value).
#[derive(Clone, Debug, PartialEq)]
pub struct Summary {
    pub steps: u64,
    pub seconds: f64,
    pub patches: PhaseStats,
    pub tokens: PhaseStats,
    pub symbols_seen: u64,
    pub final_loss: f32,
    pub final_lr: f64,
    pub stopped: Option<StopReason>,
    /// The last snapshot of a run that ended normally with unreported losses.
    pub final_signal: Option<Snapshot>,
}

/// The loop's state.
#[derive(Clone, Debug)]
pub struct LongRun {
    cfg: RunConfig,
    steps: u64,
    patches: PhaseStats,
    tokens: PhaseStats,
    recent_sum: f64,
    recent_n: u64,
    last_loss: f32,
    last_norm: f32,
    lr: f64,
    phase: Phase,
    next_signal: f64,
    /// The step handed out by `next` and not reported yet: (start seconds, phase).
    open: Option<(f64, Phase)>,
    stopped: Option<StopReason>,
}

impl LongRun {
    pub fn new(cfg: RunConfig) -> Self {
        Self {
            cfg,
            steps: 0,
            patches: PhaseStats::default(),
            tokens: PhaseStats::default(),
            recent_sum: 0.0,
            recent_n: 0,
            last_loss: f32::NAN,
            last_norm: f32::NAN,
            lr: cfg.lr.peak,
            phase: if cfg.patch_s > 0.0 {
                Phase::Patches
            } else {
                Phase::Tokens
            },
            next_signal: cfg.signal_every_s,
            open: None,
            stopped: None,
        }
    }

    pub fn config(&self) -> &RunConfig {
        &self.cfg
    }

    /// Optimizer steps done.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// The reason the run stopped, once it has.
    pub fn stopped(&self) -> Option<&StopReason> {
        self.stopped.as_ref()
    }

    /// What to do at `now` seconds since the start. Asking again before [`LongRun::after_step`] hands out the same
    /// step (with the rate of the first ask).
    pub fn next(&mut self, now: f64) -> Next {
        if let Some(r) = &self.stopped {
            return Next::Stop(r.clone());
        }
        if let Some((_, phase)) = self.open {
            return Next::Step {
                step: self.steps + 1,
                lr: self.lr,
                phase,
            };
        }
        if now >= self.cfg.budget_s || now.is_nan() {
            self.stopped = Some(StopReason::Budget);
            return Next::Stop(StopReason::Budget);
        }
        if self.cfg.max_steps != 0 && self.steps >= self.cfg.max_steps {
            self.stopped = Some(StopReason::MaxSteps);
            return Next::Stop(StopReason::MaxSteps);
        }
        let phase = if now < self.cfg.patch_s {
            Phase::Patches
        } else {
            Phase::Tokens
        };
        self.phase = phase;
        self.lr = self.cfg.lr.at(now, self.cfg.budget_s);
        self.open = Some((now, phase));
        Next::Step {
            step: self.steps + 1,
            lr: self.lr,
            phase,
        }
    }

    fn snapshot(&self, seconds: f64) -> Snapshot {
        Snapshot {
            seconds,
            phase: self.phase,
            steps: self.steps,
            lr: self.lr,
            steps_patches: self.patches.steps,
            steps_tokens: self.tokens.steps,
            symbols_seen: self.patches.symbols + self.tokens.symbols,
            loss: if self.recent_n > 0 {
                self.recent_sum / self.recent_n as f64
            } else {
                f64::NAN
            },
            last_loss: self.last_loss,
            last_grad_norm: self.last_norm,
        }
    }

    /// The report of the step [`LongRun::next`] handed out: its mean loss (over the micro-batches), its gradient norm
    /// (before clipping) and the seconds since the start after it. Without an open step: an error, nothing changes.
    pub fn after_step(
        &mut self,
        loss: f32,
        grad_norm: f32,
        now: f64,
    ) -> Result<After, &'static str> {
        let Some((start, phase)) = self.open.take() else {
            return Err("bucla: niciun pas deschis");
        };
        self.steps += 1;
        let per = self.cfg.symbols_per_step();
        let st = match phase {
            Phase::Patches => &mut self.patches,
            Phase::Tokens => &mut self.tokens,
        };
        st.steps += 1;
        st.symbols += per;
        st.seconds += now - start;
        self.last_loss = loss;
        self.last_norm = grad_norm;
        self.recent_sum += loss as f64;
        self.recent_n += 1;
        if !loss.is_finite() {
            let r = StopReason::NotFinite {
                step: self.steps,
                phase,
            };
            self.stopped = Some(r.clone());
            return Ok(After::Stop(r, self.snapshot(now)));
        }
        if now >= self.next_signal {
            let s = self.snapshot(now);
            self.recent_sum = 0.0;
            self.recent_n = 0;
            let every = self.cfg.signal_every_s;
            if every > 0.0 {
                self.next_signal += every;
                while self.next_signal <= now {
                    self.next_signal += every;
                }
            }
            return Ok(After::Signal(s));
        }
        Ok(After::Continue)
    }

    /// The caller's guard stops the run (Kronos: `la_fiecare` returned a reason). The next [`LongRun::next`] answers
    /// `Stop(Guard(..))`. A run that already stopped keeps its first reason.
    pub fn stop_guard(&mut self, why: &str) {
        if self.stopped.is_none() {
            self.stopped = Some(StopReason::Guard(why.into()));
        }
    }

    /// The result at `now` seconds since the start.
    pub fn finish(&self, now: f64) -> Summary {
        let final_signal = if self.stopped.is_some()
            && !matches!(
                self.stopped,
                Some(StopReason::Budget | StopReason::MaxSteps)
            ) {
            None
        } else if self.recent_n > 0 {
            Some(self.snapshot(now))
        } else {
            None
        };
        Summary {
            steps: self.steps,
            seconds: now,
            patches: self.patches,
            tokens: self.tokens,
            symbols_seen: self.patches.symbols + self.tokens.symbols,
            final_loss: self.last_loss,
            final_lr: self.lr,
            stopped: match &self.stopped {
                Some(StopReason::Budget | StopReason::MaxSteps) | None => None,
                Some(r) => Some(r.clone()),
            },
            final_signal,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// R1: the values Python 3 gives for `rata_dupa_ceas` (bits of the f64, `struct.pack('<d')`).
    #[test]
    fn r1_clock_rate_is_pythons_bit_for_bit() {
        let cases: [(f64, f64, f64, f64, f64, u64); 12] = [
            (6e-4, 120.0, 600.0, 0.0, 2400.0, 0x0),
            (6e-4, 120.0, 600.0, 37.25, 2400.0, 0x3f28_6983_5158_b828),
            (6e-4, 120.0, 600.0, 120.0, 2400.0, 0x3f43_a92a_3055_3261),
            (6e-4, 120.0, 600.0, 1000.5, 2400.0, 0x3f43_a92a_3055_3261),
            (6e-4, 120.0, 600.0, 1800.0, 2400.0, 0x3f43_a92a_3055_3261),
            (6e-4, 120.0, 600.0, 2111.7, 2400.0, 0x3f32_e4df_1249_aea3),
            (6e-4, 120.0, 600.0, 2399.99, 2400.0, 0x3e45_798e_e232_8f9f),
            (6e-4, 120.0, 600.0, 2400.0, 2400.0, 0x0),
            (6e-4, 120.0, 600.0, 2500.0, 2400.0, 0x0),
            (1e-3, 20.0, 30.0, 19.0, 50.0, 0x3f4f_212d_7731_8fc5),
            (1e-3, 20.0, 30.0, 21.0, 50.0, 0x3f4f_acfc_dc17_7bd6),
            (1e-3, 0.0, 0.0, 5.0, 50.0, 0x3f50_624d_d2f1_a9fc),
        ];
        for (peak, w, c, now, b, want) in cases {
            let lr = ClockLr {
                peak,
                warmup_s: w,
                cooldown_s: c,
            };
            assert_eq!(lr.at(now, b).to_bits(), want, "{peak} {w} {c} {now} {b}");
        }
    }

    fn cfg(max_steps: u64) -> RunConfig {
        RunConfig {
            budget_s: 50.0,
            max_steps,
            lr: ClockLr {
                peak: 1e-3,
                warmup_s: 20.0,
                cooldown_s: 30.0,
            },
            patch_s: 0.0,
            micro: 2,
            batch: 2,
            ctx: 32,
            signal_every_s: 10.0,
        }
    }

    /// Drives a run with 1 s per step and loss `f(step)`; returns the signals, the stop and the summary.
    fn drive(
        c: RunConfig,
        f: &dyn Fn(u64) -> f32,
    ) -> (Vec<Snapshot>, Option<After>, Summary, Vec<f64>) {
        let mut run = LongRun::new(c);
        let (mut sig, mut stop, mut lrs) = (Vec::new(), None, Vec::new());
        let mut now = 0.0;
        loop {
            match run.next(now) {
                Next::Stop(_) => break,
                Next::Step { step, lr, phase } => {
                    assert_eq!(step, run.steps() + 1);
                    assert_eq!(phase, Phase::Tokens);
                    lrs.push(lr);
                    now += 1.0;
                    match run.after_step(f(step), 0.5, now).unwrap() {
                        After::Continue => {}
                        After::Signal(s) => sig.push(s),
                        a @ After::Stop(..) => {
                            stop = Some(a);
                            break;
                        }
                    }
                }
            }
        }
        let sum = run.finish(now);
        (sig, stop, sum, lrs)
    }

    /// R2: 50 steps, snapshots after 10, 20, 30, 40, 50, no final one; with max_steps 7: 7 steps and a final one.
    #[test]
    fn r2_budget_signals_and_max_steps() {
        let (sig, stop, sum, lrs) = drive(cfg(0), &|k| k as f32);
        assert!(stop.is_none());
        assert_eq!(sum.steps, 50);
        assert_eq!(
            sig.iter().map(|s| s.steps).collect::<Vec<_>>(),
            [10, 20, 30, 40, 50]
        );
        assert_eq!(sig[0].loss, 5.5); // mean of 1 … 10
        assert_eq!(sig[4].loss, 45.5); // mean of 41 … 50
        assert!(sum.final_signal.is_none());
        assert!(sum.stopped.is_none());
        assert_eq!(sum.tokens.symbols, 50 * 2 * 2 * 32);
        assert_eq!(sum.symbols_seen, sum.tokens.symbols);
        assert_eq!(lrs.len(), 50);
        assert_eq!(lrs[0], 0.0);
        // every step has its own rate
        for w in lrs.windows(2) {
            assert_ne!(w[0], w[1]);
        }
        assert_eq!(sum.final_lr, lrs[49]);

        let (sig, stop, sum, _) = drive(cfg(7), &|k| k as f32);
        assert!(stop.is_none() && sig.is_empty());
        assert_eq!(sum.steps, 7);
        let f = sum.final_signal.unwrap();
        assert_eq!((f.steps, f.loss), (7, 4.0));
    }

    /// R3: a loss that is not finite stops the run after that step, with a last snapshot; nothing after it.
    #[test]
    fn r3_not_finite_stops() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let (sig, stop, sum, lrs) = drive(cfg(0), &|k| if k == 23 { bad } else { 1.0 });
            assert_eq!(sig.len(), 2);
            let Some(After::Stop(r, s)) = stop else {
                panic!("trebuia oprit")
            };
            assert_eq!(
                r,
                StopReason::NotFinite {
                    step: 23,
                    phase: Phase::Tokens
                }
            );
            assert_eq!(s.steps, 23);
            assert!(s.loss.is_nan() || s.loss.is_infinite());
            assert_eq!(sum.steps, 23);
            assert_eq!(lrs.len(), 23);
            assert_eq!(sum.stopped, Some(r));
            assert!(sum.final_signal.is_none());
        }
    }

    #[test]
    fn guard_open_step_and_phases() {
        let mut run = LongRun::new(cfg(0));
        assert!(run.after_step(1.0, 1.0, 0.0).is_err());
        let a = run.next(3.0);
        assert_eq!(run.next(9.0), a, "acelasi pas pana la raport");
        run.after_step(2.0, 1.0, 4.0).unwrap();
        run.stop_guard("83 C");
        run.stop_guard("altceva");
        assert_eq!(run.next(5.0), Next::Stop(StopReason::Guard("83 C".into())));
        let s = run.finish(5.0);
        assert_eq!(s.stopped, Some(StopReason::Guard("83 C".into())));
        assert!(s.final_signal.is_none());

        // patch phase for the first 16 minutes of 40, K = 4
        let mut c = cfg(0);
        c.budget_s = 2400.0;
        c.patch_s = RunConfig::patch_seconds(16.0, 4, 2400.0);
        assert_eq!(c.patch_s, 960.0);
        assert_eq!(RunConfig::patch_seconds(16.0, 1, 2400.0), 0.0);
        assert_eq!(RunConfig::patch_seconds(60.0, 4, 2400.0), 2400.0);
        let mut run = LongRun::new(c);
        let Next::Step { phase, .. } = run.next(959.9) else {
            panic!()
        };
        assert_eq!(phase, Phase::Patches);
        run.after_step(3.0, 1.0, 960.5).unwrap();
        let Next::Step { phase, .. } = run.next(960.5) else {
            panic!()
        };
        assert_eq!(phase, Phase::Tokens);
        run.after_step(3.0, 1.0, 961.0).unwrap();
        let s = run.finish(961.0);
        assert_eq!((s.patches.steps, s.tokens.steps), (1, 1));
        assert_eq!(s.symbols_seen, 2 * 128);
        assert!(matches!(
            LongRun::new(cfg(0)).next(f64::NAN),
            Next::Stop(StopReason::Budget)
        ));
    }
}
