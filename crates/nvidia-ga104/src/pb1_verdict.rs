//! C-221 (D) PB-1: the mechanical reading of the paired probe "m on bf16, v on u8.8 with dither" against the f32
//! control, with the rule written BEFORE any PB-1 number exists (session 571, 1 Jan 2027; notes
//! `docs/C-221_PB1_570_CITIRE.md` and, in the hub, `integrare/cyber-gpu/C-221/raspuns_PB1-570-CITIRE.md`).
//!
//! Arms (same start point `punct.ck`, same windows, 4 000 steps, rate warm-up then fixed at the peak):
//! - **M**: f32 control;
//! - **B**: m bf16 + v u8.8 with dither (seed 1) — the arm being judged;
//! - **B'**: as B with another dither seed — informative for the noise of PB-1a, required for PB-1b / PB-1c;
//! - **C**: m bf16 + v u8.8 without dither — the positive control (known broken).
//!
//! Thresholds (unchanged since sessions 569 / 570): PB-1a |d| <= 0.15 % on the mean loss of the last 500 steps;
//! PB-1b median `v_arm / v_f32` in [0.90, 1.10]; PB-1c no non-finite value.
//!
//! Pure arithmetic on numbers the caller read from a report: nothing here touches (or simulates) the board.

/// Steps every arm must run.
pub const ARM_STEPS: u32 = 4_000;
/// PB-1a: |d| bound, in percent of the control's loss.
pub const PB1A_MAX_PCT: f64 = 0.15;
/// PB-1b: band of the median `v_arm / v_f32`.
pub const PB1B_LO: f64 = 0.90;
pub const PB1B_HI: f64 = 1.10;
/// R88-3 answer: linear warm-up of the rate over the first steps, the same in every arm.
pub const WARMUP_STEPS: u32 = 200;
/// Rate peak of the night-2 recipe.
pub const PEAK_RATE: f64 = 3e-4;

/// The rate of step `s` (1-based) in every PB-1 arm: `peak * min(1, s / WARMUP_STEPS)`.
pub fn arm_rate(step: u32) -> f64 {
    let s = step.max(1) as f64;
    PEAK_RATE * (s / WARMUP_STEPS as f64).min(1.0)
}

/// What the report gives for one arm.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Arm {
    /// Steps the arm ran.
    pub steps: u32,
    /// Mean training loss over the last 500 steps.
    pub loss_last500: f64,
    /// Median of `v_arm / v_f32` at the end (`None` for the control M).
    pub v_ratio_median: Option<f64>,
    /// Non-finite values seen (loss, m, v, weights).
    pub nonfinite: u64,
    /// Redo events of the guard (`--garda-scara`) during the arm.
    pub guard_redos: u32,
}

/// The four arms, read from one report.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pb1Arms {
    pub m: Arm,
    pub b: Arm,
    pub b2: Arm,
    pub c: Arm,
}

/// Why a verdict is not a pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    /// An arm did not run the 4 000 steps.
    Incomplete,
    /// A loss is not finite or the control's loss is not positive.
    BadLoss,
    /// R89-3 (session 572): the control M saw non-finite values (m, v or weights) while its loss stayed finite, so
    /// it cannot be the reference for d.
    ControlNonFinite,
    /// C passes PB-1b: the measure does not see the broken arm.
    ControlNotSeen,
    /// PB-1b fails at B or B'.
    VDrift,
    /// PB-1c fails at B or B'.
    NonFinite,
    /// |d(B) - d(B')| > 0.15 %: PB-1a is below the noise of the regime.
    Noise,
    /// The guard redid steps a different number of times in M and in B or B'.
    GuardDiffers,
    /// PB-1a fails at B.
    LossGap,
}

/// The PB-1 verdict on B.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pb1 {
    Trece,
    Nu(Why),
    Nedecis(Why),
}

/// d of an arm against the control, in percent.
pub fn d_pct(arm: &Arm, m: &Arm) -> f64 {
    (arm.loss_last500 - m.loss_last500) / m.loss_last500 * 100.0
}

fn pb1b_ok(a: &Arm) -> bool {
    matches!(a.v_ratio_median, Some(r) if r.is_finite() && (PB1B_LO..=PB1B_HI).contains(&r))
}

/// The rule, in order (written before any number):
/// 1. every arm ran 4 000 steps and every loss is finite, the control's positive — else NEDECIS;
///    1b. (R89-3, added in session 572, still before any PB-1 number) the control M has no non-finite value —
///    else NEDECIS (C needs no such check: it is only informative);
/// 2. C must fail PB-1b — else NEDECIS (the measure does not see);
/// 3. PB-1c at B and B' — else NU; PB-1b at B and B' — else NU;
/// 4. the guard redid the same number of steps in M, B, B' — else NEDECIS (a loss gap could come from the guard);
/// 5. |d(B) - d(B')| <= 0.15 % — else NEDECIS (PB-1a below the regime's noise, in both directions);
/// 6. PB-1a at B: |d(B)| <= 0.15 % → TRECE, else NU.
pub fn judge(a: &Pb1Arms) -> Pb1 {
    let all = [a.m, a.b, a.b2, a.c];
    if all.iter().any(|x| x.steps != ARM_STEPS) {
        return Pb1::Nedecis(Why::Incomplete);
    }
    if all.iter().any(|x| !x.loss_last500.is_finite()) || a.m.loss_last500 <= 0.0 {
        return Pb1::Nedecis(Why::BadLoss);
    }
    if a.m.nonfinite > 0 {
        return Pb1::Nedecis(Why::ControlNonFinite);
    }
    if pb1b_ok(&a.c) {
        return Pb1::Nedecis(Why::ControlNotSeen);
    }
    if a.b.nonfinite > 0 || a.b2.nonfinite > 0 {
        return Pb1::Nu(Why::NonFinite);
    }
    if !pb1b_ok(&a.b) || !pb1b_ok(&a.b2) {
        return Pb1::Nu(Why::VDrift);
    }
    if a.b.guard_redos != a.m.guard_redos || a.b2.guard_redos != a.m.guard_redos {
        return Pb1::Nedecis(Why::GuardDiffers);
    }
    let db = d_pct(&a.b, &a.m);
    let db2 = d_pct(&a.b2, &a.m);
    if (db - db2).abs() > PB1A_MAX_PCT {
        return Pb1::Nedecis(Why::Noise);
    }
    if db.abs() <= PB1A_MAX_PCT {
        Pb1::Trece
    } else {
        Pb1::Nu(Why::LossGap)
    }
}

/// The verdict in Romanian, for the status line.
pub fn text(v: Pb1) -> &'static str {
    match v {
        Pb1::Trece => "TRECE",
        Pb1::Nu(Why::NonFinite) => "NU (PB-1c: valori nefinite la B sau B')",
        Pb1::Nu(Why::VDrift) => "NU (PB-1b: v a plecat la B sau B')",
        Pb1::Nu(Why::LossGap) => "NU (PB-1a: |d| > 0,15 %)",
        Pb1::Nu(_) => "NU",
        Pb1::Nedecis(Why::Incomplete) => "NEDECIS (un brat nu a facut 4.000 de pasi)",
        Pb1::Nedecis(Why::BadLoss) => "NEDECIS (pierdere nefinita)",
        Pb1::Nedecis(Why::ControlNonFinite) => "NEDECIS (martorul M are valori nefinite)",
        Pb1::Nedecis(Why::ControlNotSeen) => "NEDECIS (C trece PB-1b: masura nu vede)",
        Pb1::Nedecis(Why::GuardDiffers) => "NEDECIS (paza a refacut diferit in brate)",
        Pb1::Nedecis(Why::Noise) => "NEDECIS (|d(B) - d(B')| > 0,15 %: pragul e sub zgomot)",
        Pb1::Nedecis(_) => "NEDECIS",
    }
}
