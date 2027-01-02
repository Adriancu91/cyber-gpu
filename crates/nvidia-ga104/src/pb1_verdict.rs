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
    /// An arm did not run the 4 000 steps (since session 574: M or C, or B / B' stopped by the clock or the list).
    Incomplete,
    /// R91-1 (session 574): the stop reason contradicts the step count (`gata` short of 4 000, or a stop at 4 000).
    StopUnclear,
    /// The control M's loss is not finite or not positive (since session 573 only M: a non-finite loss at B or B'
    /// is PB-1c, at C it is read by step 2).
    BadLoss,
    /// R89-3 (session 572): the control M saw non-finite values (m, v or weights) while its loss stayed finite, so
    /// it cannot be the reference for d.
    ControlNonFinite,
    /// C passes PB-1b: the measure does not see the broken arm.
    ControlNotSeen,
    /// R90-1 (session 573): C's median `v_C / v_f32` is missing or not finite, so nothing shows that PB-1b sees the
    /// broken arm (also when C diverged: its loss says it broke, not that the v measure sees it).
    ControlUnread,
    /// R90-3 (session 573): B's or B''s median `v / v_f32` is missing or not finite while the arm has no non-finite
    /// value: PB-1b was not measured, so it cannot fail.
    VUnread,
    /// PB-1b fails at B or B'.
    VDrift,
    /// PB-1c fails at B or B' (since session 574 also: the arm was stopped by the guard or by a non-finite value).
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

/// R90-1 / R90-3: the median was read and is a number (inside or outside the band).
fn v_read(a: &Arm) -> bool {
    matches!(a.v_ratio_median, Some(r) if r.is_finite())
}

/// PB-1c at one arm: no non-finite value counted and a finite loss (R90-2: a diverged loss is PB-1c, not BadLoss).
fn pb1c_ok(a: &Arm) -> bool {
    a.nonfinite == 0 && a.loss_last500.is_finite()
}

/// R91-1 (session 574): why an arm stopped, read from the arm's report row (`oprit`, see [`parse_arm_row`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    /// `gata`: the arm ran its 4 000 steps.
    Done,
    /// `paza`: the guard stopped the run (too many redos of one step, or S under its floor:
    /// `RedoVerdict::Stop`).
    Guard,
    /// `nefinit`: the run stopped at its first non-finite norm or loss (no guard, as the night run at step 90 290).
    NonFinite,
    /// `ceas`: the night's clock or the operator stopped it.
    Clock,
    /// `lista`: the list or the program stopped it (an error, a refusal, a missing file).
    List,
    /// No `oprit` field: the reading before session 574 (only the step count is looked at).
    Unknown,
}

impl Stop {
    /// A stop that says the arm's numbers broke (R91-1): at B or B' it is PB-1c, not "incomplete".
    pub fn numeric(self) -> bool {
        matches!(self, Stop::Guard | Stop::NonFinite)
    }
}

/// The stop reasons of the four arms, in the order of [`Pb1Arms`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pb1Stops {
    pub m: Stop,
    pub b: Stop,
    pub b2: Stop,
    pub c: Stop,
}

impl Pb1Stops {
    /// Every arm without an `oprit` field.
    pub const UNKNOWN: Pb1Stops = Pb1Stops {
        m: Stop::Unknown,
        b: Stop::Unknown,
        b2: Stop::Unknown,
        c: Stop::Unknown,
    };
}

/// R91-1 (b), written before any PB-1 number: where each field of [`Arm`] (and the stop) comes from in the arm's
/// report row, and what is counted. The OS prints one row per arm:
///
/// `pb1 brat <M|B|B'|C> pasi <n> oprit <gata|paza|nefinit|ceas|lista> pierdere500 <x> v_median <x|lipsa> nefinite <n>
/// refaceri <n>`
pub const FIELD_SOURCES: [(&str, &str); 6] = [
    (
        "steps",
        "pasi: steps whose opt_step was sent and kept (a redone step counts once, when it is kept)",
    ),
    (
        "stop",
        "oprit: why the arm ended; gata only with pasi = 4000",
    ),
    (
        "loss_last500",
        "pierdere500: mean loss of the last 500 kept steps (fewer if the arm stopped early)",
    ),
    (
        "v_ratio_median",
        "v_median: median of v_arm / v_f32 over all v values at the end; lipsa at M or if not read",
    ),
    (
        "nonfinite",
        "nefinite: non-finite values that ENTERED the state: the loss of a kept step + NaN / inf in w, m, v after the arm's last opt_step (or at the stop); a NaN caught by the guard before opt_step is NOT counted here",
    ),
    (
        "guard_redos",
        "refaceri: steps the guard redid (each non-finite norm or loss caught before opt_step = 1), garda_refaceri",
    ),
];

/// The rule before session 574: [`judge_stops`] with no stop reason read ([`Pb1Stops::UNKNOWN`]), so any arm short of
/// 4 000 steps is NEDECIS (incomplete). Kept for the callers of sessions 571–573; the rule in force is
/// [`judge_stops`].
pub fn judge(a: &Pb1Arms) -> Pb1 {
    judge_stops(a, &Pb1Stops::UNKNOWN)
}

/// The rule, in order (written before any number; completed in sessions 572, 573 and 574, still before any PB-1
/// number):
/// 0. (R91-1, session 574) the stop reason agrees with the step count: `gata` only with 4 000 steps, any other stop
///    only with fewer — else NEDECIS (`StopUnclear`);
/// 1. every arm ran 4 000 steps and the control M's loss is finite and positive — else NEDECIS; an arm B or B'
///    stopped by the guard or by a non-finite value (`paza`, `nefinit`) is not "incomplete": it is read at step 3;
///    1b. (R89-3, session 572) the control M has no non-finite value — else NEDECIS;
/// 2. C must fail PB-1b with a median that was read and is finite — outside [0.90, 1.10]; inside → NEDECIS (the
///    measure does not see); missing or not finite → NEDECIS (R90-1, session 573: not shown to see, also when C
///    diverged); C's loss and non-finite count are not read otherwise (C is only the check of the measure);
/// 3. PB-1c at B and B' (no non-finite value, finite loss; R90-2, session 573; not stopped by the guard or by a
///    non-finite value, R91-1, session 574) — else NU; then the median at B and
///    B' must be read and finite — else NEDECIS (R90-3, session 573: not measured); PB-1b at B and B' — else NU;
/// 4. the guard redid the same number of steps in M, B, B' — else NEDECIS (a loss gap could come from the guard);
/// 5. |d(B) - d(B')| <= 0.15 % — else NEDECIS (PB-1a below the regime's noise, in both directions);
/// 6. PB-1a at B: |d(B)| <= 0.15 % → TRECE, else NU.
///
/// R92-1 (the motor review's `R91-574.md` §2, session 576, still before any PB-1 number): right after step 0, an arm
/// B or B' stopped by the guard or by a non-finite value is **NU** (PB-1c) as soon as the control M ran its 4 000
/// steps clean (no non-finite value, finite positive loss) — before C and the other B arm are read. PB-1c needs
/// neither C (it only checks the v measure, PB-1b) nor the other B arm; it needs M past B's broken step, so that the
/// break cannot come from the data. Every other case is read as in session 574 ([`judge_stops_574`]).
///
/// R93-1 (the motor review's `R92-576.md` §2, session 577, still before any PB-1 number): the same early NU for an
/// arm B or B' that reached its 4 000 steps (`gata`) but fails PB-1c (a non-finite value counted, or its loss not
/// finite) — again only with a clean M. PB-1c is then read the same way whether the broken arm stopped or ran to the
/// end. Without a stop reason ([`judge`], `Stop::Unknown`) nothing changes. The rule of session 576 is kept as
/// [`judge_stops_576`].
pub fn judge_stops(a: &Pb1Arms, s: &Pb1Stops) -> Pb1 {
    judge_in_order(a, s, Order::S577)
}

/// The rule of session 576 (R92-1, before R93-1): a B or B' that reached 4 000 steps with a non-finite value is read
/// only after M, C and the other B arm are complete. Kept for the record (T576); the rule in force is [`judge_stops`].
pub fn judge_stops_576(a: &Pb1Arms, s: &Pb1Stops) -> Pb1 {
    judge_in_order(a, s, Order::S576)
}

/// The rule of session 574 (before R92-1): a broken B or B' is read only after M, C and the other B arm are complete,
/// so a broken B next to a short B' or a broken C is NEDECIS. Kept for the record (T574); the rule in force is
/// [`judge_stops`].
pub fn judge_stops_574(a: &Pb1Arms, s: &Pb1Stops) -> Pb1 {
    judge_in_order(a, s, Order::S574)
}

/// Which session's order of the rule is read (the thresholds are the same in all three).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Order {
    S574,
    S576,
    S577,
}

fn judge_in_order(a: &Pb1Arms, s: &Pb1Stops, order: Order) -> Pb1 {
    let all = [(a.m, s.m), (a.b, s.b), (a.b2, s.b2), (a.c, s.c)];
    if all.iter().any(|(x, st)| match st {
        Stop::Unknown => false,
        Stop::Done => x.steps != ARM_STEPS,
        _ => x.steps >= ARM_STEPS,
    }) {
        return Pb1::Nedecis(Why::StopUnclear);
    }
    // R91-1: B or B' stopped by its numbers goes on to PB-1c; every other short arm (and M, C always) is incomplete.
    let broke = |x: &Arm, st: Stop| x.steps < ARM_STEPS && st.numeric();
    let (b_broke, b2_broke) = (broke(&a.b, s.b), broke(&a.b2, s.b2));
    let m_clean = a.m.steps == ARM_STEPS
        && a.m.nonfinite == 0
        && a.m.loss_last500.is_finite()
        && a.m.loss_last500 > 0.0;
    if order >= Order::S576 && m_clean && (b_broke || b2_broke) {
        return Pb1::Nu(Why::NonFinite);
    }
    // R93-1: a B / B' that ran to its end (`gata`) but fails PB-1c, next to a clean M, is NU the same way.
    let end_bad = |x: &Arm, st: Stop| st == Stop::Done && x.steps == ARM_STEPS && !pb1c_ok(x);
    if order >= Order::S577 && m_clean && (end_bad(&a.b, s.b) || end_bad(&a.b2, s.b2)) {
        return Pb1::Nu(Why::NonFinite);
    }
    let short = |x: &Arm| x.steps != ARM_STEPS;
    if short(&a.m) || short(&a.c) || (short(&a.b) && !b_broke) || (short(&a.b2) && !b2_broke) {
        return Pb1::Nedecis(Why::Incomplete);
    }
    if !a.m.loss_last500.is_finite() || a.m.loss_last500 <= 0.0 {
        return Pb1::Nedecis(Why::BadLoss);
    }
    if a.m.nonfinite > 0 {
        return Pb1::Nedecis(Why::ControlNonFinite);
    }
    if !v_read(&a.c) {
        return Pb1::Nedecis(Why::ControlUnread);
    }
    if pb1b_ok(&a.c) {
        return Pb1::Nedecis(Why::ControlNotSeen);
    }
    if b_broke || b2_broke || !pb1c_ok(&a.b) || !pb1c_ok(&a.b2) {
        return Pb1::Nu(Why::NonFinite);
    }
    if !v_read(&a.b) || !v_read(&a.b2) {
        return Pb1::Nedecis(Why::VUnread);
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

/// Which arm a report row is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArmName {
    M,
    B,
    B2,
    C,
}

/// R91-1 (b): one arm's report row (format in [`FIELD_SOURCES`]), read field by field. Any field missing, out of order
/// or not a number is an error: the verdict is then not computed (nothing is guessed). `v_median lipsa`
/// gives `None`; a median written as `NaN` or `inf` is kept as read (the rule reads it as not read, R90-1 / R90-3).
pub fn parse_arm_row(row: &str) -> Result<(ArmName, Arm, Stop), &'static str> {
    let mut w = row.split_whitespace();
    if w.next() != Some("pb1") || w.next() != Some("brat") {
        return Err("pb1: randul nu e al unui brat");
    }
    let name = match w.next() {
        Some("M") => ArmName::M,
        Some("B") => ArmName::B,
        Some("B'") => ArmName::B2,
        Some("C") => ArmName::C,
        _ => return Err("pb1: brat necunoscut"),
    };
    let mut key = |k: &'static str| -> Result<&str, &'static str> {
        if w.next() != Some(k) {
            return Err("pb1: rand fara campul asteptat");
        }
        w.next().ok_or("pb1: camp fara valoare")
    };
    let steps = key("pasi")?
        .parse::<u32>()
        .map_err(|_| "pb1: pasi nu e numar")?;
    let stop = match key("oprit")? {
        "gata" => Stop::Done,
        "paza" => Stop::Guard,
        "nefinit" => Stop::NonFinite,
        "ceas" => Stop::Clock,
        "lista" => Stop::List,
        _ => return Err("pb1: oprit necunoscut"),
    };
    let loss_last500 = key("pierdere500")?
        .parse::<f64>()
        .map_err(|_| "pb1: pierdere500 nu e numar")?;
    let v_ratio_median = match key("v_median")? {
        "lipsa" => None,
        x => Some(x.parse::<f64>().map_err(|_| "pb1: v_median nu e numar")?),
    };
    let nonfinite = key("nefinite")?
        .parse::<u64>()
        .map_err(|_| "pb1: nefinite nu e numar")?;
    let guard_redos = key("refaceri")?
        .parse::<u32>()
        .map_err(|_| "pb1: refaceri nu e numar")?;
    if w.next().is_some() {
        return Err("pb1: campuri in plus");
    }
    let arm = Arm {
        steps,
        loss_last500,
        v_ratio_median,
        nonfinite,
        guard_redos,
    };
    Ok((name, arm, stop))
}

/// The four rows of one PB-1 report (any order, each arm exactly once), ready for [`judge_stops`].
pub fn parse_report<'a, I: IntoIterator<Item = &'a str>>(
    rows: I,
) -> Result<(Pb1Arms, Pb1Stops), &'static str> {
    let mut got: [Option<(Arm, Stop)>; 4] = [None; 4];
    for row in rows {
        let (name, arm, stop) = parse_arm_row(row)?;
        let i = name as usize;
        if got[i].is_some() {
            return Err("pb1: acelasi brat de doua ori");
        }
        got[i] = Some((arm, stop));
    }
    match got {
        [Some(m), Some(b), Some(b2), Some(c)] => Ok((
            Pb1Arms {
                m: m.0,
                b: b.0,
                b2: b2.0,
                c: c.0,
            },
            Pb1Stops {
                m: m.1,
                b: b.1,
                b2: b2.1,
                c: c.1,
            },
        )),
        _ => Err("pb1: lipseste un brat"),
    }
}

/// The verdict in Romanian, for the status line.
pub fn text(v: Pb1) -> &'static str {
    match v {
        Pb1::Trece => "TRECE",
        Pb1::Nu(Why::NonFinite) => "NU (PB-1c: valori sau pierdere nefinite la B sau B')",
        Pb1::Nu(Why::VDrift) => "NU (PB-1b: v a plecat la B sau B')",
        Pb1::Nu(Why::LossGap) => "NU (PB-1a: |d| > 0,15 %)",
        Pb1::Nu(_) => "NU",
        Pb1::Nedecis(Why::Incomplete) => "NEDECIS (un brat nu a facut 4.000 de pasi)",
        Pb1::Nedecis(Why::StopUnclear) => "NEDECIS (motivul opririi nu se potriveste cu pasii)",
        Pb1::Nedecis(Why::BadLoss) => "NEDECIS (pierderea martorului M nefinita)",
        Pb1::Nedecis(Why::ControlNonFinite) => "NEDECIS (martorul M are valori nefinite)",
        Pb1::Nedecis(Why::ControlNotSeen) => "NEDECIS (C trece PB-1b: masura nu vede)",
        Pb1::Nedecis(Why::ControlUnread) => {
            "NEDECIS (v la C necitit: nu s-a aratat ca masura vede)"
        }
        Pb1::Nedecis(Why::VUnread) => "NEDECIS (v la B sau B' necitit: PB-1b nemasurat)",
        Pb1::Nedecis(Why::GuardDiffers) => "NEDECIS (paza a refacut diferit in brate)",
        Pb1::Nedecis(Why::Noise) => "NEDECIS (|d(B) - d(B')| > 0,15 %: pragul e sub zgomot)",
        Pb1::Nedecis(_) => "NEDECIS",
    }
}
