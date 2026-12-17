//! C-197, the leak of the #513 loop (centre's note of 14 Dec 2026 07:40, repaired here in `31c1349`): the verdict
//! R-S1…R-S3 on a board run of an OS built with that revision. The rule was written BEFORE any such run, in
//! `docs/C-197_SCURGEREA_513.md` §7; this file only reads the OS's rows against it.
//!
//! - [`parse_heap`]: the OS row `heap-ul inainte de pasi: folosit X MiB … dupa pasi: folosit Y MiB` (P6-396).
//! - [`rs1`]: the heap grew at most 0.5 KiB per step. [`rs2`]: the last window's whole step is at most 110 % of the
//!   first's. [`rs3`]: the board's power after 2 h is at least 250 W (undecided on a shorter run).
//! - [`judge`]: R-S1 from the heap row, R-S2 from the `procesorul in pasul` rows (first and last quarter of the run;
//!   the `pe parcurs` rows are not copied into the hub), R-S3 from what the caller passes.
//! - [`g1`], [`g2`]: the two figures about the OS allocator written before the P6-470 probe
//!   (`docs/C-197_CAND691C_VERDICT.md` §4), read on the same windows.
//! - [`h1`], [`h2`]: the two predictions written before the probe with `0fc1265` (`docs/C-197_CAND708A_VERDICT.md` §5).
//! - [`prep_ns_per_step`]: how much longer each step's preparation is than the one before (between the two windows).
//! - [`catch_up_step`]: a linear extrapolation (CALCUL, not a measurement) of the step at which "preparing the next
//!   step" would outgrow the board's own time, i.e. where a slowdown would start if the growth went on.
//!
//! Pure text and arithmetic on a report the caller pasted: nothing here touches (or simulates) the board.

use crate::c197_lent::{CpuRow, Medians, parse_cpu_rows, window};
use crate::c197_verdict::Answer;

/// R-S1: at most this many bytes of heap growth per step (0.5 KiB).
pub const RS1_BYTES_PER_STEP: u64 = 512;
/// R-S2: the last window's whole step at most this many ‰ of the first window's.
pub const RS2_MAX_PERMILLE: u64 = 1_100;
/// R-S3: the board's power after this many seconds…
pub const RS3_AFTER_S: u64 = 7_200;
/// …at least this many mW.
pub const RS3_MIN_MW: u64 = 250_000;
/// Steps 1–10 are the warm-up and stay out of the first window.
pub const WARMUP_LAST_STEP: u64 = 10;

/// `heap-ul inainte de pasi: folosit X MiB … dupa pasi: folosit Y MiB` → `(X, Y)` (MiB). The first such row.
pub fn parse_heap(text: &str) -> Option<(u64, u64)> {
    const BEFORE: &str = "heap-ul inainte de pasi: folosit ";
    const AFTER: &str = "dupa pasi: folosit ";
    let line = text
        .lines()
        .find(|l| l.contains(BEFORE) && l.contains(AFTER))?;
    let num = |key: &str| -> Option<u64> {
        let r = &line[line.find(key)? + key.len()..];
        let d = &r[..r.find(|c: char| !c.is_ascii_digit()).unwrap_or(r.len())];
        if !r[d.len()..].starts_with(" MiB") {
            return None;
        }
        d.parse().ok()
    };
    Some((num(BEFORE)?, num(AFTER)?))
}

/// R-S1: `growth_bytes` over `steps` steps is at most 0.5 KiB per step. No steps: `Undecided`.
pub fn rs1(growth_bytes: u64, steps: u64) -> Answer {
    if steps == 0 {
        Answer::Undecided
    } else if growth_bytes <= steps.saturating_mul(RS1_BYTES_PER_STEP) {
        Answer::Yes
    } else {
        Answer::No
    }
}

/// R-S2: `last_us` is at most 110 % of `first_us`. A zero first window: `Undecided`.
pub fn rs2(first_us: u64, last_us: u64) -> Answer {
    if first_us == 0 {
        Answer::Undecided
    } else if last_us * 1_000 <= first_us * RS2_MAX_PERMILLE {
        Answer::Yes
    } else {
        Answer::No
    }
}

/// R-S3: the power read at least 2 h into the run (`None`: no such reading, e.g. a run shorter than 2 h →
/// `Undecided`).
pub fn rs3(power_after_2h_mw: Option<u64>) -> Answer {
    match power_after_2h_mw {
        None => Answer::Undecided,
        Some(mw) if mw >= RS3_MIN_MW => Answer::Yes,
        Some(_) => Answer::No,
    }
}

/// The `procesorul in pasul` rows come at every 100th step (every 1 000th from 100 000 steps on) and at the last one: rows
/// that end more than this many steps before the run's end were cut out of the report.
pub const ROWS_END_GAP_MAX: u64 = 1_000;

/// How many steps the run made, from the OS line `rularea lunga (--pasi-513 M, P6-431): n / R pasi …` → n.
pub fn parse_run_steps(text: &str) -> Option<u64> {
    const KEY: &str = "rularea lunga (--pasi-513 ";
    text.lines().find_map(|l| {
        let r = &l[l.find(KEY)? + KEY.len()..];
        let r = &r[r.find("): ")? + 3..];
        let d = &r[..r.find(|c: char| !c.is_ascii_digit())?];
        if !r[d.len()..].starts_with(" / ") {
            return None;
        }
        d.parse().ok()
    })
}

/// The `procesorul in pasul` rows stop before the run does (the OS keeps the first 768 KiB and the last 256 KiB of a
/// report, P6-431; seen on the 1.7 run, 17 Dec 2026) → `(last row's step, the run's steps)`. Their "last quarter" would be
/// a quarter of the rows, not of the run.
pub fn rows_cut(text: &str) -> Option<(u64, u64)> {
    let last_row = parse_cpu_rows(text).iter().map(|r| r.step).max()?;
    let run = parse_run_steps(text)?;
    (run > last_row + ROWS_END_GAP_MAX).then_some((last_row, run))
}

/// The verdict on one run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Verdict {
    /// The run's length: the last step of the `procesorul in pasul` rows, or the run's own count when they were cut.
    pub steps: u64,
    /// Heap used before and after the steps (MiB).
    pub heap_mib: Option<(u64, u64)>,
    /// First quarter of the run (steps 11..=steps/4) and last quarter (steps > 3·steps/4).
    pub first: Option<Medians>,
    pub last: Option<Medians>,
    pub rs1_heap: Answer,
    pub rs2_speed: Answer,
    pub rs3_power: Answer,
}

/// R-S1…R-S3 on a report. R-S1 is read on the whole run (before / after the steps), which is stricter than the first
/// to the last `pe parcurs` row: it also counts the one-time blocks made at the first step.
pub fn judge(text: &str, power_after_2h_mw: Option<u64>) -> Verdict {
    let rows: alloc::vec::Vec<CpuRow> = parse_cpu_rows(text);
    let cut = rows_cut(text);
    let steps = match cut {
        Some((_, run)) => run,
        None => rows.iter().map(|r| r.step).max().unwrap_or(0),
    };
    let heap_mib = parse_heap(text);
    let (first, last) = if steps >= 4 * (WARMUP_LAST_STEP + 1) {
        (
            window(&rows, WARMUP_LAST_STEP + 1, steps / 4),
            // Cut rows: no last quarter, even if a few of its rows are there.
            match cut {
                Some(_) => None,
                None => window(&rows, steps - steps / 4 + 1, steps),
            },
        )
    } else {
        (None, None)
    };
    let rs1_heap = match heap_mib {
        Some((b, a)) => rs1(a.saturating_sub(b) << 20, steps),
        None => Answer::Undecided,
    };
    let rs2_speed = match (first, last) {
        (Some(f), Some(l)) => rs2(f.whole_us, l.whole_us),
        _ => Answer::Undecided,
    };
    Verdict {
        steps,
        heap_mib,
        first,
        last,
        rs1_heap,
        rs2_speed,
        rs3_power: rs3(power_after_2h_mw),
    }
}

/// G1: "preparing the next step" in the last quarter is at most this many ‰ of the first quarter's.
pub const G1_MAX_PERMILLE: u64 = 1_050;
/// G2: the first quarter's preparation is at most this (µs).
pub const G2_MAX_US: u64 = 7_800;

/// G1 (written before the P6-470 probe): the preparation stays flat over the run. `Undecided` without both windows.
pub fn g1(v: &Verdict) -> Answer {
    match (v.first, v.last) {
        (Some(f), Some(l)) if f.prep_us > 0 => {
            if l.prep_us * 1_000 <= f.prep_us * G1_MAX_PERMILLE {
                Answer::Yes
            } else {
                Answer::No
            }
        }
        _ => Answer::Undecided,
    }
}

/// G2 (written before the P6-470 probe): the preparation starts no higher than in `cand-691c`.
pub fn g2(v: &Verdict) -> Answer {
    match v.first {
        Some(f) if f.prep_us <= G2_MAX_US => Answer::Yes,
        Some(_) => Answer::No,
        None => Answer::Undecided,
    }
}

/// H1: the first quarter's free-list nodes per step are at most this.
pub const H1_MAX_NODES: u64 = 200_000;
/// H2: the first quarter's preparation is at most this (µs).
pub const H2_MAX_US: u64 = 5_500;

fn at_most(x: Option<u64>, max: u64) -> Answer {
    match x {
        Some(x) if x <= max => Answer::Yes,
        Some(_) => Answer::No,
        None => Answer::Undecided,
    }
}

/// H1 (written before the probe with `0fc1265`): the allocator's walk per step in the first quarter.
pub fn h1(v: &Verdict) -> Answer {
    at_most(v.first.map(|f| f.nodes), H1_MAX_NODES)
}

/// H2 (written before the probe with `0fc1265`): the preparation in the first quarter.
pub fn h2(v: &Verdict) -> Answer {
    at_most(v.first.map(|f| f.prep_us), H2_MAX_US)
}

/// The growth of the preparation from one step to the next (ns), between the medians of the first and last quarter,
/// whose middles are ¾ of the run apart. `None` without both windows or when it did not grow.
pub fn prep_ns_per_step(v: &Verdict) -> Option<u64> {
    let (f, l) = (v.first?, v.last?);
    let apart = v.steps * 3 / 4;
    if apart == 0 {
        return None;
    }
    Some(l.prep_us.checked_sub(f.prep_us)? * 1_000 / apart)
}

/// CALCUL (extrapolation, not a measurement): if "preparing the next step" kept growing linearly between the middle
/// of the first window (`first_mid_step`) and the middle of the last (`last_mid_step`), the step at which it would
/// reach the board's own time (first window's preparation + wait), i.e. where the whole step would start to grow.
/// `None`: no growth.
pub fn catch_up_step(
    first: &Medians,
    first_mid_step: u64,
    last: &Medians,
    last_mid_step: u64,
) -> Option<u64> {
    if last.prep_us <= first.prep_us || last_mid_step <= first_mid_step {
        return None;
    }
    let grow = last.prep_us - first.prep_us;
    let span = last_mid_step - first_mid_step;
    // steps needed for the preparation to grow by the first window's wait, at grow / span µs per step.
    Some(first_mid_step + first.wait_us * span / grow)
}
