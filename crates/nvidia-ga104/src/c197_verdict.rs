//! C-197 (centre's note 11 Dec 15:30, Adrian's "da" 11 Dec 21:25): the verdict on the 0x20 rule after step 3A bis, read
//! mechanically from the OS report. The predictions P1–P3 and the rule were written BEFORE the run, in
//! `docs/C-197_0X20.md` §4; this file only reads them, it does not change them.
//!
//! - [`parse_report`]: the two kinds of OS lines that carry the C-197 data (format of the OS, `gpu_golden.rs`,
//!   `watch_summary_line` and the "kw 0x20 notat (C-197) la …" line, P6-438): the summary line
//!   `kw ceas termic rezumat: …[; 0x20 notat (C-197): N intinderi, X ms in total, cea mai lunga Y ms, ceasul minim Z …]
//!   [; oprirea ceasului: …]` and one line per stretch of 0x20.
//! - [`judge`]: P1 (0x20 comes back), P2 (step time within ±2 % in the 0x20 stretches), P3 (no C-197 guard, lowest clock in
//!   0x20 at least 900 ‰) and the rule (step time up more than 5 % in a stretch, or any guard → back to the immediate stop).
//!
//! Pure text and arithmetic on a report the caller pasted: nothing here touches (or simulates) the board.

use alloc::vec::Vec;

/// P2: the step time in a 0x20 stretch may move by at most this (per mille) against the minute before it.
pub const P2_TOL_PERMILLE: i32 = 20;
/// P3: the lowest core clock during 0x20, per mille of the highest clock read without 0x20, at least this.
pub const P3_CLOCK_MIN_PERMILLE: u32 = 900;
/// The rule: a step time up by more than this (per mille) in any 0x20 stretch → 0x20 is not harmless here.
pub const RULE_STEP_UP_PERMILLE: i32 = 50;

/// The C-197 data of one report.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct C197Run {
    /// How many stretches of 0x20 the rule noted (0 when the summary line has no C-197 part).
    pub stretches: u32,
    /// ms covered by 0x20 readings, in total.
    pub ms_total: u64,
    /// The longest stretch (ms).
    pub ms_longest: u64,
    /// Lowest core clock during 0x20, per mille of the highest without 0x20 (`None` = not read, or no stretch).
    pub clock_min_permille: Option<u32>,
    /// One of the per-stretch lines says the work stopped there.
    pub stretch_stop: bool,
    /// The summary line reports a stop of the thermal watch (any reason).
    pub watch_stop: bool,
    /// Per-stretch lines found (each is the first reading of one stretch).
    pub stretch_lines: Vec<u64>,
}

/// Reads the C-197 data from the text of an OS report. `None` when the summary line of the thermal watch is missing
/// (then nothing can be judged: the report was cut or is not the right one).
pub fn parse_report(text: &str) -> Option<C197Run> {
    let mut run = C197Run::default();
    let mut summary = false;
    for line in text.lines() {
        if let Some(i) = line.find("kw 0x20 notat (C-197) la ") {
            let rest = &line[i + "kw 0x20 notat (C-197) la ".len()..];
            if let Some(ms) = first_number(rest) {
                run.stretch_lines.push(ms);
            }
            if rest.contains("OPRIRE") {
                run.stretch_stop = true;
            }
        } else if let Some(i) = line.find("kw ceas termic rezumat: ") {
            let rest = &line[i..];
            // The C-174 / C-197 rows of the journal also start with "kw ceas termic rezumat:"; the OS summary line is
            // the one with "citiri, temperatura".
            if !rest.contains(" citiri, temperatura ") {
                continue;
            }
            summary = true;
            if let Some(j) = rest.find("0x20 notat (C-197): ") {
                let c = &rest[j + "0x20 notat (C-197): ".len()..];
                run.stretches = first_number(c).map_or(0, |x| x as u32);
                run.ms_total = after(c, "intinderi, ").unwrap_or(0);
                run.ms_longest = after(c, "cea mai lunga ").unwrap_or(0);
                run.clock_min_permille = after(c, "ceasul minim ").map(|x| x as u32);
            }
            if rest.contains("; oprirea ceasului: ") {
                run.watch_stop = true;
            }
        }
    }
    summary.then_some(run)
}

impl C197Run {
    /// The summary counts more stretches than the per-stretch lines found in the text: the OS dropped some of those
    /// lines (P6-442, `cand-668b`, 12 Dec: 1 stretch in the summary, 0 lines, because on the long run the watch lines
    /// of the steps not shown go to a discarded buffer). Then P2 and the 5 % part of the rule cannot be read per stretch.
    pub fn stretch_lines_missing(&self) -> bool {
        (self.stretches as usize) > self.stretch_lines.len()
    }
}

fn first_number(s: &str) -> Option<u64> {
    let s = s.trim_start();
    let end = s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());
    s[..end].parse().ok()
}

fn after(s: &str, key: &str) -> Option<u64> {
    s.find(key).and_then(|i| first_number(&s[i + key.len()..]))
}

/// One answer of the verdict.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Answer {
    Yes,
    No,
    /// The report does not carry what is needed (the reason is in the documentation of [`judge`]).
    Undecided,
    /// The question has no object (P2 when 0x20 never came).
    NotApplicable,
}

/// The verdict of step 3A bis on the C-197 predictions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Verdict {
    /// P1: 0x20 came back during the run.
    pub p1_0x20_back: Answer,
    /// P2: the step time stayed within ±2 % in every 0x20 stretch.
    pub p2_step_within_2pc: Answer,
    /// P3: no guard, lowest clock in 0x20 ≥ 900 ‰.
    pub p3_no_guard: Answer,
    /// The rule: back to the immediate stop at 0x20 (Yes) or the C-197 rule may stay for step 4 (No).
    pub back_to_immediate_stop: Answer,
}

/// Judges the run. `worst_step_change_permille` = the largest change of the median step time in a 0x20 stretch against
/// the minute before its first reading (per mille, signed; `None` when the report has no step times around the
/// stretches). P2 and the 5 % part of the rule need it only when there was at least one stretch.
pub fn judge(run: &C197Run, worst_step_change_permille: Option<i32>) -> Verdict {
    let stretches = run.stretches > 0 || !run.stretch_lines.is_empty();
    // The C-197 guards only act during 0x20, so a stop of the watch counts as a guard only when 0x20 was noted
    // (a stop at 85 °C or 0x08 / 0x40 / 0x80 without any 0x20 is the old rule, not a verdict on 0x20).
    let guard = run.stretch_stop || (run.watch_stop && stretches);
    let p1 = if stretches { Answer::Yes } else { Answer::No };
    let p2 = match (stretches, worst_step_change_permille) {
        (false, _) => Answer::NotApplicable,
        (true, None) => Answer::Undecided,
        (true, Some(d)) if d.abs() <= P2_TOL_PERMILLE => Answer::Yes,
        (true, Some(_)) => Answer::No,
    };
    let p3 = if guard {
        Answer::No
    } else if !stretches {
        Answer::Yes
    } else {
        match run.clock_min_permille {
            Some(c) if c >= P3_CLOCK_MIN_PERMILLE => Answer::Yes,
            Some(_) => Answer::No,
            None => Answer::Undecided,
        }
    };
    let back = if guard {
        Answer::Yes
    } else if !stretches {
        Answer::No
    } else {
        match worst_step_change_permille {
            Some(d) if d > RULE_STEP_UP_PERMILLE => Answer::Yes,
            Some(_) => Answer::No,
            None => Answer::Undecided,
        }
    };
    Verdict {
        p1_0x20_back: p1,
        p2_step_within_2pc: p2,
        p3_no_guard: p3,
        back_to_immediate_stop: back,
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Step 4 (the first whole night in the OS, os-673, 12→13 Dec): the run left no final report (the OS stopped while
// releasing the per-step memory at the end, P6-444), so the summary line above does not exist for that night. What
// can still be read, and the rule for it, written BEFORE the `antrenare punct-513` figure: `docs/C-197_TREAPTA4_VERDICT.md`.

/// What the OS row of `antrenare punct-513` (P6-444, `antrenare_model513.rs`) says about the last #513 checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Point513 {
    /// The step after which the checkpoint was written (`None` = the OS wrote `?`).
    pub step: Option<u64>,
    /// The run's steps, from the checkpoint's signature (`None` = `?`).
    pub total: Option<u64>,
    /// The row says `capatul rularii: DA` (the run's last step, or a stop noted in the checkpoint).
    pub end_yes: bool,
    /// The checkpoint notes a stop (`DA (oprita: …)`: today only the recipe's budget writes one).
    pub stopped_note: bool,
    /// The SHA-256 the OS read (64 hex digits), when it read one.
    pub sha256: Option<[u8; 64]>,
}

/// Reads the first `antrenare punct-513: <path>: pasul N din M; capatul rularii: …; …; sha256 <hex> …` row of a report.
/// `None` when there is no such row (or the OS found no checkpoint: `niciun punct de citit`).
pub fn parse_point_513(text: &str) -> Option<Point513> {
    const KEY: &str = "antrenare punct-513: ";
    for line in text.lines() {
        let Some(i) = line.find(KEY) else { continue };
        let rest = &line[i + KEY.len()..];
        let Some(j) = rest.find(": pasul ") else {
            continue;
        };
        let row = &rest[j + ": pasul ".len()..];
        let step = first_number(row);
        let total = row
            .find(" din ")
            .and_then(|k| first_number(&row[k + " din ".len()..]));
        let end_part = row
            .find("capatul rularii: ")
            .map(|k| &row[k + "capatul rularii: ".len()..])
            .unwrap_or("");
        let end_yes = end_part.starts_with("DA");
        let stopped_note = end_part.starts_with("DA (oprita");
        let sha256 = row.find("sha256 ").and_then(|k| {
            let h = &row.as_bytes()[k + "sha256 ".len()..];
            (h.len() >= 64 && h[..64].iter().all(u8::is_ascii_hexdigit)).then(|| {
                let mut out = [0u8; 64];
                out.copy_from_slice(&h[..64]);
                out
            })
        });
        return Some(Point513 {
            step,
            total,
            end_yes,
            stopped_note,
            sha256,
        });
    }
    None
}

/// The night's guard question read from the last checkpoint (rule of `docs/C-197_TREAPTA4_VERDICT.md` §3, written before
/// the figure):
/// - `Yes` (no C-197 stop during the steps): the checkpoint is after the run's last step (`pasul M din M`) and notes no
///   stop. A C-197 guard ends the steps before the step it acts in, so that step's checkpoint is never written.
/// - `Undecided`: the checkpoint is before the last step (the steps ended somewhere after it, by a guard or by something
///   else: the row cannot tell which), or the checkpoint notes a stop of another kind, or a figure is `?`.
///
/// It never answers `No`: a guard is only proven by the OS line that reports it.
pub fn night_no_guard(p: &Point513) -> Answer {
    match (p.step, p.total) {
        (Some(s), Some(t)) if t > 0 && s >= t && !p.stopped_note => Answer::Yes,
        _ => Answer::Undecided,
    }
}

/// Bounds of the night's mean step time (µs) from wall-clock times only, when the report has no step times: the steps
/// ran inside `[earliest_end_s − window_start_s, latest_end_s − window_start_s]` seconds minus the checkpoints
/// (`checkpoints` × `[ckpt_min_s, ckpt_max_s]`) and the set-up before step 1 (`[0, setup_max_s]`). Returns
/// `(lowest, highest)` mean step in µs, or `None` when the inputs leave no time for the steps.
#[allow(clippy::too_many_arguments)]
pub fn mean_step_bounds_us(
    window_start_s: u64,
    earliest_end_s: u64,
    latest_end_s: u64,
    steps: u64,
    checkpoints: u64,
    ckpt_min_s: u64,
    ckpt_max_s: u64,
    setup_max_s: u64,
) -> Option<(u64, u64)> {
    if steps == 0 || earliest_end_s > latest_end_s || ckpt_min_s > ckpt_max_s {
        return None;
    }
    let low_s = earliest_end_s
        .checked_sub(window_start_s)?
        .checked_sub(checkpoints * ckpt_max_s + setup_max_s)?;
    let high_s = latest_end_s
        .checked_sub(window_start_s)?
        .checked_sub(checkpoints * ckpt_min_s)?;
    Some((low_s * 1_000_000 / steps, high_s * 1_000_000 / steps))
}

/// Where a mean step `[lo, hi]` (µs) stands against a reference step and a tolerance (per mille): `Yes` when the whole
/// interval is inside `ref ± tol`, `No` when it is wholly outside, `Undecided` when it straddles a bound.
pub fn within_permille(lo_us: u64, hi_us: u64, ref_us: u64, tol_permille: u64) -> Answer {
    let d = ref_us * tol_permille / 1000;
    let (a, b) = (ref_us.saturating_sub(d), ref_us + d);
    if lo_us >= a && hi_us <= b {
        Answer::Yes
    } else if hi_us < a || lo_us > b {
        Answer::No
    } else {
        Answer::Undecided
    }
}

/// One `pe parcurs` row of a long #513 run (P6-444, `gpu_i14.rs`: `#513 pasul N din M: … pasul intreg mediu X us; …`),
/// written at every checkpoint, so a night that does not reach its final report still leaves them on the stick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProgressRow {
    pub step: u64,
    pub total: u64,
    /// Mean whole step (µs) over the steps since the checkpoint before.
    pub mean_step_us: u64,
}

/// All `#513 pasul N din M: … pasul intreg mediu X us` rows of a report, in order.
pub fn parse_progress_rows(text: &str) -> Vec<ProgressRow> {
    const KEY: &str = "#513 pasul ";
    let mut rows = Vec::new();
    for line in text.lines() {
        let Some(i) = line.find(KEY) else { continue };
        let r = &line[i + KEY.len()..];
        let (Some(step), Some(total), Some(mean)) = (
            first_number(r),
            r.find(" din ")
                .and_then(|k| first_number(&r[k + " din ".len()..])),
            after(r, "pasul intreg mediu "),
        ) else {
            continue;
        };
        rows.push(ProgressRow {
            step,
            total,
            mean_step_us: mean,
        });
    }
    rows
}

/// The median of the per-window mean steps of the `pe parcurs` rows (µs; the lower middle for an even count). This is
/// the stand-in for "the night's median step" when the final report is missing (rule in
/// `docs/C-197_TREAPTA4_VERDICT.md` §4, written before the repeated night).
pub fn median_window_step_us(rows: &[ProgressRow]) -> Option<u64> {
    let mut v: Vec<u64> = rows
        .iter()
        .map(|r| r.mean_step_us)
        .filter(|&x| x > 0)
        .collect();
    if v.is_empty() {
        return None;
    }
    v.sort_unstable();
    Some(v[(v.len() - 1) / 2])
}
