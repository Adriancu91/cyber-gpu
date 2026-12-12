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
