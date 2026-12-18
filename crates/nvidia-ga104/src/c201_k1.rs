//! C-201 point 3 (centre's evening review, 14 Dec 2026): the stability night is no longer repeated on its own; the K1
//! night (`PLAN-OS.md` 1.7, Kronos's recipe in the OS: package start, package windows, the recipe's clock, lot 6 ×
//! accumulation 4) stands in for it. The rule below re-registers, BEFORE any K1 run, what this crate judges on such a run:
//! N1–N3 of step 3.8, R-S1…R-S3 of the #513 leak and D1–D3 of the slow night, adapted to a run that ends at the recipe's
//! budget (not at `--pasi-513 N`). Written in `docs/C-201_P3_K1_REGULA.md`; this file only reads an OS report against it.
//!
//! - [`parse_end`]: how the long run ended (all steps, the recipe's budget, an urgent stop / `ore-max`).
//! - [`slow_quarters`]: D1–D3 on the first and the last quarter of the run, asked only when R-S2 says `No`.
//! - [`judge`]: the whole verdict of one K1 run (1.6 or 1.7).
//! - [`with_rows_file`]: puts the `procesorul in pasul` rows of their own small file back into a report that lost them.
//! - [`gate_for_night`]: this crate's advice before 1.7, from the 1.6 run and G1 of the P6-470 probe.
//! - [`predicted_steps`]: CALCUL, how many optimizer steps fit a budget at a given step time.
//!
//! Pure text and arithmetic on a report the caller pasted: nothing here touches (or simulates) the board.

use crate::c197_lent::{
    CpuRow, D1_WAIT_MAX_PERMILLE, D1_WAIT_MAX_US, D2_NODES_TIMES, D3_SHARE_PERMILLE, Slow,
    parse_cpu_rows, window,
};
use crate::c197_scurgere::{self, WARMUP_LAST_STEP};
use crate::c197_verdict::Answer;
use crate::c198_noapte::{self, NightVerdict};
use alloc::string::String;

/// The batch of the K1 row (lot 6 × accumulation 4 = Kronos's 24 windows per step, step 1.4).
pub const K1_BATCH: u64 = 6;
/// CALCUL (step 1.4, `docs/C-198_1.4_LOT6_ADUNARE4.md`): the board's time of one lot 6 × 4 step, µs.
pub const K1_STEP_US: u64 = 271_100;
/// The recipe budgets (seconds): 2 h = `S181_R0_t152` (152 min), the night = `S184_R0_t304` (304 min).
pub const K1_2H_BUDGET_S: u64 = 152 * 60;
pub const K1_NIGHT_BUDGET_S: u64 = 304 * 60;

/// How the long run ended, from the OS line `rularea lunga (--pasi-513 M, P6-431): n / R pasi[ (…)], …`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunEnd {
    /// No note: all `--pasi-513 N` steps ran.
    AllSteps,
    /// `(oprita la bugetul retetei dupa pasul R din M, P6-435 f)`: the recipe's clock, Kronos's own end.
    Budget,
    /// `(oprita de urgenta din hub …, C-200)`: an urgent stop from the hub or the list's `ore-max` (same path in the OS).
    Urgent,
}

/// Reads how the long run ended (`None`: no long-run line, e.g. the run never reached its end).
pub fn parse_end(text: &str) -> Option<RunEnd> {
    let line = text
        .lines()
        .find(|l| l.contains("rularea lunga (--pasi-513 "))?;
    Some(if line.contains("oprita de urgenta") {
        RunEnd::Urgent
    } else if line.contains("oprita la bugetul retetei") {
        RunEnd::Budget
    } else {
        RunEnd::AllSteps
    })
}

/// D1–D3 re-registered for K1 (rule §3.3): early = the first quarter (steps 11..=n/4), late = the last quarter
/// (steps > 3n/4); the questions are asked only when the late whole step is above 110 % of the early one (R-S2 `No`),
/// not 150 % as on the 400 000-step night. Same D1 / D2 / D3 thresholds as `c197_lent::judge`.
pub fn slow_quarters(rows: &[CpuRow]) -> Slow {
    let n = rows.iter().map(|r| r.step).max().unwrap_or(0);
    let (early, late) = if n >= 4 * (WARMUP_LAST_STEP + 1) {
        (
            window(rows, WARMUP_LAST_STEP + 1, n / 4),
            window(rows, n - n / 4 + 1, n),
        )
    } else {
        (None, None)
    };
    let all = |a| Slow {
        early,
        late,
        d1_processor: a,
        d2_allocator: a,
        d3_prep: a,
    };
    let (Some(e), Some(l)) = (early, late) else {
        return all(Answer::Undecided);
    };
    if c197_scurgere::rs2(e.whole_us, l.whole_us) != Answer::No {
        return all(Answer::NotApplicable);
    }
    let wait_max = (e.wait_us * D1_WAIT_MAX_PERMILLE / 1_000).max(D1_WAIT_MAX_US);
    let d1 = if l.wait_us <= wait_max && l.prep_us >= e.prep_us + e.wait_us {
        Answer::Yes
    } else if l.wait_us >= e.wait_us {
        Answer::No
    } else {
        Answer::Undecided
    };
    let d2 = if l.nodes >= e.nodes.saturating_mul(D2_NODES_TIMES) {
        Answer::Yes
    } else {
        Answer::No
    };
    let grow = l.whole_us - e.whole_us;
    let d3 = if l.prep_us.saturating_sub(e.prep_us) * 1_000 >= grow * D3_SHARE_PERMILLE {
        Answer::Yes
    } else {
        Answer::No
    };
    Slow {
        early,
        late,
        d1_processor: d1,
        d2_allocator: d2,
        d3_prep: d3,
    }
}

/// The verdict of one K1 run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct K1Verdict {
    pub end: Option<RunEnd>,
    /// N1 heat and N2 memory exactly as step 3.8 (`c198_noapte::judge`, batch 6); N3 replaced by [`K1Verdict::n3_errors`].
    pub night: NightVerdict,
    /// N3 for K1: a final report, the run ended by the recipe's budget (or all steps), n = R, #513 `TRECE`, chain passed
    /// → `Yes`; an urgent stop / `ore-max`, fewer steps, `NU TRECE` or a chain stop → `No`; no final report →
    /// `Undecided`.
    pub n3_errors: Answer,
    /// R-S1 heap, R-S2 speed (quarters), R-S3 power after 2 h (`c197_scurgere::judge`, same thresholds).
    pub leak: c197_scurgere::Verdict,
    /// D1–D3 (only when R-S2 = `No`).
    pub slow: Slow,
}

impl K1Verdict {
    /// N1, N2, N3 each `Yes` or `No`: the run counts towards step 3.8's seven nights (the 1.7 night only).
    pub fn has_verdict(&self) -> bool {
        [self.night.n1_heat, self.night.n2_memory, self.n3_errors]
            .iter()
            .all(|a| matches!(a, Answer::Yes | Answer::No))
    }

    /// Everything this crate judges said `Yes` (R-S3 may be `Undecided` only on a run shorter than 2 h).
    pub fn good(&self) -> bool {
        let base = [
            self.night.n1_heat,
            self.night.n2_memory,
            self.n3_errors,
            self.leak.rs1_heap,
            self.leak.rs2_speed,
        ]
        .iter()
        .all(|a| *a == Answer::Yes);
        base && matches!(self.leak.rs3_power, Answer::Yes | Answer::Undecided)
    }
}

/// The rule of `docs/C-201_P3_K1_REGULA.md` §3 on one K1 run's report. `power_after_2h_mw` = the first reading of
/// the board's power at least 2 h after the run started (the OS agent's rows), `None` when there is none.
pub fn judge(text: &str, power_after_2h_mw: Option<u64>) -> K1Verdict {
    let parsed = c198_noapte::parse_night(text);
    let night = c198_noapte::judge(&parsed, K1_BATCH);
    let end = parse_end(text);
    let final_report = !parsed.interrupted && parsed.run.result_line;
    let n3_errors = if !final_report {
        Answer::Undecided
    } else {
        let steps_done = matches!(parsed.long_run, Some((d, t, _)) if t > 0 && d >= t);
        let end_ok = matches!(end, Some(RunEnd::Budget) | Some(RunEnd::AllSteps));
        if end_ok && steps_done && parsed.run.result_513_passes && parsed.chain_ok == Some(true) {
            Answer::Yes
        } else {
            Answer::No
        }
    };
    let rows = parse_cpu_rows(text);
    // Rows cut out of the report: their quarters are not the run's, so D1–D3 cannot be asked.
    let slow = if c197_scurgere::rows_cut(text).is_some() {
        slow_quarters(&[])
    } else {
        slow_quarters(&rows)
    };
    K1Verdict {
        end,
        night,
        n3_errors,
        leak: c197_scurgere::judge(text, power_after_2h_mw),
        slow,
    }
}

/// The report with its `procesorul in pasul` rows replaced by those of `rows_file` (the same rows, saved whole in a small
/// file: copied off the stick for 1.7, written by the OS itself since P6-534). The report of a night loses its middle, so
/// [`judge`] on the report alone says `Undecided` for R-S2. `None` when the two cannot be shown to belong to one run: no
/// step in common, or a common step whose rows differ. Rows missing from `rows_file` too are still seen by
/// `c197_scurgere::rows_cut` in [`judge`].
pub fn with_rows_file(report: &str, rows_file: &str) -> Option<String> {
    let whole = parse_cpu_rows(rows_file);
    let mut common = 0usize;
    for r in parse_cpu_rows(report) {
        if let Some(w) = whole.iter().find(|w| w.step == r.step) {
            if *w != r {
                return None;
            }
            common += 1;
        }
    }
    if common == 0 {
        return None;
    }
    let is_row = |l: &str| !parse_cpu_rows(l).is_empty();
    let mut text = String::with_capacity(report.len() + rows_file.len());
    for l in report
        .lines()
        .filter(|l| !is_row(l))
        .chain(rows_file.lines().filter(|l| is_row(l)))
    {
        text.push_str(l);
        text.push('\n');
    }
    Some(text)
}

/// This crate's advice before the K1 night (rule §4): from the 1.6 run's verdict and G1 of the P6-470 probe
/// (`Answer::Undecided` when that probe has no verdict yet).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gate {
    /// Nothing more is needed from Cyber-GPU: the night may start (the centre decides).
    Ready,
    /// A `No` in the 1.6 run or in G1: the advice is not to start the night before the OS answers it.
    NotReady,
    /// Something is missing (no final report of 1.6, no G1): the centre decides without this crate's advice.
    Undecided,
}

pub fn gate_for_night(run_1_6: &K1Verdict, g1_free_list: Answer) -> Gate {
    let answers = [
        run_1_6.night.n1_heat,
        run_1_6.night.n2_memory,
        run_1_6.n3_errors,
        run_1_6.leak.rs1_heap,
        run_1_6.leak.rs2_speed,
        run_1_6.leak.rs3_power,
        g1_free_list,
    ];
    if answers.contains(&Answer::No) {
        Gate::NotReady
    } else if answers.iter().all(|a| *a == Answer::Yes) {
        Gate::Ready
    } else {
        Gate::Undecided
    }
}

/// CALCUL: optimizer steps that fit `budget_s` at `step_us` per step (checkpoints and the start not counted: the
/// recipe's clock leaves the checkpoints out, OS P6-435 h).
pub fn predicted_steps(budget_s: u64, step_us: u64) -> u64 {
    if step_us == 0 {
        return 0;
    }
    budget_s * 1_000_000 / step_us
}
