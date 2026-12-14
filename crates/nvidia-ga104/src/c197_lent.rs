//! C-197, the centre's note of 14 Dec 2026 04:50: in the repeated night 13→14 (`cand-673b`, OS `0253da9`) the board
//! drew ~283 W for the first ~45 min, then less and less (~190 W after 2 h, ~106 W after 9 h) at P0, 49–54 °C, no
//! thermal reason, load low. The question: a slower step on the board, a wait on something else, or a reduced power
//! mode? The rule D1–D3 and the predictions were written BEFORE the night's report was read, in
//! `docs/C-197_NOAPTE_1314_PUTERE_MICA.md`; this file only reads the OS's rows against them.
//!
//! - [`parse_cpu_rows`]: the OS rows `procesorul in pasul N (us): …; alocatorul a parcurs X noduri` (P6-396 / P6-431,
//!   `gpu_i14.rs`: steps 1–10, every 1 000th in a night, the last).
//! - [`judge`]: D1 the board waits for the processor (not slower itself), D2 the kernel allocator's walk grew, D3 the
//!   growth is in "preparing the next step" (the work the processor does while the board runs the step).
//! - [`slow_onset_step`]: the first `pe parcurs` window whose mean whole step is ≥ 110 % of the first window.
//!
//! Pure text and arithmetic on a report the caller pasted: nothing here touches (or simulates) the board.

use crate::c197_verdict::{Answer, ProgressRow};
use alloc::vec::Vec;

/// A row whose "results + journal + row" part is at least this long holds a checkpoint write (tens of seconds):
/// it is left out of the medians (µs).
pub const CHECKPOINT_ROW_US: u64 = 1_000_000;
/// Early rows: steps up to this one (the night's first checkpoint interval).
pub const EARLY_LAST_STEP: u64 = 20_000;
/// Late rows: steps from this one on.
pub const LATE_FIRST_STEP: u64 = 100_000;
/// D1: the late whole step must be at least this many ‰ of the early one for the question to have an object.
pub const D1_SLOW_PERMILLE: u64 = 1_500;
/// D1: the late wait for the board is at most this many ‰ of the early wait (the board finishes before the processor)…
pub const D1_WAIT_MAX_PERMILLE: u64 = 250;
/// …or at most this, µs (whichever is larger).
pub const D1_WAIT_MAX_US: u64 = 2_000;
/// D2: the late nodes walked per step are at least this many times the early ones.
pub const D2_NODES_TIMES: u64 = 10;
/// D3: "preparing the next step" carries at least this many ‰ of the whole step's growth.
pub const D3_SHARE_PERMILLE: u64 = 700;
/// [`slow_onset_step`]: a window is "slow" at this many ‰ of the first window's mean.
pub const ONSET_PERMILLE: u64 = 1_100;

/// One `procesorul in pasul N (us)` row: the eight parts in the OS's order, and the allocator's nodes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpuRow {
    pub step: u64,
    /// `pregatit aici`, `partile lui trimise aici`, `pasul urmator pregatit`, `asteptarea partilor`,
    /// `partile urmatoare trimise`, `tabloul sub sarcina`, `rezultatele + jurnalul + randul`, `tabloul dupa pas` (µs).
    pub parts_us: [u64; 8],
    /// `alocatorul a parcurs X noduri` (free-list nodes walked during the step).
    pub nodes: u64,
}

impl CpuRow {
    /// The whole step as the processor saw it (the sum of the eight parts), µs.
    pub fn whole_us(&self) -> u64 {
        self.parts_us.iter().sum()
    }
    /// "Preparing the next step" (done while the board runs this step), µs.
    pub fn prep_us(&self) -> u64 {
        self.parts_us[2]
    }
    /// "Waiting for the parts" (the board still running after the preparation), µs.
    pub fn wait_us(&self) -> u64 {
        self.parts_us[3]
    }
    fn checkpoint(&self) -> bool {
        self.parts_us[6] >= CHECKPOINT_ROW_US
    }
}

const PART_KEYS: [&str; 8] = [
    "pregatit aici ",
    "partile lui trimise aici ",
    "pasul urmator pregatit ",
    "asteptarea partilor ",
    "partile urmatoare trimise ",
    "tabloul sub sarcina ",
    "rezultatele + jurnalul + randul ",
    "tabloul dupa pas ",
];

fn first_number(s: &str) -> Option<u64> {
    let d: &str = &s[..s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len())];
    d.parse().ok()
}

fn after(s: &str, key: &str) -> Option<u64> {
    s.find(key).and_then(|i| first_number(&s[i + key.len()..]))
}

/// All `procesorul in pasul N (us): …` rows of a report, in order (rows missing a part are skipped).
pub fn parse_cpu_rows(text: &str) -> Vec<CpuRow> {
    const KEY: &str = "procesorul in pasul ";
    let mut rows = Vec::new();
    for line in text.lines() {
        let Some(i) = line.find(KEY) else { continue };
        let r = &line[i + KEY.len()..];
        let Some(step) = first_number(r) else {
            continue;
        };
        if !r[r.find(|c: char| !c.is_ascii_digit()).unwrap_or(r.len())..].starts_with(" (us)") {
            continue;
        }
        let mut parts_us = [0u64; 8];
        let mut ok = true;
        for (k, key) in PART_KEYS.iter().enumerate() {
            match after(r, key) {
                Some(v) => parts_us[k] = v,
                None => ok = false,
            }
        }
        let Some(nodes) = after(r, "alocatorul a parcurs ") else {
            continue;
        };
        if ok {
            rows.push(CpuRow {
                step,
                parts_us,
                nodes,
            });
        }
    }
    rows
}

fn median(mut v: Vec<u64>) -> Option<u64> {
    if v.is_empty() {
        return None;
    }
    v.sort_unstable();
    Some(v[(v.len() - 1) / 2])
}

/// The medians of one group of rows (checkpoint rows left out), µs and nodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Medians {
    pub rows: usize,
    pub whole_us: u64,
    pub prep_us: u64,
    pub wait_us: u64,
    pub nodes: u64,
}

fn medians(rows: &[CpuRow], keep: impl Fn(&CpuRow) -> bool) -> Option<Medians> {
    let g: Vec<&CpuRow> = rows.iter().filter(|r| !r.checkpoint() && keep(r)).collect();
    Some(Medians {
        rows: g.len(),
        whole_us: median(g.iter().map(|r| r.whole_us()).collect())?,
        prep_us: median(g.iter().map(|r| r.prep_us()).collect())?,
        wait_us: median(g.iter().map(|r| r.wait_us()).collect())?,
        nodes: median(g.iter().map(|r| r.nodes).collect())?,
    })
}

/// The medians of the rows with `first_step <= step <= last_step` (checkpoint rows left out); `None` when the window
/// holds no row. Added for the verdict R-S1…R-S3 (`crate::c197_scurgere`).
pub fn window(rows: &[CpuRow], first_step: u64, last_step: u64) -> Option<Medians> {
    medians(rows, |r| r.step >= first_step && r.step <= last_step)
}

/// The verdict on the slow night.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slow {
    /// Early rows (steps 11..=20 000; steps 1–10 are the warm-up).
    pub early: Option<Medians>,
    /// Late rows (steps ≥ 100 000).
    pub late: Option<Medians>,
    /// D1: the board waits for the processor (it is not slower itself).
    pub d1_processor: Answer,
    /// D2: the allocator's walk per step grew ≥ 10×.
    pub d2_allocator: Answer,
    /// D3: "preparing the next step" carries ≥ 70 % of the growth.
    pub d3_prep: Answer,
}

/// The rule D1–D3 (`docs/C-197_NOAPTE_1314_PUTERE_MICA.md` §4, written before the report was read).
///
/// - No early or no late rows: all `Undecided`.
/// - Late whole step < 150 % of the early one: the night was not slow in these rows → all `NotApplicable`.
/// - D1 `Yes`: late wait ≤ max(25 % of the early wait, 2 ms) **and** late preparation ≥ the early preparation + wait
///   (the processor's part alone is longer than the board's whole step was). `No`: late wait ≥ the early wait (the
///   board itself takes longer). Otherwise `Undecided`.
/// - D2 `Yes`: late nodes ≥ 10 × early nodes; `No` otherwise.
/// - D3 `Yes`: (late − early) preparation ≥ 70 % of (late − early) whole step; `No` otherwise.
pub fn judge(rows: &[CpuRow]) -> Slow {
    let early = medians(rows, |r| r.step > 10 && r.step <= EARLY_LAST_STEP);
    let late = medians(rows, |r| r.step >= LATE_FIRST_STEP);
    let (Some(e), Some(l)) = (early, late) else {
        return Slow {
            early,
            late,
            d1_processor: Answer::Undecided,
            d2_allocator: Answer::Undecided,
            d3_prep: Answer::Undecided,
        };
    };
    if l.whole_us * 1_000 < e.whole_us * D1_SLOW_PERMILLE {
        return Slow {
            early,
            late,
            d1_processor: Answer::NotApplicable,
            d2_allocator: Answer::NotApplicable,
            d3_prep: Answer::NotApplicable,
        };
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
    let prep_grow = l.prep_us.saturating_sub(e.prep_us);
    let d3 = if prep_grow * 1_000 >= grow * D3_SHARE_PERMILLE {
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

/// The step of the first `pe parcurs` window whose mean whole step is ≥ 110 % of the first window's (`None`: never,
/// or no rows).
pub fn slow_onset_step(rows: &[ProgressRow]) -> Option<u64> {
    let first = rows.iter().find(|r| r.mean_step_us > 0)?.mean_step_us;
    rows.iter()
        .find(|r| r.mean_step_us * 1_000 >= first * ONSET_PERMILLE)
        .map(|r| r.step)
}

/// The share of a step the board is busy (‰), when its own work is `board_us` and the whole step `whole_us`. The
/// basis of the power reading in the note: board power ≈ idle + share × (full − idle).
pub fn busy_permille(board_us: u64, whole_us: u64) -> u64 {
    if whole_us == 0 {
        return 0;
    }
    (board_us.min(whole_us) * 1_000) / whole_us
}
