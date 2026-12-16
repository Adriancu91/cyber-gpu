//! C-201 point 3, the 1.6 run of 16 Dec 2026 (`cand-708e`): the OS went silent after the last step, while it released the
//! memory of the steps, so the report has no final part: no `procesorul in pasul` rows, no thermal summary, no result
//! line. This file reads what such a cut report still holds. It answers no rule on its own: `c201_k1::judge` says
//! `Undecided` for every missing row and that stays (`docs/C-201_1.6_CAND708E_VERDICT.md`).
//!
//! - [`parse_cut`]: how far the run got (the marks written as it went on, P6-444).
//! - [`rs1_progress`]: R-S1 as first written (`docs/C-197_SCURGEREA_513.md` §7: first to last `pe parcurs` row).
//! - [`step_drift_permille`]: informative, the last window's mean step over the first window's.
//! - [`parse_live_heap`]: the OS agent's `memorie: … (heap U / M KiB)` rows (every ~2 min, on the hub's live branch).
//!
//! Pure text and arithmetic on rows the caller pasted: nothing here touches (or simulates) the board.

use crate::c197_scurgere;
use crate::c197_verdict::{Answer, parse_progress_rows};
use crate::c198_noapte::parse_night;
use alloc::vec::Vec;

/// What a run whose report was cut after its steps left behind.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cut {
    /// `#513: pasii s-au oprit dupa R din N (fara eroare)`: R, N, and whether it says "without error".
    pub steps: Option<(u64, u64, bool)>,
    /// `#513: rezumatul gata (K randuri)`: the rows the OS had ready, in memory, at the last mark.
    pub summary_rows: Option<u64>,
    /// The board test came back (`testul s-a intors`): the report is not cut there.
    pub returned: bool,
}

impl Cut {
    /// The summary was ready and the test never came back: its rows are lost.
    pub fn lost_after_summary(&self) -> bool {
        self.summary_rows.is_some() && !self.returned
    }
}

fn number_after(line: &str, key: &str) -> Option<u64> {
    let r = &line[line.find(key)? + key.len()..];
    r[..r.find(|c: char| !c.is_ascii_digit()).unwrap_or(r.len())]
        .parse()
        .ok()
}

/// Reads the marks the OS writes into the list's report after the steps.
pub fn parse_cut(text: &str) -> Cut {
    let mut c = Cut::default();
    for line in text.lines() {
        if let Some(i) = line.find("pasii s-au oprit dupa ") {
            let r = &line[i..];
            if let (Some(done), Some(total)) = (
                number_after(r, "pasii s-au oprit dupa "),
                number_after(r, " din "),
            ) {
                c.steps = Some((done, total, r.contains("(fara eroare)")));
            }
        }
        if let Some(n) = number_after(line, "rezumatul gata (") {
            c.summary_rows = Some(n);
        }
        c.returned |= line.contains("testul s-a intors");
    }
    c
}

/// R-S1 on the `pe parcurs` rows: the heap's growth from the first to the last of them, at most 0.5 KiB per step between
/// them. One rounding MiB is not added: the rows are whole MiB, so a growth under 1 MiB may read as 0 or 1.
pub fn rs1_progress(text: &str) -> Answer {
    let rows = parse_progress_rows(text);
    let (Some(a), Some(b)) = (rows.first(), rows.last()) else {
        return Answer::Undecided;
    };
    match parse_night(text).heap_first_last_mib {
        Some((h0, h1)) => {
            c197_scurgere::rs1(h1.saturating_sub(h0) << 20, b.step.saturating_sub(a.step))
        }
        None => Answer::Undecided,
    }
}

/// Informative (R-S2 itself is read on the medians of the `procesorul in pasul` rows): the last window's mean whole step in
/// ‰ of the first window's.
pub fn step_drift_permille(text: &str) -> Option<u64> {
    let rows = parse_progress_rows(text);
    if rows.len() < 2 {
        return None;
    }
    let (a, b) = (rows.first()?.mean_step_us, rows.last()?.mean_step_us);
    (a > 0).then(|| b * 1_000 / a)
}

/// The heap in use (KiB) of every `memorie: … (heap U / M KiB)` row, in order.
pub fn parse_live_heap(text: &str) -> Vec<u64> {
    text.lines()
        .filter(|l| l.contains("memorie: ") && l.trim_end().ends_with(" KiB)"))
        .filter_map(|l| number_after(l, "(heap "))
        .collect()
}
