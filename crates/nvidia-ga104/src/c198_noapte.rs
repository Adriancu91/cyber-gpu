//! C-198 step 3.8 (`PLAN-OS.md` in the hub): the verdict after every night in the OS — heat, memory, the board's
//! errors — and the E10 retry (OS P6-413). The rule N1–N4 and the predictions were written BEFORE the repeated night
//! 13→14 Dec, in `docs/C-198_3.8_VERDICT_NOAPTE.md`; this file only reads a night's OS report against them.
//!
//! - [`parse_night`]: the OS lines a night leaves (thermal summary, arena, long run, checkpoints, `pe parcurs` rows,
//!   `REZULTAT TEST PLACA`, the E10 marks, `== INTRERUPT`).
//! - [`judge`]: N1 heat, N2 memory, N3 the board's errors, N4 the E10 retry; a night "has a verdict" when N1–N3 are each
//!   `Yes` or `No` (the plan's gate: 7 nights with a verdict).
//!
//! Pure text and arithmetic on a report the caller pasted: nothing here touches (or simulates) the board.

use crate::c197_verdict::{Answer, ProgressRow, median_window_step_us, parse_progress_rows};
use crate::c198_lot::{RunRows, parse_run};
use alloc::vec::Vec;

/// N1: the OS's thermal watch slows at 80 °C and stops at 85 °C (DECIZII 27 Nov). `Yes` only below the first.
pub const N1_TEMP_OK_MAX_C: u32 = 79;
/// N1: at or above this, `No` (the stop temperature).
pub const N1_TEMP_STOP_C: u32 = 85;
/// N2: the reserve the OS keeps above the arena (DECIZII 25 Nov 11:55), MiB.
pub const N2_RESERVE_MIB: u64 = 256;
/// N2: the most the host heap may grow between the first and the last `pe parcurs` row, MiB (the first night's
/// silence came from ~800 000 small heap texts, P6-444).
pub const N2_HEAP_GROWTH_MAX_MIB: u64 = 64;
/// Informative: the witness whole step at batch 6 (os-673 3A bis, 70.75 ms), µs.
pub const WITNESS_STEP_US: u64 = 70_750;

/// What the thermal summary line says (`kw ceas termic rezumat: …`, OS `gpu_golden.rs`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ThermalRow {
    pub reads: u64,
    pub temp_min_c: Option<u32>,
    pub temp_max_c: Option<u32>,
    pub power_max_mw: Option<u64>,
    /// `0x20 notat (C-197): N intinderi`.
    pub c197_stretches: u64,
    /// `cea mai lunga X ms`.
    pub c197_longest_ms: Option<u64>,
    /// `; oprirea ceasului: …` (the watch stopped the steps).
    pub stopped: bool,
}

/// The arena line (`arena aleasa A MiB (lot L x 512) + …; VRAM liber F MiB, …`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaRow {
    pub arena_mib: u64,
    pub batch: u64,
    pub free_mib: u64,
}

impl ArenaRow {
    /// MiB left above the arena (negative = the OS would have refused).
    pub fn left_mib(&self) -> i64 {
        self.free_mib as i64 - self.arena_mib as i64
    }
}

/// How the E10 retry went in this report (OS P6-413, `ciclu.rs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum E10 {
    /// No E10 mark anywhere.
    NotSeen,
    /// `(E10 la prima incercare, reincercat o data: …)` and the second run's chain passed (`toti pasii au trecut`).
    RetriedOk,
    /// Retried, and the second run stopped again.
    RetriedFailed,
    /// `E10 recunoscut` without the retry text: the row was not run again.
    NotRetried,
}

/// Everything [`judge`] needs from one night's report.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Night {
    pub thermal: Option<ThermalRow>,
    pub arena: Option<ArenaRow>,
    /// The long run's rows (steps, weights that are not numbers, `TRECE`, refusals), read by `c198_lot::parse_run`.
    pub run: RunRows,
    /// `rularea lunga (--pasi-513 M, P6-431): n / M pasi, toate pierderile si normele numere: DA|NU` → (n, M, DA).
    pub long_run: Option<(u64, u64, bool)>,
    /// Checkpoint lines with `ATENTIE: N valori care nu sunt numere` (sum of N).
    pub checkpoint_nonfinite: u64,
    /// Checkpoint lines with `EROARE la scriere` (the disk, not the board: noted, not judged).
    pub checkpoint_write_errors: u64,
    /// The `pe parcurs` rows (P6-444).
    pub progress: Vec<ProgressRow>,
    /// Host heap used at the first and the last `pe parcurs` row, MiB.
    pub heap_first_last_mib: Option<(u64, u64)>,
    /// The report says `== INTRERUPT` (the list did not finish).
    pub interrupted: bool,
    /// The `REZULTAT TEST PLACA` line's chain part: `Some(true)` = `toti pasii au trecut`, `Some(false)` = `oprit la …`
    /// other than the planned `tur-dupa` stop.
    pub chain_ok: Option<bool>,
    pub e10: Option<E10>,
}

fn first_number(s: &str) -> Option<u64> {
    let s = s.trim_start();
    let end = s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());
    s[..end].parse().ok()
}

fn after(s: &str, key: &str) -> Option<u64> {
    s.find(key).and_then(|i| first_number(&s[i + key.len()..]))
}

/// The number written right before `key` (`… 61 care nu …` → 61).
fn before(s: &str, key: &str) -> Option<u64> {
    let j = s.find(key)?;
    let head = &s[..j];
    let start = head
        .rfind(|c: char| !c.is_ascii_digit())
        .map_or(0, |k| k + 1);
    first_number(&head[start..])
}

/// Reads the thermal summary (the last one in the report).
pub fn parse_thermal(text: &str) -> Option<ThermalRow> {
    const KEY: &str = "kw ceas termic rezumat: ";
    let mut out = None;
    for line in text.lines() {
        let Some(i) = line.find(KEY) else { continue };
        let r = &line[i + KEY.len()..];
        let mut t = ThermalRow {
            reads: first_number(r).unwrap_or(0),
            ..ThermalRow::default()
        };
        if let Some(k) = r.find("temperatura ") {
            let rest = &r[k + "temperatura ".len()..];
            t.temp_min_c = first_number(rest).map(|x| x as u32);
            t.temp_max_c = rest
                .find("..")
                .and_then(|d| first_number(&rest[d + 2..]))
                .map(|x| x as u32);
        }
        t.power_max_mw = after(r, "puterea maxima ");
        t.c197_stretches = before(r, " intinderi").unwrap_or(0);
        t.c197_longest_ms = after(r, "cea mai lunga ");
        t.stopped = r.contains("; oprirea ceasului: ");
        out = Some(t);
    }
    out
}

/// Reads one night's report.
pub fn parse_night(text: &str) -> Night {
    let mut n = Night {
        thermal: parse_thermal(text),
        run: parse_run(text),
        progress: parse_progress_rows(text),
        ..Night::default()
    };
    let mut heap_first = None;
    let mut heap_last = None;
    let mut e10_mark = false;
    let mut e10_retry: Option<bool> = None;
    for line in text.lines() {
        if line.starts_with("== INTRERUPT") {
            n.interrupted = true;
        }
        if line.contains("E10 recunoscut") {
            e10_mark = true;
        }
        if let Some(i) = line.find("(E10 la prima incercare, reincercat o data: ") {
            // The second run's result is written first (`ciclu.rs`, `e10_retried`).
            e10_retry = Some(line[..i].contains("toti pasii au trecut"));
        }
        if line.starts_with("REZULTAT TEST PLACA") {
            if line.contains("rezultat lant: toti pasii au trecut") {
                n.chain_ok = Some(true);
            } else if let Some(k) = line.find("rezultat lant: oprit la ") {
                let at = &line[k + "rezultat lant: oprit la ".len()..];
                // `tur-dupa` = the planned end of the chain after the #513 part (os-673 nights pass with it).
                n.chain_ok = Some(at.starts_with("tur-dupa"));
            }
        }
        if let Some(i) = line.find("arena aleasa ") {
            let r = &line[i..];
            if let (Some(a), Some(f)) = (after(r, "arena aleasa "), after(r, "VRAM liber ")) {
                n.arena = Some(ArenaRow {
                    arena_mib: a,
                    batch: after(r, "(lot ").unwrap_or(0),
                    free_mib: f,
                });
            }
        }
        if let Some(i) = line.find("rularea lunga (--pasi-513 ") {
            let r = &line[i..];
            if let Some(j) = r.find("): ") {
                let body = &r[j + 3..];
                if let (Some(done), Some(total)) = (first_number(body), after(body, " / ")) {
                    let ok = body.contains("numere: DA");
                    n.long_run = Some((done, total, ok));
                }
            }
        }
        if line.contains("punct de control dupa pasul ") {
            if line.contains("ATENTIE: ") {
                n.checkpoint_nonfinite += before(line, " valori care nu sunt numere").unwrap_or(0);
            }
            if line.contains("EROARE la scriere") {
                n.checkpoint_write_errors += 1;
            }
        }
        let heap = if line.contains("#513 pasul ") {
            after(line, "; heap ")
        } else {
            None
        };
        if let Some(h) = heap {
            heap_first.get_or_insert(h);
            heap_last = Some(h);
        }
    }
    n.heap_first_last_mib = heap_first.zip(heap_last);
    n.e10 = Some(match (e10_retry, e10_mark) {
        (Some(true), _) => E10::RetriedOk,
        (Some(false), _) => E10::RetriedFailed,
        (None, true) => E10::NotRetried,
        (None, false) => E10::NotSeen,
    });
    n
}

/// The verdict of one night.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NightVerdict {
    /// N1 heat: the thermal summary exists, no stop by the watch, the highest temperature ≤ 79 °C → `Yes`; a stop or
    /// ≥ 85 °C → `No`; 80–84 °C → `Yes` with [`NightVerdict::heat_warning`]; no summary → `Undecided`.
    pub n1_heat: Answer,
    pub heat_warning: bool,
    /// N2 memory: the arena of the asked batch with ≥ 256 MiB left, 0 weights / checkpoint values that are not numbers,
    /// all losses and norms numbers, the host heap grown ≤ 64 MiB between the first and the last `pe parcurs` row →
    /// `Yes`; any of them broken → `No`; a needed line missing → `Undecided`.
    pub n2_memory: Answer,
    /// N3 the board's errors: all steps done (`n / M`, n = M), the #513 part `TRECE`, the chain passed (or stopped at
    /// the planned `tur-dupa`) → `Yes`; fewer steps with a final report, `NU TRECE` or a chain stop → `No`; no final
    /// report (`== INTRERUPT` or no `REZULTAT` line) → `Undecided`.
    pub n3_errors: Answer,
    /// N4 the E10 retry (not part of "a verdict"): `Yes` = retried once and passed; `No` = retried and failed, or
    /// recognised but not retried; `NotApplicable` = no E10 this night.
    pub n4_e10: Answer,
    /// Informative: the median of the per-window mean steps (µs), when the `pe parcurs` rows exist.
    pub median_window_step_us: Option<u64>,
}

impl NightVerdict {
    /// N1–N3 each `Yes` or `No`: the night counts towards the plan's 7.
    pub fn has_verdict(&self) -> bool {
        [self.n1_heat, self.n2_memory, self.n3_errors]
            .iter()
            .all(|a| matches!(a, Answer::Yes | Answer::No))
    }

    /// N1–N3 all `Yes`.
    pub fn good(&self) -> bool {
        [self.n1_heat, self.n2_memory, self.n3_errors]
            .iter()
            .all(|a| *a == Answer::Yes)
    }
}

/// Applies the rule N1–N4 (`docs/C-198_3.8_VERDICT_NOAPTE.md` §2, written before the night) to one night,
/// `asked_batch` = the `--lot-513` of the night's row (6 today).
pub fn judge(n: &Night, asked_batch: u64) -> NightVerdict {
    let (n1_heat, heat_warning) = match n.thermal {
        None => (Answer::Undecided, false),
        Some(t) if t.stopped => (Answer::No, false),
        Some(t) => match t.temp_max_c {
            None => (Answer::Undecided, false),
            Some(c) if c >= N1_TEMP_STOP_C => (Answer::No, false),
            Some(c) => (Answer::Yes, c > N1_TEMP_OK_MAX_C),
        },
    };

    // N2: a broken part answers `No` at once; otherwise every part must be present for `Yes`.
    let mut broken = n.run.refused || n.checkpoint_nonfinite > 0;
    let mut missing = false;
    match n.arena {
        Some(a) => {
            if a.batch != asked_batch || a.left_mib() < N2_RESERVE_MIB as i64 {
                broken = true;
            }
        }
        None => missing = true,
    }
    match n.run.nonfinite_weights {
        Some(0) => {}
        Some(_) => broken = true,
        None => missing = true,
    }
    match n.long_run {
        Some((_, _, true)) => {}
        Some((_, _, false)) => broken = true,
        None => missing = true,
    }
    match n.heap_first_last_mib {
        Some((a, b)) => {
            if b.saturating_sub(a) > N2_HEAP_GROWTH_MAX_MIB {
                broken = true;
            }
        }
        None => missing = true,
    }
    let n2_memory = if broken {
        Answer::No
    } else if missing {
        Answer::Undecided
    } else {
        Answer::Yes
    };

    let final_report = !n.interrupted && n.run.result_line;
    let n3_errors = if !final_report {
        Answer::Undecided
    } else {
        let steps_done = match n.long_run {
            Some((d, t, _)) => t > 0 && d >= t,
            None => false,
        };
        if steps_done && n.run.result_513_passes && n.chain_ok == Some(true) {
            Answer::Yes
        } else {
            Answer::No
        }
    };

    let n4_e10 = match n.e10 {
        Some(E10::RetriedOk) => Answer::Yes,
        Some(E10::RetriedFailed) | Some(E10::NotRetried) => Answer::No,
        _ => Answer::NotApplicable,
    };

    NightVerdict {
        n1_heat,
        heat_warning,
        n2_memory,
        n3_errors,
        n4_e10,
        median_window_step_us: median_window_step_us(&n.progress),
    }
}

/// How many of the given nights count towards the plan's gate (7 nights with a verdict), and how many were good.
pub fn tally(nights: &[NightVerdict]) -> (usize, usize) {
    (
        nights.iter().filter(|v| v.has_verdict()).count(),
        nights.iter().filter(|v| v.good()).count(),
    )
}
