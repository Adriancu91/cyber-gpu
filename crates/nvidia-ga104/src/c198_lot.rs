//! C-198 step 1.4 (`PLAN-OS.md` in the hub): Kronos's shape (24 windows per optimizer step) in the board's memory as
//! batch 6 × accumulation 4 (`--adunare-loturi-4`, OS P6-447), because batch 12 × 2 does not fit (os, 11 Dec 18:03).
//! The arithmetic, the predictions and the rule R1–R3 were written BEFORE the 200-step probe, in
//! `docs/C-198_1.4_LOT6_ADUNARE4.md`; this file only reads an OS report against them.
//!
//! - [`parse_accum_row`]: the OS line `adunarea N = …` (both the N = 2 text and the P6-447 text for N > 2).
//! - [`parse_run`]: the long run's step count, the weights that are not numbers, the median step times and the
//!   `REZULTAT TEST PLACA` verdict of the #513 part.
//! - [`judge`]: R1 (memory), R2 (the run), R3 (speed, informative).
//! - [`step_us_for`]: the step time at `n` micro-batches from the measured step at 1 and 2 (CALCUL).
//!
//! Pure text and arithmetic on a report the caller pasted: nothing here touches (or simulates) the board.

use crate::c197_verdict::Answer;
use crate::f7_verdict::{Band, Place};

/// The reserve the OS keeps above everything it maps (DECIZII 25 Nov 11:55), MiB.
pub const RESERVE_MIB: u64 = 256;
/// R1: one copy of the chain zones at batch 6, KiB (MEASURED 7 Dec 11:05: 381 392 KiB), accepted band 360–390 MiB.
pub const COPY_KIB_BAND: (u64, u64) = (360 * 1024, 390 * 1024);
/// MEASURED (7 Dec 11:05, batch 6 × 2): one copy of the chain zones, KiB.
pub const COPY6_KIB_MEASURED: u64 = 381_392;
/// MEASURED (7 Dec 11:05, batch 6 × 2): VRAM free before the copies, MiB.
pub const FREE6_BEFORE_MIB_MEASURED: u64 = 2_024;
/// MEASURED (os-620, 7 Dec 10:45): the batch-6 witness step on the board, µs.
pub const STEP6_N1_US: u64 = 70_254;
/// MEASURED (7 Dec 11:05): batch 6 × accumulation 2 on the board, median of 10 steps, µs.
pub const STEP6_N2_US: u64 = 137_193;
/// R3: the board's median step at batch 6 × 4, µs (271.1 ms ± 3 %).
pub const R3_STEP_US: Band = Band::new(263_000, 279_000);
/// The steps the probe asks for.
pub const PROBE_STEPS: u64 = 200;
/// The windows (sequences of 512) per optimizer step in Kronos's recipe (`--lot 12 --adunare 2`).
pub const KRONOS_WINDOWS: u64 = 24;

/// The OS line of the accumulation's memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AccumRow {
    /// Micro-batches per step.
    pub n: u64,
    /// The `acc` area, MiB.
    pub acc_mib: u64,
    /// Copies of the chain zones (n − 1).
    pub copies: u64,
    /// One copy, KiB.
    pub copy_kib: u64,
    /// Zones in one copy.
    pub zones_each: u64,
    /// VRAM free before the copies, MiB.
    pub free_before_mib: u64,
}

impl AccumRow {
    /// MiB left after the copies (negative = the OS would have refused). KiB rounded down to MiB at the end.
    pub fn free_after_mib(&self) -> i64 {
        self.free_before_mib as i64 - ((self.copies * self.copy_kib) / 1024) as i64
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

/// Reads the last `adunarea N = …` line of the report. The N = 2 text says `a doua copie a zonelor lantului X KiB
/// in VRAM (Z zone`; the P6-447 text says `K copii ale zonelor lantului, X KiB fiecare, in VRAM (Z zone fiecare`.
pub fn parse_accum_row(text: &str) -> Option<AccumRow> {
    let mut out = None;
    for line in text.lines() {
        let Some(i) = line.find("adunarea N = ") else {
            continue;
        };
        let rest = &line[i..];
        let Some(n) = after(rest, "adunarea N = ") else {
            continue;
        };
        let Some(acc_mib) = after(rest, "zona acc ") else {
            continue;
        };
        let (copies, copy_kib, zones_each) =
            if let Some(kib) = after(rest, "a doua copie a zonelor lantului ") {
                (1, kib, after(rest, "in VRAM (").unwrap_or(0))
            } else if let Some(j) = rest.find(" copii ale zonelor lantului, ") {
                // The count is the number right before " copii".
                let head = &rest[..j];
                let start = head
                    .rfind(|c: char| !c.is_ascii_digit())
                    .map_or(0, |k| k + 1);
                let Some(k) = first_number(&head[start..]) else {
                    continue;
                };
                let Some(kib) = after(&rest[j..], " copii ale zonelor lantului, ") else {
                    continue;
                };
                (k, kib, after(&rest[j..], "in VRAM (").unwrap_or(0))
            } else {
                continue;
            };
        let Some(free_before_mib) = after(rest, "VRAM liber inainte ") else {
            continue;
        };
        out = Some(AccumRow {
            n,
            acc_mib,
            copies,
            copy_kib,
            zones_each,
            free_before_mib,
        });
    }
    out
}

/// What the report says about the long run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RunRows {
    /// `R pasi rulati din M`: (R, M).
    pub steps: Option<(u64, u64)>,
    /// `N care nu sunt numere` of the weights read at the end.
    pub nonfinite_weights: Option<u64>,
    /// `timpul pe pas (median, … pasi): placa U us` of the #513 run.
    pub board_median_us: Option<u64>,
    /// `… ; pasul intreg W us` on the same line.
    pub whole_median_us: Option<u64>,
    /// The `REZULTAT TEST PLACA` line exists.
    pub result_line: bool,
    /// The #513 part of that line says `TRECE` (not `NU TRECE`).
    pub result_513_passes: bool,
    /// The OS refused for memory or did not run the #513 step (`NU INCAPE`, `nu incap`, `NU A RULAT` on a #513 line).
    pub refused: bool,
}

const TAG_513: &str = "antrenare #513 pe placa (arena in VRAM)";

/// Reads the run rows of the #513 part of the report.
pub fn parse_run(text: &str) -> RunRows {
    let mut r = RunRows::default();
    for line in text.lines() {
        if line.starts_with("REZULTAT TEST PLACA") {
            r.result_line = true;
            if let Some(i) = line.find(&alloc::format!("{TAG_513}: ")) {
                let rest = &line[i + TAG_513.len() + 2..];
                r.result_513_passes = rest.starts_with("TRECE");
            }
            continue;
        }
        if !line.contains(TAG_513) {
            continue;
        }
        if line.contains("NU INCAPE") || line.contains("nu incap") || line.contains("NU A RULAT") {
            r.refused = true;
        }
        if let Some(i) = line.find(" pasi rulati din ") {
            let head = &line[..i];
            let start = head
                .rfind(|c: char| !c.is_ascii_digit())
                .map_or(0, |k| k + 1);
            if let (Some(ran), Some(asked)) = (
                first_number(&head[start..]),
                first_number(&line[i + " pasi rulati din ".len()..]),
            ) {
                r.steps = Some((ran, asked));
            }
        }
        if let Some(i) = line.find("greutatile la sfarsit: ") {
            let rest = &line[i..];
            if let Some(j) = rest.find(" care nu sunt numere") {
                let head = &rest[..j];
                let start = head
                    .rfind(|c: char| !c.is_ascii_digit())
                    .map_or(0, |k| k + 1);
                r.nonfinite_weights = first_number(&head[start..]);
            }
        }
        if line.contains("timpul pe pas (median, ") {
            if let Some(u) = after(line, "pasi): placa ") {
                r.board_median_us = Some(u);
            }
            if let Some(w) = after(line, "pasul intreg ") {
                r.whole_median_us = Some(w);
            }
        }
    }
    r
}

/// The verdict of the 1.4 probe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Verdict14 {
    /// R1: the 3 copies fit, each 360–390 MiB, at least the reserve left.
    pub r1_memory: Answer,
    /// R2: 200 / 200 steps, 0 weights that are not numbers, the #513 part `TRECE`.
    pub r2_run: Answer,
    /// R3 (informative): the board's median step against 263–279 ms; `None` when the line is missing.
    pub r3_speed: Option<Place>,
    /// Step 1.4 done on the Cyber-GPU side (R1 and R2 both Yes).
    pub shape_fits_and_runs: bool,
}

/// Judges a report of the probe `test-placa --baza --pas-q8-adunare-2 --viteza-513 --lot-513 6 --pasi-513 200
/// --adunare-loturi-4` by the rule of `docs/C-198_1.4_LOT6_ADUNARE4.md` §4.
pub fn judge(text: &str) -> Verdict14 {
    let run = parse_run(text);
    let row = parse_accum_row(text).filter(|a| a.n == 4);
    let r1 = match row {
        Some(a) => {
            let size_ok = (COPY_KIB_BAND.0..=COPY_KIB_BAND.1).contains(&a.copy_kib);
            if a.copies == 3 && size_ok && a.free_after_mib() >= RESERVE_MIB as i64 {
                Answer::Yes
            } else if a.free_after_mib() < RESERVE_MIB as i64 {
                Answer::No
            } else {
                Answer::Undecided
            }
        }
        None if run.refused => Answer::No,
        None => Answer::Undecided,
    };
    let r2 = if !run.result_line {
        Answer::Undecided
    } else if run.steps == Some((PROBE_STEPS, PROBE_STEPS))
        && run.nonfinite_weights == Some(0)
        && run.result_513_passes
        && !run.refused
    {
        Answer::Yes
    } else {
        Answer::No
    };
    Verdict14 {
        r1_memory: r1,
        r2_run: r2,
        r3_speed: run.board_median_us.map(|u| R3_STEP_US.place(u as u32)),
        shape_fits_and_runs: r1 == Answer::Yes && r2 == Answer::Yes,
    }
}

/// CALCUL: the board step at `n` micro-batches from the measured steps at 1 and 2 (every micro-batch past the first
/// adds its chain and one `vadd`; the optimizer runs once). `n` ≥ 1.
pub fn step_us_for(n: u64, step1_us: u64, step2_us: u64) -> u64 {
    let d = step2_us.saturating_sub(step1_us);
    step1_us + d * n.saturating_sub(1)
}

/// CALCUL: symbols per second for `windows` windows of 512 in `step_us`.
pub fn symbols_per_s(windows: u64, step_us: u64) -> u64 {
    if step_us == 0 {
        return 0;
    }
    windows * 512 * 1_000_000 / step_us
}
