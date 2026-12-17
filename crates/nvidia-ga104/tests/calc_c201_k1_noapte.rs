//! T486 (CALCUL): the K1 night 1.7 (`cand-739c`, OS `7edb295`, `cyber-gpu` `5cfb7fa`, 17 Dec 2026) against the rule of
//! `docs/C-201_P3_K1_REGULA.md`, written before any K1 run. The rows are MEASURED on the workstation and copied unchanged
//! from the hub (`rezultate/os-automat/2026-12-17/raport-20261217-1703.txt`, SHA-256 `754b2b1d…c0d1`), only the judged ones.
//! Nothing here runs on (or simulates) the board. See `docs/C-201_1.7_VERDICT.md`.

use nvidia_ga104::c197_lent::parse_cpu_rows;
use nvidia_ga104::c197_scurgere::{self, parse_run_steps, rows_cut};
use nvidia_ga104::c197_verdict::{Answer, parse_progress_rows};
use nvidia_ga104::c198_noapte;
use nvidia_ga104::c201_k1::{self, RunEnd};
use nvidia_ga104::c201_taiat::rs1_progress;

const REPORT: &str = include_str!("date/c201_k1_noapte_os_1217_1703.txt");
/// The first reading of the board's power in the hub at least 2 h after the start (17:04:25): 19:11.
const POWER_AFTER_2H_MW: u64 = 281_000;

#[test]
fn t486_the_verdict_of_1_7() {
    let v = c201_k1::judge(REPORT, Some(POWER_AFTER_2H_MW));
    assert_eq!(v.end, Some(RunEnd::Budget));
    assert_eq!(
        (v.night.n1_heat, v.night.heat_warning),
        (Answer::Yes, false)
    );
    assert_eq!(v.night.n2_memory, Answer::Yes);
    assert_eq!(v.n3_errors, Answer::Yes);
    assert!(v.has_verdict());
    assert_eq!(v.leak.rs1_heap, Answer::Yes);
    assert_eq!(v.leak.rs3_power, Answer::Yes);
    // R-S2 is read on rows the report lost (its middle was cut): undecided, and so are D1–D3.
    assert_eq!(v.leak.rs2_speed, Answer::Undecided);
    assert_eq!(v.slow.d1_processor, Answer::Undecided);
    assert!(!v.good());
    // One night with a verdict out of the seven of step 3.8.
    let mut night = v.night;
    night.n3_errors = v.n3_errors;
    assert_eq!(c198_noapte::tally(&[night]), (1, 1));
}

#[test]
fn t486_the_rows_were_cut() {
    assert_eq!(parse_run_steps(REPORT), Some(66_480));
    assert_eq!(rows_cut(REPORT), Some((22_100, 66_480)));
    assert!(REPORT.contains("80149 octeti din mijlocul iesirii lasati afara din raport"));
    // What the reader said before today's repair: the quarters of the first third of the night, and a `Yes`.
    let rows = parse_cpu_rows(REPORT);
    let wrong = c201_k1::slow_quarters(&rows);
    assert_eq!(wrong.d1_processor, Answer::NotApplicable);
    // The true first quarter is there; the last is not.
    let v = c197_scurgere::judge(REPORT, None);
    assert_eq!(v.steps, 66_480);
    assert!(v.first.is_some() && v.last.is_none());
}

#[test]
fn t486_the_progress_rows() {
    // Informative (the rule's R-S2 uses the other rows): 33 windows after the first, over the whole night.
    let rows = parse_progress_rows(REPORT);
    assert_eq!((rows.len(), rows[33].step), (34, 66_480));
    let us: Vec<u64> = rows.iter().map(|r| r.mean_step_us).collect();
    assert_eq!((us[0], us[1], us[33]), (306_429, 273_500, 273_052));
    assert_eq!(us[33] * 1_000 / us[1], 998);
    assert_eq!(us[1..].iter().max(), Some(&273_649));
    assert_eq!(rs1_progress(REPORT), Answer::Yes);
}

#[test]
fn t486_the_journal_grows_with_the_writes_not_with_the_steps() {
    // MEASURED: 777 707 bytes after 400 steps, 5 006 480 after 66 480. Every checkpoint (34) and every renewal of the speed
    // request (one per 480 s) writes out what the OS holds (~850 rows).
    assert!(REPORT.contains("intreg are 5006480 octeti"));
    let renewals = 19_892 / 480;
    assert_eq!(renewals, 41);
    assert_eq!((5_006_480 - 777_707) / (34 + renewals), 56_383);
}
