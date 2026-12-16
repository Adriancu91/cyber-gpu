//! T480 (CALCUL): the report of the 1.6 run (`cand-708e`, 16 Dec 2026) as it was left on the stick, copied byte for byte
//! from the hub (`rezultate/os-automat/2026-12-16/raport-20261216-1558.txt`). MEASURED on the workstation; here it is only
//! read, against what `docs/C-201_1.6_CAND708E_VERDICT.md` §5 predicted before the report was in the hub. Nothing here
//! runs on (or simulates) the board. See `docs/C-201_1.6_RAPORTUL_DE_PE_STICK.md`.

use nvidia_ga104::c197_scurgere;
use nvidia_ga104::c197_verdict::{Answer, median_window_step_us, parse_progress_rows};
use nvidia_ga104::c201_k1::{self, Gate};
use nvidia_ga104::c201_taiat::*;

const REPORT: &str = include_str!("date/c201_raport_1216_1558.txt");

#[test]
fn t480_the_predictions_on_the_progress_rows() {
    let rows = parse_progress_rows(REPORT);
    assert_eq!(rows.len(), 17);
    assert_eq!((rows[0].step, rows[16].step), (2_000, 32_990));
    // Predicted: `rs1_progress` yes (97 %); the last window at most 1 010 ‰ of the first (90 %).
    assert_eq!(rs1_progress(REPORT), Answer::Yes);
    assert_eq!(step_drift_permille(REPORT), Some(891));
}

#[test]
fn t480_the_first_window_flatters_the_drift() {
    // The first window is slower on its own (+33 ms a step), so the fair reading starts at the second one.
    let rows = parse_progress_rows(REPORT);
    let us: Vec<u64> = rows.iter().map(|r| r.mean_step_us).collect();
    assert_eq!((us[0], us[1], us[16]), (307_537, 274_217, 274_177));
    let (low, high) = (us[1..].iter().min(), us[1..].iter().max());
    assert_eq!((low, high), (Some(&273_669), Some(&275_225)));
    assert_eq!(median_window_step_us(&rows), Some(274_385));
    // 5.7 ‰ between the slowest and the fastest of the 16 windows; last against second: 999 ‰.
    assert_eq!((275_225 - 273_669) * 10_000 / 273_669, 56);
    assert_eq!(us[16] * 1_000 / us[1], 999);
}

#[test]
fn t480_the_rule_stays_undecided() {
    let c = parse_cut(REPORT);
    assert_eq!(c.steps, Some((32_990, 32_990, true)));
    assert_eq!(c.summary_rows, Some(5_010));
    assert!(c.lost_after_summary());
    let v = c201_k1::judge(REPORT, Some(281_000));
    let g1 = c197_scurgere::g1(&v.leak);
    for a in [
        v.night.n1_heat,
        v.night.n2_memory,
        v.n3_errors,
        v.leak.rs1_heap,
        v.leak.rs2_speed,
        g1,
    ] {
        assert_eq!(a, Answer::Undecided);
    }
    assert_eq!(v.leak.rs3_power, Answer::Yes);
    assert_eq!(c201_k1::gate_for_night(&v, g1), Gate::Undecided);
}
