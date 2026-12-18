//! T488 (CALCUL): night 2 of step 3.8 (`cand-752b`, OS `950c6d1`, `cyber-gpu` `e475dbb`, 18 Dec 2026) against the rule of
//! `docs/C-201_P3_K1_REGULA.md` (15 Dec 2026, unchanged). The rows are MEASURED on the workstation and copied unchanged
//! from the hub (`rezultate/os-automat/2026-12-18/`): the judged rows of `raport-20261218-1539.txt` (SHA-256
//! `4941d140…f708`) and the whole small file of processor rows the OS wrote itself (P6-534, SHA-256 `5f651669…b313`).
//! Nothing here runs on (or simulates) the board. See `docs/C-198_3.8_NOPTILE.md`.

use nvidia_ga104::c197_lent::{parse_cpu_rows, window};
use nvidia_ga104::c197_scurgere::{parse_run_steps, rows_cut};
use nvidia_ga104::c197_verdict::{Answer, parse_progress_rows};
use nvidia_ga104::c198_noapte::{parse_thermal, tally};
use nvidia_ga104::c201_k1::{RunEnd, judge, with_rows_file};
use nvidia_ga104::c201_taiat::rs1_progress;

const REPORT: &str = include_str!("date/c198_noaptea2_os_1218_1539.txt");
const ROWS: &str = include_str!("date/c198_noaptea2_procesorul.txt");
const ROWS_1_7: &str = include_str!("date/c201_procesorul_1_7.txt");
const REPORT_1_7: &str = include_str!("date/c201_k1_noapte_os_1217_1703.txt");
/// The first reading of the board's power in the hub at least 2 h after the start (15:43:30): 18:16, `0x00044d86` mW.
const POWER_AFTER_2H_MW: u64 = 0x0004_4d86;

#[test]
fn t488_the_verdict_of_night_2() {
    assert_eq!(rows_cut(REPORT).map(|c| c.1), Some(66_474));
    let text = with_rows_file(REPORT, ROWS).expect("one run");
    assert_eq!(rows_cut(&text), None);
    assert_eq!(parse_run_steps(&text), Some(66_474));
    let v = judge(&text, Some(POWER_AFTER_2H_MW));
    assert_eq!(v.end, Some(RunEnd::Budget));
    assert_eq!(
        (v.night.n1_heat, v.night.heat_warning),
        (Answer::Yes, false)
    );
    assert_eq!(v.night.n2_memory, Answer::Yes);
    assert_eq!(v.n3_errors, Answer::Yes);
    assert_eq!(v.leak.rs1_heap, Answer::Yes);
    assert_eq!(v.leak.rs2_speed, Answer::Yes);
    assert_eq!(v.leak.rs3_power, Answer::Yes);
    assert_eq!(v.slow.d1_processor, Answer::NotApplicable);
    assert!(v.good());
    assert_eq!(parse_thermal(REPORT).unwrap().temp_max_c, Some(68));
    assert_eq!(rs1_progress(REPORT), Answer::Yes);
}

#[test]
fn t488_two_nights_of_seven() {
    let night = |report, rows, power| {
        let v = judge(&with_rows_file(report, rows).unwrap(), Some(power));
        let mut n = v.night;
        n.n3_errors = v.n3_errors;
        n
    };
    let nights = [
        night(REPORT_1_7, ROWS_1_7, 281_000),
        night(REPORT, ROWS, POWER_AFTER_2H_MW),
    ];
    assert_eq!(tally(&nights), (2, 2));
}

#[test]
fn t488_the_small_file_is_whole_and_of_this_run() {
    let want: Vec<u64> = (1..=10)
        .chain((100..=66_400).step_by(100))
        .chain([66_474])
        .collect();
    let got: Vec<u64> = parse_cpu_rows(ROWS).iter().map(|r| r.step).collect();
    assert_eq!(got, want);
    // The small file of the other night is refused.
    assert_eq!(with_rows_file(REPORT, ROWS_1_7), None);
}

#[test]
fn t488_informative_speed() {
    let rows = parse_cpu_rows(ROWS);
    let q = |a, b| window(&rows, a, b).unwrap();
    let w = [
        q(11, 16_618),
        q(16_619, 33_237),
        q(33_238, 49_856),
        q(49_857, 66_474),
    ];
    assert_eq!(w.map(|m| m.whole_us), [273_736, 273_595, 273_246, 273_095]);
    assert_eq!((w[0].prep_us, w[3].prep_us), (53_130, 54_183));
    assert_eq!(w[3].whole_us * 1_000 / w[0].whole_us, 997);
    let p = parse_progress_rows(REPORT);
    assert_eq!((p.len(), p[33].step), (34, 66_474));
    assert_eq!((p[1].mean_step_us, p[33].mean_step_us), (273_725, 273_029));
}
