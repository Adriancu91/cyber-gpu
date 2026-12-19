//! T491 (CALCUL): night 5 of step 3.8 (`cand-752b`, OS `950c6d1`, `cyber-gpu` `e475dbb`, 19 Dec 2026) against the rule of
//! `docs/C-201_P3_K1_REGULA.md` (15 Dec 2026, unchanged). The rows are MEASURED on the workstation and copied unchanged from
//! the hub (`rezultate/os-automat/2026-12-19/`): the judged rows of `raport-20261219-1214.txt` (SHA-256 `499c9da7…e271`) and
//! the whole small file of processor rows the OS wrote itself (SHA-256 `4f62bfe0…9b7e`). Combined list: the exam of night 4 on
//! the processor, then the training. Nothing here runs on (or simulates) the board. See
//! `docs/C-198_3.8_NOPTILE.md`.

use nvidia_ga104::c197_lent::{parse_cpu_rows, window};
use nvidia_ga104::c197_scurgere::{parse_run_steps, rows_cut};
use nvidia_ga104::c197_verdict::{Answer, parse_progress_rows};
use nvidia_ga104::c198_noapte::{parse_thermal, tally};
use nvidia_ga104::c201_k1::{RunEnd, judge, with_rows_file};
use nvidia_ga104::c201_taiat::rs1_progress;

const REPORT: &str = include_str!("date/c198_noaptea5_os_1219_1214.txt");
const ROWS: &str = include_str!("date/c198_noaptea5_procesorul.txt");
const REPORT_4: &str = include_str!("date/c198_noaptea4_os_1219_0449.txt");
const ROWS_4: &str = include_str!("date/c198_noaptea4_procesorul.txt");
const REPORT_3: &str = include_str!("date/c198_noaptea3_os_1218_2243.txt");
const ROWS_3: &str = include_str!("date/c198_noaptea3_procesorul.txt");
const REPORT_2: &str = include_str!("date/c198_noaptea2_os_1218_1539.txt");
const ROWS_2: &str = include_str!("date/c198_noaptea2_procesorul.txt");
const REPORT_1: &str = include_str!("date/c201_k1_noapte_os_1217_1703.txt");
const ROWS_1: &str = include_str!("date/c201_procesorul_1_7.txt");
/// The first reading of the board's power in the hub at least 2 h after the start of the training (12:55:24): 14:55, `0x00044c4a` mW
/// (hub branch `os/live`, commit `0c14d7ea7`).
const POWER_AFTER_2H_MW: u64 = 0x0004_4c4a;

#[test]
fn t491_the_verdict_of_night_5() {
    let text = with_rows_file(REPORT, ROWS).expect("one run");
    assert_eq!(rows_cut(&text), None);
    assert_eq!(parse_run_steps(&text), Some(66_458));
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
    assert_eq!(parse_thermal(REPORT).unwrap().temp_max_c, Some(67));
    assert_eq!(rs1_progress(REPORT), Answer::Yes);
}

#[test]
fn t491_five_nights_of_seven() {
    let night = |report, rows, power| {
        let v = judge(&with_rows_file(report, rows).unwrap(), Some(power));
        let mut n = v.night;
        n.n3_errors = v.n3_errors;
        n
    };
    let nights = [
        night(REPORT_1, ROWS_1, 281_000),
        night(REPORT_2, ROWS_2, 0x0004_4d86),
        night(REPORT_3, ROWS_3, 0x0004_42cd),
        night(REPORT_4, ROWS_4, 0x0004_4603),
        night(REPORT, ROWS, POWER_AFTER_2H_MW),
    ];
    assert_eq!(tally(&nights), (5, 5));
}

#[test]
fn t491_the_small_file_is_whole_and_of_this_run() {
    let want: Vec<u64> = (1..=10)
        .chain((100..=66_400).step_by(100))
        .chain([66_458])
        .collect();
    let got: Vec<u64> = parse_cpu_rows(ROWS).iter().map(|r| r.step).collect();
    assert_eq!(got, want);
    // The small files of the other nights are refused.
    assert_eq!(with_rows_file(REPORT, ROWS_1), None);
    assert_eq!(with_rows_file(REPORT, ROWS_2), None);
    assert_eq!(with_rows_file(REPORT, ROWS_3), None);
    assert_eq!(with_rows_file(REPORT, ROWS_4), None);
}

#[test]
fn t491_informative_speed() {
    let rows = parse_cpu_rows(ROWS);
    let q = |a, b| window(&rows, a, b).unwrap();
    let w = [
        q(11, 16_614),
        q(16_615, 33_229),
        q(33_230, 49_844),
        q(49_845, 66_458),
    ];
    assert_eq!(w.map(|m| m.whole_us), [273_630, 273_605, 273_615, 273_108]);
    assert_eq!((w[0].prep_us, w[3].prep_us), (53_156, 52_574));
    assert_eq!(w[3].whole_us * 1_000 / w[0].whole_us, 998);
    let p = parse_progress_rows(REPORT);
    assert_eq!((p.len(), p[33].step), (34, 66_458));
    assert_eq!((p[1].mean_step_us, p[33].mean_step_us), (273_622, 273_034));
}
