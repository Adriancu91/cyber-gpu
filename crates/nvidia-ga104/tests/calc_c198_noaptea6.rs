//! T492 (CALCUL): night 6 of step 3.8 (`cand-766a`, OS `cc2afbf`, `cyber-gpu` `e475dbb`, 19–20 Dec 2026, the first night run from
//! the hub's queue, row Q-3) against the rule of `docs/C-201_P3_K1_REGULA.md` (15 Dec 2026, unchanged). The rows are MEASURED on
//! the workstation and copied unchanged from the hub (`rezultate/os-automat/2026-12-20/`). The queue's list report is cut at
//! 400 KiB, before the end of the board test, so the judged rows come from two files of the same run: the `pe parcurs` rows and
//! the list's end from `ciclu-20261220-0148.txt` (SHA-256 `9c26cff2…cc30`), the rest from the board test's own report
//! `ciclu-auto-20261220-0147.txt` (SHA-256 `2053590f…a11e`); plus the whole small file of processor rows the OS wrote itself
//! (SHA-256 `20a3a9f6…8ad2`). Nothing here runs on (or simulates) the board. See `docs/C-198_3.8_NOPTILE.md`.

use nvidia_ga104::c197_lent::{parse_cpu_rows, window};
use nvidia_ga104::c197_scurgere::{parse_run_steps, rows_cut};
use nvidia_ga104::c197_verdict::{Answer, parse_progress_rows};
use nvidia_ga104::c198_noapte::{parse_thermal, tally};
use nvidia_ga104::c201_k1::{RunEnd, judge, with_rows_file};
use nvidia_ga104::c201_taiat::{parse_cut, rs1_progress};

const REPORT: &str = include_str!("date/c198_noaptea6_os_1219_1929.txt");
const ROWS: &str = include_str!("date/c198_noaptea6_procesorul.txt");
const REPORT_5: &str = include_str!("date/c198_noaptea5_os_1219_1214.txt");
const ROWS_5: &str = include_str!("date/c198_noaptea5_procesorul.txt");
const REPORT_4: &str = include_str!("date/c198_noaptea4_os_1219_0449.txt");
const ROWS_4: &str = include_str!("date/c198_noaptea4_procesorul.txt");
const REPORT_3: &str = include_str!("date/c198_noaptea3_os_1218_2243.txt");
const ROWS_3: &str = include_str!("date/c198_noaptea3_procesorul.txt");
const REPORT_2: &str = include_str!("date/c198_noaptea2_os_1218_1539.txt");
const ROWS_2: &str = include_str!("date/c198_noaptea2_procesorul.txt");
const REPORT_1: &str = include_str!("date/c201_k1_noapte_os_1217_1703.txt");
const ROWS_1: &str = include_str!("date/c201_procesorul_1_7.txt");
/// The first exact reading of the board's power in the hub at least 2 h after the start of the training (20:11:21): 22:20,
/// `0x0004466e` mW (hub branch `os/live`, commit `9d063782f`).
const POWER_AFTER_2H_MW: u64 = 0x0004_466e;

#[test]
fn t492_the_verdict_of_night_6() {
    let text = with_rows_file(REPORT, ROWS).expect("one run");
    assert_eq!(rows_cut(&text), None);
    assert_eq!(parse_run_steps(&text), Some(66_444));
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

/// The rows come from two files: both must tell of the same run (same last step, and the board test's result line is
/// the one the list noted when the test came back).
#[test]
fn t492_the_two_files_are_one_run() {
    assert!(parse_cut(REPORT).returned);
    let last = parse_progress_rows(REPORT).last().unwrap().step;
    assert_eq!(Some(last), parse_run_steps(REPORT));
    let noted = REPORT
        .lines()
        .find_map(|l| l.split_once("testul s-a intors ("))
        .unwrap()
        .1;
    let result = REPORT
        .lines()
        .find_map(|l| l.strip_prefix("REZULTAT TEST PLACA: "))
        .unwrap();
    // The chain's own count of writes and its time are unique to a run.
    let head = |s: &'static str| s.split_once(" ms);").unwrap().0;
    assert_eq!(head(noted), head(result));
    assert!(head(noted).contains("5860249 scrieri"));
}

#[test]
fn t492_six_nights_of_seven() {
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
        night(REPORT_5, ROWS_5, 0x0004_4c4a),
        night(REPORT, ROWS, POWER_AFTER_2H_MW),
    ];
    assert_eq!(tally(&nights), (6, 6));
}

#[test]
fn t492_the_small_file_is_whole_and_of_this_run() {
    let want: Vec<u64> = (1..=10)
        .chain((100..=66_400).step_by(100))
        .chain([66_444])
        .collect();
    let got: Vec<u64> = parse_cpu_rows(ROWS).iter().map(|r| r.step).collect();
    assert_eq!(got, want);
    // The small files of the other nights are refused.
    for other in [ROWS_1, ROWS_2, ROWS_3, ROWS_4, ROWS_5] {
        assert_eq!(with_rows_file(REPORT, other), None);
    }
}

#[test]
fn t492_informative_speed() {
    let rows = parse_cpu_rows(ROWS);
    let q = |a, b| window(&rows, a, b).unwrap();
    let w = [
        q(11, 16_611),
        q(16_612, 33_222),
        q(33_223, 49_833),
        q(49_834, 66_444),
    ];
    assert_eq!(w.map(|m| m.whole_us), [273_574, 273_577, 273_536, 273_554]);
    assert_eq!((w[0].prep_us, w[3].prep_us), (53_597, 52_631));
    assert_eq!(w[3].whole_us * 1_000 / w[0].whole_us, 999);
    let p = parse_progress_rows(REPORT);
    assert_eq!((p.len(), p[33].step), (34, 66_444));
    assert_eq!((p[1].mean_step_us, p[33].mean_step_us), (273_520, 273_492));
}
