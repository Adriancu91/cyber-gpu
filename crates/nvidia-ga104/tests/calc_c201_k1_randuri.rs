//! T487 (CALCUL): R-S2 of the K1 night 1.7, on the rows its report had lost (T486). The rule is the one of 15 Dec 2026
//! (`docs/C-201_P3_K1_REGULA.md` §3.2), the predictions those of `docs/C-201_1.7_VERDICT.md` §3, both written before these
//! rows. The rows are MEASURED on the workstation and copied unchanged from the hub
//! (`rezultate/os-automat/2026-12-17/procesorul-1.7.txt`, SHA-256 `774fb1b2…2180`). Nothing here runs on the board.

use nvidia_ga104::c197_lent::{parse_cpu_rows, window};
use nvidia_ga104::c197_scurgere::rows_cut;
use nvidia_ga104::c197_verdict::Answer;
use nvidia_ga104::c201_k1::{judge, with_rows_file};

const REPORT: &str = include_str!("date/c201_k1_noapte_os_1217_1703.txt");
const ROWS: &str = include_str!("date/c201_procesorul_1_7.txt");
const POWER_AFTER_2H_MW: u64 = 281_000;

#[test]
fn t487_the_rows_file_is_whole() {
    let rows = parse_cpu_rows(ROWS);
    // Steps 1-10, every 100th, the last: nothing missing.
    let want: Vec<u64> = (1..=10)
        .chain((100..=66_400).step_by(100))
        .chain([66_480])
        .collect();
    assert_eq!(rows.iter().map(|r| r.step).collect::<Vec<_>>(), want);
    assert_eq!(rows.len(), 675);
}

#[test]
fn t487_rs2_of_1_7_is_yes() {
    let text = with_rows_file(REPORT, ROWS).expect("one run");
    assert_eq!(rows_cut(&text), None);
    assert_eq!(parse_cpu_rows(&text).len(), 675);
    let v = judge(&text, Some(POWER_AFTER_2H_MW));
    let (f, l) = (v.leak.first.unwrap(), v.leak.last.unwrap());
    assert_eq!((f.rows, l.rows), (158, 157));
    assert_eq!((f.whole_us, l.whole_us), (273_580, 273_102));
    assert_eq!(l.whole_us * 1_000 / f.whole_us, 998);
    assert_eq!(v.leak.rs2_speed, Answer::Yes);
    // R-S2 yes: nothing slowed down, so D1-D3 have no object.
    assert_eq!(v.slow.d1_processor, Answer::NotApplicable);
    assert_eq!(v.slow.d2_allocator, Answer::NotApplicable);
    assert_eq!(v.slow.d3_prep, Answer::NotApplicable);
    // The other answers are those of T486, and now the whole night is good.
    assert_eq!(v.night.n1_heat, Answer::Yes);
    assert_eq!(v.night.n2_memory, Answer::Yes);
    assert_eq!(v.n3_errors, Answer::Yes);
    assert_eq!(v.leak.rs1_heap, Answer::Yes);
    assert_eq!(v.leak.rs3_power, Answer::Yes);
    assert!(v.good());
    // The predictions written before the rows.
    assert!((272_000..=275_000).contains(&l.whole_us));
    assert!(l.prep_us * 100 <= f.prep_us * 105);
}

#[test]
fn t487_informative_quarters_and_checkpoints() {
    let rows = parse_cpu_rows(ROWS);
    let q = |a, b| window(&rows, a, b).unwrap().whole_us;
    assert_eq!(
        [
            q(11, 16_620),
            q(16_621, 33_240),
            q(33_241, 49_860),
            q(49_861, 66_480)
        ],
        [273_580, 273_545, 273_239, 273_102]
    );
    // The rows that hold a checkpoint write: every 2 000th step (the last step's row holds the final one).
    let ck: Vec<_> = rows
        .iter()
        .filter(|r| r.step > 1 && r.parts_us[6] >= 1_000_000)
        .collect();
    assert_eq!(ck.len(), 34);
    assert!(ck[..33].iter().all(|r| r.step % 2_000 == 0));
    let s: u64 = ck[..33].iter().map(|r| r.parts_us[6]).sum::<u64>() / 1_000_000;
    assert_eq!(s, 1_590);
}

#[test]
fn t487_rows_of_another_run_are_refused() {
    // SYNTHETIC changes of the measured text: one common row changed, then no common row at all.
    let other = ROWS.replacen(
        "pasul urmator pregatit 50575",
        "pasul urmator pregatit 50576",
        1,
    );
    assert_ne!(other, ROWS);
    assert_eq!(with_rows_file(REPORT, &other), None);
    let late: String = ROWS
        .lines()
        .filter(|l| parse_cpu_rows(l).iter().any(|r| r.step > 22_100))
        .map(|l| format!("{l}\n"))
        .collect();
    assert_eq!(with_rows_file(REPORT, &late), None);
    // A rows file that is cut too: still undecided, not a false yes.
    let cut: String = ROWS
        .lines()
        .filter(|l| parse_cpu_rows(l).iter().all(|r| r.step <= 60_000))
        .map(|l| format!("{l}\n"))
        .collect();
    let v = judge(&with_rows_file(REPORT, &cut).unwrap(), None);
    assert_eq!(v.leak.rs2_speed, Answer::Undecided);
}
