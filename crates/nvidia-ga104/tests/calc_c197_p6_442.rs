//! T463 (citire pe un rând de pe PLACĂ, copiat neschimbat din hub; calculul e CALCUL, nu SIMULARE): C-197 — rândul de
//! rezumat al ceasului termic din proba P6-442 (`cand-668b`, `test-placa --baza --date-reale --viteza-513 --lot-513 6
//! --pasi-513 20000 --punct-513 5000`, cheia `permite-0x20-notat`, 12 dec 2026 07:08–07:46), din
//! `rezultate/os-automat/2026-12-12/ciclu-auto-20261212-0746.txt`. Regula și predicțiile nu se schimbă
//! (`docs/C-197_0X20.md` §4); aici se fixează doar citirea. `docs/C-197_P6-442_REZUMAT.md`.

use nvidia_ga104::c197_verdict::{Answer, judge, parse_report};

/// The summary line exactly as the OS wrote it on the board (hub, line 3235 of the report).
const BOARD_SUMMARY: &str = "kronos: lant: gpu0: kw ceas termic rezumat: 40003 citiri, temperatura 34..66 grade C, puterea maxima 280483 mW, citiri cu tabloul neschimbat 37160; 0x20 notat (C-197): 1 intinderi, 144 ms in total, cea mai lunga 144 ms, ceasul minim 992 la mie din maximul fara 0x20";

#[test]
fn t463_board_summary_read() {
    let run = parse_report(BOARD_SUMMARY).expect("summary line");
    assert_eq!(
        (
            run.stretches,
            run.ms_total,
            run.ms_longest,
            run.clock_min_permille
        ),
        (1, 144, 144, Some(992))
    );
    assert!(!run.watch_stop && !run.stretch_stop);
    // The per-stretch line was not in the report (lost on a step not shown).
    assert!(run.stretch_lines.is_empty());
    assert!(run.stretch_lines_missing());
}

#[test]
fn t463_verdict_on_board_summary() {
    let run = parse_report(BOARD_SUMMARY).unwrap();
    let v = judge(&run, None);
    assert_eq!(v.p1_0x20_back, Answer::Yes);
    // No step times around the stretch in the report: P2 and the 5 % part stay undecided, never guessed.
    assert_eq!(v.p2_step_within_2pc, Answer::Undecided);
    assert_eq!(v.p3_no_guard, Answer::Yes);
    assert_eq!(v.back_to_immediate_stop, Answer::Undecided);
}

#[test]
fn t463_lines_present_not_missing() {
    let text = format!(
        "kronos: lant: gpu0: kw 0x20 notat (C-197) la 900000 ms (66 grade C, ceasul nucleului 1890 MHz, motivele 0x24): lucrul continua\n{BOARD_SUMMARY}\n"
    );
    let run = parse_report(&text).unwrap();
    assert_eq!(run.stretch_lines, vec![900_000]);
    assert!(!run.stretch_lines_missing());
}
