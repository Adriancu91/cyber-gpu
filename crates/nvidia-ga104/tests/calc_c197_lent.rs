//! T468 (CALCUL, written BEFORE the report of the repeated night 13→14 Dec was read,
//! `docs/C-197_NOAPTE_1314_PUTERE_MICA.md`): why the board drew ~106 W in that night. The `procesorul in pasul` rows of
//! 12 Dec 07:46 are MEASURED on the board (20 000 steps at batch 6, `os-673` family), copied unchanged from the hub
//! (`rezultate/os-automat/2026-12-12/ciclu-auto-20261212-0746.txt`, only those rows) into
//! `tests/date/c197_lent_os_1212_0746.txt`; every late row (steps ≥ 100 000) is SYNTHETIC, in the OS format
//! (`gpu_i14.rs`), made here to check the reader. Nothing here runs on (or simulates) the board.

use nvidia_ga104::c197_lent::*;
use nvidia_ga104::c197_verdict::{Answer, ProgressRow};

const DEC12: &str = include_str!("date/c197_lent_os_1212_0746.txt");
const P: &str = "kronos: lant: gpu0: kronos --gpu: antrenare #513 pe placa (arena in VRAM)";

fn row(step: u64, prep: u64, wait: u64, results: u64, nodes: u64) -> String {
    format!(
        "{P}: procesorul in pasul {step} (us): pregatit aici 0, partile lui trimise aici 0, pasul urmator pregatit {prep}, \
         asteptarea partilor {wait}, partile urmatoare trimise 5430, tabloul sub sarcina 40, rezultatele + jurnalul + \
         randul {results}, tabloul dupa pas 37; alocatorul a parcurs {nodes} noduri\n"
    )
}

/// The measured early rows + synthetic late rows (steps 100 000..=200 000, every 1 000th).
fn night(prep: u64, wait: u64, nodes: u64) -> String {
    let mut s = String::from(DEC12);
    for k in 100..=200u64 {
        // every 20th late row is a checkpoint row (tens of seconds in "results"): left out of the medians.
        let results = if k % 20 == 0 { 25_000_000 } else { 47 };
        s += &row(k * 1_000, prep, wait, results, nodes);
    }
    s
}

#[test]
fn t468a_measured_rows_parse() {
    let rows = parse_cpu_rows(DEC12);
    assert_eq!(rows.len(), 210, "steps 1-10 + every 100th to 20 000");
    assert_eq!(rows[0].step, 1);
    assert_eq!(rows.last().unwrap().step, 20_000);
    // 12 Dec: early medians (MEASURED): prep ~15 ms, wait ~49 ms, whole ~70 ms, ~400 000 nodes per step.
    let e = judge(&rows).early.unwrap();
    assert!((13_000..=19_000).contains(&e.prep_us), "{e:?}");
    assert!((45_000..=52_000).contains(&e.wait_us), "{e:?}");
    assert!((68_000..=73_000).contains(&e.whole_us), "{e:?}");
    assert!((300_000..=600_000).contains(&e.nodes), "{e:?}");
    // No late rows in a 20 000-step run: nothing to decide.
    let v = judge(&rows);
    assert_eq!(v.late, None);
    assert_eq!(v.d1_processor, Answer::Undecided);
}

#[test]
fn t468b_processor_and_allocator() {
    // Late: preparation 380 ms, the board waited for 0.1 ms, 8 M nodes: D1, D2, D3 all yes.
    let v = judge(&parse_cpu_rows(&night(380_000, 100, 8_000_000)));
    let l = v.late.unwrap();
    assert_eq!(l.rows, 95, "101 late rows, 6 checkpoint rows left out");
    assert_eq!(v.d1_processor, Answer::Yes);
    assert_eq!(v.d2_allocator, Answer::Yes);
    assert_eq!(v.d3_prep, Answer::Yes);
}

#[test]
fn t468c_processor_not_allocator() {
    // Same slowness, but the walk did not grow (another work in the preparation, e.g. reading the batch).
    let v = judge(&parse_cpu_rows(&night(380_000, 100, 450_000)));
    assert_eq!(v.d1_processor, Answer::Yes);
    assert_eq!(v.d2_allocator, Answer::No);
    assert_eq!(v.d3_prep, Answer::Yes);
}

#[test]
fn t468d_board_slower() {
    // The board itself takes longer (the wait grew to 300 ms, the preparation as on 12 Dec): D1 no, D3 no.
    let v = judge(&parse_cpu_rows(&night(16_000, 300_000, 450_000)));
    assert_eq!(v.d1_processor, Answer::No);
    assert_eq!(v.d3_prep, Answer::No);
}

#[test]
fn t468e_not_slow() {
    // Late rows as fast as the early ones: the questions have no object.
    let v = judge(&parse_cpu_rows(&night(16_000, 49_000, 450_000)));
    assert_eq!(v.d1_processor, Answer::NotApplicable);
    assert_eq!(v.d2_allocator, Answer::NotApplicable);
}

#[test]
fn t468f_onset_and_busy_share() {
    let r = |step, us| ProgressRow {
        step,
        total: 400_000,
        mean_step_us: us,
    };
    let rows = [
        r(20_000, 70_800),
        r(40_000, 72_000),
        r(60_000, 90_000),
        r(80_000, 150_000),
    ];
    assert_eq!(slow_onset_step(&rows), Some(60_000));
    assert_eq!(slow_onset_step(&rows[..2]), None);
    assert_eq!(slow_onset_step(&[]), None);
    // ~66 ms of board work in a 400 ms step: the board busy 16.5 % of the time.
    assert_eq!(busy_permille(66_000, 400_000), 165);
    assert_eq!(busy_permille(66_000, 0), 0);
    assert_eq!(busy_permille(80_000, 70_000), 1_000);
}
