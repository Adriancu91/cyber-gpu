//! T470: the verdict R-S1…R-S3 of the hand-over "the leak of the #513 loop" (`31c1349`, rule written BEFORE, in
//! `docs/C-197_SCURGEREA_513.md` §7) on the board run `cand-691c` (OS `8cd624c` = P6-465, 14 Dec 2026 17:38,
//! `test-placa --baza --lot-513 6 --pasi-513 20000 --punct-513 5000`). The rows are MEASURED on the board, copied
//! unchanged from the hub (`rezultate/os-automat/2026-12-14/ciclu-auto-20261214-1809.txt`, sha256 62b66e0e…f01f; only
//! the reserved-series row, the heap row, the 210 `procesorul in pasul` rows and the bench row) into
//! `tests/date/c197_cand691c_os_1214_1809.txt`. The synthetic rows below are marked as such. Nothing here runs on (or
//! simulates) the board.

use nvidia_ga104::c197_lent::Medians;
use nvidia_ga104::c197_scurgere::*;
use nvidia_ga104::c197_verdict::Answer;

const RUN: &str = include_str!("date/c197_cand691c_os_1214_1809.txt");

#[test]
fn t470a_rules_alone() {
    // R-S1: 0.5 KiB per step.
    assert_eq!(rs1(20_000 * 512, 20_000), Answer::Yes);
    assert_eq!(rs1(20_000 * 512 + 1, 20_000), Answer::No);
    assert_eq!(rs1(0, 0), Answer::Undecided);
    // R-S2: 110 %.
    assert_eq!(rs2(70_000, 77_000), Answer::Yes);
    assert_eq!(rs2(70_000, 77_001), Answer::No);
    assert_eq!(rs2(0, 1), Answer::Undecided);
    // R-S3: 250 W after 2 h; a shorter run has no reading.
    assert_eq!(rs3(Some(250_000)), Answer::Yes);
    assert_eq!(rs3(Some(249_999)), Answer::No);
    assert_eq!(rs3(None), Answer::Undecided);
}

#[test]
fn t470b_heap_row() {
    assert_eq!(parse_heap(RUN), Some((766, 774)));
    // SYNTHETIC: a row without the units is not read.
    assert_eq!(
        parse_heap("heap-ul inainte de pasi: folosit 7 din; dupa pasi: folosit 9 MiB"),
        None
    );
}

#[test]
fn t470c_verdict_cand_691c() {
    let v = judge(RUN, None);
    assert_eq!(v.steps, 20_000);
    // R-S1: +8 MiB over the whole run (the profile's single block made at the first step, 2 048 × 3 952 B ≈ 7.7 MiB),
    // under 0.5 KiB × 20 000 = 9.77 MiB.
    assert_eq!(v.heap_mib, Some((766, 774)));
    assert_eq!(v.rs1_heap, Answer::Yes);
    // R-S2: first quarter 70 529 µs, last quarter 70 516 µs (100.0 %).
    let (f, l) = (v.first.unwrap(), v.last.unwrap());
    assert_eq!((f.rows, l.rows), (49, 49), "4 checkpoint rows left out");
    assert_eq!((f.whole_us, l.whole_us), (70_529, 70_516));
    assert_eq!(v.rs2_speed, Answer::Yes);
    // R-S3: a 25-minute run has no reading after 2 h.
    assert_eq!(v.rs3_power, Answer::Undecided);
    // What is still growing (the OS allocator, not our profile): the preparation 7.8 → 11.4 ms, the nodes
    // 0.73 M → 1.29 M per step; the wait for the board shrinks by the same, so the whole step does not move.
    assert_eq!((f.prep_us, l.prep_us), (7_828, 11_403));
    assert_eq!((f.wait_us, l.wait_us), (57_075, 53_292));
    assert_eq!((f.nodes, l.nodes), (732_602, 1_287_543));
}

#[test]
fn t470d_catch_up_calcul() {
    // CALCUL on the measured medians: the window middles are steps 2 505 and 17 500.
    let v = judge(RUN, None);
    let s = catch_up_step(&v.first.unwrap(), 2_505, &v.last.unwrap(), 17_500).unwrap();
    // 57 075 µs of slack at ~0.24 µs more per step: the step would start to grow near step 242 000 of a night.
    assert!((235_000..=250_000).contains(&s), "{s}");
    // SYNTHETIC: no growth → never.
    let m = Medians {
        rows: 1,
        whole_us: 70_000,
        prep_us: 8_000,
        wait_us: 57_000,
        nodes: 19,
    };
    assert_eq!(catch_up_step(&m, 2_505, &m, 17_500), None);
}
