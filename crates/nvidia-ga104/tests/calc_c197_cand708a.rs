//! T472: G1…G3 (written BEFORE the P6-470 probe, `docs/C-197_CAND691C_VERDICT.md` §4) on the board run `cand-708a`
//! (OS `a2cb3b9`, 15 Dec 2026, `test-placa --baza --lot-513 6 --pasi-513 20000 --punct-513 5000`, the second board test
//! of that power-on). The rows are MEASURED on the board, copied unchanged from the hub
//! (`rezultate/os-automat/2026-12-15/ciclu-auto-20261215-0657.txt`, sha256 ce659b55…d0b4) into
//! `tests/date/c197_cand708a_os_1215_0657.txt`. Nothing here runs on (or simulates) the board.

use nvidia_ga104::c197_scurgere::*;
use nvidia_ga104::c197_verdict::Answer;
use nvidia_ga104::c201_k1::{Gate, gate_for_night};

const RUN: &str = include_str!("date/c197_cand708a_os_1215_0657.txt");
const BEFORE: &str = include_str!("date/c197_cand691c_os_1214_1809.txt");

#[test]
fn t472a_g1_g2_no_g3_yes() {
    let v = judge(RUN, None);
    assert_eq!(v.steps, 20_000);
    let (f, l) = (v.first.unwrap(), v.last.unwrap());
    assert_eq!((f.rows, l.rows), (49, 49));
    // G1: 10 456 → 12 028 µs = 115.0 % (limit 105 %). G2: 10 456 µs (limit 7 800).
    assert_eq!((f.prep_us, l.prep_us), (10_456, 12_028));
    assert_eq!(g1(&v), Answer::No);
    assert_eq!(g2(&v), Answer::No);
    // G3: R-S1 and R-S2 stay yes (the board hides the preparation).
    assert_eq!(v.heap_mib, Some((766, 774)));
    assert_eq!((v.rs1_heap, v.rs2_speed), (Answer::Yes, Answer::Yes));
    assert_eq!((f.nodes, l.nodes), (893_292, 1_036_917));
    println!("T472: intreg {} -> {} us", f.whole_us, l.whole_us);
}

#[test]
fn t472b_same_reading_on_the_run_before() {
    // `cand-691c` (without P6-470), same limits: G1 no (145.7 %), G2 no by 28 µs.
    let v = judge(BEFORE, None);
    assert_eq!((g1(&v), g2(&v)), (Answer::No, Answer::No));
    // A report without rows decides nothing.
    let none = judge("", None);
    assert_eq!(
        (g1(&none), g2(&none)),
        (Answer::Undecided, Answer::Undecided)
    );
}

#[test]
fn t472c_no_advice_for_the_night_with_g1_no() {
    // The rule of C-201 p.3 §4: a `No` in G1 = the night waits, whatever the 1.6 run says.
    let run = nvidia_ga104::c201_k1::judge(RUN, None);
    assert_eq!(gate_for_night(&run, g1(&judge(RUN, None))), Gate::NotReady);
}
