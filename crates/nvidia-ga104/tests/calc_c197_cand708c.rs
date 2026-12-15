//! T474: G1…G3, H1, H2 (written BEFORE the probe, `docs/C-197_CAND691C_VERDICT.md` §4 and `docs/C-197_CAND708A_VERDICT.md`
//! §5) on the board run `cand-708c` (OS `c9ccd3a` with `cyber-gpu` `0fc1265` + P6-477 / P6-478, 15 Dec 2026,
//! `test-placa --baza --lot-513 6 --pasi-513 20000 --punct-513 5000`; the only board test of that power-on, where the
//! prediction said "the second"). The rows are MEASURED on the board, copied unchanged from the hub
//! (`rezultate/os-automat/2026-12-15/ciclu-auto-20261215-1514.txt`, sha256 b938f25a…4393) into
//! `tests/date/c197_cand708c_os_1215_1514.txt`. Nothing here runs on (or simulates) the board.

use nvidia_ga104::c197_lent::parse_cpu_rows;
use nvidia_ga104::c197_scurgere::*;
use nvidia_ga104::c197_verdict::Answer;
use nvidia_ga104::c201_k1::{Gate, gate_for_night};

const RUN: &str = include_str!("date/c197_cand708c_os_1215_1514.txt");
const BEFORE: &str = include_str!("date/c197_cand708a_os_1215_0657.txt");

#[test]
fn t474a_g1_no_the_rest_yes() {
    let v = judge(RUN, None);
    assert_eq!(v.steps, 20_000);
    let (f, l) = (v.first.unwrap(), v.last.unwrap());
    assert_eq!((f.rows, l.rows), (49, 49));
    // G1: 3 275 → 3 670 µs = 112.1 % (limit 105 %): no, by the rule as written.
    assert_eq!((f.prep_us, l.prep_us), (3_275, 3_670));
    assert_eq!(g1(&v), Answer::No);
    assert_eq!(g2(&v), Answer::Yes);
    // H1: 0 nodes (limit 200 000). H2: 3 275 µs (limit 5 500).
    assert_eq!((f.nodes, l.nodes), (0, 0));
    assert_eq!((h1(&v), h2(&v)), (Answer::Yes, Answer::Yes));
    // G3: heap +8 MiB, the whole step flat.
    assert_eq!(v.heap_mib, Some((774, 782)));
    assert_eq!((f.whole_us, l.whole_us), (70_522, 70_509));
    assert_eq!((v.rs1_heap, v.rs2_speed), (Answer::Yes, Answer::Yes));
    // The advice for the night follows the rule: not yet.
    let run = nvidia_ga104::c201_k1::judge(RUN, None);
    assert_eq!(gate_for_night(&run, g1(&v)), Gate::NotReady);
}

#[test]
fn t474b_the_growth_is_a_straight_line_without_the_allocator() {
    let v = judge(RUN, None);
    assert_eq!(prep_ns_per_step(&v), Some(26));
    // Each quarter adds about the same, with 0 nodes walked: a cost proportional to the step number.
    let rows = parse_cpu_rows(RUN);
    let q: Vec<u64> = (0..4)
        .map(|k| {
            let m =
                nvidia_ga104::c197_lent::window(&rows, (k * 5_000).max(10) + 1, (k + 1) * 5_000)
                    .unwrap();
            assert_eq!(m.nodes, 0);
            m.prep_us
        })
        .collect();
    assert_eq!(q, [3_275, 3_410, 3_555, 3_670]);
    // CALCUL: were it to go on, the board would start to wait only after ~2.3 million steps.
    let at = catch_up_step(&v.first.unwrap(), 2_500, &v.last.unwrap(), 17_500).unwrap();
    assert!((2_300_000..2_400_000).contains(&at), "{at}");
}

#[test]
fn t474c_the_run_before_and_an_empty_report() {
    let v = judge(BEFORE, None);
    assert_eq!((h1(&v), h2(&v)), (Answer::No, Answer::No));
    let none = judge("", None);
    assert_eq!(
        (h1(&none), h2(&none)),
        (Answer::Undecided, Answer::Undecided)
    );
    assert_eq!(prep_ns_per_step(&none), None);
}
