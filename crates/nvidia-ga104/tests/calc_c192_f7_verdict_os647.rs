//! T460 (MĂSURAT pe placă, os-647, 10 dec 2026 08:21 / 08:39; NU SIMULARE): C-192 nr. 2 / SG-1 — verdictul pachetului F7
//! citit cu regula scrisă ÎNAINTE de cifre (`docs/C-173_ATENTIA_PROPRIE_PLAN.md` §29.3, §30; cod T459, `ab1478c`).
//!
//! Datele: rândurile `pas-lung` și `norme-grupuri` din `ciclu-auto-20261210-0821.txt` (martorul) și `…-0839.txt` (F7),
//! în hub `rezultate/os-automat/2026-12-10/`, copiate neschimbate în `tests/date/os647_*.txt` (doar aceste rânduri).
//! Testul NU schimbă nicio regulă: aplică `judge_long` / `judge_cause` și fixează ce au dat.

use gpu_compute::train::Arch;
use nvidia_ga104::f7_long::{
    Cause, grad_groups, judge_cause, judge_long, os_rows, packed_offsets, parse_group_norms,
    parse_long_rows, report_cause, report_long,
};
use nvidia_ga104::kronos_speed::{K513_CONTEXT, K513_LAYERS, K513_SHAPE, K513_VOCAB};

const K513: Arch = Arch {
    vocab: K513_VOCAB,
    ctx: K513_CONTEXT,
    n_emb: K513_SHAPE.e,
    heads: K513_SHAPE.heads,
    layers: K513_LAYERS,
};

const MARTOR: &str = include_str!("date/os647_martor.txt");
const F7: &str = include_str!("date/os647_f7.txt");

#[test]
fn t460a_long_run_verdict() {
    let (ml, mn) = parse_long_rows(&os_rows(MARTOR)).expect("martorul: 1000 de rânduri în ordine");
    let (fl, fnorm) = parse_long_rows(&os_rows(F7)).expect("F7: 1000 de rânduri în ordine");
    assert_eq!((ml.len(), fl.len()), (1000, 1000));
    // The summary lines of the OS report (cross-check of the reader): first / last loss, mean of 751-1000.
    assert!((ml[0] - 1.019073).abs() < 1e-9 && (ml[999] - 1.301173).abs() < 1e-9);
    assert!((fl[0] - 1.018681).abs() < 1e-9 && (fl[999] - 1.303916).abs() < 1e-9);
    let mean_m: f64 = ml[750..].iter().sum::<f64>() / 250.0;
    assert!((mean_m - 1.66196).abs() < 1e-5, "{mean_m}");
    let v = judge_long(&ml, &mn, &fl, &fnorm).expect("se poate judeca");
    for r in report_long(&v) {
        println!("{r}");
    }
    println!("pași ieșiți din ±5 %: {:?}", v.ll3_out_steps);
    // What the rule gave on the board numbers (fixed after reading, the rule itself is unchanged):
    assert!(v.finite);
    assert!(v.ll1_ok && v.ll1_rel < 2e-4, "LL-1: {}", v.ll1_rel);
    assert!(v.ll2_ok && v.ll2_worst < 1e-3, "LL-2: {}", v.ll2_worst);
    assert!(
        (v.ll3_median - 1.0).abs() < 1e-3,
        "LL-3 mediana: {}",
        v.ll3_median
    );
    assert_eq!(v.ll3_out_steps.len(), 61);
    assert_eq!(
        v.ll3_out_steps[0], 4,
        "primul pas ieșit e tot pasul 4, ca în os-630"
    );
    assert!(!v.ll3_ok && !v.ok(), "LL-3 pică: 61 > 20 → F7 rămâne oprit");
}

#[test]
fn t460b_cause_steps_1_to_10() {
    let groups = grad_groups(&K513, &packed_offsets(&K513)).unwrap();
    assert_eq!(groups.len(), 75);
    let (m, f) = (os_rows(MARTOR), os_rows(F7));
    let mut other = 0;
    for step in 1..=10 {
        let nm = parse_group_norms(&m, step, &groups).expect("martor");
        let nf = parse_group_norms(&f, step, &groups).expect("F7");
        let v = judge_cause(&groups, &nm, &nf).expect("norme valide");
        for r in report_cause(step, &groups, &v) {
            println!("{r}");
        }
        if matches!(v.cause, Cause::Other { .. }) {
            other += 1;
        }
    }
    // §30.2 on the board numbers: AltGrup at every one of steps 1-10 (step 4 included) — not Atenție(L*), not Nimic.
    assert_eq!(other, 10);
}
