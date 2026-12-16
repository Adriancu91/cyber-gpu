//! T479 (CALCUL): what the 1.6 run of 16 Dec 2026 (`cand-708e`) still lets us read, after the OS went silent past the last
//! step. The heap rows are MEASURED on the workstation (the OS agent's, copied unchanged from the hub's live branch). The
//! run's own report is not in the hub: the lines built here are SYNTHETIC, in the OS formats (`gpu_i14.rs`, `auto.rs`),
//! with the figures of the centre's note (`placa/COADA.md`, 16 Dec 20:25) where it gives them. Nothing here runs on (or
//! simulates) the board. See `docs/C-201_1.6_CAND708E_VERDICT.md`.

use nvidia_ga104::c197_scurgere;
use nvidia_ga104::c197_verdict::Answer;
use nvidia_ga104::c201_k1::{self, Gate};
use nvidia_ga104::c201_taiat::*;

const LIVE: &str = include_str!("date/c201_k1_live_os_1216_1558.txt");
/// The step the recipe's clock stopped at (the centre's note).
const DONE: u64 = 32_990;

/// SYNTHETIC: the rows written as the run goes on; `mean_last` µs and `heap_last` MiB for the last window.
fn cut_report(mean_last: u64, heap_last: u64) -> String {
    let mut s = String::new();
    let row = |step: u64, mean: u64, heap: u64| {
        format!(
            "pe parcurs 2026-12-16 17:00: #513 pasul {step} din 36446: pierderea medie pe ultimii 2000 pasi 1.9000, pasul \
             intreg mediu {mean} us; heap {heap} / 4863 MiB, lista libera 3 noduri pe pas (media ferestrei); punct de \
             control dupa pasul {step}: 1121 MiB intr-un fisier, sha256 0123456789abcdef, recitit\n"
        )
    };
    for k in 1..=16 {
        s += &row(2_000 * k, 274_000, 332);
    }
    s += &row(DONE, mean_last, heap_last);
    s += "pe parcurs 2026-12-16 18:49: #513: pasii s-au oprit dupa 32990 din 32990 (fara eroare); urmeaza rezumatul, \
          greutatile citite inapoi si raportul; heap 332 / 4863 MiB\n";
    s += "pe parcurs 2026-12-16 18:49: #513: rezumatul gata (5010 randuri); eliberez memoria pasilor\n";
    s
}

#[test]
fn t479_live_heap_stays_flat() {
    let all = parse_live_heap(LIVE);
    assert_eq!(all.len(), 81);
    // The first three readings are before the steps; above 1 GiB = a checkpoint being written at that moment.
    let steps: Vec<u64> = all[3..].iter().copied().filter(|&k| k < 1 << 20).collect();
    let peaks = all[3..].iter().filter(|&&k| k >= 1 << 20).count();
    assert_eq!((steps.len(), peaks), (71, 7));
    let (first, last) = (steps[0], steps[steps.len() - 1]);
    assert_eq!((first, last), (340_092, 340_348));
    // From the lowest reading to the last: 575 KiB over the whole run. R-S1 would allow 0.5 KiB x 32 990 steps = 16 MiB.
    let low = *steps.iter().min().unwrap();
    assert_eq!(last - low, 575);
    assert_eq!(c197_scurgere::rs1((last - low) << 10, DONE), Answer::Yes);
    // At most ~18 bytes a step: the run did not pile up blocks for each step.
    assert_eq!((last - low) * 1024 / DONE, 17);
}

#[test]
fn t479_a_cut_report_leaves_the_rule_undecided() {
    let text = cut_report(274_100, 332);
    let c = parse_cut(&text);
    assert_eq!(c.steps, Some((DONE, DONE, true)));
    assert_eq!(c.summary_rows, Some(5_010));
    assert!(c.lost_after_summary());
    // The rule of C-201 p.3 as written on 15 Dec; the agent read 281 W more than 2 h into the run.
    let v = c201_k1::judge(&text, Some(281_000));
    assert_eq!(v.end, None);
    assert_eq!(v.night.n1_heat, Answer::Undecided);
    assert_eq!(v.night.n2_memory, Answer::Undecided);
    assert_eq!(v.n3_errors, Answer::Undecided);
    assert_eq!(v.leak.rs1_heap, Answer::Undecided);
    assert_eq!(v.leak.rs2_speed, Answer::Undecided);
    assert_eq!(v.leak.rs3_power, Answer::Yes);
    assert_eq!(c197_scurgere::g1(&v.leak), Answer::Undecided);
    assert!(!v.has_verdict() && !v.good());
    assert_eq!(
        c201_k1::gate_for_night(&v, c197_scurgere::g1(&v.leak)),
        Gate::Undecided
    );
    // A returned test is not a cut one.
    let whole = text + "pe parcurs 2026-12-16 18:51: test-placa nr. 1: testul s-a intors (x)\n";
    assert!(!parse_cut(&whole).lost_after_summary());
}

#[test]
fn t479_progress_rows_give_the_first_r_s1_and_the_drift() {
    let good = cut_report(274_100, 333);
    assert_eq!(rs1_progress(&good), Answer::Yes);
    assert_eq!(step_drift_permille(&good), Some(1_000));
    // The leak of the night 13→14 (3 952 bytes a step = ~117 MiB here) and its slow end are both seen.
    let bad = cut_report(379_000, 332 + 117);
    assert_eq!(rs1_progress(&bad), Answer::No);
    assert_eq!(step_drift_permille(&bad), Some(1_383));
    assert_eq!(rs1_progress(""), Answer::Undecided);
    assert_eq!(step_drift_permille(""), None);
}

#[test]
fn t479_the_steps_fit_the_prediction() {
    // Written on 15 Dec: 31 000–34 500 steps in the 152 min budget, CALCUL 33 640 at 271.1 ms.
    assert!((31_000..=34_500).contains(&DONE));
    let calc = c201_k1::predicted_steps(c201_k1::K1_2H_BUDGET_S, c201_k1::K1_STEP_US);
    assert_eq!(calc, 33_640);
    assert_eq!(c201_k1::K1_2H_BUDGET_S * 1_000_000 / DONE, 276_447);
}
