//! T514 — C-210 M-1 on the board (`cand-834a`, 24 Dec 2026 18:44–20:44, the centre's note 20:53): the rules M-1a…M-1c
//! read mechanically on the MEASURED numbers of `rezultate/2026-12-24-workstation-m1/REZULTAT.md` (hub), and the
//! CALCUL of what the measured link time means for the fast step. No board, no simulation: arithmetic only.
//! `docs/C-210_M1_VERDICT.md`.

use nvidia_ga104::c197_verdict::Answer;
use nvidia_ga104::model_mare::{StateRamRun, judge_state_ram_probe, speed_ratio_on};

/// MEASURED, 12 × 768 at 6 × 4, 200 steps: the loss to the 7 digits of the report, the median board step, the free
/// board memory. The report gives no loss at step 1 for these rows (not needed by M-1a / M-1b).
fn r12(step_ms: f64, free: u64) -> StateRamRun {
    StateRamRun {
        steps_done: 200,
        loss_first: None,
        loss_last: Some(4.639295),
        nonfinite: false,
        free_mib: Some(free),
        step_ms: Some(step_ms),
    }
}

/// MEASURED, 26 × 768 at 3 × 8 with v in RAM: cut by the clock at step 175 (loss 9.861 → 1.7765); the free board
/// memory of this row is not in the report.
fn big26() -> StateRamRun {
    StateRamRun {
        steps_done: 175,
        loss_first: Some(9.861),
        loss_last: Some(1.7765),
        nonfinite: false,
        free_mib: None,
        step_ms: Some(14_558.0),
    }
}

#[test]
fn t514a_m1_rules_on_the_board_numbers() {
    let board = r12(7_173.5, 2_309);
    let v = r12(7_235.0, 2_633);
    let mv = r12(7_297.5, 2_958);
    let big = big26();
    let jv = judge_state_ram_probe(&board, &v, Some(&big));
    let jmv = judge_state_ram_probe(&board, &mv, None);
    println!("T514a V: {:?}", jv);
    println!("T514a MV: {:?}", jmv);
    // M-1a: the same loss at all reported digits → DA with our tolerance 1e-5; no bug.
    assert_eq!(jv.m1a, Answer::Yes);
    assert_eq!(jmv.m1a, Answer::Yes);
    assert_eq!(jv.m1a_bug, Answer::No);
    // M-1b on the probe's own (slow) step: literally DA (99.1 % / 98.3 %) — not the fast step, see T514b.
    assert_eq!(jv.m1b_probe, Answer::Yes);
    assert_eq!(jmv.m1b_probe, Answer::Yes);
    // M-1c: 175 of 200 steps and no free-memory row → NEDECIS (never DA on a cut run).
    assert_eq!(jv.m1c, Answer::Undecided);
    // The same run complete with ≥ 300 MiB free would be DA; with 299 NU; with a NaN NU (the rule's edges).
    let full = StateRamRun {
        steps_done: 200,
        free_mib: Some(677),
        ..big
    };
    assert_eq!(
        judge_state_ram_probe(&board, &v, Some(&full)).m1c,
        Answer::Yes
    );
    let tight = StateRamRun {
        free_mib: Some(299),
        ..full
    };
    assert_eq!(
        judge_state_ram_probe(&board, &v, Some(&tight)).m1c,
        Answer::No
    );
    let nan = StateRamRun {
        nonfinite: true,
        ..full
    };
    assert_eq!(
        judge_state_ram_probe(&board, &v, Some(&nan)).m1c,
        Answer::No
    );
    // A loss off by more than the centre's 0.002: a bug, the probe stops.
    let off = StateRamRun {
        loss_last: Some(4.642),
        ..v
    };
    let j = judge_state_ram_probe(&board, &off, None);
    assert_eq!((j.m1a, j.m1a_bug), (Answer::No, Answer::Yes));
    // Off by 1e-4: our stricter tolerance fails, the centre's does not.
    let near = StateRamRun {
        loss_last: Some(4.639395),
        ..v
    };
    let j = judge_state_ram_probe(&board, &near, None);
    assert_eq!((j.m1a, j.m1a_bug), (Answer::No, Answer::No));
}

#[test]
fn t514b_what_the_link_time_means_for_the_fast_step() {
    // CALCUL: the measured extra time (+61.5 ms V, +124.0 ms MV) on the fast step of today (the 6 × 4 witness,
    // 273.3 ms MEASURED os-630), with no overlap — as the copies are sent today (same channel, in the step).
    let fast = 273.3;
    let v = speed_ratio_on(fast, 7_173.5, 7_235.0).unwrap();
    let mv = speed_ratio_on(fast, 7_173.5, 7_297.5).unwrap();
    println!("T514b V {:.3}, MV {:.3}", v, mv);
    assert!((0.81..0.82).contains(&v), "V {v}");
    assert!((0.68..0.69).contains(&mv), "MV {mv}");
    assert!(v >= 0.75 && mv < 0.75);
    // Our DEDUS of 23 Dec (R5): V +60.7 ms, MV +121.3 ms; the bands written before: V +58…+64, MV +115…+127.
    let (dv, dmv): (f64, f64) = (7_235.0 - 7_173.5, 7_297.5 - 7_173.5);
    assert!((58.0..=64.0).contains(&dv) && (115.0..=127.0).contains(&dmv));
    // The link alone, from the MEASURED copy speeds (11 780 MB/s up, 13 529 MB/s down) for v (373 MiB each way):
    let mb = 373.0 * 1.048_576;
    let link = mb / 11_780.0 * 1e3 + mb / 13_529.0 * 1e3;
    println!(
        "T514b v up + down at the measured copy speeds: {:.1} ms (measured in the step: {:.1})",
        link, dv
    );
    assert!((link - dv).abs() < 2.0);
    assert_eq!(speed_ratio_on(fast, 10.0, 9.0), None);
}

#[test]
fn t514c_why_the_probe_step_takes_7_seconds() {
    // CALCUL: the probe packs its lists with `pack_mixed` (the first tensor-core program `mm_tc`, MEASURED on qkv-513:
    // 21.15 ms = 1.03 TFLOP/s), not the fast chain. Matrix work of one step: 6 × weights-in-matmuls × tokens.
    let e = 768.0f64;
    let per_layer = 12.0 * e * e; // qkv 3E², proj E², MLP 8E² (MACs per token)
    let head = e * 16_384.0;
    let tokens = 24.0 * 513.0; // 6 × 4 and 3 × 8 both: 24 windows of 513
    let tflop = |layers: f64| 6.0 * (layers * per_layer + head) * tokens / 1e12;
    let (t12, t26) = (tflop(12.0), tflop(26.0));
    let rate = 1.03; // TFLOP/s, MEASURED `mm_tc` on qkv-513
    let (p12, p26) = (t12 / rate * 1e3, t26 / rate * 1e3);
    println!(
        "T514c 12 x 768: {t12:.2} TFLOP -> {p12:.0} ms at 1.03 TFLOP/s (measured 7 173.5); 26 x 768: {t26:.2} TFLOP -> {p26:.0} ms (measured ~14 558)"
    );
    assert!((p12 / 7_173.5 - 1.0).abs() < 0.05);
    assert!((p26 / 14_558.0 - 1.0).abs() < 0.05);
    // The fast step does the same 12 × 768 work in 273.3 ms: ~26 TFLOP/s effective, ×26 faster.
    assert!((t12 / 0.2733 / rate) > 20.0);
}
