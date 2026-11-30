//! T332 (CALCUL on the board's MEASURED numbers): C-170 G4 — why the #513 steps keep ~109 ms outside the max-speed
//! window while one matmul measured outside it was ~9x slower. Nothing here runs on a board; every number is copied
//! from the OS reports named next to it (`docs/C-170_G4_CEREREA_DE_VITEZA.md`).
//!
//! What this test establishes:
//! - the "9x": `mm_tc_v6@64k` on `qkv-513-dx`, 13 221 920 ns after the window (os-485) vs 1 380 128 ns in it (os-490),
//!   the same program, the same bits, the same work;
//! - that ratio is close to the core-clock ratio P0 / P8 that the board reported (1 785 / 210 MHz), a bit above it;
//! - the steps: inside / outside the window differ by well under 1 % (os-535, os-536), i.e. continuous work keeps the
//!   board in P0 by itself (os-534: core median 1 905 MHz with the window expired);
//! - the work between two CPU pauses in the os-485 chain (5 launches) is tens of milliseconds, while a #513 run is
//!   seconds of back-to-back steps with 0..119 us off the board per step.

use nvidia_ga104::gsp::perf::BoostPlan;

/// `mm_tc_v6@64k`, `qkv-513-dx`, median of 5 launches (ns). os-485 (`ciclu-auto-20261127-0952.txt`, row 188), after
/// the 600 s window expired at 714.3 s.
const V6_64K_DX_OUT: f64 = 13_221_920.0;
/// The same, os-490 (`ciclu-auto-20261127-1520.txt`), inside the 1 800 s window (`C-157_OS490_V7_IN_PAS.md` §1).
const V6_64K_DX_IN: f64 = 1_380_128.0;
/// os-485, `ks` rows: core clock right after the accepted request (P0) and at the end of the chain (P8), MHz.
const CORE_P0_OS485: f64 = 1_785.0;
const CORE_P8: f64 = 210.0;
const MEM_P0: f64 = 9_501.0;
const MEM_P8: f64 = 405.0;

/// os-535 (`placa/COADA.md` 30 nov 17:10): P3p 108.83 ms vs the witness 109.45 ms (same start).
const OS535_IN_MS: f64 = 108.83;
const OS535_WITNESS_MS: f64 = 109.45;
/// os-536 (`ciclu-auto-20261130-1748`): median before the re-request (5 steps) / after it (4 steps), us; the re-request
/// was accepted with no effect ("NoEffect": already P0).
const OS536_BEFORE_US: f64 = 108_544.0;
const OS536_AFTER_US: f64 = 108_851.0;
/// os-536 (`placa/COADA.md` 30 nov 18:20): in the window 108.85 ms vs outside it 109.10 ms.
const OS536_IN_MS: f64 = 108.85;
const OS536_OUT_MS: f64 = 109.10;
/// os-534 (`ciclu-auto-20261130-1053`): the 10 steps ran 737.2..742.0 s after a 600 s request, core median 1 905 MHz,
/// load median 100 %, P0 in 8 of 10 readings.
const OS534_CORE_MEDIAN: f64 = 1_905.0;
const OS534_STEPS_FROM_S: f64 = 737.2;

fn promille(a: f64, b: f64) -> f64 {
    (a / b * 1000.0).round()
}

#[test]
fn t332_the_nine_times_is_the_same_program_in_two_clock_states() {
    let r = V6_64K_DX_OUT / V6_64K_DX_IN;
    assert!((9.5..9.7).contains(&r), "out / in = {r}");
    let core = CORE_P0_OS485 / CORE_P8;
    assert!((8.4..8.6).contains(&core), "core P0 / P8 = {core}");
    // A bit slower than the core ratio alone: the memory clock was also down (x23), DEDUS.
    assert!(r > core && r < core * 1.2);
    let mem = MEM_P0 / MEM_P8;
    assert!((23.0..23.8).contains(&mem), "memory P0 / P8 = {mem}");
}

#[test]
fn t332_the_steps_do_not_care_about_the_window() {
    let a = promille(OS535_WITNESS_MS, OS535_IN_MS);
    let b = promille(OS536_AFTER_US, OS536_BEFORE_US);
    let c = promille(OS536_OUT_MS, OS536_IN_MS);
    assert_eq!((a, b, c), (1006.0, 1003.0, 1002.0));
    for p in [a, b, c] {
        assert!(p < 1010.0, "under the centre's 1 % rule: {p}");
    }
    // os-534: outside the window, still near the top clock (the public boost clock of the RTX 3070 Ti is 1 770 MHz).
    let over_boost = promille(OS534_CORE_MEDIAN, 1_770.0);
    assert_eq!(over_boost, 1076.0);
    let p = BoostPlan {
        enabled: true,
        ..BoostPlan::default()
    };
    assert!(!p.covers_ms((OS534_STEPS_FROM_S * 1000.0) as u64, 1));
}

#[test]
fn t332_busy_time_between_pauses() {
    // os-485: one set = 5 launches back to back, then the CPU judges against the model for 34..108 s.
    let busy_in_p0_ms = 5.0 * V6_64K_DX_IN / 1e6;
    let busy_in_p8_ms = 5.0 * V6_64K_DX_OUT / 1e6;
    assert!((6.8..7.0).contains(&busy_in_p0_ms));
    assert!((66.0..66.2).contains(&busy_in_p8_ms));
    // #513: 10 steps of ~109 ms back to back = ~1.1 s of continuous work, 0..119 us off the board per step.
    let run_ms = 10.0 * OS536_IN_MS;
    assert!(run_ms > 16.0 * busy_in_p8_ms);
    let off_board = promille(119.0, OS536_IN_MS * 1000.0);
    assert_eq!(off_board, 1.0, "~1 promille off the board at most");
}
