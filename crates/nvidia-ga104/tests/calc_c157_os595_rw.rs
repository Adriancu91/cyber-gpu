//! T410 (CALCUL on the board's MEASURED numbers): os-593 / os-595 row 6, `--pas-q8-rw` (C-169 §75 / §76): the 24
//! `ln_fwd_q8` and the 24 `q8_rows` of step #513 on the one-warp-per-row programs `ln_fwd_q8_w` / `q8_rows_w`, over
//! `-wqa -cst -pmax` (and `-v3 -v10 -cap -wq --pas-atentie-v5`, like the witness). Witness `-pmax` / `-pmax -rw` /
//! witness `-pmax` in one start (tests 1-3 after the start; cycles `ciclu-auto-20261205-1130 / -1146 / -1202`,
//! journals 473 / 474 / 475 in `Cyber-hub/rezultate/os-automat/2026-12-05/`).
//! Nothing here runs on a board; the numbers are copied from the reports and judged against V4-V6, written before
//! the code (`docs/C-169_PAS_8BITI_PLAN.md` §75). Note: `docs/C-157_OS595.md` §6.

/// Median step us (10 steps): witness 11:30, `-rw` 11:46, witness 12:02 (MEASURED).
const STEP: [f64; 3] = [70_449.0, 71_332.0, 70_341.0];
/// `ln_fwd_q8` (witness) / `ln_fwd_q8_w` (`-rw`), us per step over 24 launches (MEASURED).
const LN: [f64; 3] = [1_470.0, 1_988.0, 1_471.0];
/// `q8_rows` (witness) / `q8_rows_w` (`-rw`), us per step over 24 launches = 12 layers x (out + proj) (MEASURED).
const ROWS: [f64; 3] = [1_850.0, 2_449.0, 1_844.0];
/// The profile's "inainte" (forward) total, us (MEASURED): both programs live there.
const FORWARD: [f64; 3] = [18_000.0, 19_092.0, 17_996.0];
/// The profile's "inapoi" (backward) total, us (MEASURED): untouched by `-rw`.
const BACKWARD: [f64; 3] = [43_801.0, 43_636.0, 43_769.0];
/// Losses of the 10 steps x 1e4 (MEASURED, identical on the three rows, and = os-590 / os-595).
const LOSSES: [[u32; 10]; 3] = [
    [
        10_191, 15_879, 17_461, 15_478, 13_219, 17_576, 12_462, 9_952, 16_462, 19_514,
    ],
    [
        10_191, 15_879, 17_461, 15_478, 13_219, 17_576, 12_462, 9_952, 16_462, 19_514,
    ],
    [
        10_191, 15_879, 17_461, 15_478, 13_219, 17_576, 12_462, 9_952, 16_462, 19_514,
    ],
];
/// Launches per step with the batch copies (MEASURED, the report says "aceleasi ca fara -rw").
const LAUNCHES: u32 = 494;

fn witness_mean(x: [f64; 3]) -> f64 {
    (x[0] + x[2]) / 2.0
}

#[test]
fn t410a_v4_v5_programs() {
    // V4: ln_fwd_q8 61 -> 45 ... 51 us per launch predicted; the board says 61.3 -> 82.8 (+35 %) -> MISSED, wrong way.
    let ln_before = witness_mean(LN) / 24.0;
    let ln_after = LN[1] / 24.0;
    assert!((61.0..61.5).contains(&ln_before));
    assert!((82.5..83.0).contains(&ln_after));
    assert!(ln_after > 51.0);
    let ln_d = LN[1] - witness_mean(LN);
    assert_eq!(ln_d, 517.5);
    // V5: q8_rows 154 -> 121 ... 132 us per layer predicted; the board says 153.9 -> 204.1 (+33 %) -> MISSED.
    let rows_before = witness_mean(ROWS) / 12.0;
    let rows_after = ROWS[1] / 12.0;
    assert!((153.5..154.5).contains(&rows_before));
    assert!((204.0..204.2).contains(&rows_after));
    assert!(rows_after > 132.0);
    let rows_d = ROWS[1] - witness_mean(ROWS);
    assert_eq!(rows_d, 602.0);
    // Each program loses on its own, so the rule's "only the one that wins" clause takes neither.
    assert!(ln_d > 0.0 && rows_d > 0.0);
    // The witnesses repeat within 6 us: the difference is not noise.
    assert!((LN[0] - LN[2]).abs() <= 1.0);
    assert!((ROWS[0] - ROWS[2]).abs() <= 6.0);
}

#[test]
fn t410b_v6_and_the_step() {
    // V6: the same 10 losses on all three rows (and the same as os-590 / os-595) -> CONFIRMED.
    assert_eq!(LOSSES[0], LOSSES[1]);
    assert_eq!(LOSSES[1], LOSSES[2]);
    assert_eq!(LOSSES[1][0], 10_191);
    assert_eq!(LOSSES[1][9], 19_514);
    assert_eq!(LAUNCHES, 494);
    // The step: +0.937 ms against the mean of the two witnesses (their spread 108 us); predicted -0.53 ... -0.75
    // (wide band -0.35 ... -0.9). Rule written in §75: under 0.15 ms of GAIN -> does not go in.
    let d = STEP[1] - witness_mean(STEP);
    assert_eq!(d, 937.0);
    assert_eq!(STEP[0] - STEP[2], 108.0);
    assert!(d > 8.0 * (STEP[0] - STEP[2]));
    assert!(-d < 150.0);
    // The forward total moved by +1 094 us, the two programs by +1 119.5 (102 %); the backward did not grow (-136).
    let fwd = FORWARD[1] - witness_mean(FORWARD);
    assert_eq!(fwd, 1_094.0);
    let progs = 517.5 + 602.0;
    assert!((progs / fwd - 1.0).abs() < 0.03);
    let back = BACKWARD[1] - witness_mean(BACKWARD);
    assert_eq!(back, -149.0);
    assert!(back < 0.0);
}

#[test]
fn t410c_why_occupancy_and_latency() {
    // DEDUS (not measured; the profile gives no counters). GA104 (RTX 3070 Ti): 48 SM, 4 schedulers each, at most
    // 16 resident blocks and 48 warps per SM, 65 536 registers per SM.
    const SM: u32 = 48;
    const MAX_BLOCKS: u32 = 16;
    const REGS: u32 = 65_536;
    // The coded programs use blocks of 32 threads (one block per row, §76), not the 256-thread blocks with 8 rows
    // that §75 planned. Warps per SM = min(16 blocks, registers / (144 x 32)) = 14 for ln_fwd_q8_w.
    let by_regs_ln = REGS / (144 * 32);
    let by_regs_rows = REGS / (136 * 32);
    assert_eq!(by_regs_ln, 14);
    assert_eq!(by_regs_rows, 15);
    let warps_ln = by_regs_ln.min(MAX_BLOCKS);
    assert_eq!(warps_ln, 14);
    // §75's 8-rows-per-256-thread-block variant would have been worse at 144 registers: 36 864 registers per block,
    // one block (8 warps) per SM.
    assert_eq!(REGS / (144 * 256), 1);
    // The old ln_fwd_q8: 256 threads, 24 registers -> 6 blocks of 8 warps = 48 warps per SM (the full SM).
    assert_eq!((REGS / (24 * 256)).min(48 / 8), 6);
    // 3 072 rows in waves of 48 x 14 = 672 -> 4.57 -> 5 waves; 82.8 us per launch -> ~16.6 us per row for ONE warp.
    let waves = (3_072.0_f64 / f64::from(SM * warps_ln)).ceil();
    assert_eq!(waves, 5.0);
    let per_row_us = (LN[1] / 24.0) / waves;
    assert!((16.0..17.0).contains(&per_row_us));
    // At the measured 1 785 ... 1 950 MHz that is ~30 000 cycles for the ~2 500 instructions one row executes
    // (§76): ~12 cycles per instruction per warp. With 3.5 warps per scheduler the dependent chains (shuffles,
    // the 24 divisions, MUFU) are not hidden: latency-bound, not memory-bound. Bytes in flight were never the
    // limit (14 rows of 3 KiB = 42 KiB per SM against the old 18 KiB).
    let cycles = per_row_us * 1_785.0;
    let cpi = cycles / 2_500.0;
    assert!((11.0..13.0).contains(&cpi));
    let per_scheduler = f64::from(warps_ln) / 4.0;
    assert_eq!(per_scheduler, 3.5);
}
