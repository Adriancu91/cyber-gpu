//! T360 (CALCUL on the board's MEASURED numbers): os-561, `q8_cols_t` v3 in the 8-bit step (`--pas-q8-v3`, C-169 S2c).
//! Three rows, one start (`ciclu-auto-20261203-0729 / -0745 / -0800.txt`, `gpu-jurnal-392/393/394`): (1) witness
//! `--pas-q8` (v2 + v10 + cap, the defaults), (2) the same with `--pas-q8-v3`, (3) the witness again. All lot 6 x 512,
//! Kronos's real data, OS `63948a3`. Row 1 ran its 10 steps but was stopped by the thermal watch after step 10
//! (reason 0x20 at 54 C) and printed no timing; only rows 2 and 3 are compared. Nothing here runs on a board; the
//! numbers are copied from the journals and judged against Y5-Y7 written before the code
//! (`docs/C-169_PAS_8BITI_PLAN.md` §40). Note: `docs/C-157_OS561.md`.

/// `placa` per step, us, median over 10 steps (MEASURED).
const V3: f64 = 77_848.0;
const WITNESS: f64 = 81_234.0;
/// os-558's head row (the same witness command, another start; MEASURED).
const OS558_HEAD: f64 = 81_129.0;

/// Losses and norms of the 10 steps, 4 decimals as printed, x1e4 (MEASURED). Identical on rows 2 and 3 and equal to
/// os-558's.
const LOSS: [[u32; 10]; 2] = [
    [
        10_191, 15_879, 17_461, 15_478, 13_219, 17_576, 12_462, 9_952, 16_462, 19_514,
    ],
    [
        10_191, 15_879, 17_461, 15_478, 13_219, 17_576, 12_462, 9_952, 16_462, 19_514,
    ],
];
const NORM: [[u32; 10]; 2] = [
    [
        22_185, 26_196, 26_998, 26_540, 26_307, 28_514, 23_075, 22_374, 25_040, 29_290,
    ],
    [
        22_185, 26_196, 26_998, 26_540, 26_307, 28_514, 23_075, 22_374, 25_040, 29_290,
    ],
];
const OS558_LOSS: [u32; 10] = [
    10_191, 15_879, 17_461, 15_478, 13_219, 17_576, 12_462, 9_952, 16_462, 19_514,
];

/// Profile (us, median over 10 steps; MEASURED): `q8_cols_t` (144 launches), the stage `q8` (the 144 weight copies),
/// the stage `inapoi`. Row 2 (v3) / row 3 (witness, v2).
const COLS_T: [f64; 2] = [6_514.0, 9_838.0];
const Q8_STAGE: [f64; 2] = [3_572.0, 3_856.0];
const BACK: [f64; 2] = [49_520.0, 52_570.0];
const PROFILE: [f64; 2] = [77_848.0, 81_234.0];
const LAUNCHES: [u32; 2] = [828, 828];
/// Windows + PyTorch on the same board, lot 6 x 512 (the OS's reference line, ~39 300 symbols/s).
const WINDOWS: f64 = 39_300.0;

/// Row 1: the thermal panel after each step (MEASURED): reasons and temperature. 0x20 only after step 10.
const ROW1_REASONS: [u32; 10] = [0x1, 0x1, 0x1, 0x4, 0x4, 0x4, 0x4, 0x4, 0x4, 0x24];
const ROW1_TEMP_C: [u32; 10] = [45, 45, 51, 51, 51, 51, 51, 51, 54, 54];

fn sym_per_s(us: f64) -> f64 {
    6.0 * 512.0 / (us * 1e-6)
}

#[test]
fn t360_y7_same_numbers() {
    // Y7: the same 10 losses and norms as the witness (and as os-558's rows).
    assert_eq!(LOSS[0], LOSS[1]);
    assert_eq!(NORM[0], NORM[1]);
    assert_eq!(LOSS[0], OS558_LOSS);
}

#[test]
fn t360_y5_y6_time() {
    // Y5: q8_cols_t 6.8-8.6 ms predicted; measured 6.51 ms -> below the band (MISSED, faster).
    const { assert!(COLS_T[0] < 6_800.0) };
    assert!(
        (COLS_T[0] / COLS_T[1] - 0.662).abs() < 0.001,
        "x{:.3}",
        COLS_T[0] / COLS_T[1]
    );
    // Y6: -1.0 ... -3.0 ms predicted; measured -3.39 ms -> past the band (MISSED, more).
    let gain = V3 - WITNESS;
    assert_eq!(gain, -3_386.0);
    assert!(gain < -3_000.0);
    // The whole gain is q8_cols_t's (-3.32 ms) within 70 us.
    assert!((gain - (COLS_T[0] - COLS_T[1])).abs() < 100.0);
    // Of it, 0.28 ms falls in the weight-copy stage (48 of the 144 q8_cols_t) and 3.05 ms in `inapoi` (the 96 roundings
    // of dW's activations).
    assert_eq!(Q8_STAGE[0] - Q8_STAGE[1], -284.0);
    assert_eq!(BACK[0] - BACK[1], -3_050.0);
    // The witness here = os-558's head row within 0.13 %.
    assert!((WITNESS / OS558_HEAD - 1.0).abs() < 0.0015);
    // The profile sum = the board step; the same launches on both rows.
    assert_eq!(PROFILE, [V3, WITNESS]);
    assert_eq!(LAUNCHES[0], LAUNCHES[1]);
    // 39 461 symbols/s: 100.4 % of Windows + PyTorch on the same board.
    assert_eq!(sym_per_s(V3).floor() as u32, 39_461);
    assert!((sym_per_s(V3) / WINDOWS - 1.004).abs() < 0.001);
    assert_eq!(sym_per_s(WITNESS).floor() as u32, 37_816);
}

#[test]
fn t360_row1_thermal_stop_after_the_last_step() {
    // 0x20 (software thermal slowdown) appeared only in the reading after step 10, at 54 C; every earlier reading had
    // only 0x1 / 0x4 (0x4 = power cap, harmless, T179c). The stop came when all 10 steps had already run.
    let first20 = ROW1_REASONS.iter().position(|r| r & 0x20 != 0);
    assert_eq!(first20, Some(9));
    assert!(ROW1_TEMP_C.iter().all(|&t| t < 60));
    assert_eq!(*ROW1_TEMP_C.iter().max().unwrap(), 54);
}
