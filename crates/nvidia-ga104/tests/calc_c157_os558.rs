//! T357 (CALCUL on the board's MEASURED numbers): os-558, the f16 head on top of the 8-bit step (`--pas-q8-cap`,
//! C-169 F4q). Three rows, one start (K2 after S154, `ciclu-auto-20261203-0349 / -0405 / -0420.txt`,
//! `gpu-jurnal-389/390/391`): (1) witness `--pas-q8 --pas-q8-v2 --pas-q8-v10`, (2) the same + `--pas-q8-cap`,
//! (3) the witness again. All lot 6 x 512, Kronos's real data, OS `a4b8738`. Nothing here runs on a board; the numbers
//! are copied from the journals and judged against P1 / P2 written before the code (`docs/C-169_PAS_8BITI_PLAN.md`
//! §37). Note: `docs/C-157_OS558.md`.

/// `us pe pas placa (median, din inregistrari)` (MEASURED).
const WITNESS_1: f64 = 83_994.0; // 0x1481a
const HEAD: f64 = 81_129.0; // 0x13ce9
const WITNESS_2: f64 = 83_940.0; // 0x147e4

/// Losses and gradient norms of the 10 steps, as printed (MEASURED), x1e4. Identical on all three rows.
const LOSS: [u32; 10] = [
    10_191, 15_879, 17_461, 15_478, 13_219, 17_576, 12_462, 9_952, 16_462, 19_514,
];
const NORM: [u32; 10] = [
    22_185, 26_196, 26_998, 26_540, 26_307, 28_514, 23_075, 22_374, 25_040, 29_290,
];
/// `pierderea la pasul 1 / la ultimul pas (x1e4)` of the three rows (MEASURED; the printed integers).
const LOSS_ENDS: [[u32; 2]; 3] = [[0x27ce, 0x4c39], [0x27ce, 0x4c39], [0x27ce, 0x4c39]];

/// Profile of the head pieces (us, median over 10 steps; MEASURED). Witness 1 / head row.
const CAP_DX: [f64; 2] = [4_018.0, 2_491.0]; // mm_tc_v7 -> mm_tc_v10n_nn_t2
const CAP_DW: [f64; 2] = [3_112.0, 2_113.0]; // mm_tc_v9_tn -> mm_tc_v10_tn
const ERROR: [f64; 2] = [1_454.0, 1_254.0]; // xent -> xent_o16
const BACK_STAGE: [f64; 2] = [55_158.0, 52_553.0]; // `inapoi`
/// Launch and command-byte counters (MEASURED): profile launches, command bytes per step.
const PROFILE_LAUNCHES: [u32; 3] = [828, 828, 828];
const CMD_BYTES: [u32; 3] = [0x9bc0, 0x9bc0, 0x9bc0];

/// Whole steps 2..10 (`pasul intreg`, us; MEASURED). The next step is submitted early, so single values zig-zag.
const WHOLE_W1: [f64; 9] = [
    149_242.0, 66_020.0, 84_443.0, 112_150.0, 66_783.0, 113_575.0, 66_225.0, 84_467.0, 48_719.0,
];
const WHOLE_HEAD: [f64; 9] = [
    112_878.0, 109_223.0, 65_405.0, 81_952.0, 109_790.0, 65_994.0, 111_058.0, 65_380.0, 47_210.0,
];
const WHOLE_W2: [f64; 9] = [
    150_429.0, 65_533.0, 114_198.0, 65_473.0, 84_847.0, 110_248.0, 65_660.0, 84_298.0, 49_173.0,
];
/// The OS's `us pe pas intreg (median)` of the head row (MEASURED, 0x1aaa7): the upper middle of all 10 steps.
const WHOLE_MEDIAN_PRINTED_HEAD: f64 = 109_223.0;
const STEP1_HEAD_WHOLE: f64 = 383_455.0;

fn sym_per_s(us: f64) -> f64 {
    6.0 * 512.0 / (us * 1e-6)
}

fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

#[test]
fn t357_p1_same_numbers_on_all_three_rows() {
    // P1: the same 10 losses and norms as the witness (printed identically on every step of all three rows).
    assert_eq!(LOSS_ENDS[0], LOSS_ENDS[1]);
    assert_eq!(LOSS_ENDS[1], LOSS_ENDS[2]);
    // The counter (x1e4, truncated) and the step lines (4 decimals, rounded) differ by at most one unit.
    assert!(LOSS[0] - LOSS_ENDS[1][0] <= 1 && LOSS[9] - LOSS_ENDS[1][1] <= 1);
    assert_eq!(NORM.len(), 10);
    // The same printed ends as `--pas-q8` in os-551 ... os-556 (10190 / 19513 in the x1e4 counter, 1.0191 / 1.9514 in
    // the 4-decimal step lines: the counter truncates, the step line rounds).
    assert_eq!(LOSS_ENDS[1], [10_190, 19_513]);
}

#[test]
fn t357_p2_gain_in_the_band_written_before() {
    // P2: net -2.3 ... -3.0 ms per step against the witness of the same start.
    let witness = (WITNESS_1 + WITNESS_2) / 2.0;
    let gain = HEAD - witness;
    assert!((-3_000.0..=-2_300.0).contains(&gain), "{gain}");
    assert!((-2_840.0..-2_835.0).contains(&gain), "{gain}");
    // Against each witness separately, also inside the band.
    for w in [WITNESS_1, WITNESS_2] {
        assert!((-3_000.0..=-2_300.0).contains(&(HEAD - w)));
    }
    // The predicted absolute ~81.2 ms / ~37 800 symbols/s.
    assert_eq!(sym_per_s(HEAD).floor() as u32, 37_865);
    assert_eq!(sym_per_s(WITNESS_1).floor() as u32, 36_574);
    // The third row of the start is NOT slower here (os-554 had +0.27 / +0.81 ms on its third row): -54 us.
    assert!((WITNESS_2 - WITNESS_1).abs() < 100.0);
}

#[test]
fn t357_where_the_gain_is() {
    let dx = CAP_DX[1] - CAP_DX[0];
    let dw = CAP_DW[1] - CAP_DW[0];
    let err = ERROR[1] - ERROR[0];
    assert_eq!((dx, dw, err), (-1_527.0, -999.0, -200.0));
    // The three replaced launches explain -2.73 ms of the -2.84 ms; the rest of `inapoi` moved by -79 us (noise).
    let pieces = dx + dw + err;
    assert_eq!(pieces, -2_726.0);
    let back_rest = (BACK_STAGE[1] - BACK_STAGE[0]) - (dx + dw);
    assert_eq!(back_rest, -79.0);
    // The same programs measured on the f16 path (os-553 / os-556): cap-dX 2.51 ms on mm_tc_v10n_nn_t2; here 2.49.
    assert!((CAP_DX[1] - 2_510.0).abs() < 50.0);
    // Q1 on the board: the same launches and the same command bytes as the witness.
    assert!(PROFILE_LAUNCHES.iter().all(|&n| n == 828));
    assert!(CMD_BYTES.iter().all(|&b| b == 39_872));
}

#[test]
fn t357_whole_step_median_is_unstable_mean_is_not() {
    // The OS's printed whole-step median for the head row (109.2 ms) is the upper middle of 10 zig-zag values
    // (step 1 included): it is not the step time.
    let mut all: Vec<f64> = WHOLE_HEAD.to_vec();
    all.push(STEP1_HEAD_WHOLE);
    all.sort_by(|a, b| a.partial_cmp(b).unwrap());
    assert_eq!(all[5], WHOLE_MEDIAN_PRINTED_HEAD);
    // The mean of steps 2..10 of the whole step follows the board: -2.43 ms against the two witnesses.
    let w = (mean(&WHOLE_W1) + mean(&WHOLE_W2)) / 2.0;
    let gain = mean(&WHOLE_HEAD) - w;
    assert!((-2_450.0..-2_400.0).contains(&gain), "{gain}");
    // And the mean whole step is ~3.8-4.3 ms above the board step on every row (host work + the first steps' refill).
    for (whole, board) in [
        (&WHOLE_W1, WITNESS_1),
        (&WHOLE_HEAD, HEAD),
        (&WHOLE_W2, WITNESS_2),
    ] {
        let over = mean(whole) - board;
        assert!((3_500.0..4_500.0).contains(&over), "{over}");
    }
}
