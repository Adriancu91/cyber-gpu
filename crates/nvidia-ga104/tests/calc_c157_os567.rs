//! T370 (CALCUL on the board's MEASURED numbers): two comparisons read on 3 Dec 2026, evening.
//!
//! (a) os-566 row (c), `xent_r3` (`--pas-v10-cap-r3`, C-168 v10 F4h): one start, cycles
//!     `ciclu-auto-20261203-1859 / -1915 / -1931.txt` (OS `bc7e00d`) = witness `--pas-v10` (with `-r`) / `-cap-r3` / witness.
//!     The first witness was stopped by the thermal watch after step 9 (0x20 at 52 C), so its median is over 9 steps.
//! (b) os-567, `--pas-q8-dy` (C-169 S6) on top of `--pas-q8-rcm`: one start, cycles `-1959 / -2015 / -2031` = witness
//!     `--pas-q8` / `-rcm -dy` / witness. All three rows ran outside the 600 s max-clock window (the same for all three).
//!
//! Lot 6 x 512, Kronos's real data. Nothing here runs on a board; the numbers are copied from the reports and judged
//! against H5 / H6 (`docs/C-168_V10_F16_PROPUNERE.md` §38) and D5 / D6 (`docs/C-169_PAS_8BITI_PLAN.md` §46), written
//! before the code. Note: `docs/C-157_OS567.md`.

/// `placa` per step, us, median (MEASURED).
const V10_WITNESS_1: f64 = 105_056.0; // 9 steps (thermal stop after step 9)
const V10_R3: f64 = 104_368.0;
const V10_WITNESS_2: f64 = 104_903.0;

const Q8_WITNESS_1: f64 = 78_127.0;
const Q8_DY: f64 = 81_005.0;
const Q8_WITNESS_2: f64 = 77_997.0;

/// os-566 (cycles 17:54 / 18:10): witness and `-rcm` alone (MEASURED, T366).
const OS566_WITNESS: f64 = 77_914.0;
const OS566_RCM: f64 = 79_808.0;
/// os-566 per program, `-rcm` alone (MEASURED, T366): the 48 weight launches.
const OS566_ROWS_CM_W: f64 = 4_461.0;
const OS566_ROWS_W: f64 = 1_356.0;
const OS566_COLMAX_W: f64 = 1_155.0;

/// Losses / norms of the 10 steps, 4 decimals as printed, x1e4 (MEASURED).
const V10_LOSS: [u32; 10] = [
    10_107, 15_824, 17_408, 15_396, 13_127, 17_564, 12_398, 9_854, 16_436, 19_418,
];
const V10_NORM: [u32; 10] = [
    21_885, 25_985, 27_164, 25_815, 25_611, 28_846, 22_577, 21_894, 24_509, 28_721,
];
/// Rows 1915 and 1931 printed exactly `V10_LOSS` / `V10_NORM`; row 1859 the first 9 of them.
const V10_ROWS_SAME: [bool; 3] = [true, true, true];

const Q8_LOSS: [u32; 10] = [
    10_191, 15_879, 17_461, 15_478, 13_219, 17_576, 12_462, 9_952, 16_462, 19_514,
];
const Q8_NORM: [u32; 10] = [
    22_185, 26_196, 26_998, 26_540, 26_307, 28_514, 23_075, 22_374, 25_040, 29_290,
];
/// os-566 / os-561 printed the same 8-bit losses (T366).
const OS566_Q8_LOSS: [u32; 10] = [
    10_191, 15_879, 17_461, 15_478, 13_219, 17_576, 12_462, 9_952, 16_462, 19_514,
];

/// Profile by program, us (MEASURED). v10: witness 1931 / r3 1915.
const XENT: [f64; 2] = [890.0, 576.0];
/// The other programs of the v10 step (sum of the 25 shared names), r3 1915 minus witness 1931.
const V10_OTHERS_DIFF: f64 = -240.0;
/// Sum of all program lines of the profile, witness 1931 / r3 1915.
const V10_PROFILE_SUM: [f64; 2] = [104_942.0, 104_388.0];
const V10_LAUNCHES: [u32; 2] = [419, 419];

/// q8 per program, us / launches (MEASURED): witness 1959, dy 2015, witness 2031.
const Q8_ROWS: [(f64, u32); 3] = [(6_244.0, 120), (1_843.0, 24), (6_222.0, 120)];
const Q8_COLMAX: [(f64, u32); 3] = [(5_448.0, 144), (1_950.0, 48), (5_446.0, 144)];
const Q8_ROWS_CM_DY_RUN: (f64, u32) = (10_817.0, 96);
const Q8_COLS_T_V3: [f64; 3] = [6_529.0, 6_689.0, 6_521.0];
const Q8_LAUNCHES: [u32; 3] = [828, 732, 828];

fn sym_per_s(us: f64) -> f64 {
    6.0 * 512.0 / (us * 1e-6)
}

#[test]
fn t370a_r3_h6_same_numbers() {
    assert!(V10_ROWS_SAME.iter().all(|&s| s));
    // The 8-bit and v10 paths differ (sanity: we did not copy one list twice).
    assert_ne!(V10_LOSS, Q8_LOSS);
    assert_eq!(V10_LOSS[0], 10_107);
    assert_eq!(V10_NORM[9], 28_721);
    assert_eq!(V10_LAUNCHES[0], V10_LAUNCHES[1]);
}

#[test]
fn t370b_r3_h5_confirmed_and_rule() {
    // H5: xent_r3 0.54-0.70 ms (xent_r 0.887 in os-557) -> measured 0.576.
    assert!((540.0..=700.0).contains(&XENT[1]));
    let program = XENT[1] - XENT[0];
    assert_eq!(program, -314.0);
    // H5: step -0.19 ... -0.35 ms against -cap-r: the program's own gain is inside the band.
    assert!((-350.0..=-190.0).contains(&program));
    // The medians say more (-0.535 / -0.688), because every other program was ~0.2 % faster on the r3 row.
    assert_eq!(V10_R3 - V10_WITNESS_2, -535.0);
    assert_eq!(V10_R3 - V10_WITNESS_1, -688.0);
    assert_eq!(
        program + V10_OTHERS_DIFF,
        V10_PROFILE_SUM[1] - V10_PROFILE_SUM[0]
    );
    assert!((V10_OTHERS_DIFF / (V10_PROFILE_SUM[0] - XENT[0])).abs() < 0.003);
    // Rule (§38, written before): gain > 0.25 ms against -cap-r -> default instead of -r.
    // Judged on the conservative number (the program alone), not on the medians.
    assert!(-program > 250.0);
    assert_eq!(sym_per_s(V10_R3).floor() as u32, 29_434);
    assert_eq!(sym_per_s(V10_WITNESS_2).floor() as u32, 29_284);
}

#[test]
fn t370c_dy_d6_same_numbers_d1_launches() {
    // D6: same losses and norms as both witnesses (printed lists identical on 1959 / 2015 / 2031).
    assert_eq!(Q8_LOSS, OS566_Q8_LOSS);
    assert_eq!(Q8_NORM[0], 22_185);
    // D1 on the board: -48 (rcm) -48 (dy) launches.
    assert_eq!(Q8_LAUNCHES[0] - Q8_LAUNCHES[1], 96);
    assert_eq!(Q8_LAUNCHES[0], Q8_LAUNCHES[2]);
    assert_eq!(Q8_ROWS_CM_DY_RUN.1, 96);
}

#[test]
fn t370d_dy_d5_missed_slower() {
    let witness = (Q8_WITNESS_1 + Q8_WITNESS_2) / 2.0;
    assert_eq!(witness, 78_062.0);
    let d = Q8_DY - witness;
    assert_eq!(d, 2_943.0);
    // D5 predicted -0.8 ... -2.3 ms: MISSED, slower. The os-566 note (written before this row) said it would lose (~75 %).
    assert!(d > 0.0);
    // Witnesses agree within 0.2 %; and with os-566's witness within 0.3 %.
    assert!((Q8_WITNESS_1 / Q8_WITNESS_2 - 1.0).abs() < 0.002);
    assert!((witness / OS566_WITNESS - 1.0).abs() < 0.003);
    // Rule (§46): under 0.3 ms -> does not enter.
    assert!(-d < 300.0);
    assert_eq!(sym_per_s(Q8_DY).floor() as u32, 37_923);
}

#[test]
fn t370e_dy_where_the_time_went() {
    let m = |a: [f64; 3]| (a[0] + a[2]) / 2.0;
    let rows_removed = m([Q8_ROWS[0].0, 0.0, Q8_ROWS[2].0]) - Q8_ROWS[1].0;
    let colmax_removed = m([Q8_COLMAX[0].0, 0.0, Q8_COLMAX[2].0]) - Q8_COLMAX[1].0;
    assert_eq!((rows_removed, colmax_removed), (4_390.0, 3_497.0));
    assert_eq!(
        (Q8_ROWS[0].1 - Q8_ROWS[1].1, Q8_COLMAX[0].1 - Q8_COLMAX[1].1),
        (96, 96)
    );
    // Net of the copies: +2.93 ms of the +2.94 (cols_t +0.16 ms, the rest -0.15 ms).
    let net = Q8_ROWS_CM_DY_RUN.0 - rows_removed - colmax_removed;
    assert_eq!(net, 2_930.0);
    assert_eq!(Q8_COLS_T_V3[1] - m(Q8_COLS_T_V3), 164.0);
    // Split (DEDUS: assumes the 48 weight launches cost what they cost in os-566):
    let dy_cm = Q8_ROWS_CM_DY_RUN.0 - OS566_ROWS_CM_W;
    let dy_old = (rows_removed - OS566_ROWS_W) + (colmax_removed - OS566_COLMAX_W);
    assert_eq!((dy_cm, dy_old), (6_356.0, 5_376.0));
    // The dY half alone: +0.98 ms; per launch 132 us against 63 + 49 us.
    assert_eq!(dy_cm - dy_old, 980.0);
    assert_eq!((dy_cm / 48.0).round(), 132.0);
    // Consistent with the medians: (-rcm -dy) - witness = (-rcm alone in os-566) + ~1.0 ms.
    let rcm_alone = OS566_RCM - OS566_WITNESS;
    assert!(((Q8_DY - (Q8_WITNESS_1 + Q8_WITNESS_2) / 2.0) - rcm_alone - 1_000.0).abs() < 100.0);
}
