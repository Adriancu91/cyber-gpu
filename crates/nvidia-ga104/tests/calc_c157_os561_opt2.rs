//! T362 (CALCUL on the board's MEASURED numbers): `--pas-v10-opt2` (C-168 v10 F3e, `opt_step_h16_v2`), shipped in os-561.
//! Two rows with the option, each judged against witnesses (lot 6 x 512, Kronos's real data):
//! - start A (OS `63948a3`, `ciclu-auto-20261203-0934 / -0950 / -1005`): witness `--pas-v10` (head f16 `-cap -x16 -o16`),
//!   the same with `--pas-v10-opt2`, then `--pas-v10-cap-r` (the next default);
//! - start B (OS `e5c06d4`, `ciclu-auto-20261203-1111`, test 3 after two 8-bit rows): `--pas-v10-cap-r --pas-v10-opt2`,
//!   judged against the two `-cap-r` rows of os-557 (`-0900`, `-1005`; other starts).
//!
//! Nothing here runs on a board; the numbers are copied from the reports and judged against Z7 / Z8 written before the
//! code (`docs/C-168_V10_F16_PROPUNERE.md` §32). Note: `docs/C-157_OS561_OPT2.md`.

/// `placa` per step, us, median over 10 steps (MEASURED).
const WITNESS_A: f64 = 105_711.0; // 0934, `opt_step` + 13 `f16_copy` in the step
const OPT2_A: f64 = 105_353.0; // 0950, `opt_step_h16_v2`, copies once at start
const CAP_R: [f64; 2] = [105_224.0, 105_158.0]; // 0900 / 1005 (os-557), copies in the step
const OPT2_R_B: f64 = 104_693.0; // 1111, `-cap-r` + `-opt2`

/// The `opt:pas` launch and the 13 `f16_copy` per step, us, median (MEASURED).
const OPT_STEP: [f64; 3] = [4_789.0, 4_787.0, 4_787.0]; // 0934, 0900, 1005
const F16_COPY_13: [f64; 3] = [459.0, 459.0, 462.0];
const OPT_STEP_H16_V2: [f64; 2] = [4_953.0, 4_953.0]; // 0950, 1111
/// `opt_step_h16` (F3d, the loop over the table) in os-553 (MEASURED, §28).
const OPT_STEP_H16_V1: f64 = 5_283.0;

/// Launches per step (MEASURED): the 13 copies leave the step.
const LAUNCHES_WITNESS: u32 = 432;
const LAUNCHES_OPT2: u32 = 419;
/// The 13 copies sent once before step 1 (MEASURED, us on the board; outside the 10 timed steps).
const STARTUP_COPIES: [f64; 2] = [12_674.0, 12_714.0];

/// The 10 losses and norms, x1e4 as printed (MEASURED); identical on all five rows.
const LOSS: [u32; 10] = [
    10_107, 15_824, 17_408, 15_396, 13_127, 17_564, 12_398, 9_854, 16_436, 19_418,
];
const NORM: [u32; 10] = [
    21_885, 25_985, 27_164, 25_815, 25_611, 28_846, 22_577, 21_894, 24_509, 28_721,
];

/// The f16 shadow written by `opt:pas` (CALCUL in §32): ~119 us for the 2 B per copied parameter.
const H16_WRITE_US: f64 = 119.0;

#[test]
fn t362_z8_same_numbers() {
    // Z8: the same losses and norms as the witness on all 10 steps (checked on the text of the five reports).
    assert_eq!(LOSS[0], 10_107);
    assert_eq!(LOSS[9], 19_418);
    assert_eq!(NORM[9], 28_721);
    assert_eq!(LOSS.len(), NORM.len());
}

#[test]
fn t362_z7_program() {
    // The same on both starts.
    assert_eq!(OPT_STEP_H16_V2[0], OPT_STEP_H16_V2[1]);
    let v2 = OPT_STEP_H16_V2[0];
    let opt = OPT_STEP.iter().sum::<f64>() / 3.0;
    // Z7 (program): <= `opt_step` + 0.18 ms and <= ~5 000 us -> CONFIRMED (by 15 us / 47 us).
    assert!(v2 <= opt + 180.0, "{v2} vs {}", opt + 180.0);
    assert!(v2 <= 5_000.0);
    // The vote removed 330 us of the F3d loop.
    assert_eq!(v2 - OPT_STEP_H16_V1, -330.0);
    // What `_v2` still costs over `opt_step`: 165 us = ~119 us for the f16 writes + ~46 us for the table / vote (DEDUS).
    let extra = v2 - opt;
    assert!((extra - 165.3).abs() < 0.5, "{extra}");
    assert!((extra - H16_WRITE_US - 46.3).abs() < 0.5);
    // The rule of §32 (abandon if > `opt_step` + 0.3 ms) does not apply.
    assert!(extra < 300.0);
}

#[test]
fn t362_z7_step() {
    // In the profile: `opt_step` + 13 copies -> `opt_step_h16_v2`, -0.29 ... -0.30 ms on every pair.
    for i in 0..3 {
        let d = OPT_STEP_H16_V2[0] - (OPT_STEP[i] + F16_COPY_13[i]);
        assert!((-296.0..=-293.0).contains(&d), "{d}");
    }
    // Medians, same start A: -0.358 ms (Z7 band -0.25 ... -0.35: just past it, on the good side).
    let d_a = OPT2_A - WITNESS_A;
    assert_eq!(d_a, -358.0);
    // Start B against the `-cap-r` rows of os-557 (other starts, so less sure): -0.50 ms.
    let cap_r = (CAP_R[0] + CAP_R[1]) / 2.0;
    let d_b = OPT2_R_B - cap_r;
    assert_eq!(d_b, -498.0);
    // The profile part (-0.30) is inside the band; the medians add 0.06 / 0.20 ms of start-to-start noise (DEDUS:
    // the other 50 programs moved by <= 50 us each between 1005 and 1111).
    assert_eq!(LAUNCHES_WITNESS - LAUNCHES_OPT2, 13);
    // The rule used for `xent_r` (§30): a step gain past 0.25 ms with the same numbers -> the default.
    assert!(d_a < -250.0 && d_b < -250.0);
    // The one-time copies before step 1 (~12.7 ms, measured once per start) are paid back after ~43 steps.
    let pay_back = STARTUP_COPIES[1] / 296.0;
    assert!((pay_back - 43.0).abs() < 1.0, "{pay_back}");
}
