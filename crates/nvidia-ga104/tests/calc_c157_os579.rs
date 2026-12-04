//! T389 (CALCUL on the board's MEASURED numbers): os-579, dY and X of the 48 dX / dW pairs on 1b's three programs
//! (`--pas-q8-wqa`, C-173 1a step 1). One start, alternated: cycles `ciclu-auto-20261204-1339 / -1355 / -1411.txt`
//! (journals `gpu-jurnal-437 / 438 / 439`) = witness `--pas-q8` (with `-wq` and `-atentie-v5` now default) / the same +
//! `--pas-q8-wqa` / witness. Lot 6 x 512, Kronos's real data. Nothing here runs on a board; the numbers are copied
//! from the reports and judged against L3-L5 (`docs/C-169_PAS_8BITI_PLAN.md` §56), written before the code. Note:
//! `docs/C-157_OS579.md`.

/// `placa` per step, us, median over 10 steps (MEASURED).
const WITNESSES: [f64; 2] = [75_409.0, 75_422.0];
const WQA: f64 = 72_792.0;
const LAUNCHES: [u32; 3] = [687, 591, 687];

/// Rounding programs, us / launches (MEASURED): witness 1339, witness 1411, `-wqa` row 1355. `q8_wscale` is below the
/// witnesses' printed list (26 programs); its one launch there is os-571's 31 us (MEASURED, same program, same table).
const ROWS: [(f64, u32); 3] = [(4_931.0, 72), (4_909.0, 72), (1_844.0, 24)];
const COLMAX: [(f64, u32); 3] = [(4_292.0, 96), (4_295.0, 96), (0.0, 0)];
const COLS_T: [(f64, u32); 3] = [(5_391.0, 96), (5_392.0, 96), (0.0, 0)];
const WMAX: [(f64, u32); 3] = [(624.0, 1), (624.0, 1), (4_239.0, 49)];
const WSCALE: [(f64, u32); 3] = [(31.0, 1), (31.0, 1), (952.0, 49)];
const WQP: [(f64, u32); 3] = [(973.0, 1), (979.0, 1), (6_528.0, 49)];

/// Losses x1e4 (MEASURED): the 10 steps, identical on all three rows (and = os-571 / os-576).
const LOSS: [u32; 10] = [
    10_191, 15_879, 17_461, 15_478, 13_219, 17_576, 12_462, 9_952, 16_462, 19_514,
];
const ROWS_SAME: bool = true;

/// §57 (CALCUL): the pairs read 4.66 GB per step on `-wqa` (5.41 before).
const PAIRS_WQA_GB: f64 = 4.66;

fn witness() -> f64 {
    (WITNESSES[0] + WITNESSES[1]) / 2.0
}

fn sym_per_s(us: f64) -> f64 {
    6.0 * 512.0 / (us * 1e-6)
}

fn rounding(i: usize) -> f64 {
    [ROWS, COLMAX, COLS_T, WMAX, WSCALE, WQP]
        .iter()
        .map(|p| p[i].0)
        .sum()
}

#[test]
fn t389a_l3_same_numbers_and_launches() {
    const { assert!(ROWS_SAME) };
    assert_eq!((LOSS[0], LOSS[9]), (10_191, 19_514));
    // 687 -> 591: 48 pairs x (7 -> 5) launches, exactly as §56 counted
    assert_eq!(LAUNCHES[0] - LAUNCHES[1], 96);
    assert_eq!(LAUNCHES[0], LAUNCHES[2]);
    // the profile prediction: colmax / cols_t gone, q8_rows 24, the three 1b programs 49 each
    assert_eq!((COLMAX[2].1, COLS_T[2].1, ROWS[2].1), (0, 0, 24));
    assert_eq!((WMAX[2].1, WSCALE[2].1, WQP[2].1), (49, 49, 49));
}

#[test]
fn t389b_l4_step_gain() {
    let gain = WQA - witness();
    println!(
        "kt c389b: martori {:.1} us, -wqa {WQA} us, castig {gain:.0} us; {:.0} simb/s",
        witness(),
        sym_per_s(WQA)
    );
    // L4 (written before, 40 % sure): -1.0 ... -3.5 ms -> CONFIRMED
    assert!((-3_500.0..=-1_000.0).contains(&gain));
    assert!((gain + 2_620.0).abs() < 10.0);
    // the witnesses agree to 13 us: the gain is 200 x their spread
    assert!((WITNESSES[0] - WITNESSES[1]).abs() <= 13.0);
    assert!(sym_per_s(WQA) > 42_200.0 && sym_per_s(WQA) < 42_210.0);
    // the rule (§56): >= 0.8 ms with the same numbers -> default under `-wq`
    assert!(gain <= -800.0);
}

#[test]
fn t389c_where_the_gain_is() {
    let before = (rounding(0) + rounding(1)) / 2.0;
    let after = rounding(2);
    let programs = after - before;
    let rest = (WQA - witness()) - programs;
    println!(
        "kt c389c: rotunjiri {before:.0} -> {after:.0} us ({programs:.0}); restul pasului {rest:.0} us"
    );
    // all of the step's gain is in the rounding programs; the rest is noise (< 0.1 % of the step)
    assert!((programs + 2_673.0).abs() < 5.0);
    assert!(rest.abs() < 75.0);
    // the pairs alone: the three 1b programs minus their weight launch, against what left
    let pairs = (WMAX[2].0 - 624.0) + (WSCALE[2].0 - 31.0) + (WQP[2].0 - 976.0);
    let left = (COLMAX[0].0 + COLMAX[1].0) / 2.0
        + (COLS_T[0].0 + COLS_T[1].0) / 2.0
        + (ROWS[0].0 + ROWS[1].0) / 2.0
        - ROWS[2].0;
    let gbs = PAIRS_WQA_GB / (pairs * 1e-6);
    println!("kt c389c: perechile {pairs:.0} us ({gbs:.0} GB/s) in locul a {left:.0} us");
    // between today's roundings (~419 GB/s, os-571) and 1b on the weights (~530 GB/s)
    assert!(gbs > 419.0 && gbs < 530.0);
}

#[test]
fn t389d_l5_wscale_per_launch() {
    // L5 (60 %): q8_wscale <= 15 us per launch -> MISSED: ~19.2 us on the 48 pair launches
    let per = (WSCALE[2].0 - WSCALE[0].0) / 48.0;
    println!("kt c389d: q8_wscale {per:.1} us pe lansarea unei perechi");
    assert!(per > 15.0 && per < 20.0);
    // its whole cost now: ~0.92 ms per step for 48 tiny launches (a lead, not a plan)
    assert!(WSCALE[2].0 - WSCALE[0].0 > 900.0);
}
