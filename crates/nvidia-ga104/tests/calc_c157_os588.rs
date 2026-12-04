//! T398 (CALCUL on the board's MEASURED numbers): os-588, `--pas-q8-cst` (set a, three rows) and the first two rows of
//! `--pas-q8-csw` (set b: `-cst` / `-cst -csw`; the closing witness had not run when this was written). Cycles
//! `ciclu-auto-20261204-2234 / -2250 / -2306` (set a, journals 447-449) and `-2339 / -2355` (set b). Lot 6 x 512,
//! Kronos's real data. Nothing here runs on a board; the numbers are copied from the reports and judged against the
//! predictions written before the code (C4-C5 in `docs/C-173_1a2_*`, K5-K6 in `docs/C-169_PAS_8BITI_PLAN.md` §65).
//! Note: `docs/C-157_OS588.md`.

/// Set a, `placa` per step, us (MEASURED, centre's REZULTAT.md): witness / `-cst` / witness.
const A_WITNESS: [f64; 2] = [72_973.0, 72_861.0];
const A_CST: f64 = 71_528.0;
const A_LAUNCHES: [u32; 3] = [591, 494, 591];

/// Set b, `placa` per step, us, median over 10 steps (MEASURED): `-cst` (2339) / `-cst -csw` (2355).
const B_CST: f64 = 71_690.0;
const B_CSW: f64 = 71_643.0;
const B_LAUNCHES: [u32; 2] = [494, 446];

/// Profile rows (us, launches; MEASURED) of the programs `-csw` touches: 2339 then 2355.
const WMAX: [(f64, u32); 2] = [(4_243.0, 49), (622.0, 1)];
const WMAX_CS: [(f64, u32); 2] = [(0.0, 0), (5_953.0, 48)];
const WSCALE: [(f64, u32); 2] = [(953.0, 49), (31.0, 1)];
const WSCALE_H: [(f64, u32); 2] = [(0.0, 0), (1_018.0, 48)];
const COLSUM_PART: [(f64, u32); 2] = [(3_424.0, 73), (998.0, 25)];

/// Losses x1e4 (MEASURED), identical on every row of both sets.
const LOSS: [u32; 10] = [
    10_191, 15_879, 17_461, 15_478, 13_219, 17_576, 12_462, 9_952, 16_462, 19_514,
];

fn sym_per_s(us: f64) -> f64 {
    6.0 * 512.0 / (us * 1e-6)
}

fn touched(i: usize) -> f64 {
    [WMAX, WMAX_CS, WSCALE, WSCALE_H, COLSUM_PART]
        .iter()
        .map(|p| p[i].0)
        .sum()
}

#[test]
fn t398a_cst_gain() {
    let w = (A_WITNESS[0] + A_WITNESS[1]) / 2.0;
    let gain = A_CST - w;
    println!(
        "kt c398a: martori {w:.0} us, -cst {A_CST} us, castig {gain:.0} us, {:.0} simb/s",
        sym_per_s(A_CST)
    );
    assert!((gain + 1_389.0).abs() < 2.0);
    // the prediction band was -0.9 ... -1.3 ms: slightly better than the band
    assert!(gain < -1_300.0);
    // the rule (>= 0.8 ms, same numbers) -> default
    assert!(gain <= -800.0);
    assert_eq!(A_LAUNCHES[0] - A_LAUNCHES[1], 97);
    assert!(sym_per_s(A_CST) > 42_940.0 && sym_per_s(A_CST) < 42_960.0);
    assert_eq!((LOSS[0], LOSS[9]), (10_191, 19_514));
}

#[test]
fn t398b_csw_gain_missed() {
    let gain = B_CSW - B_CST;
    println!("kt c398b: -cst {B_CST} us, -csw {B_CSW} us, castig {gain:.0} us");
    // launches exactly as K4 counted (494 -> 446)
    assert_eq!(B_LAUNCHES[0] - B_LAUNCHES[1], 48);
    // K6 (-1.4 ... -2.3 ms) MISSED: the step moved by ~-0.05 ms, inside the spread between rows of one start
    assert!(gain > -100.0 && gain < 0.0);
    assert!(gain > -800.0, "below the default rule");
}

#[test]
fn t398c_where_the_csw_gain_went() {
    let before = touched(0);
    let after = touched(1);
    println!("kt c398c: programele atinse {before:.0} -> {after:.0} us");
    // the five programs -csw touches cost the same before and after (to a few us)
    assert!((after - before).abs() < 10.0);
    // colsum_part: 48 launches gone, ~50.5 us each
    let colsum_gone = COLSUM_PART[0].0 - COLSUM_PART[1].0;
    let per_colsum = colsum_gone / 48.0;
    // q8_wmax on the 48 pairs -> q8_wmax_cs: what the fused sum costs per launch
    let wmax_pairs = WMAX[0].0 - WMAX[1].0;
    let per_extra = (WMAX_CS[1].0 - wmax_pairs) / 48.0;
    println!(
        "kt c398c: colsum_part {per_colsum:.1} us pe lansare scos; suma in q8_wmax_cs +{per_extra:.1} us"
    );
    assert!((per_colsum - 50.5).abs() < 0.5);
    assert!((per_extra - 48.6).abs() < 0.5);
    // the fused sum costs ~96 % of the separate launch it replaced: the read was not what colsum_part paid for
    assert!(per_extra / per_colsum > 0.9);
    // q8_wscale_h is +2 us per launch over q8_wscale (the scale, not the sum)
    let wscale_pairs = WSCALE[0].0 - WSCALE[1].0;
    assert!((WSCALE_H[1].0 - wscale_pairs) / 48.0 < 3.0);
}
