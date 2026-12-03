//! T371 (CALCUL on the board's MEASURED numbers): os-568, the 8-bit products with the epilogue reads started one tile
//! ahead (`--pas-q8-pf`, C-169 S7). One start: cycles `ciclu-auto-20261203-2054 / -2110.txt` = witness `--pas-q8` /
//! `--pas-q8-pf` (the third row, the witness again, is added when it reaches the hub). Lot 6 x 512, Kronos's real data;
//! both rows outside the 600 s max-clock window (the same condition). Nothing here runs on a board; the numbers are
//! copied from the reports and judged against G5-G7 (`docs/C-169_PAS_8BITI_PLAN.md` §48), written before the code.
//! Note: `docs/C-157_OS568.md`.

/// `placa` per step, us, median over 10 steps (MEASURED).
const WITNESS: f64 = 78_186.0;
const PF: f64 = 77_724.0;
/// The two witnesses of os-567, same evening (MEASURED, T370).
const OS567_WITNESSES: [f64; 2] = [78_127.0, 77_997.0];

/// The four 8-bit products, us (MEASURED): witness / pf; and G5's bands (written before).
const PRODUCTS: [(&str, f64, f64, f64, f64); 4] = [
    ("mm_s8_v9n_nt_rs_gelu", 3_596.0, 3_357.0, 2_400.0, 3_000.0),
    ("mm_s8_v9n_nt_rs_res", 3_055.0, 3_002.0, 2_100.0, 2_700.0),
    ("mm_s8_v9n_nt_rs", 11_914.0, 11_927.0, 10_700.0, 11_550.0),
    ("mm_s8_v9n_nt_rs_geluf", 3_813.0, 3_907.0, 3_600.0, 3_780.0),
];
/// Sum of the other 23 program lines, pf minus witness (MEASURED).
const OTHERS_DIFF: f64 = -190.0;
const LAUNCHES: [u32; 2] = [828, 828];

/// Losses / norms, x1e4 (MEASURED): identical on both rows and equal to os-567's.
const LOSS: [u32; 10] = [
    10_191, 15_879, 17_461, 15_478, 13_219, 17_576, 12_462, 9_952, 16_462, 19_514,
];
const ROWS_SAME: bool = true;

fn sym_per_s(us: f64) -> f64 {
    6.0 * 512.0 / (us * 1e-6)
}

#[test]
fn t371a_g7_same_numbers() {
    const { assert!(ROWS_SAME) };
    assert_eq!(LOSS[9], 19_514);
    assert_eq!(LAUNCHES[0], LAUNCHES[1]);
}

#[test]
fn t371b_g5_missed_every_band() {
    let mut programs = 0.0;
    for (name, w, pf, lo, hi) in PRODUCTS {
        // G5: no program landed inside its band; only `_gelu` and `_res` got faster at all.
        assert!(!(lo..=hi).contains(&pf), "{name}");
        programs += pf - w;
    }
    assert_eq!(programs, -185.0);
    assert_eq!(PRODUCTS[0].2 - PRODUCTS[0].1, -239.0);
    assert_eq!(PRODUCTS[1].2 - PRODUCTS[1].1, -53.0);
    assert_eq!(PRODUCTS[3].2 - PRODUCTS[3].1, 94.0);
    // `_gelu` + `_res` alone: -0.29 ms, still under the 0.3 ms line.
    assert_eq!(
        PRODUCTS[0].2 - PRODUCTS[0].1 + PRODUCTS[1].2 - PRODUCTS[1].1,
        -292.0
    );
}

#[test]
fn t371c_g6_missed_and_rule() {
    let d = PF - WITNESS;
    assert_eq!(d, -462.0);
    // G6 predicted -1.0 ... -3.0 ms: MISSED (too small).
    assert!(d > -1_000.0);
    // The median gap is the four programs (-0.185) plus the rest of the step (-0.19: board noise, ~0.3 %).
    assert_eq!(
        PRODUCTS.iter().map(|p| p.2 - p.1).sum::<f64>() + OTHERS_DIFF,
        -375.0
    );
    assert!((OTHERS_DIFF / (WITNESS - 22_378.0)).abs() < 0.004);
    // Today's witness is the slowest of the evening's three 8-bit witnesses (77.997 ... 78.186).
    assert!(OS567_WITNESSES.iter().all(|&w| w < WITNESS));
    // Rule (§48): >= 0.8 ms -> default; 0.3-0.8 -> option; under 0.3 -> not in. On the programs alone: under 0.3.
    let programs: f64 = PRODUCTS.iter().map(|p| p.2 - p.1).sum();
    assert!(-programs < 300.0);
    assert_eq!(sym_per_s(PF).floor() as u32, 39_524);
}
