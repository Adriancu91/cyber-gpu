//! T380 (CALCUL on the board's MEASURED numbers): os-576, the attention dS program in the 8-bit step, three rows in
//! one start: witness (`attn_back_tile0_tc_v4`), `--pas-atentie-v5` (C-173 A1: no zero stores right of the diagonal
//! tile), `--pas-atentie-v6` (C-173 A2: dP recomputed in pass 2, never stored). Cycles `ciclu-auto-20261204-0729 /
//! -0745 / -0801.txt`, lot 6 x 512, Kronos's real data, OS commit 8f0be6de (`--pas-q8 --pas-q8-v3 --pas-q8-v10
//! --pas-q8-cap`, without `-wq`). Nothing here runs on a board; the numbers are copied from the reports and judged
//! against A1-3 / A2-3 (`docs/C-173_ATENTIA_PROPRIE_PLAN.md` §4), written before the code. Note: `docs/C-157_OS576.md`.

/// `placa` per step, us, median over 10 steps (MEASURED): witness, v5, v6.
const STEP: [f64; 3] = [77_689.0, 77_380.0, 78_545.0];

/// The dS program (`inapoi:atentia-dS`, 12 launches; in the profile it keeps the name `attn_back_tile0_tc_v4`), us.
const DS: [f64; 3] = [6_363.0, 5_851.0, 6_987.0];

/// dQ / dK / dV (`attn_back_tile_tc16_v4`, untouched by A1 / A2), us.
const DQKV: [f64; 3] = [5_423.0, 5_469.0, 5_463.0];

/// Launches per step (all three rows).
const LAUNCHES: [u32; 3] = [828, 828, 828];

/// Losses / norms x1e4 (MEASURED): identical on all three rows (= os-571's witnesses).
const LOSS: [u32; 10] = [
    10_191, 15_879, 17_461, 15_478, 13_219, 17_576, 12_462, 9_952, 16_462, 19_514,
];
const NORM: [u32; 10] = [
    22_185, 26_196, 26_998, 26_540, 26_307, 28_514, 23_075, 22_374, 25_040, 29_290,
];
const ROWS_SAME: bool = true;

/// The plan's cost of the extra product in v6 (CALCUL, §8): +0.95 ... 1.9 ms per step.
const V6_PRODUCT_COST_US: (f64, f64) = (950.0, 1_900.0);

#[test]
fn t380a_same_numbers_on_all_rows() {
    const { assert!(ROWS_SAME) };
    assert_eq!(LOSS[0], 10_191);
    assert_eq!(NORM[9], 29_290);
    assert!(LAUNCHES.iter().all(|&l| l == 828));
}

#[test]
fn t380b_a1_confirmed() {
    // A1-3: dS 6.39 -> 5.5-6.1 ms; step -0.3 ... -0.9 ms.
    let ds = DS[1] - DS[0];
    assert_eq!(ds, -512.0);
    assert!((5_500.0..=6_100.0).contains(&DS[1]));
    let step = STEP[1] - STEP[0];
    assert_eq!(step, -309.0);
    assert!((-900.0..=-300.0).contains(&step));
    // The rest of the step moved by +0.2 ms (not v5's work: dQKV +46 us, forward +66 us); one witness only,
    // so the step gain sits on the rule's edge while the program gain (0.51 ms) is clear.
    let rest = step - ds;
    assert_eq!(rest, 203.0);
    assert!((DQKV[1] - DQKV[0]).abs() < 50.0);
    // Rule (§4): >= 0.3 ms with the same numbers -> default (program and step both >= 0.3 ms).
    assert!(-ds >= 300.0 && -step >= 300.0);
}

#[test]
fn t380c_a2_missed_on_the_bad_side() {
    // A2-3: dS (after A1) -0.3 ... -1.3 ms. Measured: +1.14 ms against v5, +0.62 ms against the witness.
    let vs_v5 = DS[2] - DS[1];
    assert_eq!(vs_v5, 1_136.0);
    assert_eq!(DS[2] - DS[0], 624.0);
    assert_eq!(STEP[2] - STEP[1], 1_165.0);
    // The extra product costs what the plan counted (0.95-1.9 ms); the bytes not moved saved ~0 (DEDUS: the dP tile
    // a block writes and reads back right after stays in L2).
    assert!((V6_PRODUCT_COST_US.0..=V6_PRODUCT_COST_US.1).contains(&vs_v5));
    // Rule (§4): under 0.1 ms -> dropped; and B is not done (it rests on the same bytes-for-product trade).
    assert!(-vs_v5 < 100.0);
    // dQ / dK / dV unchanged across the rows (within 50 us).
    assert!((DQKV[2] - DQKV[0]).abs() < 50.0);
}

#[test]
fn t380d_attention_after_a1() {
    // Attention backward after A1: dS + dQKV = 11.32 ms (was 11.79); the plan's sum band (11.5-14.1 for A1+A2+B on
    // the whole attention incl. forward) is no longer reachable through B.
    assert_eq!(DS[1] + DQKV[1], 11_320.0);
    assert_eq!(DS[0] + DQKV[0], 11_786.0);
    let sym = |us: f64| (6.0 * 512.0 / (us * 1e-6)).floor() as u32;
    assert_eq!(sym(STEP[1]), 39_700);
}
