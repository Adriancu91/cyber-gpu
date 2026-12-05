//! T408 (CALCUL on the board's MEASURED numbers): os-590, the persistent 8-bit product `mm_s8_v9n_nt_rs_pp`
//! (C-169 §70). Two board runs on the same Release:
//! (1) the D3 probe (`--mm-s8-desparte --mm-s8-d3`, R4): `Cyber-hub/rezultate/2026-12-05-workstation-os590-d3/`;
//! (2) the step, witness / `--pas-q8-pp` / witness alternated in one start (R5): cycles
//!     `ciclu-auto-20261205-0835 / -0851 / -0907.txt`, `Cyber-hub/rezultate/2026-12-05-workstation-os590-pp/`.
//! Nothing here runs on a board; the numbers are copied from the reports and judged against R4-R5, written before
//! the code (`docs/C-169_PAS_8BITI_PLAN.md` §70). Note: `docs/C-157_OS590.md`.

/// (name, tiles 128x64, D0, D3, predicted band lo..hi or None).
type Form = (&'static str, u32, f64, f64, Option<(f64, f64)>);

/// D3 probe, median us per form.
const FORMS: [Form; 8] = [
    ("inainte-qkv", 864, 172.6, 173.5, Some((-40.0, -15.0))),
    ("dx-qkv", 288, 125.9, 127.6, Some((-9.0, -4.0))),
    ("dx-out", 288, 60.0, 58.8, Some((-9.0, -4.0))),
    ("dx-fc", 288, 164.0, 162.7, Some((-9.0, -4.0))),
    ("dw-qkv", 216, 148.0, 140.0, Some((-9.0, -4.0))),
    ("dw-out", 72, 70.0, 68.2, Some((-2.0, 2.0))),
    ("dw-fc", 288, 164.1, 162.7, Some((-9.0, -4.0))),
    ("dw-proj", 288, 169.9, 163.6, Some((-9.0, -4.0))),
];
/// D3 probe totals x 12, us (MEASURED).
const D0_X12: f64 = 12_892.0;
const D3_X12: f64 = 12_685.0;

/// Step, us per step (median of 10, MEASURED): witness 1, `-pp`, witness 2.
const STEP: [f64; 3] = [71_802.0, 71_428.0, 71_613.0];
/// The 96 simple products in the step profile, us: witness 1 / `-pp` / witness 2 (MEASURED).
const PRODUCTS: [f64; 3] = [11_970.0, 11_817.0, 11_934.0];
/// Launches per step and loss at step 1 x1e4, identical on the three rows (MEASURED).
const LAUNCHES: [u32; 3] = [853, 853, 853];
const LOSS1: [u32; 3] = [10_190, 10_190, 10_190];

/// §69 (written before §70): wave changes inside the per-layer launches = 132 per step, each costing 12.5 us fixed
/// against 1.45 us of loop -> ceiling 1.46 ms.
const WAVE_CHANGES: f64 = 132.0;
const CEILING_US: f64 = 1_460.0;

fn witness_mean(x: [f64; 3]) -> f64 {
    (x[0] + x[2]) / 2.0
}

#[test]
fn t408a_r4_probe() {
    // R4 sum: predicted -0.4 ... -1.0 ms, measured -0.207 -> MISSED (too small), but not slower (risk (a), 2 blocks
    // per SM, would have made the 6-round form ~1.5x slower: refuted).
    let d = D3_X12 - D0_X12;
    assert_eq!(d, -207.0);
    assert!(d > -400.0 && d < 0.0);
    assert!(FORMS[0].3 / FORMS[0].2 < 1.01);
    // Per form: in band only dw-out (+-2), dw-qkv (1.5 waves) and dw-proj; the full 2-wave forms other than dw-proj
    // gained -1.3 ... +1.7, and the 6-round `inainte-qkv` +0.8.
    let in_band: Vec<&str> = FORMS
        .iter()
        .filter(|f| f.4.is_some_and(|(lo, hi)| (lo..=hi).contains(&(f.3 - f.2))))
        .map(|f| f.0)
        .collect();
    assert_eq!(in_band, ["dw-qkv", "dw-out", "dw-proj"]);
    // dw-proj and dw-fc: same tiles, same K; D0 had dw-proj 5.8 us slower, D3 makes them equal within 1 us ->
    // what D3 removed there is dw-proj's D0 outlier, not a wave start (DEDUS).
    let (fc, proj) = (FORMS[6], FORMS[7]);
    assert_eq!(fc.1, proj.1);
    assert!(proj.2 - fc.2 > 5.0);
    assert!((proj.3 - fc.3).abs() < 1.0);
    // The only clean wave-start gain is the half wave of dw-qkv: -8.0 us = one D2 (8.0-9.5 us per wave, §69).
    assert_eq!(FORMS[4].3 - FORMS[4].2, -8.0);
}

#[test]
fn t408b_r5_step() {
    // R5: same losses, same launches -> CONFIRMED.
    assert!(LOSS1.iter().all(|&l| l == LOSS1[0]));
    assert!(LAUNCHES.iter().all(|&l| l == 853));
    // Median step against the witnesses' mean: -0.28 ms (witness noise 0.19 ms); predicted -0.4 ... -1.0: MISSED.
    let d = STEP[1] - witness_mean(STEP);
    assert_eq!(d, -279.5);
    assert!(d > -400.0);
    assert_eq!(STEP[0] - STEP[2], 189.0);
    // The program itself: -135 us (-1.1 %); the rest of the gap (~-0.14 ms) is spread over every other line of the
    // row (q8_wq -34, attention -15 ... -25 ...) = the row ran slightly faster, not `-pp`.
    let p = PRODUCTS[1] - witness_mean(PRODUCTS);
    assert_eq!(p, -135.0);
    assert!((p / witness_mean(PRODUCTS)).abs() < 0.012);
    // The probe x12 promised -207; the step kept 65 % of it.
    assert!((p / (D3_X12 - D0_X12) - 0.652).abs() < 0.001);
}

#[test]
fn t408c_rule_and_ceiling() {
    let p = -(PRODUCTS[1] - witness_mean(PRODUCTS));
    // Rule (§70, written before): >= 0.3 ms -> default; 0.1-0.3 -> option; < 0.1 -> dropped. Both readings
    // (median step 0.28, program 0.135) land in "option".
    assert!((100.0..300.0).contains(&p));
    assert!((100.0..300.0).contains(&-(STEP[1] - witness_mean(STEP))));
    // ~1 us won per wave change, out of the ~11 us the ceiling counted: 9 % of 1.46 ms.
    let per_change = p / WAVE_CHANGES;
    assert!((per_change - 1.02).abs() < 0.01);
    assert!((p / CEILING_US - 0.092).abs() < 0.001);
    // Cut: `-pp` only on the two forms that gained (dw-qkv + dw-proj) would be at most (8.0 + 6.3) x 12 ~ 172 us
    // on the probe (the report says -6.2 for dw-proj, from the unrounded medians) -> still under 0.3 ms; not built.
    let selective = -((FORMS[4].3 - FORMS[4].2) + (FORMS[7].3 - FORMS[7].2)) * 12.0;
    assert!((selective - 171.6).abs() < 0.01);
    assert!(selective < 300.0);
}
