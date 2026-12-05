//! T409 (CALCUL on the board's MEASURED numbers): os-595, `--pas-q8-pmax` (C-169 §77 / §80): the 24 producers of
//! the pairs' dY (Fc) and X (Proj) also write the partial maxima `q8_wmax` used to read, `q8_wmax` skips those
//! columns, the pairs' scales on `q8_wscale_g`. Step #513, batch 6 x 512, Kronos' real data, over `-wqa -cst`:
//! witness / `-pmax` / witness / `-pmax` alternated in one start (cycles `ciclu-auto-20261205-0930 / -0946 / -1002`
//! and the fourth row when it arrives, `Cyber-hub/rezultate/os-automat/2026-12-05/`).
//! Nothing here runs on a board; the numbers are copied from the reports and judged against P4-P6, written before
//! the code (`docs/C-169_PAS_8BITI_PLAN.md` §77). Note: `docs/C-157_OS595.md`.

/// Median step us (10 steps, "profilul pasului"): witness 09:30, `-pmax` 09:46, witness 10:02 (MEASURED).
const STEP: [f64; 3] = [71_699.0, 70_265.0, 71_556.0];
/// `q8_wmax`, us per step over 49 launches (MEASURED, same three rows).
const WMAX: [f64; 3] = [4_245.0, 2_611.0, 4_241.0];
/// The weights' `q8_wmax` launch (MEASURED earlier, T400b): 622 us; the rest are the 48 pairs.
const WMAX_WEIGHTS: f64 = 622.0;
/// Producers `mm_s8_v9n_nt_rs_gelu` + `_geluf` (witness) / `_gelu_pm` + `_geluf_pm` (`-pmax`), us (MEASURED).
const GELU: [f64; 3] = [3_611.0, 3_754.0, 3_603.0];
const GELUF: [f64; 3] = [3_807.0, 4_015.0, 3_800.0];
/// `q8_wscale` (witness, 49 launches) / `q8_wscale` 25 + `q8_wscale_g` 24 (`-pmax`), us (MEASURED).
const WSCALE: [f64; 3] = [952.0, 489.0 + 483.0, 951.0];
/// Launches per step (MEASURED, the same on every row).
const LAUNCHES: [u32; 3] = [494, 494, 494];
/// Losses of the 10 steps x 1e4 (MEASURED, identical on the three rows).
const LOSSES: [u32; 10] = [
    10_191, 15_879, 17_461, 15_478, 13_219, 17_576, 12_462, 9_952, 16_462, 19_514,
];
/// The sum of all program lines of the profile, us (MEASURED; = the step within the profile's rounding).
const PROFILE_SUM: [f64; 3] = [71_703.0, 70_328.0, 71_549.0];

fn witness_mean(x: [f64; 3]) -> f64 {
    (x[0] + x[2]) / 2.0
}

#[test]
fn t409a_p4_programs() {
    // q8_wmax on the pairs: 3 621 -> 1 989 us; predicted 1 700 ... 1 900 -> MISSED (89 us above the band):
    // -1 632 us = 45 % of the pairs' time for 50 % of their columns.
    let before = witness_mean(WMAX) - WMAX_WEIGHTS;
    let after = WMAX[1] - WMAX_WEIGHTS;
    assert_eq!(before, 3_621.0);
    assert_eq!(after, 1_989.0);
    assert!(after > 1_900.0 && after < 2_000.0);
    let saved = before - after;
    assert_eq!(saved, 1_632.0);
    let share = saved / before;
    assert!((0.44..0.46).contains(&share));
    // What is left is ~41 us per pair launch: the moved half no longer costs memory, the fixed part per launch
    // (wave start + the table search) stays. Per launch: 75.4 -> 41.4 us.
    let per = after / 48.0;
    assert!((41.0..42.0).contains(&per));
    // Producers: +147 (gelu) +211.5 (geluf) = +358.5 us; predicted +50 ... +250 -> MISSED (dearer), but under the
    // +400 written in §77 that would move the end into a separate program.
    let prod = (GELU[1] + GELUF[1]) - (witness_mean(GELU) + witness_mean(GELUF));
    assert_eq!(prod, 358.5);
    assert!(prod > 250.0 && prod < 400.0);
    // q8_wscale + q8_wscale_g against q8_wscale: +20.5 us (n/64 partials per row on the moved entries).
    let ws = WSCALE[1] - witness_mean(WSCALE);
    assert_eq!(ws, 20.5);
    // Net of the three: -1 632 + 358.5 + 20.5 = -1 253 us.
    let net = -saved + prod + ws;
    assert_eq!(net, -1_253.0);
}

#[test]
fn t409b_p5_p6_step() {
    // P6: same 10 losses on every row (identical to the witness of os-590, too) and the same launches -> CONFIRMED.
    assert!(LAUNCHES.iter().all(|&l| l == 494));
    assert_eq!(LOSSES[0], 10_191);
    // P5: -1.36 ms against the mean of the two witnesses (their spread 0.143 ms); predicted -1.3 ... -1.7 ->
    // CONFIRMED. The rule written in §77: >= 0.8 ms with P6 -> default under `--pas-q8-wqa`.
    let d = STEP[1] - witness_mean(STEP);
    assert_eq!(d, -1_362.5);
    assert!((-1_700.0..=-1_300.0).contains(&d));
    assert_eq!(STEP[0] - STEP[2], 143.0);
    assert!(d.abs() > 9.0 * (STEP[0] - STEP[2]));
    assert!(d <= -800.0);
    // The profile sums agree with the medians (within 70 us): the gain is in the profile, not in the gaps between
    // launches. Profile difference -1 298 us; the three programs above explain -1 253 of it (97 %).
    let pd = PROFILE_SUM[1] - witness_mean(PROFILE_SUM);
    assert_eq!(pd, -1_298.0);
    for i in 0..3 {
        assert!((PROFILE_SUM[i] - STEP[i]).abs() < 70.0);
    }
    let explained = 1_253.0 / -pd;
    assert!(explained > 0.95);
}

#[test]
fn t409c_what_it_says_for_pmax2() {
    // §81 Q4 (written before) starts from q8_wmax on the pairs ~1 700 ... 1 900 after step 1; the board says 1 989.
    // Q4-Q6 are NOT rewritten (they stay as written); this only records two yardsticks for reading os-596:
    // (1) if the other half of the columns saves what this half saved (1 632 us), q8_wmax on the pairs ends near
    //     1 989 - 1 632 = 357 us; each pair keeps one launch, so the fixed part per launch is the floor;
    // (2) the producers' end cost 358.5 / 24 = 14.9 us per moved matrix here; the same on the 24 attention launches
    //     would be ~+359 us, above Q4's +70 ... +210 (DEDUS, a risk for Q5, not a new prediction).
    let start = WMAX[1] - WMAX_WEIGHTS;
    let floor = start - 1_632.0;
    assert_eq!(floor, 357.0);
    let end_per_matrix = 358.5 / 24.0;
    assert!((14.0..15.0).contains(&end_per_matrix));
}

/// Rows 4 and 5 (`-pmax` again, 10:45 cold start and 11:03 after the in-place reset; cycles
/// `ciclu-auto-20261205-1045 / -1103`, journals 469 / 471), MEASURED: step median us, `q8_wmax`, producers, scales.
const STEP_MORE: [f64; 2] = [70_362.0, 70_226.0];
const WMAX_MORE: [f64; 2] = [2_612.0, 2_611.0];
const GELU_MORE: [f64; 2] = [3_760.0, 3_757.0];
const GELUF_MORE: [f64; 2] = [4_008.0, 4_013.0];
const WSCALE_MORE: [f64; 2] = [490.0 + 484.0, 489.0 + 483.0];

#[test]
fn t409d_rows_4_5_do_not_change_the_verdict() {
    // Three `-pmax` rows: 70 265 / 70 362 / 70 226 -> mean 70 284.3, spread 136 us (same size as the witnesses' 143).
    let rows = [STEP[1], STEP_MORE[0], STEP_MORE[1]];
    let mean = rows.iter().sum::<f64>() / 3.0;
    assert!((70_284.0..70_285.0).contains(&mean));
    let spread = rows.iter().cloned().fold(f64::MIN, f64::max)
        - rows.iter().cloned().fold(f64::MAX, f64::min);
    assert_eq!(spread, 136.0);
    // Against the two witnesses: -1.343 ms (row 3 alone said -1.3625); still inside P5 (-1.3 ... -1.7) and >= 0.8.
    let d = mean - witness_mean(STEP);
    assert!((-1_344.0..-1_343.0).contains(&d));
    assert!((-1_700.0..=-1_300.0).contains(&d));
    // The programs repeat within 1 us (q8_wmax) and 7 us (producers): P4 stays MISSED the same way.
    for i in 0..2 {
        assert!((WMAX_MORE[i] - WMAX[1]).abs() <= 1.0);
        assert!(((GELU_MORE[i] + GELUF_MORE[i]) - (GELU[1] + GELUF[1])).abs() <= 7.0);
        assert!((WSCALE_MORE[i] - WSCALE[1]).abs() <= 2.0);
    }
}
