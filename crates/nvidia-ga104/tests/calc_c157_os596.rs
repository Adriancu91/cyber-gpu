//! T411 (CALCUL on the board's MEASURED numbers): os-596, `--pas-q8-pmax2` (C-169 §81 step 2a, Q4-Q6): the 24
//! attention launches of step #513 on `attn_fwd_tc_pm` / `attn_back_tile_tc16_v4_pm` also write the column / row
//! maxima of X (out) and dY (qkv), so 24 more pair entries leave `q8_wmax`. Over `-wqa -cst -pmax` (and
//! `-v3 -v10 -cap -wq --pas-atentie-v5`, like the witness). Witness `-pmax` / `-pmax2` / witness `-pmax` in one start
//! (tests 1-3; cycles `ciclu-auto-20261205-1235 / -1251 / -1308`, journals 477 / 478 / 479 in
//! `Cyber-hub/rezultate/os-automat/2026-12-05/`).
//! Nothing here runs on a board; the numbers are copied from the reports and judged against Q4-Q6, written before
//! the code (`docs/C-169_PAS_8BITI_PLAN.md` §81). Note: `docs/C-157_OS596.md`.

/// Median step us (10 steps): witness 12:35, `-pmax2` 12:51, witness 13:08 (MEASURED).
const STEP: [f64; 3] = [70_507.0, 69_740.0, 70_327.0];
/// `q8_wmax`, us per step over 49 launches (1 weights launch + 48 pairs) (MEASURED).
const WMAX: [f64; 3] = [2_613.0, 1_781.0, 2_610.0];
/// The weights' `q8_wmax` launch (MEASURED earlier, T400b, used the same way in T409): 622 us.
const WMAX_WEIGHTS: f64 = 622.0;
/// `attn_fwd_tc` (witness) / `attn_fwd_tc_pm` (`-pmax2`), 12 launches; the profile keeps the old name (MEASURED).
const ATTN_FWD: [f64; 3] = [3_143.0, 3_140.0, 3_137.0];
/// `attn_back_tile_tc16_v4` (witness) / `_v4_pm` (`-pmax2`), 12 launches (MEASURED).
const ATTN_BACK: [f64; 3] = [5_477.0, 5_763.0, 5_451.0];
/// `q8_wscale` + `q8_wscale_g` (witness 25 + 24 launches; `-pmax2` 1 + 48) (MEASURED).
const WSCALE: [f64; 3] = [490.0 + 484.0, 31.0 + 952.0, 490.0 + 484.0];
/// The profile's "inapoi:qkv-dX" label, where the qkv pairs' `q8_wmax` entries live (MEASURED).
const QKV_DX: [f64; 3] = [3_916.0, 3_305.0, 3_913.0];
/// Losses of the 10 steps x 1e4 (MEASURED, identical on the three rows and = os-595).
const LOSSES: [[u32; 10]; 3] = [
    [
        10_191, 15_879, 17_461, 15_478, 13_219, 17_576, 12_462, 9_952, 16_462, 19_514,
    ],
    [
        10_191, 15_879, 17_461, 15_478, 13_219, 17_576, 12_462, 9_952, 16_462, 19_514,
    ],
    [
        10_191, 15_879, 17_461, 15_478, 13_219, 17_576, 12_462, 9_952, 16_462, 19_514,
    ],
];
/// Gradient norms of the 10 steps x 1e4 (MEASURED, identical on the three rows).
const NORMS: [[u32; 10]; 3] = [
    [
        22_185, 26_196, 26_998, 26_540, 26_307, 28_514, 23_075, 22_374, 25_040, 29_290,
    ],
    [
        22_185, 26_196, 26_998, 26_540, 26_307, 28_514, 23_075, 22_374, 25_040, 29_290,
    ],
    [
        22_185, 26_196, 26_998, 26_540, 26_307, 28_514, 23_075, 22_374, 25_040, 29_290,
    ],
];
/// Launches per step with the batch copies (MEASURED, all three rows).
const LAUNCHES: [u32; 3] = [494, 494, 494];

fn witness_mean(x: [f64; 3]) -> f64 {
    (x[0] + x[2]) / 2.0
}

#[test]
fn t411a_q4_programs() {
    // Q4 (first half): q8_wmax on the 48 pairs ~1 700-1 900 -> ~800-1 000 us predicted. The real start was 1 989.5
    // (as T409 had already said); after -pmax2: 1 159 -> MISSED by 159 us over the band.
    let pairs_before = witness_mean(WMAX) - WMAX_WEIGHTS;
    let pairs_after = WMAX[1] - WMAX_WEIGHTS;
    assert_eq!(pairs_before, 1_989.5);
    assert_eq!(pairs_after, 1_159.0);
    assert!(pairs_after > 1_000.0);
    // But the DROP (-830.5 us) sits inside the raw gain band of §81 (0.453 GB less read: -810 ... -910 us): the
    // moved bytes cost what was predicted; the miss is the starting point (the fixed part per launch stays).
    let drop = pairs_after - pairs_before;
    assert_eq!(drop, -830.5);
    assert!((-910.0..=-810.0).contains(&drop));
    // Per launch on the 48 pairs: 41.4 -> 24.1 us.
    assert!((41.0..42.0).contains(&(pairs_before / 48.0)));
    assert!((24.0..24.3).contains(&(pairs_after / 48.0)));
    // The witnesses repeat within 3 us; the label where the qkv pairs live moved by about the same amount.
    assert!((WMAX[0] - WMAX[2]).abs() <= 3.0);
    let qkv = QKV_DX[1] - witness_mean(QKV_DX);
    assert_eq!(qkv, -609.5);

    // Q4 (second half): attn_fwd_tc + attn_back_tile_tc16_v4 +70 ... +210 us predicted together.
    let fwd = ATTN_FWD[1] - witness_mean(ATTN_FWD);
    let back = ATTN_BACK[1] - witness_mean(ATTN_BACK);
    assert_eq!(fwd, 0.0);
    assert_eq!(back, 299.0);
    let attn = fwd + back;
    assert!(attn > 210.0); // MISSED (dearer), all of it in the backward program.
    // §81's rule: "if the attention grows by > 300 us, the epilogue is taken out" -> 299 is under it by 1 us.
    // Taken literally the epilogue stays; written down as a borderline, not hidden.
    assert!(attn <= 300.0);
    // Per backward launch: ~24.9 us for the three pass epilogues (+313 instructions on the listing, §82);
    // the forward epilogue costs nothing measurable (DEDUS: hidden behind the O stores, 2 blocks per SM).
    assert!((24.8..25.0).contains(&(back / 12.0)));
    // The witnesses' attention repeats within 26 us.
    assert!((ATTN_BACK[0] - ATTN_BACK[2]).abs() <= 26.0);

    // q8_wscale -> q8_wscale_g for 24 more pairs: +9 us (predicted +6).
    let ws = WSCALE[1] - witness_mean(WSCALE);
    assert_eq!(ws, 9.0);
}

#[test]
fn t411b_q5_q6_step() {
    // Q6: the same 10 losses and norms on all three rows (and = os-595), the same 494 launches -> CONFIRMED.
    assert_eq!(LOSSES[0], LOSSES[1]);
    assert_eq!(LOSSES[1], LOSSES[2]);
    assert_eq!(NORMS[0], NORMS[1]);
    assert_eq!(NORMS[1], NORMS[2]);
    assert_eq!(LOSSES[1][0], 10_191);
    assert_eq!(LOSSES[1][9], 19_514);
    assert_eq!(LAUNCHES, [494, 494, 494]);
    // Q5: the step -0.6 ... -0.85 ms against the -pmax witness of the same start. Measured: -677 us against the
    // mean of the two witnesses (their spread 180 us, the first one is the cold start) -> CONFIRMED.
    let d = STEP[1] - witness_mean(STEP);
    assert_eq!(d, -677.0);
    assert!((-850.0..=-600.0).contains(&d));
    let spread = STEP[0] - STEP[2];
    assert_eq!(spread, 180.0);
    assert!(-d > 3.5 * spread);
    // Against each witness alone: -767 and -587 -> the verdict below holds either way.
    assert_eq!(STEP[1] - STEP[0], -767.0);
    assert_eq!(STEP[1] - STEP[2], -587.0);
    // Rule written in §81 (same as §77): >= 0.8 ms with Q6 -> default; 0.3 ... 0.8 -> option; < 0.3 -> out.
    // §81 had also said beforehand "most likely option". -> OPTION (on every way of reading the witnesses).
    for gain in [-d, -(STEP[1] - STEP[0]), -(STEP[1] - STEP[2])] {
        assert!((300.0..800.0).contains(&gain));
    }
}

#[test]
fn t411c_where_the_step_went() {
    // The three moved programs net -522.5 us = 77 % of the step's -677; the rest (-154.5) is spread over programs
    // -pmax2 does not touch (mm_s8_v9n_nt_rs -25, q8_wq -32, ...): within the witnesses' own spread (180 us).
    let wmax = WMAX[1] - witness_mean(WMAX);
    let attn = (ATTN_FWD[1] - witness_mean(ATTN_FWD)) + (ATTN_BACK[1] - witness_mean(ATTN_BACK));
    let ws = WSCALE[1] - witness_mean(WSCALE);
    let net = wmax + attn + ws;
    assert_eq!(net, -522.5);
    let d = STEP[1] - witness_mean(STEP);
    let share = net / d;
    assert!((0.76..0.78).contains(&share));
    let rest = d - net;
    assert_eq!(rest, -154.5);
    assert!(rest.abs() < STEP[0] - STEP[2]);
    // DEDUS (not measured): taking only the forward epilogue would keep ~half the drop (-415) at ~0 cost, i.e.
    // ~-406 with wscale; the backward half still pays for itself (-415 + 299 = -116), so the full -pmax2 is the
    // better of the two. A cheaper backward epilogue is the only lever left on this piece (<= ~0.3 ms).
    let half = wmax / 2.0;
    assert_eq!(half, -415.25);
    assert!(half + 299.0 < 0.0);
}
