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

/// Second start (session 384): witness `-pmax` 13:45 (test 1, after `gpu recupereaza`) and `-pmax2` 14:01 (test 2,
/// the in-chain reset) — cycles `ciclu-auto-20261205-1345 / -1401`, journals 481 / 482 (MEASURED).
const STEP2: [f64; 2] = [70_478.0, 69_781.0];
const WMAX2: [f64; 2] = [2_615.0, 1_783.0];
const ATTN_FWD2: [f64; 2] = [3_136.0, 3_129.0];
const ATTN_BACK2: [f64; 2] = [5_459.0, 5_787.0];
const WSCALE2: [f64; 2] = [490.0 + 483.0, 31.0 + 951.0];
const QKV_DX2: [f64; 2] = [3_914.0, 3_306.0];
/// Losses / norms x 1e4 of both new rows: the same as the three rows above (MEASURED).
const LOSSES2: [u32; 10] = [
    10_191, 15_879, 17_461, 15_478, 13_219, 17_576, 12_462, 9_952, 16_462, 19_514,
];
const NORMS2: [u32; 10] = [
    22_185, 26_196, 26_998, 26_540, 26_307, 28_514, 23_075, 22_374, 25_040, 29_290,
];

#[test]
fn t411d_second_start_and_pooled() {
    // Q6 again: the same bits on both new rows as on the first start; 494 launches (read in the report).
    assert_eq!(LOSSES2, LOSSES[1]);
    assert_eq!(NORMS2, NORMS[1]);

    // Q5 again: -697 us against the one witness of this start (predicted -0.6 ... -0.85) -> CONFIRMED.
    let d2 = STEP2[1] - STEP2[0];
    assert_eq!(d2, -697.0);
    assert!((-850.0..=-600.0).contains(&d2));
    // The witnesses of both starts agree within 180 us (the new one, 70 478, sits between the old two).
    const { assert!(STEP2[0] < STEP[0] && STEP2[0] > STEP[2]) };
    // Pooled: 3 witnesses vs 2 `-pmax2` rows -> -676.8 us. Still 0.3 ... 0.8 ms -> OPTION (rule §81), unchanged.
    let w = (STEP[0] + STEP[2] + STEP2[0]) / 3.0;
    let p = (STEP[1] + STEP2[1]) / 2.0;
    let pooled = p - w;
    assert!((-677.0..-676.5).contains(&pooled));
    assert!((300.0..800.0).contains(&-pooled));
    // The two -pmax2 rows repeat within 41 us.
    assert_eq!(STEP2[1] - STEP[1], 41.0);

    // Q4 (q8_wmax): the drop on this start -832 us, again inside the raw band -810 ... -910; pairs 1 993 -> 1 161.
    let before = WMAX2[0] - WMAX_WEIGHTS;
    let after = WMAX2[1] - WMAX_WEIGHTS;
    assert_eq!((before, after), (1_993.0, 1_161.0));
    assert!((-910.0..=-810.0).contains(&(after - before)));
    assert!(after > 1_000.0); // the absolute band stays MISSED, as on the first start
    assert_eq!(QKV_DX2[1] - QKV_DX2[0], -608.0);
    assert_eq!(WSCALE2[1] - WSCALE2[0], 9.0);

    // Q4 (attention): forward -7 (nothing, again), backward +328 on this start.
    let fwd2 = ATTN_FWD2[1] - ATTN_FWD2[0];
    let back2 = ATTN_BACK2[1] - ATTN_BACK2[0];
    assert_eq!((fwd2, back2), (-7.0, 328.0));
    // Pooled over the 3 witnesses and 2 `-pmax2` rows: forward -4.2, backward +312.7, together +308.5 us.
    let fwd_w = (ATTN_FWD[0] + ATTN_FWD[2] + ATTN_FWD2[0]) / 3.0;
    let fwd_p = (ATTN_FWD[1] + ATTN_FWD2[1]) / 2.0;
    let back_w = (ATTN_BACK[0] + ATTN_BACK[2] + ATTN_BACK2[0]) / 3.0;
    let back_p = (ATTN_BACK[1] + ATTN_BACK2[1]) / 2.0;
    let attn = (fwd_p - fwd_w) + (back_p - back_w);
    assert!((308.0..309.0).contains(&attn));
    // §81's written threshold (> 300 us -> the epilogue comes out) is now CROSSED on the pooled numbers, by ~8.5 us —
    // under the witnesses' own backward spread (26 us), so it is a borderline either way; said plainly, not hidden.
    assert!(attn > 300.0);
    assert!(attn - 300.0 < (ATTN_BACK[0] - ATTN_BACK[2]).abs());
    // DEDUS: taking the backward epilogue out keeps the forward half (~-416 us of the q8_wmax drop) and drops
    // ~+313 us of attention -> ~-416 + 9 instead of ~-831 + 313 + 9: the full -pmax2 still wins by ~100 us. Since
    // -pmax2 is only an option (not the default), nothing changes in the default step; the backward epilogue is
    // the one lever left on this piece (a cheaper one, <= ~0.3 ms), not proposed now.
    let wmax_drop = ((WMAX[1] + WMAX2[1]) / 2.0) - ((WMAX[0] + WMAX[2] + WMAX2[0]) / 3.0);
    assert!((-832.0..-830.0).contains(&wmax_drop));
    let full = wmax_drop + attn;
    let fwd_only = wmax_drop / 2.0 + (fwd_p - fwd_w);
    assert!(full < fwd_only);
    assert!(((fwd_only - full) - 100.0).abs() < 10.0);
    // Net of the three moved programs on this start: -502 us = 72 % of -697 (first start: 77 %).
    let net2 = (WMAX2[1] - WMAX2[0]) + fwd2 + back2 + (WSCALE2[1] - WSCALE2[0]);
    assert_eq!(net2, -502.0);
    assert!((0.71..0.73).contains(&(net2 / d2)));
}

/// Third row of the second start (session 385): witness `-pmax` 14:18 (test 3, the in-chain reset) — cycle
/// `ciclu-auto-20261205-1418`, journal 483 (MEASURED). It closes the second start as witness / `-pmax2` / witness,
/// like the first one.
const STEP3: f64 = 70_381.0;
const WMAX3: f64 = 2_612.0;
const ATTN_FWD3: f64 = 3_137.0;
const ATTN_BACK3: f64 = 5_481.0;
const WSCALE3: f64 = 492.0 + 485.0;
const QKV_DX3: f64 = 3_914.0;
/// Losses / norms x 1e4 of the 14:18 row: the same again (MEASURED).
const LOSSES3: [u32; 10] = [
    10_191, 15_879, 17_461, 15_478, 13_219, 17_576, 12_462, 9_952, 16_462, 19_514,
];
const NORMS3: [u32; 10] = [
    22_185, 26_196, 26_998, 26_540, 26_307, 28_514, 23_075, 22_374, 25_040, 29_290,
];

#[test]
fn t411e_third_row_six_rows() {
    // Q6: the same 10 losses and norms on the sixth row too.
    assert_eq!(LOSSES3, LOSSES[0]);
    assert_eq!(NORMS3, NORMS[0]);

    // Second start alone (2 witnesses vs 1 `-pmax2`): -648.5 us (the hub's REZULTAT says -0.65 ms) -> in Q5's band.
    let d2 = STEP2[1] - (STEP2[0] + STEP3) / 2.0;
    assert_eq!(d2, -648.5);
    assert!((-850.0..=-600.0).contains(&d2));
    // The four witnesses span 180 us (70 327 ... 70 507); the two `-pmax2` rows 41 us.
    let w = [STEP[0], STEP[2], STEP2[0], STEP3];
    let spread =
        w.iter().cloned().fold(f64::MIN, f64::max) - w.iter().cloned().fold(f64::MAX, f64::min);
    assert_eq!(spread, 180.0);

    // All six rows (4 witnesses, 2 `-pmax2`): -662.75 us. Rule §81 (>= 0.8 implicit; 0.3 ... 0.8 option) -> OPTION.
    let wm = w.iter().sum::<f64>() / 4.0;
    let pm = (STEP[1] + STEP2[1]) / 2.0;
    let pooled = pm - wm;
    assert_eq!(pooled, -662.75);
    assert!((300.0..800.0).contains(&-pooled));
    // Even the most favourable pairing (best -pmax2 row against the slowest witness) stays under 0.8 ms.
    const { assert!(STEP[0] - STEP[1] < 800.0) };

    // q8_wmax: 4 witnesses 2 612.5, 2 `-pmax2` 1 782 -> -830.5 us (the same as the first start alone).
    let wmax_w = (WMAX[0] + WMAX[2] + WMAX2[0] + WMAX3) / 4.0;
    let wmax_p = (WMAX[1] + WMAX2[1]) / 2.0;
    let wmax_drop = wmax_p - wmax_w;
    assert_eq!(wmax_drop, -830.5);
    assert_eq!(QKV_DX3, QKV_DX2[0]);
    assert_eq!(WSCALE3 - WSCALE[0], 3.0);

    // Attention, six rows: forward -3.75, backward +308, together +304.25 us. §81's 300 us threshold is crossed by
    // 4.25 us, against a 30 us spread of the four witnesses' backward program: a borderline, said plainly.
    let fwd_w = (ATTN_FWD[0] + ATTN_FWD[2] + ATTN_FWD2[0] + ATTN_FWD3) / 4.0;
    let fwd_p = (ATTN_FWD[1] + ATTN_FWD2[1]) / 2.0;
    let back_w = (ATTN_BACK[0] + ATTN_BACK[2] + ATTN_BACK2[0] + ATTN_BACK3) / 4.0;
    let back_p = (ATTN_BACK[1] + ATTN_BACK2[1]) / 2.0;
    assert_eq!((fwd_p - fwd_w, back_p - back_w), (-3.75, 308.0));
    let attn = (fwd_p - fwd_w) + (back_p - back_w);
    assert_eq!(attn, 304.25);
    assert!(attn > 300.0);
    let back_spread = ATTN_BACK3 - ATTN_BACK[2];
    assert_eq!(back_spread, 30.0);
    assert!(attn - 300.0 < back_spread);

    // DEDUS (as in T411d): the full -pmax2 still beats a forward-only variant, now by ~107 us.
    let full = wmax_drop + attn;
    let fwd_only = wmax_drop / 2.0 + (fwd_p - fwd_w);
    assert_eq!(full, -526.25);
    assert!(full < fwd_only);
    assert!(((fwd_only - full) - 107.25).abs() < 1e-9);
}
