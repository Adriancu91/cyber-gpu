//! T350 (CALCUL on the board's MEASURED numbers): os-553, the automatic cycles of 2 dec 2026 for the model head on
//! the f16 path — `ciclu-auto-20261202-1118.txt` (`--pas-v10`, witness), `-1133.txt` (`--pas-v10-cap`, C-168 F4c),
//! `-1148.txt` (`... --pas-v10-cap-x16`, F4d), `-1213.txt` / `-1244.txt` (`... -x16`, witnesses), `-1229.txt`
//! (`... --pas-v10-cap-o16`, F4e), `-1319.txt` / `-1348.txt` (`-o16` again, the fill-in run). All lot 6 x 512, Kronos's
//! real data. Nothing here runs on a board; the numbers are copied from the OS report and judged against the bands
//! written before the runs (N6-N7 in `docs/C-168_V10_F16_PROPUNERE.md` §20, X6-X7 in §24, E6-E7 in §26).
//! Note: `docs/C-157_OS553.md` §3.

/// Board median per step (us), 10 steps (MEASURED).
const V10: f64 = 108_212.0; // 11:18, --pas-v10
const CAP: f64 = 106_167.0; // 11:33, --pas-v10-cap
const X16: [f64; 3] = [105_952.0, 106_030.0, 105_977.0]; // 11:48, 12:13, 12:44
const O16: [f64; 3] = [105_396.0, 105_216.0, 105_604.0]; // 12:29, 13:19, 13:48

/// Per-program step profile (us per step, MEASURED).
const V9_TN_V10: f64 = 3_117.0; // cap-dW on mm_tc_v9_tn, witness
const V7_13_V10: f64 = 6_890.0; // mm_tc_v7, 13 launches (12 + cap-dX), witness
const V7_12: [f64; 6] = [2_834.0, 2_838.0, 2_841.0, 2_836.0, 2_841.0, 2_830.0]; // 12 launches, the head rows
const V10_TN: f64 = 2_130.0; // cap-dW on mm_tc_v10_tn (F4c row)
const V10N_NN: f64 = 2_514.0; // cap-dX on mm_tc_v10n_nn_t2 (F4c row)
const COPY_14: f64 = 1_112.0; // f16_copy, 14 launches (13 + dY) in the F4c row
const COPY_13: f64 = 462.0; // the 13 copies of the witness (F3b)
const XENT: f64 = 1_458.0;
const XENT_H16: [f64; 3] = [1_654.0, 1_662.0, 1_658.0];
const XENT_O16: [f64; 3] = [1_254.0, 1_255.0, 1_254.0];

/// Loss of steps 1 and 10 as printed, the same in all eight f16 rows (MEASURED) and the S141 verdict line.
const LOSS_1: f64 = 1.0107;
const LOSS_10: f64 = 1.9418;

/// lot 6 x 512 rows, V = 16 384 logits.
const N: f64 = 6.0 * 512.0 * 16_384.0;

fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / xs.len() as f64
}

fn sym_per_s(us: f64) -> f64 {
    6.0 * 512.0 / (us * 1e-6)
}

#[test]
fn t350_f4c_head_on_f16_against_n6() {
    // N6: net -1.5...+0.5 ms on the step -> -2.05 ms: missed, on the good side.
    let net_ms = (CAP - V10) / 1e3;
    assert!((-2.1..-2.0).contains(&net_ms), "{net_ms}");
    assert!(net_ms < -1.5, "N6 RATAT (in bine)");
    // Where it came from (profile): cap-dW v9_tn -> v10_tn, cap-dX v7 -> v10n_nn_t2, + the dY copy.
    let dw = V10_TN - V9_TN_V10;
    let dx_v7 = V7_13_V10 - mean(&V7_12); // cap-dX alone on v7: unknown before the run
    let dx = V10N_NN - dx_v7;
    let copy = COPY_14 - COPY_13;
    assert!((dw + 987.0).abs() < 1.0, "{dw}");
    assert!((dx_v7 - 4_053.0).abs() < 5.0, "{dx_v7}");
    assert!((dx + 1_539.0).abs() < 5.0, "{dx}");
    // The dY copy: 50.3 M numbers, read 4 B + write 2 B, inside the predicted 0.6-0.8 ms.
    assert!((600.0..800.0).contains(&copy), "{copy}");
    let copy_gbs = N * 6.0 / (copy * 1e-6) / 1e9;
    assert!((450.0..500.0).contains(&copy_gbs), "{copy_gbs}");
    // F4a K6 asked cap-dW v10 / v9 at 780-950 per mille: 683 -> better than written.
    let k6 = V10_TN / V9_TN_V10 * 1e3;
    assert!((680.0..690.0).contains(&k6), "{k6}");
    // The three pieces add up to the step drop within 0.2 ms (the rest: gaps between launches / noise).
    let parts_ms = (dw + dx + copy) / 1e3;
    assert!((parts_ms - net_ms).abs() < 0.2, "{parts_ms} vs {net_ms}");
    println!(
        "kt c350 CALCUL: F4c net {net_ms:.2} ms (N6 -1,5..+0,5: RATAT in bine); cap-dW {dw:.0} us ({k6:.0} la mie), cap-dX v7 {dx_v7:.0} -> {V10N_NN:.0} us, copia dY +{copy:.0} us"
    );
}

#[test]
fn t350_f4d_xent_h16_against_x6() {
    // X6: net -0.3...-0.5 ms against F4c. The step pair (11:33 -> 11:48): -0.22 ms -> missed (smaller).
    let pair_ms = (X16[0] - CAP) / 1e3;
    assert!((-0.25..-0.2).contains(&pair_ms), "{pair_ms}");
    // Against the mean of the three -x16 rows: -0.18 ms, also outside the band.
    let mean_ms = (mean(&X16) - CAP) / 1e3;
    assert!((-0.2..-0.15).contains(&mean_ms), "{mean_ms}");
    // The pieces: xent_h16 costs +0.2 ms over xent (inside the predicted +0.15...+0.3), the dY copy (-0.65 ms) is gone:
    // -0.45 ms by the profile = inside the band; the rest of the step moved by +0.2 ms (the noise between rows).
    let h16_extra = mean(&XENT_H16) - XENT;
    assert!((150.0..300.0).contains(&h16_extra), "{h16_extra}");
    let parts_ms = (h16_extra - (COPY_14 - COPY_13)) / 1e3;
    assert!((-0.5..-0.3).contains(&parts_ms), "{parts_ms}");
    // The note's rule (> -0.15 ms -> the copy stays) is not hit: xent_h16 stays.
    assert!(pair_ms < -0.15 && mean_ms < -0.15);
}

#[test]
fn t350_f4e_xent_o16_against_e6() {
    // E6: -0.3...-0.5 ms against F4d. The row (12:29) against its two witnesses (12:13, 12:44): -0.61 ms.
    let net_ms = (O16[0] - (X16[1] + X16[2]) / 2.0) / 1e3;
    assert!((-0.65..-0.55).contains(&net_ms), "{net_ms}");
    assert!(net_ms < -0.5, "E6 RATAT (in bine)");
    // The program alone: xent_h16 -> xent_o16 = -0.40 ms (inside the band); xent_o16 is even faster than plain xent.
    let prog = mean(&XENT_O16) - mean(&XENT_H16);
    assert!((-420.0..-390.0).contains(&prog), "{prog}");
    assert!(mean(&XENT_O16) < XENT);
    // Confirmed by the fill-in run: the three -o16 rows within 0.4 ms, all below every -x16 row.
    let (lo, hi) = O16
        .iter()
        .fold((f64::MAX, 0.0f64), |(a, b), &x| (a.min(x), b.max(x)));
    assert!(hi - lo < 400.0);
    assert!(X16.iter().all(|&x| x > hi));
}

#[test]
fn t350_whole_head_and_record() {
    // The whole head on f16 (F4c + F4d + F4e) against --pas-v10: -2.8 ms per step on the median of the -o16 rows.
    let mut o = O16;
    o.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = o[1];
    let gain_ms = (V10 - med) / 1e3;
    assert!((2.75..2.85).contains(&gain_ms), "{gain_ms}");
    // The record on the correct path: 29 197 symbols/s (13:19), median row 29 147.
    assert!((sym_per_s(O16[1]) - 29_197.0).abs() < 1.0);
    assert!((sym_per_s(med) - 29_147.0).abs() < 1.0);
    // Same numbers: step 1 and step 10 losses identical in all eight f16 rows (and S141 "ACELEASI NUMERE (mixt)").
    assert!(LOSS_1 < LOSS_10 && LOSS_1.is_finite());
    println!(
        "kt c350 CALCUL: capul pe f16 intreg -{gain_ms:.2} ms pe pas; record pe calea corecta {:.0} simb/s (mediana {:.0})",
        sym_per_s(O16[1]),
        sym_per_s(med)
    );
}

#[test]
fn t350_xent_reads_logits_three_times() {
    // DEDUS from the source (tools/nak/xent.comp): three passes over each row (max, sum, write), exp() recomputed.
    // With three reads of the f32 logits, the three programs land on the same bandwidth (~550 GB/s); with two
    // reads they would not agree. -> the next cut on the correct path (F4f, not yet planned): keep the row's 64 values
    // per thread in registers (V / 256 = 64), one read instead of three, the same arithmetic in the same order
    // (same bits): ~-0.7 ms per step at the same pace (DEDUS).
    let logits = N * 4.0;
    let gbs = |bytes: f64, us: f64| bytes / (us * 1e-6) / 1e9;
    let three = [
        gbs(3.0 * logits + N * 4.0, XENT),
        gbs(3.0 * logits + N * 6.0, mean(&XENT_H16)),
        gbs(3.0 * logits + N * 2.0, mean(&XENT_O16)),
    ];
    let two = [
        gbs(2.0 * logits + N * 4.0, XENT),
        gbs(2.0 * logits + N * 6.0, mean(&XENT_H16)),
        gbs(2.0 * logits + N * 2.0, mean(&XENT_O16)),
    ];
    let spread = |xs: [f64; 3]| {
        let (lo, hi) = xs
            .iter()
            .fold((f64::MAX, 0.0f64), |(a, b), &x| (a.min(x), b.max(x)));
        hi / lo - 1.0
    };
    assert!(spread(three) < 0.04, "{three:?}");
    assert!(spread(two) > spread(three), "{two:?}");
    assert!(
        three.iter().all(|g| (530.0..580.0).contains(g)),
        "{three:?}"
    );
    let one_read_us = (logits + N * 2.0) / (mean(&three) * 1e9) * 1e6;
    let cut_ms = (mean(&XENT_O16) - one_read_us) / 1e3;
    assert!((0.65..0.8).contains(&cut_ms), "{cut_ms}");
    println!(
        "kt c350 DEDUS: xent la {:.0}/{:.0}/{:.0} GB/s cu 3 citiri; o citire ar lua ~{one_read_us:.0} us (-{cut_ms:.2} ms)",
        three[0], three[1], three[2]
    );
}
