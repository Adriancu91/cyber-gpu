//! T444 (CALCUL on MEASURED board lines, 7 Dec 16:26 / 16:34 / 16:41, os-620, one boot, synthetic batches MT19937
//! 0x164, `Cyber-hub/rezultate/os-automat/2026-12-07/ciclu-auto-20261207-1626 / 1634 / 1641.txt`): the repaired rows of
//! `C-173_LOT_lot-8-9.md` (variant A, no `--date-reale`) ran the whole step at batch 6, 8 and 9. Here: the verdicts of
//! the predictions L8 / L9 / L-M / L-N written BEFORE the rows (`docs/C-173_LOT_MARE_PLAN.md` §3, T439d), the fixed part
//! of the step fitted on the three measured medians, the rule written before (L9 above +5 % → batch 12 next) and the
//! batch-12 band of F7 (T440c) narrowed with the measured fixed part. Nothing here runs on (or simulates) the board.

const T: f64 = 512.0;
/// MEASURED: median whole step (µs, 10 steps) at batch 6 / 8 / 9, same boot.
const STEP: [(f64, f64); 3] = [(6.0, 70_469.0), (8.0, 90_058.0), (9.0, 100_138.0)];
/// MEASURED: symbols per second printed by the OS for the same three rows.
const TOK_PRINTED: [f64; 3] = [43_593.0, 45_481.0, 46_016.0];
/// MEASURED: arena the OS chose (MiB) and the free VRAM before it.
const ARENA: [f64; 3] = [4_690.0, 5_754.0, 6_286.0];
const VRAM_FREE: f64 = 7_474.0;
const RESERVE: f64 = 256.0;
/// MEASURED: losses at step 1 and step 10, and the count of non-numbers in the weights at the end (0 on all three).
const LOSS_FIRST_LAST: [(f64, f64); 3] = [(9.8716, 9.9402), (9.8709, 9.9327), (9.8731, 9.8949)];
/// Written BEFORE (T439d): the witness the bands were computed from, and the bands (step in µs).
const WITNESS_BEFORE: f64 = 43_727.0;
const L8_STEP: (f64, f64) = (88_900.0, 91_200.0);
const L9_STEP: (f64, f64) = (98_300.0, 101_700.0);
const L8_GAIN: (f64, f64) = (0.027, 0.053);
const L9_GAIN: (f64, f64) = (0.036, 0.072);
/// T439c: the fixed part of the step was predicted between 7.3 and 14.2 ms.
const FIXED_BAND: (f64, f64) = (7_322.0, 14_170.0);
const WINDOWS: f64 = 39_115.0;
/// T440a (CALCUL, before any F code): the attention today at batch 6 and F7's band, µs over the 12 layers.
const ATT6: f64 = 14_419.0;
const F7_6: (f64, f64) = (7_600.0, 12_200.0);

fn tok_s(b: f64, us: f64) -> f64 {
    b * T / (us / 1e6)
}

/// Least squares `step = fixed + per_seq * b` over the three measured rows.
fn fit() -> (f64, f64) {
    let n = STEP.len() as f64;
    let mx = STEP.iter().map(|p| p.0).sum::<f64>() / n;
    let my = STEP.iter().map(|p| p.1).sum::<f64>() / n;
    let sxx: f64 = STEP.iter().map(|p| (p.0 - mx).powi(2)).sum();
    let sxy: f64 = STEP.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
    let per = sxy / sxx;
    (my - per * mx, per)
}

#[test]
fn t444a_symbols_per_second_are_the_printed_ones() {
    for (i, &(b, us)) in STEP.iter().enumerate() {
        assert!((tok_s(b, us) - TOK_PRINTED[i]).abs() < 1.0, "{i}");
    }
    // Record: batch 9 = 117.6 % of Windows (`placa/record.json`).
    let r = TOK_PRINTED[2] / WINDOWS;
    assert!((1.175..1.177).contains(&r), "{r}");
}

#[test]
fn t444b_l8_l9_confirmed() {
    // Step time inside the band written before.
    assert!(STEP[1].1 > L8_STEP.0 && STEP[1].1 < L8_STEP.1);
    assert!(STEP[2].1 > L9_STEP.0 && STEP[2].1 < L9_STEP.1);
    // Gain against the same boot's witness (the fair one) and against the witness of the plan: inside both ways.
    for w in [TOK_PRINTED[0], WITNESS_BEFORE] {
        let g8 = TOK_PRINTED[1] / w - 1.0;
        let g9 = TOK_PRINTED[2] / w - 1.0;
        assert!(g8 > L8_GAIN.0 && g8 < L8_GAIN.1, "{g8}");
        assert!(g9 > L9_GAIN.0 && g9 < L9_GAIN.1, "{g9}");
    }
    let g8 = TOK_PRINTED[1] / TOK_PRINTED[0] - 1.0;
    let g9 = TOK_PRINTED[2] / TOK_PRINTED[0] - 1.0;
    assert!((0.043..0.044).contains(&g8), "{g8}");
    assert!((0.055..0.056).contains(&g9), "{g9}");
    // The witness moved by 0.31 % from the plan's (noise between boots).
    assert!((TOK_PRINTED[0] / WITNESS_BEFORE - 1.0).abs() < 0.004);
}

#[test]
fn t444c_fixed_part_fitted() {
    let (fixed, per) = fit();
    // 11.17 ms fixed (15.9 % of the batch-6 step), 9.88 ms per sequence; inside the band of T439c.
    assert!((11_100.0..11_250.0).contains(&fixed), "{fixed}");
    assert!((9_850.0..9_900.0).contains(&per), "{per}");
    assert!(fixed > FIXED_BAND.0 && fixed < FIXED_BAND.1);
    // The line explains the three rows within 0.15 % (the step grows straight with the batch).
    for &(b, us) in &STEP {
        assert!(((fixed + per * b) / us - 1.0).abs() < 0.0015, "{b}");
    }
}

#[test]
fn t444d_memory_and_numbers() {
    // L-M: batch 9 fits (arena + reserve under the free VRAM, with ~930 MiB left before the zones).
    let left9 = VRAM_FREE - ARENA[2] - RESERVE;
    assert!(left9 > 0.0);
    assert!((925.0..940.0).contains(&left9), "{left9}");
    // Per sequence 532 MiB, as T439a / T443a.
    let per = (ARENA[2] - ARENA[0]) / 3.0;
    assert!((531.0..533.0).contains(&per), "{per}");
    // L-N (synthetic batches here, so "~1.0 on real data" cannot be checked): finite losses, near ln 16384 = 9.704,
    // the first step's loss the same at all three batches within 0.003 (same weights, different sequences).
    for &(a, z) in &LOSS_FIRST_LAST {
        assert!(a.is_finite() && z.is_finite());
        assert!((9.70..10.1).contains(&a) && (9.70..10.1).contains(&z));
    }
    let spread = LOSS_FIRST_LAST.iter().map(|p| p.0).fold(f64::MIN, f64::max)
        - LOSS_FIRST_LAST.iter().map(|p| p.0).fold(f64::MAX, f64::min);
    assert!(spread < 0.003, "{spread}");
}

#[test]
fn t444e_batch_12_next_and_how() {
    // The rule written before: L9 above +5 % → batch 12 is worth doing next.
    let g9 = tok_s(STEP[2].0, STEP[2].1) / tok_s(STEP[0].0, STEP[0].1) - 1.0;
    assert!(g9 > 0.05, "{g9}");
    let (fixed, per) = fit();
    let w = TOK_PRINTED[0];
    // Today's path at batch 12 would be 129.7 ms but does not fit (T439b); "P rebuilt" adds 0.5 … 1 × the forward
    // attention at batch 12 (2.9 … 5.8 ms, plan §3) → 132.6 … 135.5 ms.
    let today12 = fixed + 12.0 * per;
    assert!((129_500.0..129_900.0).contains(&today12), "{today12}");
    let prebuilt = (today12 + 2_900.0, today12 + 5_800.0);
    // F7 (T440): every sequence saves (ATT6 − F7) / 6 → 116.2 … 125.2 ms, +12.6 … +21.4 % over today's batch 6
    // (125 … 135 % of Windows): narrower than T440c's +9.2 … +24.5 %, and better than "P rebuilt" at both ends.
    let f12 = (
        fixed + 12.0 * (per - (ATT6 - F7_6.0) / 6.0),
        fixed + 12.0 * (per - (ATT6 - F7_6.1) / 6.0),
    );
    assert!((116_000.0..116_400.0).contains(&f12.0), "{f12:?}");
    assert!((125_000.0..125_400.0).contains(&f12.1), "{f12:?}");
    assert!(f12.1 < prebuilt.0);
    let g = (tok_s(12.0, f12.1) / w - 1.0, tok_s(12.0, f12.0) / w - 1.0);
    assert!(
        (0.124..0.128).contains(&g.0) && (0.212..0.216).contains(&g.1),
        "{g:?}"
    );
    let win = (tok_s(12.0, f12.1) / WINDOWS, tok_s(12.0, f12.0) / WINDOWS);
    assert!(
        (1.25..1.26).contains(&win.0) && (1.35..1.36).contains(&win.1),
        "{win:?}"
    );
}
