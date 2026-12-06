//! T434 (CALCUL on the board's MEASURED numbers, written BEFORE the run): os-611, `--pas-q8-adunare-2` (P6-366,
//! C-170 G3 b steps 2c + 2d). Each step = 2 micro-batches on the same batch in one submission: chain A (`g = acc`) up
//! to the optimizer + chain G up to the optimizer + one `vadd` (`adunare:final`) + the optimizer once on S·2.
//! Nothing here runs on a board. The witness numbers are the `-pmax` row of os-595 (09:46, `--pas-q8` as it is
//! today), copied from `Cyber-hub/rezultate/os-automat/2026-12-05/ciclu-auto-20261205-0946.txt`; the predictions
//! AD1-AD5 are judged when os-611 runs (`docs/C-170_G3_OS611.md`).

/// Witness step, median of 10 steps, us (MEASURED, os-595 09:46).
const STEP_W: f64 = 70_265.0;
/// Launches per step of the witness (MEASURED; with the batch copies).
const LAUNCHES_W: u32 = 494;
/// The "opt" stage of the witness profile: 4 launches = `gnorm` x 2 (731 us), the 1x1x1 descale on `mm_train`
/// (5 us), `opt_step` (4 787 us); the stage line says 5 524 (rounding) (MEASURED).
const OPT_STAGE: f64 = 5_524.0;
const OPT_LAUNCHES: u32 = 4;
const OPT_STEP: f64 = 4_787.0;
const GNORM: f64 = 731.0;
/// The "q8" (3), "f16" (1) and "lot" (7) stages: the weights' int8 / f16 copies and the batch copies (MEASURED) —
/// before the cut, so chain A redoes them on the same weights.
const SAME_WEIGHTS_WORK: f64 = 1_628.0 + 169.0 + 33.0;
/// #513 parameters (T414e).
const N_PARAMS: f64 = 98_032_128.0;

/// AD4's band for the step: 2·witness − 3.4 ms, ±0.7 ms (vadd band + witness noise x 2 + a longer submission).
fn ad4_band(witness_us: f64) -> (f64, f64) {
    (2.0 * witness_us - 4_100.0, 2.0 * witness_us - 2_700.0)
}

#[test]
fn t434a_ad1_launches() {
    // After the cut only gnorm, gnorm, mm_train (descale), opt_step (T417 / T419, SIMULARE) -> 4 launches.
    let before_cut = LAUNCHES_W - OPT_LAUNCHES;
    assert_eq!(before_cut, 490);
    // A[..490] + G[..490] + vadd + G[490..] = 985 = 2 x 494 - 3.
    let all = before_cut * 2 + 1 + OPT_LAUNCHES;
    assert_eq!(all, 985);
    assert_eq!(all, 2 * LAUNCHES_W - 3);
}

#[test]
fn t434b_ad4_step_time() {
    // The bandwidth the optimizer already reaches on this board: opt_step moves 28 B per parameter (w, g, m, v read;
    // w, m, v written) -> ~573 GB/s; gnorm reads g once over two launches -> ~536 GB/s (DEDUS from MEASURED us).
    let opt_gbs = 28.0 * N_PARAMS / OPT_STEP / 1e3;
    assert!((570.0..576.0).contains(&opt_gbs), "{opt_gbs}");
    let gnorm_gbs = 4.0 * N_PARAMS / GNORM / 1e3;
    assert!((530.0..540.0).contains(&gnorm_gbs), "{gnorm_gbs}");
    // vadd (acc + g -> g) moves 12 B per parameter = 1.176 GB -> 2.05 ... 2.35 ms at 575 ... 500 GB/s.
    let vadd_bytes = 12.0 * N_PARAMS;
    let vadd_lo = vadd_bytes / 575.0 / 1e3;
    let vadd_hi = vadd_bytes / 500.0 / 1e3;
    assert!((2_040.0..2_060.0).contains(&vadd_lo), "{vadd_lo}");
    assert!((2_340.0..2_360.0).contains(&vadd_hi), "{vadd_hi}");
    // Step = 2 x (witness - opt) + vadd + opt = 2 x witness - opt + vadd.
    let lo = 2.0 * STEP_W - OPT_STAGE + vadd_lo;
    let hi = 2.0 * STEP_W - OPT_STAGE + vadd_hi;
    assert!((137_050.0..137_070.0).contains(&lo), "{lo}");
    assert!((137_350.0..137_370.0).contains(&hi), "{hi}");
    // Against 2 x witness: -3.47 ... -3.17 ms; the band written in the note is -4.1 ... -2.7 ms.
    let (blo, bhi) = ad4_band(STEP_W);
    assert!(blo < lo && hi < bhi);
    assert_eq!(bhi - blo, 1_400.0);
    // On a witness of ~70.3 ms: 136.4 ... 137.8 ms, i.e. ~1.95 x the witness (the centre's "~2x").
    assert!((136_400.0..136_500.0).contains(&blo) && (137_800.0..137_900.0).contains(&bhi));
    let ratio = (lo + hi) / 2.0 / STEP_W;
    assert!((1.949..1.954).contains(&ratio), "{ratio}");
}

#[test]
fn t434c_ad5_tokens_per_second() {
    // Witness 6 x 512 = 3 072 symbols per step; accumulation 2 x 3 072 per optimizer step.
    let w = 3_072.0 / (STEP_W / 1e6);
    let mid = 2.0 * STEP_W - OPT_STAGE + 2_200.0;
    let a = 6_144.0 / (mid / 1e6);
    let gain = a / w - 1.0;
    assert!((43_700.0..43_730.0).contains(&w), "{w}");
    assert!((0.023..0.026).contains(&gain), "{gain}");
}

#[test]
fn t434d_what_to_cut_next() {
    // DEDUS, not a prediction: chain A redoes the weights' int8 / f16 copies and the batch copies on the same weights
    // (1.83 ms); the optimizer saved once is 5.52 ms, the vadd costs ~2.2 ms. Per micro-batch at N = 2: 68.7 ms
    // instead of 70.3; with chain A sharing chain G's weight copies: ~67.7 ms.
    let per_micro = (2.0 * STEP_W - OPT_STAGE + 2_200.0) / 2.0;
    assert!((68_600.0..68_700.0).contains(&per_micro), "{per_micro}");
    let shared = per_micro - SAME_WEIGHTS_WORK / 2.0;
    assert!((67_600.0..67_700.0).contains(&shared), "{shared}");
    // At large N each extra micro-batch costs (witness - opt) + vadd: the gain tends to -(opt - vadd) / witness.
    let limit = (OPT_STAGE - 2_200.0) / STEP_W;
    assert!((0.046..0.048).contains(&limit), "{limit}");
}
