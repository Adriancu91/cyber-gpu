//! T383 (CALCUL): the study of `mm_s8_v9n_nt_rs` in the 8-bit step (`docs/C-169_PAS_8BITI_PLAN.md` §63), written before
//! any code or board probe. The 8 forms of one layer at lot 6 (t = 3 072), the 128 x 64 block, 3 blocks per SM on the
//! 48 SMs (144 places), the two-number model of §48 (Ts = 1.22 us per slice and wave, e = 16.4 us fixed per wave,
//! fitted on I3, not on the step), and the predictions M3-M5 of the split probe. The board number is MEASURED (os-576,
//! row 08:45); everything else is arithmetic.

const T: u64 = 3_072;
const SLOTS: u64 = 48 * 3;
const TS_US: f64 = 1.22;
const E_US: f64 = 16.4;
const MEASURED_US: f64 = 11_861.0;

/// (rows of C, columns of C, K) of the 96 plain launches, per layer.
const FORMS: [(u64, u64, u64); 8] = [
    (T, 2_304, 768), // forward qkv
    (T, 768, 2_304), // dX qkv
    (T, 768, 768),   // dX out
    (T, 768, 3_072), // dX fc
    (2_304, 768, T), // dW qkv
    (768, 768, T),   // dW out
    (3_072, 768, T), // dW fc
    (768, 3_072, T), // dW proj
];

fn blocks(f: &(u64, u64, u64)) -> u64 {
    (f.0 / 128) * (f.1 / 64)
}

fn waves(f: &(u64, u64, u64)) -> u64 {
    blocks(f).div_ceil(SLOTS)
}

fn model_us(f: &(u64, u64, u64), k: u64) -> f64 {
    waves(f) as f64 * (E_US + (k / 64) as f64 * TS_US)
}

#[test]
fn t383a_waves_and_slices() {
    let w: Vec<u64> = FORMS.iter().map(waves).collect();
    assert_eq!(w, [6, 2, 2, 2, 2, 1, 2, 2]);
    assert_eq!(w.iter().sum::<u64>(), 19);
    let ws: u64 = FORMS.iter().map(|f| waves(f) * f.2 / 64).sum();
    assert_eq!(ws, 600);
    // Only two forms leave places empty: dW qkv (216 blocks in 2 waves) and dW out (72 in 1).
    assert_eq!(blocks(&FORMS[4]), 216);
    assert_eq!(blocks(&FORMS[5]), 72);
}

#[test]
fn t383b_model_split() {
    let total: f64 = FORMS.iter().map(|f| model_us(f, f.2)).sum::<f64>() * 12.0;
    assert!((total - 12_523.2).abs() < 0.5);
    let fixed = 19.0 * E_US * 12.0;
    assert!((fixed - 3_739.2).abs() < 0.5);
    // Model vs board: +5.6 %.
    assert!(((total / MEASURED_US - 1.0) * 1000.0).round() == 56.0);
}

#[test]
fn t383c_throughput() {
    let ops: u64 = FORMS.iter().map(|f| 2 * f.0 * f.1 * f.2).sum::<u64>() * 12;
    assert_eq!(ops, 1_000_190_509_056);
    let tops = ops as f64 / (MEASURED_US * 1e-6) / 1e12;
    assert!((tops - 84.3).abs() < 0.1);
    let peak: f64 = 48.0 * 2_048.0 * 1.95e9 / 1e12;
    assert!((peak - 191.7).abs() < 0.1);
    assert_eq!((tops / peak * 100.0).round(), 44.0);
    // The loop alone: 3 blocks x 128 x 64 x 64 x 2 ops per SM in Ts.
    let loop_tops_sm = 3.0 * 128.0 * 64.0 * 64.0 * 2.0 / (TS_US * 1e-6) / 1e12;
    assert_eq!((loop_tops_sm / (peak / 48.0) * 100.0).round(), 65.0);
}

#[test]
fn t383d_writes_and_probe_predictions() {
    let bytes: u64 = FORMS.iter().map(|f| f.0 * f.1 * 4).sum::<u64>() * 12;
    assert_eq!(bytes, 1_019_215_872);
    let ms = bytes as f64 / 530e9 * 1e3;
    assert!((ms - 1.92).abs() < 0.01);
    // One full wave writes 144 blocks x 128 x 64 x 4 B = 4.7 MB -> 8.9 us at 530 GB/s (M5).
    let wave_us = (SLOTS * 128 * 64 * 4) as f64 / 530e9 * 1e6;
    assert!((wave_us - 8.9).abs() < 0.05);
    // M4: K = 64 -> one slice: ~17.6 us per wave, 4.0 ms for the 96 launches.
    let k64: f64 = FORMS.iter().map(|f| model_us(f, 64)).sum::<f64>() * 12.0;
    assert!((k64 - 4_017.4).abs() < 0.5);
    assert!((model_us(&FORMS[0], 64) - 105.72).abs() < 0.01);
    // A fourth block per SM does not fit: 4 x 30 720 B > 100 KiB.
    let (shared, sm_max) = (30_720_u64, 100 * 1_024_u64);
    assert_eq!(sm_max / shared, 3);
}
