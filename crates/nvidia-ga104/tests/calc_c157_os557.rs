//! T361 (CALCUL on the board's MEASURED numbers): os-557, `xent_r` in the v10 step (`--pas-v10-cap-r`, C-168 v10 F4f).
//! Four rows, two starts (`ciclu-auto-20261203-0845 / -0900` in one start, `-0934 / -1005` in the next; OS `63948a3`;
//! lot 6 x 512, Kronos's real data): witness `--pas-v10` (head on f16 = `-cap -x16 -o16`, the defaults), the same with
//! `--pas-v10-cap-r`, witness, `--pas-v10-cap-r`. Nothing here runs on a board; the numbers are copied from the
//! reports and judged against R5 / R6 written before the code (`docs/C-168_V10_F16_PROPUNERE.md` §30).
//! Note: `docs/C-157_OS557.md`.

/// `placa` per step, us, median over 10 steps (MEASURED). Witness rows / `-cap-r` rows, in run order.
const WITNESS: [f64; 2] = [105_510.0, 105_711.0];
const CAP_R: [f64; 2] = [105_224.0, 105_158.0];

/// The `eroarea` launch (1 per step), us, median (MEASURED): `xent_o16` on the witnesses, `xent_r` on the others.
const XENT_O16: [f64; 2] = [1_254.0, 1_256.0];
const XENT_R: [f64; 2] = [887.0, 887.0];

/// The other programs of the profile, summed over both rows of a kind (us; MEASURED): the largest movement outside
/// `eroarea` between the `-cap-r` rows and the witnesses is 30 us (`mm_tc_v10n_nn_t2`).
const MAX_OTHER_PROGRAM_DELTA: f64 = 30.0;
/// Stage `inapoi` (us): witnesses / `-cap-r` (MEASURED).
const BACK: [[f64; 2]; 2] = [[69_429.0, 69_610.0], [69_491.0, 69_495.0]];
const LAUNCHES: u32 = 432;

/// The 10 losses and norms, x1e4 as printed (MEASURED); identical on all four rows.
const LOSS: [u32; 10] = [
    10_107, 15_824, 17_408, 15_396, 13_127, 17_564, 12_398, 9_854, 16_436, 19_418,
];
const NORM: [u32; 10] = [
    21_885, 25_985, 27_164, 25_815, 25_611, 28_846, 22_577, 21_894, 24_509, 28_721,
];

/// Lot 6 x 512 rows of 16 384 f32 logits; `eroarea` writes the f16 copy of dY.
const ROWS: f64 = 6.0 * 512.0;
const V: f64 = 16_384.0;

fn mean(x: [f64; 2]) -> f64 {
    (x[0] + x[1]) / 2.0
}

#[test]
fn t361_r6_same_numbers() {
    // R6: the same losses and norms as the witness on all 10 steps (the four reports print the same 20 numbers).
    assert_eq!(LOSS[0], 10_107);
    assert_eq!(LOSS[9], 19_418);
    assert_eq!(NORM[0], 21_885);
    // (the equality across the four rows is checked on the text of the reports; here the printed values are kept)
    assert_eq!(LOSS.len(), NORM.len());
}

#[test]
fn t361_r5_time() {
    // The program: 1 255 -> 887 us (x0.707), the same on both starts.
    assert_eq!(XENT_R[0], XENT_R[1]);
    let d_prog = mean(XENT_R) - mean(XENT_O16);
    assert_eq!(d_prog, -368.0);
    // R5 (program part): 0.50-0.80 ms predicted; 0.887 measured -> above the band (MISSED, slower).
    const { assert!(XENT_R[0] > 800.0) };
    // R5 (step): -0.45 ... -0.75 ms predicted. Means of the medians: -0.42 ms; pairs in the same start: -0.29 / -0.55.
    let d_step = mean(CAP_R) - mean(WITNESS);
    assert_eq!(d_step, -419.5);
    assert!(d_step > -450.0, "inside the band would be <= -450");
    assert_eq!(CAP_R[0] - WITNESS[0], -286.0);
    assert_eq!(CAP_R[1] - WITNESS[1], -553.0);
    // Nothing else moved: `inapoi` within 0.1 %, every other program within 30 us, the same 432 launches.
    assert!((mean(BACK[1]) / mean(BACK[0]) - 1.0).abs() < 0.001);
    const { assert!(MAX_OTHER_PROGRAM_DELTA < 50.0) };
    assert_eq!(LAUNCHES, 432);
    // The rule written before (§30): a step gain past 0.25 ms -> `xent_r` becomes the default with the f16 head.
    assert!(d_step < -250.0 && d_prog < -250.0);
}

#[test]
fn t361_why_slower_than_predicted() {
    // Bytes per launch (CALCUL): one f32 read of the logits (201 MB) + the f16 dY write (101 MB); `xent_o16` read the
    // logits three times.
    let read = ROWS * V * 4.0;
    let write = ROWS * V * 2.0;
    let gbps = |bytes: f64, us: f64| bytes / (us * 1e-6) / 1e9;
    let o16 = gbps(3.0 * read + write, mean(XENT_O16));
    let r = gbps(read + write, mean(XENT_R));
    assert!((o16 - 561.0).abs() < 2.0, "{o16:.1}");
    assert!((r - 340.0).abs() < 2.0, "{r:.1}");
    // At `xent_o16`'s bandwidth the one-read program would take ~0.54 ms (inside R5's band): the band assumed the same
    // GB/s. DEDUS: 199 registers -> one block of 256 threads per SM; the reads of a row are not overlapped with the
    // compute / write of another block, so the memory runs at 61 % of what three reads got.
    let at_o16 = (read + write) / (o16 * 1e9) * 1e6;
    assert!((at_o16 - 539.0).abs() < 2.0, "{at_o16:.1}");
    assert!((r / o16 - 0.606).abs() < 0.005);
    // Waves: 3 072 rows / 48 SMs = 64 rows one after another on every SM, ~13.9 us each.
    let waves = ROWS / 48.0;
    assert_eq!(waves, 64.0);
    assert!((mean(XENT_R) / waves - 13.86).abs() < 0.01);
}
