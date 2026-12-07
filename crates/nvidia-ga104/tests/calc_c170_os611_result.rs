//! T435 (CALCUL on the board's MEASURED numbers, written AFTER the run): os-611 rows 1-2 on os-620 (7 Dec 2026),
//! the witness (`--pas-q8` with `-v10 -cap -wqa -cst -pmax`, 10:45) and `--pas-q8-adunare-2` (11:05), lot 6 x 512,
//! Kronos' real data. Nothing here runs on a board: the numbers are copied from
//! `Cyber-hub/rezultate/os-automat/2026-12-07/ciclu-auto-20261207-1045.txt` / `-1105.txt` (the per-step lines
//! "placa N us (4 trimiteri), pasul intreg M us"). Judges AD1-AD5 of T434 (`docs/C-170_G3_OS611.md` §4) and shows
//! that the host's "29 ms outside the board" is not a fixed cost per step.

/// Board time per step, us, steps 2..10 (MEASURED, from the step records). Step 1 also uploads; left out.
const BOARD_W: [u64; 9] = [
    73_095, 70_240, 70_289, 70_320, 70_254, 70_014, 69_976, 70_014, 69_919,
];
const BOARD_A: [u64; 9] = [
    139_840, 137_182, 137_238, 137_221, 137_173, 137_097, 137_116, 137_192, 137_193,
];
/// Whole step on the host clock, us, steps 2..10 (MEASURED; with two slots = from the previous step's results to
/// this one's).
const HOST_W: [u64; 9] = [
    34_492, 70_231, 70_219, 70_628, 69_874, 69_922, 69_943, 70_021, 67_170,
];
const HOST_A: [u64; 9] = [
    188_077, 106_585, 970_342, 85_735, 166_323, 108_115, 137_748, 478_460, 66_163,
];
/// Step 1 on the host clock, us (MEASURED): witness 501 774, accumulation 157 690 277 (157.7 s).
const HOST1_W: u64 = 501_774;
const HOST1_A: u64 = 157_690_277;
/// The medians the OS prints (MEASURED, all 10 steps).
const MED_BOARD_W: f64 = 70_254.0;
const MED_BOARD_A: f64 = 137_193.0;
const MED_HOST_A: f64 = 166_323.0;
/// Launches per step the OS counted on step 1 (MEASURED): chain A 488 + chain G 488 + vadd 1 + tail 6 = 983;
/// the witness 494.
const OS_COUNTS: [u32; 4] = [488, 488, 1, 6];
const LAUNCHES_W: u32 = 494;
/// Losses (x 1e4, as printed) of the 10 steps: the same on both rows (MEASURED).
const LOSS_W: [u32; 10] = [
    10_191, 15_879, 17_461, 15_478, 13_219, 17_576, 12_462, 9_952, 16_462, 19_514,
];
const LOSS_A: [u32; 10] = [
    10_191, 15_879, 17_461, 15_478, 13_219, 17_576, 12_462, 9_952, 16_462, 19_514,
];
/// Norms (x 1e4, as printed; the accumulation row prints res[0] / (S x 2)) (MEASURED).
const NORM_W: [u32; 10] = [
    22_185, 26_196, 26_998, 26_540, 26_307, 28_514, 23_075, 22_374, 25_040, 29_290,
];
const NORM_A: [u32; 10] = [
    22_185, 26_196, 26_998, 26_540, 26_307, 28_514, 23_075, 22_374, 25_040, 29_290,
];

#[test]
fn t435a_ad1_launches_missed_by_two() {
    // AD1 predicted 490 + 490 + 1 + 4 = 985. The OS has 983: the witness' 494 = 488 before the cut + 6 after it
    // (gnorm, gnorm, mm_train, opt_step + the 2 result copies of `--lot-prin-ram`, which come at the very end and
    // run once). The prediction put those 2 copies before the cut (in both chains): a counting error of the
    // prediction, not of the OS. AD1: RATAT by 2.
    let total: u32 = OS_COUNTS.iter().sum();
    assert_eq!(total, 983);
    assert_eq!(OS_COUNTS[0] + OS_COUNTS[3], LAUNCHES_W);
    assert_eq!(total, 2 * LAUNCHES_W - 5);
    assert_eq!(985 - total, 2);
}

#[test]
fn t435b_ad2_ad3_same_losses_and_norms() {
    // AD2 / AD3: every printed digit the same on all 10 steps -> CONFIRMATE.
    assert_eq!(LOSS_W, LOSS_A);
    assert_eq!(NORM_W, NORM_A);
}

#[test]
fn t435c_ad4_board_step_in_band() {
    // AD4: 2 x witness - 3.4 ms +- 0.7, judged on the witness of the same start (board medians).
    let d = 2.0 * MED_BOARD_W - MED_BOARD_A;
    assert!((3_300.0..3_330.0).contains(&d), "{d}");
    assert!((2_700.0..=4_100.0).contains(&d));
    assert!((136_400.0..=137_800.0).contains(&MED_BOARD_A));
    // Steps 2..10 all inside 137.0 ... 137.3 ms except step 2 (139.8, as the witness' step 2 at 73.1).
    let in_band = BOARD_A
        .iter()
        .skip(1)
        .all(|&b| (137_000..137_300).contains(&b));
    assert!(in_band);
}

#[test]
fn t435d_ad5_symbols_per_second_on_the_board() {
    // AD5 was derived from AD4 (board time): +2.3 ... +2.6 %. Board against board, same start: +2.42 % -> CONFIRMAT.
    let w = 3_072.0 / (MED_BOARD_W / 1e6);
    let a = 6_144.0 / (MED_BOARD_A / 1e6);
    let gain = a / w - 1.0;
    assert!((0.0240..0.0243).contains(&gain), "{gain}");
    assert!((0.023..=0.026).contains(&gain));
    // On the host medians (the centre's way, witness host 70 021): -15.8 %.
    let host = 6_144.0 / (MED_HOST_A / 1e6) / (3_072.0 / 0.070_021) - 1.0;
    assert!((-0.159..-0.157).contains(&host), "{host}");
}

#[test]
fn t435e_host_time_is_pauses_not_a_fixed_cost() {
    // If the 29 ms were a fixed cost per step, every host step would be ~board + 29 ms. Instead 4 of 9 steps are
    // SHORTER than the board time (impossible for real work: the board was already one step ahead, so after a pause
    // of the processor the next step is seen early), and two steps carry 0.97 s and 0.48 s.
    let shorter = HOST_A
        .iter()
        .zip(BOARD_A.iter())
        .filter(|(h, b)| h < b)
        .count();
    assert_eq!(shorter, 4);
    let over_400ms = HOST_A.iter().filter(|&&h| h > 400_000).count();
    assert_eq!(over_400ms, 2);
    // Steps 2..10 together: host 2.308 s for board 1.237 s -> 1.07 s of pauses in 9 steps (mean 256 ms per step,
    // 23 963 symbols/s really seen by the host, against 46 663 for the witness row over the same steps).
    let (ha, ba): (u64, u64) = (HOST_A.iter().sum(), BOARD_A.iter().sum());
    assert_eq!((ha, ba), (2_307_548, 1_237_252));
    assert_eq!(ha - ba, 1_070_296);
    let seen = 9.0 * 6_144.0 / (ha as f64 / 1e6);
    assert!((23_950.0..23_980.0).contains(&seen), "{seen}");
    // The witness row of the same start: steps 3..9 within 0.4 ms of the board (no pauses); its step 2 (34.5 ms)
    // is the catch-up after step 1, the same mechanism, once.
    for i in 1..8 {
        let d = HOST_W[i] as i64 - BOARD_W[i] as i64;
        assert!(d.abs() < 400, "{i}: {d}");
    }
    // Step 1: 157.7 s against 0.50 s. The whole row ran 1 108 s against 927 s (+181.8 s): almost all of it is step 1.
    assert_eq!(HOST1_A / 1_000_000, 157);
    const { assert!(HOST1_W < 600_000) };
    let row_extra_ms = 1_108_430 - 926_600;
    assert_eq!(row_extra_ms, 181_830);
}

#[test]
fn t435f_list_and_packing_is_hidden() {
    // The OS's "lista + impachetarea" median: 6 105 us (witness), 11 513 us (accumulation, two chains = 1.89 x).
    // With two slots it runs while the board works the step before (137 ms), so it cannot explain a pause by itself;
    // 11.5 ms is 8.4 % of the board step.
    let r = 11_513.0 / 6_105.0;
    assert!((1.88..1.90).contains(&r), "{r}");
    const { assert!(11_513.0 / MED_BOARD_A < 0.085) };
}
