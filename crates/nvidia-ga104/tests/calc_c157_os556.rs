//! T354 (CALCUL on the board's MEASURED numbers): os-556, the OS release where the f16 head (`--pas-v10-cap`, `-x16`,
//! `-o16`) became the default under `--pas-v10` and `q8_cols_t` v2 the default under `--pas-q8`. Three rows, one start
//! (K2, 20:11, `ciclu-auto-20261202-2029 / -2044 / -2059.txt`, `gpu-jurnal-381/382/383`): (1) `--pas-v10` (head f16 by
//! default), (2) `--pas-q8` (`-v2` by default), (3) the old witness `--pas-v10 --pas-v10-fara-cap`. All lot 6 x 512,
//! Kronos's real data, all 10 steps outside the max-speed window (as in os-554). Nothing here runs on a board; the
//! numbers are copied from the journals and judged against what was written before the run
//! (`integration/cyber-universe/C-157_OS553_cap-f16.md` point 4; `docs/IMPLEMENTATION_STATUS.md`, session 340:
//! "q8 default with -v2, expect ~84 ms"). Note: `docs/C-157_OS556.md`.

/// `us pe pas placa (median, din inregistrari)` (MEASURED).
const DEFAULT_V10: f64 = 105_302.0; // 0x19b56
const DEFAULT_Q8: f64 = 84_147.0; // 0x148b3
const WITNESS_NO_HEAD: f64 = 108_451.0; // 0x1a7a3

/// Earlier rows with the same options given explicitly (MEASURED, os-553 / os-554).
const EXPLICIT_F16_ALL: [f64; 4] = [105_400.0, 105_220.0, 105_347.0, 104_803.0]; // os-553 o16, os-553 combined, os-554 x2
const EXPLICIT_Q8_V2: [f64; 2] = [84_318.0, 84_070.0]; // os-553 `--pas-q8 --pas-q8-v2`, two starts
const OLD_V10_WITNESSES: [f64; 3] = [108_210.0, 108_110.0, 108_240.0]; // os-553 x2, os-538

/// Losses x1e4 as printed (`pierderea la pasul 1` / `la ultimul pas`), MEASURED.
const LOSS_V10: [u32; 2] = [0x277a, 0x4bd9];
const LOSS_WITNESS: [u32; 2] = [0x277a, 0x4bd9];
const LOSS_Q8: [u32; 2] = [0x27ce, 0x4c39];
/// The same two losses of the f16 rows and of `--pas-q8` in os-553 / os-554 (as printed).
const LOSS_F16_BEFORE: [u32; 2] = [10_106, 19_417];
const LOSS_Q8_BEFORE: [u32; 2] = [10_190, 19_513];

/// Launch counters of row 1 (MEASURED): base plan, after F3d / F4d, the head on v10, the 13 weight copies.
const LAUNCHES_BASE: u32 = 0x1b1;
const LAUNCHES_AFTER_F4D: u32 = 0x1b0;
const HEAD_V10_TN: u32 = 1;
const HEAD_V10N_NN_T2: u32 = 1;
const F16_COPIES: u32 = 0xd;
const XENT_O16: u32 = 1;
const WITNESS_LAUNCHES: u32 = 0x1b0;
/// Command bytes per step (P6-307), MEASURED.
const BYTES_V10: u32 = 0x5140;
const BYTES_WITNESS: u32 = 0x5140;
const BYTES_Q8: u32 = 0x9b90;

fn sym_per_s(us: f64) -> f64 {
    6.0 * 512.0 / (us * 1e-6)
}

#[test]
fn t354_default_f16_head_in_the_band_written_before() {
    // Point 4 of the note: 105.2-105.8 ms per step.
    assert!((105_200.0..=105_800.0).contains(&DEFAULT_V10));
    // The same as the explicit rows: inside the spread of the four explicit runs (104.80 ... 105.40 ms).
    let (lo, hi) = EXPLICIT_F16_ALL
        .iter()
        .fold((f64::MAX, f64::MIN), |(a, b), &x| (a.min(x), b.max(x)));
    assert!(DEFAULT_V10 >= lo && DEFAULT_V10 <= hi);
    // 29 173 symbols/s as printed.
    assert_eq!(sym_per_s(DEFAULT_V10).floor() as u32, 29_173);
    // Against the witness of the same start: -3.15 ms (-2.9 %).
    let gain = (DEFAULT_V10 - WITNESS_NO_HEAD) / 1e3;
    assert!((-3_160.0..-3_140.0).contains(&(gain * 1e3)), "{gain}");
}

#[test]
fn t354_same_numbers_and_profile() {
    // The same losses as the witness of the same start and as all f16 rows of os-553 / os-554.
    assert_eq!(LOSS_V10, LOSS_WITNESS);
    assert_eq!(LOSS_V10, LOSS_F16_BEFORE);
    assert_eq!(LOSS_Q8, LOSS_Q8_BEFORE);
    // Our note wrote 1.0107 / 1.9418 (the S141 line, rounded); the board prints 10106 / 19417 (x1e4). The witness
    // comparison is what counts; the written figure was off by one unit in the 4th decimal.
    assert_eq!(LOSS_V10[0] + 1, 10_107);
    assert_eq!(LOSS_V10[1] + 1, 19_418);
    // Profile: the head on mm_tc_v10_tn + mm_tc_v10n_nn_t2, the error on xent_o16, 13 weight copies, 432 launches
    // per step after F4d (the base counter shows 433: the dlogits copy that F4d removes).
    assert_eq!(
        (HEAD_V10_TN, HEAD_V10N_NN_T2, XENT_O16, F16_COPIES),
        (1, 1, 1, 13)
    );
    assert_eq!(LAUNCHES_AFTER_F4D, 432);
    assert_eq!(LAUNCHES_BASE, LAUNCHES_AFTER_F4D + 1);
    assert_eq!(WITNESS_LAUNCHES, 432);
    // Same command bytes on both f16 rows; the 8-bit step = 39 824 B (as os-551).
    assert_eq!(BYTES_V10, BYTES_WITNESS);
    assert_eq!((BYTES_V10, BYTES_Q8), (20_800, 39_824));
}

#[test]
fn t354_q8_default_v2_and_witness_noise() {
    // "~84 ms" written in session 340; inside the spread of the explicit -v2 rows (84.07 ... 84.32).
    assert!((83_500.0..=84_500.0).contains(&DEFAULT_Q8));
    assert!((EXPLICIT_Q8_V2[1]..=EXPLICIT_Q8_V2[0]).contains(&DEFAULT_Q8));
    assert_eq!(sym_per_s(DEFAULT_Q8).floor() as u32, 36_507);
    // The witness is 0.21-0.34 ms slower than the older --pas-v10 witnesses: at most ~1.6 x the day-to-day
    // spread measured in os-545 (0.21 ms) -> noise, not a regression (DEDUS).
    for w in OLD_V10_WITNESSES {
        let d = (WITNESS_NO_HEAD - w) / 1e3;
        assert!((0.2..0.35).contains(&d), "{d}");
    }
}
