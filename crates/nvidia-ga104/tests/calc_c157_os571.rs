//! T377 (CALCUL on the board's MEASURED numbers): os-571, the int8 copies of all 48 weight matrices in 3 launches
//! (`--pas-q8-wq`, C-173 1b). One start, alternated: cycles `ciclu-auto-20261204-0504 / -0520 / -0536.txt` = witness
//! `--pas-q8` / `--pas-q8 --pas-q8-wq` / witness. Lot 6 x 512, Kronos's real data. Nothing here runs on a board; the
//! numbers are copied from the reports and judged against B4-B5 (`docs/C-169_PAS_8BITI_PLAN.md` §51), written before
//! the code, and used to re-read L4 of the next row (`--pas-q8-wqa`, §56-§57). Note: `docs/C-157_OS571.md`.

/// `placa` per step, us, median over 10 steps (MEASURED).
const WITNESSES: [f64; 2] = [78_006.0, 77_980.0];
const WQ: f64 = 75_931.0;

/// Stage `q8` (the weight copies), us and launches (MEASURED): witness rows and the `-wq` row.
const STAGE_WITNESS: [f64; 2] = [3_577.0, 3_577.0];
const STAGE_WQ: f64 = 1_631.0;
const STAGE_LAUNCHES: [u32; 2] = [144, 3];

/// The three new programs on the `-wq` row, us (MEASURED, one launch each).
const WMAX: f64 = 624.0;
const WSCALE: f64 = 31.0;
const WQP: f64 = 973.0;

/// The old rounding programs, us / launches (MEASURED): witness 0504, witness 0536, `-wq` row.
const ROWS: [(f64, u32); 3] = [(6_233.0, 120), (6_219.0, 120), (4_906.0, 72)];
const COLMAX: [(f64, u32); 3] = [(5_444.0, 144), (5_439.0, 144), (4_294.0, 96)];
const COLS_T: [(f64, u32); 3] = [(6_525.0, 144), (6_526.0, 144), (5_393.0, 96)];

const LAUNCHES: [u32; 3] = [828, 687, 828];

/// Losses / norms x1e4 (MEASURED): the 10 steps, identical on all three rows (and equal to os-567 / os-568).
const LOSS: [u32; 10] = [
    10_191, 15_879, 17_461, 15_478, 13_219, 17_576, 12_462, 9_952, 16_462, 19_514,
];
const NORM: [u32; 10] = [
    22_185, 26_196, 26_998, 26_540, 26_307, 28_514, 23_075, 22_374, 25_040, 29_290,
];
const ROWS_SAME: bool = true;

/// Bytes per step of the 1b path (CALCUL, T367 / §51): ~863 MB, minimum 1.54 ms at the copy speed.
const WQ_BYTES_MB: f64 = 863.0;
const WQ_MIN_US: f64 = 1_540.0;

/// §57 (CALCUL): the activation roundings today, GB per step: the 48 dX / dW pairs and the forward X roundings;
/// with the pairs on 1b's programs (`-wqa`) the pairs drop to 4.66 GB.
const PAIRS_GB: f64 = 5.41;
const FWD_GB: f64 = 0.71;
const PAIRS_WQA_GB: f64 = 4.66;

fn witness() -> f64 {
    (WITNESSES[0] + WITNESSES[1]) / 2.0
}

fn sym_per_s(us: f64) -> f64 {
    6.0 * 512.0 / (us * 1e-6)
}

#[test]
fn t377a_b5_same_numbers() {
    const { assert!(ROWS_SAME) };
    assert_eq!(LOSS[0], 10_191);
    assert_eq!(NORM[9], 29_290);
    // 828 -> 687 launches, exactly as T368c predicted (144 -> 3 in the `q8` stage).
    assert_eq!(LAUNCHES[0] - LAUNCHES[1], 141);
    assert_eq!(STAGE_LAUNCHES[0] - STAGE_LAUNCHES[1], 141);
    assert_eq!(LAUNCHES[0], LAUNCHES[2]);
}

#[test]
fn t377b_b4_better_than_the_band() {
    // The stage: 3.58 ms -> 1.63 ms; B4 predicted 2.0-2.8 ms: MISSED on the good side (faster).
    assert_eq!(STAGE_WITNESS[0], STAGE_WITNESS[1]);
    const { assert!(STAGE_WQ < 2_000.0) };
    assert_eq!(STAGE_WQ - STAGE_WITNESS[0], -1_946.0);
    // The three programs are the whole stage (3 us of record gaps).
    assert_eq!(WMAX + WSCALE + WQP, 1_628.0);
    // The step: -2.06 ms against the witnesses' mean; B4 said -0.7 ... -1.6: MISSED on the good side.
    let d = WQ - witness();
    assert_eq!(d, -2_062.0);
    assert!(d < -1_600.0);
    // The rest of the step moved by -0.12 ms (0.16 %, noise); the two witnesses are 26 us apart.
    let rest = d - (STAGE_WQ - STAGE_WITNESS[0]);
    assert_eq!(rest, -116.0);
    assert!((rest / (witness() - STAGE_WITNESS[0])).abs() < 0.002);
    assert_eq!(WITNESSES[0] - WITNESSES[1], 26.0);
    // Rule (§51): >= 0.5 ms with B5 -> default under `--pas-q8`.
    assert!(-d >= 500.0);
    assert_eq!(sym_per_s(WQ).floor() as u32, 40_457);
}

#[test]
fn t377c_activation_roundings_untouched() {
    // What left the three old programs is exactly the 48 weight copies each (the stage), within 0.2 %.
    let w = |p: [(f64, u32); 3]| (p[0].0 + p[1].0) / 2.0 - p[2].0;
    let left = w(ROWS) + w(COLMAX) + w(COLS_T);
    assert!((left - STAGE_WITNESS[0]).abs() < 40.0, "{left}");
    for p in [ROWS, COLMAX, COLS_T] {
        assert_eq!(p[0].1 - p[2].1, 48);
    }
    // The activation roundings that stay: 14.59 ms for 264 launches.
    let act = ROWS[2].0 + COLMAX[2].0 + COLS_T[2].0;
    assert_eq!(act, 14_593.0);
    assert_eq!(ROWS[2].1 + COLMAX[2].1 + COLS_T[2].1, 264);
}

#[test]
fn t377d_efficiency_and_l4_reread() {
    // 1b moves ~863 MB in 1.628 ms = ~530 GB/s, 95 % of the copy-speed floor (1.54 ms).
    let gbps = WQ_BYTES_MB / (WMAX + WSCALE + WQP) * 1e3 / 1e3;
    assert!((0.52..0.54).contains(&gbps), "{gbps}");
    const { assert!(WQ_MIN_US / (WMAX + WSCALE + WQP) > 0.94) };
    // The activation roundings today: 6.12 GB in 14.59 ms = ~419 GB/s.
    let act_us = ROWS[2].0 + COLMAX[2].0 + COLS_T[2].0;
    let act_gbps = (PAIRS_GB + FWD_GB) / act_us * 1e3;
    assert!((0.41..0.43).contains(&act_gbps), "{act_gbps}");
    // Re-read of L4 (`-wqa`), DEDUS: today's pairs = 14.59 - forward share at today's speed.
    let fwd_us = FWD_GB / act_gbps * 1e3;
    let pairs_today = act_us - fwd_us;
    assert!((12_800.0..13_000.0).contains(&pairs_today), "{pairs_today}");
    // At 1b's measured speed the 4.66 GB would take ~8.8 ms -> ceiling ~-4.1 ms; at today's speed ~-1.8 ms.
    let at_1b = PAIRS_WQA_GB / gbps * 1e3;
    let at_today = PAIRS_WQA_GB / act_gbps * 1e3;
    assert!((8_700.0..8_900.0).contains(&at_1b), "{at_1b}");
    let ceiling = at_1b - pairs_today;
    let floor = at_today - pairs_today;
    assert!((-4_200.0..-4_000.0).contains(&ceiling), "{ceiling}");
    assert!((-1_900.0..-1_700.0).contains(&floor), "{floor}");
    // L4's band (-1.0 ... -3.5 ms, written before) stays; both ends of the re-read fall inside or below it.
    assert!(floor < -1_000.0 && ceiling < -3_500.0);
}
