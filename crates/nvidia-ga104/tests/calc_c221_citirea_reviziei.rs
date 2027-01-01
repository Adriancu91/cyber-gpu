//! T569 (C-221 D, the motor review's reading `echipa-25/e25-revizie-motor/C221D-CITIRE.md`, session 86, handed to us
//! as §3 and §6; our answer: `docs/C-221_CITIREA_REVIZIEI.md`). CALCUL only: host arithmetic on numbers MEASURED on the
//! board by the OS (the 51 checkpoint rows of nights 1 and 2, as the review averaged them) and on the table of Adrian's
//! study (`idei/2027-01-01-adrian-drumul-ram-placa/STUDIU.md` §6, CPU toy model). Nothing here runs on (or simulates)
//! the board. The asserts check (a) how our DEDUCED 0.11 s for the checkpoint copy compares with the MEASURED ~0.87 s
//! and that our conclusion still holds, and (b) that the paired PB-1 rule we write now (before any PB-1 number exists)
//! fails every seed of the study's known-bad arm and passes every seed of its good arms.

/// MEASURED: checkpoint size 1 447 MiB; link VRAM -> RAM 13.5 GB/s (session 207).
const PUNCT_B: f64 = 1_447.0 * 1_048_576.0;
const DOWN_BPS: f64 = 13.5e9;
/// MEASURED (motor review §3, 51 rows): "copia VRAM -> RAM" 852..927 ms, mean ~870 ms; the whole checkpoint ~54.4 s
/// (data ~36 100 ms + re-read ~18 200 ms + ~90 ms).
const COPY_MIN_MS: f64 = 852.0;
const COPY_MAX_MS: f64 = 927.0;
const COPY_MEAN_MS: f64 = 870.0;
const PUNCT_TOTAL_MS: f64 = 870.0 + 36_100.0 + 18_200.0 + 90.0;

/// T569-1: the link alone (our DEDUCED 0.11 s) is at most ~13 % of the MEASURED copy row, and the copy row is
/// ~1.6 % of the checkpoint: the link does not hold the checkpoint back either way (our conclusion stands).
#[test]
fn t569_1_copy_row_vs_link() {
    let link_ms = PUNCT_B / DOWN_BPS * 1e3;
    assert!((112.0..113.0).contains(&link_ms), "link {link_ms}");
    let ratio = COPY_MEAN_MS / link_ms;
    assert!((7.6..7.8).contains(&ratio), "ratio {ratio}");
    // Effective rate of the measured row: 1.74 GB/s, ~12.9 % of the link.
    let eff = PUNCT_B / (COPY_MEAN_MS / 1e3);
    assert!((1.74e9..1.75e9).contains(&eff), "eff {eff}");
    assert!((0.128..0.130).contains(&(eff / DOWN_BPS)));
    // Range of the 51 rows: 8.2 %..7.5 times the link bound, never below it.
    assert!(COPY_MIN_MS / link_ms > 7.5 && COPY_MAX_MS / link_ms < 8.3);
    // Share of the checkpoint: 1.6 % (the review's number), the link part 0.2 %.
    let share = COPY_MEAN_MS / PUNCT_TOTAL_MS;
    assert!((0.0155..0.0165).contains(&share), "share {share}");
    assert!(link_ms / PUNCT_TOTAL_MS < 0.0021);
}

/// T569-2: PR-2 (written in session 567, "<= 3 s out of the clock per checkpoint") is not changed; the measured copy
/// (<= 0.927 s) fits inside it and leaves >= 2.07 s for everything else that still stops the clock.
#[test]
fn t569_2_pr2_still_fits() {
    let pr2_ms = 3_000.0;
    assert!(COPY_MAX_MS < pr2_ms);
    assert!(pr2_ms - COPY_MAX_MS >= 2_070.0);
}

/// Study §6 (CPU toy model, same seed = same start and batches): AdamW notes per seed, and the same-seed differences
/// of each arm (seed order 0, 1, 2; arms with two runs have seeds 0, 1).
const ADAMW: [f64; 3] = [1.9560, 1.9397, 1.9455];
const BAD_NO_DICE: [f64; 3] = [0.0091, 0.0122, 0.0128];
const GOOD_ARMS: [&[f64]; 3] = [
    &[0.0005, -0.0003],          // v u8.8 with dice
    &[0.0004, -0.0003, -0.0009], // m f16 + v u8.8 with dice (proposal A)
    &[0.0009, 0.0003],           // v 16-bit log code with dice
];

/// The paired PB-1a threshold we propose (relative same-seed loss difference, arm minus f32 witness).
const PB1A_REL: f64 = 0.0015;

fn rel(d: f64, seed: usize) -> f64 {
    d / ADAMW[seed]
}

/// T569-3: the old PB-1 (+/-0.5 %) lets one of the three seeds of the known-bad arm through (the review's R86-4).
#[test]
fn t569_3_old_rule_misses_bad_seed() {
    let r: Vec<f64> = (0..3).map(|s| rel(BAD_NO_DICE[s], s)).collect();
    assert!((0.00464..0.00467).contains(&r[0]), "{r:?}");
    assert!((0.00628..0.00630).contains(&r[1]));
    assert!((0.00657..0.00659).contains(&r[2]));
    let passed_old = r.iter().filter(|x| x.abs() <= 0.005).count();
    assert_eq!(passed_old, 1);
}

/// T569-4: the paired PB-1a at 0.15 % fails all three bad seeds and passes every good run, with a margin of at least
/// 3x on both sides (0.15 % is ~ the geometric mean of the worst good run 0.046 % and the best bad run 0.465 %).
#[test]
fn t569_4_paired_rule_separates() {
    let mut worst_good: f64 = 0.0;
    for arm in GOOD_ARMS {
        for (s, d) in arm.iter().enumerate() {
            let x = rel(*d, s).abs();
            assert!(x <= PB1A_REL, "good arm fails: {x}");
            worst_good = worst_good.max(x);
        }
    }
    let best_bad = (0..3)
        .map(|s| rel(BAD_NO_DICE[s], s))
        .fold(f64::INFINITY, f64::min);
    assert!(best_bad > PB1A_REL);
    assert!(
        PB1A_REL / worst_good >= 3.2,
        "margin good {}",
        PB1A_REL / worst_good
    );
    assert!(
        best_bad / PB1A_REL >= 3.0,
        "margin bad {}",
        best_bad / PB1A_REL
    );
    let gm = (worst_good * best_bad).sqrt();
    assert!((gm - PB1A_REL).abs() < 0.0001, "geometric mean {gm}");
    // The same-seed floor of the study (~0.001 on ~1.95) is ~0.05 %: the threshold is 3 floors.
    let floor = 0.001 / 1.95;
    assert!((PB1A_REL / floor - 2.93).abs() < 0.05);
}

/// T569-5: PB-1b, the direct measure: the median of v_arm / v_f32 over all weights, from the two checkpoints at the
/// end. The band [0.90, 1.10] holds the dice's walk (+/-3.3 % in the study) and excludes the stuck v (1.5..2.6 times).
#[test]
fn t569_5_v_ratio_band() {
    let (lo, hi) = (0.90, 1.10);
    let walk = 0.033;
    assert!(1.0 - walk > lo && 1.0 + walk < hi);
    let stuck_min = 1.5;
    assert!(stuck_min > hi);
    // The weights read on the CPU from the two checkpoints: v is one third of 1 447 MiB, 126 383 616 values.
    let n: u64 = 126_383_616;
    assert_eq!(n * 4 * 3 / 1_048_576, 1_446);
}
