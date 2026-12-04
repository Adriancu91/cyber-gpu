//! T382 (CALCUL on the board's MEASURED numbers): os-576, second series (the centre's confirmation of v5 on top of
//! `-wq`): witness `--pas-q8 --pas-q8-v3 --pas-q8-v10 --pas-q8-cap --pas-q8-wq`, the same row + `--pas-atentie-v5`,
//! witness again. Cycles `ciclu-auto-20261204-0829 / -0845 / -0901.txt`, same OS build as os-576 (cyber-gpu
//! `408c69c`), lot 6 x 512, Kronos's real data. Nothing here runs on a board; the numbers are copied from the reports
//! and judged against the expectations written before the run (`integration/cyber-universe/C-157_OS571_q8-wq.md`:
//! `-wq` witness 75.8-76.2 ms; `C-157_OS576_attn-v5.md`: `-wq` + `-v5` ~75.6 ms). Note: `docs/C-157_OS576.md` §4.

/// `placa` per step, us, median over 10 steps (MEASURED): witness 08:29, v5 08:45, witness 09:01.
const STEP: [f64; 3] = [76_176.0, 75_381.0, 75_992.0];

/// The dS program (`inapoi:atentia-dS`, 12 launches; profile name `attn_back_tile0_tc_v4`), us.
const DS: [f64; 3] = [6_399.0, 5_851.0, 6_379.0];

/// dQ / dK / dV (`attn_back_tile_tc16_v4`), us.
const DQKV: [f64; 3] = [5_475.0, 5_452.0, 5_464.0];

/// The two stages of the profile, us: backward (`inapoi`) and forward (`inainte`).
const BACK: [f64; 3] = [49_691.0, 49_025.0, 49_593.0];
const FWD: [f64; 3] = [17_822.0, 17_760.0, 17_787.0];

/// os-576 first series (T380): dS on v4 / v5, us.
const DS_576: (f64, f64) = (6_363.0, 5_851.0);

/// Launches per step (all three rows) and the same 10 losses / norms (x1e4) as os-571 / os-576.
const LAUNCHES: [u32; 3] = [687, 687, 687];
const LOSS: [u32; 10] = [
    10_191, 15_879, 17_461, 15_478, 13_219, 17_576, 12_462, 9_952, 16_462, 19_514,
];
const NORM: [u32; 10] = [
    22_185, 26_196, 26_998, 26_540, 26_307, 28_514, 23_075, 22_374, 25_040, 29_290,
];
const ROWS_SAME: bool = true;

fn witness(v: &[f64; 3]) -> f64 {
    (v[0] + v[2]) / 2.0
}

fn sym_per_s(us: f64) -> u32 {
    (6.0 * 512.0 / (us * 1e-6)).floor() as u32
}

#[test]
fn t382a_same_numbers_and_launches() {
    const { assert!(ROWS_SAME) };
    assert_eq!(LOSS[0], 10_191);
    assert_eq!(NORM[9], 29_290);
    assert!(LAUNCHES.iter().all(|&l| l == 687));
}

#[test]
fn t382b_wq_witness_in_band() {
    // C-157_OS571_q8-wq.md: a plain `--pas-q8` with `-wq` at 75.8-76.2 ms. Both witnesses inside.
    let band = 75_800.0..=76_200.0;
    assert!(band.contains(&STEP[0]) && band.contains(&STEP[2]));
    assert_eq!(witness(&STEP), 76_084.0);
    // The witnesses differ by 184 us: the noise of one start on this row.
    assert_eq!(STEP[0] - STEP[2], 184.0);
}

#[test]
fn t382c_v5_confirmed_on_top_of_wq() {
    // Expected (C-157_OS576_attn-v5.md): ~75.6 ms. Measured 75.381 ms -> 0.22 ms better than expected.
    let gain = STEP[1] - witness(&STEP);
    assert_eq!(gain, -703.0);
    // Larger than both the witnesses' spread and the default rule (>= 0.3 ms).
    assert!(-gain > (STEP[0] - STEP[2]).abs() && -gain >= 300.0);
    // v5 itself: dS 5 851 us, identical to the first series; -538 us against the two witnesses.
    assert_eq!(DS[1], DS_576.1);
    assert_eq!(DS[1] - witness(&DS), -538.0);
    // The rest of the step moved by -165 us here (+203 us in the first series): noise of +-0.2 ms around 0,
    // so the step gain of v5 is the program gain (~0.52 ms average of the two series, DEDUS).
    let rest = gain - (DS[1] - witness(&DS));
    assert_eq!(rest, -165.0);
    let mean_step_gain = (-703.0 + -309.0) / 2.0;
    assert_eq!(mean_step_gain, -506.0);
    assert!((mean_step_gain - (DS[1] - (DS_576.0 + witness(&DS)) / 2.0)).abs() < 50.0);
    // dQ / dK / dV unchanged (within 50 us); the profile sum moves by the backward stage (dS) + 44 us forward.
    assert!((DQKV[1] - witness(&DQKV)).abs() < 50.0);
    assert_eq!(BACK[1] - witness(&BACK), -617.0);
    assert_eq!(FWD[1] - witness(&FWD), -44.5);
}

#[test]
fn t382d_new_record() {
    // 75.381 ms = 40 752 symbols/s at lot 6 x 512 (Windows / PyTorch ~39 300 -> 103.7 %).
    assert_eq!(sym_per_s(STEP[1]), 40_752);
    assert_eq!(
        (sym_per_s(STEP[1]) as f64 / 39_300.0 * 1000.0).round(),
        1037.0
    );
    // Previous record (os-571, `-wq`): 75.931 ms = 40 457 symbols/s.
    assert_eq!(sym_per_s(75_931.0), 40_457);
}
