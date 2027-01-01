//! T570 (C-221 D, the motor review's `echipa-25/e25-revizie-motor/PB1-569.md`, session 87, handed to us; our answer:
//! `docs/C-221_PB1_MARTOR_POZITIV.md`). CALCUL and a CPU SIMULATION only: nothing here runs on, or simulates, the board.
//!
//! - T570-1 / T570-2: the night-2 recipe's rate clock (`reteta.json` of `integrare/kronos/C-216/pachet_linia_noua_n2/`:
//!   peak 3e-4, warm-up 2 160 s, cool-down 10 800 s, budget 43 200 s), evaluated with our `ClockLr::at` (the same f64
//!   operations as Kronos's `rata_dupa_ceas`). At a finished night's end the rate is exactly 0, so a PB-1 pair started
//!   there with the night's clock moves no weight (PB-1a would be empty); on the plateau a 4 000-step arm keeps the peak.
//! - T570-3: an independent re-run, in Rust, of scenario S1 of the review's SIM-PB1 (only AdamW's v, no model): does
//!   v stored as u8.8 without dither drift off the f32 v within 4 000 steps from a settled v, while the dithered code
//!   stays on it? The prediction was committed before this test was written (`deba049`).

use gpu_compute::run_loop::ClockLr;

/// Night-2 recipe (Kronos, S268 package): `optimizator.rata_varf`, `setari_model.incalzire_secunde`,
/// `setari_model.racire_secunde`, `faze.buget_secunde`.
const NIGHT2: ClockLr = ClockLr {
    peak: 3e-4,
    warmup_s: 2_160.0,
    cooldown_s: 10_800.0,
};
const BUDGET_S: f64 = 43_200.0;
/// MEASURED: the 16 x 768 step on the token phase, ~349 ms (candidates `cand-908k` / `7cfb89d`).
const STEP_S: f64 = 0.349;
const ARM_STEPS: f64 = 4_000.0;

/// T570-1: the end of a night (clock at or past the budget) has rate 0 exactly; the last 4 000 steps of a night run at
/// a mean of ~6.5 % of the peak; a 4 000-step arm (~1 396 s) from any clock in [2 160, 31 004] s stays at the peak.
#[test]
fn t570_1_night2_clock() {
    assert_eq!(NIGHT2.at(BUDGET_S, BUDGET_S), 0.0);
    assert_eq!(NIGHT2.at(BUDGET_S + 100.0, BUDGET_S), 0.0);
    let arm_s = ARM_STEPS * STEP_S;
    assert!((1_395.0..1_397.0).contains(&arm_s), "arm {arm_s}");
    // Mean rate over the night's last arm_s seconds (linear cool-down): (arm_s / 2) / cooldown of the peak.
    let n = 4_000;
    let mean: f64 = (0..n)
        .map(|i| {
            NIGHT2.at(
                BUDGET_S - arm_s + arm_s * (i as f64 + 0.5) / n as f64,
                BUDGET_S,
            )
        })
        .sum::<f64>()
        / n as f64;
    let share = mean / NIGHT2.peak;
    assert!((0.064..0.065).contains(&share), "share {share}");
    // Plateau: from the end of the warm-up to the start of the cool-down.
    let plateau_end = BUDGET_S - NIGHT2.cooldown_s;
    assert_eq!(plateau_end, 32_400.0);
    for start in [2_160.0, 7_200.0, 20_000.0, plateau_end - arm_s] {
        assert_eq!(NIGHT2.at(start, BUDGET_S), NIGHT2.peak);
        assert_eq!(NIGHT2.at(start + arm_s, BUDGET_S), NIGHT2.peak);
    }
    assert!(NIGHT2.at(plateau_end - arm_s + arm_s + 1.0, BUDGET_S) < NIGHT2.peak);
}

/// T570-2: board time of the pair and of the pair + the positive control (three arms of 4 000 steps, one after the
/// other, at ~349 ms): ~23.3 min per arm, ~70 min for the three, checkpoints not counted.
#[test]
fn t570_2_board_time() {
    let arm_min = ARM_STEPS * STEP_S / 60.0;
    assert!((23.2..23.3).contains(&arm_min), "arm {arm_min}");
    assert!((69.7..69.9).contains(&(3.0 * arm_min)));
}

// ---- T570-3: SIMULATION of AdamW's v only (CPU), our own code and random numbers. ----

const B2: f32 = 0.999;

/// xorshift64* (fixed seed): uniform u64.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn unit(&mut self) -> f64 {
        ((self.next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    /// Standard normal (Box-Muller, one value per call).
    fn normal(&mut self) -> f32 {
        let (a, b) = (self.unit(), self.unit());
        ((-2.0 * a.ln()).sqrt() * (core::f64::consts::TAU * b).cos()) as f32
    }
}

/// u8.8 as in the study: the top 17 bits of the f32 (sign always 0 for v), rounded by `add` in [0, 2^15).
fn enc(v: f32, add: u32) -> u32 {
    (v.to_bits() + add) >> 15
}
fn dec(c: u32) -> f32 {
    f32::from_bits(c << 15)
}

fn median(mut x: Vec<f32>) -> f32 {
    x.sort_by(f32::total_cmp);
    x[x.len() / 2]
}

#[test]
fn t570_3_sim_pb1_s1_again() {
    const N: usize = 10_000;
    const WARM: usize = 20_000;
    const STEPS: usize = 4_000;
    let mut r = Rng(0x9E37_79B9_7F4A_7C15);
    let sig: Vec<f32> = (0..N)
        .map(|_| 10f64.powf(-7.0 + 6.0 * r.unit()) as f32)
        .collect();
    let mut v = vec![0f32; N];
    for _ in 0..WARM {
        for i in 0..N {
            let g = r.normal() * sig[i];
            v[i] = B2 * v[i] + (1.0 - B2) * g * g;
        }
    }
    let mut vf = v.clone();
    let dice = |r: &mut Rng| (r.next() >> 49) as u32; // [0, 2^15)
    let mut cz: Vec<u32> = v.iter().map(|&x| enc(x, dice(&mut r))).collect();
    let mut cn: Vec<u32> = v.iter().map(|&x| enc(x, 0x4000)).collect();
    let (mut nz_1000, mut nn_1000) = (0f32, 0f32);
    for t in 1..=STEPS {
        for i in 0..N {
            let g = r.normal() * sig[i];
            let g2 = (1.0 - B2) * g * g;
            vf[i] = B2 * vf[i] + g2;
            cz[i] = enc(B2 * dec(cz[i]) + g2, dice(&mut r));
            cn[i] = enc(B2 * dec(cn[i]) + g2, 0x4000);
        }
        if t == 1_000 {
            nz_1000 = median((0..N).map(|i| dec(cz[i]) / vf[i]).collect());
            nn_1000 = median((0..N).map(|i| dec(cn[i]) / vf[i]).collect());
        }
    }
    let nz = median((0..N).map(|i| dec(cz[i]) / vf[i]).collect());
    let nn = median((0..N).map(|i| dec(cn[i]) / vf[i]).collect());
    let nonfinite = (0..N)
        .filter(|&i| !(dec(cz[i]) / vf[i]).is_finite() || !(dec(cn[i]) / vf[i]).is_finite())
        .count();
    println!(
        "T570-3 SIMULARE (doar v): cu zar 1000 {nz_1000:.4} 4000 {nz:.4}; fara zar 1000 {nn_1000:.4} 4000 {nn:.4}; nefinite {nonfinite}"
    );
    // The rule written before the run (docs §0): the review's §2 is confirmed if the undithered code is > 1.10 at
    // 1 000 steps and the dithered one in [0.99, 1.01] at 4 000.
    assert!(nn_1000 > 1.10, "fara zar la 1000: {nn_1000}");
    assert!((0.99..=1.01).contains(&nz), "cu zar la 4000: {nz}");
    assert_eq!(nonfinite, 0);
}
