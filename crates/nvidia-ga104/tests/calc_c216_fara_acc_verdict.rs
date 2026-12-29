//! T546 (CALCUL, host only; `docs/C-216_FARA_ACC_VERDICT.md`, verdict and the re-run rule FA'-0…FA'-5 pushed before
//! this test, `099f1de`). The board probe of "no `acc`" at 16 × 768 (`cand-886c`, 29 Dec 08:38–08:50): the 12 step rows
//! each run printed, copied by hand from the OS reports (`rezultate/os-automat/2026-12-29/ciclu-auto-20261229-0843*` = M16,
//! `…-0848*` = V16). The test checks the verdict mechanically (FA-1 against the printed figures), that the two runs took
//! different rates from step 2 (the wall clock of `--rata-kronos`), and that the step clock of `--rata-pe-pas`
//! (step k at (k − 1) × 0.275 s, linear warm-up of the recipe: peak 6e-4, warm-up 912 s) gives exactly the rates printed
//! on 25 Dec (`ciclu-auto-20261225-1119-randuri-513.txt`), i.e. the FA'-0 prediction. Nothing here runs on any board.

/// (step, loss, gradient norm, rate) as printed by the OS.
type Row = (u32, &'static str, &'static str, &'static str);

const M16: [Row; 12] = [
    (1, "11.4370", "10.6792", "0.000000e0"),
    (2, "11.4469", "10.4799", "4.334868e-8"),
    (3, "11.4312", "10.6806", "6.976658e-7"),
    (4, "11.4123", "10.5015", "7.353046e-7"),
    (5, "11.4457", "10.2687", "9.636197e-7"),
    (6, "11.3676", "10.0671", "1.192566e-6"),
    (7, "11.3753", "10.0702", "1.421491e-6"),
    (8, "11.3214", "9.7167", "1.650344e-6"),
    (9, "11.2712", "9.4776", "1.879276e-6"),
    (10, "11.2516", "9.2489", "2.108036e-6"),
    (100, "9.7461", "0.3263", "2.265466e-5"),
    (200, "9.7199", "0.2749", "4.553658e-5"),
];

const V16: [Row; 12] = [
    (1, "11.4370", "10.6792", "0.000000e0"),
    (2, "11.4469", "10.4799", "4.589276e-8"),
    (3, "11.4316", "10.6664", "8.281105e-7"),
    (4, "11.4070", "10.5084", "8.683197e-7"),
    (5, "11.4400", "10.2084", "1.092006e-6"),
    (6, "11.3598", "10.0469", "1.316320e-6"),
    (7, "11.3638", "9.9727", "1.540784e-6"),
    (8, "11.3064", "9.6020", "1.765425e-6"),
    (9, "11.2546", "9.3634", "1.990004e-6"),
    (10, "11.2340", "9.1120", "2.214785e-6"),
    (100, "9.7464", "0.3266", "2.248634e-5"),
    (200, "9.7202", "0.2744", "4.504209e-5"),
];

/// The rates printed on 25 Dec with `--rata-pe-pas` (R-3 probe, same recipe).
const RATES_25_DEC: [(u32, &str); 12] = [
    (1, "0.000000e0"),
    (2, "1.809211e-7"),
    (3, "3.618421e-7"),
    (4, "5.427632e-7"),
    (5, "7.236842e-7"),
    (6, "9.046053e-7"),
    (7, "1.085526e-6"),
    (8, "1.266447e-6"),
    (9, "1.447368e-6"),
    (10, "1.628289e-6"),
    (100, "1.791118e-5"),
    (200, "3.600329e-5"),
];

const PEAK: f64 = 6e-4;
const WARMUP_S: f64 = 912.0;
const LR_STEP_S: f64 = 0.275;
// 200 steps stay inside the warm-up, so only the linear part of the recipe is used.
const _: () = assert!(199.0 * LR_STEP_S < WARMUP_S);

fn f(s: &str) -> f64 {
    s.parse().unwrap()
}

/// The rate of step k on the clock of steps (only the warm-up part is reached in 200 steps: 54.7 s < 912 s).
fn rate_per_step(k: u32) -> f64 {
    PEAK * ((k - 1) as f64 * LR_STEP_S) / WARMUP_S
}

#[test]
fn t546_fara_acc_verdict_and_rerun_rates() {
    // FA-1 as written in 540: the printed figures of V16 equal those of M16.
    let same: Vec<bool> = M16
        .iter()
        .zip(V16.iter())
        .map(|(m, v)| m.1 == v.1 && m.2 == v.2)
        .collect();
    let fa1 = same.iter().all(|&x| x);
    println!(
        "FA-1 (printed loss + norm equal on all 12 rows): {}",
        if fa1 { "DA" } else { "NU" }
    );
    assert!(!fa1, "FA-1 is NU on the board figures");
    // Equal exactly on steps 1 and 2, different from step 3 on.
    assert_eq!(
        same,
        [
            true, true, false, false, false, false, false, false, false, false, false, false
        ]
    );

    // The rates: equal at step 1 (0), different from step 2 on (wall clock).
    let rate_same: Vec<bool> = M16
        .iter()
        .zip(V16.iter())
        .map(|(m, v)| m.3 == v.3)
        .collect();
    assert!(rate_same[0] && rate_same[1..].iter().all(|&x| !x));
    for (m, v) in M16.iter().zip(V16.iter()).skip(1) {
        println!(
            "step {:>3}: rate V16 / M16 = {:.3}; loss V16 - M16 = {:+.4}",
            m.0,
            f(v.3) / f(m.3),
            f(v.1) - f(m.1)
        );
    }
    // The first differing loss (step 3) follows the first differing rate (step 2): the weights entering step 3 differ.
    assert_eq!(rate_same.iter().position(|&x| !x), Some(1));
    assert_eq!(same.iter().position(|&x| !x), Some(2));

    // Informative coherence: on steps 4…200 the loss moves against the rate (a larger rate, a lower loss), as expected
    // when the rate is the only difference. Step 3 depends on one tiny update (step 2) on another batch, so it is left out.
    let against = M16
        .iter()
        .zip(V16.iter())
        .skip(3)
        .filter(|(m, v)| (f(v.3) - f(m.3)).signum() == -(f(v.1) - f(m.1)).signum())
        .count();
    println!("steps 4…200 (9 rows) where the loss moves against the rate: {against} / 9");
    assert_eq!(against, 9);

    // FA'-0: the step clock of `--rata-pe-pas` reproduces the 25 Dec rates as the OS prints them ({:.6e}).
    for (k, printed) in RATES_25_DEC {
        let s = format!("{:.6e}", rate_per_step(k));
        assert_eq!(s, printed, "step {k}");
    }
    println!(
        "FA'-0 prediction: step 2 {:.6e}, step 10 {:.6e}, step 100 {:.6e}, step 200 {:.6e} (both rows)",
        rate_per_step(2),
        rate_per_step(10),
        rate_per_step(100),
        rate_per_step(200)
    );
}
