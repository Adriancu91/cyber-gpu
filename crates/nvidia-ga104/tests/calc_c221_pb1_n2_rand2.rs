//! T572 (C-221 D, the motor review's `echipa-25/e25-revizie-motor/N2-RAND2-a51a464f.md` §5–§6, session 89, handed
//! to us; our answer: `docs/C-221_PB1_N2_RAND2.md`). CALCUL only: nothing here runs on, or simulates, the board.
//!
//! - T572-1: R89-3 — a control M with non-finite values but a finite loss is no longer a reference for d: NEDECIS,
//!   whatever the other arms do; C with non-finite values stays informative (the rule does not read it).
//! - T572-2: R89-2 redone from the TUF P-5 table (same-seed differences against f32, in percent): 3 of the 9 good
//!   arm / seed pairs have |d| > 0.15 %, two good arms on seed 2 are 0.28 % apart, and the broken arm (2) sits
//!   inside that spread.

use nvidia_ga104::pb1_verdict::{ARM_STEPS, Arm, Pb1, Pb1Arms, Why, judge, text};

fn arm(loss: f64, v: Option<f64>) -> Arm {
    Arm {
        steps: ARM_STEPS,
        loss_last500: loss,
        v_ratio_median: v,
        nonfinite: 0,
        guard_redos: 0,
    }
}

fn good() -> Pb1Arms {
    Pb1Arms {
        m: arm(2.0, None),
        b: arm(2.0010, Some(1.00)),
        b2: arm(2.0004, Some(0.99)),
        c: arm(2.0100, Some(1.9)),
    }
}

#[test]
fn t572_1_control_nonfinite() {
    assert_eq!(judge(&good()), Pb1::Trece);

    let mut a = good();
    a.m.nonfinite = 1;
    assert_eq!(judge(&a), Pb1::Nedecis(Why::ControlNonFinite));
    assert_eq!(text(judge(&a)), "NEDECIS (martorul M are valori nefinite)");

    // It comes before the arms' own faults: a broken reference decides nothing about B.
    a.b.nonfinite = 3;
    a.b.v_ratio_median = Some(2.0);
    assert_eq!(judge(&a), Pb1::Nedecis(Why::ControlNonFinite));

    // ... but after the completeness and loss checks (order 1 -> 1b).
    let mut a = good();
    a.m.nonfinite = 1;
    a.c.steps = 10;
    assert_eq!(judge(&a), Pb1::Nedecis(Why::Incomplete));
    let mut a = good();
    a.m.nonfinite = 1;
    a.m.loss_last500 = f64::NAN;
    assert_eq!(judge(&a), Pb1::Nedecis(Why::BadLoss));

    // C is informative: its non-finite values are not read.
    let mut a = good();
    a.c.nonfinite = 7;
    assert_eq!(judge(&a), Pb1::Trece);
}

/// TUF P-5 (`integrare/laborator-tuf/C-221/P-5.md` §2), bits per byte at step 1 500, seeds 1, 2, 3.
const F32: [f64; 3] = [2.653762, 2.630674, 2.643950];
const ARM1: [f64; 3] = [2.648156, 2.628007, 2.643431];
const ARM2: [f64; 3] = [2.654472, 2.632647, 2.646697];
const ARM3: [f64; 3] = [2.648833, 2.634744, 2.642091];
const ARM4: [f64; 3] = [2.650758, 2.627349, 2.645113];

fn pct(a: &[f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|i| (a[i] - F32[i]) / F32[i] * 100.0)
}

#[test]
fn t572_2_r89_2_p5_spread() {
    let good = [pct(&ARM1), pct(&ARM3), pct(&ARM4)];
    let over = good
        .iter()
        .flat_map(|r| r.iter())
        .filter(|d| d.abs() > 0.15)
        .count();
    assert_eq!(over, 3);

    // Largest same-seed distance between two good arms: seed 2, arm (3) against arm (4).
    let mut widest = (0.0f64, 0usize);
    for s in 0..3 {
        let col = [good[0][s], good[1][s], good[2][s]];
        let hi = col.iter().cloned().fold(f64::MIN, f64::max);
        let lo = col.iter().cloned().fold(f64::MAX, f64::min);
        if hi - lo > widest.0 {
            widest = (hi - lo, s);
        }
    }
    assert_eq!(widest.1, 1);
    assert!((0.280..0.282).contains(&widest.0), "widest {widest:?}");

    // The broken arm (2): +0.03 / +0.08 / +0.10 %, worse on every seed, yet inside the good arms' range.
    let broken = pct(&ARM2);
    let want = [0.027, 0.075, 0.104];
    for s in 0..3 {
        assert!(
            (broken[s] - want[s]).abs() < 0.001,
            "seed {s}: {}",
            broken[s]
        );
        assert!(broken[s] > 0.0);
        let hi = good.iter().map(|r| r[s]).fold(f64::MIN, f64::max);
        let lo = good.iter().map(|r| r[s]).fold(f64::MAX, f64::min);
        assert!(lo - 0.15 < broken[s] && broken[s] < hi + 0.15);
    }
    // Seed 2: strictly inside the good arms' spread.
    let hi2 = good.iter().map(|r| r[1]).fold(f64::MIN, f64::max);
    let lo2 = good.iter().map(|r| r[1]).fold(f64::MAX, f64::min);
    assert!(lo2 < broken[1] && broken[1] < hi2);
}
