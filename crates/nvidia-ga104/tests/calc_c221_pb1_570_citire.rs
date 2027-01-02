//! T571 (C-221 D, the motor review's `echipa-25/e25-revizie-motor/PB1-570-CITIRE.md`, session 88, handed to us; our
//! answer: `docs/C-221_PB1_570_CITIRE.md`). CALCUL only: nothing here runs on, or simulates, the board.
//!
//! - T571-1: the warm-up answering R88-3 (200 steps, linear, the same in every arm) leaves the PB-1a window (steps
//!   3 501 – 4 000) at the peak and costs ~2.5 % of the arm's mean rate.
//! - T571-2: board time with the informative arm B' (R88-2): four arms, ~93 min plus four checkpoints.
//! - T571-3: the mechanical rule `pb1_verdict::judge` (written before any PB-1 number) on hand-made cases.

use nvidia_ga104::pb1_verdict::{
    ARM_STEPS, Arm, PEAK_RATE, Pb1, Pb1Arms, WARMUP_STEPS, Why, arm_rate, judge, text,
};

const STEP_S: f64 = 0.349;

#[test]
fn t571_1_warmup() {
    assert_eq!(WARMUP_STEPS, 200);
    assert!(arm_rate(1) > 0.0 && arm_rate(1) < PEAK_RATE / 100.0);
    assert_eq!(arm_rate(WARMUP_STEPS), PEAK_RATE);
    for s in 3_501..=ARM_STEPS {
        assert_eq!(arm_rate(s), PEAK_RATE);
    }
    let mean: f64 = (1..=ARM_STEPS).map(arm_rate).sum::<f64>() / ARM_STEPS as f64;
    let share = mean / PEAK_RATE;
    // (200 - 100.5) / 4000 = 2.49 % lost against a flat peak.
    assert!((0.975..0.976).contains(&share), "share {share}");
}

#[test]
fn t571_2_board_time() {
    let arm_min = ARM_STEPS as f64 * STEP_S / 60.0;
    let four = 4.0 * arm_min;
    assert!((93.0..93.2).contains(&four), "four {four}");
    // With four checkpoints of ~58 s (measured 567): about 97 min.
    let with_ckpt = four + 4.0 * 58.0 / 60.0;
    assert!((96.9..97.1).contains(&with_ckpt), "with {with_ckpt}");
}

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
        b: arm(2.0010, Some(1.00)),  // d = +0.05 %
        b2: arm(2.0004, Some(0.99)), // d = +0.02 %
        c: arm(2.0100, Some(1.9)),
    }
}

#[test]
fn t571_3_rule() {
    assert_eq!(judge(&good()), Pb1::Trece);
    assert_eq!(text(Pb1::Trece), "TRECE");

    // 1. incomplete arm.
    let mut a = good();
    a.b2.steps = 3_999;
    assert_eq!(judge(&a), Pb1::Nedecis(Why::Incomplete));

    // 2. the positive control passes PB-1b -> the measure does not see, whatever B does.
    let mut a = good();
    a.c.v_ratio_median = Some(1.05);
    assert_eq!(judge(&a), Pb1::Nedecis(Why::ControlNotSeen));
    a.b.v_ratio_median = Some(2.0);
    assert_eq!(judge(&a), Pb1::Nedecis(Why::ControlNotSeen));
    // C exactly on the band edge counts as inside.
    let mut a = good();
    a.c.v_ratio_median = Some(1.10);
    assert_eq!(judge(&a), Pb1::Nedecis(Why::ControlNotSeen));

    // 3. PB-1c / PB-1b at B or B'.
    let mut a = good();
    a.b2.nonfinite = 1;
    assert_eq!(judge(&a), Pb1::Nu(Why::NonFinite));
    let mut a = good();
    a.b2.v_ratio_median = Some(1.12);
    assert_eq!(judge(&a), Pb1::Nu(Why::VDrift));
    // Session 573 (R90-3 of the motor review, before any PB-1 number): a median that was not read is no longer
    // "v drifted" (NU) but "not measured" (NEDECIS); see T573.
    let mut a = good();
    a.b.v_ratio_median = None;
    assert_eq!(judge(&a), Pb1::Nedecis(Why::VUnread));

    // 4. guard redid differently.
    let mut a = good();
    a.b.guard_redos = 1;
    assert_eq!(judge(&a), Pb1::Nedecis(Why::GuardDiffers));
    let mut a = good();
    a.m.guard_redos = 1;
    a.b.guard_redos = 1;
    a.b2.guard_redos = 1;
    assert_eq!(judge(&a), Pb1::Trece);

    // 5. noise between B and B' above the threshold -> NEDECIS both ways.
    let mut a = good();
    a.b.loss_last500 = 2.0002; // +0.01 %
    a.b2.loss_last500 = 2.0040; // +0.20 %
    assert_eq!(judge(&a), Pb1::Nedecis(Why::Noise));
    let mut a = good();
    a.b.loss_last500 = 2.0060; // +0.30 %
    a.b2.loss_last500 = 2.0020; // +0.10 %
    assert_eq!(judge(&a), Pb1::Nedecis(Why::Noise));

    // 6. PB-1a at B.
    let mut a = good();
    a.b.loss_last500 = 2.0040; // +0.20 %
    a.b2.loss_last500 = 2.0036; // +0.18 %
    assert_eq!(judge(&a), Pb1::Nu(Why::LossGap));
    let mut a = good();
    a.b.loss_last500 = 1.9972; // -0.14 %
    a.b2.loss_last500 = 1.9980;
    assert_eq!(judge(&a), Pb1::Trece);

    // Bad control loss.
    let mut a = good();
    a.m.loss_last500 = f64::NAN;
    assert_eq!(judge(&a), Pb1::Nedecis(Why::BadLoss));
}
