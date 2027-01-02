//! T573 (C-221 D, the motor review's `echipa-25/e25-revizie-motor/PB1-572-S271.md` §3, session 90, handed to us; our
//! answer: `docs/C-221_PB1_572_S271.md`). CALCUL only: nothing here runs on, or simulates, the board. No PB-1
//! number exists yet, so the rule can still be completed; the thresholds do not move.
//!
//! - T573-1: R90-1 — the positive control C counts as "seen" only with a median that was read, is finite and lies
//!   outside [0.90, 1.10]; missing or NaN → NEDECIS, also when C diverged.
//! - T573-2: R90-2 — a non-finite loss says whose it is: at M → NEDECIS (as before), at B or B' → NU (PB-1c), at C
//!   it is not read (step 2 reads only C's median).
//! - T573-3: R90-3 — B or B' without a readable median → NEDECIS ("not measured"), not NU ("v drifted").
//! - T573-4: the review's table (§3), row by row, and the cases the rule had right are unchanged.

use nvidia_ga104::pb1_verdict::{ARM_STEPS, Arm, Pb1, Pb1Arms, Why, judge, text};

/// One row of the review's table: name, how the case changes the good arms, the verdict it should get.
type Row = (&'static str, fn(&mut Pb1Arms), Pb1);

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
fn t573_1_control_must_be_read() {
    assert_eq!(judge(&good()), Pb1::Trece);

    for v in [
        None,
        Some(f64::NAN),
        Some(f64::INFINITY),
        Some(f64::NEG_INFINITY),
    ] {
        let mut a = good();
        a.c.v_ratio_median = v;
        assert_eq!(judge(&a), Pb1::Nedecis(Why::ControlUnread), "c.v = {v:?}");
    }
    let mut a = good();
    a.c.v_ratio_median = None;
    assert_eq!(
        text(judge(&a)),
        "NEDECIS (v la C necitit: nu s-a aratat ca masura vede)"
    );

    // C diverged but its median was read outside the band: the measure sees → the probe is valid.
    let mut a = good();
    a.c.loss_last500 = f64::NAN;
    a.c.nonfinite = 40;
    assert_eq!(judge(&a), Pb1::Trece);
    // C diverged and its median was not read: not shown to see (stricter than the review's "C failed").
    a.c.v_ratio_median = None;
    assert_eq!(judge(&a), Pb1::Nedecis(Why::ControlUnread));
    // C read inside the band (edge included): as before.
    let mut a = good();
    a.c.v_ratio_median = Some(0.90);
    assert_eq!(judge(&a), Pb1::Nedecis(Why::ControlNotSeen));
    // Below the band is outside too.
    a.c.v_ratio_median = Some(0.50);
    assert_eq!(judge(&a), Pb1::Trece);

    // The order: an unreadable C is judged before B's faults (a probe whose check did not work decides nothing).
    let mut a = good();
    a.c.v_ratio_median = None;
    a.b.loss_last500 = f64::NAN;
    assert_eq!(judge(&a), Pb1::Nedecis(Why::ControlUnread));
}

#[test]
fn t573_2_nonfinite_loss_says_whose() {
    for (name, set) in [
        (
            "b",
            (|a: &mut Pb1Arms| a.b.loss_last500 = f64::NAN) as fn(&mut Pb1Arms),
        ),
        ("b inf", |a| a.b.loss_last500 = f64::INFINITY),
        ("b2", |a| a.b2.loss_last500 = f64::NAN),
        ("b2 -inf", |a| a.b2.loss_last500 = f64::NEG_INFINITY),
    ] {
        let mut a = good();
        set(&mut a);
        assert_eq!(judge(&a), Pb1::Nu(Why::NonFinite), "{name}");
    }
    let mut a = good();
    a.b.loss_last500 = f64::NAN;
    assert_eq!(
        text(judge(&a)),
        "NU (PB-1c: valori sau pierdere nefinite la B sau B')"
    );

    // M: still NEDECIS, still before everything except completeness.
    let mut a = good();
    a.m.loss_last500 = f64::INFINITY;
    a.b.loss_last500 = f64::NAN;
    assert_eq!(judge(&a), Pb1::Nedecis(Why::BadLoss));
    assert_eq!(text(judge(&a)), "NEDECIS (pierderea martorului M nefinita)");
    let mut a = good();
    a.m.loss_last500 = 0.0;
    assert_eq!(judge(&a), Pb1::Nedecis(Why::BadLoss));

    // C's loss alone is not read (see T573-1).
    let mut a = good();
    a.c.loss_last500 = f64::INFINITY;
    assert_eq!(judge(&a), Pb1::Trece);

    // Completeness still first.
    let mut a = good();
    a.b.loss_last500 = f64::NAN;
    a.b2.steps = 1;
    assert_eq!(judge(&a), Pb1::Nedecis(Why::Incomplete));
}

#[test]
fn t573_3_b_median_unread() {
    for v in [None, Some(f64::NAN), Some(f64::INFINITY)] {
        let mut a = good();
        a.b.v_ratio_median = v;
        assert_eq!(judge(&a), Pb1::Nedecis(Why::VUnread), "b.v = {v:?}");
        let mut a = good();
        a.b2.v_ratio_median = v;
        assert_eq!(judge(&a), Pb1::Nedecis(Why::VUnread), "b2.v = {v:?}");
    }
    let mut a = good();
    a.b.v_ratio_median = None;
    assert_eq!(
        text(judge(&a)),
        "NEDECIS (v la B sau B' necitit: PB-1b nemasurat)"
    );
    // PB-1c comes first: an arm that diverged is NU whatever its median.
    a.b.nonfinite = 2;
    assert_eq!(judge(&a), Pb1::Nu(Why::NonFinite));
    // A read median outside the band is still NU (v drifted).
    let mut a = good();
    a.b.v_ratio_median = Some(1.2);
    assert_eq!(judge(&a), Pb1::Nu(Why::VDrift));
    // One arm unread, the other drifted: not measured wins (it is judged first), so no NU on half a reading.
    a.b2.v_ratio_median = None;
    assert_eq!(judge(&a), Pb1::Nedecis(Why::VUnread));
}

#[test]
fn t573_4_review_table() {
    // §3 of PB1-572-S271.md: (case, now, should). "Now" was computed by the review on a copy of the 572 file.
    let rows: [Row; 5] = [
        (
            "C without v",
            |a| a.c.v_ratio_median = None,
            Pb1::Nedecis(Why::ControlUnread),
        ),
        (
            "C with v = NaN",
            |a| a.c.v_ratio_median = Some(f64::NAN),
            Pb1::Nedecis(Why::ControlUnread),
        ),
        // The review: "probably: the probe is valid (C failed)" — here C's median 1.9 was read, so it is.
        ("C loss NaN", |a| a.c.loss_last500 = f64::NAN, Pb1::Trece),
        (
            "B loss NaN",
            |a| a.b.loss_last500 = f64::NAN,
            Pb1::Nu(Why::NonFinite),
        ),
        (
            "B without v",
            |a| a.b.v_ratio_median = None,
            Pb1::Nedecis(Why::VUnread),
        ),
    ];
    for (name, set, want) in rows {
        let mut a = good();
        set(&mut a);
        assert_eq!(judge(&a), want, "{name}");
    }
    // The cases that were right stay right (thresholds unchanged).
    let mut a = good();
    a.m.nonfinite = 1;
    assert_eq!(judge(&a), Pb1::Nedecis(Why::ControlNonFinite));
    let mut a = good();
    a.c.nonfinite = 7;
    assert_eq!(judge(&a), Pb1::Trece);
    let mut a = good();
    a.b.loss_last500 = 2.0040;
    a.b2.loss_last500 = 2.0036;
    assert_eq!(judge(&a), Pb1::Nu(Why::LossGap));
}
