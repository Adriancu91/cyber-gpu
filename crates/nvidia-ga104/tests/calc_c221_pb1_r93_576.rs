//! T577 (C-221 D, the motor review's `echipa-25/e25-revizie-motor/R92-576.md` §2 R93-1, handed to us; our answer:
//! `docs/C-221_PB1_R93_1.md`). CALCUL only: nothing here runs on, or simulates, the board. No PB-1 number exists
//! yet, so the order of the rule can still be decided; the thresholds and predictions do not move.
//!
//! - T577-1: R93-1 — B or B' that ran its 4 000 steps (`gata`) but fails PB-1c (a non-finite value counted, or a
//!   non-finite loss) is NU next to a clean M, also when C was cut by the clock (review F5 / F5b), B' was cut (F6) or
//!   C's median was not read (F6b).
//! - T577-2: without a clean M it stays as in session 576; `judge` (no stop reasons) is unchanged.
//! - T577-3: on a grid of stops x steps x non-finite x loss x v, the rule differs from session 576 only by R93-1,
//!   only toward NU, and no TRECE moves.
//! - T577-4: the review's case F5 from report rows.

use nvidia_ga104::pb1_verdict::{
    ARM_STEPS, Arm, Pb1, Pb1Arms, Pb1Stops, Stop, Why, judge, judge_stops, judge_stops_576,
    parse_report,
};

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

const DONE: Pb1Stops = Pb1Stops {
    m: Stop::Done,
    b: Stop::Done,
    b2: Stop::Done,
    c: Stop::Done,
};

/// The two ways a `gata` arm fails PB-1c.
fn spoil(x: &mut Arm, how: u8) {
    if how == 0 {
        x.nonfinite = 1;
    } else {
        x.loss_last500 = f64::NAN;
    }
}

#[test]
fn t577_1_broken_done_b_with_clean_m_is_nu() {
    for how in [0u8, 1] {
        // F5 / F5b: B `gata` broken, C cut by the clock.
        let mut a = good();
        spoil(&mut a.b, how);
        a.c.steps = 3_000;
        let s = Pb1Stops {
            c: Stop::Clock,
            ..DONE
        };
        assert_eq!(judge_stops(&a, &s), Pb1::Nu(Why::NonFinite), "F5 {how}");
        assert_eq!(judge_stops_576(&a, &s), Pb1::Nedecis(Why::Incomplete));

        // F6: B `gata` broken, B' cut by the clock.
        let mut a = good();
        spoil(&mut a.b, how);
        a.b2.steps = 3_000;
        let s = Pb1Stops {
            b2: Stop::Clock,
            ..DONE
        };
        assert_eq!(judge_stops(&a, &s), Pb1::Nu(Why::NonFinite), "F6 {how}");
        assert_eq!(judge_stops_576(&a, &s), Pb1::Nedecis(Why::Incomplete));

        // F6b: every arm at 4 000, B' broken, C's median not read.
        let mut a = good();
        spoil(&mut a.b2, how);
        a.c.v_ratio_median = None;
        assert_eq!(judge_stops(&a, &DONE), Pb1::Nu(Why::NonFinite), "F6b {how}");
        assert_eq!(judge_stops_576(&a, &DONE), Pb1::Nedecis(Why::ControlUnread));

        // C inside the band (the measure does not see): PB-1c does not need C.
        let mut a = good();
        spoil(&mut a.b, how);
        a.c.v_ratio_median = Some(1.0);
        assert_eq!(judge_stops(&a, &DONE), Pb1::Nu(Why::NonFinite));
        assert_eq!(
            judge_stops_576(&a, &DONE),
            Pb1::Nedecis(Why::ControlNotSeen)
        );
    }
}

#[test]
fn t577_2_without_clean_m_or_stops_unchanged() {
    let mut a = good();
    a.b.nonfinite = 1;
    a.c.steps = 3_000;
    let s = Pb1Stops {
        c: Stop::Clock,
        ..DONE
    };
    // M not clean: as in 576.
    for f in [
        |m: &mut Arm| m.nonfinite = 1,
        |m: &mut Arm| m.loss_last500 = f64::NAN,
        |m: &mut Arm| m.loss_last500 = 0.0,
    ] {
        let mut x = a;
        f(&mut x.m);
        assert_eq!(judge_stops(&x, &s), judge_stops_576(&x, &s));
        assert_eq!(judge_stops(&x, &s), Pb1::Nedecis(Why::Incomplete));
    }
    // No stop reasons (`judge`): a short C is still incomplete, nothing reads B as `gata`.
    assert_eq!(judge(&a), Pb1::Nedecis(Why::Incomplete));
    assert_eq!(judge(&good()), Pb1::Trece);
    assert_eq!(judge_stops(&good(), &DONE), Pb1::Trece);
    // Step 0 still first.
    let mut x = good();
    x.b.nonfinite = 1;
    x.b.steps = 3_999;
    assert_eq!(judge_stops(&x, &DONE), Pb1::Nedecis(Why::StopUnclear));
}

#[test]
fn t577_3_grid_only_r93_1_moves() {
    let stops = [
        Stop::Done,
        Stop::Guard,
        Stop::NonFinite,
        Stop::Clock,
        Stop::List,
        Stop::Unknown,
    ];
    let steps = [ARM_STEPS, 2_100, 0];
    let losses = [2.0010, 2.0100, f64::NAN];
    let nonfinite = [0u64, 1];
    let vs = [Some(1.00), Some(1.9), None];
    let m_variants: [fn(&mut Arm); 3] = [
        |_| {},
        |m| m.nonfinite = 1,
        |m| m.loss_last500 = f64::INFINITY,
    ];
    let (mut cases, mut moved, mut trece_new, mut trece_old) = (0u64, 0u64, 0u64, 0u64);
    let var = |st: Stop, n: u32, l: f64, nf: u64, v: Option<f64>| -> (Arm, Stop) {
        (
            Arm {
                steps: n,
                loss_last500: l,
                v_ratio_median: v,
                nonfinite: nf,
                guard_redos: 0,
            },
            st,
        )
    };
    let mut arms = Vec::new();
    for &st in &stops {
        for &n in &steps {
            for &l in &losses {
                for &nf in &nonfinite {
                    for &v in &vs {
                        arms.push(var(st, n, l, nf, v));
                    }
                }
            }
        }
    }
    // B over the full grid, B' and C over the full grid, M in three variants.
    for mv in m_variants {
        let mut m = arm(2.0, None);
        mv(&mut m);
        for &(b, sb) in &arms {
            for &(b2, sb2) in arms.iter().step_by(7) {
                for &(c, sc) in arms.iter().step_by(11) {
                    let a = Pb1Arms { m, b, b2, c };
                    let s = Pb1Stops {
                        m: Stop::Done,
                        b: sb,
                        b2: sb2,
                        c: sc,
                    };
                    let new = judge_stops(&a, &s);
                    let old = judge_stops_576(&a, &s);
                    cases += 1;
                    trece_new += u64::from(new == Pb1::Trece);
                    trece_old += u64::from(old == Pb1::Trece);
                    if new != old {
                        moved += 1;
                        let end_bad = |x: &Arm, st: Stop| {
                            st == Stop::Done
                                && x.steps == ARM_STEPS
                                && (x.nonfinite > 0 || !x.loss_last500.is_finite())
                        };
                        assert!(end_bad(&b, sb) || end_bad(&b2, sb2), "{a:?} {s:?}");
                        assert_eq!(m.nonfinite, 0);
                        assert!(m.loss_last500.is_finite());
                        assert_eq!(new, Pb1::Nu(Why::NonFinite));
                        assert!(matches!(old, Pb1::Nedecis(_)), "{old:?}");
                    }
                }
            }
        }
    }
    assert!(cases > 1_000_000, "{cases}");
    assert!(moved > 0);
    assert_eq!(trece_new, trece_old);
    assert!(trece_new > 0);
}

#[test]
fn t577_4_rows() {
    // F5 from report rows: B ran to the end with one non-finite value, C cut by the clock.
    let rows = [
        "pb1 brat M pasi 4000 oprit gata pierdere500 2.0 v_median lipsa nefinite 0 refaceri 0",
        "pb1 brat B pasi 4000 oprit gata pierdere500 2.0010 v_median 1.00 nefinite 1 refaceri 0",
        "pb1 brat B' pasi 4000 oprit gata pierdere500 2.0004 v_median 0.99 nefinite 0 refaceri 0",
        "pb1 brat C pasi 3000 oprit ceas pierdere500 2.0100 v_median 1.9 nefinite 0 refaceri 0",
    ];
    let (a, s) = parse_report(rows).unwrap();
    assert_eq!(judge_stops(&a, &s), Pb1::Nu(Why::NonFinite));
    assert_eq!(judge_stops_576(&a, &s), Pb1::Nedecis(Why::Incomplete));
}
