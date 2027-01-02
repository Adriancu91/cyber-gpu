//! T576 (C-221 D, the motor review's `echipa-25/e25-revizie-motor/R91-574.md` §2 R92-1 and R92-3, handed to us; our
//! answer: `docs/C-221_PB1_R92_1.md`). CALCUL only: nothing here runs on, or simulates, the board. No PB-1 number
//! exists yet, so the order of the rule can still be decided; the thresholds and predictions do not move.
//!
//! Since session 577 (R93-1) the rule of session 576 is `judge_stops_576`; this file reads it under the old name
//! (T577 checks the new rule and that it differs from 576 only by R93-1).
//!
//! - T576-1: R92-1 — B or B' stopped by the guard or by a non-finite value is NU as soon as M ran 4 000 clean steps,
//!   also when the other B arm was cut by the clock (review case E1) or C broke (E2) or C's median is missing.
//! - T576-2: without a clean M the broken B stays NEDECIS (M short, M with non-finite values, M's loss not finite).
//! - T576-3: every case R92-1 does not touch reads as in session 574 (`judge_stops_576` = `judge_stops_574`), and
//!   `judge` (no stop reasons) is unchanged.
//! - T576-4: R92-3 — the `nonfinite` source text has no run of spaces; the review's cases E1 / E2 from report rows.

use nvidia_ga104::pb1_verdict::{
    ARM_STEPS, Arm, FIELD_SOURCES, Pb1, Pb1Arms, Pb1Stops, Stop, Why, judge, judge_stops_574,
    judge_stops_576 as judge_stops, parse_report,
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

#[test]
fn t576_1_broken_b_with_clean_m_is_nu() {
    for st in [Stop::Guard, Stop::NonFinite] {
        // E1: B broken at 2 100, B' cut by the clock at 3 000.
        let mut a = good();
        a.b.steps = 2_100;
        a.b2.steps = 3_000;
        let s = Pb1Stops {
            b: st,
            b2: Stop::Clock,
            ..DONE
        };
        assert_eq!(judge_stops(&a, &s), Pb1::Nu(Why::NonFinite), "E1 {st:?}");
        assert_eq!(judge_stops_574(&a, &s), Pb1::Nedecis(Why::Incomplete));

        // E2: B broken, C broken too (C stopped by a non-finite value).
        let mut a = good();
        a.b.steps = 2_100;
        a.c.steps = 1_500;
        a.c.loss_last500 = f64::NAN;
        a.c.nonfinite = 7;
        let s = Pb1Stops {
            b: st,
            c: Stop::NonFinite,
            ..DONE
        };
        assert_eq!(judge_stops(&a, &s), Pb1::Nu(Why::NonFinite), "E2 {st:?}");
        assert_eq!(judge_stops_574(&a, &s), Pb1::Nedecis(Why::Incomplete));

        // B' broken, C's median not read: PB-1c does not need C.
        let mut a = good();
        a.b2.steps = 90;
        a.c.v_ratio_median = None;
        let s = Pb1Stops { b2: st, ..DONE };
        assert_eq!(judge_stops(&a, &s), Pb1::Nu(Why::NonFinite));
        assert_eq!(judge_stops_574(&a, &s), Pb1::Nedecis(Why::ControlUnread));

        // B broken at step 0 (review E9).
        let mut a = good();
        a.b.steps = 0;
        let s = Pb1Stops { b: st, ..DONE };
        assert_eq!(judge_stops(&a, &s), Pb1::Nu(Why::NonFinite));
    }
}

#[test]
fn t576_2_without_clean_m_stays_nedecis() {
    let base = |a: &mut Pb1Arms| {
        a.b.steps = 2_100;
        a.b2.steps = 3_000;
    };
    let s = Pb1Stops {
        b: Stop::Guard,
        b2: Stop::Clock,
        ..DONE
    };
    // M short.
    let mut a = good();
    base(&mut a);
    a.m.steps = 3_500;
    let sm = Pb1Stops {
        m: Stop::Clock,
        ..s
    };
    assert_eq!(judge_stops(&a, &sm), Pb1::Nedecis(Why::Incomplete));
    // M with non-finite values.
    let mut a = good();
    base(&mut a);
    a.m.nonfinite = 1;
    assert_eq!(judge_stops(&a, &s), Pb1::Nedecis(Why::Incomplete));
    // M's loss not finite / not positive.
    for l in [f64::NAN, f64::INFINITY, 0.0] {
        let mut a = good();
        base(&mut a);
        a.m.loss_last500 = l;
        assert_eq!(judge_stops(&a, &s), Pb1::Nedecis(Why::Incomplete), "{l}");
    }
    // Step 0 still first: a broken B whose stop contradicts its steps is NEDECIS.
    let mut a = good();
    a.b.steps = ARM_STEPS;
    assert_eq!(
        judge_stops(
            &a,
            &Pb1Stops {
                b: Stop::Guard,
                ..DONE
            }
        ),
        Pb1::Nedecis(Why::StopUnclear)
    );
}

#[test]
fn t576_3_other_cases_as_in_574() {
    let stops = [
        Stop::Done,
        Stop::Guard,
        Stop::NonFinite,
        Stop::Clock,
        Stop::List,
        Stop::Unknown,
    ];
    let mut cases = 0u32;
    let mut moved = 0u32;
    for &sb in &stops {
        for &sb2 in &stops {
            for &sc in &stops {
                for (bs, b2s, cs) in [
                    (ARM_STEPS, ARM_STEPS, ARM_STEPS),
                    (2_100, ARM_STEPS, ARM_STEPS),
                    (2_100, 3_000, ARM_STEPS),
                    (ARM_STEPS, 90, 1_500),
                ] {
                    let mut a = good();
                    a.b.steps = bs;
                    a.b2.steps = b2s;
                    a.c.steps = cs;
                    let s = Pb1Stops {
                        m: Stop::Done,
                        b: sb,
                        b2: sb2,
                        c: sc,
                    };
                    let new = judge_stops(&a, &s);
                    let old = judge_stops_574(&a, &s);
                    cases += 1;
                    if new != old {
                        moved += 1;
                        // The only change: a broken B / B' next to a clean M becomes NU (PB-1c).
                        let broke =
                            (bs < ARM_STEPS && sb.numeric()) || (b2s < ARM_STEPS && sb2.numeric());
                        assert!(broke, "{sb:?} {sb2:?} {sc:?} {bs} {b2s} {cs}");
                        assert_eq!(new, Pb1::Nu(Why::NonFinite));
                    }
                }
            }
        }
    }
    assert_eq!(cases, 864);
    assert!(moved > 0);
    // `judge` reads no stop reason: nothing is "broken", so it is unchanged.
    let mut a = good();
    a.b.steps = 2_100;
    assert_eq!(judge(&a), Pb1::Nedecis(Why::Incomplete));
    assert_eq!(judge(&good()), Pb1::Trece);
    assert_eq!(judge_stops(&good(), &DONE), Pb1::Trece);
}

#[test]
fn t576_4_field_text_and_rows() {
    for (_, t) in FIELD_SOURCES {
        assert!(!t.contains("  "), "{t}");
    }
    // E1 from report rows.
    let rows = [
        "pb1 brat M pasi 4000 oprit gata pierdere500 2.0 v_median lipsa nefinite 0 refaceri 0",
        "pb1 brat B pasi 2100 oprit paza pierdere500 2.31 v_median lipsa nefinite 0 refaceri 64",
        "pb1 brat B' pasi 3000 oprit ceas pierdere500 2.0004 v_median 0.99 nefinite 0 refaceri 0",
        "pb1 brat C pasi 4000 oprit gata pierdere500 2.0100 v_median 1.9 nefinite 0 refaceri 0",
    ];
    let (a, s) = parse_report(rows).unwrap();
    assert_eq!(judge_stops(&a, &s), Pb1::Nu(Why::NonFinite));
    // E2 from report rows.
    let rows = [
        "pb1 brat M pasi 4000 oprit gata pierdere500 2.0 v_median lipsa nefinite 0 refaceri 0",
        "pb1 brat B pasi 2100 oprit nefinit pierdere500 NaN v_median lipsa nefinite 2 refaceri 0",
        "pb1 brat B' pasi 4000 oprit gata pierdere500 2.0004 v_median 0.99 nefinite 0 refaceri 0",
        "pb1 brat C pasi 1500 oprit nefinit pierdere500 inf v_median NaN nefinite 9 refaceri 0",
    ];
    let (a, s) = parse_report(rows).unwrap();
    assert_eq!(judge_stops(&a, &s), Pb1::Nu(Why::NonFinite));
    assert_eq!(judge_stops_574(&a, &s), Pb1::Nedecis(Why::Incomplete));
}
