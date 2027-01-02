//! T574 (C-221 D, the motor review's `echipa-25/e25-revizie-motor/S271-NOTE-573.md` §4, R91-1, handed to us; our
//! answer: `docs/C-221_PB1_R91_1.md`). CALCUL only: nothing here runs on, or simulates, the board. No PB-1 number
//! exists yet, so the rule can still be completed; the thresholds do not move.
//!
//! - T574-1: R91-1 (a) — B or B' stopped by the guard or by a non-finite value → NU (PB-1c), not "incomplete";
//!   stopped by the clock or the list → NEDECIS (incomplete); M and C short → always NEDECIS (incomplete).
//! - T574-2: the stop must agree with the step count; without a stop reason (`judge`) the old reading stays.
//! - T574-3: R91-1 (b) — a NaN caught by the guard and redone counts only in `refaceri`, not in `nefinite`: the
//!   review's example (B one redo, M none) is NEDECIS (the guard redid differently), by one reading only.
//! - T574-4: the report rows are read field by field (`parse_arm_row`, `parse_report`); anything missing → error.
//!
//! Session 576 (R92-1): the rule in force moved on; these tests keep the 574 rule as written (`judge_stops_574`).
//! The new order is tested in T576 (`calc_c221_pb1_r91_574.rs`).

use nvidia_ga104::pb1_verdict::{
    ARM_STEPS, Arm, ArmName, FIELD_SOURCES, Pb1, Pb1Arms, Pb1Stops, Stop, Why, judge,
    judge_stops_574 as judge_stops, parse_arm_row, parse_report, text,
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

fn stopped(a: &mut Arm, steps: u32) {
    a.steps = steps;
}

#[test]
fn t574_1_broken_b_is_nu() {
    assert_eq!(judge_stops(&good(), &DONE), Pb1::Trece);

    for st in [Stop::Guard, Stop::NonFinite] {
        // B stopped early by its numbers; its last rows may be anything (no median, a finite loss).
        let mut a = good();
        stopped(&mut a.b, 2_100);
        a.b.v_ratio_median = None;
        let s = Pb1Stops { b: st, ..DONE };
        assert_eq!(judge_stops(&a, &s), Pb1::Nu(Why::NonFinite), "b {st:?}");
        assert_eq!(
            text(judge_stops(&a, &s)),
            "NU (PB-1c: valori sau pierdere nefinite la B sau B')"
        );

        let mut a = good();
        stopped(&mut a.b2, 90);
        let s = Pb1Stops { b2: st, ..DONE };
        assert_eq!(judge_stops(&a, &s), Pb1::Nu(Why::NonFinite), "b2 {st:?}");

        // M or C stopped by its numbers stays incomplete (M is the reference, C only checks the measure).
        let mut a = good();
        stopped(&mut a.m, 3_000);
        assert_eq!(
            judge_stops(&a, &Pb1Stops { m: st, ..DONE }),
            Pb1::Nedecis(Why::Incomplete)
        );
        let mut a = good();
        stopped(&mut a.c, 3_000);
        assert_eq!(
            judge_stops(&a, &Pb1Stops { c: st, ..DONE }),
            Pb1::Nedecis(Why::Incomplete)
        );
    }
    for st in [Stop::Clock, Stop::List, Stop::Unknown] {
        let mut a = good();
        stopped(&mut a.b, 2_100);
        assert_eq!(
            judge_stops(&a, &Pb1Stops { b: st, ..DONE }),
            Pb1::Nedecis(Why::Incomplete),
            "{st:?}"
        );
    }
    // A broken B with M also short: M incomplete wins (no reference).
    let mut a = good();
    stopped(&mut a.b, 2_100);
    stopped(&mut a.m, 3_000);
    let s = Pb1Stops {
        b: Stop::Guard,
        m: Stop::Clock,
        ..DONE
    };
    assert_eq!(judge_stops(&a, &s), Pb1::Nedecis(Why::Incomplete));
    // The order of the rule is kept: C not read comes before PB-1c at B (as in session 573).
    let mut a = good();
    stopped(&mut a.b, 2_100);
    a.c.v_ratio_median = None;
    assert_eq!(
        judge_stops(
            &a,
            &Pb1Stops {
                b: Stop::Guard,
                ..DONE
            }
        ),
        Pb1::Nedecis(Why::ControlUnread)
    );
}

#[test]
fn t574_2_stop_agrees_with_steps() {
    let mut a = good();
    stopped(&mut a.b, ARM_STEPS - 1);
    assert_eq!(judge_stops(&a, &DONE), Pb1::Nedecis(Why::StopUnclear));
    assert_eq!(
        text(Pb1::Nedecis(Why::StopUnclear)),
        "NEDECIS (motivul opririi nu se potriveste cu pasii)"
    );
    for st in [Stop::Guard, Stop::NonFinite, Stop::Clock, Stop::List] {
        assert_eq!(
            judge_stops(&good(), &Pb1Stops { m: st, ..DONE }),
            Pb1::Nedecis(Why::StopUnclear),
            "{st:?} at 4000"
        );
    }
    // `judge` (no stop read) = the reading of sessions 571-573: every short arm is incomplete.
    let mut a = good();
    stopped(&mut a.b, 2_100);
    assert_eq!(judge(&a), Pb1::Nedecis(Why::Incomplete));
    assert_eq!(judge(&good()), judge_stops(&good(), &DONE));
    assert_eq!(judge(&good()), judge_stops(&good(), &Pb1Stops::UNKNOWN));
}

#[test]
fn t574_3_caught_nan_counts_once() {
    // The review's example: B has one redo caused by a NaN (caught before opt_step), M none.
    let rows = [
        "pb1 brat M pasi 4000 oprit gata pierdere500 2.0 v_median lipsa nefinite 0 refaceri 0",
        "pb1 brat B pasi 4000 oprit gata pierdere500 2.0010 v_median 1.00 nefinite 0 refaceri 1",
        "pb1 brat B' pasi 4000 oprit gata pierdere500 2.0004 v_median 0.99 nefinite 0 refaceri 0",
        "pb1 brat C pasi 4000 oprit gata pierdere500 2.0100 v_median 1.9 nefinite 0 refaceri 0",
    ];
    let (a, s) = parse_report(rows).unwrap();
    assert_eq!(judge_stops(&a, &s), Pb1::Nedecis(Why::GuardDiffers));
    // A NaN that entered the state (after opt_step) is PB-1c, whatever the guard did.
    let mut a2 = a;
    a2.b.nonfinite = 1;
    assert_eq!(judge_stops(&a2, &s), Pb1::Nu(Why::NonFinite));
    // The field list says which: the caught NaN is in `refaceri`, not in `nefinite`.
    let nf = FIELD_SOURCES
        .iter()
        .find(|(f, _)| *f == "nonfinite")
        .unwrap()
        .1;
    assert!(nf.contains("NOT counted"));
    let names: Vec<&str> = FIELD_SOURCES.iter().map(|(f, _)| *f).collect();
    assert_eq!(
        names,
        [
            "steps",
            "stop",
            "loss_last500",
            "v_ratio_median",
            "nonfinite",
            "guard_redos"
        ]
    );
}

#[test]
fn t574_4_rows_read_field_by_field() {
    let (n, a, st) = parse_arm_row(
        "pb1 brat B' pasi 90 oprit nefinit pierdere500 NaN v_median lipsa nefinite 3 refaceri 0",
    )
    .unwrap();
    assert_eq!((n, st), (ArmName::B2, Stop::NonFinite));
    assert_eq!((a.steps, a.v_ratio_median, a.nonfinite), (90, None, 3));
    assert!(a.loss_last500.is_nan());

    for bad in [
        "",
        "pb1 brat X pasi 4000 oprit gata pierdere500 2 v_median 1 nefinite 0 refaceri 0",
        "pb1 brat B pasi 4000 oprit gata pierdere500 2 v_median 1 nefinite 0",
        "pb1 brat B pasi 4000 oprit gata pierdere500 2 v_median 1 nefinite 0 refaceri 0 extra 1",
        "pb1 brat B pasi 4000 oprit mai_tarziu pierdere500 2 v_median 1 nefinite 0 refaceri 0",
        "pb1 brat B pasi 4000 oprit gata v_median 1 pierdere500 2 nefinite 0 refaceri 0",
        "pb1 brat B pasi patru oprit gata pierdere500 2 v_median 1 nefinite 0 refaceri 0",
        "pb1 brat B pasi 4000 oprit gata pierdere500 2 v_median ? nefinite 0 refaceri 0",
    ] {
        assert!(parse_arm_row(bad).is_err(), "{bad}");
    }
    let m = "pb1 brat M pasi 4000 oprit gata pierdere500 2.0 v_median lipsa nefinite 0 refaceri 0";
    let b = "pb1 brat B pasi 2100 oprit paza pierdere500 2.3 v_median lipsa nefinite 0 refaceri 17";
    let b2 =
        "pb1 brat B' pasi 4000 oprit gata pierdere500 2.0004 v_median 0.99 nefinite 0 refaceri 0";
    let c = "pb1 brat C pasi 4000 oprit gata pierdere500 2.0100 v_median 1.9 nefinite 0 refaceri 0";
    assert_eq!(
        parse_report([m, b, b2]).unwrap_err(),
        "pb1: lipseste un brat"
    );
    assert_eq!(
        parse_report([m, b, b2, c, m]).unwrap_err(),
        "pb1: acelasi brat de doua ori"
    );
    // Any order; the guard stopped B → NU (R91-1 a).
    let (a, s) = parse_report([c, b2, b, m]).unwrap();
    assert_eq!(s.b, Stop::Guard);
    assert_eq!(judge_stops(&a, &s), Pb1::Nu(Why::NonFinite));
    // The same B stopped by the clock → incomplete.
    let b_clock = b.replace("oprit paza", "oprit ceas");
    let (a, s) = parse_report([m, b_clock.as_str(), b2, c]).unwrap();
    assert_eq!(judge_stops(&a, &s), Pb1::Nedecis(Why::Incomplete));
}
