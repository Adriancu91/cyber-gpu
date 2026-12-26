//! C-210, centre note 26 Dec 20:52 (Adrian's "da" for G = 250, an option off by default) — T530, CALCUL (pure host
//! functions, no board model): the guard `ScaleGuard` with `grow_after` 250 against 2 000 on the sequence of the guard
//! probe (`cand-834i`, 88 001 ... 97 297, one overflow at 90 290), on a sequence with no overflow, and the resume of the
//! 88 000 checkpoint. Predictions W5-W8 written before the test (`docs/C-210_GARDA_CRESTE_PROBA.md` §5, commit 1178405).
//! Nothing here runs on the RTX 3070 Ti.

use nvidia_ga104::nefinit::{MAX_SKIPS_IN_A_ROW, RedoVerdict, S_MIN, ScaleGuard};

const CEIL: f32 = 16_384.0;
const FIRST: u32 = 88_001;
const PROBE_END: u32 = 97_297;
const BAD: u32 = 90_290;

/// The S each step ran with, the changes of S, and the guard at the end.
fn replay(
    grow_after: u32,
    first: u32,
    last: u32,
    bad: Option<u32>,
) -> (Vec<f32>, Vec<(u32, f32)>, ScaleGuard) {
    let mut g = ScaleGuard::new(CEIL, S_MIN, grow_after, MAX_SKIPS_IN_A_ROW).unwrap();
    let (mut per_step, mut changes) = (Vec::new(), Vec::new());
    for k in first..=last {
        if Some(k) == bad {
            for s in [8_192.0, 4_096.0, 2_048.0] {
                assert_eq!(g.after_norm_redo(f32::NAN), RedoVerdict::Redo { s });
            }
        }
        let step_s = g.s;
        per_step.push(step_s);
        match g.after_norm_redo(0.44) {
            RedoVerdict::Apply { next_s } => {
                if next_s != step_s {
                    changes.push((k, next_s));
                }
            }
            other => panic!("pasul {k}: asteptam Apply, a iesit {other:?}"),
        }
    }
    (per_step, changes, g)
}

#[test]
fn t530_w5_same_s_until_90539() {
    let (a, _, _) = replay(250, FIRST, PROBE_END, Some(BAD));
    let (b, _, _) = replay(2_000, FIRST, PROBE_END, Some(BAD));
    let first_diff = a
        .iter()
        .zip(&b)
        .position(|(x, y)| x != y)
        .map(|i| FIRST + i as u32);
    println!("W5: primul pas cu alt S: {first_diff:?}");
    assert_eq!(first_diff, Some(90_540));
    let i = (90_540 - FIRST) as usize;
    assert_eq!((a[i], b[i]), (4_096.0, 2_048.0));
    // the probe rows 88 100 ... 90 500 (25) see only steps with the same S
    let rows = (88_100..=90_500).step_by(100).count();
    assert_eq!(rows, 25);
}

#[test]
fn t530_w6_no_overflow_same_s() {
    let (a, ca, ga) = replay(250, 1, 30_000, None);
    let (b, cb, gb) = replay(2_000, 1, 30_000, None);
    assert_eq!(a, b);
    assert!(a.iter().all(|&s| s == CEIL));
    assert!(ca.is_empty() && cb.is_empty());
    let (la, lb) = (ga.line(), gb.line());
    println!("W6: {la}\nW6: {lb}");
    assert_eq!(la.replace("(creste la 250)", "(creste la 2000)"), lb);
}

#[test]
fn t530_w7_probe_end_with_250() {
    let (_, changes, g) = replay(250, FIRST, PROBE_END, Some(BAD));
    println!("W7: schimbarile lui S: {changes:?}");
    assert_eq!(
        changes,
        vec![(90_539, 4_096.0), (90_789, 8_192.0), (91_039, 16_384.0)]
    );
    let line = g.line();
    println!("W7: {line}");
    assert!(line.contains("S acum 16384, plafon 16384, podea 1024"));
    assert!(line.contains(
        "pasi sariti 3 (la rand acum 0); 6258 pasi buni de la ultima schimbare (creste la 250)"
    ));
    // the shortest list that still sees all three climbs (GC-2)
    assert_eq!(91_040 - 88_000, 3_040);
}

#[test]
fn t530_w8_resume_of_88000() {
    let base = ScaleGuard::new(CEIL, S_MIN, 250, MAX_SKIPS_IN_A_ROW).unwrap();
    for scale in [Some("16384"), None] {
        let g = ScaleGuard::resumed(base, scale, None, None).unwrap();
        println!("W8: cheia scara {scale:?}: {}", g.line());
        assert_eq!(g.s, CEIL);
        assert_eq!(
            (g.good, g.skipped, g.skips_in_a_row, g.grow_after),
            (0, 0, 0, 250)
        );
        assert!(g.line().contains("(creste la 250)"));
    }
}
