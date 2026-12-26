//! C-210, centre note 26 Dec 04:02 — T526, PROCESOR (pure host functions, no board model): the guard
//! `ScaleGuard::after_norm_redo` replayed on the sequence the OS measured on the board in the guard probe (`cand-834i`,
//! 26 Dec 02:53-03:55), and the band of the overflow peak at step 90 290. Predictions V1-V3 written before the test
//! (`docs/C-210_GARDA_PROBA_VERDICT.md` §5). Nothing here runs on the RTX 3070 Ti; the board numbers are read from the
//! report, not produced here.

use nvidia_ga104::nefinit::{RedoVerdict, ScaleGuard};

/// The largest finite f16.
const F16_MAX: f64 = 65_504.0;

/// Feeds `n` good steps (finite norm) starting at step `from`; returns the steps after which S changed, with the new S.
fn good_steps(g: &mut ScaleGuard, from: u32, n: u32) -> Vec<(u32, f32)> {
    let mut changes = Vec::new();
    for k in from..from + n {
        let before = g.s;
        match g.after_norm_redo(0.44) {
            RedoVerdict::Apply { next_s } => {
                if next_s != before {
                    changes.push((k, next_s));
                }
            }
            other => panic!("pasul {k}: asteptam Apply, a iesit {other:?}"),
        }
    }
    changes
}

#[test]
fn t526_v1_replay_of_the_board_probe() {
    let mut g = ScaleGuard::proposed(16_384.0).unwrap();
    // 88 001 ... 90 289: all good, S stays at the ceiling.
    assert!(good_steps(&mut g, 88_001, 2_289).is_empty());
    assert_eq!(g.s, 16_384.0);
    // 90 290: NaN at 16 384, 8 192, 4 096; good at 2 048.
    assert_eq!(
        g.after_norm_redo(f32::NAN),
        RedoVerdict::Redo { s: 8_192.0 }
    );
    assert_eq!(
        g.after_norm_redo(f32::NAN),
        RedoVerdict::Redo { s: 4_096.0 }
    );
    assert_eq!(
        g.after_norm_redo(f32::NAN),
        RedoVerdict::Redo { s: 2_048.0 }
    );
    assert_eq!(
        g.after_norm_redo(0.44),
        RedoVerdict::Apply { next_s: 2_048.0 }
    );
    // 90 291 ... 97 297: 7 007 more good steps.
    let changes = good_steps(&mut g, 90_291, 7_007);
    println!("V1: schimbarile lui S: {changes:?}");
    assert_eq!(
        changes,
        vec![(92_289, 4_096.0), (94_289, 8_192.0), (96_289, 16_384.0)]
    );
    let line = g.line();
    println!("V1: {line}");
    assert!(line.contains("S acum 16384, plafon 16384, podea 1024"));
    assert!(line.contains("pasi sariti 3 (la rand acum 0); 1008 pasi buni"));
}

#[test]
fn t526_v2_the_margin_left_under_2048() {
    let mut g = ScaleGuard::proposed(16_384.0).unwrap();
    for s in [8_192.0, 4_096.0, 2_048.0, 1_024.0] {
        assert_eq!(g.after_norm_redo(f32::NAN), RedoVerdict::Redo { s });
    }
    assert_eq!(g.after_norm_redo(f32::NAN), RedoVerdict::Stop);
    println!("V2: a patra refacere la 1024, a cincea Stop; {}", g.line());
}

#[test]
fn t526_v3_band_of_the_peak() {
    // CALCUL: the step fails at S when peak * S > F16_MAX. Failed at 4 096, passed at 2 048.
    let lo = F16_MAX / 4_096.0;
    let hi = F16_MAX / 2_048.0;
    println!("V3: varful in ({lo:.2}; {hi:.2}]");
    assert!((15.99..16.0).contains(&lo) && (31.98..31.99).contains(&hi));
    // Over the f16 ceiling at today's S = 16 384: between 4x and 8x.
    let (over_lo, over_hi) = (lo * 16_384.0 / F16_MAX, hi * 16_384.0 / F16_MAX);
    assert!((over_lo - 4.0).abs() < 1e-9 && (over_hi - 8.0).abs() < 1e-9);
    // The floor (1 024) covers a peak up to F16_MAX / 1 024, twice this step's upper bound.
    let floor_covers = F16_MAX / 1_024.0;
    println!(
        "V3: la 16384 intre {over_lo}x si {over_hi}x peste plafonul f16; podeaua acopera pana la {floor_covers:.2}"
    );
    assert!((floor_covers / hi - 2.0).abs() < 1e-9);
}
