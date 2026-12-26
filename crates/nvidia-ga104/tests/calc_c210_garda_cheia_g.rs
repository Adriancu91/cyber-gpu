//! C-210 (Adrian's "da" of 26 Dec 20:52, G = 250 off by default) + the review's `GARDA-CRESTE-71eb14a.md` §4 — T531,
//! CALCUL (pure host functions, no board model): the fourth checkpoint key of the guard, `garda_creste` = G.
//! Predictions CG-1...CG-6 written before the test (`docs/C-210_GARDA_CHEIA_G.md` §4, commit 1b2a90c).
//! Nothing here runs on the RTX 3070 Ti.

use nvidia_ga104::nefinit::{
    GROW_AFTER, MAX_SKIPS_IN_A_ROW, META_GROW, RedoVerdict, S_MIN, ScaleGuard, grow_key_line,
};

const CEIL: f32 = 16_384.0;

fn base(g: u32) -> ScaleGuard {
    ScaleGuard::new(CEIL, S_MIN, g, MAX_SKIPS_IN_A_ROW).unwrap()
}

fn get<'a>(meta: &'a [(&'static str, String)], k: &str) -> Option<&'a str> {
    meta.iter().find(|(n, _)| *n == k).map(|(_, v)| v.as_str())
}

/// One applied step (good norm) or the three tries of 90 290.
fn step(g: &mut ScaleGuard, k: u32) -> f32 {
    if k == 90_290 {
        for s in [8_192.0, 4_096.0, 2_048.0] {
            assert_eq!(g.after_norm_redo(f32::NAN), RedoVerdict::Redo { s });
        }
    }
    let s = g.s;
    assert!(matches!(g.after_norm_redo(0.44), RedoVerdict::Apply { .. }));
    s
}

#[test]
fn t531_cg1_meta_with_grow() {
    let mut g = base(250);
    for k in 88_001..=90_600 {
        step(&mut g, k);
    }
    let m3 = g.meta().unwrap();
    let m4 = g.meta_with_grow().unwrap();
    println!("CG-1: {m4:?}");
    assert_eq!(&m4[..3], &m3[..]);
    assert_eq!(m4[3], (META_GROW, "250".to_string()));
    // in the middle of a redo: refused, as `meta`
    assert!(g.after_norm_redo(f32::NAN) != RedoVerdict::Stop);
    assert!(g.meta().is_err() && g.meta_with_grow().is_err());
}

#[test]
fn t531_cg2_same_key_same_guard() {
    for gv in [250u32, 2_000] {
        for (scale, good) in [("16384", "7000"), ("4096", "61")] {
            let gs = gv.to_string();
            let a = ScaleGuard::resumed(base(gv), Some(scale), Some(good), Some("3")).unwrap();
            let b = ScaleGuard::resumed_with_grow(
                base(gv),
                Some(scale),
                Some(good),
                Some("3"),
                Some(&gs),
            )
            .unwrap();
            println!("CG-2: G {gv}, S {scale}, buni {good}: {}", b.line());
            assert_eq!(a, b);
        }
    }
}

#[test]
fn t531_cg3_other_g_refused_everywhere() {
    for (key, run) in [("250", 2_000u32), ("2000", 250)] {
        for (scale, good) in [("16384", "7000"), ("4096", "61")] {
            let r =
                ScaleGuard::resumed_with_grow(base(run), Some(scale), Some(good), None, Some(key));
            println!("CG-3: cheia {key}, randul {run}, S {scale}: {r:?}");
            assert!(r.is_err());
            assert!(grow_key_line(Some(key), run, scale == "16384").ends_with(": NU"));
        }
    }
}

#[test]
fn t531_cg4_missing_key() {
    // 88 000 (no guard keys at all) and 117 064 (at the ceiling, many good steps): accepted with any G
    for gv in [250u32, GROW_AFTER] {
        for (scale, good, redos) in [
            (None, None, None),
            (Some("16384"), Some("20775"), Some("3")),
        ] {
            let g = ScaleGuard::resumed_with_grow(base(gv), scale, good, redos, None).unwrap();
            assert_eq!(
                g,
                ScaleGuard::resumed(base(gv), scale, good, redos).unwrap()
            );
            assert_eq!(g.grow_after, gv);
            assert!(grow_key_line(None, gv, true).ends_with(": DA"));
        }
    }
    // under the ceiling: only the old G
    let old = ScaleGuard::resumed_with_grow(base(2_000), Some("4096"), Some("100"), None, None);
    let new = ScaleGuard::resumed_with_grow(base(250), Some("4096"), Some("100"), None, None);
    println!("CG-4: sub plafon, 2000: {old:?}\nCG-4: sub plafon, 250: {new:?}");
    assert!(old.is_ok() && new.is_err());
    assert_eq!(
        grow_key_line(None, 250, false),
        "garda_creste: punct lipsa, rand 250: NU"
    );
}

#[test]
fn t531_cg5_bad_keys() {
    for k in ["abc", "0", "99", "2001", ""] {
        let r = ScaleGuard::resumed_with_grow(base(250), None, None, None, Some(k));
        assert!(r.is_err(), "cheia {k:?} trebuia refuzata");
        assert!(grow_key_line(Some(k), 250, true).contains("punct gresita"));
    }
    for v in [100u32, 2_000] {
        let vs = v.to_string();
        assert!(ScaleGuard::resumed_with_grow(base(v), None, None, None, Some(&vs)).is_ok());
        assert_eq!(
            grow_key_line(Some(&vs), v, false),
            format!("garda_creste: punct {v}, rand {v}: DA")
        );
    }
}

#[test]
fn t531_cg6_round_trip() {
    let mut whole = base(250);
    let all: Vec<f32> = (88_001..=97_297).map(|k| step(&mut whole, k)).collect();

    let mut first = base(250);
    for k in 88_001..=90_600 {
        step(&mut first, k);
    }
    assert_eq!((first.s, first.good), (4_096.0, 61));
    let m = first.meta_with_grow().unwrap();
    let resume = |run: u32| {
        ScaleGuard::resumed_with_grow(
            base(run),
            get(&m, "scara"),
            get(&m, "garda_buni"),
            get(&m, "garda_refaceri"),
            get(&m, META_GROW),
        )
    };
    let mut again = resume(250).unwrap();
    let rest: Vec<f32> = (90_601..=97_297).map(|k| step(&mut again, k)).collect();
    let i = (90_601 - 88_001) as usize;
    assert_eq!(&all[i..], &rest[..]);
    assert_eq!(again, whole);
    println!("CG-6: reluat cu 250, la 97.297: {}", again.line());
    let refused = resume(2_000);
    println!("CG-6: reluat cu 2000: {refused:?}");
    assert!(refused.is_err());
}
