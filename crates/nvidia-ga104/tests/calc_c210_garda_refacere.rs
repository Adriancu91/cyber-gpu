//! C-210, centre note 25 Dec 10:05 — T519 G4-G6, PROCESOR (pure host functions, no board model): the review
//! `GARDA-REFACERE.md` GR-2 (the norm divided by the step's S), GR-3 (S and the guard's counters in the checkpoint),
//! GR-6 (a loss that is not finite) and GR-7 / GR-8 (the guard refused with two slots or the rewritten optimizer).
//! Predictions written before the test (`docs/C-210_GARDA_REFACERE.md` §3). Nothing here runs on the RTX 3070 Ti.

use nvidia_ga104::nefinit::{self, RedoVerdict, ScaleGuard};

const N: usize = 4;

#[test]
fn t519_g4_norm_by_the_step_scale() {
    let mut g = ScaleGuard::new(2048.0, 256.0, 5, 4).unwrap();
    let a = g.after_step(2048.0 * N as f32 * 0.5, 2.0, N);
    assert_eq!(a.s_step, 2048.0);
    assert_eq!(a.norm, 0.5);
    assert_eq!(a.verdict, RedoVerdict::Apply { next_s: 2048.0 });
    let r = g.after_step(f32::NAN, 2.0, N);
    assert!(r.norm.is_nan());
    assert_eq!(r.s_step, 2048.0);
    assert_eq!(r.verdict, RedoVerdict::Redo { s: 1024.0 });
    let b = g.after_step(1024.0 * N as f32 * 0.75, 2.0, N);
    assert_eq!(b.s_step, 1024.0, "G4: S-ul pasului refacut");
    assert_eq!(b.norm, 0.75, "G4: norma pe S-ul pasului, nu 0,375");
    eprintln!(
        "T519 G4: norma dupa refacere {} pe S = {} (pe S-ul de la pornire ar fi {}) (PROCESOR)",
        b.norm,
        b.s_step,
        1024.0 * N as f32 * 0.75 / 2048.0 / N as f32
    );
}

/// 60 norms with three overflows (two of them in a row), `grow_after` = 5.
fn norms() -> Vec<f32> {
    (0..60)
        .map(|i| {
            if [8, 9, 30].contains(&i) {
                f32::NAN
            } else {
                0.5 + i as f32 / 100.0
            }
        })
        .collect()
}

#[test]
fn t519_g5_resume_takes_the_same_path() {
    let base = ScaleGuard::new(2048.0, 256.0, 5, 4).unwrap();
    let mut whole = base;
    let v: Vec<RedoVerdict> = norms().iter().map(|&x| whole.after_norm_redo(x)).collect();
    let mut cut = base;
    let mut applied = 0u32;
    let mut resumes = 0;
    let mut scales = Vec::new();
    for (i, &x) in norms().iter().enumerate() {
        if let RedoVerdict::Apply { .. } = cut.after_norm_redo(x) {
            applied += 1;
            if applied.is_multiple_of(7) {
                let m = cut.meta().unwrap();
                let get = |k: &str| m.iter().find(|(n, _)| *n == k).map(|(_, v)| v.as_str());
                let mut r = ScaleGuard::resumed(
                    base,
                    get(nefinit::META_SCALE),
                    get(nefinit::META_GOOD),
                    get(nefinit::META_REDOS),
                )
                .unwrap();
                assert_eq!(r, cut, "G5: garda reluata = cea neintrerupta, la pasul {i}");
                let rest: Vec<RedoVerdict> = norms()[i + 1..]
                    .iter()
                    .map(|&x| r.after_norm_redo(x))
                    .collect();
                assert_eq!(
                    rest,
                    v[i + 1..].to_vec(),
                    "G5: drumul de dupa reluarea de la {i}"
                );
                scales.push(m[0].1.clone());
                resumes += 1;
            }
        }
    }
    assert!(resumes >= 7);
    assert!(
        scales.iter().any(|s| s != "2048"),
        "G5: un punct scris cu S coborat"
    );
    // missing keys = today's checkpoint
    assert_eq!(ScaleGuard::resumed(base, None, None, None).unwrap(), base);
    // at the ceiling the good count goes past grow_after (first run of this test: refused by mistake, `docs/` §5)
    assert_eq!(
        ScaleGuard::resumed(base, None, Some("9"), None)
            .unwrap()
            .good,
        9
    );
    // refusals
    for (s, g, why) in [
        (Some("1000"), None, "nu e putere a lui 2"),
        (Some("4096"), None, "peste plafon"),
        (
            Some("1024"),
            Some("5"),
            "garda_buni >= grow_after sub plafon",
        ),
        (Some("abc"), None, "nu e numar"),
    ] {
        assert!(ScaleGuard::resumed(base, s, g, None).is_err(), "G5: {why}");
    }
    let mut mid = base;
    mid.after_norm_redo(f32::NAN);
    assert!(mid.meta().is_err(), "G5: punct in mijlocul unei refaceri");
    eprintln!(
        "T519 G5: {resumes} reluari, toate pe acelasi drum; scarile din puncte {scales:?}; garda la capat: {} (PROCESOR)",
        whole.line()
    );
}

#[test]
fn t519_g6_loss_and_flags() {
    let mut g = ScaleGuard::new(2048.0, 256.0, 5, 4).unwrap();
    let j = g.after_step(2048.0 * N as f32, f32::INFINITY, N);
    assert!(j.norm.is_nan());
    assert_eq!(
        j.verdict,
        RedoVerdict::Redo { s: 1024.0 },
        "G6: pierderea infinita"
    );
    assert!(nefinit::guard_flags_ok(true, false).is_err());
    assert!(nefinit::guard_flags_ok(false, true).is_err());
    assert!(nefinit::guard_flags_ok(true, true).is_err());
    nefinit::guard_flags_ok(false, false).unwrap();
    eprintln!(
        "T519 G6: pierdere infinita -> refacere; --doua-locuri / --pas-v10-opt refuzate (PROCESOR)"
    );
}
