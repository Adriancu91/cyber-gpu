//! C-210, centre note 26 Dec 17:10 — T529, CALCUL (pure host functions, no board model): the guard `ScaleGuard`
//! replayed on the sequence the OS measured on the board in night 2 (`cand-857a`, 26 Dec 14:39-17:06, 88 001 ... 117 064,
//! one overflow at 90 290), the cost of the climb back (M = steps under the ceiling) for several `grow_after`, and the
//! resume of a checkpoint with another `grow_after`. Predictions W1-W4 written before the test
//! (`docs/C-210_NOAPTEA2_VERDICT.md` §4, commit d4e5eef). Nothing here runs on the RTX 3070 Ti.

use nvidia_ga104::nefinit::{MAX_SKIPS_IN_A_ROW, RedoVerdict, S_MIN, ScaleGuard};

const CEIL: f32 = 16_384.0;
const FIRST: u32 = 88_001;
const LAST: u32 = 117_064;
const BAD: u32 = 90_290;

/// What the replay saw.
struct Night {
    changes: Vec<(u32, f32)>,
    below_ceiling: u32,
    keys: Vec<(u32, [String; 3])>,
    guard: ScaleGuard,
}

/// The night: every step good except `BAD`, which fails at 16 384, 8 192 and 4 096 and passes at 2 048.
fn replay(grow_after: u32, keys_at: &[u32]) -> Night {
    let mut g = ScaleGuard::new(CEIL, S_MIN, grow_after, MAX_SKIPS_IN_A_ROW).unwrap();
    let (mut changes, mut below, mut keys) = (Vec::new(), 0u32, Vec::new());
    for k in FIRST..=LAST {
        if k == BAD {
            for s in [8_192.0, 4_096.0, 2_048.0] {
                assert_eq!(g.after_norm_redo(f32::NAN), RedoVerdict::Redo { s });
            }
        }
        let step_s = g.s;
        if step_s < CEIL {
            below += 1;
        }
        match g.after_norm_redo(0.44) {
            RedoVerdict::Apply { next_s } => {
                if next_s != step_s {
                    changes.push((k, next_s));
                }
            }
            other => panic!("pasul {k}: asteptam Apply, a iesit {other:?}"),
        }
        if keys_at.contains(&k) {
            let m = g.meta().unwrap();
            keys.push((k, [m[0].1.clone(), m[1].1.clone(), m[2].1.clone()]));
        }
    }
    Night {
        changes,
        below_ceiling: below,
        keys,
        guard: g,
    }
}

fn key(s: &str, good: &str, redos: &str) -> [String; 3] {
    [s.to_string(), good.to_string(), redos.to_string()]
}

#[test]
fn t529_w1_replay_of_night_2() {
    let n = replay(2_000, &[92_000, 96_000, 100_000, LAST]);
    println!("W1: schimbarile lui S: {:?}", n.changes);
    assert_eq!(
        n.changes,
        vec![(92_289, 4_096.0), (94_289, 8_192.0), (96_289, 16_384.0)]
    );
    assert_eq!(
        n.keys,
        vec![
            (92_000, key("2048", "1711", "3")),
            (96_000, key("8192", "1711", "3")),
            (100_000, key("16384", "3711", "3")),
            (LAST, key("16384", "20775", "3")),
        ]
    );
    println!("W1: M = {}", n.below_ceiling);
    assert_eq!(n.below_ceiling, 6_000);
    let line = n.guard.line();
    println!("W1: {line}");
    assert!(line.contains("pasi sariti 3 (la rand acum 0); 20775 pasi buni"));
}

#[test]
fn t529_w2_cost_of_the_climb() {
    let n_steps = LAST - FIRST + 1;
    assert_eq!(n_steps, 29_064);
    let bound = n_steps / 10;
    for (g, m_want, ok_want) in [
        (2_000, 6_000, false),
        (1_000, 3_000, false),
        (968, 2_904, true),
        (969, 2_907, false),
        (500, 1_500, true),
        (250, 750, true),
        (100, 300, true),
    ] {
        let m = replay(g, &[]).below_ceiling;
        println!("W2: G {g}: M = {m}, M <= {bound}: {}", m <= bound);
        assert_eq!(m, m_want);
        assert_eq!(m <= bound, ok_want);
    }
}

#[test]
fn t529_w3_night_2_with_grow_after_250() {
    let n = replay(250, &[]);
    println!("W3: schimbarile lui S: {:?}", n.changes);
    assert_eq!(
        n.changes,
        vec![(90_539, 4_096.0), (90_789, 8_192.0), (91_039, 16_384.0)]
    );
    assert_eq!(n.below_ceiling, 750);
    let line = n.guard.line();
    println!("W3: {line}");
    assert!(line.contains(
        "pasi sariti 3 (la rand acum 0); 26025 pasi buni de la ultima schimbare (creste la 250)"
    ));
}

#[test]
fn t529_w4_resume_with_another_grow_after() {
    let base = ScaleGuard::new(CEIL, S_MIN, 250, MAX_SKIPS_IN_A_ROW).unwrap();
    // A point written during the climb with G = 2 000 cannot be taken with G = 250.
    let climbing = ScaleGuard::resumed(base, Some("2048"), Some("1711"), Some("3"));
    println!("W4: punctul 92000 cu G 250: {:?}", climbing.as_ref().err());
    assert!(climbing.is_err());
    // Today's last point is at the ceiling: taken with any G.
    let g = ScaleGuard::resumed(base, Some("16384"), Some("20775"), Some("3")).unwrap();
    println!("W4: punctul 117064 cu G 250: {}", g.line());
    assert_eq!(g.s, CEIL);
    assert_eq!((g.good, g.skipped, g.grow_after), (20_775, 3, 250));
}
