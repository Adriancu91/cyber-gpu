//! C-210, centre note 25 Dec 07:51 — T518, PROCESOR (pure host functions, no board model): which head and part of an
//! attention input bias is not finite (`nefinit::qkv_columns`) and the guard that redoes the step at S / 2
//! (`ScaleGuard::after_norm_redo`). Predictions Q1-Q4 and R1-R4 written before the test (`docs/C-210_NAN_VERDICT_A.md`
//! §5b). Nothing here runs on the RTX 3070 Ti.

use gpu_compute::train::{Arch, PER_LAYER};
use nvidia_ga104::nefinit::{self, QkvPattern, RedoVerdict, ScaleGuard, Verdict};

/// Head width 64 as #513 (768 / 12), fewer heads so the test is small.
const A: Arch = Arch {
    vocab: 64,
    ctx: 8,
    n_emb: 256,
    heads: 4,
    layers: 2,
};

fn zeros() -> (Vec<f32>, usize) {
    let specs = A.tensors();
    let total: usize = specs.iter().map(|s| s.elements()).sum();
    let idx = 2 + PER_LAYER + 3; // layer 1, atentie.in_proj_bias
    assert_eq!(specs[idx].name, "straturi.1.atentie.in_proj_bias");
    let off: usize = specs[..idx].iter().map(|s| s.elements()).sum();
    (vec![0.25f32; total], off)
}

#[test]
fn t518_qkv_columns() {
    let (e, d) = (A.n_emb, A.head_dim());
    // Q1: head 3 of layer 1, all its q and k columns, one of them -inf, v clean.
    let (mut g, off) = zeros();
    for part in 0..2 {
        for j in 0..d {
            g[off + part * e + 3 * d + j] = f32::NAN;
        }
    }
    g[off + 3 * d + 5] = f32::NEG_INFINITY;
    let c = nefinit::qkv_columns(&A, &g, 1).unwrap();
    println!("Q1: {}", c.line());
    assert_eq!(
        c.per_head,
        vec![[0, 0, 0], [0, 0, 0], [0, 0, 0], [64, 64, 0]]
    );
    assert_eq!(c.pattern(), QkvPattern::QkOnly);
    assert!(nefinit::qkv_columns(&A, &g, 0).unwrap().pattern() == QkvPattern::Clean);
    // Q2: plus one v column of head 3.
    g[off + 2 * e + 3 * d + 7] = f32::INFINITY;
    let c = nefinit::qkv_columns(&A, &g, 1).unwrap();
    println!("Q2: {}", c.line());
    assert_eq!(c.per_head[3], [64, 64, 1]);
    assert_eq!(c.pattern(), QkvPattern::WithV);
    // Q3: refusals.
    assert!(nefinit::qkv_columns(&A, &g[1..], 1).is_err());
    assert!(nefinit::qkv_columns(&A, &g, 2).is_err());
    // Q4: clean, ASCII.
    let (g, _) = zeros();
    let c = nefinit::qkv_columns(&A, &g, 1).unwrap();
    println!("Q4: {}", c.line());
    assert_eq!(c.pattern(), QkvPattern::Clean);
    for k in [&c, &nefinit::qkv_columns(&A, &g, 0).unwrap()] {
        assert!(k.line().is_ascii());
    }
    println!("T518 Q1 DA Q2 DA Q3 DA Q4 DA (PROCESOR)");
}

#[test]
fn t518_redo_guard() {
    // R1: numbers only at today's ceiling: always Apply, S unchanged.
    let mut g = ScaleGuard::proposed(16_384.0).unwrap();
    for i in 0..5_000 {
        assert_eq!(
            g.after_norm_redo(0.4 + (i % 7) as f32 * 0.01),
            RedoVerdict::Apply { next_s: 16_384.0 }
        );
    }
    assert_eq!(g.skipped, 0);
    // R2: NaN -> redo the same step at S / 2, then Apply; after 2 000 good steps S grows back.
    let mut g = ScaleGuard::proposed(16_384.0).unwrap();
    assert_eq!(
        g.after_norm_redo(f32::NAN),
        RedoVerdict::Redo { s: 8_192.0 }
    );
    assert_eq!(
        g.after_norm_redo(0.57),
        RedoVerdict::Apply { next_s: 8_192.0 }
    );
    for _ in 0..1_998 {
        assert_eq!(
            g.after_norm_redo(0.5),
            RedoVerdict::Apply { next_s: 8_192.0 }
        );
    }
    assert_eq!(
        g.after_norm_redo(0.5),
        RedoVerdict::Apply { next_s: 16_384.0 }
    );
    assert_eq!(g.skipped, 1);
    println!("R2: {}", g.line());
    // R3: five non-finite norms in a row: the fifth stops; at the floor one stops.
    let mut g = ScaleGuard::new(
        16_384.0,
        64.0,
        nefinit::GROW_AFTER,
        nefinit::MAX_SKIPS_IN_A_ROW,
    )
    .unwrap();
    let mut s = 16_384.0;
    for _ in 0..4 {
        s /= 2.0;
        assert_eq!(g.after_norm_redo(f32::INFINITY), RedoVerdict::Redo { s });
    }
    assert_eq!(g.after_norm_redo(f32::NAN), RedoVerdict::Stop);
    let mut g = ScaleGuard::new(1_024.0, 1_024.0, 10, 4).unwrap();
    assert_eq!(g.after_norm_redo(f32::NAN), RedoVerdict::Stop);
    // R4: the skip form (session 498) is unchanged.
    let mut g = ScaleGuard::proposed(16_384.0).unwrap();
    assert_eq!(g.after_norm(f32::NAN), Verdict::Skip { next_s: 8_192.0 });
    println!("T518 R1 DA R2 DA R3 DA R4 DA (PROCESOR)");
}
