//! T459 (CALCUL, written BEFORE any number of the long run or of the cause probe): C-192 nr. 2 / SG-1 — the reading of
//! the long witness / F7 run (rule LL-1 … LL-3 of `docs/C-173_ATENTIA_PROPRIE_PLAN.md` §29.3, read as in §30.1), of the
//! cause probe (the gradient norm per group of weights, §30.2) and of "dO near the subnormals" (§30.3).
//!
//! Every number below is INVENTED to sit on one side of a written threshold; none is a board result. The tests only
//! fix that the code applies the rules exactly as they were written before the numbers.

use gpu_compute::train::Arch;
use nvidia_ga104::f7_long::{
    Cause, GroupKind, LL_STEPS, LongRefusal, f16_small_share, f32_small_share_as_f16, grad_groups,
    group_norms, group_sumsq, judge_cause, judge_long, packed_offsets, parse_group_norms,
    parse_long_rows, report_cause, report_long, sqrt64,
};
use nvidia_ga104::kronos_speed::{K513_CONTEXT, K513_LAYERS, K513_SHAPE, K513_VOCAB};

const K513: Arch = Arch {
    vocab: K513_VOCAB,
    ctx: K513_CONTEXT,
    n_emb: K513_SHAPE.e,
    heads: K513_SHAPE.heads,
    layers: K513_LAYERS,
};

/// An invented witness: a loss that falls from 9.7 towards 4 with a small wiggle, norms around 2.6.
fn witness(n: usize) -> (Vec<f64>, Vec<f64>) {
    let loss = (0..n)
        .map(|i| 4.0 + 5.7 / (1.0 + i as f64 / 60.0) + 0.01 * ((i * 7 % 13) as f64 - 6.0) / 6.0)
        .collect();
    let norm = (0..n)
        .map(|i| 2.6 + 0.2 * ((i * 5 % 11) as f64 - 5.0) / 5.0)
        .collect();
    (loss, norm)
}

#[test]
fn t459a_identical_rows_pass() {
    let (l, n) = witness(LL_STEPS);
    let v = judge_long(&l, &n, &l, &n).unwrap();
    assert!(v.ok(), "{v:?}");
    assert_eq!(v.ll1_rel, 0.0);
    assert_eq!(v.ll2_worst, 0.0);
    assert_eq!(v.ll3_median, 1.0);
    assert!(v.ll3_out_steps.is_empty());
    assert_eq!(v.max_out(), 20);
    let r = report_long(&v);
    assert!(r.last().unwrap().contains("TRECE"), "{r:?}");
}

#[test]
fn t459b_ll1_threshold() {
    let (l, n) = witness(LL_STEPS);
    // F7 higher by 1.05 % on steps 751–1000 only (LL-2 sees at most 1.05 % < 2 %): LL-1 fails.
    let f: Vec<f64> = l
        .iter()
        .enumerate()
        .map(|(i, x)| if i >= 750 { x * 1.0105 } else { *x })
        .collect();
    let v = judge_long(&l, &n, &f, &n).unwrap();
    assert!(!v.ll1_ok && v.ll2_ok && v.ll3_ok && !v.ok(), "{v:?}");
    assert!((v.ll1_rel - 0.0105).abs() < 1e-12);
    // 0.95 %: passes.
    let f: Vec<f64> = l
        .iter()
        .enumerate()
        .map(|(i, x)| if i >= 750 { x * 1.0095 } else { *x })
        .collect();
    let v = judge_long(&l, &n, &f, &n).unwrap();
    assert!(v.ok(), "{v:?}");
    // Lower losses count the same way (|F7 − M|): 1.05 % lower also fails LL-1.
    let f: Vec<f64> = l
        .iter()
        .enumerate()
        .map(|(i, x)| if i >= 750 { x * 0.9895 } else { *x })
        .collect();
    assert!(!judge_long(&l, &n, &f, &n).unwrap().ll1_ok);
}

#[test]
fn t459c_ll2_moving_average() {
    let (l, n) = witness(LL_STEPS);
    // +3 % on steps 100–149: the window 100..=149 is the worst one, +3 % > 2 %.
    let f: Vec<f64> = l
        .iter()
        .enumerate()
        .map(|(i, x)| if (99..149).contains(&i) { x * 1.03 } else { *x })
        .collect();
    let v = judge_long(&l, &n, &f, &n).unwrap();
    assert!(v.ll1_ok && !v.ll2_ok && v.ll3_ok, "{v:?}");
    assert_eq!(v.ll2_worst_step, 149);
    assert!((v.ll2_worst - 0.03).abs() < 1e-12);
    // The same +3 % on steps 1–50 only: the first window checked ends at step 51 and holds 49 of the 50 high steps —
    // still above 2 % (the rule checks every window after step 50, including the one ending at 51).
    let f: Vec<f64> = l
        .iter()
        .enumerate()
        .map(|(i, x)| if i < 50 { x * 1.03 } else { *x })
        .collect();
    let v = judge_long(&l, &n, &f, &n).unwrap();
    assert!(!v.ll2_ok && v.ll2_worst_step == 51, "{v:?}");
    // A single high step (+50 %) moves a 50-step average by ~1 %: LL-2 holds; LL-3 is not touched (norms equal).
    let mut f = l.clone();
    f[400] *= 1.5;
    let v = judge_long(&l, &n, &f, &n).unwrap();
    assert!(v.ll2_ok, "{v:?}");
}

#[test]
fn t459d_ll3_norms() {
    let (l, n) = witness(LL_STEPS);
    let with_out = |k: usize| {
        let mut f = n.clone();
        for j in 0..k {
            f[3 + 40 * j] *= 1.0987; // the +9.87 % of os-630 step 4, repeated
        }
        f
    };
    let v = judge_long(&l, &n, &l, &with_out(20)).unwrap();
    assert!(v.ll3_ok && v.ok(), "{v:?}");
    assert_eq!(v.ll3_out_steps.len(), 20);
    assert_eq!(v.ll3_out_steps[0], 4);
    let v = judge_long(&l, &n, &l, &with_out(21)).unwrap();
    assert!(!v.ll3_ok && !v.ok(), "{v:?}");
    // 4.9 % on every step: no step out, median inside → LL-3 holds.
    let f: Vec<f64> = n.iter().map(|x| x * 1.049).collect();
    let v = judge_long(&l, &n, &l, &f).unwrap();
    assert!(v.ll3_ok && v.ll3_out_steps.is_empty(), "{v:?}");
    // A median of 1.06 (every step out as well): fails.
    let f: Vec<f64> = n.iter().map(|x| x * 1.06).collect();
    let v = judge_long(&l, &n, &l, &f).unwrap();
    assert!(!v.ll3_ok && (v.ll3_median - 1.06).abs() < 1e-12);
}

#[test]
fn t459e_refusals_and_nan() {
    let (l, n) = witness(LL_STEPS);
    // The 10 steps of today's rows (os-630) cannot be judged by the long rule.
    let (l10, n10) = witness(10);
    assert_eq!(
        judge_long(&l10, &n10, &l10, &n10),
        Err(LongRefusal::TooShort(10))
    );
    assert_eq!(
        judge_long(&l[..999], &n[..999], &l[..999], &n[..999]),
        Err(LongRefusal::TooShort(999))
    );
    assert_eq!(judge_long(&l, &n, &l[..999], &n), Err(LongRefusal::Lengths));
    let mut f = l.clone();
    f[500] = f64::NAN;
    let v = judge_long(&l, &n, &f, &n).unwrap();
    assert!(!v.finite && !v.ok() && !v.ll1_ok && !v.ll2_ok && !v.ll3_ok);
    assert!(report_long(&v)[0].contains("PICĂ"));
    let mut fnorm = n.clone();
    fnorm[7] = f64::INFINITY;
    assert!(!judge_long(&l, &n, &l, &fnorm).unwrap().ok());
}

#[test]
fn t459f_groups_of_k513() {
    let off = packed_offsets(&K513);
    let groups = grad_groups(&K513, &off).unwrap();
    // emb_token, emb_pozitie, 6 groups × 12 layers, the final ln.
    assert_eq!(groups.len(), 2 + 6 * 12 + 1);
    let total: usize = K513.tensors().iter().map(|t| t.elements()).sum();
    assert_eq!(groups.iter().map(|g| g.count()).sum::<usize>(), total);
    // Packed: every group is one range, and the ranges tile the buffer in order.
    let mut at = 0;
    for g in &groups {
        assert_eq!(g.ranges.len(), 1, "{}", g.name());
        assert_eq!(g.ranges[0].0, at);
        at += g.ranges[0].1;
    }
    assert_eq!(at, total);
    let c = 768;
    let qkv5 = groups.iter().find(|g| g.name() == "s5.qkv").unwrap();
    assert_eq!(qkv5.count(), 3 * c * c + 3 * c);
    assert_eq!(qkv5.kind, GroupKind::Qkv);
    assert_eq!(groups[0].name(), "emb_token");
    assert_eq!(groups[0].count(), 16_384 * c);
    assert_eq!(groups.last().unwrap().name(), "ln");
    // GPU addresses for `gnorm`: g + 4 · first.
    let vas = qkv5.vas(0x10_0000_0000);
    assert_eq!(
        vas,
        vec![(0x10_0000_0000 + 4 * qkv5.ranges[0].0 as u64, qkv5.count())]
    );
    // Offsets with a gap (alignment) inside a group give two ranges; a short `off` is refused.
    let mut gap = off.clone();
    for o in gap.iter_mut().skip(3) {
        *o += 64;
    }
    let gg = grad_groups(&K513, &gap).unwrap();
    assert_eq!(gg[2].name(), "s0.ln1");
    assert_eq!(gg[2].ranges.len(), 2);
    assert!(grad_groups(&K513, &off[..10]).is_none());
}

#[test]
fn t459g_group_norms_on_cpu() {
    let mic = gpu_compute::train::MIC;
    let off = packed_offsets(&mic);
    let groups = grad_groups(&mic, &off).unwrap();
    let total: usize = mic.tensors().iter().map(|t| t.elements()).sum();
    let grads: Vec<f32> = (0..total)
        .map(|i| ((i * 2_654_435_761usize % 1_000) as f32 - 500.0) * 1e-4)
        .collect();
    let sq = group_sumsq(&grads, &groups).unwrap();
    let all: f64 = grads.iter().map(|x| (*x as f64) * (*x as f64)).sum();
    assert!((sq.iter().sum::<f64>() - all).abs() <= 1e-12 * all);
    let norms = group_norms(&grads, &groups).unwrap();
    for (s, n) in sq.iter().zip(&norms) {
        assert!((n * n - s).abs() <= 1e-12 * s.max(1e-300));
    }
    assert!(group_sumsq(&grads[..total - 1], &groups).is_none());
    for x in [0.0, 1e-300, 2.25, 1e300, 0.5] {
        let r = sqrt64(x);
        assert!((r * r - x).abs() <= 4.0 * f64::EPSILON * x, "{x} {r}");
    }
}

/// Invented group norms: all 1.0 except the ones changed by `set`.
fn norms_with(groups: &[nvidia_ga104::f7_long::GradGroup], set: &[(&str, f64)]) -> Vec<f64> {
    groups
        .iter()
        .map(|g| {
            set.iter()
                .find(|(n, _)| *n == g.name())
                .map_or(1.0, |(_, v)| *v)
        })
        .collect()
}

#[test]
fn t459h_cause_reading() {
    let groups = grad_groups(&K513, &packed_offsets(&K513)).unwrap();
    let m = norms_with(&groups, &[]);
    // The I2 / I3 shape: layer 7's qkv +9 %, everything below it +3 %, above it within 0.5 %.
    let mut set: Vec<(String, f64)> = vec![("s7.qkv".into(), 1.09), ("s7.ln1".into(), 1.03)];
    for l in 0..7 {
        for k in ["ln1", "qkv", "out", "ln2", "fc", "proj"] {
            set.push((format!("s{l}.{k}"), 1.03));
        }
    }
    set.push(("emb_pozitie".into(), 1.03));
    set.push(("s9.fc".into(), 1.004));
    set.push(("emb_token".into(), 1.2)); // the tied head: localizes nothing, not in the share
    let set_ref: Vec<(&str, f64)> = set.iter().map(|(n, v)| (n.as_str(), *v)).collect();
    let f = norms_with(&groups, &set_ref);
    let v = judge_cause(&groups, &m, &f).unwrap();
    assert_eq!(v.cause, Cause::Attention { layer: 7 });
    assert!(v.share_at_or_below > 0.99, "{}", v.share_at_or_below);
    let r = report_cause(4, &groups, &v);
    assert!(r[0].contains("Atenție(s7)"), "{r:?}");
    assert!(r[2].contains("s7.qkv +9.00 %"), "{r:?}");
    // The first deviating group of the top layer is proj → another group, not the attention backward.
    let f = norms_with(&groups, &[("s11.proj", 1.02), ("s3.qkv", 1.10)]);
    let v = judge_cause(&groups, &m, &f).unwrap();
    assert_eq!(
        v.cause,
        Cause::Other {
            layer: Some(11),
            kind: GroupKind::Proj
        }
    );
    // In the source layer, `out` comes before qkv along the backward pass.
    let f = norms_with(&groups, &[("s4.out", 1.02), ("s4.qkv", 1.10)]);
    assert_eq!(
        judge_cause(&groups, &m, &f).unwrap().cause,
        Cause::Other {
            layer: Some(4),
            kind: GroupKind::Out
        }
    );
    // Everything within 1 %, emb_token far off: nothing.
    let f = norms_with(
        &groups,
        &[("s2.qkv", 1.0099), ("s6.fc", 0.995), ("emb_token", 1.5)],
    );
    let v = judge_cause(&groups, &m, &f).unwrap();
    assert_eq!(v.cause, Cause::Nothing);
    assert_eq!(v.share_at_or_below, 0.0);
    // The final LayerNorm first.
    let f = norms_with(&groups, &[("ln", 0.97), ("s0.qkv", 1.2)]);
    assert_eq!(
        judge_cause(&groups, &m, &f).unwrap().cause,
        Cause::Other {
            layer: None,
            kind: GroupKind::LnFinal
        }
    );
    // Refusals: wrong length, negative or NaN norm.
    assert!(judge_cause(&groups, &m[1..], &f[1..]).is_none());
    let mut bad = f.clone();
    bad[5] = f64::NAN;
    assert!(judge_cause(&groups, &m, &bad).is_none());
    // A zero witness norm with a non-zero F7 norm deviates.
    let mut m0 = m.clone();
    let i = groups.iter().position(|g| g.name() == "s1.qkv").unwrap();
    m0[i] = 0.0;
    assert_eq!(
        judge_cause(&groups, &m0, &m).unwrap().cause,
        Cause::Attention { layer: 1 }
    );
}

#[test]
fn t459i_f16_classes() {
    let s = f16_small_share(&[
        0x0000, 0x8000, 0x0001, 0x83ff, 0x0400, 0x3c00, 0x7c00, 0xfe00,
    ]);
    assert_eq!((s.zeros, s.subnormal, s.normal, s.nonfinite), (2, 2, 2, 2));
    assert_eq!(s.nonzero(), 6);
    assert!(s.signal());
    // 1 subnormal in 100 non-zero: exactly 1 % → signal; in 101 → no signal.
    let mut b = vec![0x3c00u16; 99];
    b.push(0x0001);
    assert!(f16_small_share(&b).signal());
    b.push(0x3c00);
    assert!(!f16_small_share(&b).signal());
    assert!(!f16_small_share(&[0, 0, 0x3c00]).signal());
    // f32 seen as f16 after the scale: 2^-14 is the smallest normal; 2^-25 and below round to 0; 65 520 → Inf.
    let s = f32_small_share_as_f16(
        &[6.103_515_6e-5, 6.0e-5, 2.0e-8, 0.0, 70_000.0, 1.0, f32::NAN],
        1.0,
    );
    assert_eq!((s.zeros, s.subnormal, s.normal, s.nonfinite), (2, 1, 2, 2));
    // The scale moves values out of the subnormal range: 1e-8 · 16 384 = 1.6e-4 (normal).
    assert_eq!(f32_small_share_as_f16(&[1e-8], 16_384.0).normal, 1);
}

#[test]
fn t459j_proposed_lines() {
    let (l, n) = witness(3);
    let text = format!(
        "[ 1.0] alt rand\n  pas-lung 1: pierderea {} norma {}\npas-lung 2: pierderea {} norma {}\npas-lung 3: pierderea {} norma {}\n",
        l[0], n[0], l[1], n[1], l[2], n[2]
    );
    let (pl, pn) = parse_long_rows(&text).unwrap();
    assert_eq!((pl, pn), (l.clone(), n.clone()));
    assert!(parse_long_rows("pas-lung 2: pierderea 1 norma 2").is_none());
    assert!(parse_long_rows("pas-lung 1: pierderea x norma 2").is_none());
    assert!(parse_long_rows("nimic").is_none());
    let mic = gpu_compute::train::MIC;
    let groups = grad_groups(&mic, &packed_offsets(&mic)).unwrap();
    let vals: Vec<f64> = (0..groups.len()).map(|i| 0.5 + i as f64).collect();
    let line: Vec<String> = groups
        .iter()
        .zip(&vals)
        .map(|(g, v)| format!("{} {v}", g.name()))
        .collect();
    let text = format!("x\nnorme-grupuri pas 4: {}\n", line.join(" "));
    assert_eq!(parse_group_norms(&text, 4, &groups).unwrap(), vals);
    assert!(parse_group_norms(&text, 5, &groups).is_none());
    let short = format!("norme-grupuri pas 4: {}", line[..line.len() - 1].join(" "));
    assert!(parse_group_norms(&short, 4, &groups).is_none());
}
