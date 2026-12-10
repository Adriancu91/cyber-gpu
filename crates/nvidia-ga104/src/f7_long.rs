//! C-192 nr. 2 / SG-1 (the F7 package): the reading of the long witness / F7 run and of the cause probe, fixed in code
//! BEFORE any number from the board (`docs/C-173_ATENTIA_PROPRIE_PLAN.md` §29.3 and §30, written before this file).
//!
//! - [`judge_long`]: rule LL-1 … LL-3 of §29.3, unchanged, with the exact reading of §30.1;
//! - [`grad_groups`] / [`group_sumsq`] / [`judge_cause`]: the gradient norm per group of weights at one step, in the witness
//!   and in the F7 row, and the reading of §30.2 (where the deviation starts along the backward pass);
//! - [`f16_small_share`]: §30.3, how many f16 values of a buffer are zero / subnormal / normal (information only);
//! - [`parse_long_rows`] / [`parse_group_norms`]: the lines proposed to the OS in
//!   `integration/cyber-universe/C-192_F7_pachet.md` (if the OS prints another format, only these two change).
//!
//! Pure arithmetic on numbers the caller read from a report or from a buffer: nothing here touches (or simulates) the
//! board, and no rule here may change after the numbers are seen.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use gpu_compute::train::{Arch, PER_LAYER};

// ------------------------------------------------------------------------------------------------ the long run (b)

/// LL-1: the mean loss over steps [`LL1_FROM`] ..= [`LL_STEPS`], |F7 − M| / M at most this.
pub const LL1_TOL: f64 = 0.01;
/// LL-1: first step of the averaged range (steps counted from 1).
pub const LL1_FROM: usize = 751;
/// The run length the rule was written for; fewer steps cannot be judged.
pub const LL_STEPS: usize = 1_000;
/// LL-2: the 50-step moving average of the F7 loss may exceed the witness's by at most this (relative).
pub const LL2_TOL: f64 = 0.02;
/// LL-2: the window of the moving average (steps s − 49 ..= s), checked for every s after it.
pub const LL2_WINDOW: usize = 50;
/// LL-3: the median of norm_F7 / norm_M must be in [1 − band, 1 + band]; a step is "out" if |ratio − 1| > band.
pub const LL3_BAND: f64 = 0.05;
/// LL-3: at most this many "out" steps per [`LL_STEPS`] steps.
pub const LL3_MAX_OUT: usize = 20;

/// Why two long rows cannot be judged at all (this is not a verdict: nothing passes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LongRefusal {
    /// The four series do not have the same length.
    Lengths,
    /// Fewer than [`LL_STEPS`] steps.
    TooShort(usize),
}

/// The verdict of §29.3 on one witness / F7 pair (steps counted from 1).
#[derive(Clone, Debug, PartialEq)]
pub struct LongVerdict {
    pub steps: usize,
    /// No NaN / Inf in any of the four series (part of LL-3). If false, LL-1 and LL-2 are not computed and fail.
    pub finite: bool,
    /// LL-1: |mean F7 − mean M| / mean M over steps 751–1 000.
    pub ll1_rel: f64,
    pub ll1_ok: bool,
    /// LL-2: the largest MA_F7(s) / MA_M(s) − 1 over s = 51 … steps, and where.
    pub ll2_worst: f64,
    pub ll2_worst_step: usize,
    pub ll2_ok: bool,
    /// LL-3: the median of norm_F7 / norm_M.
    pub ll3_median: f64,
    /// LL-3: the steps with |norm_F7 / norm_M − 1| > [`LL3_BAND`] (these are the steps for the cause probe, §30.2).
    pub ll3_out_steps: Vec<usize>,
    pub ll3_ok: bool,
}

impl LongVerdict {
    /// §29.3: F7 "learns the same" only if LL-1, LL-2 and LL-3 all hold.
    pub fn ok(&self) -> bool {
        self.finite && self.ll1_ok && self.ll2_ok && self.ll3_ok
    }

    /// The allowed number of "out" steps for this run length: 20 per 1 000 (proportional, rounded down, above 1 000).
    pub fn max_out(&self) -> usize {
        LL3_MAX_OUT * self.steps / LL_STEPS
    }
}

fn abs(x: f64) -> f64 {
    if x < 0.0 { -x } else { x }
}

fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / xs.len() as f64
}

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
    let n = xs.len();
    if n % 2 == 1 {
        xs[n / 2]
    } else {
        (xs[n / 2 - 1] + xs[n / 2]) / 2.0
    }
}

/// §29.3 / §30.1 on the per-step losses and norms (before clipping) of the witness (`m_*`) and of the F7 row (`f_*`).
pub fn judge_long(
    m_loss: &[f64],
    m_norm: &[f64],
    f_loss: &[f64],
    f_norm: &[f64],
) -> Result<LongVerdict, LongRefusal> {
    let n = m_loss.len();
    if m_norm.len() != n || f_loss.len() != n || f_norm.len() != n {
        return Err(LongRefusal::Lengths);
    }
    if n < LL_STEPS {
        return Err(LongRefusal::TooShort(n));
    }
    let finite = [m_loss, m_norm, f_loss, f_norm]
        .iter()
        .all(|s| s.iter().all(|x| x.is_finite()))
        && m_loss.iter().all(|x| *x > 0.0)
        && m_norm.iter().all(|x| *x > 0.0);
    let mut v = LongVerdict {
        steps: n,
        finite,
        ll1_rel: f64::NAN,
        ll1_ok: false,
        ll2_worst: f64::NAN,
        ll2_worst_step: 0,
        ll2_ok: false,
        ll3_median: f64::NAN,
        ll3_out_steps: Vec::new(),
        ll3_ok: false,
    };
    if !finite {
        return Ok(v);
    }
    // LL-1: steps 751..=1000 are indices 750..1000.
    let (mm, mf) = (
        mean(&m_loss[LL1_FROM - 1..LL_STEPS]),
        mean(&f_loss[LL1_FROM - 1..LL_STEPS]),
    );
    v.ll1_rel = abs(mf - mm) / mm;
    v.ll1_ok = v.ll1_rel <= LL1_TOL;
    // LL-2: windows ending at step s = 51 ..= n (index e = s - 1, window e-49 ..= e).
    let mut worst = f64::NEG_INFINITY;
    let mut worst_step = 0;
    for e in LL2_WINDOW..n {
        let w = &m_loss[e + 1 - LL2_WINDOW..=e];
        let f = &f_loss[e + 1 - LL2_WINDOW..=e];
        let d = mean(f) / mean(w) - 1.0;
        if d > worst {
            worst = d;
            worst_step = e + 1;
        }
    }
    v.ll2_worst = worst;
    v.ll2_worst_step = worst_step;
    v.ll2_ok = worst <= LL2_TOL;
    // LL-3.
    let ratios: Vec<f64> = m_norm.iter().zip(f_norm).map(|(m, f)| f / m).collect();
    v.ll3_out_steps = ratios
        .iter()
        .enumerate()
        .filter(|(_, r)| abs(**r - 1.0) > LL3_BAND)
        .map(|(i, _)| i + 1)
        .collect();
    v.ll3_median = median(ratios);
    v.ll3_ok = abs(v.ll3_median - 1.0) <= LL3_BAND && v.ll3_out_steps.len() <= v.max_out();
    Ok(v)
}

/// The report lines of a long verdict, in Romanian, for the hub.
pub fn report_long(v: &LongVerdict) -> Vec<String> {
    let mut out = Vec::new();
    let da = |b: bool| if b { "TRECE" } else { "PICĂ" };
    if !v.finite {
        out.push(format!(
            "LL-3 PICĂ: NaN / Inf sau o pierdere / normă ≤ 0 în {} pași",
            v.steps
        ));
        out.push(String::from("verdict: F7 rămâne oprit"));
        return out;
    }
    out.push(format!(
        "LL-1 {}: media pierderii pe pașii 751–1000, |F7 − M| / M = {:.4} % (prag 1 %)",
        da(v.ll1_ok),
        v.ll1_rel * 100.0
    ));
    out.push(format!(
        "LL-2 {}: cel mai mare MA50_F7 / MA50_M − 1 = {:+.4} % la pasul {} (prag +2 %)",
        da(v.ll2_ok),
        v.ll2_worst * 100.0,
        v.ll2_worst_step
    ));
    out.push(format!(
        "LL-3 {}: mediana normelor F7 / M = {:.4}, pași ieșiți din ±5 %: {} (cel mult {})",
        da(v.ll3_ok),
        v.ll3_median,
        v.ll3_out_steps.len(),
        v.max_out()
    ));
    out.push(String::from(if v.ok() {
        "verdict: proba lungă TRECE (condiția (b) din SG-1)"
    } else {
        "verdict: proba lungă PICĂ — F7 rămâne oprit"
    }));
    out
}

// ------------------------------------------------------------------------------------------------ the cause probe (a)

/// A group of weights whose gradient norm the cause probe compares (§30.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupKind {
    /// `emb_token.weight` — also the tied head, so it localizes nothing.
    EmbToken,
    /// `emb_pozitie.weight`.
    EmbPos,
    Ln1,
    /// `atentie.in_proj_weight` + `in_proj_bias`: the gradient written from the attention backward's dQKV.
    Qkv,
    /// `atentie.out_proj.*`.
    Out,
    Ln2,
    /// `mlp.0.*`.
    Fc,
    /// `mlp.2.*`.
    Proj,
    /// The final `ln.*`.
    LnFinal,
}

impl GroupKind {
    fn short(self) -> &'static str {
        match self {
            GroupKind::EmbToken => "emb_token",
            GroupKind::EmbPos => "emb_pozitie",
            GroupKind::Ln1 => "ln1",
            GroupKind::Qkv => "qkv",
            GroupKind::Out => "out",
            GroupKind::Ln2 => "ln2",
            GroupKind::Fc => "fc",
            GroupKind::Proj => "proj",
            GroupKind::LnFinal => "ln",
        }
    }
}

/// The order of a layer's groups along the backward pass (§30.2).
pub const BACKWARD_ORDER: [GroupKind; 6] = [
    GroupKind::Proj,
    GroupKind::Fc,
    GroupKind::Ln2,
    GroupKind::Out,
    GroupKind::Qkv,
    GroupKind::Ln1,
];

/// One group: its kind, its layer (none for the embeddings and the final LayerNorm) and its element ranges
/// `(first, count)` in the flat gradient buffer (`named_parameters()` order).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GradGroup {
    pub kind: GroupKind,
    pub layer: Option<usize>,
    pub ranges: Vec<(usize, usize)>,
}

impl GradGroup {
    /// The name used in the report lines: `s3.qkv`, `emb_token`, `ln`.
    pub fn name(&self) -> String {
        match self.layer {
            Some(l) => format!("s{l}.{}", self.kind.short()),
            None => String::from(self.kind.short()),
        }
    }

    /// Elements in the group.
    pub fn count(&self) -> usize {
        self.ranges.iter().map(|r| r.1).sum()
    }

    /// The `(GPU virtual address, f32 count)` ranges of the group in a gradient buffer at `g` (for `gnorm`).
    pub fn vas(&self, g: u64) -> Vec<(u64, usize)> {
        self.ranges
            .iter()
            .map(|&(first, count)| (g + 4 * first as u64, count))
            .collect()
    }
}

/// The kind of tensor `i` inside a layer block (the `LAYER_NAMES` order of `gpu_compute::train`).
fn layer_kind(i: usize) -> GroupKind {
    match i {
        0 | 1 => GroupKind::Ln1,
        2 | 3 => GroupKind::Qkv,
        4 | 5 => GroupKind::Out,
        6 | 7 => GroupKind::Ln2,
        8 | 9 => GroupKind::Fc,
        _ => GroupKind::Proj,
    }
}

/// The groups of `arch`, with the tensor offsets `off` (elements, `named_parameters()` order — `Plan::off`; at least
/// one entry per tensor). Neighbouring tensors of a group become one range when they touch. `None` if `off` is too short.
pub fn grad_groups(arch: &Arch, off: &[usize]) -> Option<Vec<GradGroup>> {
    let specs = arch.tensors();
    if off.len() < specs.len() {
        return None;
    }
    let mut out: Vec<GradGroup> = Vec::new();
    for (i, s) in specs.iter().enumerate() {
        let (kind, layer) = if i == 0 {
            (GroupKind::EmbToken, None)
        } else if i == 1 {
            (GroupKind::EmbPos, None)
        } else if i >= 2 + PER_LAYER * arch.layers {
            (GroupKind::LnFinal, None)
        } else {
            let k = i - 2;
            (layer_kind(k % PER_LAYER), Some(k / PER_LAYER))
        };
        let range = (off[i], s.elements());
        match out.last_mut() {
            Some(g) if g.kind == kind && g.layer == layer => {
                let last = g.ranges.last_mut().expect("a group has a range");
                if last.0 + last.1 == range.0 {
                    last.1 += range.1;
                } else {
                    g.ranges.push(range);
                }
            }
            _ => out.push(GradGroup {
                kind,
                layer,
                ranges: alloc::vec![range],
            }),
        }
    }
    Some(out)
}

/// The tensor offsets of a buffer with the tensors one after the other, no padding (for tests and CPU copies).
pub fn packed_offsets(arch: &Arch) -> Vec<usize> {
    let mut at = 0;
    let mut out = Vec::new();
    for s in arch.tensors() {
        out.push(at);
        at += s.elements();
    }
    out
}

/// Σ x² of every group, in f64, from a CPU copy of the gradient buffer. `None` if a range is outside `grads`.
pub fn group_sumsq(grads: &[f32], groups: &[GradGroup]) -> Option<Vec<f64>> {
    let mut out = Vec::with_capacity(groups.len());
    for g in groups {
        let mut s = 0.0f64;
        for &(first, count) in &g.ranges {
            for x in grads.get(first..first.checked_add(count)?)? {
                let x = *x as f64;
                s += x * x;
            }
        }
        out.push(s);
    }
    Some(out)
}

/// √x in f64 (no libm in `no_std`): Newton from a power-of-two start, correct to the last bits for x ≥ 0.
pub fn sqrt64(x: f64) -> f64 {
    if x.is_nan() || x <= 0.0 || x.is_infinite() {
        return if x == 0.0 { 0.0 } else { f64::NAN };
    }
    let mut r = if x >= 1.0 { x } else { 1.0 };
    for _ in 0..2_000 {
        let n = 0.5 * (r + x / r);
        if n >= r {
            break;
        }
        r = n;
    }
    r
}

/// The group norms from [`group_sumsq`].
pub fn group_norms(grads: &[f32], groups: &[GradGroup]) -> Option<Vec<f64>> {
    Some(
        group_sumsq(grads, groups)?
            .into_iter()
            .map(sqrt64)
            .collect(),
    )
}

/// §30.2: a group deviates if |n_F7 / n_M − 1| > this.
pub const CAUSE_DEV: f64 = 0.01;

/// Where the deviation starts along the backward pass (§30.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cause {
    /// The first deviating group is the qkv of layer `layer`: the deviation starts in that layer's attention backward
    /// (I2 or I3; this probe does not tell them apart).
    Attention { layer: usize },
    /// The first deviating group is another one (layer `None` = the final LayerNorm).
    Other {
        layer: Option<usize>,
        kind: GroupKind,
    },
    /// No layer group (nor the final LayerNorm) deviates by more than [`CAUSE_DEV`].
    Nothing,
}

/// The cause probe at one step.
#[derive(Clone, Debug, PartialEq)]
pub struct CauseVerdict {
    pub cause: Cause,
    /// n_F7 / n_M per group (same order as the groups; +∞ if the witness norm is 0 and F7's is not, 1 if both are 0).
    pub ratios: Vec<f64>,
    /// The part of Σ |n_F7² − n_M²| (over every group but `emb_token`, which also holds the tied head) that sits in the
    /// source layer and below it (the lower layers and `emb_pozitie`). 0 for [`Cause::Nothing`]; 1 for a source in the final
    /// LayerNorm.
    pub share_at_or_below: f64,
}

fn deviates(r: f64) -> bool {
    r.is_nan() || abs(r - 1.0) > CAUSE_DEV
}

/// §30.2 on the group norms of the witness (`m`) and of the F7 row (`f`) at the same step. `None` if the lengths do not
/// match the groups or a norm is negative / not finite.
pub fn judge_cause(groups: &[GradGroup], m: &[f64], f: &[f64]) -> Option<CauseVerdict> {
    if m.len() != groups.len() || f.len() != groups.len() {
        return None;
    }
    if m.iter().chain(f).any(|x| !x.is_finite() || *x < 0.0) {
        return None;
    }
    let ratios: Vec<f64> = m
        .iter()
        .zip(f)
        .map(|(m, f)| {
            if *m == 0.0 {
                if *f == 0.0 { 1.0 } else { f64::INFINITY }
            } else {
                f / m
            }
        })
        .collect();
    let find = |kind: GroupKind, layer: Option<usize>| {
        groups
            .iter()
            .position(|g| g.kind == kind && g.layer == layer)
    };
    let layers = groups
        .iter()
        .filter_map(|g| g.layer)
        .max()
        .map_or(0, |l| l + 1);
    // Walk the backward pass: the final LayerNorm, then the layers from the last one, each in BACKWARD_ORDER.
    let mut cause = Cause::Nothing;
    if let Some(i) = find(GroupKind::LnFinal, None)
        && deviates(ratios[i])
    {
        cause = Cause::Other {
            layer: None,
            kind: GroupKind::LnFinal,
        };
    }
    if cause == Cause::Nothing {
        'walk: for l in (0..layers).rev() {
            for kind in BACKWARD_ORDER {
                if let Some(i) = find(kind, Some(l))
                    && deviates(ratios[i])
                {
                    cause = if kind == GroupKind::Qkv {
                        Cause::Attention { layer: l }
                    } else {
                        Cause::Other {
                            layer: Some(l),
                            kind,
                        }
                    };
                    break 'walk;
                }
            }
        }
    }
    let excess = |i: usize| abs(f[i] * f[i] - m[i] * m[i]);
    let total: f64 = (0..groups.len())
        .filter(|&i| groups[i].kind != GroupKind::EmbToken)
        .map(excess)
        .sum();
    let below = |i: usize, top: usize| match groups[i].layer {
        Some(l) => l <= top,
        None => groups[i].kind == GroupKind::EmbPos,
    };
    let share_at_or_below = match cause {
        Cause::Nothing => 0.0,
        Cause::Other { layer: None, .. } => 1.0,
        Cause::Attention { layer: top }
        | Cause::Other {
            layer: Some(top), ..
        } => {
            if total == 0.0 {
                0.0
            } else {
                (0..groups.len())
                    .filter(|&i| groups[i].kind != GroupKind::EmbToken && below(i, top))
                    .map(excess)
                    .sum::<f64>()
                    / total
            }
        }
    };
    Some(CauseVerdict {
        cause,
        ratios,
        share_at_or_below,
    })
}

/// The report lines of a cause verdict, in Romanian, for the hub.
pub fn report_cause(step: usize, groups: &[GradGroup], v: &CauseVerdict) -> Vec<String> {
    let mut out = Vec::new();
    let what = match v.cause {
        Cause::Attention { layer } => format!(
            "Atenție(s{layer}): abaterea pornește din atenția înapoi a stratului {layer} (I2 sau I3; proba nu le deosebește)"
        ),
        Cause::Other { layer, kind } => format!(
            "AltGrup({}): abaterea pornește din alt grup, nu din atenția înapoi → plan nou, F7 rămâne oprit",
            match layer {
                Some(l) => format!("s{l}.{}", kind.short()),
                None => String::from(kind.short()),
            }
        ),
        Cause::Nothing => {
            String::from("Nimic: niciun grup nu se abate peste 1 % (diferență întinsă subțire)")
        }
    };
    out.push(format!("cauza la pasul {step}: {what}"));
    out.push(format!(
        "partea abaterii în sursă și dedesubt: {:.1} %",
        v.share_at_or_below * 100.0
    ));
    let mut dev: Vec<String> = Vec::new();
    for (g, r) in groups.iter().zip(&v.ratios) {
        if deviates(*r) {
            dev.push(format!("{} {:+.2} %", g.name(), (r - 1.0) * 100.0));
        }
    }
    out.push(if dev.is_empty() {
        String::from("grupuri abătute (> 1 %): niciunul")
    } else {
        format!("grupuri abătute (> 1 %): {}", dev.join(", "))
    });
    out
}

// ------------------------------------------------------------------------------------------------ dO near subnormals (c)

/// §30.3: the f16 values of a buffer by class.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SmallShare {
    pub zeros: usize,
    pub subnormal: usize,
    pub normal: usize,
    /// Inf or NaN.
    pub nonfinite: usize,
}

impl SmallShare {
    /// The non-zero values (subnormal + normal + non-finite).
    pub fn nonzero(&self) -> usize {
        self.subnormal + self.normal + self.nonfinite
    }

    /// §30.3: the signal "S is small at this lot" — subnormals are at least 1 % of the non-zero values.
    pub fn signal(&self) -> bool {
        self.subnormal > 0 && self.subnormal * 100 >= self.nonzero()
    }
}

/// Counts the f16 values (raw bits) by class: exponent 0 → zero or subnormal, exponent 31 → Inf / NaN.
pub fn f16_small_share(bits: &[u16]) -> SmallShare {
    let mut s = SmallShare::default();
    for &b in bits {
        let exp = (b >> 10) & 0x1f;
        let man = b & 0x3ff;
        match exp {
            0 if man == 0 => s.zeros += 1,
            0 => s.subnormal += 1,
            0x1f => s.nonfinite += 1,
            _ => s.normal += 1,
        }
    }
    s
}

/// The same classes for f32 values scaled by `scale` and then seen as f16 (|x·scale| < 2⁻¹⁴ → subnormal or zero after
/// rounding; ≥ 65 520 → Inf), for a buffer kept in f32 (e.g. `d(logits)` before the f16 copy).
pub fn f32_small_share_as_f16(xs: &[f32], scale: f32) -> SmallShare {
    const MIN_NORMAL: f64 = 6.103_515_625e-5; // 2^-14
    const MIN_SUB_HALF: f64 = 2.980_232_238_769_531e-8; // 2^-25: below it rounds to 0
    const MAX_FINITE_RND: f64 = 65_520.0;
    let mut s = SmallShare::default();
    for &x in xs {
        let v = abs(x as f64 * scale as f64);
        if !v.is_finite() || v >= MAX_FINITE_RND {
            s.nonfinite += 1;
        } else if v <= MIN_SUB_HALF {
            s.zeros += 1;
        } else if v < MIN_NORMAL {
            s.subnormal += 1;
        } else {
            s.normal += 1;
        }
    }
    s
}

// ------------------------------------------------------------------------------------------------ the proposed lines

/// Reads the per-step lines proposed to the OS: `pas-lung <k>: pierderea <x> norma <y>` (k from 1, in order, every step
/// once). Returns (losses, norms), or `None` if a step is missing, repeated or out of order.
pub fn parse_long_rows(text: &str) -> Option<(Vec<f64>, Vec<f64>)> {
    let (mut losses, mut norms) = (Vec::new(), Vec::new());
    for line in text.lines() {
        let Some(rest) = line.trim().strip_prefix("pas-lung ") else {
            continue;
        };
        let mut w = rest.split_whitespace();
        let k: usize = w.next()?.strip_suffix(':')?.parse().ok()?;
        if k != losses.len() + 1 || w.next()? != "pierderea" {
            return None;
        }
        let loss: f64 = w.next()?.parse().ok()?;
        if w.next()? != "norma" {
            return None;
        }
        let norm: f64 = w.next()?.parse().ok()?;
        losses.push(loss);
        norms.push(norm);
    }
    if losses.is_empty() {
        None
    } else {
        Some((losses, norms))
    }
}

/// Reads one proposed group line `norme-grupuri pas <k>: <nume> <n> <nume> <n> …` for step `step`, in the order of
/// `groups` (names from [`GradGroup::name`]). `None` if the line is missing or a name / count does not match.
pub fn parse_group_norms(text: &str, step: usize, groups: &[GradGroup]) -> Option<Vec<f64>> {
    let head = format!("norme-grupuri pas {step}:");
    let line = text.lines().map(str::trim).find(|l| l.starts_with(&head))?;
    let mut w = line[head.len()..].split_whitespace();
    let mut out = Vec::with_capacity(groups.len());
    for g in groups {
        if w.next()? != g.name() {
            return None;
        }
        out.push(w.next()?.parse().ok()?);
    }
    if w.next().is_some() {
        return None;
    }
    Some(out)
}

/// The OS prints the proposed lines behind its own prefix (`kronos: lant: gpu0: … (arena in VRAM): pas-lung 1: …`, os-647).
/// Keeps, from every line, only the part from `pas-lung ` or `norme-grupuri pas ` on, so [`parse_long_rows`] and
/// [`parse_group_norms`] read the report as it comes from the board. Other lines are dropped. Only the reader changes
/// (as `integration/cyber-universe/C-192_F7_pachet.md` foresaw); no rule does.
pub fn os_rows(text: &str) -> String {
    let mut out = String::new();
    for line in text.lines() {
        let at = ["pas-lung ", "norme-grupuri pas "]
            .iter()
            .filter_map(|k| line.find(k))
            .min();
        if let Some(i) = at {
            out.push_str(&line[i..]);
            out.push('\n');
        }
    }
    out
}
