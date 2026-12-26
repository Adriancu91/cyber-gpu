//! C-210, centre note 24 Dec 15:49 (`docs/C-210_NAN_A2.md`): night A2 stopped at step 90 290 with a gradient norm that
//! is not a number, the loss of that step a number (2.7153902). Two library pieces for the OS, both **off by default**:
//!
//! 1. [`locate`] — WHERE the first non-finite value appeared. After a step whose norm is not finite the OS may read
//!    back `g` (the summed gradient the norm was taken on) and, with accumulation, `acc` (the sum of micro-batches
//!    0 … n−2). The backward pass writes the gradients from the head down to the embeddings, and a value that is not a
//!    number spreads downward through dX; so the first tensor *in backward order* that holds one names the sub-block
//!    where it started. `acc` clean and `g` not = the last micro-batch did it.
//! 2. [`opt_split`] + [`ScaleGuard`] — a guard that skips such a step instead of stopping the run: the step's list is
//!    sent in two parts, cut before `opt_step` (the forward and backward pass, the norm and the 1/S product first; the
//!    CPU reads the norm; `opt_step` only if it is finite). A skipped step leaves w, m, v and AdamW's step counter as
//!    they were; S is halved and grows back (×2) after a run of good steps, never above its ceiling. With the ceiling
//!    at today's S and no overflow, every step is the same launches in the same order: the same bits as today
//!    (T512, SIMULARE). Lowering S changes the rounding of the f16 pieces, so the guard changes the step's math only
//!    after an overflow — that is Kronos's decision (rule A / B), not ours.
//!
//! Pure functions on host memory: nothing here touches the board or a register. Idea: dynamic loss scaling as in
//! mixed-precision training (Micikevicius et al. 2018, "Mixed Precision Training"; PyTorch's `GradScaler` as
//! behaviour, not code). Our own code (`docs/PROVENANCE.md`).

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use gpu_compute::train::{Arch, PER_LAYER};
use gpu_core::error::{GpuError, GpuResult};

use crate::train_step::{MixedLaunch, Prog};

fn bad(why: &'static str) -> GpuError {
    GpuError::InvalidArgument(why)
}

/// How many values of one tensor's gradient are not finite numbers, and the largest finite one.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TensorScan {
    /// Index in [`Arch::tensors`] (PyTorch's `named_parameters()` order).
    pub index: usize,
    /// The tensor's name.
    pub name: String,
    /// NaN values.
    pub nan: usize,
    /// +infinity.
    pub pos_inf: usize,
    /// −infinity.
    pub neg_inf: usize,
    /// The largest |value| among the finite ones (0 if none).
    pub max_abs: f32,
}

impl TensorScan {
    /// All values that are not finite.
    pub fn bad(&self) -> usize {
        self.nan + self.pos_inf + self.neg_inf
    }
}

fn scan(index: usize, name: String, x: &[f32]) -> TensorScan {
    let mut t = TensorScan {
        index,
        name,
        ..TensorScan::default()
    };
    for &v in x {
        if v.is_nan() {
            t.nan += 1;
        } else if v == f32::INFINITY {
            t.pos_inf += 1;
        } else if v == f32::NEG_INFINITY {
            t.neg_inf += 1;
        } else if v.abs() > t.max_abs {
            t.max_abs = v.abs();
        }
    }
    t
}

/// The tensors in the order the backward pass finishes their gradients: the final LayerNorm, then the layers from
/// the last to the first (inside a layer: MLP out, MLP in, ln2, attention out, attention in, ln1), then the position
/// table. The tied token table (index 0) is left out: it gets the head's dW first and the embedding's last, so it is
/// reported apart ([`Located::token_table`]).
pub fn backward_order(arch: &Arch) -> Vec<usize> {
    let mut out = Vec::with_capacity(arch.tensor_count());
    let fin = 2 + PER_LAYER * arch.layers;
    out.push(fin);
    out.push(fin + 1);
    for l in (0..arch.layers).rev() {
        let base = 2 + PER_LAYER * l;
        for pair in (0..PER_LAYER / 2).rev() {
            out.push(base + 2 * pair);
            out.push(base + 2 * pair + 1);
        }
    }
    out.push(1);
    out
}

/// Which micro-batches the first non-finite value can come from (with accumulation, from `acc` against `g`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Micro {
    /// No `acc` read (n = 1, or the plan without `acc`): not known.
    Unknown,
    /// `acc` (micro-batches 0 … n−2) is all finite: the last micro-batch.
    Last,
    /// `acc` already holds a value that is not finite: one of micro-batches 0 … n−2.
    Earlier,
}

/// What [`locate`] found.
#[derive(Clone, Debug, PartialEq)]
pub struct Located {
    /// Every tensor, in [`backward_order`], then the token table last.
    pub tensors: Vec<TensorScan>,
    /// The first tensor in backward order (the token table not counted) holding a value that is not finite: index
    /// into [`Located::tensors`].
    pub first: Option<usize>,
    /// The tied token table's scan.
    pub token_table: TensorScan,
    /// Tensors with a value that is not finite (the token table included).
    pub bad_tensors: usize,
    /// All values that are not finite.
    pub bad_values: usize,
    /// From `acc`.
    pub micro: Micro,
}

/// Where in the model a tensor's gradient is made, in words the OS prints (ASCII).
pub fn place(arch: &Arch, index: usize) -> String {
    let fin = 2 + PER_LAYER * arch.layers;
    match index {
        0 => String::from("tabelul simbolurilor (legat de cap: cap-dW intai, intrarea la urma)"),
        1 => String::from("tabelul pozitiilor (ultimul din drumul inapoi)"),
        i if i == fin || i == fin + 1 => {
            String::from("ultimul LayerNorm (chiar sub cap: dX al capului)")
        }
        i => {
            let l = (i - 2) / PER_LAYER;
            let what = match (i - 2) % PER_LAYER {
                0 | 1 => "ln1",
                2 | 3 => "atentia, intrarea (q, k, v)",
                4 | 5 => "atentia, iesirea",
                6 | 7 => "ln2",
                8 | 9 => "MLP, intrarea (fc, GELU)",
                _ => "MLP, iesirea (proj)",
            };
            format!("stratul {} din {}, {}", l, arch.layers, what)
        }
    }
}

/// Where the first non-finite value of a step's gradient appeared. `g` = the flat gradient the norm was taken on
/// (`4 · n_params` bytes read back from `Plan::g`), `acc` = the accumulation area if the plan has one (`None`
/// otherwise). Refuses sizes that are not the model's.
pub fn locate(arch: &Arch, g: &[f32], acc: Option<&[f32]>) -> GpuResult<Located> {
    let specs = arch.tensors();
    let mut off = Vec::with_capacity(specs.len());
    let mut at = 0usize;
    for s in &specs {
        off.push(at);
        at += s.elements();
    }
    if g.len() != at || acc.is_some_and(|a| a.len() != at) {
        return Err(bad("nefinit: marimea lui g / acc nu e a modelului"));
    }
    let one = |i: usize| {
        scan(
            i,
            specs[i].name.clone(),
            &g[off[i]..off[i] + specs[i].elements()],
        )
    };
    let tensors: Vec<TensorScan> = backward_order(arch).into_iter().map(one).collect();
    let token_table = one(0);
    let first = tensors.iter().position(|t| t.bad() > 0);
    let bad_tensors =
        tensors.iter().filter(|t| t.bad() > 0).count() + usize::from(token_table.bad() > 0);
    let bad_values = tensors.iter().map(TensorScan::bad).sum::<usize>() + token_table.bad();
    let micro = match acc {
        None => Micro::Unknown,
        Some(a) if a.iter().all(|v| v.is_finite()) => Micro::Last,
        Some(_) => Micro::Earlier,
    };
    Ok(Located {
        tensors,
        first,
        token_table,
        bad_tensors,
        bad_values,
        micro,
    })
}

impl Located {
    /// Nothing that is not a number in `g`.
    pub fn clean(&self) -> bool {
        self.bad_values == 0
    }

    /// The verdict in one line (ASCII, as the OS prints).
    pub fn verdict(&self, arch: &Arch) -> String {
        if self.clean() {
            return String::from(
                "g e tot numere: nefinitul nu e in gradient (doar in norma: cauta in gnorm / citire)",
            );
        }
        let micro = match self.micro {
            Micro::Unknown => "micro-lotul nu se stie (fara acc)",
            Micro::Last => "in ULTIMUL micro-lot (acc curat)",
            Micro::Earlier => "intr-unul din micro-loturile de dinainte (acc are deja nefinite)",
        };
        match self.first {
            None => format!(
                "primul nefinit: {} — restul modelului curat, deci la cap (d(logits) x iesirea ultimului LN) sau la intrare; {}",
                place(arch, 0),
                micro
            ),
            Some(k) => {
                let t = &self.tensors[k];
                let above = if k == 0 {
                    String::from("nimic deasupra lui")
                } else {
                    format!("cei {} tensori de deasupra lui curati", k)
                };
                format!(
                    "primul nefinit in ordinea drumului inapoi: {} ({}; {} NaN, {} +inf, {} -inf din el); {}; {} tensori atinsi, {} valori; {}",
                    t.name,
                    place(arch, t.index),
                    t.nan,
                    t.pos_inf,
                    t.neg_inf,
                    above,
                    self.bad_tensors,
                    self.bad_values,
                    micro
                )
            }
        }
    }

    /// One line per tensor that holds a value that is not finite, after one line on the clean part above the first
    /// bad one (its largest |g| and where: how big the gradients arriving there were), at most `max` lines.
    pub fn lines(&self, max: usize) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(k) = self.first.filter(|&k| k > 0) {
            let t = self.tensors[..k].iter().fold(&self.tensors[0], |b, t| {
                if t.max_abs > b.max_abs { t } else { b }
            });
            out.push(format!(
                "deasupra (curat, {} tensori): cel mai mare |g| {:.3e} in {}",
                k, t.max_abs, t.name
            ));
        }
        for t in self
            .tensors
            .iter()
            .chain(core::iter::once(&self.token_table))
        {
            if out.len() >= max {
                break;
            }
            if t.bad() > 0 {
                out.push(format!(
                    "{}: {} NaN, {} +inf, {} -inf; max |g| finit {:.3e}",
                    t.name, t.nan, t.pos_inf, t.neg_inf, t.max_abs
                ));
            }
        }
        out
    }
}

// ------------------------------------------------------------------ the guard: skip the step, lower S

/// Where to cut a mixed step's list (the last micro-batch's, with accumulation) so the CPU can read the norm before
/// the optimizer writes w, m, v: the index of its one `opt_step`, which must be its last launch. Everything before
/// it (the backward pass, `acc + g`, the two norm launches, the 1/S product) runs first.
pub fn opt_split(list: &[MixedLaunch]) -> GpuResult<usize> {
    let is_opt = |l: &MixedLaunch| matches!(l, MixedLaunch::Std(x) if x.prog == Prog::OptStep);
    let mut at = list
        .iter()
        .enumerate()
        .filter(|(_, l)| is_opt(l))
        .map(|(i, _)| i);
    match (at.next(), at.next()) {
        (Some(i), None) if i + 1 == list.len() => Ok(i),
        (Some(_), None) => Err(bad("garda: opt_step nu e ultima lansare")),
        (None, _) => Err(bad("garda: lista fara opt_step")),
        _ => Err(bad("garda: mai multe opt_step")),
    }
}

/// What the guard says after the norm of a step was read.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Verdict {
    /// The norm is a number: send `opt_step`; the next step uses `next_s`.
    Apply { next_s: f32 },
    /// Not a number: do not send `opt_step` (w, m, v and the step counter stay); the next step uses `next_s`.
    Skip { next_s: f32 },
    /// Too many skips in a row, or S would fall under its floor: stop, as today.
    Stop,
}

/// Dynamic loss scale: halve S at a step whose norm is not finite (the step is skipped), double it after
/// `grow_after` good steps in a row, never above `s_max` or below `s_min`. With `s_max` = today's S the guard is the
/// same as today until the first overflow.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScaleGuard {
    /// The S of the next step.
    pub s: f32,
    /// The ceiling (today: 16 384 for #513).
    pub s_max: f32,
    /// The floor: under it the guard stops the run.
    pub s_min: f32,
    /// Good steps in a row before S doubles.
    pub grow_after: u32,
    /// Skips in a row after which the run stops.
    pub max_skips_in_a_row: u32,
    /// Good steps since the last change of S.
    pub good: u32,
    /// Skips in a row now.
    pub skips_in_a_row: u32,
    /// Skipped steps in all.
    pub skipped: u32,
}

/// The defaults proposed to Kronos (`docs/C-210_NAN_A2.md` §2): ceiling 16 384 (today's), floor 1 024, two
/// thousand good steps before S grows back, stop after 4 skips in a row.
pub const GROW_AFTER: u32 = 2000;
/// See [`GROW_AFTER`].
pub const MAX_SKIPS_IN_A_ROW: u32 = 4;
/// See [`GROW_AFTER`].
pub const S_MIN: f32 = 1024.0;

impl ScaleGuard {
    /// A guard starting at `s_max`. Refuses an S that is not a power of two or a floor above the ceiling.
    pub fn new(
        s_max: f32,
        s_min: f32,
        grow_after: u32,
        max_skips_in_a_row: u32,
    ) -> GpuResult<Self> {
        let pow2 = |x: f32| (1.0..=16_777_216.0).contains(&x) && x.to_bits() & 0x007f_ffff == 0;
        if !pow2(s_max)
            || !pow2(s_min)
            || s_min > s_max
            || grow_after == 0
            || max_skips_in_a_row == 0
        {
            return Err(bad(
                "garda: S, plafon si podea puteri ale lui 2, podea <= plafon",
            ));
        }
        Ok(ScaleGuard {
            s: s_max,
            s_max,
            s_min,
            grow_after,
            max_skips_in_a_row,
            good: 0,
            skips_in_a_row: 0,
            skipped: 0,
        })
    }

    /// The proposal for #513: ceiling `s_max` (today's S), the defaults above.
    pub fn proposed(s_max: f32) -> GpuResult<Self> {
        Self::new(s_max, S_MIN, GROW_AFTER, MAX_SKIPS_IN_A_ROW)
    }

    /// After the step's norm (as read from `res[0]`, scaled by S·n) was read.
    pub fn after_norm(&mut self, norm: f32) -> Verdict {
        if norm.is_finite() {
            self.skips_in_a_row = 0;
            self.good += 1;
            if self.good >= self.grow_after && self.s < self.s_max {
                self.s *= 2.0;
                self.good = 0;
            }
            return Verdict::Apply { next_s: self.s };
        }
        self.skips_in_a_row += 1;
        self.skipped += 1;
        self.good = 0;
        let half = self.s / 2.0;
        if self.skips_in_a_row > self.max_skips_in_a_row || half < self.s_min {
            return Verdict::Stop;
        }
        self.s = half;
        Verdict::Skip { next_s: half }
    }

    /// The report's line (ASCII).
    pub fn line(&self) -> String {
        format!(
            "garda scarii (oprita implicit, C-210 15:49): S acum {}, plafon {}, podea {}; pasi sariti {} (la rand acum {}); {} pasi buni de la ultima schimbare (creste la {})",
            self.s,
            self.s_max,
            self.s_min,
            self.skipped,
            self.skips_in_a_row,
            self.good,
            self.grow_after
        )
    }
}

// ---- C-210, centre note 24 Dec 18:01 (`docs/C-210_NOTA1801_CERERE.md`): the S of a probe, and the pair it must keep ----
// e25-revizie-motor `PAZA-NAN.md` §1b: the clipping threshold in the norm launches is MAX_NORM·S·n and 1/(S·n) sits
// apart at `res + 16`. A run with another S must change BOTH; if only one follows, the clipping becomes silently 2×
// too tight or too loose and the loss still falls. These checks read only launch arguments and the bytes the CPU is
// about to write; nothing is sent to the board.

/// The S of a probe or a run at another loss scale (`--scara-513`): a power of two between [`S_MIN`] and today's
/// [`crate::train_step::LOSS_SCALE_513`] (16 384). Above today's S is refused (no probe asks for more headroom
/// downward); under the floor d(logits) nears f16's smallest normal number.
pub fn probe_scale(s: f32) -> GpuResult<f32> {
    let top = crate::train_step::LOSS_SCALE_513;
    if !(S_MIN..=top).contains(&s) || s.to_bits() & 0x007f_ffff != 0 {
        return Err(bad(
            "scara: S putere a lui 2 intre 1024 si 16384 (--scara-513)",
        ));
    }
    Ok(s)
}

/// What [`check_scale_pair`] found: the same S in both places.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScalePair {
    /// The S checked.
    pub s: f32,
    /// Micro-batches summed.
    pub n: usize,
    /// Norm launches checked in the list (0 for a list cut before the optimizer).
    pub norm_launches: usize,
    /// The mean-gradient norm at which the list clips (1.0 = Kronos's rule).
    pub clip_at: f32,
    /// The bits of the 1/(S·n) word written at `res + 16`.
    pub inv_bits: u32,
}

impl ScalePair {
    /// The report's line (ASCII).
    pub fn line(&self) -> String {
        format!(
            "scara S = {} (--scara-513, C-210 18:01; azi 16384): taierea la {:.3} pe media celor {} micro-loturi ({} lansari ale normei) si 1/(S*n) = {:e} la res + 16 (biti 0x{:08x}), aceeasi S: DA",
            self.s,
            self.clip_at,
            self.n,
            self.norm_launches,
            f32::from_bits(self.inv_bits),
            self.inv_bits
        )
    }
}

/// `PAZA-NAN.md` §1b: checks that `list` (the last micro-batch's, with the optimizer) and `uploads` (what the CPU
/// writes for the step, [`crate::grad_accum::Accum::mixed_uploads`]) were made with the **same** `s`: every norm
/// launch clips at MAX_NORM·s·n ([`crate::grad_accum::Accum::check_clip`]) and the word at `plan.res + 16` is
/// exactly 1/(s·n). A list made with one S and the word with another is refused before anything is sent.
pub fn check_scale_pair(
    acc: &crate::grad_accum::Accum,
    plan: &crate::train_step::Plan,
    list: &[MixedLaunch],
    uploads: &[(u64, Vec<u8>)],
    s: f32,
) -> GpuResult<ScalePair> {
    let s = probe_scale(s)?;
    let norm_launches = acc.check_clip(list, s)?;
    let sn = acc.opt_scale(s)?;
    let at = plan.res + crate::train_step::RES_INV_SCALE;
    let word = uploads
        .iter()
        .find(|(va, b)| *va == at && b.len() == 4)
        .ok_or(bad("scara: 1/(S*n) lipseste din ce scrie procesorul"))?;
    let inv_bits = u32::from_le_bytes([word.1[0], word.1[1], word.1[2], word.1[3]]);
    if inv_bits != (1.0 / sn).to_bits() {
        return Err(bad(
            "scara: 1/(S*n) de la res + 16 e facut cu alta S decat listele (taierea ar fi gresita)",
        ));
    }
    let clip_at = crate::grad_accum::clip_threshold(list, s, acc.n).unwrap_or(f32::NAN);
    Ok(ScalePair {
        s,
        n: acc.n,
        norm_launches,
        clip_at,
        inv_bits,
    })
}

// ---- C-210, centre note 25 Dec 07:51 (`docs/C-210_NAN_VERDICT_A.md`): probe (a) found the first non-finite value in
// `straturi.1.atentie.in_proj_bias` (128 NaN + 1 −inf) and `straturi.0.atentie.in_proj_bias` (1 460). Two additions,
// both pure host functions, off by default:
//   1. `qkv_columns` — which head and which part (q, k, v) of an attention input bias holds the non-finite values. dQ and
//      dK are made from dS, dV from dO: q and k without v points at dS, v at dO (or at a spoiled input).
//   2. `ScaleGuard::after_norm_redo` — the review's P3: at a non-finite norm the SAME step is redone from its first
//      micro-batch at S / 2 (the culprit may be any of micro-batches 0 … n−2, so redoing only the last is not enough),
//      instead of being skipped. With no overflow it says `Apply` at today's S at every step: today's step.

/// The part of an attention input (`in_proj`, PyTorch order q | k | v, head `h` = columns `h·d … h·d + d − 1` inside
/// each part).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QkvPattern {
    /// No value that is not finite.
    Clean,
    /// Only q and / or k columns: the gradient of the scores (dS) went non-finite (probably its f16 rounding).
    QkOnly,
    /// At least one v column: dO (dV = Pᵀ·dO), or the input of the attention was already spoiled.
    WithV,
}

/// Non-finite values of one layer's attention input bias gradient, per head and part.
#[derive(Clone, Debug, PartialEq)]
pub struct QkvColumns {
    /// The layer.
    pub layer: usize,
    /// Per head: the non-finite values among its q, k, v columns.
    pub per_head: Vec<[usize; 3]>,
}

/// Which heads and parts of layer `layer`'s `atentie.in_proj_bias` gradient are not finite. `g` = the flat gradient
/// (as for [`locate`]). Refuses a `g` that is not the model's size or a layer the model does not have.
pub fn qkv_columns(arch: &Arch, g: &[f32], layer: usize) -> GpuResult<QkvColumns> {
    if layer >= arch.layers {
        return Err(bad("nefinit: stratul nu exista"));
    }
    let specs = arch.tensors();
    let total: usize = specs.iter().map(|s| s.elements()).sum();
    if g.len() != total {
        return Err(bad("nefinit: marimea lui g nu e a modelului"));
    }
    let idx = 2 + PER_LAYER * layer + 3;
    let off: usize = specs[..idx].iter().map(|s| s.elements()).sum();
    let (e, d) = (arch.n_emb, arch.head_dim());
    if specs[idx].elements() != 3 * e {
        return Err(bad("nefinit: in_proj_bias nu are 3 E valori"));
    }
    let bias = &g[off..off + 3 * e];
    let mut per_head = alloc::vec![[0usize; 3]; arch.heads];
    for (i, v) in bias.iter().enumerate() {
        if !v.is_finite() {
            per_head[(i % e) / d][i / e] += 1;
        }
    }
    Ok(QkvColumns { layer, per_head })
}

impl QkvColumns {
    /// The pattern over all heads.
    pub fn pattern(&self) -> QkvPattern {
        if self.per_head.iter().any(|h| h[2] > 0) {
            QkvPattern::WithV
        } else if self.per_head.iter().any(|h| h[0] + h[1] > 0) {
            QkvPattern::QkOnly
        } else {
            QkvPattern::Clean
        }
    }

    /// The report's line (ASCII): the touched heads with their q / k / v counts, then the reading.
    pub fn line(&self) -> String {
        let mut heads = String::new();
        for (h, c) in self.per_head.iter().enumerate() {
            if c.iter().sum::<usize>() > 0 {
                if !heads.is_empty() {
                    heads.push_str(", ");
                }
                heads.push_str(&format!("capul {} (q {}, k {}, v {})", h, c[0], c[1], c[2]));
            }
        }
        let reading = match self.pattern() {
            QkvPattern::Clean => "curat",
            QkvPattern::QkOnly => {
                "doar q / k: dS (scorurile) a iesit nefinit, probabil la rotunjirea f16"
            }
            QkvPattern::WithV => "si v: dO (dV = P^T dO) sau intrarea atentiei era deja stricata",
        };
        if heads.is_empty() {
            format!("coloanele qkv ale stratului {}: {}", self.layer, reading)
        } else {
            format!(
                "coloanele qkv ale stratului {}: {}; {}",
                self.layer, heads, reading
            )
        }
    }
}

/// What the guard says after the norm of a step was read, in the form that redoes the step ([`ScaleGuard::after_norm_redo`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RedoVerdict {
    /// The norm is a number: send `opt_step`; the next step uses `next_s`.
    Apply { next_s: f32 },
    /// Not a number: do not send `opt_step` (w, m, v and the step counter stay) and redo THE SAME step, from its
    /// first micro-batch (the same windows, `acc` built anew), at `s`.
    Redo { s: f32 },
    /// Too many redos in a row, or S would fall under its floor: stop, as today.
    Stop,
}

impl ScaleGuard {
    /// The review's P3 (`docs/C-210_NAN_VERDICT_A.md` §3): like [`ScaleGuard::after_norm`], but a step whose norm is not
    /// finite is redone at S / 2 instead of skipped; `max_skips_in_a_row` bounds the redos of one step. The batch is not
    /// lost and the order of the data stays. `skipped` counts the redos.
    pub fn after_norm_redo(&mut self, norm: f32) -> RedoVerdict {
        match self.after_norm(norm) {
            Verdict::Apply { next_s } => RedoVerdict::Apply { next_s },
            Verdict::Skip { next_s } => RedoVerdict::Redo { s: next_s },
            Verdict::Stop => RedoVerdict::Stop,
        }
    }
}

// ---- C-210, centre note 25 Dec 10:05 (`docs/C-210_GARDA_REFACERE.md`): the review `GARDA-REFACERE.md` found three
// places where a guard that changes S would spoil the run silently if only the lists followed S. Library pieces for
// them, pure host functions, off by default (nothing is used unless the OS asks for the guard):
//   GR-1 `InvScaleWord`: the 1/(S·n) word at `res + 16` follows every change of S and is confirmed from the bytes READ
//        BACK from the board, not from what the CPU meant to write.
//   GR-2 + GR-6 `ScaleGuard::after_step`: the reported norm divided by the S of the step (not the run's first S); a loss
//        that is not finite makes the norm NaN, as today's stop.
//   GR-3 `ScaleGuard::meta` / `ScaleGuard::resumed`: S and the guard's counters in the checkpoint, so a resumed run
//        takes the same path as the uninterrupted one.
//   GR-7 / GR-8 `guard_flags_ok`: the guard refused before the run with two slots or the rewritten optimizer.

/// `check_scale_pair` on the 4 bytes READ BACK from the board at `plan.res + 16` (GR-1): the word on the board, not the
/// one the CPU meant to write, must be 1/(s·n).
pub fn check_scale_pair_read_back(
    acc: &crate::grad_accum::Accum,
    plan: &crate::train_step::Plan,
    list: &[MixedLaunch],
    read_back: [u8; 4],
    s: f32,
) -> GpuResult<ScalePair> {
    let at = plan.res + crate::train_step::RES_INV_SCALE;
    check_scale_pair(acc, plan, list, &[(at, read_back.to_vec())], s)
}

/// What the CPU writes to the board: (virtual address, bytes).
pub type Uploads = Vec<(u64, Vec<u8>)>;

/// GR-1: which S the 1/(S·n) word at `res + 16` was last written AND confirmed (read back) with. Today's OS writes it
/// once before the loop; with the guard it must be written again at every change of S (halving and doubling).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InvScaleWord {
    /// The S the word on the board was confirmed for (`None`: not yet).
    pub confirmed: Option<f32>,
    /// Times it was written (1 = only before the loop, as today).
    pub writes: u32,
}

impl Default for InvScaleWord {
    fn default() -> Self {
        Self::new()
    }
}

impl InvScaleWord {
    /// Nothing written yet.
    pub fn new() -> Self {
        InvScaleWord {
            confirmed: None,
            writes: 0,
        }
    }

    /// The bytes to write before the step that runs at `s`: `None` if the word on the board is already confirmed for
    /// `s`. Counts a write when it gives bytes.
    pub fn to_write(
        &mut self,
        acc: &crate::grad_accum::Accum,
        plan: &crate::train_step::Plan,
        s: f32,
    ) -> GpuResult<Option<Uploads>> {
        let s = probe_scale(s)?;
        if self.confirmed == Some(s) {
            return Ok(None);
        }
        self.confirmed = None;
        self.writes += 1;
        Ok(Some(acc.mixed_uploads(plan, s)?))
    }

    /// After the 4 bytes at `res + 16` (of the plan whose optimizer runs) were read back from the board: they must be exactly 1/(s·n). Remembers `s`
    /// only then; a stale word (another S) is refused and leaves the word unconfirmed.
    pub fn confirm(
        &mut self,
        acc: &crate::grad_accum::Accum,
        read_back: [u8; 4],
        s: f32,
    ) -> GpuResult<u32> {
        let s = probe_scale(s)?;
        let sn = acc.opt_scale(s)?;
        let bits = u32::from_le_bytes(read_back);
        if bits != (1.0 / sn).to_bits() {
            self.confirmed = None;
            return Err(bad(
                "scara: cuvantul citit de pe placa la res + 16 nu e 1/(S*n) al pasului (nerescris dupa schimbarea lui S)",
            ));
        }
        self.confirmed = Some(s);
        Ok(bits)
    }

    /// Before a step at `s` is sent: refused unless the word on the board was confirmed for `s`.
    pub fn require(&self, s: f32) -> GpuResult<()> {
        if self.confirmed == Some(s) {
            Ok(())
        } else {
            Err(bad(
                "scara: pasul la S nou fara cuvantul 1/(S*n) rescris si citit inapoi",
            ))
        }
    }
}

/// What [`ScaleGuard::after_step`] found for one step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Judged {
    /// The S the step ran at.
    pub s_step: f32,
    /// The mean-gradient norm to report: `res[0] / S_step / n` (NaN if the loss was not finite).
    pub norm: f32,
    /// What to do.
    pub verdict: RedoVerdict,
}

/// The checkpoint keys of the guard (GR-3). Missing = the ceiling, 0, 0: old checkpoints read as today.
pub const META_SCALE: &str = "scara";
/// See [`META_SCALE`].
pub const META_GOOD: &str = "garda_buni";
/// See [`META_SCALE`].
pub const META_REDOS: &str = "garda_refaceri";

impl ScaleGuard {
    /// GR-2 + GR-6: after the step's `res[0]` (`scaled_norm` = S·n·norm) and its mean loss were read. The norm is
    /// divided by the S **of this step** (the guard's S before the verdict) and by `n` (two exact divisions, as the OS
    /// does today); a loss that is not finite makes the norm NaN (today's stop at `!norm.is_finite() ||
    /// !loss.is_finite()`). Then [`ScaleGuard::after_norm_redo`].
    pub fn after_step(&mut self, scaled_norm: f32, loss: f32, n: usize) -> Judged {
        let s_step = self.s;
        let norm = if loss.is_finite() {
            scaled_norm / s_step / n as f32
        } else {
            f32::NAN
        };
        let verdict = self.after_norm_redo(norm);
        Judged {
            s_step,
            norm,
            verdict,
        }
    }

    /// GR-3: the three keys for the checkpoint meta. A checkpoint is written only after an applied step, so in the
    /// middle of a redo (`skips_in_a_row > 0`) this is refused.
    pub fn meta(&self) -> GpuResult<[(&'static str, String); 3]> {
        if self.skips_in_a_row != 0 {
            return Err(bad(
                "garda: punct de control cerut in mijlocul unei refaceri",
            ));
        }
        Ok([
            (META_SCALE, format!("{}", self.s as u32)),
            (META_GOOD, format!("{}", self.good)),
            (META_REDOS, format!("{}", self.skipped)),
        ])
    }

    /// GR-3: the guard of a resumed run: `base` (ceiling, floor, `grow_after`, the bound of redos; its counters are
    /// ignored) with S and the counters from the checkpoint's keys. A missing key = the ceiling / 0 / 0. Refused: S not
    /// a power of two between floor and ceiling, `garda_buni` not under `grow_after` while S is under the ceiling, a
    /// value that is not a number.
    pub fn resumed(
        base: ScaleGuard,
        scale: Option<&str>,
        good: Option<&str>,
        redos: Option<&str>,
    ) -> GpuResult<Self> {
        let num = |v: Option<&str>, dflt: u32| -> GpuResult<u32> {
            match v {
                None => Ok(dflt),
                Some(t) => t
                    .trim()
                    .parse::<u32>()
                    .map_err(|_| bad("garda: cheie a punctului care nu e numar")),
            }
        };
        let s = num(scale, base.s_max as u32)? as f32;
        if s < base.s_min || s > base.s_max || s.to_bits() & 0x007f_ffff != 0 {
            return Err(bad(
                "garda: scara din punct nu e putere a lui 2 intre podea si plafon",
            ));
        }
        let good = num(good, 0)?;
        // under the ceiling S doubles at `grow_after` good steps, so more is impossible there; at the ceiling the
        // count goes on (`after_norm` does not reset it)
        if s < base.s_max && good >= base.grow_after {
            return Err(bad("garda: garda_buni din punct >= grow_after sub plafon"));
        }
        Ok(ScaleGuard {
            s,
            good,
            skips_in_a_row: 0,
            skipped: num(redos, 0)?,
            ..base
        })
    }
}

// ---- C-210, the review's `GARDA-CRESTE-71eb14a.md` §4 (`docs/C-210_GARDA_CHEIA_G.md`): G (`grow_after`) in the
// checkpoint, so that a run resuming with another G is refused instead of going on silently. Only added; `meta` and
// `resumed` are unchanged.

/// The fourth checkpoint key of the guard: `grow_after` (G) of the run that wrote it.
pub const META_GROW: &str = "garda_creste";
/// The bounds of `--garda-creste N` (P6-633).
pub const GROW_AFTER_MIN: u32 = 100;
/// See [`GROW_AFTER_MIN`].
pub const GROW_AFTER_MAX: u32 = 2000;

fn grow_key(key: Option<&str>) -> GpuResult<Option<u32>> {
    match key {
        None => Ok(None),
        Some(t) => match t.trim().parse::<u32>() {
            Ok(v) if (GROW_AFTER_MIN..=GROW_AFTER_MAX).contains(&v) => Ok(Some(v)),
            Ok(_) => Err(bad(
                "garda: cheia garda_creste din punct nu e in 100 ... 2000",
            )),
            Err(_) => Err(bad("garda: cheie a punctului care nu e numar")),
        },
    }
}

impl ScaleGuard {
    /// [`ScaleGuard::meta`] (the same three pairs) plus [`META_GROW`] = G.
    pub fn meta_with_grow(&self) -> GpuResult<[(&'static str, String); 4]> {
        let [a, b, c] = self.meta()?;
        Ok([a, b, c, (META_GROW, format!("{}", self.grow_after))])
    }

    /// [`ScaleGuard::resumed`] with the G key. Present and equal to `base.grow_after`: as `resumed`. Present and
    /// different: refused at any S. Missing (checkpoints before the key): at the ceiling as `resumed`; under the
    /// ceiling only if the run's G is [`GROW_AFTER`] (the only G before P6-633), else refused.
    pub fn resumed_with_grow(
        base: ScaleGuard,
        scale: Option<&str>,
        good: Option<&str>,
        redos: Option<&str>,
        grow: Option<&str>,
    ) -> GpuResult<Self> {
        let key = grow_key(grow)?;
        let g = Self::resumed(base, scale, good, redos)?;
        match key {
            Some(v) if v != base.grow_after => Err(bad(
                "garda: punct scris cu alt G (cheia garda_creste) decat al randului",
            )),
            Some(_) => Ok(g),
            None if g.s < g.s_max && base.grow_after != GROW_AFTER => Err(bad(
                "garda: punct fara cheia garda_creste sub plafon si randul cu alt G decat 2000",
            )),
            None => Ok(g),
        }
    }
}

/// The report's line for the G key: `garda_creste: punct <N|lipsa>, rand <G>: DA|NU` (DA = the resume is accepted
/// as far as G goes, by the rules of [`ScaleGuard::resumed_with_grow`]; `at_ceiling` = the checkpoint's S).
pub fn grow_key_line(key: Option<&str>, run_g: u32, at_ceiling: bool) -> String {
    let (shown, ok) = match grow_key(key) {
        Ok(Some(v)) => (format!("{v}"), v == run_g),
        Ok(None) => (String::from("lipsa"), at_ceiling || run_g == GROW_AFTER),
        Err(_) => (String::from("gresita"), false),
    };
    format!(
        "garda_creste: punct {shown}, rand {run_g}: {}",
        if ok { "DA" } else { "NU" }
    )
}

// ---- C-210, the review's second reading `GARDA-GR-CITIRE.md` §3 (`docs/C-210_GARDA_GG.md`): the places where S enters
// the OS besides the word and the norm. Pure host checks, only added, off by default:
//   GG-1 `ScaleGuard::require_step_scales`: the S of the lists and of the clipping must follow the guard too.
//   GG-2 `InvScaleWord::confirm_at`: the word read back is the one of the plan whose optimizer runs.
//   GG-4 `scale_key_without_guard`: a checkpoint written by a guarded run at another S is refused without the guard.
//   GG-5 `guard_start`: with `--scara-513`, the guard starts at (and is capped by) that S.

impl ScaleGuard {
    /// GG-1: before a step is sent. The lists (`step_mixed_*accum(…, s, …)`) and the clipping check (`check_clip`)
    /// must be built with the guard's S, and the word at `res + 16` confirmed for it. Otherwise a redone step would
    /// seed the error at the old S while the word divides by the new one: the gradient off by 2×, silently.
    pub fn require_step_scales(
        &self,
        word: &InvScaleWord,
        list_s: f32,
        clip_s: f32,
    ) -> GpuResult<()> {
        if list_s != self.s {
            return Err(bad(
                "garda: listele pasului sunt facute cu alt S decat al garzii",
            ));
        }
        if clip_s != self.s {
            return Err(bad(
                "garda: pragul taierii (check_clip) e cu alt S decat al garzii",
            ));
        }
        word.require(self.s)
    }
}

impl InvScaleWord {
    /// GG-2: [`InvScaleWord::confirm`] for 4 bytes read back from `at`, which must be `plan.res + 16` of the plan whose
    /// optimizer runs (not the word of a micro-batch zone). Another address is refused and leaves the word unconfirmed.
    pub fn confirm_at(
        &mut self,
        acc: &crate::grad_accum::Accum,
        plan: &crate::train_step::Plan,
        at: u64,
        read_back: [u8; 4],
        s: f32,
    ) -> GpuResult<u32> {
        if at != plan.res + crate::train_step::RES_INV_SCALE {
            self.confirmed = None;
            return Err(bad(
                "scara: cuvantul citit inapoi nu e de la res + 16 al planului optimizatorului",
            ));
        }
        self.confirm(acc, read_back, s)
    }
}

/// GG-4: a run WITHOUT the guard resuming a checkpoint. A missing [`META_SCALE`] key (old checkpoints) or one equal
/// to the run's S is fine; a key with another S (written by a guarded run after a halving) or not a number is refused.
pub fn scale_key_without_guard(key: Option<&str>, run_s: f32) -> GpuResult<()> {
    match key {
        None => Ok(()),
        Some(t) => match t.trim().parse::<u32>() {
            Ok(v) if v as f32 == run_s => Ok(()),
            Ok(_) => Err(bad(
                "garda: punct scris cu alt S (cheia scara) si rularea fara --garda-scara",
            )),
            Err(_) => Err(bad("garda: cheie a punctului care nu e numar")),
        },
    }
}

/// GG-5: the guard of a run. Without `--scara-513` the proposal at today's S (16 384); with it, the proposal whose
/// ceiling (and first S) is that S, so the lists, the word and the guard start from the same S.
pub fn guard_start(scale_513: Option<f32>) -> GpuResult<ScaleGuard> {
    match scale_513 {
        None => ScaleGuard::proposed(crate::train_step::LOSS_SCALE_513),
        Some(s) => ScaleGuard::proposed(probe_scale(s)?),
    }
}

/// GR-7 / GR-8: the guard (`--garda-scara`) is refused before the run with two slots (`--doua-locuri`: step k + 1
/// is already in flight when step k's norm is read) or with the rewritten optimizer (`--pas-v10-opt*`: `opt_step` is
/// not the last launch, [`opt_split`] would stop the run on its first step).
pub fn guard_flags_ok(two_slots: bool, v10_opt: bool) -> GpuResult<()> {
    if two_slots {
        return Err(bad("garda: --garda-scara nu merge cu --doua-locuri"));
    }
    if v10_opt {
        return Err(bad("garda: --garda-scara nu merge cu --pas-v10-opt"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: Arch = Arch {
        vocab: 8,
        ctx: 4,
        n_emb: 4,
        heads: 2,
        layers: 2,
    };

    fn zeros() -> Vec<f32> {
        let n: usize = A.tensors().iter().map(|t| t.elements()).sum();
        alloc::vec![0.0; n]
    }

    fn offset(i: usize) -> usize {
        A.tensors()[..i].iter().map(|t| t.elements()).sum()
    }

    #[test]
    fn order_covers_every_tensor_once() {
        let mut o = backward_order(&A);
        o.push(0);
        assert_eq!(o.len(), A.tensor_count());
        let mut s = o.clone();
        s.sort();
        s.dedup();
        assert_eq!(s.len(), A.tensor_count());
        let names = A.tensors();
        assert_eq!(names[o[0]].name, "ln.weight");
        assert_eq!(names[o[2]].name, "straturi.1.mlp.2.weight");
        assert_eq!(names[o[13]].name, "straturi.1.ln1.bias");
        assert_eq!(names[o[14]].name, "straturi.0.mlp.2.weight");
        assert_eq!(names[o[o.len() - 2]].name, "emb_pozitie.weight");
    }

    #[test]
    fn first_bad_in_backward_order() {
        let mut g = zeros();
        // layer 1 MLP in (fc weight) gets +inf, everything below it NaN, the token table NaN too
        let fc1 = 2 + PER_LAYER + 8;
        g[offset(fc1)] = f32::INFINITY;
        for i in [2 + PER_LAYER + 6, 2 + 4, 1, 0] {
            g[offset(i) + 1] = f32::NAN;
        }
        g[offset(2 + PER_LAYER + 10)] = 3.5; // the clean tensor above: MLP out
        let r = locate(&A, &g, None).unwrap();
        let k = r.first.unwrap();
        assert_eq!(r.tensors[k].name, "straturi.1.mlp.0.weight");
        assert_eq!(r.tensors[k].pos_inf, 1);
        assert_eq!(r.bad_tensors, 5);
        assert_eq!(r.micro, Micro::Unknown);
        let v = r.verdict(&A);
        assert!(v.contains("stratul 1 din 2, MLP, intrarea"), "{v}");
        let l = r.lines(10);
        assert!(
            l[0].starts_with(
                "deasupra (curat, 4 tensori): cel mai mare |g| 3.500e0 in straturi.1.mlp.2.weight"
            ),
            "{l:?}"
        );
        assert_eq!(l.len(), 6);
    }

    #[test]
    fn only_the_token_table_means_the_head() {
        let mut g = zeros();
        g[3] = f32::NEG_INFINITY;
        let acc = zeros();
        let r = locate(&A, &g, Some(&acc)).unwrap();
        assert_eq!(r.first, None);
        assert_eq!(r.token_table.neg_inf, 1);
        assert_eq!(r.micro, Micro::Last);
        assert!(r.verdict(&A).contains("la cap"));
        let mut acc2 = zeros();
        acc2[7] = f32::NAN;
        assert_eq!(locate(&A, &g, Some(&acc2)).unwrap().micro, Micro::Earlier);
        assert!(locate(&A, &g[1..], None).is_err());
        assert!(locate(&A, &zeros(), None).unwrap().clean());
    }

    #[test]
    fn guard_halves_skips_grows_and_stops() {
        let mut s = ScaleGuard::new(16384.0, 1024.0, 3, 2).unwrap();
        assert_eq!(s.after_norm(0.5), Verdict::Apply { next_s: 16384.0 });
        assert_eq!(s.after_norm(f32::NAN), Verdict::Skip { next_s: 8192.0 });
        assert_eq!(
            s.after_norm(f32::INFINITY),
            Verdict::Skip { next_s: 4096.0 }
        );
        assert_eq!(s.after_norm(f32::NAN), Verdict::Stop);
        let mut s = ScaleGuard::new(16384.0, 1024.0, 3, 2).unwrap();
        s.after_norm(f32::NAN);
        for _ in 0..2 {
            assert_eq!(s.after_norm(1.0), Verdict::Apply { next_s: 8192.0 });
        }
        assert_eq!(s.after_norm(1.0), Verdict::Apply { next_s: 16384.0 });
        for _ in 0..10 {
            assert_eq!(
                s.after_norm(1.0),
                Verdict::Apply { next_s: 16384.0 },
                "plafonul"
            );
        }
        let mut f = ScaleGuard::new(2048.0, 1024.0, 3, 9).unwrap();
        assert_eq!(f.after_norm(f32::NAN), Verdict::Skip { next_s: 1024.0 });
        assert_eq!(f.after_norm(f32::NAN), Verdict::Stop, "podeaua");
        assert!(ScaleGuard::new(1000.0, 1024.0, 3, 2).is_err());
        assert!(ScaleGuard::new(1024.0, 2048.0, 3, 2).is_err());
        let p = ScaleGuard::proposed(16384.0).unwrap();
        assert!(p.line().contains("S acum 16384"));
    }

    #[test]
    fn probe_scale_powers_of_two_only() {
        assert_eq!(probe_scale(8192.0).unwrap(), 8192.0);
        assert_eq!(probe_scale(16384.0).unwrap(), 16384.0);
        assert_eq!(probe_scale(1024.0).unwrap(), 1024.0);
        for bad in [512.0, 32768.0, 12000.0, f32::NAN, f32::INFINITY, -8192.0] {
            assert!(probe_scale(bad).is_err(), "{bad}");
        }
    }
}
