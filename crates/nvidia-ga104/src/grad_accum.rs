//! C-170 G3 (b) — **gradient accumulation** in the training engine (`docs/C-170_G3_ADUNAREA_LOTURILOR.md`): one
//! optimizer step over `n` micro-batches, the way Kronos's lab does it (`(loss / n).backward()` per micro-batch, the
//! gradients summed in order, then `clip_grad_norm_(1.0)` and one AdamW step).
//!
//! No new GPU program: every micro-batch is the forward and backward pass of [`Plan::grads_only`] with the loss
//! scaled by `1/n` (exact for `n` a power of two, so every gradient comes out exactly `g_i / n`), the sum is `vadd`,
//! and the optimizer launches are [`Plan::opt_only`]. The extra board memory is one flat f32 area `acc`
//! (`4 · n_params` bytes) after the plan's arena:
//! - micro-batch 0 writes its gradients straight into `acc` (the same plan with `g = acc`);
//! - micro-batches 1 … n−2 write into `g`, then `acc = acc + g`;
//! - micro-batch n−1 writes into `g`, then `g = acc + g`, then the norm, the clipping and the step on `g`.
//!
//! The CPU writes each micro-batch's batch before its launches (the plan's batch slots, as today) and reads each
//! micro-batch's losses after it; the reported loss is their mean. Tested **only in SIMULARE** (T414,
//! `tests/sim_c170_g3_accum.rs`); nothing here has run on a board.
//!
//! Step 2 (`docs/C-170_G3_ADUNAREA_LOTURILOR.md` §6, session 389): the **mixed** step ([`Accum::micro_mixed`]). The
//! backward pass keeps the loss scale S, the optimizer runs on S·n ([`Plan::step_mixed_accum`], `1/(S·n)` from
//! [`Accum::mixed_uploads`]); every micro-batch is that step's list cut at [`opt_start`], with the same three roles
//! as above. Tested **only in SIMULARE** (T415, `tests/sim_c170_g3_accum_mixed.rs`).

use alloc::vec::Vec;

use gpu_compute::train::{AdamW, Recipe};
use gpu_core::error::{GpuError, GpuResult};

use crate::batch_ram::RamCopy;
use crate::opt_step as os;
use crate::train_step::{Launch, MAX_NORM, MixedLaunch, Plan, Prog, RES_INV_SCALE};
use crate::transfer::COPY_UNIT;

fn bad(why: &'static str) -> GpuError {
    GpuError::InvalidArgument(why)
}

/// The largest accumulation the engine accepts (the lab uses 8).
pub const MAX_MICRO: usize = 64;
/// Alignment of the `acc` area.
pub const ALIGN: u64 = 0x100;

/// Gradient accumulation over `n` micro-batches for the plans that share one arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Accum {
    /// Micro-batches per optimizer step (a power of two, 1 … [`MAX_MICRO`]).
    pub n: usize,
    /// Board address of the accumulation area (`4 · n_params` bytes; unused at `n = 1`).
    pub acc: u64,
    /// End of the arena with `acc` (exclusive).
    pub end: u64,
}

impl Accum {
    /// `n` micro-batches on `plan`'s arena: `acc` right after [`Plan::bytes`], aligned. Refuses `n` that is not a
    /// power of two (then `g / n` would round and the sum would not be PyTorch's) and a plan whose m, v live in RAM.
    pub fn new(plan: &Plan, n: usize) -> GpuResult<Self> {
        if n == 0 || n > MAX_MICRO || !n.is_power_of_two() {
            return Err(bad("adunare: n trebuie sa fie 1, 2, 4, … 64"));
        }
        if plan.m == 0 || plan.v == 0 {
            return Err(bad("adunare: doar planul cu m, v pe placa"));
        }
        let acc = (plan.base + plan.bytes()).div_ceil(ALIGN) * ALIGN;
        let end = acc + if n > 1 { 4 * plan.n_params as u64 } else { 0 };
        Ok(Self { n, acc, end })
    }

    /// C-210 M-1 (`docs/C-210_M1_STAREA_IN_RAM.md`): [`Accum::new`] for a plan whose AdamW m, v live in host RAM
    /// (a `_mv_ram` plan, [`crate::adam_ram`]): `acc` right after its (smaller) arena. Refuses a plan with m, v on
    /// the board (that one takes [`Accum::new`]).
    pub fn new_ram(plan: &Plan, n: usize) -> GpuResult<Self> {
        if n == 0 || n > MAX_MICRO || !n.is_power_of_two() {
            return Err(bad("adunare: n trebuie sa fie 1, 2, 4, … 64"));
        }
        if !plan.mv_in_ram() {
            return Err(bad("adunare: planul tine m, v pe placa (Accum::new)"));
        }
        let acc = (plan.base + plan.bytes()).div_ceil(ALIGN) * ALIGN;
        let end = acc + if n > 1 { 4 * plan.n_params as u64 } else { 0 };
        Ok(Self { n, acc, end })
    }

    /// C-210 M-1: [`Accum::micro_mixed_shared`] (`adamw_513`) with the optimizer step left to [`crate::adam_ram`]:
    /// the same launches as `micro_mixed_shared` except that the last micro-batch ends **before** `opt:pas`, and the
    /// step's arguments (m, v = 0, over the whole flat buffers) come back with it (`None` for the other
    /// micro-batches). Built from [`Plan::step_mixed_accum_until_opt`], so it works on a plan with m, v in RAM and on
    /// one with m, v on the board (there it is `micro_mixed_shared` minus its last launch).
    pub fn micro_mixed_shared_ram(
        &self,
        plan: &Plan,
        i: usize,
        opt: &AdamW,
        step: u32,
        loss_scale: f32,
    ) -> GpuResult<(Vec<MixedLaunch>, Option<os::Args>)> {
        if i >= self.n {
            return Err(bad("adunare: micro-lotul e in afara pasului"));
        }
        if step == 0 {
            return Err(bad("adunare: pasii incep de la 1"));
        }
        self.opt_scale(loss_scale)?;
        let (mut list, a) = plan.step_mixed_accum_until_opt(opt, step, loss_scale, self.n)?;
        if self.n == 1 {
            return Ok((list, Some(a)));
        }
        let cut = opt_start(&list).ok_or(bad("adunare mixta: lista fara optimizator"))?;
        let after = list.split_off(cut);
        if i == 0 {
            return Ok((list, None));
        }
        let n_params = plan.n_params;
        if i + 1 < self.n {
            list.push(MixedLaunch::Std(Plan::vadd_launch(
                (self.acc, plan.g, self.acc),
                n_params,
                "adunare:acc",
            )?));
            return Ok((list, None));
        }
        list.push(MixedLaunch::Std(Plan::vadd_launch(
            (self.acc, plan.g, plan.g),
            n_params,
            "adunare:final",
        )?));
        list.extend(after);
        Ok((list, Some(a)))
    }

    /// Bytes of board memory the accumulation adds to the arena (0 at `n = 1`).
    pub fn extra_bytes(&self) -> u64 {
        self.end - self.acc
    }

    /// The factor of the loss of every micro-batch: `1/n` (exact).
    pub fn loss_scale(&self) -> f32 {
        1.0 / self.n as f32
    }

    /// What the CPU writes once, before the first step (besides [`Plan::uploads`]): `acc` = 0 (the rows of
    /// `emb_pozitie` past the text length are never written, in `acc` as in `g`).
    pub fn uploads(&self, plan: &Plan) -> Vec<(u64, Vec<u8>)> {
        if self.n == 1 {
            return Vec::new();
        }
        alloc::vec![(self.acc, alloc::vec![0u8; 4 * plan.n_params])]
    }

    /// The launches of micro-batch `i` (0 … n−1) of optimizer step `step` (1, 2, …). `plan` = the plan of that
    /// micro-batch (its batch slot and batch, the shared arena). At `n = 1` this is exactly [`Plan::step`].
    pub fn micro(
        &self,
        plan: &Plan,
        i: usize,
        recipe: Recipe,
        opt: &AdamW,
        step: u32,
    ) -> GpuResult<Vec<Launch>> {
        if i >= self.n {
            return Err(bad("adunare: micro-lotul e in afara pasului"));
        }
        if step == 0 {
            return Err(bad("adunare: pasii incep de la 1"));
        }
        if self.n == 1 {
            return plan.step(recipe, opt, step);
        }
        let n_params = plan.n_params;
        let s = self.loss_scale();
        if i == 0 {
            let mut first = plan.clone();
            first.g = self.acc;
            return first.grads_only(s);
        }
        let mut out = plan.grads_only(s)?;
        if i + 1 < self.n {
            out.push(Plan::vadd_launch(
                (self.acc, plan.g, self.acc),
                n_params,
                "adunare:acc",
            )?);
        } else {
            out.push(Plan::vadd_launch(
                (self.acc, plan.g, plan.g),
                n_params,
                "adunare:final",
            )?);
            out.extend(plan.opt_only(recipe, opt, step)?);
        }
        Ok(out)
    }

    /// All the launches of optimizer step `step`, one list per micro-batch (`plans[i]` = the plan of micro-batch i).
    pub fn step(
        &self,
        plans: &[Plan],
        recipe: Recipe,
        opt: &AdamW,
        step: u32,
    ) -> GpuResult<Vec<Vec<Launch>>> {
        if plans.len() != self.n {
            return Err(bad("adunare: cate un plan pe micro-lot"));
        }
        plans
            .iter()
            .enumerate()
            .map(|(i, p)| self.micro(p, i, recipe, opt, step))
            .collect()
    }

    /// C-170 G3 (b) step 2 (`docs/C-170_G3_ADUNAREA_LOTURILOR.md` §6): the optimizer's loss scale of the mixed
    /// accumulation, S·n (the backward pass keeps S). Refuses S·n above 2²⁴ or S not a power of two in [1, 2²⁴].
    pub fn opt_scale(&self, loss_scale: f32) -> GpuResult<f32> {
        let b = loss_scale.to_bits();
        let sn = loss_scale * self.n as f32;
        if !(1.0..=16_777_216.0).contains(&loss_scale) || b & 0x007f_ffff != 0 || sn > 16_777_216.0
        {
            return Err(bad("adunare mixta: S putere a lui 2 si S*n <= 2^24"));
        }
        Ok(sn)
    }

    /// C-170 G3 (b) step 2: what the CPU writes once for the mixed accumulation, instead of
    /// [`Plan::mixed_uploads`]: `1/(S·n)` at `res + 16` of `plan` (the plan whose optimizer runs: the last
    /// micro-batch's batch slot). At `n = 1` this is `plan.mixed_uploads(S)`.
    pub fn mixed_uploads(&self, plan: &Plan, loss_scale: f32) -> GpuResult<Vec<(u64, Vec<u8>)>> {
        let sn = self.opt_scale(loss_scale)?;
        Ok(alloc::vec![(
            plan.res + RES_INV_SCALE,
            (1.0 / sn).to_le_bytes().to_vec()
        )])
    }

    /// C-170 G3 (b) step 2: the launches of micro-batch `i` of optimizer step `step` of the **mixed** step (S =
    /// `loss_scale`). Built from [`Plan::step_mixed_accum`] cut at [`opt_start`]: micro-batch 0 = the part before the
    /// cut of the plan with `g = acc`; 1 … n−2 = the part before the cut + `acc = acc + g`; n−1 = the part before the
    /// cut + `g = acc + g` + the part after it (the optimizer, once, on S·n). At `n = 1` this is
    /// [`Plan::step_mixed`].
    #[allow(clippy::too_many_arguments)]
    pub fn micro_mixed(
        &self,
        plan: &Plan,
        i: usize,
        recipe: Recipe,
        opt: &AdamW,
        step: u32,
        loss_scale: f32,
    ) -> GpuResult<Vec<MixedLaunch>> {
        if i >= self.n {
            return Err(bad("adunare: micro-lotul e in afara pasului"));
        }
        if step == 0 {
            return Err(bad("adunare: pasii incep de la 1"));
        }
        self.opt_scale(loss_scale)?;
        if self.n == 1 {
            return plan.step_mixed(recipe, opt, step, loss_scale);
        }
        let mut target = plan.clone();
        if i == 0 {
            target.g = self.acc;
        }
        let mut list = target.step_mixed_accum(recipe, opt, step, loss_scale, self.n)?;
        let cut = opt_start(&list).ok_or(bad("adunare mixta: lista fara optimizator"))?;
        let after = list.split_off(cut);
        if i == 0 {
            return Ok(list);
        }
        let n_params = plan.n_params;
        if i + 1 < self.n {
            list.push(MixedLaunch::Std(Plan::vadd_launch(
                (self.acc, plan.g, self.acc),
                n_params,
                "adunare:acc",
            )?));
        } else {
            list.push(MixedLaunch::Std(Plan::vadd_launch(
                (self.acc, plan.g, plan.g),
                n_params,
                "adunare:final",
            )?));
            list.extend(after);
        }
        Ok(list)
    }

    /// C-205 p. 2, the completion Kronos asked for (`docs/C-205_ZONE_COMUNE.md`): [`Accum::micro_mixed`] with **every
    /// micro-batch on the same plan** (`g` untouched): micro-batch 0 = the part before the cut of `plan` itself
    /// (gradients into `g`, not into `acc`), followed by the copy [`Accum::first_copy`] (`acc = g`, bit for bit, the
    /// copy program); 1 … n−1 = exactly [`Accum::micro_mixed`]. So the part before the cut is the same list for every
    /// micro-batch of one plan, and the OS can run all n chains on one set of chain zones and tables, one after the
    /// other, instead of n − 1 copies. At `n = 1` this is [`Plan::step_mixed`] (no copy). Tested only in SIMULARE
    /// (T495, `tests/sim_c205_zone_comune.rs`).
    #[allow(clippy::too_many_arguments)]
    pub fn micro_mixed_shared(
        &self,
        plan: &Plan,
        i: usize,
        recipe: Recipe,
        opt: &AdamW,
        step: u32,
        loss_scale: f32,
    ) -> GpuResult<Vec<MixedLaunch>> {
        if i != 0 || self.n == 1 {
            return self.micro_mixed(plan, i, recipe, opt, step, loss_scale);
        }
        if step == 0 {
            return Err(bad("adunare: pasii incep de la 1"));
        }
        self.opt_scale(loss_scale)?;
        let mut list = plan.step_mixed_accum(recipe, opt, step, loss_scale, self.n)?;
        let cut = opt_start(&list).ok_or(bad("adunare mixta: lista fara optimizator"))?;
        list.truncate(cut);
        Ok(list)
    }

    /// C-205 p. 2: the copy that follows micro-batch 0 of [`Accum::micro_mixed_shared`]: `g` → `acc`, `4 · n_params`
    /// bytes, for the copy program (`transfer::copy_cbuf` / `copy_qmd`, the same program as the batch copies of 1.9).
    /// Refuses `n = 1` (no `acc`), a size that is not a multiple of 16 bytes (the copy would write past `acc`) and
    /// `acc` overlapping `g`.
    pub fn first_copy(&self, plan: &Plan) -> GpuResult<RamCopy> {
        if self.n == 1 {
            return Err(bad("adunare: la n = 1 nu exista acc"));
        }
        let bytes = 4 * plan.n_params as u64;
        if bytes == 0 || !bytes.is_multiple_of(COPY_UNIT) {
            return Err(bad("adunare: copia g -> acc nu e multiplu de 16 octeti"));
        }
        if bytes != self.extra_bytes() {
            return Err(bad("adunare: planul nu e cel al lui acc"));
        }
        if plan.g < self.acc + bytes && self.acc < plan.g + bytes {
            return Err(bad("adunare: g si acc se suprapun"));
        }
        Ok(RamCopy {
            src: plan.g,
            dst: self.acc,
            bytes,
        })
    }

    /// e25-revizie-motor K4 (`docs/C-210_K1_TAIEREA_LA_ADUNARE.md`): the whole step of [`Accum::micro_mixed_shared`]
    /// in one call — one entry per micro-batch, in order: its list and the copy to run **right after** it. Only
    /// micro-batch 0 carries a copy ([`Accum::first_copy`], `acc = g`), so a binding that runs the entries in order
    /// cannot forget it (without it the accumulation would silently lose micro-batch 0 at step 1 and keep the last
    /// step's partial sum afterwards). At `n = 1`: one entry, [`Plan::step_mixed`], no copy. The lists are exactly
    /// `micro_mixed_shared`'s. SIMULARE only (T501).
    #[allow(clippy::type_complexity)]
    pub fn micro_mixed_shared_all(
        &self,
        plan: &Plan,
        recipe: Recipe,
        opt: &AdamW,
        step: u32,
        loss_scale: f32,
    ) -> GpuResult<Vec<(Vec<MixedLaunch>, Option<RamCopy>)>> {
        let mut out = Vec::with_capacity(self.n);
        for i in 0..self.n {
            let list = self.micro_mixed_shared(plan, i, recipe, opt, step, loss_scale)?;
            let copy = if i == 0 && self.n > 1 {
                Some(self.first_copy(plan)?)
            } else {
                None
            };
            out.push((list, copy));
        }
        Ok(out)
    }

    /// e25-revizie-motor K1 (`docs/C-210_K1_TAIEREA_LA_ADUNARE.md`): checks, on the CPU, that every norm launch of
    /// `list` (`gnorm`, tags `opt:norma-*`) compares the norm with **S·n·[`MAX_NORM`]** for this accumulation — so the
    /// clipping starts at a mean-gradient norm of 1.0, as Kronos's `clip_grad_norm_(…, 1.0)`. A list built with
    /// another `n` (e.g. a hand-written 2 while `n` = 4 micro-batches are summed and 1/(S·4) is uploaded) clips at
    /// 2/4 = 0.5 and is refused here. Returns how many norm launches were checked (0 for a list cut before the
    /// optimizer: micro-batches 0 … n−2). Reads only the launches' arguments; nothing is sent to the board.
    pub fn check_clip(&self, list: &[MixedLaunch], loss_scale: f32) -> GpuResult<usize> {
        let want = MAX_NORM * self.opt_scale(loss_scale)?;
        let mut seen = 0;
        for l in list {
            if let MixedLaunch::Std(x) = l
                && x.prog == Prog::Gnorm
                && x.tag.starts_with("opt:norma")
            {
                if clip_arg(x).to_bits() != want.to_bits() {
                    return Err(bad(
                        "adunare: taierea normei nu e la 1,0 pe media micro-lotilor (lista facuta cu alt n)",
                    ));
                }
                seen += 1;
            }
        }
        Ok(seen)
    }

    /// C-170 G3 (a), CALCUL: the bytes one accumulation `vadd` moves over `n_params` f32 (reads `a` and `b`, writes
    /// `o`). Not measured.
    pub fn vadd_traffic(n_params: usize) -> u64 {
        12 * n_params as u64
    }
}

/// C-216 (proba-24, session 549, `docs/C-216_PROBA24_LANSAREA_2868.md`): the shape of one whole step as the OS sends
/// [`Accum::micro_mixed_shared`] on the shared zones (OS P6-447 / P6-600): micro-batch 0 = its part before the cut, then
/// the copy `acc = g`, then its loss copy; micro-batches 1 … n−2 = their part (without the `weight_copies` QMDs that
/// [`weights_once`] leaves out) + `adunare:acc` + their loss copy; micro-batch n−1 = its part (without them) +
/// `adunare:final` + the `tail` (its copies out and the optimizer). `pre_cut` counts micro-batch 0's QMDs before the
/// cut, its `batch_copies` RAM copies (they come first) and the weight copies (right after them) included.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SharedStepLayout {
    /// Micro-batches per step (2 … [`MAX_MICRO`]).
    pub n: usize,
    /// QMDs of micro-batch 0 before the cut (batch copies and weight copies included).
    pub pre_cut: usize,
    /// The RAM path's batch copies at the head of every micro-batch (0 without it).
    pub batch_copies: usize,
    /// QMDs [`weights_once`] leaves out of micro-batches 1 … n−1 (0 without `--greutati-o-data`).
    pub weight_copies: usize,
    /// QMDs after `adunare:final` (the last micro-batch's copies out and the optimizer).
    pub tail: usize,
}

/// Where one launch of a [`SharedStepLayout`] step sits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepSpot {
    /// QMD `at` of micro-batch `micro`'s part before the cut, = QMD `list_at` of micro-batch 0's part (the list the
    /// step profile names).
    Part {
        micro: usize,
        at: usize,
        list_at: usize,
    },
    /// A QMD the OS adds after a part: `"adunare: copia acc = g"`, `"adunare:acc"`, `"adunare:final"` or
    /// `"copia pierderilor"`.
    Added { micro: usize, what: &'static str },
    /// QMD `at` of the tail (after `adunare:final`).
    Tail { at: usize },
}

impl SharedStepLayout {
    fn check(&self) -> GpuResult<()> {
        if self.n < 2 || self.n > MAX_MICRO {
            return Err(bad("pasul pe zone comune: n intre 2 si 64"));
        }
        if self.batch_copies + self.weight_copies > self.pre_cut {
            return Err(bad(
                "pasul pe zone comune: copiile nu incap in partea dinaintea taieturii",
            ));
        }
        Ok(())
    }

    /// QMDs micro-batch `m` sends, its added ones included (the tail in the last).
    pub fn micro_len(&self, m: usize) -> GpuResult<usize> {
        self.check()?;
        if m >= self.n {
            return Err(bad("pasul pe zone comune: micro-lotul e in afara pasului"));
        }
        let part = if m == 0 {
            self.pre_cut
        } else {
            self.pre_cut - self.weight_copies
        };
        Ok(if m + 1 == self.n {
            part + 1 + self.tail
        } else {
            part + 2
        })
    }

    /// QMDs of the whole step.
    pub fn total(&self) -> GpuResult<usize> {
        let mut t = 0;
        for m in 0..self.n {
            t += self.micro_len(m)?;
        }
        Ok(t)
    }

    /// Where launch `i` (0-based, in send order) of the step sits; `None` past the end. Arithmetic only.
    pub fn spot(&self, i: usize) -> GpuResult<Option<StepSpot>> {
        let mut start = 0;
        for m in 0..self.n {
            let len = self.micro_len(m)?;
            if i < start + len {
                let a = i - start;
                let part = if m == 0 {
                    self.pre_cut
                } else {
                    self.pre_cut - self.weight_copies
                };
                if a < part {
                    let list_at = if m == 0 || a < self.batch_copies {
                        a
                    } else {
                        a + self.weight_copies
                    };
                    return Ok(Some(StepSpot::Part {
                        micro: m,
                        at: a,
                        list_at,
                    }));
                }
                let b = a - part;
                return Ok(Some(match (m == 0, m + 1 == self.n, b) {
                    (true, _, 0) => StepSpot::Added {
                        micro: m,
                        what: "adunare: copia acc = g",
                    },
                    (false, false, 0) => StepSpot::Added {
                        micro: m,
                        what: "adunare:acc",
                    },
                    (_, true, 0) => StepSpot::Added {
                        micro: m,
                        what: "adunare:final",
                    },
                    (_, false, _) => StepSpot::Added {
                        micro: m,
                        what: "copia pierderilor",
                    },
                    (_, true, t) => StepSpot::Tail { at: t - 1 },
                }));
            }
            start += len;
        }
        Ok(None)
    }
}

/// e25-revizie-motor VITEZA nr. 4 (`docs/C-210_V4_GREUTATI_O_DATA.md`): which QMDs of a finished 8-bit list remake the
/// kept int8 copies of the weights ([`crate::q8_train::Q8Kind::Weight`]), one entry per QMD, for [`weights_once`].
pub fn weight_copy_mask_q8(kinds: &[crate::q8_train::Q8Kind]) -> Vec<bool> {
    kinds
        .iter()
        .map(|k| matches!(k, crate::q8_train::Q8Kind::Weight { .. }))
        .collect()
}

/// VITEZA nr. 4: the same mask from the launch tags of the step's profile ([`crate::train_profile::StepProfile::tags`],
/// in send order): the int8 weight copies ([`crate::train_profile::Q8_COPY_TAG`]) **and** the `f16_copy` of the
/// weights at the start of the step ([`crate::train_profile::F16_COPY_TAG`], under `--pas-q8` the token table of the
/// head). The `f16_copy` of `dlogits` (another tag) is not a weight copy and stays.
pub fn weight_copy_mask_tags(tags: &[&str]) -> Vec<bool> {
    use crate::train_profile::{F16_COPY_TAG, Q8_COPY_TAG};
    tags.iter()
        .map(|t| *t == Q8_COPY_TAG || *t == F16_COPY_TAG)
        .collect()
}

/// e25-revizie-motor VITEZA nr. 4 (`docs/C-210_V4_GREUTATI_O_DATA.md`): the QMDs micro-batch `i` (0 … n−1) of an
/// `n`-fold accumulation sends, out of one micro-batch's finished list `qmds` (`is_copy[k]` = QMD k remakes a copy of
/// the weights: [`weight_copy_mask_q8`] / [`weight_copy_mask_tags`]). The weights change only at `opt:pas`, at the
/// end of micro-batch n−1, so micro-batch 0 remakes the copies and micro-batches 1 … n−1 read them: those get the list
/// **without** the copies. Returns the QMDs and how many were left out (0 at i = 0, at n = 1, or for a list without
/// copies: then the list as it is).
///
/// **Only with the shared zones** ([`Accum::micro_mixed_shared`]: every micro-batch on the same plan, so on the same
/// copy areas). On today's [`Accum::micro_mixed`] micro-batch 0 runs on a plan with its own areas and the others
/// would read the copies of the step before (T503, V4-3). Refused: `is_copy` of another length, `n` not a power of
/// two in 1 … [`MAX_MICRO`], `i >= n`, and copies that are not one block (a copy after a launch that is not one: the
/// copies lead the step, after the batch copies of the RAM path if any; anything else means the mask is not this
/// list's). Reads only the two slices; nothing is sent to the board. SIMULARE only.
pub fn weights_once(
    qmds: &[u64],
    is_copy: &[bool],
    i: usize,
    n: usize,
) -> GpuResult<(Vec<u64>, usize)> {
    if is_copy.len() != qmds.len() {
        return Err(bad("greutati o data: cate un semn pe QMD"));
    }
    if n == 0 || n > MAX_MICRO || !n.is_power_of_two() {
        return Err(bad("greutati o data: n trebuie sa fie 1, 2, 4, … 64"));
    }
    if i >= n {
        return Err(bad("greutati o data: micro-lotul e in afara pasului"));
    }
    // the copies may follow the batch copies of the RAM path (not marked); after the first marked copy, every copy
    // must come before any other launch of the step.
    let first = is_copy.iter().position(|c| *c);
    if let Some(f) = first {
        let end = f + is_copy[f..].iter().take_while(|c| **c).count();
        if is_copy[end..].iter().any(|c| *c) {
            return Err(bad(
                "greutati o data: o copie a greutatilor dupa o lansare de calcul (nu la inceputul pasului)",
            ));
        }
    }
    if i == 0 || n == 1 || first.is_none() {
        return Ok((qmds.to_vec(), 0));
    }
    let out: Vec<u64> = qmds
        .iter()
        .zip(is_copy)
        .filter(|(_, c)| !**c)
        .map(|(q, _)| *q)
        .collect();
    let gone = qmds.len() - out.len();
    Ok((out, gone))
}

/// C-170 G3 (b) step 2: where the optimizer starts in a mixed step's list — the first launch tagged `opt:` (at
/// `adamw_513` the norm's `opt:norma-parti`, at `sgd` the 1×1×1 `opt:descalare`). Everything before it is the
/// forward and backward pass. `None` for a list without an optimizer.
pub fn opt_start(list: &[MixedLaunch]) -> Option<usize> {
    list.iter().position(|l| l.tag().starts_with("opt:"))
}

/// The `max_norm` argument of one `gnorm` launch (at 0x4c of its arguments, [`crate::gnorm::Args::cbuf`]).
fn clip_arg(x: &Launch) -> f32 {
    f32::from_le_bytes([x.cbuf[0x4c], x.cbuf[0x4d], x.cbuf[0x4e], x.cbuf[0x4f]])
}

/// e25-revizie-motor K1, for the report: the mean-gradient norm at which `list` starts clipping when `n`
/// micro-batches are summed at loss scale `loss_scale` (S) — `max_norm / (S·n)` of its first norm launch. 1.0 is
/// Kronos's rule; a list built with a hand-written 2 at n = 4 gives 0.5. `None` for a list without a norm launch or
/// a non-positive S·n. So the OS can print the clipping it really does, instead of a fixed "taiere 1,0".
pub fn clip_threshold(list: &[MixedLaunch], loss_scale: f32, n: usize) -> Option<f32> {
    let sn = loss_scale * n as f32;
    if sn.is_nan() || sn <= 0.0 {
        return None;
    }
    list.iter().find_map(|l| match l {
        MixedLaunch::Std(x) if x.prog == Prog::Gnorm && x.tag.starts_with("opt:norma") => {
            Some(clip_arg(x) / sn)
        }
        _ => None,
    })
}

// ---- C-210 VITEZA nr. 5 step (4a) (session 492, `docs/C-210_V5_ADUNAREA_IN_COADA.md` §4): the plan without `acc` ----
// Variant A: `g` itself holds the sum. Micro-batch 0 writes the gradients into `g` (today's list); micro-batches
// 1 … n−1 ADD into `g`; the optimizer runs on `g` as today. The tied token table is summed in a small area `tab`:
// `cap-dW` writes `tab`, `emb_back simboluri` adds into `tab`, one `vadd` adds `tab` into the table's rows of `g` —
// `acc + (cap + s)`, today's order. The 8-bit dW products and the column sums switch to "add" in the `finish_*`
// stages (step 4b: `mm_s8_v9::dw_into`, `colsum_tab_add`); this step returns which launches those are.

/// What one launch that names an address of `g` does with it ([`no_g_role`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoGRole {
    /// An 8-bit dW product (`inapoi:*-dW`, not the head): adds through `dw_into` at `finish` (step 4b).
    Dw,
    /// A column sum (bias, γ / β: `colsum`): adds through `colsum_tab_add` at `finish` (step 4b).
    ColSum,
    /// `emb_back inapoi:pozitii` (writes the position table): mode `Add` at micro-batches 1 … n−1.
    EmbPos,
    /// `inapoi:cap-dW` (the tied head's dW, the token table): into `tab` at micro-batches 1 … n−1.
    HeadDw,
    /// `emb_back inapoi:simboluri` (adds onto the head's dW): into `tab` at micro-batches 1 … n−1.
    EmbTok,
    /// `gnorm` / `opt_step` of the optimizer: read `g` (unchanged).
    Reader,
}

/// The role of `l` in the plan without `acc`, from its program and tag; `None` for a launch that has no role (one
/// that names `g` without a role makes [`no_g_map`] refuse the list).
pub fn no_g_role(l: &MixedLaunch) -> Option<NoGRole> {
    match l {
        MixedLaunch::Tc { tag, .. } if *tag == "inapoi:cap-dW" => Some(NoGRole::HeadDw),
        MixedLaunch::Tc { tag, .. } if tag.starts_with("inapoi:") && tag.ends_with("-dW") => {
            Some(NoGRole::Dw)
        }
        MixedLaunch::Std(x) => match (x.prog, x.tag) {
            (Prog::Colsum, t) if t.starts_with("inapoi:") => Some(NoGRole::ColSum),
            (Prog::EmbBack, "inapoi:pozitii") => Some(NoGRole::EmbPos),
            (Prog::EmbBack, "inapoi:simboluri") => Some(NoGRole::EmbTok),
            (Prog::Gnorm | Prog::OptStep, t) if t.starts_with("opt:") => Some(NoGRole::Reader),
            _ => None,
        },
        _ => None,
    }
}

/// Every address a launch names: the 64-bit words of the arguments (from 0x28) for a plain launch, the four
/// operands of a tensor-core product, the operands of the other kinds.
fn named(l: &MixedLaunch) -> Vec<u64> {
    let words = |cb: &[u8]| -> Vec<u64> {
        cb[0x28..]
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| u64::from_le_bytes(*c))
            .collect()
    };
    match l {
        MixedLaunch::Std(x)
        | MixedLaunch::AttnTc(x)
        | MixedLaunch::Attn0Tc(x)
        | MixedLaunch::AttnFwdTc(x) => words(&x.cbuf),
        MixedLaunch::Tc { args, .. } => alloc::vec![args.a, args.b, args.c, args.bias],
        MixedLaunch::TcGelu { args, .. } => alloc::vec![args.a, args.b, args.c, args.u],
        MixedLaunch::TcGeluFwd { args, .. } => {
            alloc::vec![args.tc.a, args.tc.b, args.tc.c, args.tc.bias, args.act]
        }
        MixedLaunch::TcRes { args, .. } => {
            alloc::vec![args.tc.a, args.tc.b, args.tc.c, args.tc.bias, args.res]
        }
    }
}

fn u32_at(cb: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([cb[at], cb[at + 1], cb[at + 2], cb[at + 3]])
}

fn u64_at(cb: &[u8], at: usize) -> u64 {
    let mut b = [0u8; 8];
    b.copy_from_slice(&cb[at..at + 8]);
    u64::from_le_bytes(b)
}

/// The byte ranges of `g` a producer writes (`[start, end)`); empty for a reader.
fn written(l: &MixedLaunch, role: NoGRole) -> Vec<(u64, u64)> {
    match (l, role) {
        (MixedLaunch::Tc { args, .. }, NoGRole::Dw | NoGRole::HeadDw) => {
            alloc::vec![(args.c, args.c + 4 * u64::from(args.m) * u64::from(args.n))]
        }
        (MixedLaunch::Std(x), NoGRole::ColSum) => {
            // crate::colsum::Args::cbuf: s0 / s1 at 0x48 / 0x50, c at 0x5c, the mode at 0x60 (1 = LayerNorm: s1 too)
            let (s0, s1, c) = (
                u64_at(&x.cbuf, 0x48),
                u64_at(&x.cbuf, 0x50),
                u32_at(&x.cbuf, 0x5c),
            );
            let len = 4 * u64::from(c);
            let mut v = alloc::vec![(s0, s0 + len)];
            if u32_at(&x.cbuf, 0x60) == 1 {
                v.push((s1, s1 + len));
            }
            v
        }
        (MixedLaunch::Std(x), NoGRole::EmbPos) => {
            // crate::emb_back::Args::cbuf: g at 0x48, C at 0x50; one row per segment (the grid's y), rows 0 … T−1
            let (g, c) = (u64_at(&x.cbuf, 0x48), u64::from(u32_at(&x.cbuf, 0x50)));
            alloc::vec![(g, g + 4 * c * u64::from(x.grid[1]))]
        }
        _ => Vec::new(),
    }
}

/// The map of `g` in one micro-batch's list (CALCUL on the host; nothing is sent to the board).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NoGMap {
    /// Per launch of the list: its role, or `None` (the launch does not name `g`).
    pub roles: Vec<Option<NoGRole>>,
    /// Bytes of `g` written by the producers (disjoint ranges; `emb_back simboluri` is inside `cap-dW`).
    pub covered: u64,
    /// The token table = the range `cap-dW` writes: (address in `g`, bytes).
    pub table: (u64, u64),
}

impl NoGMap {
    /// How many launches have role `r`.
    pub fn count(&self, r: NoGRole) -> usize {
        self.roles.iter().filter(|x| **x == Some(r)).count()
    }

    /// The launches the `finish_*` stages must switch to "add" at micro-batches 1 … n−1 (step 4b): dW and sums.
    pub fn add_mask(&self) -> Vec<bool> {
        self.roles
            .iter()
            .map(|r| matches!(r, Some(NoGRole::Dw | NoGRole::ColSum)))
            .collect()
    }
}

/// VITEZA nr. 5 step (4a): who writes and who reads `g` (`[g, g + 4 · n_params)`) in `list` (a whole mixed step, or
/// its part before the optimizer). Refuses: a launch that names `g` without a role (a producer the plan would forget
/// — the K4 kind of mistake), a producer after the optimizer or a reader before it, a written range outside `g`, two
/// written ranges that overlap, not exactly one `cap-dW` / `simboluri` / `pozitii`, and `simboluri` outside the
/// head's range. Reads only the launches' arguments.
pub fn no_g_map(list: &[MixedLaunch], g: u64, n_params: usize) -> GpuResult<NoGMap> {
    let end = g + 4 * n_params as u64;
    let cut = opt_start(list).unwrap_or(list.len());
    let mut roles = Vec::with_capacity(list.len());
    let mut ranges: Vec<(u64, u64)> = Vec::new();
    let mut table = None;
    let mut tok = None;
    for (k, l) in list.iter().enumerate() {
        let names_g = named(l).iter().any(|&a| a >= g && a < end);
        let role = no_g_role(l);
        match (names_g, role) {
            (false, _) => {
                roles.push(None);
                continue;
            }
            (true, None) => return Err(bad("fara g: o lansare atinge g si nu are rol")),
            (true, Some(r)) => {
                if (r == NoGRole::Reader) != (k >= cut) {
                    return Err(bad(
                        "fara g: producator dupa optimizator sau cititor inainte",
                    ));
                }
                roles.push(Some(r));
                match r {
                    NoGRole::EmbTok => {
                        if tok.is_some() {
                            return Err(bad("fara g: mai multe emb_back simboluri"));
                        }
                        let MixedLaunch::Std(x) = l else {
                            return Err(bad("fara g: simboluri"));
                        };
                        tok = Some(u64_at(&x.cbuf, 0x48));
                    }
                    NoGRole::HeadDw => {
                        if table.is_some() {
                            return Err(bad("fara g: mai multe cap-dW"));
                        }
                        let w = written(l, r);
                        table = Some((w[0].0, w[0].1 - w[0].0));
                        ranges.extend(w);
                    }
                    _ => ranges.extend(written(l, r)),
                }
            }
        }
    }
    let table = table.ok_or(bad("fara g: lipseste cap-dW"))?;
    let tok = tok.ok_or(bad("fara g: lipseste emb_back simboluri"))?;
    if tok < table.0 || tok >= table.0 + table.1 {
        return Err(bad("fara g: simboluri in afara tabelului cap-dW"));
    }
    let pos = roles
        .iter()
        .filter(|r| **r == Some(NoGRole::EmbPos))
        .count();
    if pos != 1 {
        return Err(bad("fara g: nu exact un emb_back pozitii"));
    }
    ranges.sort_unstable();
    let mut covered = 0;
    for (k, &(a, b)) in ranges.iter().enumerate() {
        if a < g || b > end || b <= a {
            return Err(bad("fara g: o zona scrisa in afara lui g"));
        }
        if k > 0 && ranges[k - 1].1 > a {
            return Err(bad("fara g: doua zone scrise se suprapun"));
        }
        covered += b - a;
    }
    Ok(NoGMap {
        roles,
        covered,
        table,
    })
}

/// VITEZA nr. 5 step (4a), variant A: gradient accumulation over `n` micro-batches with `g` as the sum and a small
/// area `tab` for the token table, instead of [`Accum`]'s `acc`. SIMULARE / CALCUL only; **not complete** until step
/// (4b) switches the dW products and the column sums to "add" at `finish` — until then nothing here goes to a board.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NoG {
    /// Micro-batches per optimizer step (a power of two, 1 … [`MAX_MICRO`]).
    pub n: usize,
    /// Board address of `tab` (right after the plan's arena, aligned; unused at `n = 1`).
    pub tab: u64,
    /// End of the arena with `tab` (exclusive).
    pub end: u64,
    /// The token table's rows of `g`: (address, bytes), from [`NoGMap::table`].
    pub table: (u64, u64),
}

impl NoG {
    /// `n` micro-batches on `plan`'s arena with the table of `map` (the map of this plan's list).
    pub fn new(plan: &Plan, n: usize, map: &NoGMap) -> GpuResult<Self> {
        if n == 0 || n > MAX_MICRO || !n.is_power_of_two() {
            return Err(bad("fara g: n trebuie sa fie 1, 2, 4, … 64"));
        }
        let (t, tb) = map.table;
        if tb == 0 || tb % 4 != 0 || t < plan.g || t + tb > plan.g + 4 * plan.n_params as u64 {
            return Err(bad("fara g: tabelul nu e in g-ul planului"));
        }
        let tab = (plan.base + plan.bytes()).div_ceil(ALIGN) * ALIGN;
        let end = tab + if n > 1 { tb } else { 0 };
        Ok(Self {
            n,
            tab,
            end,
            table: map.table,
        })
    }

    /// Bytes the plan adds to the arena (0 at `n = 1`).
    pub fn extra_bytes(&self) -> u64 {
        self.end - self.tab
    }

    /// CALCUL: bytes saved against [`Accum`] (`4 · n_params` of `acc`) for the same plan and `n`.
    pub fn saved_vs_accum(&self, plan: &Plan) -> u64 {
        if self.n == 1 {
            return 0;
        }
        4 * plan.n_params as u64 - self.extra_bytes()
    }

    /// The launches of micro-batch `i` (0 … n−1), before `finish`, and the mask of the launches `finish` must switch
    /// to "add" (all `false` at i = 0). i = 0: the part before the optimizer of [`Plan::step_mixed_accum`], unchanged
    /// (it writes `g`; no copy). i ≥ 1: the same part with `cap-dW` → `tab`, `simboluri` → `tab`, `pozitii` in mode
    /// `Add`, then `vadd` (table of `g`, `tab`, table of `g`); at i = n − 1 followed by the optimizer as today. At
    /// n = 1: [`Plan::step_mixed`]. The list of i ≥ 1 is **wrong without step (4b)** (dW and sums would overwrite the sum).
    #[allow(clippy::too_many_arguments)]
    pub fn micro(
        &self,
        plan: &Plan,
        i: usize,
        recipe: Recipe,
        opt: &AdamW,
        step: u32,
        loss_scale: f32,
    ) -> GpuResult<(Vec<MixedLaunch>, Vec<bool>)> {
        if i >= self.n {
            return Err(bad("fara g: micro-lotul e in afara pasului"));
        }
        if step == 0 {
            return Err(bad("adunare: pasii incep de la 1"));
        }
        let acc = Accum {
            n: self.n,
            acc: self.tab,
            end: self.end,
        };
        acc.opt_scale(loss_scale)?;
        if self.n == 1 {
            let l = plan.step_mixed(recipe, opt, step, loss_scale)?;
            let k = l.len();
            return Ok((l, alloc::vec![false; k]));
        }
        let mut list = plan.step_mixed_accum(recipe, opt, step, loss_scale, self.n)?;
        let cut = opt_start(&list).ok_or(bad("adunare mixta: lista fara optimizator"))?;
        let after = list.split_off(cut);
        let map = no_g_map(&list, plan.g, plan.n_params)?;
        if map.table != self.table {
            return Err(bad("fara g: tabelul listei nu e cel al planului"));
        }
        if i == 0 {
            let k = list.len();
            return Ok((list, alloc::vec![false; k]));
        }
        let mask = map.add_mask();
        let (t0, tb) = self.table;
        for (l, r) in list.iter_mut().zip(&map.roles) {
            match (l, r) {
                (MixedLaunch::Tc { args, .. }, Some(NoGRole::HeadDw)) => args.c = self.tab,
                (MixedLaunch::Std(x), Some(NoGRole::EmbTok)) => {
                    let at = u64_at(&x.cbuf, 0x48) - t0 + self.tab;
                    x.cbuf[0x48..0x50].copy_from_slice(&at.to_le_bytes());
                }
                (MixedLaunch::Std(x), Some(NoGRole::EmbPos)) => {
                    x.cbuf[0x54..0x58].copy_from_slice(&1u32.to_le_bytes());
                }
                _ => {}
            }
        }
        let mut mask = mask;
        list.push(MixedLaunch::Std(Plan::vadd_launch(
            (t0, self.tab, t0),
            (tb / 4) as usize,
            "adunare:tabel",
        )?));
        mask.push(false);
        if i + 1 == self.n {
            mask.extend(core::iter::repeat_n(false, after.len()));
            list.extend(after);
        }
        Ok((list, mask))
    }
}
