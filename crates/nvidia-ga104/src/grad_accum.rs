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
