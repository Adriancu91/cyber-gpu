//! C-157 point 2 after os-390 (`docs/C-157_P2_LOT_PRIN_RAM.md`): the batch and the results of a **resident** training
//! step through a pinned RAM staging area, moved by the copy program (`transfer::COPY_B128`) inside the step's own
//! list, instead of word by word through the VRAM window.
//!
//! - [`via_ram`]: the staging bytes (what the CPU writes before the step), the copies RAM → arena (one per area of
//!   [`Plan::batch_uploads`]) and the copies arena → RAM (the areas of [`Plan::step_reads`]);
//! - [`pack_via_ram`]: the control zone with the copies in front of the step's launches and behind them (the same
//!   slot layout as [`crate::train_step::pack`]);
//! - [`results`]: the per-row losses and the gradient norm, read from the staging area after the wait.
//!
//! Only additions; nothing in [`crate::train_step`] changes. Tested on `gpu_sim` only (T209, SIMULARE).

use alloc::vec::Vec;

use gpu_core::error::{GpuError, GpuResult};

use crate::qmd::{MAX_SHARED_BYTES, SharedMemory};
use crate::train_step::{
    Attn0Programs, Launch, MixedLaunch, Plan, Prog, SLOT, TcPick, TcPrograms, pack,
};
use crate::transfer::{COPY_UNIT, copy_cbuf, copy_qmd};

fn bad(why: &'static str) -> GpuError {
    GpuError::InvalidArgument(why)
}

/// Where each area starts in the staging area (256-byte steps, as the arena).
const STAGE_ALIGN: usize = 256;

/// One copy the copy program does (GPU VAs, `bytes` a multiple of 16).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RamCopy {
    pub src: u64,
    pub dst: u64,
    pub bytes: u64,
}

/// What one step needs to move its batch in and its results out through RAM.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ViaRam {
    /// The staging area as the CPU writes it before the step (batch areas, zero-padded; the result areas zero).
    pub staging: Vec<u8>,
    /// RAM → arena, one per area of [`Plan::batch_uploads`], in its order.
    pub copies_in: Vec<RamCopy>,
    /// Arena → RAM: the per-row losses, then `res` (the gradient norm).
    pub copies_out: Vec<RamCopy>,
    /// (offset in the staging area, bytes) of the per-row losses and of the norm, for [`results`].
    pub loss_at: (usize, usize),
    pub norm_at: (usize, usize),
}

fn round16(n: u64) -> u64 {
    n.div_ceil(COPY_UNIT) * COPY_UNIT
}

fn round_stage(n: usize) -> usize {
    n.div_ceil(STAGE_ALIGN) * STAGE_ALIGN
}

/// The staging bytes and copies for the batch (`inputs`, `targets`) of `plan` (a resident plan, after
/// [`Plan::rebatch`] for this batch), with the staging area at `staging_va` (a GPU VA of pinned RAM, 256-byte
/// aligned). Refuses everything [`Plan::batch_uploads`] refuses, a misaligned staging area, or an area of the arena
/// whose 16-byte rounding would not fit in its 256-byte allocation.
pub fn via_ram(plan: &Plan, inputs: &[u32], targets: &[u32], staging_va: u64) -> GpuResult<ViaRam> {
    check_stage(staging_va)?;
    staged(plan, &plan.batch_uploads(inputs, targets)?, staging_va)
}

/// C-198 step 1.9 (`docs/C-198_1.9_BUCATI_PRIN_RAM.md`): [`via_ram`] for a resident **patch** plan (after
/// [`Plan::rebatch_patches`] for these `windows`, on either slot of [`Plan::with_batch_slots_patches`]): one copy in per
/// area of [`Plan::batch_uploads_patches`] (4: the windows hold inputs and targets), the same two copies out. Everything
/// that takes a [`ViaRam`] ([`pack_via_ram`], the `pack_mixed_fast_via_ram` family, [`results`]) works unchanged. Refuses
/// what [`Plan::batch_uploads_patches`] refuses and a misaligned staging area. SIMULARE only (T485).
pub fn via_ram_patches(plan: &Plan, windows: &[u32], staging_va: u64) -> GpuResult<ViaRam> {
    check_stage(staging_va)?;
    staged(plan, &plan.batch_uploads_patches(windows)?, staging_va)
}

/// C-216 (proba-24, session 549, `docs/C-216_PROBA24_LANSAREA_2868.md`): the **largest** staging area a batch of this
/// resident plan's shape can need — [`via_ram`] / [`via_ram_patches`] on a batch whose token lists are as long as they
/// can get (every input id distinct, up to the vocabulary: the plan's own room for the lists). The staging of one batch
/// grows with its number of distinct ids (the segment lists `off` / `dst` are uploaded at their length), so a layout
/// that places several batches one after the other (the OS's micro-batches at `(j + 1) · a_stage`) must space them by
/// this, not by the first batch's: otherwise a batch with more distinct ids than the first puts its loss area (the
/// copy out, written by the board after its part) over the start of the next batch's staging. Arithmetic on the host;
/// refuses a plan that is not resident.
pub fn staging_len_max(plan: &Plan) -> GpuResult<u64> {
    let vocab = plan.arch.vocab;
    let k = plan.patch_k();
    let rows = plan.batch * plan.len;
    let id = |r: usize| (r % vocab) as u32;
    let v = if k > 0 {
        // windows [B, (n+1)·K]: the n input patches of every text distinct, the last patch (targets only) 0.
        let mut w = alloc::vec![0u32; plan.batch * (plan.len + 1) * k];
        for b in 0..plan.batch {
            for i in 0..plan.len * k {
                w[b * (plan.len + 1) * k + i] = id(b * plan.len * k + i);
            }
        }
        via_ram_patches(&plan.rebatch_patches(&w)?, &w, 0)?
    } else {
        let x: Vec<u32> = (0..rows).map(id).collect();
        let y = alloc::vec![0u32; rows];
        via_ram(&plan.rebatch(&x)?, &x, &y, 0)?
    };
    Ok(v.staging.len() as u64)
}

fn check_stage(staging_va: u64) -> GpuResult<()> {
    if !staging_va.is_multiple_of(STAGE_ALIGN as u64) {
        return Err(bad("lot prin RAM: zona de tranzit nealiniata la 256"));
    }
    Ok(())
}

/// The staging area and copies for the batch areas `ups` and the results of `plan`.
fn staged(plan: &Plan, ups: &[(u64, Vec<u8>)], staging_va: u64) -> GpuResult<ViaRam> {
    let mut staging: Vec<u8> = Vec::new();
    let mut copies_in = Vec::with_capacity(ups.len());
    for (dst, bytes) in ups {
        if !dst.is_multiple_of(STAGE_ALIGN as u64) {
            return Err(bad("lot prin RAM: zona arenei nealiniata"));
        }
        let at = staging.len();
        let n = round16(bytes.len() as u64);
        // The arena allocates every area in 256-byte blocks plus a 256-byte gap, so the rounded copy stays inside.
        if n > round_stage(bytes.len()) as u64 + STAGE_ALIGN as u64 {
            return Err(bad("lot prin RAM: rotunjirea iese din zona arenei"));
        }
        staging.extend_from_slice(bytes);
        staging.resize(at + round_stage(n as usize), 0);
        copies_in.push(RamCopy {
            src: staging_va + at as u64,
            dst: *dst,
            bytes: n,
        });
    }
    let reads = plan.step_reads();
    let mut copies_out = Vec::with_capacity(reads.len());
    let mut at_out = [(0usize, 0usize); 2];
    for (k, (src, len)) in reads.iter().enumerate() {
        if !src.is_multiple_of(STAGE_ALIGN as u64) {
            return Err(bad("lot prin RAM: rezultatul nealiniat"));
        }
        let at = staging.len();
        let n = round16(*len);
        staging.resize(at + round_stage(n as usize), 0);
        copies_out.push(RamCopy {
            src: *src,
            dst: staging_va + at as u64,
            bytes: n,
        });
        at_out[k] = (at, *len as usize);
    }
    Ok(ViaRam {
        staging,
        copies_in,
        copies_out,
        loss_at: at_out[0],
        norm_at: at_out[1],
    })
}

/// How many launches [`pack_via_ram`] adds to a step's list.
pub fn extra_launches(v: &ViaRam) -> usize {
    v.copies_in.len() + v.copies_out.len()
}

/// The control zone (bytes at `zone_va`) and the QMD addresses, in launch order: the copies in, the step's `list`,
/// the copies out. The copy program is at `copy_va`; every slot is [`SLOT`] bytes (cbuf at +0, QMD at +0x100), as
/// [`crate::train_step::pack`] lays out the step's own launches.
pub fn pack_via_ram(
    list: &[Launch],
    prog_va: impl Fn(Prog) -> u64,
    copy_va: u64,
    zone_va: u64,
    v: &ViaRam,
) -> GpuResult<(Vec<u8>, Vec<u64>)> {
    if !copy_va.is_multiple_of(256) || !zone_va.is_multiple_of(256) {
        return Err(bad(
            "lot prin RAM: programul de copiere sau zona nealiniate",
        ));
    }
    let n_in = v.copies_in.len();
    let list_va = zone_va + SLOT * n_in as u64;
    let (list_bytes, list_qmds) = pack(list, prog_va, list_va)?;
    let mut bytes = Vec::with_capacity((extra_launches(v) + list.len()) * SLOT as usize);
    let mut qmds = Vec::with_capacity(extra_launches(v) + list.len());
    let put_copy = |bytes: &mut Vec<u8>, qmds: &mut Vec<u64>, c: &RamCopy| -> GpuResult<()> {
        let at = bytes.len();
        let cb_va = zone_va + at as u64;
        let cb = copy_cbuf(c.src, c.dst, c.bytes)?;
        let q = copy_qmd(copy_va, cb_va, c.bytes)?.to_bytes()?;
        bytes.resize(at + SLOT as usize, 0);
        bytes[at..at + cb.len()].copy_from_slice(&cb);
        bytes[at + 0x100..at + 0x100 + q.len()].copy_from_slice(&q);
        qmds.push(cb_va + 0x100);
        Ok(())
    };
    for c in &v.copies_in {
        put_copy(&mut bytes, &mut qmds, c)?;
    }
    bytes.extend_from_slice(&list_bytes);
    qmds.extend_from_slice(&list_qmds);
    for c in &v.copies_out {
        put_copy(&mut bytes, &mut qmds, c)?;
    }
    Ok((bytes, qmds))
}

/// C-157, center note 25 Nov 11:55 request 1 (`docs/C-157_COPIERE_IN_PARALEL.md`): [`pack_via_ram`] for the **mixed**
/// step with the fast `mm_tc` programs — the copies in (RAM → arena), the list packed by
/// [`crate::train_step::pack_mixed_fast`] (same picks: `mm_tc_v4` where it fits, else `mm_tc_pf`), the copies out
/// (arena → RAM). With `step_bytes = Some(s)` the copies get the same SM shared-memory step `s` as the list, so the whole
/// submission keeps one step. Returns the zone, the QMD addresses in launch order and the pick of every launch of the
/// list (as `pack_mixed_fast`; the copies are not in it). SIMULARE only (T241).
#[allow(clippy::type_complexity)]
pub fn pack_mixed_fast_via_ram(
    list: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    step_bytes: Option<u32>,
    copy_va: u64,
    zone_va: u64,
    v: &ViaRam,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    pack_mixed_fast_via_ram_attn(list, prog_va, progs, None, step_bytes, copy_va, zone_va, v)
}

/// C-157 (session 244, `docs/C-157_ATTN_BACK_TC.md` §5): [`pack_mixed_fast_via_ram`] for a list that may hold
/// `MixedLaunch::AttnTc` (`train_step::attn_tc_list`), packed by `train_step::pack_mixed_fast_attn` with
/// the tensor-core attention program `attn` (`None` only when the list has none). With `None` and no `AttnTc` it is
/// [`pack_mixed_fast_via_ram`] byte for byte. SIMULARE only. A list with `MixedLaunch::Attn0Tc` is refused (as by
/// `pack_mixed_fast_attn`): use [`pack_mixed_fast_via_ram_attn2`].
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn pack_mixed_fast_via_ram_attn(
    list: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    attn: Option<crate::train_step::AttnTcProgram>,
    step_bytes: Option<u32>,
    copy_va: u64,
    zone_va: u64,
    v: &ViaRam,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    if list.iter().any(|l| matches!(l, MixedLaunch::Attn0Tc(_))) {
        return Err(bad(
            "pas-mixt: lista are attn_back_tile0_tc: foloseste pack_mixed_fast_via_ram_attn2",
        ));
    }
    pack_mixed_fast_via_ram_attn2(
        list, prog_va, progs, attn, 0, step_bytes, copy_va, zone_va, v,
    )
}

/// C-157 (session 250, `docs/C-157_ATTN_BACK0_TC_LEGAT.md`): [`pack_mixed_fast_via_ram_attn`] for a list that may
/// also hold `MixedLaunch::Attn0Tc` (`train_step::attn0_tc_list`), packed by `train_step::pack_mixed_fast_attn2` with
/// `attn_back_tile0_tc` at `attn0_va` (0 = not loaded). With `attn0_va = 0` and no `Attn0Tc` it is
/// [`pack_mixed_fast_via_ram_attn`] byte for byte. SIMULARE only.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn pack_mixed_fast_via_ram_attn2(
    list: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    attn: Option<crate::train_step::AttnTcProgram>,
    attn0_va: u64,
    step_bytes: Option<u32>,
    copy_va: u64,
    zone_va: u64,
    v: &ViaRam,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    pack_mixed_fast_via_ram_attn3(
        list,
        prog_va,
        progs,
        attn,
        Attn0Programs {
            tc: attn0_va,
            v4: 0,
        },
        step_bytes,
        copy_va,
        zone_va,
        v,
    )
}

/// C-157 (session 252, `docs/C-157_ATTN_BACK0_TC_V4_LEGAT.md`): [`pack_mixed_fast_via_ram_attn2`] with both dS
/// programs, packed by `train_step::pack_mixed_fast_attn3` (an aligned `Attn0Tc` goes to `attn_back_tile0_tc_v4` when
/// `attn0.v4` is loaded). With `attn0.v4 = 0` it is [`pack_mixed_fast_via_ram_attn2`] byte for byte. SIMULARE only.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn pack_mixed_fast_via_ram_attn3(
    list: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    attn: Option<crate::train_step::AttnTcProgram>,
    attn0: Attn0Programs,
    step_bytes: Option<u32>,
    copy_va: u64,
    zone_va: u64,
    v: &ViaRam,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    pack_mixed_fast_via_ram_attn4(
        list, prog_va, progs, attn, None, attn0, step_bytes, copy_va, zone_va, v,
    )
}

/// C-157 (session 253, `docs/C-157_ATTN_BACK_TC16_V4_LEGAT.md`): [`pack_mixed_fast_via_ram_attn3`] with the fast
/// variant of the second attention program, packed by `train_step::pack_mixed_fast_attn4` (an aligned `AttnTc` goes
/// to `attn_back_tile_tc16_v4` / `_v4pf` when `attn_fast` is loaded). With `attn_fast = None` it is
/// [`pack_mixed_fast_via_ram_attn3`] byte for byte. SIMULARE only.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn pack_mixed_fast_via_ram_attn4(
    list: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    attn: Option<crate::train_step::AttnTcProgram>,
    attn_fast: Option<crate::train_step::AttnTcFast>,
    attn0: Attn0Programs,
    step_bytes: Option<u32>,
    copy_va: u64,
    zone_va: u64,
    v: &ViaRam,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    pack_mixed_fast_via_ram_attn5(
        list, prog_va, progs, 0, attn, attn_fast, attn0, step_bytes, copy_va, zone_va, v,
    )
}

/// C-157 p.2 after os-476 (`docs/C-157_OS476.md`): [`pack_mixed_fast_via_ram_attn4`] with `mm_tc_v5` as well
/// (`v5_va`, 256-aligned; 0 = not loaded), packed by `train_step::pack_mixed_fast_attn5` (an aligned `Tc` goes to
/// `mm_tc_v5` when it is loaded). With `v5_va = 0` it is [`pack_mixed_fast_via_ram_attn4`] byte for byte. SIMULARE
/// only.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn pack_mixed_fast_via_ram_attn5(
    list: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    v5_va: u64,
    attn: Option<crate::train_step::AttnTcProgram>,
    attn_fast: Option<crate::train_step::AttnTcFast>,
    attn0: Attn0Programs,
    step_bytes: Option<u32>,
    copy_va: u64,
    zone_va: u64,
    v: &ViaRam,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    pack_mixed_fast_via_ram_attn6(
        list, prog_va, progs, v5_va, 0, attn, attn_fast, attn0, step_bytes, copy_va, zone_va, v,
    )
}

/// C-157 p.2 (session 264, `docs/C-157_MM_TC_V6_IN_PAS.md`): [`pack_mixed_fast_via_ram_attn5`] with `mm_tc_v6` as
/// well (`v6_va`, 256-aligned; 0 = not loaded), packed by `train_step::pack_mixed_fast_attn6` (an aligned `Tc` goes to
/// `mm_tc_v6` when it is loaded, before `mm_tc_v5`). With `v6_va = 0` it is [`pack_mixed_fast_via_ram_attn5`] byte for
/// byte. SIMULARE only.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn pack_mixed_fast_via_ram_attn6(
    list: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    v5_va: u64,
    v6_va: u64,
    attn: Option<crate::train_step::AttnTcProgram>,
    attn_fast: Option<crate::train_step::AttnTcFast>,
    attn0: Attn0Programs,
    step_bytes: Option<u32>,
    copy_va: u64,
    zone_va: u64,
    v: &ViaRam,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    pack_mixed_fast_via_ram_attn7(
        list, prog_va, progs, v5_va, v6_va, 0, attn, attn_fast, attn0, step_bytes, copy_va,
        zone_va, v,
    )
}

/// C-157 p.2 (session 275, `docs/C-157_OS490_V7_IN_PAS.md`): [`pack_mixed_fast_via_ram_attn6`] with `mm_tc_v7` as
/// well (`v7_va`, 256-aligned; 0 = not loaded), packed by `train_step::pack_mixed_fast_attn7` (an aligned `Tc` goes to
/// `mm_tc_v7` when it is loaded, before `mm_tc_v6`). With `v7_va = 0` it is [`pack_mixed_fast_via_ram_attn6`] byte for
/// byte. SIMULARE only.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn pack_mixed_fast_via_ram_attn7(
    list: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    v5_va: u64,
    v6_va: u64,
    v7_va: u64,
    attn: Option<crate::train_step::AttnTcProgram>,
    attn_fast: Option<crate::train_step::AttnTcFast>,
    attn0: Attn0Programs,
    step_bytes: Option<u32>,
    copy_va: u64,
    zone_va: u64,
    v: &ViaRam,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    pack_mixed_fast_via_ram_attn8(
        list, prog_va, progs, v5_va, v6_va, v7_va, None, attn, attn_fast, attn0, step_bytes,
        copy_va, zone_va, v,
    )
}

/// C-168 p.3 G7 (session 280, `docs/C-168_V8_PLAN.md`): [`pack_mixed_fast_via_ram_attn7`] with `mm_tc_v8` /
/// `mm_tc_v8n` as well (`v8`; `None` = not loaded), packed by `train_step::pack_mixed_fast_attn8` (an aligned `Tc`
/// takes the program picked by waves). With `v8 = None` it is [`pack_mixed_fast_via_ram_attn7`] byte for byte.
/// SIMULARE only.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn pack_mixed_fast_via_ram_attn8(
    list: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    v5_va: u64,
    v6_va: u64,
    v7_va: u64,
    v8: Option<crate::train_step::V8Programs>,
    attn: Option<crate::train_step::AttnTcProgram>,
    attn_fast: Option<crate::train_step::AttnTcFast>,
    attn0: Attn0Programs,
    step_bytes: Option<u32>,
    copy_va: u64,
    zone_va: u64,
    v: &ViaRam,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    pack_mixed_fast_via_ram_attn8k(
        list, prog_va, progs, v5_va, v6_va, v7_va, v8, 0, attn, attn_fast, attn0, step_bytes,
        copy_va, zone_va, v,
    )
}

/// C-168 p.3 after os-503 (session 288, `docs/C-168_OS503_G7.md`): [`pack_mixed_fast_via_ram_attn8`] with the
/// long-sum guard `long_k`, packed by `train_step::pack_mixed_fast_attn8k` (a product with `k ≥ long_k` goes to
/// `mm_tc_v7` when it is loaded). `long_k = 0` = [`pack_mixed_fast_via_ram_attn8`] byte for byte. SIMULARE only.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn pack_mixed_fast_via_ram_attn8k(
    list: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    v5_va: u64,
    v6_va: u64,
    v7_va: u64,
    v8: Option<crate::train_step::V8Programs>,
    long_k: u32,
    attn: Option<crate::train_step::AttnTcProgram>,
    attn_fast: Option<crate::train_step::AttnTcFast>,
    attn0: Attn0Programs,
    step_bytes: Option<u32>,
    copy_va: u64,
    zone_va: u64,
    v: &ViaRam,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    pack_mixed_fast_via_ram_attn9(
        list, prog_va, progs, v5_va, v6_va, v7_va, v8, long_k, 0, attn, attn_fast, attn0,
        step_bytes, copy_va, zone_va, v,
    )
}

/// C-168 p.4 step 4 (session 289, `docs/C-168_ATTN_FWD_TC_PLAN.md` §11): [`pack_mixed_fast_via_ram_attn8k`] with
/// `attn_fwd_tc` as well (`attn_fwd_va`, 0 = not loaded), the list packed by `train_step::pack_mixed_fast_attn9` (every
/// `MixedLaunch::AttnFwdTc` of `train_step::attn_fwd_tc_list` on `attn_fwd_tc`). `attn_fwd_va = 0` and no
/// `AttnFwdTc` = [`pack_mixed_fast_via_ram_attn8k`] byte for byte. SIMULARE only (T305).
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn pack_mixed_fast_via_ram_attn9(
    list: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    v5_va: u64,
    v6_va: u64,
    v7_va: u64,
    v8: Option<crate::train_step::V8Programs>,
    long_k: u32,
    attn_fwd_va: u64,
    attn: Option<crate::train_step::AttnTcProgram>,
    attn_fast: Option<crate::train_step::AttnTcFast>,
    attn0: Attn0Programs,
    step_bytes: Option<u32>,
    copy_va: u64,
    zone_va: u64,
    v: &ViaRam,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    pack_mixed_fast_via_ram_attn10(
        list,
        prog_va,
        progs,
        v5_va,
        v6_va,
        v7_va,
        v8,
        long_k,
        attn_fwd_va,
        None,
        attn,
        attn_fast,
        attn0,
        step_bytes,
        copy_va,
        zone_va,
        v,
    )
}

/// C-168 p.5 P5b (session 291, `docs/C-168_P5_LIPIRE_PLAN.md` §7): [`pack_mixed_fast_via_ram_attn9`] with the GELU'
/// variants of the fast programs as well (`gelu_fast`, `None` = not loaded), the list packed by
/// `train_step::pack_mixed_fast_attn10`. `gelu_fast = None` = [`pack_mixed_fast_via_ram_attn9`] byte for byte.
/// SIMULARE only (T307).
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn pack_mixed_fast_via_ram_attn10(
    list: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    v5_va: u64,
    v6_va: u64,
    v7_va: u64,
    v8: Option<crate::train_step::V8Programs>,
    long_k: u32,
    attn_fwd_va: u64,
    gelu_fast: Option<crate::train_step::GeluFast>,
    attn: Option<crate::train_step::AttnTcProgram>,
    attn_fast: Option<crate::train_step::AttnTcFast>,
    attn0: Attn0Programs,
    step_bytes: Option<u32>,
    copy_va: u64,
    zone_va: u64,
    v: &ViaRam,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    pack_mixed_fast_via_ram_attn11(
        list,
        prog_va,
        progs,
        v5_va,
        v6_va,
        v7_va,
        v8,
        long_k,
        attn_fwd_va,
        gelu_fast,
        0,
        attn,
        attn_fast,
        attn0,
        step_bytes,
        copy_va,
        zone_va,
        v,
    )
}

/// C-168 p.3 P3g (session 292, `docs/C-168_V8R.md` §6): [`pack_mixed_fast_via_ram_attn10`] with `mm_tc_v8r` where the
/// waves pick v8 (`v8r_va`, 0 = not loaded = [`pack_mixed_fast_via_ram_attn10`] byte for byte), the list packed by
/// `train_step::pack_mixed_fast_attn11`. SIMULARE only (T309).
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn pack_mixed_fast_via_ram_attn11(
    list: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    v5_va: u64,
    v6_va: u64,
    v7_va: u64,
    v8: Option<crate::train_step::V8Programs>,
    long_k: u32,
    attn_fwd_va: u64,
    gelu_fast: Option<crate::train_step::GeluFast>,
    v8r_va: u64,
    attn: Option<crate::train_step::AttnTcProgram>,
    attn_fast: Option<crate::train_step::AttnTcFast>,
    attn0: Attn0Programs,
    step_bytes: Option<u32>,
    copy_va: u64,
    zone_va: u64,
    v: &ViaRam,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    pack_mixed_fast_via_ram_attn12(
        list,
        prog_va,
        progs,
        v5_va,
        v6_va,
        v7_va,
        v8,
        long_k,
        attn_fwd_va,
        gelu_fast,
        v8r_va,
        None,
        attn,
        attn_fast,
        attn0,
        step_bytes,
        copy_va,
        zone_va,
        v,
    )
}

/// C-168 p.5 P5c (session 293, `docs/C-168_P5_LIPIRE_PLAN.md` §9): [`pack_mixed_fast_via_ram_attn11`] with the `geluf`
/// variants of the fast programs (`gelu_fwd`, `None` = [`pack_mixed_fast_via_ram_attn11`] byte for byte), the list
/// packed by `train_step::pack_mixed_fast_attn12` (a `Plan::with_fused_gelu_fwd` plan). SIMULARE only (T310).
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn pack_mixed_fast_via_ram_attn12(
    list: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    v5_va: u64,
    v6_va: u64,
    v7_va: u64,
    v8: Option<crate::train_step::V8Programs>,
    long_k: u32,
    attn_fwd_va: u64,
    gelu_fast: Option<crate::train_step::GeluFast>,
    v8r_va: u64,
    gelu_fwd: Option<crate::train_step::GeluFwdFast>,
    attn: Option<crate::train_step::AttnTcProgram>,
    attn_fast: Option<crate::train_step::AttnTcFast>,
    attn0: Attn0Programs,
    step_bytes: Option<u32>,
    copy_va: u64,
    zone_va: u64,
    v: &ViaRam,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    pack_mixed_fast_via_ram_attn13(
        list,
        prog_va,
        progs,
        v5_va,
        v6_va,
        v7_va,
        v8,
        long_k,
        attn_fwd_va,
        gelu_fast,
        v8r_va,
        gelu_fwd,
        None,
        attn,
        attn_fast,
        attn0,
        step_bytes,
        copy_va,
        zone_va,
        v,
    )
}

/// C-168 p.5 P5d (session 294, `docs/C-168_P5_LIPIRE_PLAN.md` §12): [`pack_mixed_fast_via_ram_attn12`] with the `_res`
/// variants of the fast programs (`res_fwd`, `None` = [`pack_mixed_fast_via_ram_attn12`] byte for byte), the list
/// packed by `train_step::pack_mixed_fast_attn13` (a `Plan::with_fused_res_fwd` plan). SIMULARE only (T311).
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn pack_mixed_fast_via_ram_attn13(
    list: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    v5_va: u64,
    v6_va: u64,
    v7_va: u64,
    v8: Option<crate::train_step::V8Programs>,
    long_k: u32,
    attn_fwd_va: u64,
    gelu_fast: Option<crate::train_step::GeluFast>,
    v8r_va: u64,
    gelu_fwd: Option<crate::train_step::GeluFwdFast>,
    res_fwd: Option<crate::train_step::ResFast>,
    attn: Option<crate::train_step::AttnTcProgram>,
    attn_fast: Option<crate::train_step::AttnTcFast>,
    attn0: Attn0Programs,
    step_bytes: Option<u32>,
    copy_va: u64,
    zone_va: u64,
    v: &ViaRam,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    pack_mixed_fast_via_ram_attn14(
        list,
        prog_va,
        progs,
        v5_va,
        v6_va,
        v7_va,
        v8,
        long_k,
        attn_fwd_va,
        gelu_fast,
        v8r_va,
        gelu_fwd,
        res_fwd,
        None,
        attn,
        attn_fast,
        attn0,
        step_bytes,
        copy_va,
        zone_va,
        v,
    )
}

/// C-168 p.3 step 3 (session 297, `docs/C-168_P3_V9_IN_PAS.md`): [`pack_mixed_fast_via_ram_attn13`] with `mm_tc_v9`
/// (`v9`, `None` = [`pack_mixed_fast_via_ram_attn13`] byte for byte), the list packed by
/// `train_step::pack_mixed_fast_attn14`. SIMULARE only (T314).
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn pack_mixed_fast_via_ram_attn14(
    list: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    v5_va: u64,
    v6_va: u64,
    v7_va: u64,
    v8: Option<crate::train_step::V8Programs>,
    long_k: u32,
    attn_fwd_va: u64,
    gelu_fast: Option<crate::train_step::GeluFast>,
    v8r_va: u64,
    gelu_fwd: Option<crate::train_step::GeluFwdFast>,
    res_fwd: Option<crate::train_step::ResFast>,
    v9: Option<crate::train_step::V9Programs>,
    attn: Option<crate::train_step::AttnTcProgram>,
    attn_fast: Option<crate::train_step::AttnTcFast>,
    attn0: Attn0Programs,
    step_bytes: Option<u32>,
    copy_va: u64,
    zone_va: u64,
    v: &ViaRam,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    if !copy_va.is_multiple_of(256) || !zone_va.is_multiple_of(256) {
        return Err(bad(
            "lot prin RAM: programul de copiere sau zona nealiniate",
        ));
    }
    let n_in = v.copies_in.len();
    let list_va = zone_va + SLOT * n_in as u64;
    let (list_bytes, list_qmds, picks) = crate::train_step::pack_mixed_fast_attn14(
        list,
        prog_va,
        progs,
        v5_va,
        v6_va,
        v7_va,
        v8,
        long_k,
        attn_fwd_va,
        gelu_fast,
        v8r_va,
        gelu_fwd,
        res_fwd,
        v9,
        attn,
        attn_fast,
        attn0,
        step_bytes,
        list_va,
    )?;
    let copy_shared = SharedMemory {
        bytes: 0,
        max_bytes: MAX_SHARED_BYTES,
        barriers: 0,
    };
    let mut bytes = Vec::with_capacity(extra_launches(v) * SLOT as usize + list_bytes.len());
    let mut qmds = Vec::with_capacity(extra_launches(v) + list_qmds.len());
    let put_copy = |bytes: &mut Vec<u8>, qmds: &mut Vec<u64>, c: &RamCopy| -> GpuResult<()> {
        let at = bytes.len();
        let cb_va = zone_va + at as u64;
        let cb = copy_cbuf(c.src, c.dst, c.bytes)?;
        let qmd = copy_qmd(copy_va, cb_va, c.bytes)?;
        let q = match step_bytes {
            Some(s) => qmd.to_bytes_with_sm_config(&copy_shared, s)?,
            None => qmd.to_bytes()?,
        };
        bytes.resize(at + SLOT as usize, 0);
        bytes[at..at + cb.len()].copy_from_slice(&cb);
        bytes[at + 0x100..at + 0x100 + q.len()].copy_from_slice(&q);
        qmds.push(cb_va + 0x100);
        Ok(())
    };
    for c in &v.copies_in {
        put_copy(&mut bytes, &mut qmds, c)?;
    }
    bytes.extend_from_slice(&list_bytes);
    qmds.extend_from_slice(&list_qmds);
    for c in &v.copies_out {
        put_copy(&mut bytes, &mut qmds, c)?;
    }
    Ok((bytes, qmds, picks))
}

/// C-168 p.3 Z3 in the step (session 300, `docs/C-168_P3_Z3_IN_PAS.md`): [`pack_mixed_fast_via_ram_attn14`] that also
/// takes the **100 KiB** step of GA10x (`step_bytes = Some(`[`crate::qmd::SM_CONFIG_STEP_100K`]`)`): the whole zone —
/// the copies in, the list, the copies out — packed at 64 KiB, then
/// [`crate::train_step::lift_zone_to_sm_step_100k`] (one step for every launch). Any other `step_bytes` =
/// [`pack_mixed_fast_via_ram_attn14`] byte for byte. SIMULARE only (T316); on the board only after the probe P3j.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn pack_mixed_fast_via_ram_attn14_ga10x(
    list: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    v5_va: u64,
    v6_va: u64,
    v7_va: u64,
    v8: Option<crate::train_step::V8Programs>,
    long_k: u32,
    attn_fwd_va: u64,
    gelu_fast: Option<crate::train_step::GeluFast>,
    v8r_va: u64,
    gelu_fwd: Option<crate::train_step::GeluFwdFast>,
    res_fwd: Option<crate::train_step::ResFast>,
    v9: Option<crate::train_step::V9Programs>,
    attn: Option<crate::train_step::AttnTcProgram>,
    attn_fast: Option<crate::train_step::AttnTcFast>,
    attn0: Attn0Programs,
    step_bytes: Option<u32>,
    copy_va: u64,
    zone_va: u64,
    v: &ViaRam,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    let lift = step_bytes == Some(crate::qmd::SM_CONFIG_STEP_100K);
    let (mut zone, qmds, picks) = pack_mixed_fast_via_ram_attn14(
        list,
        prog_va,
        progs,
        v5_va,
        v6_va,
        v7_va,
        v8,
        long_k,
        attn_fwd_va,
        gelu_fast,
        v8r_va,
        gelu_fwd,
        res_fwd,
        v9,
        attn,
        attn_fast,
        attn0,
        if lift { Some(64 << 10) } else { step_bytes },
        copy_va,
        zone_va,
        v,
    )?;
    if lift {
        crate::train_step::lift_zone_to_sm_step_100k(&mut zone, &qmds, zone_va)?;
    }
    Ok((zone, qmds, picks))
}

/// C-168 p.3 (session 302, `docs/C-168_P3_TREAPTA_PE_LANSARE.md`): [`pack_mixed_fast_via_ram_attn14`] at 64 KiB, then
/// the step layout `tier` ([`crate::train_step::V9Tier`]): with [`crate::train_step::V9Step::PerLaunch`] only the v9
/// launches of the list go to 100 KiB — the copies in / out and every other launch stay at 64 KiB; with `Whole` the
/// whole zone (= [`pack_mixed_fast_via_ram_attn14_ga10x`] at 100 KiB when `wide_nt` is off). SIMULARE only (T318).
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn pack_mixed_fast_via_ram_attn14_tiered(
    list: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    v5_va: u64,
    v6_va: u64,
    v7_va: u64,
    v8: Option<crate::train_step::V8Programs>,
    long_k: u32,
    attn_fwd_va: u64,
    gelu_fast: Option<crate::train_step::GeluFast>,
    v8r_va: u64,
    gelu_fwd: Option<crate::train_step::GeluFwdFast>,
    res_fwd: Option<crate::train_step::ResFast>,
    v9: Option<crate::train_step::V9Programs>,
    attn: Option<crate::train_step::AttnTcProgram>,
    attn_fast: Option<crate::train_step::AttnTcFast>,
    attn0: Attn0Programs,
    tier: crate::train_step::V9Tier,
    copy_va: u64,
    zone_va: u64,
    v: &ViaRam,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    if tier.wide_nt && v8.is_none() {
        return Err(bad("v9 lat: fara numarul de SM-uri (v8)"));
    }
    let (mut zone, qmds, mut picks) = pack_mixed_fast_via_ram_attn14(
        list,
        prog_va,
        progs,
        v5_va,
        v6_va,
        v7_va,
        v8,
        long_k,
        attn_fwd_va,
        gelu_fast,
        v8r_va,
        gelu_fwd,
        res_fwd,
        v9,
        attn,
        attn_fast,
        attn0,
        Some(64 << 10),
        copy_va,
        zone_va,
        v,
    )?;
    crate::train_step::finish_tier(
        &mut zone,
        zone_va,
        list,
        &qmds,
        v.copies_in.len(),
        &mut picks,
        v9,
        v8,
        tier,
    )?;
    Ok((zone, qmds, picks))
}

/// C-168 p.3 (session 303, `docs/C-168_P3_TN_LAT.md`): [`pack_mixed_fast_via_ram_attn14_tiered`] with a
/// [`crate::train_step::V9TierWide`] (+ the dW widening); `wide_tn: false` = the `_tiered` packer byte for byte; the
/// copies stay at 64 KiB in `PerLaunch`. SIMULARE only (T319).
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn pack_mixed_fast_via_ram_attn14_tiered_wide(
    list: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    v5_va: u64,
    v6_va: u64,
    v7_va: u64,
    v8: Option<crate::train_step::V8Programs>,
    long_k: u32,
    attn_fwd_va: u64,
    gelu_fast: Option<crate::train_step::GeluFast>,
    v8r_va: u64,
    gelu_fwd: Option<crate::train_step::GeluFwdFast>,
    res_fwd: Option<crate::train_step::ResFast>,
    v9: Option<crate::train_step::V9Programs>,
    attn: Option<crate::train_step::AttnTcProgram>,
    attn_fast: Option<crate::train_step::AttnTcFast>,
    attn0: Attn0Programs,
    tier: crate::train_step::V9TierWide,
    copy_va: u64,
    zone_va: u64,
    v: &ViaRam,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    if (tier.wide_nt || tier.wide_tn) && v8.is_none() {
        return Err(bad("v9 lat: fara numarul de SM-uri (v8)"));
    }
    let (mut zone, qmds, mut picks) = pack_mixed_fast_via_ram_attn14(
        list,
        prog_va,
        progs,
        v5_va,
        v6_va,
        v7_va,
        v8,
        long_k,
        attn_fwd_va,
        gelu_fast,
        v8r_va,
        gelu_fwd,
        res_fwd,
        v9,
        attn,
        attn_fast,
        attn0,
        Some(64 << 10),
        copy_va,
        zone_va,
        v,
    )?;
    crate::train_step::finish_tier_wide(
        &mut zone,
        zone_va,
        list,
        &qmds,
        v.copies_in.len(),
        &mut picks,
        v9,
        v8,
        tier,
    )?;
    Ok((zone, qmds, picks))
}

/// C-168 p.3 (session 304, `docs/C-157_OS523.md`): [`pack_mixed_fast_via_ram_attn14_tiered_wide`] with the "after filling"
/// widening rules (`widen_v9_nt_filled` / `widen_v9_tn_filled`); `wide_nt: false, wide_tn: false` = the `_tiered_wide`
/// packer byte for byte. SIMULARE only (T320).
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn pack_mixed_fast_via_ram_attn14_tiered_filled(
    list: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    v5_va: u64,
    v6_va: u64,
    v7_va: u64,
    v8: Option<crate::train_step::V8Programs>,
    long_k: u32,
    attn_fwd_va: u64,
    gelu_fast: Option<crate::train_step::GeluFast>,
    v8r_va: u64,
    gelu_fwd: Option<crate::train_step::GeluFwdFast>,
    res_fwd: Option<crate::train_step::ResFast>,
    v9: Option<crate::train_step::V9Programs>,
    attn: Option<crate::train_step::AttnTcProgram>,
    attn_fast: Option<crate::train_step::AttnTcFast>,
    attn0: Attn0Programs,
    tier: crate::train_step::V9TierWide,
    copy_va: u64,
    zone_va: u64,
    v: &ViaRam,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    if (tier.wide_nt || tier.wide_tn) && v8.is_none() {
        return Err(bad("v9 lat: fara numarul de SM-uri (v8)"));
    }
    let (mut zone, qmds, mut picks) = pack_mixed_fast_via_ram_attn14(
        list,
        prog_va,
        progs,
        v5_va,
        v6_va,
        v7_va,
        v8,
        long_k,
        attn_fwd_va,
        gelu_fast,
        v8r_va,
        gelu_fwd,
        res_fwd,
        v9,
        attn,
        attn_fast,
        attn0,
        Some(64 << 10),
        copy_va,
        zone_va,
        v,
    )?;
    crate::train_step::finish_tier_rule(
        &mut zone,
        zone_va,
        list,
        &qmds,
        v.copies_in.len(),
        &mut picks,
        v9,
        v8,
        tier,
        true,
    )?;
    Ok((zone, qmds, picks))
}

/// C-168 p.3 P3p (session 307, `docs/C-157_OS526_P3O.md` §4): [`pack_mixed_fast_via_ram_attn14_tiered_filled`] with
/// `_nt` "after filling" and `_tn` on the whole-wave rule (in #513 only the head wide). SIMULARE only (T321).
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn pack_mixed_fast_via_ram_attn14_tiered_nt_filled(
    list: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    v5_va: u64,
    v6_va: u64,
    v7_va: u64,
    v8: Option<crate::train_step::V8Programs>,
    long_k: u32,
    attn_fwd_va: u64,
    gelu_fast: Option<crate::train_step::GeluFast>,
    v8r_va: u64,
    gelu_fwd: Option<crate::train_step::GeluFwdFast>,
    res_fwd: Option<crate::train_step::ResFast>,
    v9: Option<crate::train_step::V9Programs>,
    attn: Option<crate::train_step::AttnTcProgram>,
    attn_fast: Option<crate::train_step::AttnTcFast>,
    attn0: Attn0Programs,
    tier: crate::train_step::V9TierWide,
    copy_va: u64,
    zone_va: u64,
    v: &ViaRam,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    if (tier.wide_nt || tier.wide_tn) && v8.is_none() {
        return Err(bad("v9 lat: fara numarul de SM-uri (v8)"));
    }
    let (mut zone, qmds, mut picks) = pack_mixed_fast_via_ram_attn14(
        list,
        prog_va,
        progs,
        v5_va,
        v6_va,
        v7_va,
        v8,
        long_k,
        attn_fwd_va,
        gelu_fast,
        v8r_va,
        gelu_fwd,
        res_fwd,
        v9,
        attn,
        attn_fast,
        attn0,
        Some(64 << 10),
        copy_va,
        zone_va,
        v,
    )?;
    crate::train_step::finish_tier_rules(
        &mut zone,
        zone_va,
        list,
        &qmds,
        v.copies_in.len(),
        &mut picks,
        v9,
        v8,
        tier,
        true,
        false,
    )?;
    Ok((zone, qmds, picks))
}

/// The per-row losses and the gradient norm from the staging area read back after the wait (`staging` = the
/// area's bytes, at least as long as [`ViaRam::staging`]).
pub fn results(staging: &[u8], v: &ViaRam) -> GpuResult<(Vec<f32>, f32)> {
    let f = |(at, len): (usize, usize)| -> GpuResult<Vec<f32>> {
        let b = staging
            .get(at..at + len)
            .ok_or(bad("lot prin RAM: zona de tranzit prea scurta"))?;
        Ok(b.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    };
    let rows = f(v.loss_at)?;
    let norm = *f(v.norm_at)?
        .first()
        .ok_or(bad("lot prin RAM: norma lipseste"))?;
    Ok((rows, norm))
}
