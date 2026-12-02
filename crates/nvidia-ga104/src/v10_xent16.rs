//! C-168 v10 phase **F4d-b** (`docs/C-168_V10_F16_PROPUNERE.md` §24, session 333): the cross-entropy launch of a
//! step finished by [`crate::v10_head::finish`] moved to [`crate::xent_h16`], so it writes the f16 copy of `dlogits`
//! itself and the `f16_copy` launch F4c-a inserted right after it leaves the step.
//!
//! Applied **after** `v10_head::finish` on the same zone: in the `eroarea` QMD only the program address (and the
//! register count, if the two programs differ) changes; in its cbuf (0x100 bytes, right before the QMD) only `dl16`
//! at 0x50 (zeros before) = the copy's address of the head plan. The copy's cbuf + QMD stay in the zone, unsent.
//! The numbers are those of F4c-a **bit for bit** (the same `dlogits`, the same conversion). Tested **only in
//! SIMULARE** (T345); nothing here ran on a board.

use alloc::vec::Vec;

use gpu_core::error::{GpuError, GpuResult};
use nvidia_rm570::regs::qmd_v03_00 as q;

use crate::f16_copy as fc;
use crate::train_step::{Launch, MixedLaunch, Prog};
use crate::v10_head::{HeadKind, HeadPlan, TAG_XENT};
use crate::v10_step::words;
use crate::xent as xe;
use crate::xent_h16 as xh;

const _: () = assert!(xh::CBUF_BYTES <= 0x100);

fn bad(why: &'static str) -> GpuError {
    GpuError::InvalidArgument(why)
}

/// What one QMD of the list given to [`finish`] became.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XentKind {
    /// Left in the step as it was.
    Same,
    /// The `f16_copy` of `dlogits`: out of the step.
    Dropped,
    /// `eroarea`, now on `xent_h16`.
    XentH16,
}

/// The `xent` arguments of a step launch, read back from its cbuf. `None` when the launch is not `xent` or its cbuf
/// holds anything else than what [`xe::Args::cbuf`] writes (followed by zeros).
pub fn xent_args(l: &Launch) -> Option<xe::Args> {
    if l.prog != Prog::Xent {
        return None;
    }
    let u64_at = |o: usize| u64::from_le_bytes(l.cbuf[o..o + 8].try_into().unwrap_or([0; 8]));
    let u32_at = |o: usize| u32::from_le_bytes(l.cbuf[o..o + 4].try_into().unwrap_or([0; 4]));
    let a = xe::Args {
        logits: u64_at(0x28),
        targets: u64_at(0x30),
        dlogits: u64_at(0x38),
        loss: u64_at(0x40),
        rows: l.grid[0],
        v: u32_at(0x48),
        scale: f32::from_bits(u32_at(0x4c)),
    };
    let cb = a.cbuf()?;
    (l.cbuf[..xe::CBUF_BYTES] == cb[..]
        && l.cbuf[xe::CBUF_BYTES..].iter().all(|b| *b == 0)
        && l.grid == a.grid())
    .then_some(a)
}

/// Rewrites the zone `v10_head::finish` returned (`zone` at `zone_va`; `sent` = the QMD list it returned, `kinds` =
/// its [`HeadKind`]s, the list's launch `i` at `sent[first + i]` for `i ≤ plan.xent`) so `eroarea` runs `xent_h16`
/// (loaded at `prog`) with `dl16` = `plan.copy.dst`, and drops the copy. Returns the QMD list without the copy and what
/// each QMD of `sent` became. Every check is done before the zone is touched: the copy not right after xent or not the
/// plan's, the xent cbuf in the zone not the list's, the copy's arguments refused by `xent_h16`, a QMD outside the
/// zone, a missing program → refused, `zone` left as it was.
#[allow(clippy::too_many_arguments)]
pub fn finish(
    zone: &mut [u8],
    zone_va: u64,
    list: &[MixedLaunch],
    sent: &[u64],
    kinds: &[HeadKind],
    first: usize,
    plan: &HeadPlan,
    prog: u64,
) -> GpuResult<(Vec<u64>, Vec<XentKind>)> {
    if prog == 0 || !prog.is_multiple_of(256) {
        return Err(bad("v10 xent16: programul lipsa sau nealiniat"));
    }
    if !zone_va.is_multiple_of(256) || kinds.len() != sent.len() {
        return Err(bad("v10 xent16: listele de alta lungime"));
    }
    let xi = first + plan.xent;
    let ci = xi + 1;
    if ci >= sent.len() || kinds[ci] != HeadKind::Copy || kinds[xi] != HeadKind::Same {
        return Err(bad("v10 xent16: copia dY nu e dupa xent"));
    }
    if kinds.iter().filter(|k| **k == HeadKind::Copy).count() != 1 {
        return Err(bad("v10 xent16: mai multe copii in lista"));
    }
    let Some(MixedLaunch::Std(x)) = list.get(plan.xent) else {
        return Err(bad("v10 xent16: la indexul planului nu e eroarea"));
    };
    let xa = xent_args(x).ok_or(bad("v10 xent16: argumentele xent necitibile"))?;
    if x.tag != TAG_XENT
        || xa.dlogits != plan.copy.src
        || u64::from(xa.rows) * u64::from(xa.v) != u64::from(plan.copy.n)
    {
        return Err(bad("v10 xent16: la indexul planului nu e eroarea"));
    }
    let qn = nvidia_rm570::QMD_SIZE;
    let off_of = |va: u64, before: usize| -> GpuResult<usize> {
        va.checked_sub(zone_va)
            .map(|o| o as usize)
            .filter(|o| *o >= before && o.checked_add(qn).is_some_and(|e| e <= zone.len()))
            .ok_or(bad("v10 xent16: un QMD in afara zonei"))
    };
    // The copy: the plan's cbuf right before its QMD.
    let coff = off_of(sent[ci], fc::CBUF_BYTES)?;
    let ccb = plan
        .copy
        .cbuf()
        .ok_or(bad("v10 xent16: argumentele f16_copy refuzate"))?;
    if zone[coff - fc::CBUF_BYTES..coff] != ccb[..] {
        return Err(bad("v10 xent16: la locul copiei e altceva"));
    }
    // xent: its cbuf in the zone = the list's.
    let cb_len = x.cbuf.len();
    let xoff = off_of(sent[xi], cb_len)?;
    if zone[xoff - cb_len..xoff] != x.cbuf[..] {
        return Err(bad("v10 xent16: cbuf-ul xent din zona nu e al listei"));
    }
    let args = xh::Args {
        xent: xa,
        dl16: plan.copy.dst,
    };
    let cb = args
        .cbuf()
        .ok_or(bad("v10 xent16: argumentele xent_h16 refuzate"))?;
    let mut w = words(zone, xoff);
    let lo = q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER;
    let hi = q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_UPPER;
    let rg = q::NVC6C0_QMDV03_00_REGISTER_COUNT_V;
    if lo.get(&w) == 0 && hi.get(&w) == 0 {
        return Err(bad("v10 xent16: QMD-ul xent fara program"));
    }
    if rg.get(&w) != xe::REGISTERS {
        return Err(bad("v10 xent16: QMD-ul xent cu alte registre"));
    }
    lo.set(&mut w, prog as u32)
        .map_err(GpuError::InvalidArgument)?;
    hi.set(&mut w, (prog >> 32) as u32)
        .map_err(GpuError::InvalidArgument)?;
    rg.set(&mut w, xh::REGISTERS)
        .map_err(GpuError::InvalidArgument)?;
    // Then the zone.
    zone[xoff - cb_len..xoff - cb_len + xh::CBUF_BYTES].copy_from_slice(&cb);
    for (i, v) in w.iter().enumerate() {
        zone[xoff + 4 * i..xoff + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
    }
    let mut out = Vec::with_capacity(sent.len() - 1);
    let mut k_out = Vec::with_capacity(sent.len());
    for (i, va) in sent.iter().enumerate() {
        k_out.push(if i == ci {
            XentKind::Dropped
        } else if i == xi {
            XentKind::XentH16
        } else {
            XentKind::Same
        });
        if i != ci {
            out.push(*va);
        }
    }
    Ok((out, k_out))
}
