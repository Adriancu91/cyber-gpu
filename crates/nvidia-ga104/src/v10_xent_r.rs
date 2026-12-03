//! C-168 v10 phase **F4f** (`docs/C-168_V10_F16_PROPUNERE.md` §30, session 338): the cross-entropy launch of a step
//! finished by [`crate::v10_xent_o16::finish`] (`eroarea` on `xent_o16`) moved to [`crate::xent_r`], which reads each
//! row of logits once (in registers) instead of three times. The same loss and the same binary16 copy, bit for bit.
//!
//! Allowed only when `eroarea` already runs `xent_o16` (its QMD names the program at `from`, with `xent_o16`'s register
//! count, and its cbuf is `xent_h16`'s with the plan's copy) and the row fits the program (v ≤ 16 384). In the zone only
//! the program address and the register count of the `eroarea` QMD change; the cbuf stays. Tested **only in
//! SIMULARE** (T351); nothing here ran on a board.

use alloc::vec::Vec;

use gpu_core::error::{GpuError, GpuResult};
use nvidia_rm570::regs::qmd_v03_00 as q;

use crate::train_step::MixedLaunch;
use crate::v10_head::{HeadPlan, TAG_XENT};
use crate::v10_step::words;
use crate::v10_xent16::xent_args;
use crate::xent_h16 as xh;
use crate::xent_o16 as xo;
use crate::xent_r as xr;

fn bad(why: &'static str) -> GpuError {
    GpuError::InvalidArgument(why)
}

/// What one QMD of the list given to [`finish`] runs now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RKind {
    /// Left as it was.
    Same,
    /// `eroarea`, now on `xent_r`.
    XentR,
}

/// Rewrites the zone `v10_xent_o16::finish` returned (`zone` at `zone_va`; `sent` = the QMD list, the list's launch
/// `i ≤ plan.xent` at `sent[first + i]`) so `eroarea` runs `xent_r` (loaded at `prog`) instead of `xent_o16` (loaded at
/// `from`). Returns what each QMD of `sent` runs now (the list itself does not change). Every check is done before the
/// zone is touched: a missing / unaligned program, `eroarea` not at the plan's index, a row longer than
/// [`xr::MAX_V`], the `eroarea` QMD not on `xent_o16` (another program address, another register count, a cbuf that
/// is not `xent_h16`'s with the plan's copy), a QMD outside the zone → refused, `zone` left as it was.
#[allow(clippy::too_many_arguments)]
pub fn finish(
    zone: &mut [u8],
    zone_va: u64,
    list: &[MixedLaunch],
    sent: &[u64],
    first: usize,
    plan: &HeadPlan,
    from: u64,
    prog: u64,
) -> GpuResult<Vec<RKind>> {
    let xi = move_eroarea(
        zone,
        zone_va,
        list,
        sent,
        first,
        plan,
        from,
        prog,
        xr::REGISTERS,
    )?;
    Ok((0..sent.len())
        .map(|i| if i == xi { RKind::XentR } else { RKind::Same })
        .collect())
}

/// The checks and the rewrite of [`finish`], for any program with `xent_o16`'s constants and a row limit of
/// [`xr::MAX_V`] (`xent_r`, `xent_r3`): moves the `eroarea` QMD from `from` (on `xent_o16`) to `prog` with `registers`.
/// Returns the index of that QMD in `sent`. Every check is done before the zone is touched.
#[allow(clippy::too_many_arguments)]
pub(crate) fn move_eroarea(
    zone: &mut [u8],
    zone_va: u64,
    list: &[MixedLaunch],
    sent: &[u64],
    first: usize,
    plan: &HeadPlan,
    from: u64,
    prog: u64,
    registers: u32,
) -> GpuResult<usize> {
    for p in [from, prog] {
        if p == 0 || !p.is_multiple_of(256) {
            return Err(bad("v10 xent_r: programul lipsa sau nealiniat"));
        }
    }
    if from == prog || !zone_va.is_multiple_of(256) {
        return Err(bad("v10 xent_r: acelasi program sau zona nealiniata"));
    }
    let Some(MixedLaunch::Std(x)) = list.get(plan.xent) else {
        return Err(bad("v10 xent_r: la indexul planului nu e eroarea"));
    };
    let xa = xent_args(x).ok_or(bad("v10 xent_r: argumentele xent necitibile"))?;
    let n = u64::from(xa.rows) * u64::from(xa.v);
    if x.tag != TAG_XENT || xa.dlogits != plan.copy.src || n != u64::from(plan.copy.n) {
        return Err(bad("v10 xent_r: la indexul planului nu e eroarea"));
    }
    if xa.v > xr::MAX_V {
        return Err(bad("v10 xent_r: randul are peste 16 384 de valori"));
    }
    let xi = first + plan.xent;
    let qn = nvidia_rm570::QMD_SIZE;
    let cb_len = x.cbuf.len();
    let xoff = sent
        .get(xi)
        .and_then(|va| va.checked_sub(zone_va))
        .map(|o| o as usize)
        .filter(|o| *o >= cb_len && o.checked_add(qn).is_some_and(|e| e <= zone.len()))
        .ok_or(bad("v10 xent_r: un QMD in afara zonei"))?;
    let cb = xh::Args {
        xent: xa,
        dl16: plan.copy.dst,
    }
    .cbuf()
    .ok_or(bad("v10 xent_r: argumentele xent_h16 refuzate"))?;
    let zcb = &zone[xoff - cb_len..xoff];
    if zcb[..xh::CBUF_BYTES] != cb[..] || zcb[xh::CBUF_BYTES..].iter().any(|b| *b != 0) {
        return Err(bad("v10 xent_r: eroarea nu e pe xent_o16 (cbuf)"));
    }
    let mut w = words(zone, xoff);
    let lo = q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER;
    let hi = q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_UPPER;
    let rg = q::NVC6C0_QMDV03_00_REGISTER_COUNT_V;
    let at = u64::from(lo.get(&w)) | (u64::from(hi.get(&w)) << 32);
    if at != from || rg.get(&w) != xo::REGISTERS {
        return Err(bad("v10 xent_r: eroarea nu e pe xent_o16 (program)"));
    }
    lo.set(&mut w, prog as u32)
        .map_err(GpuError::InvalidArgument)?;
    hi.set(&mut w, (prog >> 32) as u32)
        .map_err(GpuError::InvalidArgument)?;
    rg.set(&mut w, registers)
        .map_err(GpuError::InvalidArgument)?;
    for (i, v) in w.iter().enumerate() {
        zone[xoff + 4 * i..xoff + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
    }
    Ok(xi)
}
