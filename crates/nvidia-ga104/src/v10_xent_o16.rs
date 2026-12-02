//! C-168 v10 phase **F4e** (`docs/C-168_V10_F16_PROPUNERE.md` §26, session 334): the cross-entropy launch of a step
//! finished by [`crate::v10_xent16::finish`] (`eroarea` on `xent_h16`) moved to [`crate::xent_o16`], which no longer
//! writes `dlogits` f32 — only the loss and the binary16 copy the head reads.
//!
//! Allowed only when nothing else reads `dlogits` f32: the head plan must have **both** products on the copy
//! (`v10_head::plan(.., dx = true)`), and no launch of the list other than `eroarea`, `cap-dW` and `cap-dX` may name an
//! address inside `dlogits` f32 (the inventory of T347: on #513 lot 2 / 6 these are the only three). In the zone only
//! the program address (and the register count, if the two programs differ) of the `eroarea` QMD changes; its cbuf is
//! already `xent_h16`'s, which is also `xent_o16`'s. The numbers are those of F4d **bit for bit** (the same loss, the
//! same copy). Tested **only in SIMULARE** (T347); nothing here ran on a board.

use alloc::vec::Vec;

use gpu_core::error::{GpuError, GpuResult};
use nvidia_rm570::regs::qmd_v03_00 as q;

use crate::mm_tc_v10 as v10;
use crate::train_step::MixedLaunch;
use crate::v10_head::{HeadPlan, TAG_XENT};
use crate::v10_step::words;
use crate::v10_xent16::xent_args;
use crate::xent_h16 as xh;
use crate::xent_o16 as xo;

fn bad(why: &'static str) -> GpuError {
    GpuError::InvalidArgument(why)
}

/// What one QMD of the list given to [`finish`] runs now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum O16Kind {
    /// Left as it was.
    Same,
    /// `eroarea`, now on `xent_o16`.
    XentO16,
}

/// The addresses a launch names in its arguments: every 64-bit word of a plain launch's cbuf from 0x28 on, the
/// operand / result addresses of the tensor-core launches. A word that only looks like an address is counted too
/// (a refusal on the safe side).
pub fn mentions(l: &MixedLaunch) -> Vec<u64> {
    match l {
        MixedLaunch::Std(x)
        | MixedLaunch::AttnTc(x)
        | MixedLaunch::Attn0Tc(x)
        | MixedLaunch::AttnFwdTc(x) => x.cbuf[0x28..]
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| u64::from_le_bytes(*c))
            .collect(),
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

/// The indices of the launches (in `list`) that name an address inside `[lo, lo + len)`.
pub fn named_by(list: &[MixedLaunch], lo: u64, len: u64) -> Vec<usize> {
    list.iter()
        .enumerate()
        .filter(|(_, l)| {
            mentions(l)
                .iter()
                .any(|&w| w >= lo && w < lo.saturating_add(len))
        })
        .map(|(i, _)| i)
        .collect()
}

/// Rewrites the zone `v10_xent16::finish` returned (`zone` at `zone_va`; `sent` = the QMD list it returned, the list's
/// launch `i ≤ plan.xent` at `sent[first + i]`) so `eroarea` runs `xent_o16` (loaded at `prog`). Returns what each QMD
/// of `sent` runs now (the list itself does not change). Every check is done before the zone is touched: the head plan
/// without cap-dX, another reader of `dlogits` f32, `eroarea` not on `xent_h16` (its cbuf in the zone not
/// `xent_h16`'s with the plan's copy, another register count), a QMD outside the zone, a missing program → refused,
/// `zone` left as it was.
pub fn finish(
    zone: &mut [u8],
    zone_va: u64,
    list: &[MixedLaunch],
    sent: &[u64],
    first: usize,
    plan: &HeadPlan,
    prog: u64,
) -> GpuResult<Vec<O16Kind>> {
    if prog == 0 || !prog.is_multiple_of(256) {
        return Err(bad("v10 xent_o16: programul lipsa sau nealiniat"));
    }
    if !zone_va.is_multiple_of(256) {
        return Err(bad("v10 xent_o16: zona nealiniata"));
    }
    // Both head products on the copy.
    let has =
        |idx: usize, p: &v10::Program| plan.jobs.iter().any(|j| j.index == idx && j.prog == *p);
    if plan.jobs.len() != 2
        || !has(plan.xent + 1, &v10::V10_TN)
        || !has(plan.xent + 2, &v10::V10N_NN)
    {
        return Err(bad(
            "v10 xent_o16: capul fara cap-dX pe copie (dY f32 inca citit)",
        ));
    }
    let Some(MixedLaunch::Std(x)) = list.get(plan.xent) else {
        return Err(bad("v10 xent_o16: la indexul planului nu e eroarea"));
    };
    let xa = xent_args(x).ok_or(bad("v10 xent_o16: argumentele xent necitibile"))?;
    let n = u64::from(xa.rows) * u64::from(xa.v);
    if x.tag != TAG_XENT || xa.dlogits != plan.copy.src || n != u64::from(plan.copy.n) {
        return Err(bad("v10 xent_o16: la indexul planului nu e eroarea"));
    }
    // Nobody else names dlogits f32.
    let readers = named_by(list, xa.dlogits, 4 * n);
    if readers != [plan.xent, plan.xent + 1, plan.xent + 2] {
        return Err(bad("v10 xent_o16: dY f32 e numit si de alta lansare"));
    }
    // The eroarea QMD and its cbuf in the zone: xent_h16's with the plan's copy.
    let xi = first + plan.xent;
    let qn = nvidia_rm570::QMD_SIZE;
    let cb_len = x.cbuf.len();
    let xoff = sent
        .get(xi)
        .and_then(|va| va.checked_sub(zone_va))
        .map(|o| o as usize)
        .filter(|o| *o >= cb_len && o.checked_add(qn).is_some_and(|e| e <= zone.len()))
        .ok_or(bad("v10 xent_o16: un QMD in afara zonei"))?;
    let cb = xh::Args {
        xent: xa,
        dl16: plan.copy.dst,
    }
    .cbuf()
    .ok_or(bad("v10 xent_o16: argumentele xent_h16 refuzate"))?;
    let zcb = &zone[xoff - cb_len..xoff];
    if zcb[..xh::CBUF_BYTES] != cb[..] || zcb[xh::CBUF_BYTES..].iter().any(|b| *b != 0) {
        return Err(bad("v10 xent_o16: eroarea nu e pe xent_h16 (cbuf)"));
    }
    let mut w = words(zone, xoff);
    let lo = q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER;
    let hi = q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_UPPER;
    let rg = q::NVC6C0_QMDV03_00_REGISTER_COUNT_V;
    if lo.get(&w) == 0 && hi.get(&w) == 0 {
        return Err(bad("v10 xent_o16: QMD-ul xent fara program"));
    }
    if rg.get(&w) != xh::REGISTERS {
        return Err(bad("v10 xent_o16: eroarea nu e pe xent_h16 (registre)"));
    }
    lo.set(&mut w, prog as u32)
        .map_err(GpuError::InvalidArgument)?;
    hi.set(&mut w, (prog >> 32) as u32)
        .map_err(GpuError::InvalidArgument)?;
    rg.set(&mut w, xo::REGISTERS)
        .map_err(GpuError::InvalidArgument)?;
    // Then the zone.
    for (i, v) in w.iter().enumerate() {
        zone[xoff + 4 * i..xoff + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
    }
    Ok((0..sent.len())
        .map(|i| {
            if i == xi {
                O16Kind::XentO16
            } else {
                O16Kind::Same
            }
        })
        .collect())
}
