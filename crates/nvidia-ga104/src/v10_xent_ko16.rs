//! C-183 G2, the `--pas-q8` chain on patches, part 2b (`docs/C-183_G2_FAZA_PE_BUCATI.md` §5.15, session 399): the
//! patch phase's cross-entropy launch (`eroarea` on [`crate::xent_k`]) of a step finished by
//! [`crate::v10_head::finish`] moved to [`crate::xent_ko16`] — it writes the loss and **only** the binary16 copy of
//! `dlogits` the head reads; the `f16_copy` launch `v10_head` inserted right after it leaves the step.
//!
//! It is, on patches, what [`crate::v10_xent16::finish`] + [`crate::v10_xent_o16::finish`] do on tokens, in one
//! rewrite (there is no patch `xent_h16`: nothing on the production chain reads `dlogits` f32). The same conditions as
//! `v10_xent_o16`: the head plan has **both** products on the copy, and no launch other than `eroarea`, `cap-dW`,
//! `cap-dX` names an address inside `dlogits` f32. In the zone the `eroarea` QMD gets the program address (and the
//! register count) of `xent_ko16`, its cbuf gets `dl16` at 0x60 (zeros before, `xent_k`'s constants kept). Tested
//! **only in SIMULARE** (T429); nothing here ran on a board.

use alloc::vec::Vec;

use gpu_core::error::{GpuError, GpuResult};
use nvidia_rm570::regs::qmd_v03_00 as q;

use crate::f16_copy as fc;
use crate::mm_tc_v10 as v10;
use crate::train_step::{Launch, MixedLaunch, Prog};
use crate::v10_head::{HeadKind, HeadPlan, TAG_XENT};
use crate::v10_step::words;
use crate::v10_xent_o16::named_by;
use crate::xent_k as xk;
use crate::xent_ko16 as xko;

const _: () = assert!(xko::CBUF_BYTES <= 0x100);

fn bad(why: &'static str) -> GpuError {
    GpuError::InvalidArgument(why)
}

/// What one QMD of the list given to [`finish`] became.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KoKind {
    /// Left in the step as it was.
    Same,
    /// The `f16_copy` of `dlogits`: out of the step.
    Dropped,
    /// `eroarea`, now on `xent_ko16`.
    XentKo16,
}

/// The `xent_k` arguments of a step launch, read back from its cbuf. `None` when the launch is not `xent_k` or its
/// cbuf holds anything else than what [`xk::Args::cbuf`] writes (followed by zeros), or another grid.
pub fn xent_k_args(l: &Launch) -> Option<xk::Args> {
    if l.prog != Prog::XentK {
        return None;
    }
    let u64_at = |o: usize| u64::from_le_bytes(l.cbuf[o..o + 8].try_into().unwrap_or([0; 8]));
    let u32_at = |o: usize| u32::from_le_bytes(l.cbuf[o..o + 4].try_into().unwrap_or([0; 4]));
    let a = xk::Args {
        logits: u64_at(0x28),
        windows: u64_at(0x30),
        dlogits: u64_at(0x38),
        loss: u64_at(0x40),
        batch: l.grid[1],
        n: u32_at(0x50),
        v: u32_at(0x48),
        k: u32_at(0x54),
        scale: f32::from_bits(u32_at(0x4c)),
    };
    let cb = a.cbuf()?;
    (l.cbuf[..xk::CBUF_BYTES] == cb[..]
        && l.cbuf[xk::CBUF_BYTES..].iter().all(|b| *b == 0)
        && l.grid == a.grid())
    .then_some(a)
}

/// Rewrites the zone `v10_head::finish` returned (`zone` at `zone_va`; `sent` = the QMD list it returned, `kinds` =
/// its [`HeadKind`]s, the list's launch `i ≤ plan.xent` at `sent[first + i]`) so `eroarea` runs `xent_ko16` (loaded at
/// `prog`) with `dl16` = `plan.copy.dst`, and drops the copy. Returns the QMD list without the copy and what each QMD
/// of `sent` became. Every check is done before the zone is touched: a missing program, the head plan without cap-dX,
/// `eroarea` not on `xent_k` (a token step: that one goes through `v10_xent16` + `v10_xent_o16`), another reader of
/// `dlogits` f32, the copy not right after `eroarea` or not the plan's, the xent cbuf in the zone not the list's, a
/// QMD outside the zone → refused, `zone` left as it was.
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
) -> GpuResult<(Vec<u64>, Vec<KoKind>)> {
    if prog == 0 || !prog.is_multiple_of(256) {
        return Err(bad("v10 xent_ko16: programul lipsa sau nealiniat"));
    }
    if !zone_va.is_multiple_of(256) || kinds.len() != sent.len() {
        return Err(bad("v10 xent_ko16: listele de alta lungime"));
    }
    // Both head products on the copy.
    let has =
        |idx: usize, p: &v10::Program| plan.jobs.iter().any(|j| j.index == idx && j.prog == *p);
    if plan.jobs.len() != 2
        || !has(plan.xent + 1, &v10::V10_TN)
        || !has(plan.xent + 2, &v10::V10N_NN)
    {
        return Err(bad(
            "v10 xent_ko16: capul fara cap-dX pe copie (dY f32 inca citit)",
        ));
    }
    let Some(MixedLaunch::Std(x)) = list.get(plan.xent) else {
        return Err(bad("v10 xent_ko16: la indexul planului nu e eroarea"));
    };
    let xa = xent_k_args(x).ok_or(bad("v10 xent_ko16: eroarea nu e xent_k"))?;
    let rows = u64::from(xa.batch) * u64::from(xa.n);
    let n = rows * u64::from(xa.v);
    if x.tag != TAG_XENT || xa.dlogits != plan.copy.src || n != u64::from(plan.copy.n) {
        return Err(bad("v10 xent_ko16: la indexul planului nu e eroarea"));
    }
    // Nobody else names dlogits f32.
    if named_by(list, xa.dlogits, 4 * n) != [plan.xent, plan.xent + 1, plan.xent + 2] {
        return Err(bad("v10 xent_ko16: dY f32 e numit si de alta lansare"));
    }
    let args = xko::Args {
        xent: xa,
        dl16: plan.copy.dst,
    };
    let cb = args
        .cbuf()
        .ok_or(bad("v10 xent_ko16: argumentele xent_ko16 refuzate"))?;
    // The copy right after xent, and only one.
    let xi = first + plan.xent;
    let ci = xi + 1;
    if ci >= sent.len() || kinds[ci] != HeadKind::Copy || kinds[xi] != HeadKind::Same {
        return Err(bad("v10 xent_ko16: copia dY nu e dupa xent"));
    }
    if kinds.iter().filter(|k| **k == HeadKind::Copy).count() != 1 {
        return Err(bad("v10 xent_ko16: mai multe copii in lista"));
    }
    let qn = nvidia_rm570::QMD_SIZE;
    let off_of = |va: u64, before: usize| -> GpuResult<usize> {
        va.checked_sub(zone_va)
            .map(|o| o as usize)
            .filter(|o| *o >= before && o.checked_add(qn).is_some_and(|e| e <= zone.len()))
            .ok_or(bad("v10 xent_ko16: un QMD in afara zonei"))
    };
    let coff = off_of(sent[ci], fc::CBUF_BYTES)?;
    let ccb = plan
        .copy
        .cbuf()
        .ok_or(bad("v10 xent_ko16: argumentele f16_copy refuzate"))?;
    if zone[coff - fc::CBUF_BYTES..coff] != ccb[..] {
        return Err(bad("v10 xent_ko16: la locul copiei e altceva"));
    }
    // xent_k: its cbuf in the zone = the list's.
    let cb_len = x.cbuf.len();
    let xoff = off_of(sent[xi], cb_len)?;
    if zone[xoff - cb_len..xoff] != x.cbuf[..] {
        return Err(bad("v10 xent_ko16: cbuf-ul xent_k din zona nu e al listei"));
    }
    let mut w = words(zone, xoff);
    let lo = q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER;
    let hi = q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_UPPER;
    let rg = q::NVC6C0_QMDV03_00_REGISTER_COUNT_V;
    if lo.get(&w) == 0 && hi.get(&w) == 0 {
        return Err(bad("v10 xent_ko16: QMD-ul xent_k fara program"));
    }
    if rg.get(&w) != xk::REGISTERS {
        return Err(bad("v10 xent_ko16: QMD-ul xent_k cu alte registre"));
    }
    lo.set(&mut w, prog as u32)
        .map_err(GpuError::InvalidArgument)?;
    hi.set(&mut w, (prog >> 32) as u32)
        .map_err(GpuError::InvalidArgument)?;
    rg.set(&mut w, xko::REGISTERS)
        .map_err(GpuError::InvalidArgument)?;
    // Then the zone.
    zone[xoff - cb_len..xoff - cb_len + xko::CBUF_BYTES].copy_from_slice(&cb);
    for (i, v) in w.iter().enumerate() {
        zone[xoff + 4 * i..xoff + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
    }
    let mut out = Vec::with_capacity(sent.len() - 1);
    let mut k_out = Vec::with_capacity(sent.len());
    for (i, va) in sent.iter().enumerate() {
        k_out.push(if i == ci {
            KoKind::Dropped
        } else if i == xi {
            KoKind::XentKo16
        } else {
            KoKind::Same
        });
        if i != ci {
            out.push(*va);
        }
    }
    Ok((out, k_out))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn launch(prog: Prog, cb: &[u8], grid: [u32; 3]) -> Launch {
        let mut cbuf = [0u8; 0x100];
        cbuf[..cb.len()].copy_from_slice(cb);
        Launch {
            prog,
            cbuf,
            grid,
            tag: TAG_XENT,
            layer: None,
        }
    }

    #[test]
    fn xent_k_args_read_back() {
        let a = xk::Args {
            logits: 0x1000_0000,
            windows: 0x2000_0000,
            dlogits: 0x3000_0000,
            loss: 0x4000_0000,
            batch: 2,
            n: 64,
            v: 16384,
            k: 4,
            scale: 1.0 / 128.0,
        };
        let l = launch(Prog::XentK, &a.cbuf().unwrap(), a.grid());
        assert_eq!(xent_k_args(&l), Some(a));
        // a grid whose x is not n, a stray byte after the constants, another program: refused (B is only in the grid)
        assert_eq!(
            xent_k_args(&launch(Prog::XentK, &a.cbuf().unwrap(), [65, 2, 1])),
            None
        );
        let mut cb = [0u8; xk::CBUF_BYTES + 1];
        cb[..xk::CBUF_BYTES].copy_from_slice(&a.cbuf().unwrap());
        cb[xk::CBUF_BYTES] = 1;
        assert_eq!(xent_k_args(&launch(Prog::XentK, &cb, a.grid())), None);
        assert_eq!(
            xent_k_args(&launch(Prog::Xent, &a.cbuf().unwrap(), a.grid())),
            None
        );
    }
}
