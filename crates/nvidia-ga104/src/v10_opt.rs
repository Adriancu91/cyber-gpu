//! C-168 v10 phase **F3d** (`docs/C-168_V10_F16_PROPUNERE.md` §22, session 332): the step's `opt:pas` on
//! [`crate::opt_step_h16`], so the 13 `f16_copy` launches of F3b leave the step and run **once, at start-up**.
//!
//! In the F3b step ([`crate::v10_step`]) every step begins with 13 `f16_copy` launches that re-read the pieces of
//! weights (12 × `W_qkv` + the token table) the previous step's `opt:pas` had just written. Here `opt:pas` writes those
//! binary16 copies itself, in the same pass, through a table of 13 entries; the copies are sent once before the first
//! step (they convert the starting weights) and never again.
//!
//! Applied **after** [`crate::v10_step::finish`] (and, if wanted, [`crate::v10_head::finish`]) on the same zone. In the
//! `opt:pas` cbuf (0x100 bytes, already in the zone) only `tab` (0x78) and `nr` (0x80) are written; in its QMD only the
//! program address changes (both programs use 19 registers, the rest of the QMD — grid, block, cbuf, SM step — stays
//! byte for byte). The table goes to an area appended to the zone.
//!
//! The numbers are those of the F3b step **bit for bit** (the same AdamW arithmetic, the same f16 conversion). Tested
//! **only in SIMULARE** (T344); nothing here ran on a board.

use alloc::vec::Vec;

use gpu_core::error::{GpuError, GpuResult};
use nvidia_rm570::regs::qmd_v03_00 as q;

use crate::f16_copy as fc;
use crate::opt_step as os;
use crate::opt_step_h16 as oh;
use crate::opt_step_h16_v2 as oh2;
use crate::train_step::{Launch, MixedLaunch, Prog};
use crate::v10_step::{V10Plan, words};

// The QMD is kept as it is apart from the program address: the two programs must use the same registers.
const _: () = assert!(oh::REGISTERS == os::REGISTERS);
const _: () = assert!(oh::CBUF_BYTES <= 0x100);

fn bad(why: &'static str) -> GpuError {
    GpuError::InvalidArgument(why)
}

/// The tag of the optimizer's launch in the step list.
pub const TAG_OPT: &str = "opt:pas";
/// Bytes [`finish`] appends to the zone: the table (at most [`oh::MAX_ENTRIES`] entries), 256-byte aligned.
pub const fn aux_bytes(entries: usize) -> usize {
    (oh::ENTRY_BYTES * entries).div_ceil(256) * 256
}

/// The `opt_step` arguments of a step launch, read back from its cbuf. `None` when the launch is not `opt_step` or its
/// cbuf holds anything else than what [`os::Args::cbuf`] writes (followed by zeros).
pub fn opt_args(l: &Launch) -> Option<os::Args> {
    if l.prog != Prog::OptStep {
        return None;
    }
    let u64_at = |o: usize| u64::from_le_bytes(l.cbuf[o..o + 8].try_into().unwrap_or([0; 8]));
    let u32_at = |o: usize| u32::from_le_bytes(l.cbuf[o..o + 4].try_into().unwrap_or([0; 4]));
    let mode = match u32_at(0x54) {
        0 => os::Mode::Sgd,
        1 => os::Mode::AdamW,
        _ => return None,
    };
    let mut scalars = [0f32; 8];
    for (i, s) in scalars.iter_mut().enumerate() {
        *s = f32::from_bits(u32_at(0x58 + 4 * i));
    }
    let a = os::Args {
        g: u64_at(0x28),
        coef: u64_at(0x30),
        w: u64_at(0x38),
        m: u64_at(0x40),
        v: u64_at(0x48),
        n: u32_at(0x50),
        mode,
        scalars,
    };
    let cb = a.cbuf()?;
    (l.cbuf[..os::CBUF_BYTES] == cb[..]
        && l.cbuf[os::CBUF_BYTES..].iter().all(|b| *b == 0)
        && l.grid == a.grid())
    .then_some(a)
}

/// What [`plan`] found.
#[derive(Clone, Debug, PartialEq)]
pub struct OptPlan {
    /// Index of `opt:pas` in the list.
    pub index: usize,
    /// Its arguments as the list has them.
    pub step: os::Args,
    /// The table: one entry per `f16_copy` of the v10 plan, sorted.
    pub entries: Vec<oh::Entry>,
}

/// Finds the step's only `opt:pas` (`opt_step` over the whole flat weight buffer `weights` = (address, bytes)) and the
/// table of the v10 plan's copies. Refused (nothing guessed): no `opt:pas` or more than one, a cbuf with anything else
/// in it, `w` / `n` not the whole buffer, a v10 plan without copies, a copy outside the weights.
pub fn plan(list: &[MixedLaunch], v: &V10Plan, weights: (u64, u64)) -> GpuResult<OptPlan> {
    let mut found = list.iter().enumerate().filter_map(|(i, l)| match l {
        MixedLaunch::Std(x) if x.prog == Prog::OptStep || x.tag == TAG_OPT => Some((i, x)),
        _ => None,
    });
    let (index, x) = found.next().ok_or(bad("v10 opt: lipseste opt:pas"))?;
    if found.next().is_some() {
        return Err(bad("v10 opt: mai multe lansari opt_step"));
    }
    if x.tag != TAG_OPT {
        return Err(bad("v10 opt: opt_step fara eticheta opt:pas"));
    }
    let step = opt_args(x).ok_or(bad("v10 opt: argumentele opt:pas necitibile"))?;
    if step.w != weights.0 || 4 * u64::from(step.n) != weights.1 {
        return Err(bad("v10 opt: opt:pas nu e pe tot bufferul de greutati"));
    }
    if v.copies.is_empty() {
        return Err(bad("v10 opt: planul v10 nu are copii"));
    }
    let entries = oh::entries_from_copies(step.w, step.n, &v.copies)?;
    Ok(OptPlan {
        index,
        step,
        entries,
    })
}

/// What one QMD of `sent` (the list given to [`finish`]) became.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptKind {
    /// Left in the step as it was.
    Same,
    /// A `f16_copy` of the weights: out of the step, into the start-up list.
    Startup,
    /// `opt:pas`, now on `opt_step_h16`.
    OptH16,
}

/// The two lists [`finish`] returns.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OptLists {
    /// The QMDs to send **once**, before the first step: the 13 `f16_copy` of the weights.
    pub startup: Vec<u64>,
    /// The QMDs of every step (`sent` without the copies).
    pub step: Vec<u64>,
    /// What each QMD of `sent` became (same length as `sent`).
    pub kinds: Vec<OptKind>,
}

fn overlaps(a: u64, al: u64, b: u64, bl: u64) -> bool {
    a < b.saturating_add(bl) && b < a.saturating_add(al)
}

/// Rewrites the zone [`crate::v10_step::finish`] returned (`zone` at `zone_va`) as `plan` says. `p3p_qmds` = the QMD list
/// of the P3p packer (`n_in` batch copies, then the list — gives the address of the `opt:pas` QMD), `sent` = the list
/// `v10_step::finish` (or `v10_head::finish` after it) returned, whose `sent[n_in .. n_in + copies]` must be exactly the
/// v10 plan's copies. `prog` = where `opt_step_h16` is loaded. Every check is done before the zone is touched: copies
/// not where they should be or not those of the plan, `opt:pas` not in `sent` exactly once or its cbuf not the one of
/// the list, a QMD outside the zone, a table over the copies or the weights, a missing program → refused, `zone` left
/// as it was.
#[allow(clippy::too_many_arguments)]
pub fn finish(
    zone: &mut Vec<u8>,
    zone_va: u64,
    list: &[MixedLaunch],
    p3p_qmds: &[u64],
    n_in: usize,
    sent: &[u64],
    plan: &OptPlan,
    v: &V10Plan,
    prog: u64,
) -> GpuResult<OptLists> {
    finish_any(
        zone, zone_va, list, p3p_qmds, n_in, sent, plan, v, prog, false,
    )
}

/// C-168 v10 F3e (`docs/C-168_V10_F16_PROPUNERE.md` §32): [`finish`] with `opt:pas` on
/// [`crate::opt_step_h16_v2`] (loaded at `prog`) — the same cbuf, the same table, the same lists; in the QMD the
/// program address and the register count ([`oh2::REGISTERS`]). Refused in addition (zone left as it was): a table
/// [`oh2::fits`] does not take (more than 32 entries, an edge off a multiple of 32).
#[allow(clippy::too_many_arguments)]
pub fn finish_v2(
    zone: &mut Vec<u8>,
    zone_va: u64,
    list: &[MixedLaunch],
    p3p_qmds: &[u64],
    n_in: usize,
    sent: &[u64],
    plan: &OptPlan,
    v: &V10Plan,
    prog: u64,
) -> GpuResult<OptLists> {
    finish_any(
        zone, zone_va, list, p3p_qmds, n_in, sent, plan, v, prog, true,
    )
}

#[allow(clippy::too_many_arguments)]
fn finish_any(
    zone: &mut Vec<u8>,
    zone_va: u64,
    list: &[MixedLaunch],
    p3p_qmds: &[u64],
    n_in: usize,
    sent: &[u64],
    plan: &OptPlan,
    v: &V10Plan,
    prog: u64,
    v2: bool,
) -> GpuResult<OptLists> {
    if prog == 0 || !prog.is_multiple_of(256) {
        return Err(bad("v10 opt: programul lipsa sau nealiniat"));
    }
    if !zone_va.is_multiple_of(256) || p3p_qmds.len() < n_in + list.len() {
        return Err(bad("v10 opt: listele de alta lungime"));
    }
    let k = v.copies.len();
    if k == 0 || sent.len() < n_in + k || plan.entries.len() != k {
        return Err(bad("v10 opt: copiile lipsesc din lista trimisa"));
    }
    let qn = nvidia_rm570::QMD_SIZE;
    let off_of = |va: u64, before: usize| -> GpuResult<usize> {
        va.checked_sub(zone_va)
            .map(|o| o as usize)
            .filter(|o| *o >= before && o.checked_add(qn).is_some_and(|e| e <= zone.len()))
            .ok_or(bad("v10 opt: un QMD in afara zonei"))
    };
    // 1. The copies: where `v10_step::finish` put them, with the plan's cbufs.
    for (c, va) in v.copies.iter().zip(&sent[n_in..n_in + k]) {
        let off = off_of(*va, fc::CBUF_BYTES)?;
        let cb = c
            .cbuf()
            .ok_or(bad("v10 opt: argumentele f16_copy refuzate"))?;
        if zone[off - fc::CBUF_BYTES..off] != cb[..] {
            return Err(bad("v10 opt: la locul copiilor e altceva"));
        }
    }
    // 2. `opt:pas`: its launch, its QMD (once in `sent`), its cbuf in the zone = the list's.
    let MixedLaunch::Std(x) = list
        .get(plan.index)
        .ok_or(bad("v10 opt: index in afara listei"))?
    else {
        return Err(bad("v10 opt: la indexul planului nu e opt:pas"));
    };
    if x.tag != TAG_OPT || opt_args(x) != Some(plan.step) {
        return Err(bad("v10 opt: la indexul planului nu e opt:pas"));
    }
    let qva = p3p_qmds[n_in + plan.index];
    let at: Vec<usize> = (0..sent.len()).filter(|i| sent[*i] == qva).collect();
    if at.len() != 1 || (n_in..n_in + k).contains(&at[0]) {
        return Err(bad("v10 opt: QMD-ul opt:pas nu e o data in lista trimisa"));
    }
    let cb_len = x.cbuf.len();
    let off = off_of(qva, cb_len)?;
    if zone[off - cb_len..off] != x.cbuf[..] {
        return Err(bad("v10 opt: cbuf-ul opt:pas din zona nu e al listei"));
    }
    let mut w = words(zone, off);
    let lo = q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER;
    let hi = q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_UPPER;
    if lo.get(&w) == 0 && hi.get(&w) == 0 {
        return Err(bad("v10 opt: QMD-ul opt:pas fara program"));
    }
    // 3. The table, after the zone (256-byte aligned), and the arguments of `opt_step_h16`.
    let aux0 = zone.len().div_ceil(256) * 256;
    let tab = zone_va + aux0 as u64;
    let args = oh::Args {
        step: plan.step,
        tab,
        entries: plan.entries.clone(),
    };
    if !args.fits() {
        return Err(bad("v10 opt: argumentele opt_step_h16 refuzate"));
    }
    if v2 && !oh2::fits(&args) {
        return Err(bad("v10 opt: tabelul nu e pe masura warp-ului (v2)"));
    }
    let tab_bytes = oh::table_bytes(&plan.entries);
    if v.copies
        .iter()
        .any(|c| overlaps(tab, tab_bytes.len() as u64, c.dst, 2 * u64::from(c.n)))
    {
        return Err(bad("v10 opt: tabelul peste copii"));
    }
    let cb = args
        .cbuf()
        .ok_or(bad("v10 opt: argumentele opt_step_h16 refuzate"))?;
    lo.set(&mut w, prog as u32)
        .map_err(GpuError::InvalidArgument)?;
    hi.set(&mut w, (prog >> 32) as u32)
        .map_err(GpuError::InvalidArgument)?;
    if v2 {
        let rg = q::NVC6C0_QMDV03_00_REGISTER_COUNT_V;
        if rg.get(&w) != os::REGISTERS {
            return Err(bad("v10 opt: QMD-ul opt:pas nu e pe registrele opt_step"));
        }
        rg.set(&mut w, oh2::REGISTERS)
            .map_err(GpuError::InvalidArgument)?;
    }
    // 4. Then the zone.
    zone.resize(aux0 + aux_bytes(plan.entries.len()), 0);
    zone[aux0..aux0 + tab_bytes.len()].copy_from_slice(&tab_bytes);
    zone[off - cb_len..off - cb_len + oh::CBUF_BYTES].copy_from_slice(&cb);
    for (i, x) in w.iter().enumerate() {
        zone[off + 4 * i..off + 4 * i + 4].copy_from_slice(&x.to_le_bytes());
    }
    let mut out = OptLists {
        startup: sent[n_in..n_in + k].to_vec(),
        step: Vec::with_capacity(sent.len() - k),
        kinds: Vec::with_capacity(sent.len()),
    };
    for (i, va) in sent.iter().enumerate() {
        if (n_in..n_in + k).contains(&i) {
            out.kinds.push(OptKind::Startup);
            continue;
        }
        out.kinds.push(if i == at[0] {
            OptKind::OptH16
        } else {
            OptKind::Same
        });
        out.step.push(*va);
    }
    Ok(out)
}
