//! C-168 v10 phase **F3b** (`docs/C-168_V10_F16_PROPUNERE.md` §13, session 318): the training step of P3p with the 13
//! `_nt` products on `mm_tc_v10*` (both operands read as binary16) and the producers of their f16 copies in the list.
//!
//! Nothing in the P3p packers changes. [`plan`] reads the mixed list of one step and finds the work; [`finish`] then
//! rewrites the control zone the P3p packer already built, **in place**:
//!
//! - every `_nt` [`MixedLaunch::Tc`] whose A is the `y` of the last `ln_fwd` before it and whose B lies in the
//!   weights → `mm_tc_v10_nt` / `mm_tc_v10n_nt`: in its cbuf only `a` / `b` change (the f16 copies), its QMD gets the
//!   v10 program, registers, block, grid and shared memory (those of v9 / v9n);
//! - that `ln_fwd` → `ln_fwd_h16` (writes y, μ, rstd as today + `yh`): its QMD is rebuilt over the old one, its 0x800
//!   cbuf goes to an area appended at the end of the zone;
//! - one `f16_copy` per piece of weights (cbuf + QMD in the appended area), sent **at the start of the step** (after
//!   the batch copies of the RAM path): after the previous step's `opt_step`, and the first step converts at start-up.
//!
//! The SM step fields of every rewritten QMD are kept exactly (17 or 26, P3p's mask); the new QMDs take the step of
//! the list's first launch. The numbers are those of P3p **bit for bit** (`mm_tc_v10*` on copies rounded to
//! nearest-even = `mm_tc` / v9 on the f32 originals). Tested **only in SIMULARE** (T331); nothing here ran on a board.

use alloc::vec::Vec;

use gpu_core::error::{GpuError, GpuResult};
use nvidia_rm570::regs::qmd_v03_00 as q;

use crate::f16_copy as fc;
use crate::ln_fwd as lf;
use crate::mm_tc as tc;
use crate::mm_tc_v10 as v10;
use crate::qmd::ComputeQmd;
use crate::train_step::{MixedLaunch, Prog, SLOT, SLOT_TC, TcPick};

fn bad(why: &'static str) -> GpuError {
    GpuError::InvalidArgument(why)
}

/// Where the four programs are loaded (GPU virtual addresses, 256-byte aligned, non-zero).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct V10Programs {
    pub v10_nt: u64,
    pub v10n_nt: u64,
    pub ln_fwd_h16: u64,
    pub f16_copy: u64,
}

/// One `_nt` product moved to v10.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MmJob {
    /// Index in the list.
    pub index: usize,
    /// The product with `a` / `b` = the f16 copies.
    pub args: tc::Args,
    /// `true` = `mm_tc_v10n_nt` (128×64), `false` = `mm_tc_v10_nt` (128×128).
    pub narrow: bool,
}

/// One `ln_fwd` moved to `ln_fwd_h16`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LnJob {
    /// Index in the list.
    pub index: usize,
    pub args: lf::H16Args,
}

/// What [`plan`] found.
#[derive(Clone, Debug, PartialEq)]
pub struct V10Plan {
    pub mms: Vec<MmJob>,
    pub lns: Vec<LnJob>,
    /// The `f16_copy` launches of the weights' pieces, in the order they are sent.
    pub copies: Vec<fc::Args>,
    /// `_nt` products left on v9 (A not from an `ln_fwd`, B outside the weights, or a shape v10 refuses).
    pub left: usize,
    /// Bytes of the f16 copies from the base given to [`plan`].
    pub f16_bytes: u64,
}

impl V10Plan {
    /// Bytes [`finish`] appends to the control zone (256-byte aligned start).
    pub fn aux_bytes(&self) -> usize {
        (self.lns.len() + self.copies.len()) * SLOT_TC as usize
    }
    /// Launches added to the step.
    pub fn added_launches(&self) -> usize {
        self.copies.len()
    }
}

/// The `ln_fwd` arguments of a step launch (`Prog::LnFwd`, rows = grid x), read back from its cbuf.
pub fn ln_args(l: &crate::train_step::Launch) -> Option<lf::Args> {
    if l.prog != Prog::LnFwd {
        return None;
    }
    let u64_at = |o: usize| u64::from_le_bytes(l.cbuf[o..o + 8].try_into().unwrap_or([0; 8]));
    let u32_at = |o: usize| u32::from_le_bytes(l.cbuf[o..o + 4].try_into().unwrap_or([0; 4]));
    let a = lf::Args {
        x: u64_at(0x28),
        gamma: u64_at(0x30),
        beta: u64_at(0x38),
        y: u64_at(0x40),
        mean: u64_at(0x48),
        rstd: u64_at(0x50),
        rows: l.grid[0],
        c: u32_at(0x58),
        eps: f32::from_bits(u32_at(0x60)),
    };
    // The cbuf must be exactly what `Args::cbuf` writes (nothing else hidden in it).
    let cb = a.cbuf()?;
    (l.cbuf[..lf::CBUF_BYTES] == cb[..] && l.grid == a.grid()).then_some(a)
}

fn overlaps(a: u64, al: u64, b: u64, bl: u64) -> bool {
    a < b.saturating_add(bl) && b < a.saturating_add(al)
}

fn up(x: u64, a: u64) -> u64 {
    x.div_ceil(a) * a
}

/// Finds the v10 work in one step's mixed list. `weights` = (address, bytes) of the flat weight buffer (written only
/// by `opt_step`); the f16 copies are laid out from `f16_base` (256-byte aligned, outside the weights); `narrow(tag)`
/// picks `mm_tc_v10n_nt` for a product (session 317: qkv on v10n). A `_nt` product is taken when A = the `y` of the
/// last `ln_fwd` before it, B (n·k f32) lies inside the weights and `mm_tc_v10::fits` takes the copies; otherwise it
/// stays on v9 ([`V10Plan::left`]).
pub fn plan(
    list: &[MixedLaunch],
    weights: (u64, u64),
    f16_base: u64,
    narrow: impl Fn(&'static str) -> bool,
) -> GpuResult<V10Plan> {
    plan_where(list, weights, f16_base, narrow, |_| true)
}

/// [`plan`] restricted to the `_nt` products whose list index `take` accepts (C-169 S4e, session 329: the head of the
/// 8-bit step, whose qkv products are already taken by `q8_train`). A product `take` refuses is skipped: not moved,
/// not counted in [`V10Plan::left`], and its `ln_fwd` / weights get no copy unless another taken product needs them.
pub fn plan_where(
    list: &[MixedLaunch],
    weights: (u64, u64),
    f16_base: u64,
    narrow: impl Fn(&'static str) -> bool,
    take: impl Fn(usize) -> bool,
) -> GpuResult<V10Plan> {
    if f16_base == 0 || !f16_base.is_multiple_of(256) {
        return Err(bad("v10: baza copiilor f16 nealiniata"));
    }
    let mut at = f16_base;
    let mut yh_of: Vec<(u64, u64)> = Vec::new(); // y -> yh
    let mut bh_of: Vec<(u64, u32, u64)> = Vec::new(); // (b, n, bh)
    let mut out = V10Plan {
        mms: Vec::new(),
        lns: Vec::new(),
        copies: Vec::new(),
        left: 0,
        f16_bytes: 0,
    };
    let mut last_ln: Vec<(usize, lf::Args)> = Vec::new();
    for (i, l) in list.iter().enumerate() {
        if let MixedLaunch::Std(x) = l
            && x.prog == Prog::LnFwd
        {
            let a = ln_args(x).ok_or(bad("v10: argumentele ln_fwd necitibile"))?;
            last_ln.retain(|(_, b)| b.y != a.y);
            last_ln.push((i, a));
            continue;
        }
        let MixedLaunch::Tc { args, tag, .. } = l else {
            continue;
        };
        if args.flags & !tc::BIAS != tc::TB || !take(i) {
            continue;
        }
        let Some(&(li, ln)) = last_ln.iter().find(|(_, b)| b.y == args.a) else {
            out.left += 1;
            continue;
        };
        let bn = u64::from(args.n) * u64::from(args.k);
        let in_w = args.b >= weights.0
            && args
                .b
                .checked_add(4 * bn)
                .is_some_and(|e| e <= weights.0 + weights.1);
        if !in_w || bn > u64::from(fc::MAX_N) {
            out.left += 1;
            continue;
        }
        let yh = match yh_of.iter().find(|(y, _)| *y == ln.y) {
            Some(&(_, h)) => h,
            None => {
                let h = at;
                at = up(at + 2 * u64::from(ln.rows) * u64::from(ln.c), 256);
                yh_of.push((ln.y, h));
                h
            }
        };
        let bh = match bh_of
            .iter()
            .find(|(b, n, _)| *b == args.b && u64::from(*n) == bn)
        {
            Some(&(_, _, h)) => h,
            None => {
                let h = at;
                at = up(at + 2 * bn, 256);
                bh_of.push((args.b, bn as u32, h));
                h
            }
        };
        let mut a16 = *args;
        a16.a = yh;
        a16.b = bh;
        let nar = narrow(tag);
        let prog = if nar { v10::V10N_NT } else { v10::V10_NT };
        let h16 = lf::H16Args { ln, yh };
        if !v10::fits(&prog, &a16) || !h16.fits() {
            out.left += 1;
            continue;
        }
        out.mms.push(MmJob {
            index: i,
            args: a16,
            narrow: nar,
        });
        if !out.lns.iter().any(|j| j.index == li) {
            out.lns.push(LnJob {
                index: li,
                args: h16,
            });
        }
        if !out.copies.iter().any(|c| c.dst == bh) {
            let c = fc::Args {
                src: args.b,
                dst: bh,
                n: bn as u32,
            };
            if !c.fits() {
                return Err(bad("v10: bucata de greutati refuzata de f16_copy"));
            }
            out.copies.push(c);
        }
    }
    out.lns.sort_by_key(|j| j.index);
    out.f16_bytes = at - f16_base;
    if overlaps(f16_base, out.f16_bytes, weights.0, weights.1) {
        return Err(bad("v10: copiile f16 peste greutati"));
    }
    Ok(out)
}

/// The QMD words at `off` of `zone`.
pub(crate) fn words(zone: &[u8], off: usize) -> [u32; nvidia_rm570::QMD_SIZE / 4] {
    let mut w = [0u32; nvidia_rm570::QMD_SIZE / 4];
    for (i, c) in zone[off..off + nvidia_rm570::QMD_SIZE]
        .as_chunks::<4>()
        .0
        .iter()
        .enumerate()
    {
        w[i] = u32::from_le_bytes(*c);
    }
    w
}

pub(crate) const STEP_FIELDS: [nvidia_rm570::QmdField; 3] = [
    q::NVC6C0_QMDV03_00_MIN_SM_CONFIG_SHARED_MEM_SIZE,
    q::NVC6C0_QMDV03_00_TARGET_SM_CONFIG_SHARED_MEM_SIZE,
    q::NVC6C0_QMDV03_00_MAX_SM_CONFIG_SHARED_MEM_SIZE,
];

/// `qmd` (built at the 64 KiB step) with the three step fields set to `step`.
pub(crate) fn with_step(
    qmd: [u8; nvidia_rm570::QMD_SIZE],
    step: [u32; 3],
) -> GpuResult<[u8; nvidia_rm570::QMD_SIZE]> {
    let mut w = words(&qmd, 0);
    for (f, v) in STEP_FIELDS.iter().zip(step) {
        f.set(&mut w, v).map_err(GpuError::InvalidArgument)?;
    }
    let mut b = [0u8; nvidia_rm570::QMD_SIZE];
    for (i, x) in w.iter().enumerate() {
        b[4 * i..4 * i + 4].copy_from_slice(&x.to_le_bytes());
    }
    Ok(b)
}

/// What one QMD of the finished step runs (for the report and the tests).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum V10Kind {
    /// A batch copy of the RAM path or a launch of the list left as P3p packed it.
    Same,
    /// A `f16_copy` added at the start of the step.
    Copy,
    /// An `ln_fwd` now on `ln_fwd_h16`.
    LnH16,
    /// A `_nt` product now on `mm_tc_v10_nt` (`false`) / `mm_tc_v10n_nt` (`true`).
    V10 { narrow: bool },
}

/// Rewrites the control zone P3p packed for `list` (`zone` at `zone_va`, `qmds` = its QMD addresses: `n_in` batch
/// copies, then the list, then anything after) as [`plan`] says, appending the area of the new cbufs / QMDs at the
/// end of `zone` (256-byte aligned). Returns the QMD addresses to send (13 `f16_copy` after the `n_in` copies) and
/// what each one runs. Every check is done before the zone is touched: a `_nt` job whose pick is not `mm_tc_v9_nt` /
/// `mm_tc_v9n_nt`, a launch of another kind at a job's index, a QMD outside the zone or with a step other than 17 / 26,
/// or a missing program is refused and `zone` is left as it was.
#[allow(clippy::too_many_arguments)]
pub fn finish(
    zone: &mut Vec<u8>,
    zone_va: u64,
    list: &[MixedLaunch],
    qmds: &[u64],
    n_in: usize,
    picks: &[Option<TcPick>],
    plan: &V10Plan,
    progs: V10Programs,
) -> GpuResult<(Vec<u64>, Vec<V10Kind>)> {
    let p = [
        progs.v10_nt,
        progs.v10n_nt,
        progs.ln_fwd_h16,
        progs.f16_copy,
    ];
    if p.iter().any(|v| *v == 0 || !v.is_multiple_of(256)) {
        return Err(bad("v10: un program lipsa sau nealiniat"));
    }
    if picks.len() != list.len() || qmds.len() < n_in + list.len() || !zone_va.is_multiple_of(256) {
        return Err(bad("v10: listele de alta lungime"));
    }
    let n = nvidia_rm570::QMD_SIZE;
    let qoff = |va: u64, before: usize| -> GpuResult<usize> {
        va.checked_sub(zone_va)
            .map(|o| o as usize)
            .filter(|o| *o >= before && o.checked_add(n).is_some_and(|e| e <= zone.len()))
            .ok_or(bad("v10: un QMD in afara zonei"))
    };
    let units100 = crate::qmd::sm_config_units_ga10x(crate::qmd::SM_CONFIG_STEP_100K)
        .ok_or(bad("v10: unitati necunoscute"))?;
    let step_at = |off: usize| -> GpuResult<[u32; 3]> {
        let w = words(zone, off);
        let s = STEP_FIELDS.map(|f| f.get(&w));
        if s.iter().all(|v| *v == 17) || s.iter().all(|v| *v == units100) {
            Ok(s)
        } else {
            Err(bad("v10: treapta SM necunoscuta intr-un QMD"))
        }
    };
    let c = tc::CBUF_BYTES;
    // 1. Everything checked and built first.
    let mut writes: Vec<(usize, Vec<u8>)> = Vec::new();
    let mut kinds = alloc::vec![V10Kind::Same; qmds.len()];
    for j in &plan.mms {
        let MixedLaunch::Tc { args, .. } =
            list.get(j.index).ok_or(bad("v10: index in afara listei"))?
        else {
            return Err(bad("v10: la indexul unei lucrari _nt nu e mm_tc"));
        };
        if !matches!(picks[j.index], Some(TcPick::V9Nt | TcPick::V9nNt)) {
            return Err(bad("v10: lansarea _nt nu e pe mm_tc_v9*_nt"));
        }
        let (mut same, mut new) = (*args, j.args);
        same.a = 0;
        same.b = 0;
        new.a = 0;
        new.b = 0;
        if same != new {
            return Err(bad("v10: lucrarea nu e a acestei lansari"));
        }
        let qva = qmds[n_in + j.index];
        let off = qoff(qva, c)?;
        let step = step_at(off)?;
        let prog = if j.narrow { v10::V10N_NT } else { v10::V10_NT };
        if !v10::fits(&prog, &j.args) {
            return Err(bad("v10: produsul refuzat de mm_tc_v10"));
        }
        let cb = j
            .args
            .cbuf()
            .ok_or(bad("v10: argumentele mm_tc refuzate"))?;
        let qb = ComputeQmd {
            program_va: if j.narrow {
                progs.v10n_nt
            } else {
                progs.v10_nt
            },
            registers: prog.registers,
            cbuf0_va: qva - c as u64,
            cbuf0_size: c as u32,
            grid: prog.grid(&j.args),
            block: prog.block(),
            release: None,
        }
        .to_bytes_with_sm_config(&prog.shared(), 64 << 10)?;
        writes.push((off - c, cb.to_vec()));
        writes.push((off, with_step(qb, step)?.to_vec()));
        kinds[n_in + j.index] = V10Kind::V10 { narrow: j.narrow };
    }
    let aux0 = zone.len().div_ceil(256) * 256;
    let aux_va = zone_va + aux0 as u64;
    let slot = SLOT_TC as usize;
    for (k, j) in plan.lns.iter().enumerate() {
        let MixedLaunch::Std(x) = list.get(j.index).ok_or(bad("v10: index in afara listei"))?
        else {
            return Err(bad("v10: la indexul unei lucrari ln nu e ln_fwd"));
        };
        if ln_args(x) != Some(j.args.ln) {
            return Err(bad("v10: lucrarea ln nu e a acestei lansari"));
        }
        let off = qoff(qmds[n_in + j.index], SLOT as usize - n)?;
        let step = step_at(off)?;
        let cb = j
            .args
            .cbuf()
            .ok_or(bad("v10: argumentele ln_fwd_h16 refuzate"))?;
        let cva = aux_va + (k * slot) as u64;
        let qb = ComputeQmd {
            program_va: progs.ln_fwd_h16,
            registers: lf::H16_REGISTERS,
            cbuf0_va: cva,
            cbuf0_size: lf::H16_CBUF_BYTES as u32,
            grid: j.args.grid(),
            block: lf::BLOCK,
            release: None,
        }
        .to_bytes_with_sm_config(&lf::H16_SHARED, 64 << 10)?;
        writes.push((aux0 + k * slot, cb.to_vec()));
        writes.push((off, with_step(qb, step)?.to_vec()));
        kinds[n_in + j.index] = V10Kind::LnH16;
    }
    let first = qoff(*qmds.get(n_in).ok_or(bad("v10: lista goala"))?, 0)?;
    let first_step = step_at(first)?;
    let mut new_q = Vec::with_capacity(plan.copies.len());
    for (k, a) in plan.copies.iter().enumerate() {
        let at = aux0 + (plan.lns.len() + k) * slot;
        let cb = a.cbuf().ok_or(bad("v10: argumentele f16_copy refuzate"))?;
        let qb = ComputeQmd {
            program_va: progs.f16_copy,
            registers: fc::REGISTERS,
            cbuf0_va: zone_va + at as u64,
            cbuf0_size: fc::CBUF_BYTES as u32,
            grid: a.grid(),
            block: fc::BLOCK,
            release: None,
        }
        .to_bytes_with_sm_config(&fc::SHARED, 64 << 10)?;
        writes.push((at, cb.to_vec()));
        writes.push((at + fc::CBUF_BYTES, with_step(qb, first_step)?.to_vec()));
        new_q.push(zone_va + (at + fc::CBUF_BYTES) as u64);
    }
    // 2. Then the zone.
    zone.resize(aux0 + plan.aux_bytes(), 0);
    for (at, b) in writes {
        zone[at..at + b.len()].copy_from_slice(&b);
    }
    let mut q_out = Vec::with_capacity(qmds.len() + new_q.len());
    q_out.extend_from_slice(&qmds[..n_in]);
    q_out.extend_from_slice(&new_q);
    q_out.extend_from_slice(&qmds[n_in..]);
    let mut k_out = Vec::with_capacity(q_out.len());
    k_out.extend_from_slice(&kinds[..n_in]);
    k_out.extend(core::iter::repeat_n(V10Kind::Copy, new_q.len()));
    k_out.extend_from_slice(&kinds[n_in..]);
    Ok((q_out, k_out))
}

/// The rule of session 317 (§10, os-535): qkv on `mm_tc_v10n_nt`, the head (and anything else) on `mm_tc_v10_nt`.
pub fn narrow_os535(tag: &'static str) -> bool {
    tag.ends_with(":qkv")
}
