//! C-168 v10 phase **F4c-a** (`docs/C-168_V10_F16_PROPUNERE.md` §20, session 331): the tied head's backward products
//! (`inapoi:cap-dW` = `_tn`, `inapoi:cap-dX` = `_nn`) on the F4a programs, both operands read as binary16.
//!
//! Applied **after** [`crate::v10_step::finish`] on the same zone. The copies of B already exist in the F3b step: `hf`
//! (the `y` of `ln-final`) has its `yh` written by `ln_fwd_h16`, the token table has its `f16_copy` at the start of
//! the step. The only new copy is `dlogits` (n · v numbers), made by one `f16_copy` launch inserted right after the
//! cross-entropy launch (`eroarea`), before `cap-dW`. [`plan`] finds the work; [`finish`] rewrites the two cbufs
//! (`a`, `b`) and QMDs in place (SM step fields kept) and appends the copy's cbuf + QMD to the zone.
//!
//! The numbers are those of the F3b step **bit for bit** (`mm_tc_v10*` on copies rounded to nearest-even = `mm_tc` /
//! v9 / v7 on the f32 originals). Tested **only in SIMULARE** (T343); nothing here ran on a board.

use alloc::vec::Vec;

use gpu_core::error::{GpuError, GpuResult};

use crate::f16_copy as fc;
use crate::mm_tc as tc;
use crate::mm_tc_v10 as v10;
use crate::qmd::ComputeQmd;
use crate::train_step::{Launch, MixedLaunch, Prog, SLOT_TC, TcPick};
use crate::v10_step::{V10Plan, with_step, words};

fn bad(why: &'static str) -> GpuError {
    GpuError::InvalidArgument(why)
}

/// The tags of the two products.
pub const TAG_DW: &str = "inapoi:cap-dW";
pub const TAG_DX: &str = "inapoi:cap-dX";
/// The tag of the cross-entropy launch that writes `dlogits`.
pub const TAG_XENT: &str = "eroarea";

/// Where the programs are loaded (GPU virtual addresses, 256-byte aligned, non-zero). `f16_copy` is the one of
/// [`crate::v10_step::V10Programs`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadPrograms {
    pub v10_tn: u64,
    pub v10n_nn: u64,
    pub f16_copy: u64,
}

/// One product moved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Job {
    /// Index in the list.
    pub index: usize,
    /// The product with `a` / `b` = the f16 copies.
    pub args: tc::Args,
    /// `V10_TN` (cap-dW) or `V10N_NN` (cap-dX).
    pub prog: v10::Program,
}

/// What [`plan`] found.
#[derive(Clone, Debug, PartialEq)]
pub struct HeadPlan {
    /// Index of the cross-entropy launch; the copy goes right after it.
    pub xent: usize,
    /// cap-dW, then cap-dX if it was asked for.
    pub jobs: Vec<Job>,
    /// The copy of `dlogits`.
    pub copy: fc::Args,
    /// Bytes of the new copy from the base given to [`plan`] (256-byte aligned).
    pub f16_bytes: u64,
}

impl HeadPlan {
    /// Bytes [`finish`] appends to the control zone (256-byte aligned start).
    pub fn aux_bytes(&self) -> usize {
        SLOT_TC as usize
    }
}

/// The `dlogits` address and `rows · v` of a cross-entropy launch, read back from its cbuf (0x38, 0x48; rows = grid x
/// for `xent`, grid x · grid y = n · B for the patch phase's `xent_k`, C-183 G2 — both keep `dlogits` / `v` there).
fn xent_out(l: &Launch) -> Option<(u64, u64)> {
    let rows = match l.prog {
        Prog::Xent => u64::from(l.grid[0]),
        Prog::XentK => u64::from(l.grid[0]) * u64::from(l.grid[1]),
        _ => return None,
    };
    let d = u64::from_le_bytes(l.cbuf[0x38..0x40].try_into().ok()?);
    let v = u32::from_le_bytes(l.cbuf[0x48..0x4c].try_into().ok()?);
    Some((d, rows * u64::from(v)))
}

fn overlaps(a: u64, al: u64, b: u64, bl: u64) -> bool {
    a < b.saturating_add(bl) && b < a.saturating_add(al)
}

/// Finds the head's backward in one step's mixed list: `eroarea` (xent), right after it `cap-dW` (`_tn`, A =
/// `dlogits`, B = a `y` whose `yh` the v10 plan writes), right after that `cap-dX` (`_nn`, A = `dlogits`, B = a piece
/// of weights the v10 plan copies). `eroarea` may be the patch phase's `xent_k` (C-183 G2; then only
/// [`crate::v10_xent_ko16`] may move it, `v10_xent16` / `v10_xent_o16` refuse it). `dx = false` moves only cap-dW. The copy of `dlogits` is laid out at `f16_base`
/// (256-byte aligned, outside the v10 copies). Anything missing or of another shape is refused (nothing guessed).
pub fn plan(list: &[MixedLaunch], v: &V10Plan, f16_base: u64, dx: bool) -> GpuResult<HeadPlan> {
    if f16_base == 0 || !f16_base.is_multiple_of(256) {
        return Err(bad("v10 cap: baza copiei nealiniata"));
    }
    let xent = list
        .iter()
        .position(|l| matches!(l, MixedLaunch::Std(x) if matches!(x.prog, Prog::Xent | Prog::XentK) && x.tag == TAG_XENT))
        .ok_or(bad("v10 cap: lipseste eroarea (xent)"))?;
    let MixedLaunch::Std(x) = &list[xent] else {
        return Err(bad("v10 cap: lipseste eroarea (xent)"));
    };
    let (dl, n) = xent_out(x).ok_or(bad("v10 cap: argumentele xent necitibile"))?;
    let tc_at = |i: usize, tag: &str| -> GpuResult<tc::Args> {
        match list.get(i) {
            Some(MixedLaunch::Tc { args, tag: t, .. }) if *t == tag => Ok(*args),
            _ => Err(bad("v10 cap: produsele capului nu urmeaza dupa xent")),
        }
    };
    let dw = tc_at(xent + 1, TAG_DW)?;
    // cap-dW: C[v, c] = dlogits[n, v]ᵀ · hf[n, c].
    if dw.flags != tc::TA || dw.a != dl || u64::from(dw.k) * u64::from(dw.m) != n {
        return Err(bad("v10 cap: cap-dW nu e dlogitsᵀ · hf"));
    }
    let yh = v
        .lns
        .iter()
        .find(|j| j.args.ln.y == dw.b && j.args.ln.rows == dw.k && j.args.ln.c == dw.n)
        .map(|j| j.args.yh)
        .ok_or(bad("v10 cap: hf fara copie f16 in planul v10"))?;
    if n > u64::from(fc::MAX_N) {
        return Err(bad("v10 cap: dlogits prea lung pentru f16_copy"));
    }
    let copy = fc::Args {
        src: dl,
        dst: f16_base,
        n: n as u32,
    };
    if !copy.fits() {
        return Err(bad("v10 cap: copia dlogits refuzata de f16_copy"));
    }
    let f16_bytes = (2 * n).div_ceil(256) * 256;
    if overlaps(f16_base, f16_bytes, dl, 4 * n) {
        return Err(bad("v10 cap: copia peste dlogits"));
    }
    if v.lns.iter().any(|j| {
        overlaps(
            f16_base,
            f16_bytes,
            j.args.yh,
            2 * u64::from(j.args.ln.rows) * u64::from(j.args.ln.c),
        )
    }) || v
        .copies
        .iter()
        .any(|c| overlaps(f16_base, f16_bytes, c.dst, 2 * u64::from(c.n)))
    {
        return Err(bad("v10 cap: copia peste copiile v10"));
    }
    let mut jobs = Vec::with_capacity(2);
    let mut a16 = dw;
    a16.a = f16_base;
    a16.b = yh;
    if !v10::fits_layout(&v10::V10_TN, &a16) {
        return Err(bad("v10 cap: cap-dW refuzat de mm_tc_v10_tn"));
    }
    jobs.push(Job {
        index: xent + 1,
        args: a16,
        prog: v10::V10_TN,
    });
    if dx {
        let d = tc_at(xent + 2, TAG_DX)?;
        // cap-dX: C[n, c] = dlogits[n, v] · table[v, c].
        if d.flags != 0 || d.a != dl || u64::from(d.m) * u64::from(d.k) != n {
            return Err(bad("v10 cap: cap-dX nu e dlogits · tabel"));
        }
        let bn = u64::from(d.k) * u64::from(d.n);
        let bh = v
            .copies
            .iter()
            .find(|c| c.src == d.b && u64::from(c.n) == bn)
            .map(|c| c.dst)
            .ok_or(bad("v10 cap: tabelul fara copie f16 in planul v10"))?;
        let mut b16 = d;
        b16.a = f16_base;
        b16.b = bh;
        if !v10::fits_layout(&v10::V10N_NN, &b16) {
            return Err(bad("v10 cap: cap-dX refuzat de mm_tc_v10n_nn"));
        }
        jobs.push(Job {
            index: xent + 2,
            args: b16,
            prog: v10::V10N_NN,
        });
    }
    Ok(HeadPlan {
        xent,
        jobs,
        copy,
        f16_bytes,
    })
}

/// What one QMD of the finished step runs (for the report and the tests).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadKind {
    /// Left as the zone had it.
    Same,
    /// The `f16_copy` of `dlogits`, after xent.
    Copy,
    /// cap-dW now on `mm_tc_v10_tn`.
    Dw,
    /// cap-dX now on `mm_tc_v10n_nn`.
    Dx,
}

/// Rewrites the zone [`crate::v10_step::finish`] returned (`zone` at `zone_va`, `qmds` = its QMD list; the list's
/// launch `i` is `qmds[first + i]`) as `plan` says and appends the copy's cbuf + QMD (256-byte aligned). Returns the
/// QMD list with the copy inserted right after xent, and what each QMD runs. Every check is done before the zone is
/// touched: cap-dW not on `mm_tc_v9_tn`, cap-dX not on `mm_tc_v7` / `mm_tc_v9*_nn`, another launch at a job's index, a
/// QMD outside the zone or with a step other than 17 / 26, or a missing program → refused, `zone` left as it was.
#[allow(clippy::too_many_arguments)]
pub fn finish(
    zone: &mut Vec<u8>,
    zone_va: u64,
    list: &[MixedLaunch],
    qmds: &[u64],
    first: usize,
    picks: &[Option<TcPick>],
    plan: &HeadPlan,
    progs: HeadPrograms,
) -> GpuResult<(Vec<u64>, Vec<HeadKind>)> {
    let p = [progs.v10_tn, progs.v10n_nn, progs.f16_copy];
    if p.iter().any(|v| *v == 0 || !v.is_multiple_of(256)) {
        return Err(bad("v10 cap: un program lipsa sau nealiniat"));
    }
    if picks.len() != list.len()
        || qmds.len() < first + list.len()
        || !zone_va.is_multiple_of(256)
        || plan.xent >= list.len()
    {
        return Err(bad("v10 cap: listele de alta lungime"));
    }
    if !matches!(&list[plan.xent], MixedLaunch::Std(x) if xent_out(x).is_some_and(|(d, n)| d == plan.copy.src && n == u64::from(plan.copy.n)))
    {
        return Err(bad("v10 cap: la indexul xent nu e eroarea planului"));
    }
    let n = nvidia_rm570::QMD_SIZE;
    let c = tc::CBUF_BYTES;
    let qoff = |va: u64| -> GpuResult<usize> {
        va.checked_sub(zone_va)
            .map(|o| o as usize)
            .filter(|o| *o >= c && o.checked_add(n).is_some_and(|e| e <= zone.len()))
            .ok_or(bad("v10 cap: un QMD in afara zonei"))
    };
    let units100 = crate::qmd::sm_config_units_ga10x(crate::qmd::SM_CONFIG_STEP_100K)
        .ok_or(bad("v10 cap: unitati necunoscute"))?;
    let step_at = |off: usize| -> GpuResult<[u32; 3]> {
        let w = words(zone, off);
        let s = crate::v10_step::STEP_FIELDS.map(|f| f.get(&w));
        if s.iter().all(|v| *v == 17) || s.iter().all(|v| *v == units100) {
            Ok(s)
        } else {
            Err(bad("v10 cap: treapta SM necunoscuta intr-un QMD"))
        }
    };
    let mut writes: Vec<(usize, Vec<u8>)> = Vec::new();
    let mut kinds = alloc::vec![HeadKind::Same; qmds.len()];
    for j in &plan.jobs {
        let Some(MixedLaunch::Tc { args, .. }) = list.get(j.index) else {
            return Err(bad("v10 cap: la indexul unei lucrari nu e mm_tc"));
        };
        let (kind, ok) = if j.prog == v10::V10_TN {
            (HeadKind::Dw, matches!(picks[j.index], Some(TcPick::V9Tn)))
        } else if j.prog == v10::V10N_NN {
            (
                HeadKind::Dx,
                matches!(
                    picks[j.index],
                    Some(TcPick::V7 | TcPick::V9Nn | TcPick::V9nNn)
                ),
            )
        } else {
            return Err(bad("v10 cap: alt program decat v10_tn / v10n_nn"));
        };
        if !ok {
            return Err(bad("v10 cap: produsul capului nu e pe programul asteptat"));
        }
        let (mut same, mut new) = (*args, j.args);
        same.a = 0;
        same.b = 0;
        new.a = 0;
        new.b = 0;
        if same != new || !v10::fits_layout(&j.prog, &j.args) {
            return Err(bad("v10 cap: lucrarea nu e a acestei lansari"));
        }
        let qva = qmds[first + j.index];
        let off = qoff(qva)?;
        let step = step_at(off)?;
        let cb = j
            .args
            .cbuf()
            .ok_or(bad("v10 cap: argumentele mm_tc refuzate"))?;
        let qb = ComputeQmd {
            program_va: if kind == HeadKind::Dw {
                progs.v10_tn
            } else {
                progs.v10n_nn
            },
            registers: j.prog.registers,
            cbuf0_va: qva - c as u64,
            cbuf0_size: c as u32,
            grid: j.prog.grid(&j.args),
            block: j.prog.block(),
            release: None,
        }
        .to_bytes_with_sm_config(&j.prog.shared(), 64 << 10)?;
        writes.push((off - c, cb.to_vec()));
        writes.push((off, with_step(qb, step)?.to_vec()));
        kinds[first + j.index] = kind;
    }
    // The copy: its step = xent's QMD's.
    let xoff = qmds[first + plan.xent]
        .checked_sub(zone_va)
        .map(|o| o as usize)
        .filter(|o| o.checked_add(n).is_some_and(|e| e <= zone.len()))
        .ok_or(bad("v10 cap: un QMD in afara zonei"))?;
    let xstep = step_at(xoff)?;
    let aux0 = zone.len().div_ceil(256) * 256;
    let cb = plan
        .copy
        .cbuf()
        .ok_or(bad("v10 cap: argumentele f16_copy refuzate"))?;
    let qb = ComputeQmd {
        program_va: progs.f16_copy,
        registers: fc::REGISTERS,
        cbuf0_va: zone_va + aux0 as u64,
        cbuf0_size: fc::CBUF_BYTES as u32,
        grid: plan.copy.grid(),
        block: fc::BLOCK,
        release: None,
    }
    .to_bytes_with_sm_config(&fc::SHARED, 64 << 10)?;
    writes.push((aux0, cb.to_vec()));
    writes.push((aux0 + fc::CBUF_BYTES, with_step(qb, xstep)?.to_vec()));
    let copy_va = zone_va + (aux0 + fc::CBUF_BYTES) as u64;
    // Then the zone.
    zone.resize(aux0 + plan.aux_bytes(), 0);
    for (at, b) in writes {
        zone[at..at + b.len()].copy_from_slice(&b);
    }
    let cut = first + plan.xent + 1;
    let mut q_out = Vec::with_capacity(qmds.len() + 1);
    q_out.extend_from_slice(&qmds[..cut]);
    q_out.push(copy_va);
    q_out.extend_from_slice(&qmds[cut..]);
    let mut k_out = Vec::with_capacity(q_out.len());
    k_out.extend_from_slice(&kinds[..cut]);
    k_out.push(HeadKind::Copy);
    k_out.extend_from_slice(&kinds[cut..]);
    Ok((q_out, k_out))
}
