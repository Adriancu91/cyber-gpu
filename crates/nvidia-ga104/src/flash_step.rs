//! C-173 F step F-d, part 2b (`docs/C-173_ATENTIA_PROPRIE_PLAN.md` §19, predictions G-1…G-5 pushed before this code):
//! the **FlashAttention F7 step** — the control zone the mixed packer built for [`Plan::step_mixed_flash`]'s list,
//! rewritten in place (as `q8_train::finish*` does for the 8-bit step):
//!
//! | today's launch (tensor cores) | F7 |
//! |---|---|
//! | `AttnFwdTc` (`attn_fwd_tc`, also the "inapoi:atentia-P" re-launch of shared-P plans) | `attn_fwd_fa` in place: the same cbuf (lse where P was) |
//! | `Attn0Tc` (dS) | a **new** `attn_dsum` launch (D = Σ dO∘O) sent right before, then `attn_back_kv_fa` in place (dK, dV, dS f16) |
//! | `AttnTc` (dQ, dK, dV) | the dQ pass `attn_back_tile_tc16_h16_dq` in place (dQ = dS·K from the f16 half rows) |
//!
//! The new `attn_dsum` cbufs / QMDs go in an area appended at the end of the zone (256-byte aligned,
//! [`crate::train_step::SLOT_TC`] each); its QMD address is put in the list to send right before the `attn_back_kv_fa`
//! it feeds. The shared-memory
//! step of the old QMD (64 KiB or GA10x's 100 KiB) is kept. Everything is checked before the zone is touched; on any
//! refusal the zone is left as it was. No `-pmax` yet (an attention on a `_pm` program is refused, §19 (3)).
//!
//! SIMULARE only (T449): the four programs' CPU models are the oracle `gpu_compute::attn_flash` bit for bit (T447);
//! nothing here has run on the RTX 3070 Ti, and nothing here touches a board register.

use alloc::vec::Vec;

use gpu_core::error::{GpuError, GpuResult};

use crate::attn_back::{Args as BArgs, Mode};
use crate::attn_back_h16 as h16;
use crate::attn_back_kv_fa as kv;
use crate::attn_back_tile_tc16_v4 as q4;
use crate::attn_dsum as dsm;
use crate::attn_fwd::Args as FArgs;
use crate::attn_fwd_fa as fa;
use crate::qmd::{ComputeQmd, SM_CONFIG_STEP_100K, SharedMemory, sm_config_units_ga10x};
use crate::train_step::{Launch, MixedLaunch, Plan, Prog};
use crate::v10_step::{STEP_FIELDS, words};

fn bad(why: &'static str) -> GpuError {
    GpuError::InvalidArgument(why)
}

/// Where the OS loaded the four F7 programs (each non-zero, 256-byte aligned).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlashPrograms {
    /// [`crate::attn_fwd_fa::ATTN_FWD_FA`].
    pub fwd: u64,
    /// [`crate::attn_dsum::ATTN_DSUM`].
    pub dsum: u64,
    /// [`crate::attn_back_kv_fa::ATTN_BACK_KV_FA`].
    pub kv: u64,
    /// [`crate::attn_back_h16::ATTN_BACK_TILE_TC16_H16_DQ`].
    pub dq: u64,
}

impl FlashPrograms {
    fn all(&self) -> [u64; 4] {
        [self.fwd, self.dsum, self.kv, self.dq]
    }
}

/// What one QMD of the finished step runs (for the report and the tests).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlashKind {
    /// A launch as the packer left it (or anything before / after the list).
    Same,
    /// `attn_fwd_fa` (in place of `attn_fwd_tc`).
    Fwd,
    /// `attn_dsum` (new, in the appended area).
    Dsum,
    /// `attn_back_kv_fa` (in place of the dS program).
    Kv,
    /// The dQ pass (in place of the dQ / dK / dV program).
    Dq,
}

fn u64_le(cb: &[u8], o: usize) -> u64 {
    cb.get(o..o + 8)
        .and_then(|b| b.try_into().ok())
        .map_or(0, u64::from_le_bytes)
}

fn u32_le(cb: &[u8], o: usize) -> u32 {
    cb.get(o..o + 4)
        .and_then(|b| b.try_into().ok())
        .map_or(0, u32::from_le_bytes)
}

/// The arguments of an `attn_fwd`-shaped F32 launch (its 0x100-byte cbuf, the batch = grid z).
fn fwd_args(x: &Launch) -> FArgs {
    let cb = &x.cbuf;
    FArgs {
        qkv: u64_le(cb, 0x28),
        p: u64_le(cb, 0x30),
        att: u64_le(cb, 0x38),
        batch: x.grid[2],
        t: u32_le(cb, 0x40),
        c: u32_le(cb, 0x44),
        heads: u32_le(cb, 0x48),
        scale: f32::from_bits(u32_le(cb, 0x50)),
    }
}

/// The arguments of an `attn_back`-shaped F32 launch.
fn back_args(x: &Launch) -> BArgs {
    let cb = &x.cbuf;
    BArgs {
        qkv: u64_le(cb, 0x28),
        p: u64_le(cb, 0x30),
        dout: u64_le(cb, 0x38),
        ds: u64_le(cb, 0x40),
        dqkv: u64_le(cb, 0x48),
        batch: x.grid[2],
        t: u32_le(cb, 0x50),
        c: u32_le(cb, 0x54),
        heads: u32_le(cb, 0x58),
        scale: f32::from_bits(u32_le(cb, 0x64)),
        mode: if u32_le(cb, 0x60) == 1 {
            Mode::Columns
        } else {
            Mode::Rows
        },
    }
}

/// The step (bytes) of an old QMD: the three step fields equal, 64 KiB (17) or 100 KiB (26); else `None`.
fn step_of(zone: &[u8], off: usize) -> Option<u32> {
    let w = words(zone, off);
    let v = STEP_FIELDS.map(|f| f.get(&w));
    if v[0] != v[1] || v[1] != v[2] {
        return None;
    }
    [64 << 10, SM_CONFIG_STEP_100K]
        .into_iter()
        .find(|&s| sm_config_units_ga10x(s) == Some(v[0]))
}

fn encode(q: &ComputeQmd, sh: &SharedMemory, step: u32) -> GpuResult<Vec<u8>> {
    Ok(q.to_bytes_with_sm_config_ga10x(sh, step)?.to_vec())
}

/// The layer buffers of launch `x` (its layer must exist in `plan`).
fn layer_of(plan: &Plan, x: &Launch) -> GpuResult<crate::train_step::LayerBufs> {
    x.layer
        .and_then(|l| plan.layers.get(usize::from(l)).copied())
        .ok_or(bad("pas-flash: lansarea atentiei fara strat"))
}

/// Rewrites the control zone the mixed packer built for `list` (a list of [`Plan::step_mixed_flash`]; `zone` at
/// `zone_va`, `qmds` = its QMD addresses: `n_in` before the list, then the list in order) onto the four F7 programs at
/// `progs`, as the module says. Returns the QMD addresses to send (`qmds` with one `attn_dsum` before every
/// `attn_back_kv_fa`) and what each one runs. Refused, with `zone` unchanged: a plan without `with_flash`, a program
/// address 0 or not 256-aligned, lists of other lengths, an attention launch left on an F32 program, an attention
/// launch whose buffers are not its layer's lse / att / the plan's dS, a slot whose cbuf is not today's (another
/// program, e.g. a `_pm` one), a QMD outside the zone or at another step, a shape the F7 programs refuse.
pub fn finish_flash(
    zone: &mut Vec<u8>,
    zone_va: u64,
    list: &[MixedLaunch],
    qmds: &[u64],
    n_in: usize,
    plan: &Plan,
    progs: FlashPrograms,
) -> GpuResult<(Vec<u64>, Vec<FlashKind>)> {
    if !plan.flash() || plan.dsum == 0 {
        return Err(bad("pas-flash: planul nu e with_flash"));
    }
    if progs
        .all()
        .iter()
        .any(|&v| v == 0 || !v.is_multiple_of(256))
    {
        return Err(bad("pas-flash: un program F7 lipsa sau nealiniat"));
    }
    if qmds.len() < n_in + list.len() || !zone_va.is_multiple_of(256) {
        return Err(bad("pas-flash: listele de alta lungime"));
    }
    let n = nvidia_rm570::QMD_SIZE;
    let c = crate::mm_tc::CBUF_BYTES;
    // the slot of launch k: (cbuf offset, QMD offset), both inside the zone
    let slot = |k: usize| -> GpuResult<(usize, usize)> {
        let qva = qmds[n_in + k];
        let off = qva
            .checked_sub(zone_va)
            .and_then(|o| usize::try_from(o).ok())
            .filter(|o| *o >= c && o.checked_add(n).is_some_and(|e| e <= zone.len()))
            .ok_or(bad("pas-flash: un QMD in afara zonei"))?;
        Ok((off - c, off))
    };
    // (offset, bytes) written in place; the appended dsum slots; per launch index: the dsum QMD to send before it
    let mut pre: Vec<(usize, Vec<u8>)> = Vec::new();
    let mut extra: Vec<u8> = Vec::new();
    let base = zone.len().next_multiple_of(256);
    let mut before: Vec<(usize, u64)> = Vec::new();
    let mut kinds_at: Vec<(usize, FlashKind)> = Vec::new();
    let (mut n_fwd, mut n_kv, mut n_dq) = (0usize, 0usize, 0usize);
    for (k, l) in list.iter().enumerate() {
        match l {
            MixedLaunch::Std(x)
                if matches!(
                    x.prog,
                    Prog::AttnFwd
                        | Prog::AttnBack
                        | Prog::AttnP
                        | Prog::AttnPTile
                        | Prog::AttnFwdTile2
                        | Prog::AttnFwdTile3
                        | Prog::AttnBackTile0_2
                        | Prog::AttnBackTile0_3
                        | Prog::AttnBackTile2
                        | Prog::AttnBackTile3
                ) =>
            {
                return Err(bad("pas-flash: o atentie a ramas pe programele F32"));
            }
            MixedLaunch::AttnFwdTc(x) => {
                let ly = layer_of(plan, x)?;
                let a = fwd_args(x);
                if a.p != ly.p || a.att != ly.att || a.qkv != ly.qkv {
                    return Err(bad(
                        "pas-flash: atentia inainte nu scrie lse / att ale stratului",
                    ));
                }
                let cb_old = crate::attn_fwd_tc::cbuf_from_f32(&x.cbuf)
                    .ok_or(bad("pas-flash: attn_fwd_tc refuzat"))?;
                let cb = fa::cbuf(&a).ok_or(bad("pas-flash: attn_fwd_fa refuza lansarea"))?;
                let (co, qo) = slot(k)?;
                if zone[co..qo] != cb_old[..] {
                    return Err(bad("pas-flash: cbuf-ul atentiei inainte nu e cel de azi"));
                }
                let step =
                    step_of(zone, qo).ok_or(bad("pas-flash: alta treapta a memoriei comune"))?;
                let q = fa::qmd(&a, progs.fwd, zone_va + co as u64, None)
                    .ok_or(bad("pas-flash: attn_fwd_fa refuza lansarea"))?;
                pre.push((co, cb.to_vec()));
                pre.push((qo, encode(&q, &fa::SHARED, step)?));
                kinds_at.push((k, FlashKind::Fwd));
                n_fwd += 1;
            }
            MixedLaunch::Attn0Tc(x) => {
                let ly = layer_of(plan, x)?;
                let b = back_args(x);
                if b.mode != Mode::Rows || b.p != ly.p || b.qkv != ly.qkv || b.ds != plan.ds {
                    return Err(bad(
                        "pas-flash: dS nu citeste lse-ul stratului / dS-ul planului",
                    ));
                }
                let cb_old = crate::attn_back_tile0_tc::cbuf_from_f32(&x.cbuf)
                    .ok_or(bad("pas-flash: attn_back_tile0_tc refuzat"))?;
                let ka = kv::Args {
                    qkv: b.qkv,
                    dout: b.dout,
                    lse: b.p,
                    dsum: plan.dsum,
                    ds: b.ds,
                    dqkv: b.dqkv,
                    batch: b.batch,
                    t: b.t,
                    c: b.c,
                    heads: b.heads,
                    scale: b.scale,
                };
                let da = dsm::Args {
                    dout: b.dout,
                    att: ly.att,
                    dsum: plan.dsum,
                    batch: b.batch,
                    t: b.t,
                    c: b.c,
                    heads: b.heads,
                };
                let kcb = kv::cbuf(&ka).ok_or(bad("pas-flash: attn_back_kv_fa refuza lansarea"))?;
                let dcb = dsm::cbuf(&da).ok_or(bad("pas-flash: attn_dsum refuza lansarea"))?;
                let (co, qo) = slot(k)?;
                if zone[co..qo] != cb_old[..] {
                    return Err(bad("pas-flash: cbuf-ul lui dS nu e cel de azi"));
                }
                let step =
                    step_of(zone, qo).ok_or(bad("pas-flash: alta treapta a memoriei comune"))?;
                let kq = kv::qmd(&ka, progs.kv, zone_va + co as u64, None)
                    .ok_or(bad("pas-flash: attn_back_kv_fa refuza lansarea"))?;
                pre.push((co, kcb.to_vec()));
                pre.push((qo, encode(&kq, &kv::SHARED, step)?));
                // the new attn_dsum slot, appended
                let at = base + extra.len();
                let dq = dsm::qmd(&da, progs.dsum, zone_va + at as u64, None)
                    .ok_or(bad("pas-flash: attn_dsum refuza lansarea"))?;
                extra.extend_from_slice(&dcb);
                extra.extend_from_slice(&encode(&dq, &dsm::SHARED, step)?);
                extra.resize(extra.len().next_multiple_of(256), 0);
                before.push((k, zone_va + (at + c) as u64));
                kinds_at.push((k, FlashKind::Kv));
                n_kv += 1;
            }
            MixedLaunch::AttnTc(x) => {
                let ly = layer_of(plan, x)?;
                let b = back_args(x);
                if b.mode != Mode::Columns || b.p != ly.p || b.qkv != ly.qkv || b.ds != plan.ds {
                    return Err(bad("pas-flash: dQ nu citeste dS-ul planului"));
                }
                let cb_old = crate::attn_back_tile_tc::cbuf_from_f32(&x.cbuf)
                    .ok_or(bad("pas-flash: attn_back_tile_tc refuzat"))?;
                if !h16::fits_dqkv(&b) {
                    return Err(bad("pas-flash: trecerea dQ refuza lansarea"));
                }
                let cb = q4::cbuf(&b).ok_or(bad("pas-flash: trecerea dQ refuza lansarea"))?;
                let (co, qo) = slot(k)?;
                if zone[co..qo] != cb_old[..] {
                    return Err(bad("pas-flash: cbuf-ul lui dQKV nu e cel de azi"));
                }
                let step =
                    step_of(zone, qo).ok_or(bad("pas-flash: alta treapta a memoriei comune"))?;
                let q = ComputeQmd {
                    program_va: progs.dq,
                    registers: h16::DQ_REGISTERS,
                    cbuf0_va: zone_va + co as u64,
                    cbuf0_size: q4::CBUF_BYTES as u32,
                    grid: q4::grid(&b),
                    block: q4::BLOCK,
                    release: None,
                };
                pre.push((co, cb.to_vec()));
                pre.push((qo, encode(&q, &h16::DQ_SHARED, step)?));
                kinds_at.push((k, FlashKind::Dq));
                n_dq += 1;
            }
            _ => {}
        }
    }
    if n_fwd == 0 || n_kv == 0 || n_kv != n_dq {
        return Err(bad("pas-flash: lista nu are atentia intreaga"));
    }
    // the list to send: qmds with the dsum QMD right before its kv
    let mut send = Vec::with_capacity(qmds.len() + before.len());
    let mut kinds = Vec::with_capacity(qmds.len() + before.len());
    for (i, &q) in qmds.iter().enumerate() {
        let k = i.checked_sub(n_in).filter(|k| *k < list.len());
        if let Some(k) = k
            && let Some(&(_, d)) = before.iter().find(|(j, _)| *j == k)
        {
            send.push(d);
            kinds.push(FlashKind::Dsum);
        }
        send.push(q);
        kinds.push(
            k.and_then(|k| kinds_at.iter().find(|(j, _)| *j == k).map(|(_, t)| *t))
                .unwrap_or(FlashKind::Same),
        );
    }
    // everything checked: write
    for (o, b) in pre {
        zone[o..o + b.len()].copy_from_slice(&b);
    }
    zone.resize(base, 0);
    zone.extend_from_slice(&extra);
    Ok((send, kinds))
}

/// C-173 F step F-d, part 2d (`docs/C-173_ATENTIA_PROPRIE_PLAN.md` §21): puts the `attn_dsum` QMDs of a finished F7
/// step (`flash` = [`finish_flash`]'s result) into `chain`, the QMD list another rewrite of the same zone made (e.g. the
/// 8-bit step's `q8_train::finish*`, run on the same `qmds` / `n_in`): each `attn_dsum` right before its
/// `attn_back_kv_fa`. Returns the list to send and what each QMD runs (`Fwd` / `Kv` / `Dq` found by address, the rest
/// `Same`). Refused: `flash` malformed (lengths differ, an `attn_dsum` not followed by its kv, no `attn_dsum`), a kv
/// QMD missing from `chain` or there twice, an `attn_dsum` QMD already in `chain`.
pub fn splice_dsum(
    chain: &[u64],
    flash: &(Vec<u64>, Vec<FlashKind>),
) -> GpuResult<(Vec<u64>, Vec<FlashKind>)> {
    let (send, kinds) = flash;
    if send.len() != kinds.len() {
        return Err(bad("pas-flash: rezultatul flash stricat"));
    }
    // (kv QMD, its dsum QMD); and every F7 QMD with its kind
    let mut pairs: Vec<(u64, u64)> = Vec::new();
    let mut known: Vec<(u64, FlashKind)> = Vec::new();
    for (i, (&q, &k)) in send.iter().zip(kinds).enumerate() {
        match k {
            FlashKind::Dsum => {
                if kinds.get(i + 1) != Some(&FlashKind::Kv) {
                    return Err(bad("pas-flash: un attn_dsum fara kv-ul lui"));
                }
                pairs.push((send[i + 1], q));
            }
            FlashKind::Fwd | FlashKind::Kv | FlashKind::Dq => known.push((q, k)),
            FlashKind::Same => {}
        }
    }
    if pairs.is_empty() {
        return Err(bad("pas-flash: rezultatul flash fara attn_dsum"));
    }
    for &(kvq, dq) in &pairs {
        if chain.iter().filter(|&&q| q == kvq).count() != 1 {
            return Err(bad("pas-flash: un kv lipsa sau dublat in lant"));
        }
        if chain.contains(&dq) {
            return Err(bad("pas-flash: un attn_dsum deja in lant"));
        }
    }
    let mut out = Vec::with_capacity(chain.len() + pairs.len());
    let mut out_k = Vec::with_capacity(chain.len() + pairs.len());
    for &q in chain {
        if let Some(&(_, d)) = pairs.iter().find(|(kvq, _)| *kvq == q) {
            out.push(d);
            out_k.push(FlashKind::Dsum);
        }
        out.push(q);
        out_k.push(
            known
                .iter()
                .find(|(a, _)| *a == q)
                .map_or(FlashKind::Same, |(_, k)| *k),
        );
    }
    Ok((out, out_k))
}
