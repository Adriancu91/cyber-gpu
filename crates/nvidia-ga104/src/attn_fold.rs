//! C-210 R-8 "the folded triangle", COADA nr. 39 (`docs/C-210_R8_TRIUNGHI.md`; predictions R8T-1…R8T-8 pushed before
//! this code, `0424037`; session 511): the three attention programs of the default chain with **P folded** on 64 × 64
//! tiles ([`gpu_compute::p_fold`]: row tile `rt` beside row tile `nt − 1 − rt`, 256 × 576 per head at #513 instead of
//! 512 × 512):
//!
//! - [`ATTN_FWD_TC_PM_FOLD`] = `attn_fwd_tc.comp -DPMAX -DFOLD` (writes P folded; att and the partial maxima as today);
//! - [`ATTN_BACK_TILE_TC16_V4_PM_FOLD`] = `attn_back_tile_tc16_v4.comp -DPMAX -DFOLD` (reads P folded in pass 2);
//! - [`ATTN_BACK_TILE0_TC_V5_FOLD`] = `attn_back_tile0_tc_v4.comp -DV5 -DFOLD` (reads P folded; dP / dS as today).
//!
//! The same arguments as today's programs (the same cbuf: `p` is now the address of the folded zone), the same grid,
//! block and shared memory; only the address of P changes. dS stays [B, H, T, T]. Only T a positive multiple of 64.
//! The three listings have today's products, loads, stores and barriers (T523a). **Registers:** the forward program
//! needs 128 (today 120): its QMD must say [`FWD_REGISTERS`] — still 2 blocks per SM (2 × 256 × 128 = 65 536). The two
//! backward programs need no more than today's, so today's QMDs are valid for them.
//!
//! Off unless the OS asks for it (nothing in the library uses these programs by itself). Tested **only in SIMULARE**
//! (T523, `gpu-sim`). Nothing here has run on the board.

use crate::attn_back::Args as BArgs;
use crate::attn_fwd::Args as FArgs;
use alloc::vec::Vec;

/// `tools/nak/out2/attn_fwd_tc_pm_fold.sm86.sass` (Mesa NAK 26.3.1, SM 8.6).
pub const ATTN_FWD_TC_PM_FOLD: &[u8] =
    include_bytes!("../../../tools/nak/out2/attn_fwd_tc_pm_fold.sm86.sass");
/// SHA-256 of [`ATTN_FWD_TC_PM_FOLD`] (`sh tools/nak/build2.sh attn_fwd_tc_pm_fold`; checked by a test).
pub const ATTN_FWD_TC_PM_FOLD_SHA256: &str =
    "62ba1a4c029a0b3efd8d05773fdb11b57e059e95cba1022cfe3b771387c46f53";
/// Registers per thread of [`ATTN_FWD_TC_PM_FOLD`] (NAK dump): 128, eight more than `attn_fwd_tc_pm`.
pub const FWD_REGISTERS: u32 = 128;

/// `tools/nak/out2/attn_back_tile_tc16_v4_pm_fold.sm86.sass` (Mesa NAK 26.3.1, SM 8.6).
pub const ATTN_BACK_TILE_TC16_V4_PM_FOLD: &[u8] =
    include_bytes!("../../../tools/nak/out2/attn_back_tile_tc16_v4_pm_fold.sm86.sass");
/// SHA-256 of [`ATTN_BACK_TILE_TC16_V4_PM_FOLD`] (`sh tools/nak/build2.sh attn_back_tile_tc16_v4_pm_fold`).
pub const ATTN_BACK_TILE_TC16_V4_PM_FOLD_SHA256: &str =
    "b1bdb1426aaa05f82bf6ebaa80536ac28215eb939c0fc737ad02aca624e78f42";
/// Registers per thread of [`ATTN_BACK_TILE_TC16_V4_PM_FOLD`]: 64 (today's `_v4_pm`: 72).
pub const BACK16_REGISTERS: u32 = 64;

/// `tools/nak/out2/attn_back_tile0_tc_v5_fold.sm86.sass` (Mesa NAK 26.3.1, SM 8.6).
pub const ATTN_BACK_TILE0_TC_V5_FOLD: &[u8] =
    include_bytes!("../../../tools/nak/out2/attn_back_tile0_tc_v5_fold.sm86.sass");
/// SHA-256 of [`ATTN_BACK_TILE0_TC_V5_FOLD`] (`sh tools/nak/build2.sh attn_back_tile0_tc_v5_fold`).
pub const ATTN_BACK_TILE0_TC_V5_FOLD_SHA256: &str =
    "4f5eb6b83682b2f3ade60ee75571278a5c6fe9a2bce6b2810d70e0c67e3b9977";
/// Registers per thread of [`ATTN_BACK_TILE0_TC_V5_FOLD`]: 56 (= v5's).
pub const BACK0_REGISTERS: u32 = 56;

/// Bytes of the folded P zone of a launch (B = `batch`, H, T): `None` unless T is a positive multiple of 64.
pub fn zone_bytes(batch: u32, heads: u32, t: u32) -> Option<u64> {
    gpu_compute::p_fold::zone_bytes(batch as usize, heads as usize, t as usize)
}

/// Bytes the folding frees per launch: today's [B, H, T, T] f32 minus [`zone_bytes`] (31.5 MiB at #513 lot 6).
pub fn bytes_freed(batch: u32, heads: u32, t: u32) -> Option<u64> {
    let full = gpu_compute::p_fold::full_bytes(batch as usize, heads as usize, t as usize);
    Some(full - zone_bytes(batch, heads, t)?)
}

/// `[x, x + len)` and `[y, y + n)` overlap?
fn over(x: u64, len: u64, y: u64, n: u64) -> bool {
    len != 0 && n != 0 && x < y.saturating_add(n) && y < x.saturating_add(len)
}

/// The folded zone of `p` overlaps none of `others` (`(address, bytes)`).
fn zone_alone(p: u64, zone: u64, others: &[(u64, u64)]) -> bool {
    others.iter().all(|&(a, n)| !over(p, zone, a, n))
}

/// May `attn_fwd_tc_pm_fold` run this launch with its partials at `pm`? `attn_fwd_tc`'s shape rule
/// ([`crate::attn_fwd_tc::fits`]: d = 64, T a multiple of 64, 16-byte addresses), `pm` a non-zero multiple of 16, and
/// the folded zone at `p`, qkv, att and the partials pairwise apart.
pub fn fits_fwd(a: &FArgs, pm: u64) -> bool {
    let Some(zone) = zone_bytes(a.batch, a.heads, a.t) else {
        return false;
    };
    if !crate::attn_fwd_tc::fits(a) || pm == 0 || !pm.is_multiple_of(16) {
        return false;
    }
    let m = u64::from(a.batch) * u64::from(a.t);
    let c = u64::from(a.c);
    let pmb = 4 * crate::attn_fwd_tc::pm_floats(a);
    let qkv = (a.qkv, 4 * m * 3 * c);
    let att = (a.att, 4 * m * c);
    zone_alone(a.p, zone, &[qkv, att, (pm, pmb)])
        && !over(pm, pmb, qkv.0, qkv.1)
        && !over(pm, pmb, att.0, att.1)
}

/// Constant buffer 0 of `attn_fwd_tc_pm_fold`: today's `attn_fwd_tc_pm` layout ([`crate::attn_fwd_tc::cbuf`] + `pm`
/// at 0x730 + `pm_rows` at 0x738), with `p` = the folded zone. `None` unless [`fits_fwd`].
pub fn cbuf_fwd(a: &FArgs, pm: u64) -> Option<[u8; crate::attn_fwd_tc::CBUF_BYTES]> {
    if !fits_fwd(a, pm) {
        return None;
    }
    use crate::attn_fwd_tc::{PM_AT, PM_ROWS_AT};
    let rows = a.batch.checked_mul(a.t)?;
    let mut cb = crate::attn_fwd_tc::cbuf(a)?;
    cb[PM_AT..PM_AT + 8].copy_from_slice(&pm.to_le_bytes());
    cb[PM_ROWS_AT..PM_ROWS_AT + 4].copy_from_slice(&rows.to_le_bytes());
    Some(cb)
}

/// The buffers a backward launch has besides P: qkv, dout, dS, dqkv (bytes).
fn back_others(a: &BArgs) -> [(u64, u64); 4] {
    let m = u64::from(a.batch) * u64::from(a.t);
    let c = u64::from(a.c);
    let t = u64::from(a.t);
    [
        (a.qkv, 4 * m * 3 * c),
        (a.dout, 4 * m * c),
        (a.ds, 4 * u64::from(a.batch) * u64::from(a.heads) * t * t),
        (a.dqkv, 4 * m * 3 * c),
    ]
}

/// May `attn_back_tile_tc16_v4_pm_fold` run this launch with its partials at `pm`? Mode 1, `_v4`'s alignment rule
/// ([`crate::attn_back_tile_tc16_v4::fits`]), d = 64, T a positive multiple of 64, `pm` a non-zero multiple of 16, and
/// the folded zone apart from qkv, dout, dS, dqkv and the partials (the partials apart from all of them too).
pub fn fits_back16(a: &BArgs, pm: u64) -> bool {
    let Some(zone) = zone_bytes(a.batch, a.heads, a.t) else {
        return false;
    };
    if !crate::attn_back_tile_tc16_v4::fits(a)
        || a.mode != crate::attn_back::Mode::Columns
        || a.heads == 0
        || a.c != 64 * a.heads
        || pm == 0
        || !pm.is_multiple_of(16)
    {
        return false;
    }
    let pmb = 4 * crate::attn_back_tile_tc16_v4::pm_floats(a);
    let others = back_others(a);
    zone_alone(a.p, zone, &others)
        && !over(a.p, zone, pm, pmb)
        && others.iter().all(|&(x, n)| !over(pm, pmb, x, n))
}

/// Constant buffer 0 of `attn_back_tile_tc16_v4_pm_fold`: today's `_v4_pm` layout, `p` = the folded zone. `None`
/// unless [`fits_back16`].
pub fn cbuf_back16(a: &BArgs, pm: u64) -> Option<[u8; crate::attn_back_tile_tc16_v4::CBUF_BYTES]> {
    if !fits_back16(a, pm) {
        return None;
    }
    use crate::attn_back_tile_tc16_v4::{PM_AT, PM_ROWS_AT};
    let rows = a.batch.checked_mul(a.t)?;
    let mut cb = crate::attn_back_tile_tc16_v4::cbuf(a)?;
    cb[PM_AT..PM_AT + 8].copy_from_slice(&pm.to_le_bytes());
    cb[PM_ROWS_AT..PM_ROWS_AT + 4].copy_from_slice(&rows.to_le_bytes());
    Some(cb)
}

/// May `attn_back_tile0_tc_v5_fold` run this launch? v5's rule ([`crate::attn_back_tile0_tc_v5::fits`]), mode 0,
/// T a positive multiple of 64, and the folded zone apart from qkv, dout, dS, dqkv.
pub fn fits_back0(a: &BArgs) -> bool {
    let Some(zone) = zone_bytes(a.batch, a.heads, a.t) else {
        return false;
    };
    crate::attn_back_tile0_tc_v5::fits(a)
        && a.mode == crate::attn_back::Mode::Rows
        && zone_alone(a.p, zone, &back_others(a))
}

/// Constant buffer 0 of `attn_back_tile0_tc_v5_fold`: v5's, `p` = the folded zone. `None` unless [`fits_back0`].
pub fn cbuf_back0(a: &BArgs) -> Option<[u8; crate::attn_back_tile0_tc_v5::CBUF_BYTES]> {
    if !fits_back0(a) {
        return None;
    }
    crate::attn_back_tile0_tc_v5::cbuf(a)
}

// ---- R-8 step 1b (session 512, `docs/C-210_R8_TRIUNGHI.md` §5): the night chain's programs (`--pas-q8-pmax`, not
// `-pmax2`): the same sources with `-DFOLD` and without `-DPMAX`. The two `_pm_fold` programs above stay (off, for
// `-pmax2` only).

/// `tools/nak/out2/attn_fwd_tc_fold.sm86.sass` (`attn_fwd_tc.comp -DFOLD`; Mesa NAK 26.3.1, SM 8.6): `attn_fwd_tc` with
/// P written folded; att as today.
pub const ATTN_FWD_TC_FOLD: &[u8] =
    include_bytes!("../../../tools/nak/out2/attn_fwd_tc_fold.sm86.sass");
/// SHA-256 of [`ATTN_FWD_TC_FOLD`] (`sh tools/nak/build2.sh attn_fwd_tc_fold`; checked by a test).
pub const ATTN_FWD_TC_FOLD_SHA256: &str =
    "b12b875ddfee8c717ffad20ca1d7aba18011182f4d81aef079a68d4fc4d42b13";
/// Registers per thread of [`ATTN_FWD_TC_FOLD`] (NAK dump; `attn_fwd_tc`: 120).
pub const FWD_PLAIN_REGISTERS: u32 = 128;

/// `tools/nak/out2/attn_back_tile_tc16_v4_fold.sm86.sass` (`attn_back_tile_tc16_v4.comp -DFOLD`): `_v4` reading P
/// folded in pass 2; dS as today.
pub const ATTN_BACK_TILE_TC16_V4_FOLD: &[u8] =
    include_bytes!("../../../tools/nak/out2/attn_back_tile_tc16_v4_fold.sm86.sass");
/// SHA-256 of [`ATTN_BACK_TILE_TC16_V4_FOLD`] (`sh tools/nak/build2.sh attn_back_tile_tc16_v4_fold`).
pub const ATTN_BACK_TILE_TC16_V4_FOLD_SHA256: &str =
    "924589fc8da4fef8a4a28734181ed0ff83e2b07d8e3a75153fe61db545a35082";
/// Registers per thread of [`ATTN_BACK_TILE_TC16_V4_FOLD`] (NAK dump; `_v4`: 72).
pub const BACK16_PLAIN_REGISTERS: u32 = 64;

/// May `attn_fwd_tc_fold` run this launch? `attn_fwd_tc`'s shape rule ([`crate::attn_fwd_tc::fits`]), T a positive
/// multiple of 64, and the folded zone at `p` apart from qkv and att.
pub fn fits_fwd_plain(a: &FArgs) -> bool {
    let Some(zone) = zone_bytes(a.batch, a.heads, a.t) else {
        return false;
    };
    let m = u64::from(a.batch) * u64::from(a.t);
    let c = u64::from(a.c);
    crate::attn_fwd_tc::fits(a)
        && zone_alone(a.p, zone, &[(a.qkv, 4 * m * 3 * c), (a.att, 4 * m * c)])
}

/// Constant buffer 0 of `attn_fwd_tc_fold`: today's `attn_fwd_tc` cbuf, `p` = the folded zone. `None` unless
/// [`fits_fwd_plain`].
pub fn cbuf_fwd_plain(a: &FArgs) -> Option<[u8; crate::attn_fwd_tc::CBUF_BYTES]> {
    if !fits_fwd_plain(a) {
        return None;
    }
    crate::attn_fwd_tc::cbuf(a)
}

/// May `attn_back_tile_tc16_v4_fold` run this launch? Mode 1, `_v4`'s rule ([`crate::attn_back_tile_tc16_v4::fits`]),
/// d = 64, T a positive multiple of 64, and the folded zone apart from qkv, dout, dS, dqkv.
pub fn fits_back16_plain(a: &BArgs) -> bool {
    let Some(zone) = zone_bytes(a.batch, a.heads, a.t) else {
        return false;
    };
    crate::attn_back_tile_tc16_v4::fits(a)
        && a.mode == crate::attn_back::Mode::Columns
        && a.heads != 0
        && a.c == 64 * a.heads
        && zone_alone(a.p, zone, &back_others(a))
}

/// Constant buffer 0 of `attn_back_tile_tc16_v4_fold`: today's `_v4` cbuf, `p` = the folded zone. `None` unless
/// [`fits_back16_plain`].
pub fn cbuf_back16_plain(a: &BArgs) -> Option<[u8; crate::attn_back_tile_tc16_v4::CBUF_BYTES]> {
    if !fits_back16_plain(a) {
        return None;
    }
    crate::attn_back_tile_tc16_v4::cbuf(a)
}

// ------------------------------------------------------------------ step 2 (session 513): the night's list

/// C-210 R-8 step 2 (`docs/C-210_R8_TRIUNGHI.md` §6): three program addresses — the attention programs of the night's
/// chain as the OS loaded them today (`fwd` = `attn_fwd_tc`, `back0` = `attn_back_tile0_tc_v5` at the packer's
/// `Attn0Programs::v4` slot, `back16` = `attn_back_tile_tc16_v4`), or the three folded ones
/// ([`ATTN_FWD_TC_FOLD`], [`ATTN_BACK_TILE0_TC_V5_FOLD`], [`ATTN_BACK_TILE_TC16_V4_FOLD`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FoldPrograms {
    pub fwd: u64,
    pub back0: u64,
    pub back16: u64,
}

impl FoldPrograms {
    fn all(&self) -> [u64; 3] {
        [self.fwd, self.back0, self.back16]
    }
}

/// What [`finish_folded`] rewrote.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FoldReport {
    /// QMDs moved to `attn_fwd_tc_fold` (registers set to [`FWD_PLAIN_REGISTERS`]).
    pub fwd: usize,
    /// QMDs moved to `attn_back_tile0_tc_v5_fold`.
    pub back0: usize,
    /// QMDs moved to `attn_back_tile_tc16_v4_fold`.
    pub back16: usize,
    /// QMDs whose constant buffer was scanned for a P address.
    pub scanned: usize,
}

fn bad(why: &'static str) -> gpu_core::error::GpuError {
    gpu_core::error::GpuError::InvalidArgument(why)
}

fn le64(b: &[u8], o: usize) -> u64 {
    b.get(o..o + 8)
        .and_then(|x| x.try_into().ok())
        .map_or(0, u64::from_le_bytes)
}

fn le32(b: &[u8], o: usize) -> u32 {
    b.get(o..o + 4)
        .and_then(|x| x.try_into().ok())
        .map_or(0, u32::from_le_bytes)
}

fn qmd_words(zone: &[u8], off: usize) -> [u32; nvidia_rm570::QMD_SIZE / 4] {
    let mut w = [0u32; nvidia_rm570::QMD_SIZE / 4];
    for (i, x) in w.iter_mut().enumerate() {
        *x = le32(zone, off + 4 * i);
    }
    w
}

/// The offset of the first 8-byte little-endian word of `b`, read on every 4-byte step (offsets 0, 4, 8, … while 8 bytes
/// are left), for which `inside` holds; each 4-byte word is read once.
fn first_inside(b: &[u8], inside: &impl Fn(u64) -> bool) -> Option<usize> {
    let mut words = b.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c));
    let mut prev = words.next()?;
    for (j, w) in words.enumerate() {
        if inside(u64::from(prev) | u64::from(w) << 32) {
            return Some(4 * j);
        }
        prev = w;
    }
    None
}

/// The arguments of an `attn_fwd`-shaped F32 launch (its 0x100-byte cbuf; the batch = grid z).
fn f_args(x: &crate::train_step::Launch) -> FArgs {
    let cb = &x.cbuf;
    FArgs {
        qkv: le64(cb, 0x28),
        p: le64(cb, 0x30),
        att: le64(cb, 0x38),
        batch: x.grid[2],
        t: le32(cb, 0x40),
        c: le32(cb, 0x44),
        heads: le32(cb, 0x48),
        scale: f32::from_bits(le32(cb, 0x50)),
    }
}

/// The arguments of an `attn_back`-shaped F32 launch.
fn b_args(x: &crate::train_step::Launch) -> BArgs {
    let cb = &x.cbuf;
    BArgs {
        qkv: le64(cb, 0x28),
        p: le64(cb, 0x30),
        dout: le64(cb, 0x38),
        ds: le64(cb, 0x40),
        dqkv: le64(cb, 0x48),
        batch: x.grid[2],
        t: le32(cb, 0x50),
        c: le32(cb, 0x54),
        heads: le32(cb, 0x58),
        scale: f32::from_bits(le32(cb, 0x64)),
        mode: if le32(cb, 0x60) == 1 {
            crate::attn_back::Mode::Columns
        } else {
            crate::attn_back::Mode::Rows
        },
    }
}

/// C-210 R-8 step 2 (`docs/C-210_R8_TRIUNGHI.md` §6; predictions R8T-15…R8T-20 pushed before this code): puts the
/// three folded programs in the night's finished list of a [`crate::train_step::Plan::with_folded_p`] plan. `zone` at
/// `zone_va` is the control zone after the packer **and every later rewrite** (v10, the f16 head, `-wqa`, `-cst`,
/// `-pmax`, …); `qmds` = the QMDs in the list's shape (`n_in` before the list's, then one per launch of `list`, in
/// order — the list the packer was given, after the head's rewrites, as [`crate::flash_step::finish_flash`] takes it);
/// `send` = the QMDs the OS will send (after the 8-bit rewrites; scanned with `qmds`); `tables` = `(va, bytes)` of
/// every table the list points into.
///
/// In every attention slot it changes, in place, **only the program address** (`today` → `fold`) and, for the
/// forward program, the register count (120 → [`FWD_PLAIN_REGISTERS`]); the two backward QMDs keep their registers
/// (≥ the folded programs'). Before changing anything it checks that each slot is today's: the program at `today`,
/// the constant buffer exactly the folded program's ([`cbuf_fwd_plain`], [`cbuf_back0`], [`cbuf_back16_plain`]: the
/// same bytes as today's, `p` = the layer's folded zone), its layer's `p` / `qkv` / `att` and the plan's dS. Then it
/// scans every constant buffer of `qmds` and every table: no other word may point into a folded P zone.
///
/// Refused, with `zone` unchanged: a plan without `with_folded_p`, an address 0 / not 256-aligned / shared between
/// the two sets, lists of other lengths, an attention launch left on an F32 program, an attention slot on another
/// program (e.g. `attn_back_tile_tc16` without `_v4`, or `attn_back_tile0_tc` instead of v5), a slot whose constant
/// buffer is not the folded program's, not one launch of each per layer, a QMD or a constant buffer outside the zone,
/// any other word inside a folded zone. SIMULARE / CALCUL only (T525); nothing here has run on the board.
#[allow(clippy::too_many_arguments)]
pub fn finish_folded(
    zone: &mut [u8],
    zone_va: u64,
    list: &[crate::train_step::MixedLaunch],
    qmds: &[u64],
    n_in: usize,
    send: &[u64],
    tables: &[(u64, &[u8])],
    plan: &crate::train_step::Plan,
    today: FoldPrograms,
    fold: FoldPrograms,
) -> gpu_core::error::GpuResult<FoldReport> {
    use crate::train_step::{MixedLaunch, Prog};
    use nvidia_rm570::regs::qmd_v03_00 as q;
    if !plan.folded_p() {
        return Err(bad("R-8: planul nu e with_folded_p"));
    }
    let both = [today.all(), fold.all()].concat();
    if both.iter().any(|&v| v == 0 || !v.is_multiple_of(256))
        || today.all().iter().any(|v| fold.all().contains(v))
    {
        return Err(bad(
            "R-8: un program lipsa, nealiniat sau acelasi azi si impaturit",
        ));
    }
    if qmds.len() < n_in + list.len() || !zone_va.is_multiple_of(256) {
        return Err(bad("R-8: listele de alta lungime"));
    }
    let qn = nvidia_rm570::QMD_SIZE;
    let at_zone = |va: u64, len: usize| -> gpu_core::error::GpuResult<usize> {
        va.checked_sub(zone_va)
            .and_then(|o| usize::try_from(o).ok())
            .filter(|o| o.checked_add(len).is_some_and(|e| e <= zone.len()))
            .ok_or(bad("R-8: un QMD sau un cbuf in afara zonei"))
    };
    let cbuf_of = |w: &[u32; nvidia_rm570::QMD_SIZE / 4]| -> (u64, usize) {
        let va = u64::from(q::NVC6C0_QMDV03_00_CONSTANT_BUFFER_ADDR_LOWER(0).get(w))
            | u64::from(q::NVC6C0_QMDV03_00_CONSTANT_BUFFER_ADDR_UPPER(0).get(w)) << 32;
        let size = (q::NVC6C0_QMDV03_00_CONSTANT_BUFFER_SIZE_SHIFTED4(0).get(w) as usize) << 4;
        (va, size)
    };
    let prog_of = |w: &[u32; nvidia_rm570::QMD_SIZE / 4]| -> u64 {
        u64::from(q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER.get(w))
            | u64::from(q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_UPPER.get(w)) << 32
    };
    let (b, h, t) = (plan.batch as u32, plan.arch.heads as u32, plan.len as u32);
    let zbytes = zone_bytes(b, h, t).ok_or(bad("R-8: forma atentiei"))?;
    // C-210 COADA nr. 44 (FS-1…FS-3): the same test as `zones.iter().any(|&p| x >= p && x < p + zbytes)`, faster: the
    // zones sorted, a range check first, then a binary search (all zones have the same length, so the zone with the
    // largest start <= x is the only one that can hold x).
    let mut zones: Vec<u64> = plan.layers.iter().map(|l| l.p).collect();
    zones.sort_unstable();
    let (lo, hi) = match (zones.first(), zones.last()) {
        (Some(&a), Some(&z)) => (a, z.saturating_add(zbytes)),
        _ => (1, 0),
    };
    let inside = |x: u64| {
        if x < lo || x >= hi {
            return false;
        }
        let i = zones.partition_point(|&p| p <= x);
        i > 0 && x - zones[i - 1] < zbytes
    };
    // (QMD offset, new words) and the QMD indices already checked
    let mut new_qmds: Vec<(usize, [u32; nvidia_rm570::QMD_SIZE / 4])> = Vec::new();
    let mut done: Vec<usize> = Vec::new();
    let mut per_layer = alloc::vec![[0usize; 3]; plan.layers.len()];
    let mut rep = FoldReport::default();
    for (k, l) in list.iter().enumerate() {
        let (x, kind) = match l {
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
                return Err(bad(
                    "R-8: o atentie a ramas pe programele F32 (nu citesc P impaturit)",
                ));
            }
            MixedLaunch::AttnFwdTc(x) => (x, 0usize),
            MixedLaunch::Attn0Tc(x) => (x, 1),
            MixedLaunch::AttnTc(x) => (x, 2),
            _ => continue,
        };
        let li = x
            .layer
            .map(usize::from)
            .filter(|&i| i < plan.layers.len())
            .ok_or(bad("R-8: lansarea atentiei fara strat"))?;
        let ly = plan.layers[li];
        let want: Vec<u8> = match kind {
            0 => {
                let a = f_args(x);
                if a.p != ly.p || a.qkv != ly.qkv || a.att != ly.att {
                    return Err(bad("R-8: atentia inainte nu e pe zonele stratului"));
                }
                cbuf_fwd_plain(&a)
                    .ok_or(bad("R-8: attn_fwd_tc_fold refuza lansarea"))?
                    .to_vec()
            }
            _ => {
                let a = b_args(x);
                let mode = if kind == 1 {
                    crate::attn_back::Mode::Rows
                } else {
                    crate::attn_back::Mode::Columns
                };
                if a.mode != mode || a.p != ly.p || a.qkv != ly.qkv || a.ds != plan.ds {
                    return Err(bad(
                        "R-8: atentia inapoi nu e pe zonele stratului / dS-ul planului",
                    ));
                }
                if kind == 1 {
                    cbuf_back0(&a)
                        .ok_or(bad("R-8: attn_back_tile0_tc_v5_fold refuza lansarea"))?
                        .to_vec()
                } else {
                    cbuf_back16_plain(&a)
                        .ok_or(bad("R-8: attn_back_tile_tc16_v4_fold refuza lansarea"))?
                        .to_vec()
                }
            }
        };
        let qo = at_zone(qmds[n_in + k], qn)?;
        let mut w = qmd_words(zone, qo);
        let (from, to) = match kind {
            0 => (today.fwd, fold.fwd),
            1 => (today.back0, fold.back0),
            _ => (today.back16, fold.back16),
        };
        if prog_of(&w) != from {
            return Err(bad(
                "R-8: un QMD al atentiei are alt program decat cel de azi (attn_fwd_tc / tile0_tc_v5 / tc16_v4)",
            ));
        }
        let (cva, size) = cbuf_of(&w);
        let co = at_zone(cva, size)?;
        if size != want.len() || zone[co..co + size] != want[..] {
            return Err(bad("R-8: cbuf-ul atentiei nu e al programului impaturit"));
        }
        q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER
            .set(&mut w, to as u32)
            .map_err(bad)?;
        q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_UPPER
            .set(&mut w, (to >> 32) as u32)
            .map_err(bad)?;
        let need = [FWD_PLAIN_REGISTERS, BACK0_REGISTERS, BACK16_PLAIN_REGISTERS][kind];
        if q::NVC6C0_QMDV03_00_REGISTER_COUNT_V.get(&w) < need {
            q::NVC6C0_QMDV03_00_REGISTER_COUNT_V
                .set(&mut w, need)
                .map_err(bad)?;
        }
        new_qmds.push((qo, w));
        done.push(n_in + k);
        per_layer[li][kind] += 1;
        match kind {
            0 => rep.fwd += 1,
            1 => rep.back0 += 1,
            _ => rep.back16 += 1,
        }
    }
    if per_layer.iter().any(|c| *c != [1, 1, 1]) {
        return Err(bad(
            "R-8: lista nu are atentia intreaga (cate una din fiecare pe strat)",
        ));
    }
    // every rewritten QMD is sent
    if done.iter().any(|&k| !send.contains(&qmds[k])) {
        return Err(bad("R-8: un QMD al atentiei nu e in lista trimisa"));
    }
    // nothing else may name a folded zone
    let ours_va: Vec<u64> = done.iter().map(|&k| qmds[k]).collect();
    let mut all: Vec<u64> = qmds.iter().chain(send).copied().collect();
    all.sort_unstable();
    all.dedup();
    for &qva in &all {
        let qo = at_zone(qva, qn)?;
        let w = qmd_words(zone, qo);
        let (cva, size) = cbuf_of(&w);
        let co = at_zone(cva, size)?;
        let ours = ours_va.contains(&qva);
        // every 8-byte word starting on a 4-byte step, as before; the folded programs' own `p` (at 0x700 + 8, as
        // today's) is allowed
        if let Some(i) = first_inside(&zone[co..co + size], &inside)
            && (!(ours && i == 0x708)
                || first_inside(&zone[co + 0x70c..co + size], &inside).is_some())
        {
            return Err(bad("R-8: o alta lansare numeste o zona P impaturita"));
        }
        rep.scanned += 1;
    }
    for &(_, tb) in tables {
        if first_inside(tb, &inside).is_some() {
            return Err(bad("R-8: un tabel numeste o zona P impaturita"));
        }
    }
    for (qo, w) in new_qmds {
        for (i, x) in w.iter().enumerate() {
            zone[qo + 4 * i..qo + 4 * i + 4].copy_from_slice(&x.to_le_bytes());
        }
    }
    Ok(rep)
}

// Still 2 blocks per SM for the forward program (registers), 3 for tc16 and as today for tile0.
const _: () = assert!(crate::attn_fwd_tc::BLOCKS_PER_SM * 256 * FWD_REGISTERS <= 65_536);
const _: () = assert!(BACK16_REGISTERS <= crate::attn_back_tile_tc16_v4::PM_REGISTERS);
const _: () = assert!(BACK0_REGISTERS <= crate::attn_back_tile0_tc_v5::REGISTERS);
const _: () = assert!(crate::attn_fwd_tc::BLOCKS_PER_SM * 256 * FWD_PLAIN_REGISTERS <= 65_536);
const _: () = assert!(BACK16_PLAIN_REGISTERS <= crate::attn_back_tile_tc16_v4::REGISTERS);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attn_back::Mode;
    use crate::sha256::digest as sha256;

    fn hex(b: &[u8]) -> alloc::string::String {
        use core::fmt::Write;
        let mut s = alloc::string::String::new();
        for x in b {
            let _ = write!(s, "{x:02x}");
        }
        s
    }

    #[test]
    fn bytes_match_the_written_checksums() {
        for (code, sum) in [
            (ATTN_FWD_TC_PM_FOLD, ATTN_FWD_TC_PM_FOLD_SHA256),
            (
                ATTN_BACK_TILE_TC16_V4_PM_FOLD,
                ATTN_BACK_TILE_TC16_V4_PM_FOLD_SHA256,
            ),
            (
                ATTN_BACK_TILE0_TC_V5_FOLD,
                ATTN_BACK_TILE0_TC_V5_FOLD_SHA256,
            ),
        ] {
            assert_eq!(hex(&sha256(code)), sum);
            assert_eq!(code.len() % 16, 0);
        }
        assert_ne!(ATTN_FWD_TC_PM_FOLD, crate::attn_fwd_tc::ATTN_FWD_TC_PM);
        // step 1b: the night chain's two
        for (code, sum) in [
            (ATTN_FWD_TC_FOLD, ATTN_FWD_TC_FOLD_SHA256),
            (
                ATTN_BACK_TILE_TC16_V4_FOLD,
                ATTN_BACK_TILE_TC16_V4_FOLD_SHA256,
            ),
        ] {
            assert_eq!(hex(&sha256(code)), sum);
            assert_eq!(code.len() % 16, 0);
        }
        assert_ne!(ATTN_FWD_TC_FOLD, crate::attn_fwd_tc::ATTN_FWD_TC);
        assert_ne!(
            ATTN_BACK_TILE_TC16_V4_FOLD,
            crate::attn_back_tile_tc16_v4::ATTN_BACK_TILE_TC16_V4
        );
    }

    fn b513(mode: Mode) -> BArgs {
        BArgs {
            qkv: 0x1000_0000,
            p: 0x2000_0000,
            dout: 0x3000_0000,
            ds: 0x4000_0000,
            dqkv: 0x5000_0000,
            batch: 6,
            t: 512,
            c: 768,
            heads: 12,
            scale: BArgs::scale_for(64),
            mode,
        }
    }

    fn f513() -> FArgs {
        FArgs {
            qkv: 0x1000_0000,
            p: 0x2000_0000,
            att: 0x5000_0000,
            batch: 6,
            t: 512,
            c: 768,
            heads: 12,
            scale: BArgs::scale_for(64),
        }
    }

    /// The cbufs are today's (the same bytes) whenever both rules agree; the folded rule lets dS / pm start right
    /// after the folded zone (where today's rule, with the whole [B, H, T, T], refuses).
    #[test]
    fn cbufs_are_todays_and_the_zone_is_smaller() {
        let pm = 0x6000_0000;
        assert_eq!(
            cbuf_fwd(&f513(), pm),
            crate::attn_fwd_tc::cbuf_pm(&f513(), pm)
        );
        let a1 = b513(Mode::Columns);
        assert_eq!(
            cbuf_back16(&a1, pm),
            crate::attn_back_tile_tc16_v4::cbuf_pm(&a1, pm)
        );
        let a0 = b513(Mode::Rows);
        assert_eq!(cbuf_back0(&a0), crate::attn_back_tile0_tc_v5::cbuf(&a0));
        let zone = zone_bytes(6, 12, 512).unwrap();
        assert_eq!(zone, 6 * 12 * 256 * 576 * 4);
        assert_eq!(bytes_freed(6, 12, 512), Some(31 * (1 << 20) + (1 << 19)));
        // pm right after the folded zone: the folded rule takes it, today's does not
        let mut f = f513();
        let after = f.p + zone;
        assert!(fits_fwd(&f, after));
        assert!(!crate::attn_fwd_tc::fits_pm(&f, after));
        // ... one float inside the zone: refused
        assert!(!fits_fwd(&f, after - 16));
        // T not a multiple of 64, mode, overlap with dS
        f.t = 500;
        assert!(!fits_fwd(&f, pm));
        assert!(!fits_back16(&b513(Mode::Rows), pm));
        assert!(!fits_back0(&b513(Mode::Columns)));
        let mut o = b513(Mode::Rows);
        o.ds = o.p + zone - 16;
        assert!(!fits_back0(&o));
        o.ds = o.p + zone;
        assert!(fits_back0(&o));
    }

    /// Step 1b: the plain cbufs are today's `attn_fwd_tc` / `_v4` ones; the folded rule takes dS right after the zone.
    #[test]
    fn plain_cbufs_are_todays() {
        assert_eq!(cbuf_fwd_plain(&f513()), crate::attn_fwd_tc::cbuf(&f513()));
        let a1 = b513(Mode::Columns);
        assert_eq!(
            cbuf_back16_plain(&a1),
            crate::attn_back_tile_tc16_v4::cbuf(&a1)
        );
        assert!(!fits_back16_plain(&b513(Mode::Rows)));
        let zone = zone_bytes(6, 12, 512).unwrap();
        let mut o = b513(Mode::Columns);
        o.ds = o.p + zone - 16;
        assert!(!fits_back16_plain(&o));
        o.ds = o.p + zone;
        assert!(fits_back16_plain(&o));
        let mut f = f513();
        f.att = f.p + zone - 16;
        assert!(!fits_fwd_plain(&f));
        f.att = f.p + zone;
        assert!(fits_fwd_plain(&f));
        f.t = 500;
        assert!(!fits_fwd_plain(&f));
    }
}
