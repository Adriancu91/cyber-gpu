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
