//! C-173 F, step F-b (`docs/C-173_ATENTIA_PROPRIE_PLAN.md` §13 and §15; plan and predictions F-1…F-7 pushed before any
//! code, `2ffebeb`; Adrian's "Da flash", hub `DECIZII.md` 7 Dec 2026 13:15; session 430): the causal attention
//! **forward, FlashAttention style** (`tools/nak/attn_fwd_fa.comp`, Mesa NAK 26.3.1, SM 8.6) — **one pass** over the key
//! tiles, the running row maximum, O rescaled when it grows, **P never stored**; at the end att and
//! **lse** = m·log2e + log2(L) (base 2, one f32 per row, [B, H, T]) for the backward pass (F-c).
//!
//! The same block (256), grid (pairs of row tiles, H, B), alignment rule and constant buffer as
//! [`crate::attn_fwd_tc`] (arguments at 0x700), with one change: **the second address is `lse`**, where `attn_fwd_tc`
//! takes p ([`Args::p`] carries the lse address). Shared memory: `attn_fwd_tc`'s 27 648 bytes + a 2 048-byte table of
//! row factors (the rescale of O is a component-wise product of the accumulators with an accumulator loaded from that
//! table, so the row of an accumulator element never has to be known).
//!
//! **Not the same bits as `attn_fwd_tc`** (that is what Adrian accepted): its CPU model is
//! `gpu_compute::attn_flash::fwd_tile` (the oracle F7 of step F-a with the program's quarter sums), compared with the
//! f64 attention in T441. Tested **only in SIMULARE** (T442). Nothing here has run on the board.

use crate::attn_fwd::Args;
use crate::qmd::{ComputeQmd, MAX_SHARED_BYTES, SharedMemory};

/// `tools/nak/out2/attn_fwd_fa.sm86.sass` (Mesa NAK 26.3.1, SM 8.6).
pub const ATTN_FWD_FA: &[u8] = include_bytes!("../../../tools/nak/out2/attn_fwd_fa.sm86.sass");
/// SHA-256 of [`ATTN_FWD_FA`] (`sh tools/nak/build2.sh attn_fwd_fa`; checked by a test).
pub const ATTN_FWD_FA_SHA256: &str =
    "5dffa5433c8c3d78478f84767ef7229ad646c041cf825f6405e909af2769616c";
/// Registers per thread (NAK dump `attn_fwd_fa.sm86.txt`).
pub const REGISTERS: u32 = 128;
/// `tools/nak/out2/attn_fwd_fa_pm.sm86.sass` — `-DPMAX`: [`ATTN_FWD_FA`] plus the partial maxima of att exactly as
/// `attn_fwd_tc_pm` (C-169 §81; `pm` at [`crate::attn_fwd_tc::PM_AT`], `pm_rows` at
/// [`crate::attn_fwd_tc::PM_ROWS_AT`]).
pub const ATTN_FWD_FA_PM: &[u8] =
    include_bytes!("../../../tools/nak/out2/attn_fwd_fa_pm.sm86.sass");
/// SHA-256 of [`ATTN_FWD_FA_PM`] (`sh tools/nak/build2.sh attn_fwd_fa_pm`; checked by a test).
pub const ATTN_FWD_FA_PM_SHA256: &str =
    "0a9edd50cbafb5e4b770190cf3fdcc6839941d8b18b3594f0ddc4ba6e39d20d6";
/// Registers per thread of [`ATTN_FWD_FA_PM`] (NAK dump).
pub const PM_REGISTERS: u32 = 128;
/// Threads per block: `attn_fwd_tc`'s 256.
pub const BLOCK: [u32; 3] = crate::attn_fwd_tc::BLOCK;
/// Shared memory: `attn_fwd_tc`'s three areas + the factor table (64 rows × 8 words): 29 696 bytes, one barrier.
pub const SHARED: SharedMemory = SharedMemory {
    bytes: 3 * 64 * 144 + 64 * 8 * 4,
    max_bytes: MAX_SHARED_BYTES,
    barriers: 1,
};
/// Shared memory of [`ATTN_FWD_FA_PM`]: [`SHARED`] (the column maxima reuse the Y area at the end of a row tile).
pub const PM_SHARED: SharedMemory = SHARED;
/// Size of constant buffer 0 (as `attn_fwd_tc`: arguments at 0x700).
pub const CBUF_BYTES: usize = crate::attn_fwd_tc::CBUF_BYTES;
/// Blocks per SM at the 64 KiB step, as `attn_fwd_tc` (checked below from [`SHARED`] and [`REGISTERS`]).
pub const BLOCKS_PER_SM: u32 = 2;

const _: () = assert!(2 * (SHARED.bytes + 1024) <= 64 * 1024);
const _: () = assert!(BLOCKS_PER_SM * BLOCK[0] * REGISTERS <= 65_536);
const _: () = assert!(BLOCKS_PER_SM * BLOCK[0] * PM_REGISTERS <= 65_536);

/// May `attn_fwd_fa` run this launch (with `a.p` = the lse address)? `attn_fwd_tc`'s rule
/// ([`crate::attn_fwd_tc::fits`]: d = 64, T a multiple of 64, the three addresses multiples of 16) and lse not
/// overlapping qkv or att.
pub fn fits(a: &Args) -> bool {
    if !crate::attn_fwd_tc::fits(a) {
        return false;
    }
    let m = u64::from(a.batch) * u64::from(a.t);
    let c = u64::from(a.c);
    let end = a.p.saturating_add(lse_bytes(a));
    let over = |x: u64, len: u64| a.p < x.saturating_add(len) && x < end;
    !(over(a.qkv, 4 * m * 3 * c) || over(a.att, 4 * m * c))
}

/// Bytes of lse: B·H·T floats.
pub fn lse_bytes(a: &Args) -> u64 {
    4 * u64::from(a.batch) * u64::from(a.heads) * u64::from(a.t)
}

/// Bytes of P `attn_fwd_tc` keeps per launch that `attn_fwd_fa` does not need (B·H·T²·4; 144 MiB per sequence of
/// #513 per layer… summed over the arena in T440b) minus lse.
pub fn freed_bytes(a: &Args) -> u64 {
    let t = u64::from(a.t);
    (4 * u64::from(a.batch) * u64::from(a.heads) * t * t).saturating_sub(lse_bytes(a))
}

/// Constant buffer 0: `attn_fwd_tc`'s layout with lse at 0x708. `None` unless [`fits`].
pub fn cbuf(a: &Args) -> Option<[u8; CBUF_BYTES]> {
    if !fits(a) {
        return None;
    }
    crate::attn_fwd_tc::cbuf(a)
}

/// The grid: `attn_fwd_tc`'s (pairs of row tiles, H, B).
pub fn grid(a: &Args) -> [u32; 3] {
    crate::attn_fwd_tc::grid(a)
}

/// May `attn_fwd_fa_pm` run with its partials at `pm`? [`fits`], `pm` a non-zero multiple of 16, the partials
/// overlapping none of qkv, lse, att.
pub fn fits_pm(a: &Args, pm: u64) -> bool {
    if !fits(a) || pm == 0 || !pm.is_multiple_of(16) {
        return false;
    }
    let m = u64::from(a.batch) * u64::from(a.t);
    let c = u64::from(a.c);
    let Some(end) = pm.checked_add(4 * crate::attn_fwd_tc::pm_floats(a)) else {
        return false;
    };
    let over = |x: u64, len: u64| pm < x.saturating_add(len) && x < end;
    !(over(a.qkv, 4 * m * 3 * c) || over(a.p, lse_bytes(a)) || over(a.att, 4 * m * c))
}

/// Constant buffer 0 of `attn_fwd_fa_pm`: [`cbuf`] plus `pm` and `pm_rows` = B·T where `attn_fwd_tc_pm` takes them.
/// `None` unless [`fits_pm`].
pub fn cbuf_pm(a: &Args, pm: u64) -> Option<[u8; CBUF_BYTES]> {
    use crate::attn_fwd_tc::{PM_AT, PM_ROWS_AT};
    if !fits_pm(a, pm) {
        return None;
    }
    let rows = a.batch.checked_mul(a.t)?;
    let mut cb = cbuf(a)?;
    cb[PM_AT..PM_AT + 8].copy_from_slice(&pm.to_le_bytes());
    cb[PM_ROWS_AT..PM_ROWS_AT + 4].copy_from_slice(&rows.to_le_bytes());
    Some(cb)
}

/// The QMD inputs of one launch (program, [`REGISTERS`], cbuf, [`grid`], [`BLOCK`]); encode it with [`SHARED`] at
/// the 64 KiB step. `None` unless [`fits`].
pub fn qmd(
    a: &Args,
    program_va: u64,
    cbuf0_va: u64,
    release: Option<(u64, u32)>,
) -> Option<ComputeQmd> {
    if !fits(a) {
        return None;
    }
    Some(ComputeQmd {
        program_va,
        registers: REGISTERS,
        cbuf0_va,
        cbuf0_size: CBUF_BYTES as u32,
        grid: grid(a),
        block: BLOCK,
        release,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sha256::digest as sha256;

    const DUMP: &str = include_str!("../../../tools/nak/out2/attn_fwd_fa.sm86.txt");
    const DUMP_PM: &str = include_str!("../../../tools/nak/out2/attn_fwd_fa_pm.sm86.txt");
    const DUMP_TC: &str = include_str!("../../../tools/nak/out2/attn_fwd_tc.sm86.txt");

    fn hex(b: &[u8]) -> alloc::string::String {
        use core::fmt::Write;
        let mut s = alloc::string::String::new();
        for x in b {
            let _ = write!(s, "{x:02x}");
        }
        s
    }

    fn a513() -> Args {
        Args {
            qkv: 0x10_0000,
            p: 0x4000_0000,
            att: 0x8000_0000,
            batch: 6,
            t: 512,
            c: 768,
            heads: 12,
            scale: 0.125,
        }
    }

    #[test]
    fn bytes_match_the_written_checksums() {
        assert_eq!(hex(&sha256(ATTN_FWD_FA)), ATTN_FWD_FA_SHA256);
        assert_eq!(hex(&sha256(ATTN_FWD_FA_PM)), ATTN_FWD_FA_PM_SHA256);
        assert_eq!(ATTN_FWD_FA.len() % 16, 0);
        assert_eq!(ATTN_FWD_FA_PM.len() % 16, 0);
    }

    /// F-4 for `attn_fwd_fa` (prediction: ≤ 128 registers, 0 local memory, 0 spills): the listing, plus what the
    /// program does per key tile — 2 products (the hmma count = `attn_fwd_tc`'s, which has 3 products per key tile
    /// over two passes, so ≤ its count), no `ffma` (no contraction), P never stored (no 128-bit global store but att's),
    /// the arguments read only at 0x700..0x72c (0x73c with PMAX).
    #[test]
    fn f4_the_listing() {
        for (dump, regs, last) in [(DUMP, REGISTERS, 0x728u32), (DUMP_PM, PM_REGISTERS, 0x738)] {
            assert!(regs <= 128, "F-4: {regs} registers");
            assert!(dump.contains(&alloc::format!("Num GPRs: {regs}\n")));
            assert!(dump.contains("SLM size: 0\n"));
            assert!(dump.contains("Spills to mem: 0\n"));
            assert!(dump.contains(&alloc::format!("Shared size: {}\n", SHARED.bytes)));
            let n = |d: &str, op: &str| d.matches(op).count();
            assert!(n(dump, "hmma") > 0 && n(dump, "hmma") < n(DUMP_TC, "hmma"));
            assert_eq!(n(dump, "ffma"), 0);
            // att's 4 stores of 128 bits per row tile; nothing else of 128 bits leaves the block
            assert_eq!(n(dump, "st.global.a64.strong.gpu.b128"), 4);
            for part in dump.split("c[0x0][").skip(1) {
                let off = part.trim_start_matches('+').split(']').next().unwrap();
                let v = u32::from_str_radix(off.trim_start_matches("0x"), 16).unwrap();
                assert!(v < 0x10 || (0x700..=last).contains(&v), "{off}");
            }
        }
    }

    #[test]
    fn the_rule_the_arguments_and_the_memory() {
        let a = a513();
        assert!(fits(&a));
        assert_eq!(cbuf(&a), crate::attn_fwd_tc::cbuf(&a));
        assert_eq!(grid(&a), crate::attn_fwd_tc::grid(&a));
        let mut b = a;
        b.p += 4;
        assert!(!fits(&b) && cbuf(&b).is_none());
        // lse over att: refused
        let mut b = a;
        b.p = a.att + 16;
        assert!(!fits(&b));
        // #513 lot 6, one layer: P 6·12·512²·4 = 75.5 MB, lse 147 KiB
        assert_eq!(lse_bytes(&a), 147_456);
        assert_eq!(freed_bytes(&a), 75_497_472 - 147_456);
        let q = qmd(&a, 0x100, 0x200, None).unwrap();
        assert_eq!(q.registers, REGISTERS);
        assert_eq!(q.grid, [4, 12, 6]);
        assert!(q.to_bytes_with_shared(&SHARED).is_ok());
        // pm placed after lse: fits; over lse: refused
        let pm = a.p + lse_bytes(&a);
        assert!(fits_pm(&a, pm) && cbuf_pm(&a, pm).is_some());
        assert!(!fits_pm(&a, a.p));
    }
}
