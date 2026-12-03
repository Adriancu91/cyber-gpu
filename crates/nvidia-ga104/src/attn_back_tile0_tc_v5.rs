//! C-173 (2) step A1 (`docs/C-173_ATENTIA_PROPRIE_PLAN.md`, session 353; plan and predictions A1-1…A1-3 pushed before
//! this code, `6ace9c3`): [`crate::attn_back_tile0_tc_v4`] **without the zeros of the tiles right of the diagonal
//! tile** (`tools/nak/attn_back_tile0_tc_v4.comp` with `-DV5`, Mesa NAK 26.3.1, SM 8.6). Today v4 writes 0 to every
//! word of dS with `j ≥ 64·(bx + 1)` (2 016 tiles of 16 KiB per layer at #513 lot 6, ~33 MB) and nobody reads them:
//! `attn_back_tile_tc16` / `attn_back_tile_tc16_v4` read dS only at `j ≤ i`.
//!
//! **Everything else is v4's**: the same source, the same loads and products, the same dS bits at `j ≤ i` and on the
//! whole diagonal tile (zeros above the diagonal there, as today), the same constant buffer (arguments at 0x700), grid,
//! block, shared memory, the same alignment rule ([`fits`]). The words of the tiles right of the diagonal tile are left
//! **as they were** — so a probe that compares the WHOLE dS buffer must keep v4 (or zero the buffer first).
//!
//! **Binding (the OS):** load [`ATTN_BACK_TILE0_TC_V5`] at a 256-aligned address and give that address as
//! [`crate::train_step::Attn0Programs::v4`]: the QMD v4 gets is valid for v5 (registers ≤ v4's, the same shared memory;
//! checked by a test), so nothing else changes. Tested **only in SIMULARE** (T373). Nothing here has run on the board.

use crate::attn_back::Args;
use crate::qmd::SharedMemory;

/// `tools/nak/out2/attn_back_tile0_tc_v5.sm86.sass` (Mesa NAK 26.3.1, SM 8.6).
pub const ATTN_BACK_TILE0_TC_V5: &[u8] =
    include_bytes!("../../../tools/nak/out2/attn_back_tile0_tc_v5.sm86.sass");
/// SHA-256 of [`ATTN_BACK_TILE0_TC_V5`] (`sh tools/nak/build2.sh attn_back_tile0_tc_v5`; checked by a test).
pub const ATTN_BACK_TILE0_TC_V5_SHA256: &str =
    "3dd861fdfc08bff7a5047fb0aa9196ddbf2233e7341d60ae7afd766820a7908b";
/// Registers per thread (NAK dump `attn_back_tile0_tc_v5.sm86.txt`). At most v4's
/// ([`crate::attn_back_tile0_tc_v4::REGISTERS`]), so v4's QMD may launch it.
pub const REGISTERS: u32 = 56;
/// 128-bit global loads: v4's 28 (the loop taken out only stored).
pub const LOADS_128: usize = crate::attn_back_tile0_tc_v4::LOADS_128;
/// 128-bit global stores: v4's 16 minus the 4 of the zero loop.
pub const STORES_128: usize = crate::attn_back_tile0_tc_v4::STORES_128 - 4;
/// Threads per block: 256, as v4.
pub const BLOCK: [u32; 3] = crate::attn_back_tile0_tc_v4::BLOCK;
/// Shared memory: exactly v4's (33 792 B).
pub const SHARED: SharedMemory = crate::attn_back_tile0_tc_v4::SHARED;
/// Size of constant buffer 0 (as v4: arguments at 0x700).
pub const CBUF_BYTES: usize = crate::attn_back_tile0_tc_v4::CBUF_BYTES;

/// May `attn_back_tile0_tc_v5` run this launch? Exactly v4's rule ([`crate::attn_back_tile0_tc_v4::fits`]).
pub fn fits(a: &Args) -> bool {
    crate::attn_back_tile0_tc_v4::fits(a)
}

/// The same rule read from a constant buffer (arguments at 0x700): v4's [`crate::attn_back_tile0_tc_v4::fits_cbuf`].
pub fn fits_cbuf(cb: &[u8]) -> bool {
    crate::attn_back_tile0_tc_v4::fits_cbuf(cb)
}

/// Constant buffer 0: v4's ([`crate::attn_back_tile0_tc_v4::cbuf`]), only when [`fits`].
pub fn cbuf(a: &Args) -> Option<[u8; CBUF_BYTES]> {
    crate::attn_back_tile0_tc_v4::cbuf(a)
}

/// The grid: [⌈T/64⌉, H, B], as v4.
pub fn grid(a: &Args) -> [u32; 3] {
    crate::attn_back_tile0_tc_v4::grid(a)
}

/// Bytes of dS v5 does NOT write that v4 writes (the zeros right of the diagonal tile), per launch:
/// `B·H · Σ_bx rows(bx) · (T − 64·(bx + 1))⁺ · 4` (CALCUL; T372's 33 MB per layer at #513 lot 6).
pub fn bytes_not_written(a: &Args) -> u64 {
    let t = u64::from(a.t);
    let mut per_head = 0u64;
    let mut bx = 0u64;
    while 64 * bx < t {
        let rows = (t - 64 * bx).min(64);
        per_head += rows * t.saturating_sub(64 * (bx + 1));
        bx += 1;
    }
    u64::from(a.batch) * u64::from(a.heads) * per_head * 4
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attn_back::Mode;
    use crate::sha256::digest as sha256;

    const DUMP: &str = include_str!("../../../tools/nak/out2/attn_back_tile0_tc_v5.sm86.txt");
    const DUMP_V4: &str = include_str!("../../../tools/nak/out2/attn_back_tile0_tc_v4.sm86.txt");

    fn hex(b: &[u8]) -> alloc::string::String {
        use core::fmt::Write;
        let mut s = alloc::string::String::new();
        for x in b {
            let _ = write!(s, "{x:02x}");
        }
        s
    }

    fn a513(batch: u32) -> Args {
        Args {
            qkv: 0x1000,
            p: 0x2000,
            dout: 0x3000,
            ds: 0x4000,
            dqkv: 0x5004,
            batch,
            t: 512,
            c: 768,
            heads: 12,
            scale: Args::scale_for(64),
            mode: Mode::Rows,
        }
    }

    #[test]
    fn bytes_match_the_written_checksum() {
        assert_eq!(
            hex(&sha256(ATTN_BACK_TILE0_TC_V5)),
            ATTN_BACK_TILE0_TC_V5_SHA256
        );
        assert_eq!(ATTN_BACK_TILE0_TC_V5.len() % 16, 0);
        assert_ne!(
            ATTN_BACK_TILE0_TC_V5,
            crate::attn_back_tile0_tc_v4::ATTN_BACK_TILE0_TC_V4
        );
    }

    /// A1-2: the listing — registers within v4's (±4 predicted; never more than v4, so v4's QMD is valid), the same
    /// shared memory, 0 local memory, 0 spills, the same products / dot chain / loads as v4, 4 stores fewer, all
    /// 128-bit; the arguments read at 0x700.
    #[test]
    fn dump_says_what_the_note_says() {
        assert!(DUMP.contains(&alloc::format!("Num GPRs: {REGISTERS}\n")));
        const { assert!(REGISTERS <= crate::attn_back_tile0_tc_v4::REGISTERS) };
        const { assert!(REGISTERS + 4 >= crate::attn_back_tile0_tc_v4::REGISTERS) };
        assert!(DUMP.contains("SLM size: 0\n"));
        assert!(DUMP.contains(&alloc::format!("Shared size: {}\n", SHARED.bytes)));
        assert!(DUMP.contains("Spills to mem: 0\n"));
        for op in [
            "hmma.m16n8k16.f32",
            "ldsm.16.m8n8.x4",
            "= ffma.ftz",
            "bar.sync",
        ] {
            assert_eq!(
                DUMP.matches(op).count(),
                DUMP_V4.matches(op).count(),
                "{op}"
            );
        }
        assert_eq!(DUMP.matches("= ld.global").count(), LOADS_128);
        assert_eq!(
            DUMP.lines()
                .filter(|l| l.contains("= ld.global") && l.contains(".b128"))
                .count(),
            LOADS_128
        );
        let st: alloc::vec::Vec<&str> = DUMP.lines().filter(|l| l.contains("st.global")).collect();
        assert_eq!(st.len(), STORES_128);
        assert!(st.iter().all(|l| l.contains(".b128")));
        for part in DUMP.split("c[0x0][").skip(1) {
            let off = part.trim_start_matches('+').split(']').next().unwrap();
            let v = u32::from_str_radix(off.trim_start_matches("0x"), 16).unwrap();
            assert!(v <= 0x8 || (0x700..0x740).contains(&v), "citire la {v:#x}");
        }
    }

    #[test]
    fn same_rule_cbuf_and_grid_as_v4() {
        let a = a513(6);
        assert!(fits(&a));
        assert_eq!(cbuf(&a), crate::attn_back_tile0_tc_v4::cbuf(&a));
        assert!(fits_cbuf(&cbuf(&a).unwrap()));
        assert_eq!(grid(&a), [8, 12, 6]);
        let mut b = a;
        b.t = 130;
        assert!(!fits(&b));
        assert!(cbuf(&b).is_none());
    }

    /// T372's figure: 2 016 tiles of 64 × 64 f32 per layer at #513 lot 6 (B 6, H 12, T 512): 28 tiles per (b, h).
    #[test]
    fn bytes_not_written_at_513() {
        let n = bytes_not_written(&a513(6));
        assert_eq!(n, 6 * 12 * 28 * 64 * 64 * 4);
        assert_eq!(n / (64 * 64 * 4), 2_016);
        assert_eq!(n, 33_030_144);
        let mut a = a513(1);
        a.t = 64;
        assert_eq!(bytes_not_written(&a), 0);
        a.t = 100;
        // block 0: 64 rows × 36 columns; block 1: nothing to its right
        assert_eq!(bytes_not_written(&a), 12 * 64 * 36 * 4);
    }
}
