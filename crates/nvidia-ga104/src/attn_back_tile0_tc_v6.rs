//! C-173 (2) step A2 (`docs/C-173_ATENTIA_PROPRIE_PLAN.md` §8, session 354; plan and predictions A2-1…A2-3 pushed
//! before this code, `6ace9c3`): [`crate::attn_back_tile0_tc_v5`] **with dP never written**
//! (`tools/nak/attn_back_tile0_tc_v4.comp` with `-DV6`, Mesa NAK 26.3.1, SM 8.6). Pass 1 keeps only the dot chain;
//! pass 2 computes every dP tile again with pass 1's very code (the same f16 words in shared memory, the same warps,
//! the same `kk` order) and gives dS from it. dS is written once and never read.
//!
//! **The same final dS as v5** (bit for bit in SIMULARE, T374; on the board this rests on the tensor cores giving the
//! same bits twice for the same inputs and order — an assumption, not yet measured), the same constant buffer
//! (arguments at 0x700), grid, block, shared memory, the same alignment rule ([`fits`]). Like v5, the words right of
//! the diagonal tile are left as they were.
//!
//! **Binding (the OS):** as v5 — load [`ATTN_BACK_TILE0_TC_V6`] at a 256-aligned address and give it as
//! [`crate::train_step::Attn0Programs::v4`]; v4's QMD is valid only if [`REGISTERS`] ≤ v4's (checked by a test).
//! Tested **only in SIMULARE**. Nothing here has run on the board.

use crate::attn_back::Args;
use crate::qmd::SharedMemory;

/// `tools/nak/out2/attn_back_tile0_tc_v6.sm86.sass` (Mesa NAK 26.3.1, SM 8.6).
pub const ATTN_BACK_TILE0_TC_V6: &[u8] =
    include_bytes!("../../../tools/nak/out2/attn_back_tile0_tc_v6.sm86.sass");
/// SHA-256 of [`ATTN_BACK_TILE0_TC_V6`] (`sh tools/nak/build2.sh attn_back_tile0_tc_v6`; checked by a test).
pub const ATTN_BACK_TILE0_TC_V6_SHA256: &str =
    "57f30783387c574a1e3a248421dae7b90ca8b700695ffcf8ec27808444a1a919";
/// Registers per thread (NAK dump `attn_back_tile0_tc_v6.sm86.txt`).
pub const REGISTERS: u32 = 56;
/// 128-bit global loads in the code: 24 = pass 1's 12 (dO, V, P) + pass 2's 12 (dO once, V, P in one loop); v5: 28
/// (pass 2 read dP and P in two loops).
pub const LOADS_128: usize = 24;
/// 128-bit global stores in the code: 4 (v5: 12; pass 1's dP store gone).
pub const STORES_128: usize = 4;
/// Threads per block: 256, as v4.
pub const BLOCK: [u32; 3] = crate::attn_back_tile0_tc_v4::BLOCK;
/// Shared memory: exactly v4's (33 792 B: the same `sm` and `cs`).
pub const SHARED: SharedMemory = crate::attn_back_tile0_tc_v4::SHARED;
/// Size of constant buffer 0 (as v4: arguments at 0x700).
pub const CBUF_BYTES: usize = crate::attn_back_tile0_tc_v4::CBUF_BYTES;

/// May `attn_back_tile0_tc_v6` run this launch? Exactly v4's rule ([`crate::attn_back_tile0_tc_v4::fits`]).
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

/// Words of dP v5 writes in pass 1 and reads back in pass 2 (rows i < T of every block, columns j < min(T, 64·(bx+1))),
/// per launch. v6 moves none of them: [`dp_bytes_not_moved`] = 8 bytes per word (CALCUL).
pub fn dp_words(a: &Args) -> u64 {
    let t = u64::from(a.t);
    let mut per_head = 0u64;
    let mut bx = 0u64;
    while 64 * bx < t {
        let rows = (t - 64 * bx).min(64);
        per_head += rows * t.min(64 * (bx + 1));
        bx += 1;
    }
    u64::from(a.batch) * u64::from(a.heads) * per_head
}

/// Bytes of dP v6 neither writes nor reads back (v5: 4 written + 4 read per word), per launch (CALCUL; the plan's
/// ~85 MB per layer at #513 lot 6).
pub fn dp_bytes_not_moved(a: &Args) -> u64 {
    8 * dp_words(a)
}

/// Bytes v6 reads IN ADDITION (CALCUL): pass 2 reads the V tile again for every jt ≤ bx (64 rows × d f32) and the dO
/// tile once per block (rows × d f32). Before the L2 cache: a V head at #513 is 128 KiB, so most of it may come from L2
/// (not known before the board).
pub fn extra_bytes_read(a: &Args) -> u64 {
    let t = u64::from(a.t);
    let d = u64::from(a.c / a.heads.max(1));
    let ntiles = t.div_ceil(64);
    let mut per_head = 0u64;
    for bx in 0..ntiles {
        for jt in 0..=bx {
            per_head += (t - 64 * jt).min(64) * d * 4;
        }
        per_head += (t - 64 * bx).min(64) * d * 4;
    }
    u64::from(a.batch) * u64::from(a.heads) * per_head
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attn_back::Mode;
    use crate::sha256::digest as sha256;

    const DUMP: &str = include_str!("../../../tools/nak/out2/attn_back_tile0_tc_v6.sm86.txt");
    const DUMP_V5: &str = include_str!("../../../tools/nak/out2/attn_back_tile0_tc_v5.sm86.txt");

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
            hex(&sha256(ATTN_BACK_TILE0_TC_V6)),
            ATTN_BACK_TILE0_TC_V6_SHA256
        );
        assert_eq!(ATTN_BACK_TILE0_TC_V6.len() % 16, 0);
        assert_ne!(
            ATTN_BACK_TILE0_TC_V6,
            crate::attn_back_tile0_tc_v5::ATTN_BACK_TILE0_TC_V5
        );
    }

    /// A2-2: the listing — at most 128 registers (predicted) and at most v4's (so v4's QMD launches it), the same
    /// shared memory, 0 local memory, 0 spills; twice v5's tensor-core instructions (one product more per tile);
    /// all global accesses 128-bit; the arguments read at 0x700.
    #[test]
    fn dump_says_what_the_note_says() {
        assert!(DUMP.contains(&alloc::format!("Num GPRs: {REGISTERS}\n")));
        const { assert!(REGISTERS <= 128) };
        const { assert!(REGISTERS <= crate::attn_back_tile0_tc_v4::REGISTERS) };
        assert!(DUMP.contains("SLM size: 0\n"));
        assert!(DUMP.contains(&alloc::format!("Shared size: {}\n", SHARED.bytes)));
        assert!(DUMP.contains("Spills to mem: 0\n"));
        for op in ["hmma.m16n8k16.f32", "ldsm.16.m8n8.x4"] {
            assert_eq!(
                DUMP.matches(op).count(),
                2 * DUMP_V5.matches(op).count(),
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

    /// The plan's figures (T372d): 36 tiles of 64 × 64 per (b, h) at T 512 → 84 934 656 B per layer at lot 6 (~85 MB);
    /// the extra reads: 36 V tiles + 8 dO tiles of 16 KiB per (b, h).
    #[test]
    fn bytes_at_513() {
        let a = a513(6);
        assert_eq!(dp_words(&a), 6 * 12 * 36 * 64 * 64);
        assert_eq!(dp_bytes_not_moved(&a), 84_934_656);
        assert_eq!(extra_bytes_read(&a), 6 * 12 * (36 + 8) * 64 * 64 * 4);
        let mut s = a513(1);
        s.t = 100;
        // block 0: 64 rows × 64 columns; block 1: 36 rows × 100 columns
        assert_eq!(dp_words(&s), 12 * (64 * 64 + 36 * 100));
    }
}
