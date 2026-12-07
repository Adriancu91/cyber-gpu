//! C-173 point 3, step F1 (`docs/C-173_ATENTIA_PROPRIE_PLAN.md` §10; plan and predictions F1-1…F1-3 pushed before
//! this code, `a2479cc`; session 427): [`crate::attn_fwd_tc`] **keeping S from pass 1** (`tools/nak/attn_fwd_tc.comp`
//! with `-DF1`, Mesa NAK 26.3.1, SM 8.6). Today pass 2 loads every key tile again and computes S = Q·Kᵀ a second time
//! (the same code, the same bits). Here every thread stores, in pass 1, the f32 S words it reads from shared memory to
//! `p` — exactly the words where pass 2 later writes P — and pass 2 loads them back (the same thread, the same
//! addresses, `ld.global.strong.gpu`) instead of the K load and the product: **one product fewer per key tile**
//! (`hmma` 48 → 32 in the listing), 4 more 128-bit stores and the 4 K loads of pass 2 swapped for 4 S loads.
//!
//! **Everything else is `attn_fwd_tc`'s**: the same arguments (constant buffer at 0x700, [`crate::attn_fwd_tc::cbuf`]),
//! grid, block, shared memory, the same alignment rule; p and att keep the same bits (the P arithmetic after the load
//! is today's, the same `fmul` / `fadd` / `mufu` counts, no `ffma`). Between the two passes `p` holds S; afterwards it
//! holds exactly what `attn_fwd_tc` writes (every word pass 1 wrote is overwritten by pass 2).
//!
//! **Binding (the OS):** load [`ATTN_FWD_TC_F1`] at a 256-aligned address and give it where `attn_fwd_tc`'s address goes
//! today: registers ≤ `attn_fwd_tc`'s (104 ≤ 120) and the same shared memory, so its QMD is valid (checked by a test).
//! With `--pas-q8-pmax2` the same holds for [`ATTN_FWD_TC_F1_PM`] in place of `attn_fwd_tc_pm`.
//! Tested **only in SIMULARE** (T437). Nothing here has run on the board.

use crate::attn_fwd::Args;
use crate::qmd::SharedMemory;

/// `tools/nak/out2/attn_fwd_tc_f1.sm86.sass` (Mesa NAK 26.3.1, SM 8.6).
pub const ATTN_FWD_TC_F1: &[u8] =
    include_bytes!("../../../tools/nak/out2/attn_fwd_tc_f1.sm86.sass");
/// SHA-256 of [`ATTN_FWD_TC_F1`] (`sh tools/nak/build2.sh attn_fwd_tc_f1`; checked by a test).
pub const ATTN_FWD_TC_F1_SHA256: &str =
    "7d7122f4461b46336a4b4648f2e9e3456b438f46177d3ea25bc2b203ae557876";
/// Registers per thread (NAK dump `attn_fwd_tc_f1.sm86.txt`). At most `attn_fwd_tc`'s, so its QMD may launch it.
pub const REGISTERS: u32 = 104;
/// `tools/nak/out2/attn_fwd_tc_f1_pm.sm86.sass` — `-DF1 -DPMAX`: [`ATTN_FWD_TC_F1`] plus the partial maxima of att
/// of `attn_fwd_tc_pm` (C-169 §81), the same arguments as `attn_fwd_tc_pm` ([`crate::attn_fwd_tc::cbuf_pm`]).
pub const ATTN_FWD_TC_F1_PM: &[u8] =
    include_bytes!("../../../tools/nak/out2/attn_fwd_tc_f1_pm.sm86.sass");
/// SHA-256 of [`ATTN_FWD_TC_F1_PM`] (`sh tools/nak/build2.sh attn_fwd_tc_f1_pm`; checked by a test).
pub const ATTN_FWD_TC_F1_PM_SHA256: &str =
    "64748c2a2ac776f02314ad04af42ad861a6131b54e5ee86858d18bd89d290ffc";
/// Registers per thread of [`ATTN_FWD_TC_F1_PM`] (NAK dump), at most `attn_fwd_tc_pm`'s.
pub const PM_REGISTERS: u32 = 104;
/// Threads per block: `attn_fwd_tc`'s 256.
pub const BLOCK: [u32; 3] = crate::attn_fwd_tc::BLOCK;
/// Shared memory: exactly `attn_fwd_tc`'s (27 648 B).
pub const SHARED: SharedMemory = crate::attn_fwd_tc::SHARED;
/// Size of constant buffer 0 (as `attn_fwd_tc`: arguments at 0x700).
pub const CBUF_BYTES: usize = crate::attn_fwd_tc::CBUF_BYTES;

const _: () = assert!(REGISTERS <= crate::attn_fwd_tc::REGISTERS);
const _: () = assert!(PM_REGISTERS <= crate::attn_fwd_tc::PM_REGISTERS);

/// May `attn_fwd_tc_f1` run this launch? Exactly `attn_fwd_tc`'s rule ([`crate::attn_fwd_tc::fits`]).
pub fn fits(a: &Args) -> bool {
    crate::attn_fwd_tc::fits(a)
}

/// Constant buffer 0: `attn_fwd_tc`'s ([`crate::attn_fwd_tc::cbuf`]), only when [`fits`].
pub fn cbuf(a: &Args) -> Option<[u8; CBUF_BYTES]> {
    crate::attn_fwd_tc::cbuf(a)
}

/// The grid: `attn_fwd_tc`'s (pairs of row tiles, H, B).
pub fn grid(a: &Args) -> [u32; 3] {
    crate::attn_fwd_tc::grid(a)
}

/// Bytes of `p` F1 moves in addition to `attn_fwd_tc`, per launch: S written in pass 1 and read back in pass 2, on
/// every tile at or below the diagonal tile — `2 · B·H · nt(nt+1)/2 · 64·64·4` (CALCUL; T436c's 85 MB per layer at
/// #513 lot 6).
pub fn extra_bytes(a: &Args) -> u64 {
    let nt = u64::from(a.t).div_ceil(64);
    2 * u64::from(a.batch) * u64::from(a.heads) * nt * (nt + 1) / 2 * 64 * 64 * 4
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sha256::digest as sha256;

    const DUMP: &str = include_str!("../../../tools/nak/out2/attn_fwd_tc_f1.sm86.txt");
    const DUMP_OLD: &str = include_str!("../../../tools/nak/out2/attn_fwd_tc.sm86.txt");
    const DUMP_PM: &str = include_str!("../../../tools/nak/out2/attn_fwd_tc_f1_pm.sm86.txt");
    const DUMP_OLD_PM: &str = include_str!("../../../tools/nak/out2/attn_fwd_tc_pm.sm86.txt");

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
            p: 0x20_0000,
            att: 0x30_0000,
            batch: 6,
            t: 512,
            c: 768,
            heads: 12,
            scale: 0.125,
        }
    }

    #[test]
    fn bytes_match_the_written_checksums() {
        assert_eq!(hex(&sha256(ATTN_FWD_TC_F1)), ATTN_FWD_TC_F1_SHA256);
        assert_eq!(hex(&sha256(ATTN_FWD_TC_F1_PM)), ATTN_FWD_TC_F1_PM_SHA256);
        assert_eq!(ATTN_FWD_TC_F1.len() % 16, 0);
        assert_eq!(ATTN_FWD_TC_F1_PM.len() % 16, 0);
        assert_ne!(ATTN_FWD_TC_F1, crate::attn_fwd_tc::ATTN_FWD_TC);
        assert_ne!(ATTN_FWD_TC_F1_PM, crate::attn_fwd_tc::ATTN_FWD_TC_PM);
    }

    /// F1-2: the listing — registers ≤ today's (+8 allowed by the plan; here fewer), the same shared memory, 0 local
    /// memory, 0 spills; the products 2/3 of today's; the same f32 arithmetic (no `ffma`, the same `fmul` / `fadd` /
    /// `mufu` counts); 4 more 128-bit stores; the 4 new loads coherent (`strong.gpu`, not the constant path), the
    /// arguments read only at 0x700..0x72c (0x73c with PMAX).
    #[test]
    fn f1_2_the_listing() {
        for (dump, old, regs, last) in [
            (DUMP, DUMP_OLD, REGISTERS, 0x728u32),
            (DUMP_PM, DUMP_OLD_PM, PM_REGISTERS, 0x738),
        ] {
            assert!(dump.contains(&alloc::format!("Num GPRs: {regs}\n")));
            assert!(dump.contains("SLM size: 0\n"));
            assert!(dump.contains("Spills to mem: 0\n"));
            assert!(dump.contains(&alloc::format!("Shared size: {}\n", SHARED.bytes)));
            let n = |d: &str, op: &str| d.matches(op).count();
            assert_eq!(3 * n(dump, "hmma"), 2 * n(old, "hmma"));
            assert_eq!(n(dump, "ffma"), 0);
            for op in ["= fmul", "= fadd", "mufu"] {
                assert_eq!(n(dump, op), n(old, op), "{op}");
            }
            assert_eq!(
                n(dump, "st.global.a64.strong.gpu.b128"),
                n(old, "st.global.a64.strong.gpu.b128") + 4
            );
            assert_eq!(n(dump, "ld.global.a64.strong.gpu.b128"), 4);
            assert_eq!(n(old, "ld.global.a64.strong.gpu.b128"), 0);
            assert_eq!(
                n(dump, "ld.global.a64.constant.b128") + 4,
                n(old, "ld.global.a64.constant.b128")
            );
            for part in dump.split("c[0x0][").skip(1) {
                let off = part.trim_start_matches('+').split(']').next().unwrap();
                let v = u32::from_str_radix(off.trim_start_matches("0x"), 16).unwrap();
                assert!(v < 0x10 || (0x700..=last).contains(&v), "{off}");
            }
        }
    }

    #[test]
    fn the_same_rule_and_arguments_as_attn_fwd_tc() {
        let a = a513();
        assert!(fits(&a));
        assert_eq!(cbuf(&a), crate::attn_fwd_tc::cbuf(&a));
        assert_eq!(grid(&a), crate::attn_fwd_tc::grid(&a));
        let mut b = a;
        b.p += 4;
        assert!(!fits(&b) && cbuf(&b).is_none());
        // T436c: 85 MB per layer at #513 lot 6
        assert_eq!(extra_bytes(&a), 84_934_656);
    }
}
