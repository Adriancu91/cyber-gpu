//! C-173 point 3, step D1 (`docs/C-173_ATENTIA_PROPRIE_PLAN.md` §10 and §12; plan and predictions D1-1…D1-3 pushed
//! before this code, `a2479cc`; session 427): **dS stored already rounded to f16**, a PAIR of programs that go together.
//!
//! - [`ATTN_BACK_TILE0_TC_H16`] (`tools/nak/attn_back_tile0_tc_v4.comp -DH16`, it brings `V5`): the dS program of
//!   today (v5) whose pass 2 rounds dS to f16 — the rounding `attn_back_tile_tc16_v4` does today at its load
//!   (`F2FP.PACK_AB`, RNE) — and stores it as **half rows**: the 64 halves of row i of key tile jt at bytes
//!   `4 (base + i·T + 64·jt) + 2·c` (the first 128 bytes of that tile row's f32 span; the other 128 keep pass 1's dP).
//!   One block barrier per tile (ordering buffer memory too) so nobody overwrites a dP word before every thread of the
//!   block has loaded it. The f32 dS of today is never written: −21 MB written per layer at #513 lot 6.
//! - [`ATTN_BACK_TILE_TC16_H16`] (`tools/nak/attn_back_tile_tc16_v4.comp -DH16`) and its `_pm` form: today's dQ, dK, dV
//!   program reading those half rows in passes 0 and 1 (one 64-bit load of 4 halves instead of a 128-bit load of 4
//!   floats: −42.5 MB read per layer), widened to f32 (exact) and rounded back to the same halves: the same words in
//!   shared memory, the same dqkv bits as `tc16_v4` reading today's f32 dS.
//!
//! **Only T a multiple of 64** ([`fits_ds`], [`fits_dqkv`]) and **only both together**: `tc16_h16` cannot read today's
//! f32 dS and `tc16_v4` cannot read half rows. Tested **only in SIMULARE** (T438). Nothing here has run on the board.

use crate::attn_back::Args;
use crate::qmd::SharedMemory;

/// `tools/nak/out2/attn_back_tile0_tc_h16.sm86.sass` (Mesa NAK 26.3.1, SM 8.6).
pub const ATTN_BACK_TILE0_TC_H16: &[u8] =
    include_bytes!("../../../tools/nak/out2/attn_back_tile0_tc_h16.sm86.sass");
/// SHA-256 of [`ATTN_BACK_TILE0_TC_H16`] (`sh tools/nak/build2.sh attn_back_tile0_tc_h16`; checked by a test).
pub const ATTN_BACK_TILE0_TC_H16_SHA256: &str =
    "67af1636e0fe51d6785a025d495aa2e3b5460b85856a0ec5e5a62d0ad11ad440";
/// Registers per thread of the dS program (NAK dump): v4's / v5's 56, so their QMD is valid.
pub const DS_REGISTERS: u32 = 56;
/// `tools/nak/out2/attn_back_tile_tc16_h16.sm86.sass` (Mesa NAK 26.3.1, SM 8.6).
pub const ATTN_BACK_TILE_TC16_H16: &[u8] =
    include_bytes!("../../../tools/nak/out2/attn_back_tile_tc16_h16.sm86.sass");
/// SHA-256 of [`ATTN_BACK_TILE_TC16_H16`] (`sh tools/nak/build2.sh attn_back_tile_tc16_h16`; checked by a test).
pub const ATTN_BACK_TILE_TC16_H16_SHA256: &str =
    "958ed4fe62fa3f246fa9a51cff8fda51a34554aece1629ba76e34a2068fc4438";
/// Registers per thread of the dqkv program (NAK dump): ≤ `tc16_v4`'s 72, so its QMD is valid.
pub const DQKV_REGISTERS: u32 = 64;
/// `tools/nak/out2/attn_back_tile_tc16_h16_pm.sm86.sass` — `-DH16 -DPMAX`: the same plus the partial maxima of dqkv
/// of `attn_back_tile_tc16_v4_pm` (C-169 §81), the same arguments ([`crate::attn_back_tile_tc16_v4::cbuf_pm`]).
pub const ATTN_BACK_TILE_TC16_H16_PM: &[u8] =
    include_bytes!("../../../tools/nak/out2/attn_back_tile_tc16_h16_pm.sm86.sass");
/// SHA-256 of [`ATTN_BACK_TILE_TC16_H16_PM`] (checked by a test).
pub const ATTN_BACK_TILE_TC16_H16_PM_SHA256: &str =
    "e316d19a06d4cfc3ed9b0242054f7ac032baac4a1112323a90678cf7618ea912";
/// Registers per thread of [`ATTN_BACK_TILE_TC16_H16_PM`] (NAK dump): ≤ `tc16_v4_pm`'s 72.
pub const DQKV_PM_REGISTERS: u32 = 64;
/// C-173 F step F-d (`docs/C-173_ATENTIA_PROPRIE_PLAN.md` §17, session 433):
/// `tools/nak/out2/attn_back_tile_tc16_h16_dq.sm86.sass` — `attn_back_tile_tc16_v4.comp -DH16 -DDQ_ONLY`: pass 0 of
/// [`ATTN_BACK_TILE_TC16_H16`] alone, **dQ = dS·K** from the f16 half rows `attn_back_kv_fa` wrote (FlashAttention F7's
/// dQ pass). The same 64 bytes of arguments ([`crate::attn_back_tile_tc16_v4::cbuf`], mode 1), the same grid; p and
/// dout are never read, the dK / dV columns of dqkv never written. Tested **only in SIMULARE** (T447).
pub const ATTN_BACK_TILE_TC16_H16_DQ: &[u8] =
    include_bytes!("../../../tools/nak/out2/attn_back_tile_tc16_h16_dq.sm86.sass");
/// SHA-256 of [`ATTN_BACK_TILE_TC16_H16_DQ`] (`sh tools/nak/build2.sh attn_back_tile_tc16_h16_dq`; checked by a test).
pub const ATTN_BACK_TILE_TC16_H16_DQ_SHA256: &str =
    "5351d850133678376d9129c4017b688acec99e45ad6d1e535ae7b0530b5ca44c";
/// Registers per thread of [`ATTN_BACK_TILE_TC16_H16_DQ`] (NAK dump): D1's 64, ≤ `tc16_v4`'s 72.
pub const DQ_REGISTERS: u32 = 64;
/// Shared memory of the dQ pass: `tc16_v4`'s 16 KiB.
pub const DQ_SHARED: SharedMemory = crate::attn_back_tile_tc16_v4::SHARED;
/// Shared memory of the dS program: v4's 33 792 B.
pub const DS_SHARED: SharedMemory = crate::attn_back_tile0_tc_v4::SHARED;
/// Shared memory of the dqkv program: `tc16_v4`'s 16 KiB.
pub const DQKV_SHARED: SharedMemory = crate::attn_back_tile_tc16_v4::SHARED;
/// Shared memory of the dqkv `_pm` program: `tc16_v4_pm`'s.
pub const DQKV_PM_SHARED: SharedMemory = crate::attn_back_tile_tc16_v4::PM_SHARED;

const _: () = assert!(DS_REGISTERS <= crate::attn_back_tile0_tc_v4::REGISTERS);
const _: () = assert!(DQKV_REGISTERS <= crate::attn_back_tile_tc16_v4::REGISTERS);
const _: () = assert!(DQ_REGISTERS <= crate::attn_back_tile_tc16_v4::REGISTERS);
const _: () = assert!(DQKV_PM_REGISTERS <= crate::attn_back_tile_tc16_v4::PM_REGISTERS);

/// May the dS program run this launch (mode 0)? v4's rule ([`crate::attn_back_tile0_tc_v4::fits`]) and T a multiple of 64.
pub fn fits_ds(a: &Args) -> bool {
    crate::attn_back_tile0_tc_v4::fits(a) && a.t.is_multiple_of(64)
}

/// May the dqkv program run this launch (mode 1)? `tc16_v4`'s rule ([`crate::attn_back_tile_tc16_v4::fits`]) and T a
/// multiple of 64.
pub fn fits_dqkv(a: &Args) -> bool {
    crate::attn_back_tile_tc16_v4::fits(a) && a.t.is_multiple_of(64)
}

/// [`fits_ds`] read from a constant buffer (arguments at 0x700): v4's `fits_cbuf` and T (at 0x728) a multiple of 64.
pub fn fits_cbuf_ds(cb: &[u8]) -> bool {
    crate::attn_back_tile0_tc_v4::fits_cbuf(cb) && t_at(cb).is_some_and(|t| t.is_multiple_of(64))
}

/// [`fits_dqkv`] read from a constant buffer (arguments at 0x700).
pub fn fits_cbuf_dqkv(cb: &[u8]) -> bool {
    crate::attn_back_tile_tc16_v4::fits_cbuf(cb) && t_at(cb).is_some_and(|t| t.is_multiple_of(64))
}

fn t_at(cb: &[u8]) -> Option<u32> {
    const AT: usize = crate::attn_back_tile_tc::PUSH_BASE + 0x28;
    Some(u32::from_le_bytes(cb.get(AT..AT + 4)?.try_into().ok()?))
}

/// Bytes of dS the pair does NOT move compared with v5 + `tc16_v4`, per launch pair: half of the f32 dS written once
/// and read twice on the tiles at or below the diagonal tile — `3 · B·H · nt(nt+1)/2 · 64·64·2` (CALCUL; T436d's
/// 63.7 MB per layer at #513 lot 6).
pub fn bytes_saved(a: &Args) -> u64 {
    let nt = u64::from(a.t).div_ceil(64);
    3 * u64::from(a.batch) * u64::from(a.heads) * nt * (nt + 1) / 2 * 64 * 64 * 2
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attn_back::Mode;
    use crate::sha256::digest as sha256;

    const DS: &str = include_str!("../../../tools/nak/out2/attn_back_tile0_tc_h16.sm86.txt");
    const DS_V5: &str = include_str!("../../../tools/nak/out2/attn_back_tile0_tc_v5.sm86.txt");
    const Q: &str = include_str!("../../../tools/nak/out2/attn_back_tile_tc16_h16.sm86.txt");
    const Q_V4: &str = include_str!("../../../tools/nak/out2/attn_back_tile_tc16_v4.sm86.txt");
    const QPM: &str = include_str!("../../../tools/nak/out2/attn_back_tile_tc16_h16_pm.sm86.txt");
    const QPM_V4: &str = include_str!("../../../tools/nak/out2/attn_back_tile_tc16_v4_pm.sm86.txt");
    const QDQ: &str = include_str!("../../../tools/nak/out2/attn_back_tile_tc16_h16_dq.sm86.txt");

    fn hex(b: &[u8]) -> alloc::string::String {
        use core::fmt::Write;
        let mut s = alloc::string::String::new();
        for x in b {
            let _ = write!(s, "{x:02x}");
        }
        s
    }

    fn a513(mode: Mode) -> Args {
        Args {
            qkv: 0x1000,
            p: 0x2000,
            dout: 0x3000,
            ds: 0x4000,
            dqkv: 0x5000,
            batch: 6,
            t: 512,
            c: 768,
            heads: 12,
            scale: Args::scale_for(64),
            mode,
        }
    }

    #[test]
    fn bytes_match_the_written_checksums() {
        assert_eq!(
            hex(&sha256(ATTN_BACK_TILE0_TC_H16)),
            ATTN_BACK_TILE0_TC_H16_SHA256
        );
        assert_eq!(
            hex(&sha256(ATTN_BACK_TILE_TC16_H16)),
            ATTN_BACK_TILE_TC16_H16_SHA256
        );
        assert_eq!(
            hex(&sha256(ATTN_BACK_TILE_TC16_H16_PM)),
            ATTN_BACK_TILE_TC16_H16_PM_SHA256
        );
        assert_eq!(
            hex(&sha256(ATTN_BACK_TILE_TC16_H16_DQ)),
            ATTN_BACK_TILE_TC16_H16_DQ_SHA256
        );
        for p in [
            ATTN_BACK_TILE0_TC_H16,
            ATTN_BACK_TILE_TC16_H16,
            ATTN_BACK_TILE_TC16_H16_PM,
            ATTN_BACK_TILE_TC16_H16_DQ,
        ] {
            assert_eq!(p.len() % 16, 0);
        }
    }

    /// D1-2: the listings — registers ≤ today's (+8 allowed; here ≤), the same shared memory, 0 local memory, 0 spills;
    /// the same f16 rounding instruction as `tc16_v4` (`f2fp.pack_ab`); the dS program: the same products and `dot`
    /// chain (`hmma`, `ffma`), 4 128-bit stores (pass 1's dP) + 4 64-bit stores (the halves) instead of 12 128-bit ones,
    /// one barrier more; the dqkv programs: the same products, 4 64-bit loads of dS + exact widening (`f2f.f32.f16`).
    #[test]
    fn d1_2_the_listings() {
        let n = |d: &str, op: &str| d.matches(op).count();
        let regs = |d: &str| {
            alloc::format!(
                "Num GPRs: {}\n",
                d.split("Num GPRs: ")
                    .nth(1)
                    .unwrap()
                    .split('\n')
                    .next()
                    .unwrap()
            )
        };
        assert_eq!(regs(DS), alloc::format!("Num GPRs: {DS_REGISTERS}\n"));
        assert_eq!(regs(Q), alloc::format!("Num GPRs: {DQKV_REGISTERS}\n"));
        assert_eq!(regs(QPM), alloc::format!("Num GPRs: {DQKV_PM_REGISTERS}\n"));
        for (d, shared) in [
            (DS, DS_SHARED.bytes),
            (Q, DQKV_SHARED.bytes),
            (QPM, DQKV_PM_SHARED.bytes),
        ] {
            assert!(d.contains("SLM size: 0\n"));
            assert!(d.contains("Spills to mem: 0\n"));
            assert!(d.contains(&alloc::format!("Shared size: {shared}\n")));
        }
        // the dS program
        assert_eq!(n(DS, "hmma"), n(DS_V5, "hmma"));
        assert_eq!(n(DS, "= ffma"), n(DS_V5, "= ffma"));
        assert_eq!(n(DS, "st.global.a64.strong.gpu.b128"), 4);
        assert_eq!(n(DS, "st.global.a64.strong.gpu.b64"), 4);
        assert_eq!(n(DS_V5, "st.global.a64.strong.gpu.b128"), 12);
        assert_eq!(n(DS, "bar.sync"), n(DS_V5, "bar.sync") + 1);
        assert!(n(DS, "= f2fp.pack_ab") > n(DS_V5, "= f2fp.pack_ab"));
        // the dqkv programs
        for (d, old) in [(Q, Q_V4), (QPM, QPM_V4)] {
            assert_eq!(n(d, "hmma"), n(old, "hmma"));
            assert_eq!(n(d, "= f2fp.pack_ab"), n(old, "= f2fp.pack_ab"));
            assert_eq!(n(d, "ld.global.a64.constant.b64"), 4);
            assert_eq!(n(old, "ld.global.a64.constant.b64"), 0);
            assert_eq!(
                n(d, "ld.global.a64.constant.b128"),
                n(old, "ld.global.a64.constant.b128")
            );
            assert_eq!(n(d, "= f2f.f32.f16"), 16);
            assert_eq!(n(d, "st.global"), n(old, "st.global"));
        }
    }

    /// F-d (T447a's listing half): the dQ pass keeps D1's registers and shared memory, 0 local memory, 0 spills; the
    /// same loads, products and f16 conversions per tile as D1 (the loop body is the same code, run once: NAK keeps
    /// the pass-1 / pass-2 branches, they are never taken), and it is a different, slightly shorter program.
    #[test]
    fn f_d_the_dq_listing() {
        let n = |d: &str, op: &str| d.matches(op).count();
        assert!(QDQ.contains(&alloc::format!("Num GPRs: {DQ_REGISTERS}\n")));
        assert!(QDQ.contains("SLM size: 0\n"));
        assert!(QDQ.contains("Spills to mem: 0\n"));
        assert!(QDQ.contains(&alloc::format!("Shared size: {}\n", DQ_SHARED.bytes)));
        for op in [
            "hmma",
            "= f2fp.pack_ab",
            "ld.global.a64.constant.b64",
            "ld.global.a64.constant.b128",
            "= f2f.f32.f16",
            "st.global",
            "bar.sync",
        ] {
            assert_eq!(n(QDQ, op), n(Q, op), "{op}");
        }
        assert!(ATTN_BACK_TILE_TC16_H16_DQ.len() < ATTN_BACK_TILE_TC16_H16.len());
    }

    #[test]
    fn the_rules() {
        let a = a513(Mode::Rows);
        let q = a513(Mode::Columns);
        assert!(fits_ds(&a) && fits_dqkv(&q));
        let cb = crate::attn_back_tile0_tc_v4::cbuf(&a).unwrap();
        assert!(fits_cbuf_ds(&cb) && !fits_cbuf_dqkv(&cb));
        let cq = crate::attn_back_tile_tc16_v4::cbuf(&q).unwrap();
        assert!(fits_cbuf_dqkv(&cq) && !fits_cbuf_ds(&cq));
        // T = 500 (a multiple of 4, not of 64): today's programs take it, the pair does not
        let mut b = a;
        b.t = 500;
        assert!(crate::attn_back_tile0_tc_v4::fits(&b) && !fits_ds(&b));
        let mut bq = q;
        bq.t = 500;
        assert!(crate::attn_back_tile_tc16_v4::fits(&bq) && !fits_dqkv(&bq));
        assert!(!fits_cbuf_ds(
            &crate::attn_back_tile0_tc_v4::cbuf(&b).unwrap()
        ));
        assert!(!fits_cbuf_dqkv(
            &crate::attn_back_tile_tc16_v4::cbuf(&bq).unwrap()
        ));
        // T436d: 63.7 MB per layer at #513 lot 6
        assert_eq!(bytes_saved(&a), 21_233_664 + 42_467_328);
    }
}
