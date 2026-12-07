//! C-173 F, step F-c (`docs/C-173_ATENTIA_PROPRIE_PLAN.md` §13 and §16; plan and predictions F-1…F-7 pushed before any
//! code, `2ffebeb`; Adrian's "Da flash", hub `DECIZII.md` 7 Dec 2026 13:15; session 432): the causal attention
//! **backward, FlashAttention style, the key-tile part** (`tools/nak/attn_back_kv_fa.comp`, Mesa NAK 26.3.1, SM 8.6) —
//! per key tile, over the row tiles at or below it: S again, **P rebuilt from lse** (no P read from memory),
//! dS = (P·(dP − D))·scale, dV += Pᵀ·dO, dK += dSᵀ·Q; dS written once in f16 as `attn_back_tile0_tc_h16`'s half rows,
//! which the dQ pass (`attn_back_tile_tc16_v4.comp -DH16`, step F-d) already reads.
//!
//! Block 256, grid (pairs of key tiles, H, B) like `attn_fwd_fa`'s pairs of row tiles. Arguments at 0x700 (64 bytes):
//! qkv, dout, lse, dsum, ds, dqkv, t, c, heads, scale. Shared memory 45 056 bytes (under NVK's 48 KiB); every warp keeps
//! the K / V fragments of its 32 key columns in registers for the whole key tile.
//!
//! **Not the same bits as today's backward pass** (Adrian accepted that): its CPU model is
//! `gpu_compute::attn_flash::back_kv_tile` (the oracle F7, compared with the f64 attention in T441). Tested **only in
//! SIMULARE** (T446). Nothing here has run on the board.

use crate::qmd::{ComputeQmd, MAX_SHARED_BYTES, SharedMemory};

/// `tools/nak/out2/attn_back_kv_fa.sm86.sass` (Mesa NAK 26.3.1, SM 8.6).
pub const ATTN_BACK_KV_FA: &[u8] =
    include_bytes!("../../../tools/nak/out2/attn_back_kv_fa.sm86.sass");
/// SHA-256 of [`ATTN_BACK_KV_FA`] (`sh tools/nak/build2.sh attn_back_kv_fa`; checked by a test).
pub const ATTN_BACK_KV_FA_SHA256: &str =
    "88de7a4c98ffba30d1a0ac366061eed88d13dcae4bf9eef8f86100de5d1ff2cf";
/// Registers per thread (NAK dump `attn_back_kv_fa.sm86.txt`).
pub const REGISTERS: u32 = 255;
/// Threads per block.
pub const BLOCK: [u32; 3] = [256, 1, 1];
/// Shared memory: Q, dO, dS as f16 rows (3 × 64 × 36 words) + one f32 area (64 × 68 words: K at a key tile's start,
/// then S, dP, P; dV / dK at the end) = 45 056 bytes.
pub const SHARED: SharedMemory = SharedMemory {
    bytes: (3 * 64 * 36 + 64 * 68) * 4,
    max_bytes: MAX_SHARED_BYTES,
    barriers: 1,
};
/// Where NVK 26.3.1 puts the push constants in cbuf 0.
pub const PUSH_BASE: usize = 0x700;
/// The arguments: 6 addresses + t, c, heads, scale.
pub const PUSH_BYTES: usize = 64;
/// Size of constant buffer 0.
pub const CBUF_BYTES: usize = 0x800;
/// Blocks per SM: set by the registers (the shared memory would allow 2 in the SM's 100 KiB).
pub const BLOCKS_PER_SM: u32 = 1;

const _: () = assert!(PUSH_BASE + PUSH_BYTES <= CBUF_BYTES);
const _: () = assert!(2 * (SHARED.bytes + 1024) <= 100 * 1024);
const _: () = assert!(SHARED.bytes <= MAX_SHARED_BYTES);
const _: () = assert!(BLOCKS_PER_SM * BLOCK[0] * REGISTERS <= 65_536);

/// One launch: the key-tile part of the backward pass of one layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Args {
    /// qkv [B·T, 3C] f32 (read).
    pub qkv: u64,
    /// dO = d(att) [B·T, C] f32 (read).
    pub dout: u64,
    /// lse [B, H, T] f32 from `attn_fwd_fa` (read).
    pub lse: u64,
    /// D [B, H, T] f32 from `attn_dsum` (read).
    pub dsum: u64,
    /// dS: an f32-sized [B, H, T, T] buffer whose half rows get the f16 dS (written).
    pub ds: u64,
    /// dqkv [B·T, 3C] f32: the dK and dV columns are written.
    pub dqkv: u64,
    pub batch: u32,
    pub t: u32,
    pub c: u32,
    pub heads: u32,
    pub scale: f32,
}

fn sizes(a: &Args) -> Option<(u64, u64, u64, u64)> {
    let rows = u64::from(a.batch).checked_mul(u64::from(a.t))?;
    let c = u64::from(a.c);
    let qkv = rows.checked_mul(12 * c)?;
    let io = rows.checked_mul(4 * c)?;
    let stat = 4 * u64::from(a.batch) * u64::from(a.heads) * u64::from(a.t);
    let ds = stat.checked_mul(u64::from(a.t))?;
    Some((qkv, io, stat, ds))
}

/// Bytes of the dS buffer (f32-sized: B·H·T²·4; the program fills the first half of every 64-float segment of a row).
pub fn ds_bytes(a: &Args) -> Option<u64> {
    sizes(a).map(|s| s.3)
}

/// May the program run this launch? d = C / H = 64, T a non-zero multiple of 64, B ≥ 1, the six addresses non-zero
/// multiples of 16, dS and dqkv (written) overlapping no other buffer, no size overflowing.
pub fn fits(a: &Args) -> bool {
    if a.heads == 0
        || a.c != 64 * a.heads
        || a.t == 0
        || !a.t.is_multiple_of(64)
        || a.batch == 0
        || [a.qkv, a.dout, a.lse, a.dsum, a.ds, a.dqkv]
            .iter()
            .any(|&x| x == 0 || !x.is_multiple_of(16))
    {
        return false;
    }
    let Some((qkv, io, stat, ds)) = sizes(a) else {
        return false;
    };
    let areas = [
        (a.qkv, qkv),
        (a.dout, io),
        (a.lse, stat),
        (a.dsum, stat),
        (a.ds, ds),
        (a.dqkv, qkv),
    ];
    if areas.iter().any(|&(x, n)| x.checked_add(n).is_none()) {
        return false;
    }
    let over = |(x, n): (u64, u64), (y, m): (u64, u64)| x < y + m && y < x + n;
    for (i, &w) in areas.iter().enumerate().skip(4) {
        for (k, &o) in areas.iter().enumerate() {
            if k != i && over(w, o) {
                return false;
            }
        }
    }
    true
}

/// Constant buffer 0: zero up to 0x700, then the 64 bytes of arguments. `None` unless [`fits`].
pub fn cbuf(a: &Args) -> Option<[u8; CBUF_BYTES]> {
    if !fits(a) {
        return None;
    }
    let mut cb = [0u8; CBUF_BYTES];
    let mut o = PUSH_BASE;
    for x in [a.qkv, a.dout, a.lse, a.dsum, a.ds, a.dqkv] {
        cb[o..o + 8].copy_from_slice(&x.to_le_bytes());
        o += 8;
    }
    for x in [a.t, a.c, a.heads, a.scale.to_bits()] {
        cb[o..o + 4].copy_from_slice(&x.to_le_bytes());
        o += 4;
    }
    Some(cb)
}

/// The grid: (pairs of key tiles, H, B).
pub fn grid(a: &Args) -> [u32; 3] {
    [(a.t / 64).div_ceil(2), a.heads, a.batch]
}

/// The QMD inputs of one launch; encode it with [`SHARED`]. `None` unless [`fits`].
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

    const DUMP: &str = include_str!("../../../tools/nak/out2/attn_back_kv_fa.sm86.txt");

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
            qkv: 0x1000_0000,
            dout: 0x2000_0000,
            lse: 0x3000_0000,
            dsum: 0x3100_0000,
            ds: 0x4000_0000,
            dqkv: 0x9000_0000,
            batch: 6,
            t: 512,
            c: 768,
            heads: 12,
            scale: 0.125,
        }
    }

    #[test]
    fn bytes_match_the_written_checksum() {
        assert_eq!(hex(&sha256(ATTN_BACK_KV_FA)), ATTN_BACK_KV_FA_SHA256);
        assert_eq!(ATTN_BACK_KV_FA.len() % 16, 0);
    }

    /// F-4 for `attn_back_kv_fa` (prediction written before: ≤ 168 registers, 0 local memory, 0 spills). MEASURED on
    /// the listing: **255 registers** (prediction MISSED: the kept K / V fragments, 64 registers, and dK / dV, 32, sit
    /// beside S / dP and the loads ahead), 0 local memory, 0 spills — one block per SM. Also: the 4 products per row
    /// tile (S, dP, dV, dK: 4 k-steps × 4 = 16 `hmma` each → 64, written once in the loop body), no `ffma` (no
    /// contraction), 16 `mufu` (the 16 exp2 of a thread's row elements), the arguments read only at 0x700..0x73c.
    #[test]
    fn f4_the_listing() {
        assert_eq!(
            REGISTERS, 255,
            "F-4 (missed): the registers changed, re-read the listing"
        );
        assert_eq!(BLOCKS_PER_SM * BLOCK[0] * REGISTERS, 65_280);
        assert!(DUMP.contains(&alloc::format!("Num GPRs: {REGISTERS}\n")));
        assert!(DUMP.contains("SLM size: 0\n"));
        assert!(DUMP.contains("Spills to mem: 0\n"));
        assert!(DUMP.contains(&alloc::format!("Shared size: {}\n", SHARED.bytes)));
        let n = |op: &str| DUMP.matches(op).count();
        assert_eq!(n("hmma"), 64);
        assert_eq!(n("ffma"), 0);
        assert_eq!(n("mufu"), 16);
        for part in DUMP.split("c[0x0][").skip(1) {
            let off = part.trim_start_matches('+').split(']').next().unwrap();
            let v = u32::from_str_radix(off.trim_start_matches("0x"), 16).unwrap();
            assert!(v < 0x10 || (0x700..=0x73c).contains(&v), "{off}");
        }
    }

    #[test]
    fn the_rule_and_the_arguments() {
        let a = a513();
        assert!(fits(&a));
        let cb = cbuf(&a).unwrap();
        assert_eq!(&cb[0x700..0x708], &a.qkv.to_le_bytes());
        assert_eq!(&cb[0x728..0x730], &a.dqkv.to_le_bytes());
        assert_eq!(&cb[0x730..0x734], &512u32.to_le_bytes());
        assert_eq!(&cb[0x73c..0x740], &0.125f32.to_bits().to_le_bytes());
        assert!(cb[..0x700].iter().all(|&x| x == 0));
        assert_eq!(grid(&a), [4, 12, 6]);
        // #513 lot 6, one layer: the dS buffer is f32-sized, 75.5 MB (the F7 arena of T440b counted half of it: F-d)
        assert_eq!(ds_bytes(&a), Some(75_497_472));
        for bad in [
            Args { ds: a.ds + 4, ..a },
            Args { t: 96, ..a },
            Args { c: 720, ..a },
            Args { batch: 0, ..a },
            Args {
                dqkv: a.qkv + 16,
                ..a
            },
            Args { ds: a.dout, ..a },
            Args { lse: 0, ..a },
        ] {
            assert!(!fits(&bad) && cbuf(&bad).is_none(), "{bad:?}");
        }
        let q = qmd(&a, 0x100, 0x200, None).unwrap();
        assert_eq!(q.grid, [4, 12, 6]);
        assert!(q.to_bytes_with_shared(&SHARED).is_ok());
    }
}
