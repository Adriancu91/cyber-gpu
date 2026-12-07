//! C-173 F, step F-c (`docs/C-173_ATENTIA_PROPRIE_PLAN.md` §13 and §16; plan and predictions F-1…F-7 pushed before any
//! code, `2ffebeb`; Adrian's "Da flash", hub `DECIZII.md` 7 Dec 2026 13:15; session 432): **D = Σ_e f16(dO)·O** per row
//! of a head (`tools/nak/attn_dsum.comp`, Mesa NAK 26.3.1, SM 8.6) — the "row sum" FlashAttention's backward pass uses
//! instead of today's `dot` = Σ_j P·dP (P is not kept with F7). An `ffma` chain over the head's 64 columns, e ascending,
//! dO rounded to binary16 as the products see it: the CPU oracle is `gpu_compute::attn_flash::dsum` (T441).
//!
//! One block of 256 threads per (64-row tile, head, sequence): grid (T / 64, H, B). The block loads its 64 rows of dO and
//! O coalesced into shared memory (dO as f16 halves, O as f32, rows padded by one word), then threads 0…63 walk one row
//! each. Arguments at 0x700 (the place of the other tensor-core-era programs): `dout`, `att`, `dsum` (64-bit), t, c,
//! heads, 0. Tested **only in SIMULARE** (T445). Nothing here has run on the board.

use crate::qmd::{ComputeQmd, MAX_SHARED_BYTES, SharedMemory};

/// `tools/nak/out2/attn_dsum.sm86.sass` (Mesa NAK 26.3.1, SM 8.6).
pub const ATTN_DSUM: &[u8] = include_bytes!("../../../tools/nak/out2/attn_dsum.sm86.sass");
/// SHA-256 of [`ATTN_DSUM`] (`sh tools/nak/build2.sh attn_dsum`; checked by a test).
pub const ATTN_DSUM_SHA256: &str =
    "7ce94da4cd35e0a4927036a10e486ad61b9b0ed8c3fc1618d23933e0126883b5";
/// Registers per thread (NAK dump `attn_dsum.sm86.txt`).
pub const REGISTERS: u32 = 48;
/// Threads per block.
pub const BLOCK: [u32; 3] = [256, 1, 1];
/// Shared memory: dO 64 rows × 33 words + O 64 rows × 65 words = 25 088 bytes, one barrier.
pub const SHARED: SharedMemory = SharedMemory {
    bytes: (64 * 33 + 64 * 65) * 4,
    max_bytes: MAX_SHARED_BYTES,
    barriers: 1,
};
/// Where NVK 26.3.1 puts the push constants in cbuf 0.
pub const PUSH_BASE: usize = 0x700;
/// The arguments: 3 addresses + t, c, heads, 0.
pub const PUSH_BYTES: usize = 40;
/// Size of constant buffer 0 (as the other tensor-core-era programs).
pub const CBUF_BYTES: usize = 0x800;
/// The head width the program takes.
pub const D: u32 = 64;

const _: () = assert!(PUSH_BASE + PUSH_BYTES <= CBUF_BYTES);

/// One launch: D[b, h, t] for the whole attention of one layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Args {
    /// dO = d(att) [B·T, C] f32.
    pub dout: u64,
    /// O = att [B·T, C] f32 (what `attn_fwd_fa` wrote).
    pub att: u64,
    /// D [B, H, T] f32 (written).
    pub dsum: u64,
    pub batch: u32,
    pub t: u32,
    pub c: u32,
    pub heads: u32,
}

/// Bytes of D: B·H·T floats.
pub fn dsum_bytes(a: &Args) -> u64 {
    4 * u64::from(a.batch) * u64::from(a.heads) * u64::from(a.t)
}

/// May the program run this launch? d = C / H = 64, T a non-zero multiple of 64, B ≥ 1, the three addresses non-zero
/// multiples of 16, D not overlapping dO or O, and no size overflowing.
pub fn fits(a: &Args) -> bool {
    if a.heads == 0
        || a.c != D * a.heads
        || a.t == 0
        || !a.t.is_multiple_of(64)
        || a.batch == 0
        || [a.dout, a.att, a.dsum]
            .iter()
            .any(|&x| x == 0 || !x.is_multiple_of(16))
    {
        return false;
    }
    let rows = u64::from(a.batch) * u64::from(a.t);
    let Some(io) = rows.checked_mul(4 * u64::from(a.c)) else {
        return false;
    };
    let Some(end) = a.dsum.checked_add(dsum_bytes(a)) else {
        return false;
    };
    let over = |x: u64, len: u64| a.dsum < x.saturating_add(len) && x < end;
    !(over(a.dout, io) || over(a.att, io))
}

/// Constant buffer 0: zero up to 0x700, then dout, att, dsum, t, c, heads, 0. `None` unless [`fits`].
pub fn cbuf(a: &Args) -> Option<[u8; CBUF_BYTES]> {
    if !fits(a) {
        return None;
    }
    let mut cb = [0u8; CBUF_BYTES];
    let b = PUSH_BASE;
    cb[b..b + 8].copy_from_slice(&a.dout.to_le_bytes());
    cb[b + 8..b + 16].copy_from_slice(&a.att.to_le_bytes());
    cb[b + 16..b + 24].copy_from_slice(&a.dsum.to_le_bytes());
    cb[b + 24..b + 28].copy_from_slice(&a.t.to_le_bytes());
    cb[b + 28..b + 32].copy_from_slice(&a.c.to_le_bytes());
    cb[b + 32..b + 36].copy_from_slice(&a.heads.to_le_bytes());
    Some(cb)
}

/// The grid: (T / 64, H, B).
pub fn grid(a: &Args) -> [u32; 3] {
    [a.t / 64, a.heads, a.batch]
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

    const DUMP: &str = include_str!("../../../tools/nak/out2/attn_dsum.sm86.txt");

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
            dout: 0x10_0000,
            att: 0x4000_0000,
            dsum: 0x8000_0000,
            batch: 6,
            t: 512,
            c: 768,
            heads: 12,
        }
    }

    #[test]
    fn bytes_match_the_written_checksum() {
        assert_eq!(hex(&sha256(ATTN_DSUM)), ATTN_DSUM_SHA256);
        assert_eq!(ATTN_DSUM.len() % 16, 0);
    }

    /// F-4 for `attn_dsum`: 0 local memory, 0 spills, the shared size above; the chain is one `fmul.ftz` (NAK turned
    /// fma(a, b, 0) into a multiply: the same value but for the sign of an exact zero — the oracle does the same) and
    /// 63 `ffma`, 8 loads of 128 bits, one 32-bit store; the arguments read only at 0x700..0x720.
    #[test]
    fn f4_the_listing() {
        assert!(DUMP.contains(&alloc::format!("Num GPRs: {REGISTERS}\n")));
        assert!(DUMP.contains("SLM size: 0\n"));
        assert!(DUMP.contains("Spills to mem: 0\n"));
        assert!(DUMP.contains(&alloc::format!("Shared size: {}\n", SHARED.bytes)));
        let n = |op: &str| DUMP.matches(op).count();
        assert_eq!(n("ffma"), 63);
        assert_eq!(n("fmul"), 1);
        assert_eq!(n("ld.global.a64.constant.b128"), 8);
        assert_eq!(n("st.global.a64.strong.gpu.b32"), 1);
        assert_eq!(n("st.global"), 1);
        assert_eq!(n("hmma"), 0);
        for part in DUMP.split("c[0x0][").skip(1) {
            let off = part.trim_start_matches('+').split(']').next().unwrap();
            let v = u32::from_str_radix(off.trim_start_matches("0x"), 16).unwrap();
            assert!(v < 0x10 || (0x700..=0x720).contains(&v), "{off}");
        }
    }

    #[test]
    fn the_rule_and_the_arguments() {
        let a = a513();
        assert!(fits(&a));
        let cb = cbuf(&a).unwrap();
        assert_eq!(&cb[0x700..0x708], &a.dout.to_le_bytes());
        assert_eq!(&cb[0x718..0x71c], &512u32.to_le_bytes());
        assert_eq!(&cb[0x720..0x724], &12u32.to_le_bytes());
        assert!(cb[..0x700].iter().all(|&x| x == 0));
        assert_eq!(grid(&a), [8, 12, 6]);
        // #513 lot 6, one layer: D = 6·12·512·4 = 147 456 bytes
        assert_eq!(dsum_bytes(&a), 147_456);
        for bad in [
            Args {
                dsum: a.dsum + 4,
                ..a
            },
            Args { t: 96, ..a },
            Args { c: 720, ..a },
            Args { batch: 0, ..a },
            Args {
                dsum: a.att + 16,
                ..a
            },
            Args { dsum: 0, ..a },
        ] {
            assert!(!fits(&bad) && cbuf(&bad).is_none(), "{bad:?}");
        }
        let q = qmd(&a, 0x100, 0x200, None).unwrap();
        assert_eq!(q.grid, [8, 12, 6]);
        assert!(q.to_bytes_with_shared(&SHARED).is_ok());
    }
}
