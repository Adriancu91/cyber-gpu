//! C-168 v10 phase F3a (`docs/C-168_V10_F16_PROPUNERE.md` §11, session 317): the binary16 copy of an f32 buffer,
//! `dst[i] = f16(src[i])`, converted to nearest, ties to even — the conversion `mm_tc` / v9 apply to their operands
//! (`f16vec4(vec4)`), so `mm_tc_v10*` on the copy gives the bits `mm_tc` gives on the original
//! ([`crate::mm_tc_v10::to_f16`] is the CPU oracle). `tools/nak/f16_copy.comp`, second NAK tool (Mesa 26.3.1, SM 8.6):
//! 8 numbers per thread (two 128-bit loads, one 128-bit store), blocks of 256, no shared memory.
//!
//! Where it is used (F3b): once at start (the weights' copies must exist before the first forward) and after
//! `opt_step` on the pieces the 13 `_nt` products read (`W_qkv` of every layer, the token table). The CPU model is
//! `gpu_sim::cmdproc::f16_copy_on_cpu`. Tested **only in SIMULARE** (T330); nothing here has run on a board.

use crate::qmd::{MAX_SHARED_BYTES, SharedMemory};

/// `tools/nak/out2/f16_copy.sm86.sass`.
pub const F16_COPY: &[u8] = include_bytes!("../../../tools/nak/out2/f16_copy.sm86.sass");
/// SHA-256 of [`F16_COPY`] (checked by a test; written in the note).
pub const F16_COPY_SHA256: &str =
    "e65b91af723b1ef56573b55162a17dc3ab67047322cf5c9a4e44ba40b654268d";
/// Registers per thread (NAK dump `f16_copy.sm86.txt`).
pub const REGISTERS: u32 = 24;
/// Threads per block.
pub const BLOCK: [u32; 3] = [256, 1, 1];
/// Numbers converted by one thread.
pub const PER_THREAD: u32 = 8;
/// No shared memory, no barrier.
pub const SHARED: SharedMemory = SharedMemory {
    bytes: 0,
    max_bytes: MAX_SHARED_BYTES,
    barriers: 0,
};
/// Bytes of constant buffer 0 (NVK 26.3.1 puts the push constants at 0x700, as `mm_tc`).
pub const CBUF_BYTES: usize = crate::mm_tc::CBUF_BYTES;
/// Where the push constants start in constant buffer 0.
pub const PUSH_BASE: usize = crate::mm_tc::PUSH_BASE;
/// The longest copy one launch takes: grid x ≤ 65 535 blocks of 256 threads × 8 numbers.
pub const MAX_N: u32 = 65_535 * 256 * PER_THREAD;

/// One launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Args {
    /// `[n]` f32, read. At 16 bytes.
    pub src: u64,
    /// `[n]` binary16, written. At 16 bytes, apart from `src`.
    pub dst: u64,
    /// Numbers to convert: non-zero, a multiple of [`PER_THREAD`], at most [`MAX_N`].
    pub n: u32,
}

impl Args {
    /// What the program takes (see the fields).
    pub fn fits(&self) -> bool {
        let (src, dst, n) = (self.src, self.dst, u64::from(self.n));
        self.n != 0
            && self.n.is_multiple_of(PER_THREAD)
            && self.n <= MAX_N
            && src != 0
            && dst != 0
            && src.is_multiple_of(16)
            && dst.is_multiple_of(16)
            && !(src < dst.saturating_add(2 * n) && dst < src.saturating_add(4 * n))
    }

    /// Constant buffer 0 (NAK dump): src at 0x700, dst at 0x708, n / 8 at 0x710. `None` when [`Self::fits`] says no.
    pub fn cbuf(&self) -> Option<[u8; CBUF_BYTES]> {
        if !self.fits() {
            return None;
        }
        let mut cb = [0u8; CBUF_BYTES];
        cb[PUSH_BASE..PUSH_BASE + 8].copy_from_slice(&self.src.to_le_bytes());
        cb[PUSH_BASE + 8..PUSH_BASE + 16].copy_from_slice(&self.dst.to_le_bytes());
        cb[PUSH_BASE + 16..PUSH_BASE + 20].copy_from_slice(&(self.n / PER_THREAD).to_le_bytes());
        Some(cb)
    }

    /// The grid: ⌈(n / 8) / 256⌉ blocks.
    pub fn grid(&self) -> [u32; 3] {
        [(self.n / PER_THREAD).div_ceil(BLOCK[0]), 1, 1]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sha256::digest as sha256;

    #[test]
    fn f16_copy_is_the_compiled_one() {
        let hex: alloc::string::String = sha256(F16_COPY)
            .iter()
            .map(|b| alloc::format!("{b:02x}"))
            .collect();
        assert_eq!(hex, F16_COPY_SHA256);
        assert_eq!(F16_COPY.len() % 16, 0);
    }

    #[test]
    fn f16_copy_constants_and_refusals() {
        let a = Args {
            src: 0x1000_0000,
            dst: 0x2000_0000,
            n: 768 * 2304,
        };
        let cb = a.cbuf().unwrap();
        assert_eq!(&cb[0x700..0x708], &0x1000_0000u64.to_le_bytes());
        assert_eq!(&cb[0x708..0x710], &0x2000_0000u64.to_le_bytes());
        assert_eq!(&cb[0x710..0x714], &(768u32 * 2304 / 8).to_le_bytes());
        assert_eq!(a.grid(), [864, 1, 1]);
        assert_eq!(Args { n: 8, ..a }.grid(), [1, 1, 1]);
        assert_eq!(Args { n: 2056, ..a }.grid(), [2, 1, 1]);
        // the token table in one launch
        assert!(
            Args {
                n: 16384 * 768,
                ..a
            }
            .fits()
        );
        assert!(
            Args {
                n: MAX_N,
                dst: 0x1_0000_0000,
                ..a
            }
            .fits()
        );
        for bad in [
            Args { n: 0, ..a },
            Args { n: 12, ..a },
            Args { n: MAX_N + 8, ..a },
            Args { src: 0, ..a },
            Args { dst: 0, ..a },
            Args {
                src: 0x1000_0008,
                ..a
            },
            Args {
                dst: 0x2000_0004,
                ..a
            },
            // dst inside src, src inside dst
            Args {
                dst: 0x1000_0000 + 4096,
                ..a
            },
            Args {
                src: 0x2000_0000 + 16,
                ..a
            },
        ] {
            assert!(!bad.fits(), "{bad:?}");
            assert_eq!(bad.cbuf(), None);
        }
        // touching is fine: dst right after src
        assert!(
            Args {
                dst: 0x1000_0000 + 4 * 768 * 2304,
                ..a
            }
            .fits()
        );
    }
}
