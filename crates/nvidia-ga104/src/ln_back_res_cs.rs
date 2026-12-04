//! C-169 §67 (`docs/C-169_PAS_8BITI_PLAN.md`): [`crate::ln_back_res`] walking a chunk of rows per block, with the
//! LayerNorm column sums (the first pass of [`crate::colsum_part`] with `hat = 1`) made on the way
//! (`tools/nak/ln_back_res_cs.comp`, compiled by Mesa NAK 25.0.7 for SM 8.6, as `ln_back_res` and `colsum_part`).
//!
//! Block g takes rows `g·chunk .. min((g+1)·chunk, rows) − 1` in order and does on each exactly `ln_back_res` (the
//! same thread → column map, the same block sums, the same rounding of dx); thread t also adds, row after row from
//! 0.0, `fma(dy, x̂, ·)` and `dy` for its columns → `p0[g, k]` (dγ part) and `p1[g, k]` (dβ part), the partials of
//! `colsum_part` for the same chunk. In the step it replaces `ln_back_res` + the LayerNorm `colsum_part` right after
//! it (T386a): dy and x are read once, not twice. The CPU model is `gpu_sim::cmdproc::ln_back_res_cs_on_cpu`.
//! Tested **only in SIMULARE** (T386e–g); nothing here has run on the RTX 3070 Ti.

use crate::qmd::{MAX_SHARED_BYTES, SharedMemory};

/// `tools/nak/out/ln_back_res_cs.sm86.sass` (Mesa NAK 25.0.7, SM 8.6).
pub const LN_BACK_RES_CS: &[u8] = include_bytes!("../../../tools/nak/out/ln_back_res_cs.sm86.sass");
/// SHA-256 of [`LN_BACK_RES_CS`] (checked by a test; written in the note).
pub const LN_BACK_RES_CS_SHA256: &str =
    "3d3459dd3b8dbca94ba81571780151f2e3587cca5eda80077fe4b9032b88a314";
/// Registers per thread (NAK dump `ln_back_res_cs.sm86.txt`).
pub const REGISTERS: u32 = 53;
/// Threads per block: 256 (8 warps); one block per chunk of rows.
pub const BLOCK: [u32; 3] = [256, 1, 1];
/// Shared memory: as `ln_back_res` (`parts[16]`); one barrier id (used twice per row).
pub const SHARED: SharedMemory = SharedMemory {
    bytes: 16 * 4,
    max_bytes: MAX_SHARED_BYTES,
    barriers: 1,
};
/// Bytes of constant buffer 0 the program reads (push constants end at 0x80).
pub const CBUF_BYTES: usize = 0x80;
/// Columns one launch can take: three per thread.
pub const MAX_C: u32 = 768;

/// One launch: [`crate::ln_back_res::Args`] plus the two partial-sum outputs and the chunk.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Args {
    /// The `ln_back_res` part (x, dy, γ, μ, rstd, dx, dres, rows, c).
    pub res: crate::ln_back_res::Args,
    /// `[⌈rows/chunk⌉, c]` f32, written: Σ dy·x̂ of each chunk (dγ part), as `colsum_part`'s `p0`.
    pub p0: u64,
    /// `[⌈rows/chunk⌉, c]` f32, written: Σ dy of each chunk (dβ part), as `colsum_part`'s `p1`.
    pub p1: u64,
    /// Rows per block; the chunk of the `colsum_part` it replaces.
    pub chunk: u32,
}

impl Args {
    /// Number of blocks (= chunks): `⌈rows/chunk⌉`.
    pub fn groups(&self) -> u32 {
        if self.chunk == 0 {
            return 0;
        }
        self.res.rows.div_ceil(self.chunk)
    }

    /// Bytes of one partial buffer (`p0` or `p1`).
    pub fn part_bytes(&self) -> u64 {
        4 * u64::from(self.groups()) * u64::from(self.res.c)
    }

    /// Constant buffer 0 (NAK dump): `ln_back_res`'s layout (0x28..0x68), then p0 / p1 at 0x68 / 0x70, rows at 0x78,
    /// chunk at 0x7c. `None` when `ln_back_res` refuses, when c > [`MAX_C`], chunk is 0, an address is 0, or dx / p0
    /// / p1 overlap one another or dy / dres.
    pub fn cbuf(&self) -> Option<[u8; CBUF_BYTES]> {
        let base = self.res.cbuf()?;
        if self.res.c > MAX_C || self.chunk == 0 || self.p0 == 0 || self.p1 == 0 {
            return None;
        }
        let rows_bytes = 4 * u64::from(self.res.rows) * u64::from(self.res.c);
        let pb = self.part_bytes();
        let over = |a: u64, la: u64, b: u64, lb: u64| a < b + lb && b < a + la;
        let r = &self.res;
        if over(r.dx, rows_bytes, r.dres, rows_bytes)
            || over(r.dx, rows_bytes, r.dy, rows_bytes)
            || over(r.dx, rows_bytes, self.p0, pb)
            || over(r.dx, rows_bytes, self.p1, pb)
            || over(self.p0, pb, self.p1, pb)
        {
            return None;
        }
        let mut cb = [0u8; CBUF_BYTES];
        cb[..base.len()].copy_from_slice(&base);
        cb[0x68..0x70].copy_from_slice(&self.p0.to_le_bytes());
        cb[0x70..0x78].copy_from_slice(&self.p1.to_le_bytes());
        cb[0x78..0x7c].copy_from_slice(&self.res.rows.to_le_bytes());
        cb[0x7c..0x80].copy_from_slice(&self.chunk.to_le_bytes());
        Some(cb)
    }

    /// The grid: one block per chunk.
    pub fn grid(&self) -> [u32; 3] {
        [self.groups(), 1, 1]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args() -> Args {
        Args {
            res: crate::ln_back_res::Args {
                x: 0x1000_0000,
                dy: 0x2000_0000,
                gamma: 0x3000_0000,
                mean: 0x3100_0000,
                rstd: 0x3200_0000,
                dx: 0x4000_0000,
                dres: 0x5000_0000,
                rows: 3_072,
                c: 768,
            },
            p0: 0x6000_0000,
            p1: 0x6100_0000,
            chunk: 56,
        }
    }

    #[test]
    fn layout_and_refusals() {
        let a = args();
        assert_eq!(a.grid(), [55, 1, 1]);
        let cb = a.cbuf().unwrap();
        assert_eq!(&cb[..0x68], &a.res.cbuf().unwrap()[..]);
        assert_eq!(u64::from_le_bytes(cb[0x68..0x70].try_into().unwrap()), a.p0);
        assert_eq!(u64::from_le_bytes(cb[0x70..0x78].try_into().unwrap()), a.p1);
        assert_eq!(
            u32::from_le_bytes(cb[0x78..0x7c].try_into().unwrap()),
            3_072
        );
        assert_eq!(u32::from_le_bytes(cb[0x7c..0x80].try_into().unwrap()), 56);
        let mut b = a;
        b.res.c = 769;
        assert!(b.cbuf().is_none());
        let mut b = a;
        b.chunk = 0;
        assert!(b.cbuf().is_none());
        let mut b = a;
        b.p1 = b.p0 + 4;
        assert!(b.cbuf().is_none());
        let mut b = a;
        b.p0 = a.res.dx + 8;
        assert!(b.cbuf().is_none());
        let mut b = a;
        b.p0 = 0;
        assert!(b.cbuf().is_none());
        assert_eq!(LN_BACK_RES_CS.len() % 16, 0);
    }
}
