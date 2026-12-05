//! C-183 G2 step (b) — the token-embedding gradient of the **patch phase** (Kronos `model_trepte`, K tokens per
//! patch): `tools/nak/emb_back.comp` compiled with `-DSCALE` by Mesa NAK 25.0.7 for SM 8.6, F32.
//!
//! The same program as [`crate::emb_back`] (segments of rows of dx summed by one thread each, a chain of `fadd.ftz`
//! from 0 in the list's order, no atomics), with one more constant `scale`: the segment's sum `a` is multiplied by it
//! once at the end — `g = a·scale` ([`Mode::Write`]) or `g = g + a·scale` ([`Mode::Add`], on top of the tied head's
//! dW). The patch step's lists (`gpu_compute::layer::EmbSegments::patch_tokens`) hold a row once per occurrence of the
//! token in its input patch; with `scale` = 1/K the sum is `Σ_r dx[r] · c_rs / K`, the derivative of the patch mean
//! (for K a power of two the product is exact while the result is a normal number). The CPU model is
//! `gpu_compute::layer::emb_back_k_gpu` (bit for bit); the oracle is `gpu_compute::train::embed_patch_back_rows`.
//! Tested **only in SIMULARE** (T423).

pub use crate::emb_back::Mode;

/// `tools/nak/out/emb_back_k.sm86.sass` (Mesa NAK 25.0.7, SM 8.6).
pub const EMB_BACK_K: &[u8] = include_bytes!("../../../tools/nak/out/emb_back_k.sm86.sass");
/// SHA-256 of [`EMB_BACK_K`] (checked by a test; written in the note).
pub const EMB_BACK_K_SHA256: &str =
    "fb6030e6b4ddda908c123fbb2fd8aa4ed71878eda711c1b3f9f6da58194494f7";
/// Registers per thread (NAK dump `emb_back_k.sm86.txt`).
pub const REGISTERS: u32 = 19;
/// Threads per block: 64.
pub const BLOCK: [u32; 3] = [64, 1, 1];
/// Bytes of constant buffer 0 the program reads (push constants end at 0x5c).
pub const CBUF_BYTES: usize = 0x5c;

/// One launch: GPU virtual addresses, the number of segments S, the width C and the scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Args {
    /// `[N, C]` f32: the gradient of the residual stream entering layer 0.
    pub dx: u64,
    /// `[S + 1]` u32: segment offsets into `rows`.
    pub off: u64,
    /// `[S]` u32: the destination row of each segment (distinct).
    pub dst: u64,
    /// u32: the rows of dx, grouped by segment (a row once per occurrence).
    pub rows: u64,
    /// `[*, C]` f32, read (in [`Mode::Add`]) and written: the gradient of the table.
    pub g: u64,
    /// S, the number of segments (the grid's y).
    pub segments: u32,
    pub c: u32,
    pub mode: Mode,
    /// The factor of every segment's sum (1/K for the patch phase). Finite and non-zero.
    pub scale: f32,
}

impl Args {
    /// Constant buffer 0 as NVK lays it out for this program (NAK dump): the workgroup base at 0x0/0x4 (left 0),
    /// dx/off/dst/rows/g at 0x28/0x30/0x38/0x40/0x48, C at 0x50, the mode at 0x54 (0 write, 1 add), the scale at
    /// 0x58. `None` for an empty launch, S past the grid's limit, a missing address or a scale that is 0 or not finite.
    pub fn cbuf(&self) -> Option<[u8; CBUF_BYTES]> {
        if !self.scale.is_finite() || self.scale == 0.0 {
            return None;
        }
        let base = crate::emb_back::Args {
            dx: self.dx,
            off: self.off,
            dst: self.dst,
            rows: self.rows,
            g: self.g,
            segments: self.segments,
            c: self.c,
            mode: self.mode,
        }
        .cbuf()?;
        let mut cb = [0u8; CBUF_BYTES];
        cb[..base.len()].copy_from_slice(&base);
        cb[0x58..0x5c].copy_from_slice(&self.scale.to_bits().to_le_bytes());
        Some(cb)
    }

    /// The grid: [⌈C/64⌉, S, 1].
    pub fn grid(&self) -> [u32; 3] {
        [self.c.div_ceil(64), self.segments, 1]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args() -> Args {
        Args {
            dx: 0x1000,
            off: 0x2000,
            dst: 0x3000,
            rows: 0x4000,
            g: 0x5000,
            segments: 300,
            c: 1024,
            mode: Mode::Add,
            scale: 0.25,
        }
    }

    #[test]
    fn cbuf_layout_and_refusals() {
        let a = args();
        let cb = a.cbuf().unwrap();
        assert_eq!(&cb[0x28..0x30], &0x1000u64.to_le_bytes());
        assert_eq!(&cb[0x48..0x50], &0x5000u64.to_le_bytes());
        assert_eq!(u32::from_le_bytes(cb[0x50..0x54].try_into().unwrap()), 1024);
        assert_eq!(u32::from_le_bytes(cb[0x54..0x58].try_into().unwrap()), 1);
        assert_eq!(
            f32::from_bits(u32::from_le_bytes(cb[0x58..0x5c].try_into().unwrap())),
            0.25
        );
        assert_eq!(a.grid(), [16, 300, 1]);
        // The first 0x58 bytes are emb_back's own layout.
        let plain = crate::emb_back::Args {
            dx: a.dx,
            off: a.off,
            dst: a.dst,
            rows: a.rows,
            g: a.g,
            segments: a.segments,
            c: a.c,
            mode: a.mode,
        };
        assert_eq!(&cb[..0x58], &plain.cbuf().unwrap()[..]);
        for bad in [
            Args { dx: 0, ..a },
            Args { g: 0, ..a },
            Args { c: 0, ..a },
            Args { segments: 0, ..a },
            Args {
                segments: 65_536,
                ..a
            },
            Args { scale: 0.0, ..a },
            Args {
                scale: f32::NAN,
                ..a
            },
            Args {
                scale: f32::INFINITY,
                ..a
            },
        ] {
            assert!(bad.cbuf().is_none(), "{bad:?}");
        }
    }
}
