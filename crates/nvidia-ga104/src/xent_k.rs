//! C-183 G2 step (b) — the loss of the **patch phase** (Kronos `pierdere_bucati`), `tools/nak/xent_k.comp` compiled by
//! Mesa NAK 25.0.7 for SM 8.6: [`crate::xent`]'s loop (256 threads, one block per row, the same reductions) with
//! **K ≤ 4 targets per row** read straight from the windows — row b·n + i (block (i, b), grid [n, B]) takes patch i + 1
//! of text b, `windows[(b·(n+1) + i + 1)·K + j]`:
//!
//! `d[k] = ffma.ftz(−c_k, inv_k, e^(z−m)·(1/s))·scale` where c_k > 0 (c_k = how many targets are k), else
//! `e^(z−m)·(1/s)·scale`; `loss_r = (Σ_j (ln s + m − z[t_j]))·inv_k` (NaN when a target ≥ V).
//!
//! `exp`, `log` and `1/s` are the board's approximate `MUFU`; the CPU model (`gpu_compute::layer::xent_k_gpu256`)
//! follows the order of the code, the oracle is `gpu_compute::train::softmax_xent_k`. Tested **only in SIMULARE** (T422).

use crate::qmd::{MAX_SHARED_BYTES, SharedMemory};

/// `tools/nak/out/xent_k.sm86.sass` (Mesa NAK 25.0.7, SM 8.6).
pub const XENT_K: &[u8] = include_bytes!("../../../tools/nak/out/xent_k.sm86.sass");
/// SHA-256 of [`XENT_K`] (checked by a test; written in the note).
pub const XENT_K_SHA256: &str = "20167552d52778e8dcc7e2bdec530eb3b8a531399d7b60e5022d7fe532810bc4";
/// Registers per thread (NAK dump `xent_k.sm86.txt`).
pub const REGISTERS: u32 = 20;
/// Threads per block: 256 (8 warps); one block per row.
pub const BLOCK: [u32; 3] = [256, 1, 1];
/// Shared memory: the 8 warp results (`parts`); one barrier (as `xent`).
pub const SHARED: SharedMemory = SharedMemory {
    bytes: 8 * 4,
    max_bytes: MAX_SHARED_BYTES,
    barriers: 1,
};
/// Bytes of constant buffer 0 the program reads (push constants end at 0x5c).
pub const CBUF_BYTES: usize = 0x5c;
/// The most targets per row the program takes (Kronos: K = 4).
pub const MAX_K: u32 = 4;

/// One launch: GPU virtual addresses and the shape.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Args {
    /// `[B·n, v]` f32.
    pub logits: u64,
    /// `[B, (n+1)·K]` u32: the windows (the targets are read from them; each < v, checked by the driver).
    pub windows: u64,
    /// `[B·n, v]` f32, written.
    pub dlogits: u64,
    /// `[B·n]` f32, written: the mean over the row's K targets.
    pub loss: u64,
    pub batch: u32,
    pub n: u32,
    pub v: u32,
    pub k: u32,
    /// `1/(B·n)` for the gradient of the mean loss.
    pub scale: f32,
}

impl Args {
    /// 1/K as the program multiplies by it (exact for K a power of two).
    pub fn inv_k(&self) -> f32 {
        1.0 / self.k as f32
    }

    /// Constant buffer 0 as NVK lays it out for this program (NAK dump): the workgroup base at 0x0/0x4 (left 0),
    /// logits/windows/dlogits/loss at 0x28/0x30/0x38/0x40, v at 0x48, scale at 0x4c, n at 0x50, K at 0x54, inv_k at
    /// 0x58. `None` for an empty launch, K > [`MAX_K`], n or B past the grid's limit, a missing address or a scale
    /// that is not a finite number.
    pub fn cbuf(&self) -> Option<[u8; CBUF_BYTES]> {
        if self.batch == 0
            || self.n == 0
            || self.v == 0
            || self.k == 0
            || self.k > MAX_K
            || self.batch > 65_535
            || self.n > 0x7fff_ffff
            || !self.scale.is_finite()
            || [self.logits, self.windows, self.dlogits, self.loss].contains(&0)
        {
            return None;
        }
        let mut cb = [0u8; CBUF_BYTES];
        for (off, va) in [
            (0x28, self.logits),
            (0x30, self.windows),
            (0x38, self.dlogits),
            (0x40, self.loss),
        ] {
            cb[off..off + 8].copy_from_slice(&va.to_le_bytes());
        }
        cb[0x48..0x4c].copy_from_slice(&self.v.to_le_bytes());
        cb[0x4c..0x50].copy_from_slice(&self.scale.to_bits().to_le_bytes());
        cb[0x50..0x54].copy_from_slice(&self.n.to_le_bytes());
        cb[0x54..0x58].copy_from_slice(&self.k.to_le_bytes());
        cb[0x58..0x5c].copy_from_slice(&self.inv_k().to_bits().to_le_bytes());
        Some(cb)
    }

    /// The grid: [n, B, 1] (row b·n + i from the block, no division).
    pub fn grid(&self) -> [u32; 3] {
        [self.n, self.batch, 1]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cbuf_layout_and_refusals() {
        let a = Args {
            logits: 0x1000,
            windows: 0x2000,
            dlogits: 0x3000,
            loss: 0x4000,
            batch: 6,
            n: 128,
            v: 16384,
            k: 4,
            scale: 1.0 / 768.0,
        };
        let cb = a.cbuf().unwrap();
        let rd32 = |o: usize| u32::from_le_bytes(cb[o..o + 4].try_into().unwrap());
        assert_eq!(&cb[0x30..0x38], &0x2000u64.to_le_bytes());
        assert_eq!([rd32(0x48), rd32(0x50), rd32(0x54)], [16384, 128, 4]);
        assert_eq!(f32::from_bits(rd32(0x4c)), 1.0 / 768.0);
        assert_eq!(f32::from_bits(rd32(0x58)), 0.25);
        assert!(cb[..0x28].iter().all(|&b| b == 0));
        assert_eq!(a.grid(), [128, 6, 1]);
        for bad in [
            Args { k: 0, ..a },
            Args { k: 5, ..a },
            Args { n: 0, ..a },
            Args { batch: 0, ..a },
            Args { v: 0, ..a },
            Args { windows: 0, ..a },
            Args { loss: 0, ..a },
            Args { batch: 65_536, ..a },
            Args {
                scale: f32::NAN,
                ..a
            },
        ] {
            assert!(bad.cbuf().is_none(), "{bad:?}");
        }
    }
}
