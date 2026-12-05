//! C-183 G2 step (b) — the input of the **patch phase** (Kronos `model_trepte`, K tokens per patch), F32
//! (`tools/nak/emb_fwd_k.comp`, compiled by Mesa NAK 25.0.7 for SM 8.6):
//!
//! `x[b·n + i, k] = ffma.ftz(Σ_j emb[tok[(b·(n+1) + i)·K + j], k], inv_k, pos[i, k])`, the sum a chain of `fadd.ftz`
//! from 0 in j order.
//!
//! The ids are read straight from the windows (`(n+1)·K` tokens per text; the loss reads the next patch of the same
//! buffer as its targets), so the driver uploads the windows once. Blocks of 64 threads along k, grid [⌈C/64⌉, n, B]
//! (no division on the board; `inv_k` comes from the driver: for K a power of two the product is exact). The CPU model
//! (`gpu_compute::layer::emb_fwd_k_gpu`) is the program bit for bit; the oracle is the patch step's f64 mean
//! (`gpu_compute::train::embed_patch_rows`). The program trusts the ids: the driver checks them before the launch.
//! Tested **only in SIMULARE** (T421).

/// `tools/nak/out/emb_fwd_k.sm86.sass` (Mesa NAK 25.0.7, SM 8.6).
pub const EMB_FWD_K: &[u8] = include_bytes!("../../../tools/nak/out/emb_fwd_k.sm86.sass");
/// SHA-256 of [`EMB_FWD_K`] (checked by a test; written in the note).
pub const EMB_FWD_K_SHA256: &str =
    "c43b8b289ce052ad8ae9261a22689827e956c6ebb28fa2419ae2a32423c8738d";
/// Registers per thread (NAK dump `emb_fwd_k.sm86.txt`).
pub const REGISTERS: u32 = 19;
/// Threads per block: 64.
pub const BLOCK: [u32; 3] = [64, 1, 1];
/// Bytes of constant buffer 0 the program reads (push constants end at 0x58).
pub const CBUF_BYTES: usize = 0x58;

/// One launch: GPU virtual addresses and the shape.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Args {
    /// `[B, (n+1)·K]` u32: the windows (each id < the vocabulary, checked by the driver).
    pub tok: u64,
    /// `[vocab, C]` f32: `emb_token.weight`.
    pub emb: u64,
    /// `[≥ n, C]` f32: `emb_pozitie.weight`.
    pub pos: u64,
    /// `[B·n, C]` f32, written: the residual stream entering layer 0.
    pub x: u64,
    /// B, the number of texts (the grid's z).
    pub batch: u32,
    pub c: u32,
    /// n, the positions per text (the grid's y).
    pub n: u32,
    /// K, the tokens per patch.
    pub k: u32,
}

impl Args {
    /// 1/K as the program multiplies by it (one f32 rounding; exact for K a power of two).
    pub fn inv_k(&self) -> f32 {
        1.0 / self.k as f32
    }

    /// Constant buffer 0 as NVK lays it out for this program (NAK dump): the workgroup base at 0x0/0x4/0x8 (left 0),
    /// tok/emb/pos/x at 0x28/0x30/0x38/0x40, C at 0x48, n at 0x4c, K at 0x50, inv_k at 0x54. B is only the grid's z.
    /// `None` for an empty shape, n or B past the grid's limit, or a missing address.
    pub fn cbuf(&self) -> Option<[u8; CBUF_BYTES]> {
        if self.c == 0
            || self.n == 0
            || self.k == 0
            || self.batch == 0
            || self.n > 65_535
            || self.batch > 65_535
            || [self.tok, self.emb, self.pos, self.x].contains(&0)
        {
            return None;
        }
        let mut cb = [0u8; CBUF_BYTES];
        for (i, va) in [self.tok, self.emb, self.pos, self.x].iter().enumerate() {
            let off = 0x28 + 8 * i;
            cb[off..off + 8].copy_from_slice(&va.to_le_bytes());
        }
        cb[0x48..0x4c].copy_from_slice(&self.c.to_le_bytes());
        cb[0x4c..0x50].copy_from_slice(&self.n.to_le_bytes());
        cb[0x50..0x54].copy_from_slice(&self.k.to_le_bytes());
        cb[0x54..0x58].copy_from_slice(&self.inv_k().to_bits().to_le_bytes());
        Some(cb)
    }

    /// The grid: [⌈C/64⌉, n, B].
    pub fn grid(&self) -> [u32; 3] {
        [self.c.div_ceil(64), self.n, self.batch]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args() -> Args {
        Args {
            tok: 0x1000,
            emb: 0x2000,
            pos: 0x3000,
            x: 0x4000,
            batch: 6,
            c: 1024,
            n: 128,
            k: 4,
        }
    }

    #[test]
    fn cbuf_layout_and_refusals() {
        let a = args();
        let cb = a.cbuf().unwrap();
        assert_eq!(&cb[0x28..0x30], &0x1000u64.to_le_bytes());
        assert_eq!(&cb[0x40..0x48], &0x4000u64.to_le_bytes());
        assert_eq!(u32::from_le_bytes(cb[0x48..0x4c].try_into().unwrap()), 1024);
        assert_eq!(u32::from_le_bytes(cb[0x4c..0x50].try_into().unwrap()), 128);
        assert_eq!(u32::from_le_bytes(cb[0x50..0x54].try_into().unwrap()), 4);
        assert_eq!(
            f32::from_bits(u32::from_le_bytes(cb[0x54..0x58].try_into().unwrap())),
            0.25
        );
        assert_eq!(a.grid(), [16, 128, 6]);
        for bad in [
            Args { tok: 0, ..a },
            Args { x: 0, ..a },
            Args { c: 0, ..a },
            Args { n: 0, ..a },
            Args { k: 0, ..a },
            Args { batch: 0, ..a },
            Args { n: 65_536, ..a },
            Args { batch: 65_536, ..a },
        ] {
            assert!(bad.cbuf().is_none(), "{bad:?}");
        }
    }
}
