//! C-183 G2, the `--pas-q8` chain on patches (`docs/C-183_G2_FAZA_PE_BUCATI.md` §5.11, session 397): the patch
//! phase's loss ([`crate::xent_k`], K ≤ 4 targets per row read from the windows) that writes the loss and **only** the
//! binary16 copy of its gradient — the f32 `dlogits` is not written. It is to `xent_k` what [`crate::xent_o16`] is to
//! [`crate::xent`]: on the production chain (the f16 head, `v10_head` with cap-dX) nothing reads `dlogits` f32.
//!
//! `tools/nak/xent_k.comp` with `-DH16 -DO16`, compiled by Mesa NAK 25.0.7 for SM 8.6 (the compiler of
//! [`crate::xent_k::XENT_K`], whose bytes the `#ifdef` leaves unchanged). The constants are `xent_k`'s (0x5c bytes,
//! `dlogits` at 0x38 kept but unused) + `dl16` at 0x60. `d[k]` is `xent_k`'s number, rounded once to binary16 (to
//! nearest, ties to even).
//!
//! The CPU model is `gpu_sim::cmdproc::xent_ko16_on_cpu`. Tested **only in SIMULARE** (T427); nothing here has run on
//! a board.

use crate::xent_k as xk;

/// `tools/nak/out/xent_ko16.sm86.sass` (Mesa NAK 25.0.7, SM 8.6).
pub const XENT_KO16: &[u8] = include_bytes!("../../../tools/nak/out/xent_ko16.sm86.sass");
/// SHA-256 of [`XENT_KO16`] (checked by a test; written in the note).
pub const XENT_KO16_SHA256: &str =
    "f7eb44a6be98f8cf6c30665dea4cce2c2fe8c8320637fccab8cb1f17c9ed23b1";
/// Registers per thread (NAK dump `xent_ko16.sm86.txt`).
pub const REGISTERS: u32 = 20;
/// Threads per block: 256, one block per row (as `xent_k`).
pub const BLOCK: [u32; 3] = xk::BLOCK;
/// Shared memory: the 8 warp results, one barrier (as `xent_k`).
pub const SHARED: crate::qmd::SharedMemory = xk::SHARED;
/// Where `dl16` sits in constant buffer 0 (after `inv_k` at 0x58, 8-byte aligned; NAK dump).
pub const DL16_OFF: usize = 0x60;
/// Bytes of constant buffer 0 the program reads.
pub const CBUF_BYTES: usize = DL16_OFF + 8;

const _: () = assert!(DL16_OFF >= xk::CBUF_BYTES);

fn overlap(a: u64, al: u64, b: u64, bl: u64) -> bool {
    a < b.saturating_add(bl) && b < a.saturating_add(al)
}

/// One launch: the patch loss ([`xk::Args`]; its `dlogits` stays in the constants, unwritten) + the copy at `dl16`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Args {
    pub xent: xk::Args,
    /// `[B·n, v]` f16, written. Even, non-zero, apart from logits / windows / dlogits / loss.
    pub dl16: u64,
}

impl Args {
    /// Bytes of the copy.
    pub fn copy_bytes(&self) -> u64 {
        let x = &self.xent;
        2 * u64::from(x.batch) * u64::from(x.n) * u64::from(x.v)
    }

    /// What the driver lets through: `xent_k`'s own checks; `dl16` non-zero and even; the copy not over logits,
    /// windows, dlogits or loss.
    pub fn fits(&self) -> bool {
        let x = &self.xent;
        if x.cbuf().is_none() || self.dl16 == 0 || !self.dl16.is_multiple_of(2) {
            return false;
        }
        let rows = u64::from(x.batch) * u64::from(x.n);
        let n = rows * u64::from(x.v);
        let win = 4 * u64::from(x.batch) * (u64::from(x.n) + 1) * u64::from(x.k);
        let busy = [
            (x.logits, 4 * n),
            (x.windows, win),
            (x.dlogits, 4 * n),
            (x.loss, 4 * rows),
        ];
        !busy
            .iter()
            .any(|&(a, l)| overlap(a, l, self.dl16, self.copy_bytes()))
    }

    /// Constant buffer 0: [`xk::Args::cbuf`] + `dl16` at [`DL16_OFF`]. `None` when [`Self::fits`] says no.
    pub fn cbuf(&self) -> Option<[u8; CBUF_BYTES]> {
        if !self.fits() {
            return None;
        }
        let base = self.xent.cbuf()?;
        let mut cb = [0u8; CBUF_BYTES];
        cb[..xk::CBUF_BYTES].copy_from_slice(&base);
        cb[DL16_OFF..DL16_OFF + 8].copy_from_slice(&self.dl16.to_le_bytes());
        Some(cb)
    }

    /// The grid: [n, B, 1] (as `xent_k`).
    pub fn grid(&self) -> [u32; 3] {
        self.xent.grid()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sha256::digest as sha256;

    #[test]
    fn xent_ko16_is_the_compiled_one() {
        let hex: alloc::string::String = sha256(XENT_KO16)
            .iter()
            .map(|b| alloc::format!("{b:02x}"))
            .collect();
        assert_eq!(hex, XENT_KO16_SHA256);
        assert_eq!(XENT_KO16.len() % 16, 0);
        assert_ne!(XENT_KO16, xk::XENT_K);
    }

    #[test]
    fn cbuf_is_xent_k_plus_dl16_and_refusals() {
        let x = xk::Args {
            logits: 0x1000_0000,
            windows: 0x2000_0000,
            dlogits: 0x3000_0000,
            loss: 0x4000_0000,
            batch: 6,
            n: 128,
            v: 16384,
            k: 4,
            scale: 1.0 / 768.0,
        };
        let a = Args {
            xent: x,
            dl16: 0x5000_0000,
        };
        let cb = a.cbuf().unwrap();
        assert_eq!(cb[..xk::CBUF_BYTES], x.cbuf().unwrap()[..]);
        assert!(cb[xk::CBUF_BYTES..DL16_OFF].iter().all(|&b| b == 0));
        assert_eq!(&cb[DL16_OFF..], &0x5000_0000u64.to_le_bytes());
        assert_eq!(a.grid(), [128, 6, 1]);
        assert_eq!(a.copy_bytes(), 2 * 768 * 16384);
        // H5: dl16 0 / odd / over logits, windows, dlogits, loss; xent_k's own refusals.
        let win_end = 0x2000_0000 + 4 * 6 * 129 * 4;
        for dl16 in [
            0,
            0x5000_0001,
            0x1000_0000 + 2,
            win_end - 2,
            0x3000_0000 - 2,
            0x4000_0000,
        ] {
            assert!(Args { xent: x, dl16 }.cbuf().is_none(), "{dl16:#x}");
        }
        assert!(
            Args {
                xent: x,
                dl16: win_end
            }
            .cbuf()
            .is_some()
        );
        assert!(
            Args {
                xent: xk::Args { k: 5, ..x },
                dl16: 0x5000_0000
            }
            .cbuf()
            .is_none()
        );
    }
}
