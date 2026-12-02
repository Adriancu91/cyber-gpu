//! C-168 v10 phase **F4d** (`docs/C-168_V10_F16_PROPUNERE.md` §24, session 333): the cross-entropy launch that also
//! writes the binary16 copy of its gradient `dlogits` — the copy the tied head's backward products read on v10
//! ([`crate::v10_head`]) — so the step no longer needs the separate `f16_copy` launch F4c-a inserts after `eroarea`.
//!
//! `tools/nak/xent.comp` with `-DH16`, compiled by the **first** NAK tool (Mesa 25.0.7, the compiler of
//! [`crate::xent::XENT`]): the loss and `dlogits` are [`crate::xent`]'s (same constants up to 0x50); one field is
//! added at the end — `dl16` (0x50). Every `d = p·scale` the program writes in f32 it also writes as `f16(d)` (to
//! nearest, ties to even — the conversion of [`crate::mm_tc_v10::to_f16`] and of [`crate::f16_copy`]) at
//! `dl16 + 2·(row·v + k)`.
//!
//! The CPU model is `gpu_sim::cmdproc::xent_h16_on_cpu`. Tested **only in SIMULARE** (T345); nothing here has run on
//! a board.

use crate::xent as xe;

/// `tools/nak/out/xent_h16.sm86.sass` (Mesa NAK 25.0.7, SM 8.6).
pub const XENT_H16: &[u8] = include_bytes!("../../../tools/nak/out/xent_h16.sm86.sass");
/// SHA-256 of [`XENT_H16`] (checked by a test; written in the note).
pub const XENT_H16_SHA256: &str =
    "a232ea2170f4eaa1d3ee891782ace780f5c236a85be594d0e88c614481ccdf55";
/// Registers per thread (NAK dump `xent_h16.sm86.txt`).
pub const REGISTERS: u32 = 19;
/// Threads per block: 256, one block per row (as `xent`).
pub const BLOCK: [u32; 3] = xe::BLOCK;
/// Shared memory: the 8 warp results, one barrier (as `xent`).
pub const SHARED: crate::qmd::SharedMemory = xe::SHARED;
/// Where the copy's address sits in constant buffer 0.
pub const DL16_OFF: usize = xe::CBUF_BYTES;
/// Bytes of constant buffer 0 the program reads.
pub const CBUF_BYTES: usize = DL16_OFF + 8;

fn overlap(a: u64, al: u64, b: u64, bl: u64) -> bool {
    al != 0 && bl != 0 && a < b.saturating_add(bl) && b < a.saturating_add(al)
}

/// One launch: the cross-entropy ([`xe::Args`]) + the copy of `dlogits` at `dl16` (`rows · v` binary16 numbers).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Args {
    pub xent: xe::Args,
    /// `[rows, v]` f16, written. Even, non-zero, apart from logits / targets / dlogits / loss.
    pub dl16: u64,
}

impl Args {
    /// Bytes of the copy.
    pub fn copy_bytes(&self) -> u64 {
        2 * u64::from(self.xent.rows) * u64::from(self.xent.v)
    }

    /// What the driver lets through: the cross-entropy's own checks ([`xe::Args::cbuf`]); `dl16` non-zero and even;
    /// the copy not over logits, targets, dlogits or loss.
    pub fn fits(&self) -> bool {
        let x = &self.xent;
        if x.cbuf().is_none() || self.dl16 == 0 || !self.dl16.is_multiple_of(2) {
            return false;
        }
        let n = u64::from(x.rows) * u64::from(x.v);
        let rows = u64::from(x.rows);
        let busy = [
            (x.logits, 4 * n),
            (x.targets, 4 * rows),
            (x.dlogits, 4 * n),
            (x.loss, 4 * rows),
        ];
        !busy
            .iter()
            .any(|&(a, l)| overlap(a, l, self.dl16, self.copy_bytes()))
    }

    /// Constant buffer 0: [`xe::Args::cbuf`] + `dl16` at 0x50 (NAK dump). `None` when [`Self::fits`] says no.
    pub fn cbuf(&self) -> Option<[u8; CBUF_BYTES]> {
        if !self.fits() {
            return None;
        }
        let base = self.xent.cbuf()?;
        let mut cb = [0u8; CBUF_BYTES];
        cb[..xe::CBUF_BYTES].copy_from_slice(&base);
        cb[DL16_OFF..DL16_OFF + 8].copy_from_slice(&self.dl16.to_le_bytes());
        Some(cb)
    }

    /// The grid: one block per row (as `xent`).
    pub fn grid(&self) -> [u32; 3] {
        self.xent.grid()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sha256::digest as sha256;

    #[test]
    fn xent_h16_is_the_compiled_one() {
        let hex: alloc::string::String = sha256(XENT_H16)
            .iter()
            .map(|b| alloc::format!("{b:02x}"))
            .collect();
        assert_eq!(hex, XENT_H16_SHA256);
        assert_eq!(XENT_H16.len() % 16, 0);
        assert_ne!(XENT_H16, xe::XENT);
    }

    fn args() -> Args {
        Args {
            xent: xe::Args {
                logits: 0x10_0000,
                targets: 0x20_0000,
                dlogits: 0x30_0000,
                loss: 0x40_0000,
                rows: 4,
                v: 100,
                scale: 0.25,
            },
            dl16: 0x50_0000,
        }
    }

    #[test]
    fn cbuf_is_xent_plus_dl16() {
        let a = args();
        let cb = a.cbuf().unwrap();
        assert_eq!(&cb[..xe::CBUF_BYTES], &a.xent.cbuf().unwrap()[..]);
        assert_eq!(
            u64::from_le_bytes(cb[0x50..0x58].try_into().unwrap()),
            0x50_0000
        );
        assert_eq!(a.grid(), [4, 1, 1]);
        assert_eq!(a.copy_bytes(), 800);
    }

    #[test]
    fn refusals() {
        let mut a = args();
        a.dl16 = 0;
        assert!(a.cbuf().is_none());
        a.dl16 = 0x50_0001;
        assert!(a.cbuf().is_none());
        for at in [
            0x10_0000u64,
            0x20_0000 - 2,
            0x30_0000 + 1598,
            0x40_0000 + 14,
        ] {
            let mut b = args();
            b.dl16 = at & !1;
            assert!(b.cbuf().is_none(), "{at:#x}");
        }
        let mut b = args();
        b.xent.rows = 0;
        assert!(b.cbuf().is_none());
        // right after dlogits (1 600 bytes) is fine
        let mut b = args();
        b.dl16 = 0x30_0000 + 1600;
        assert!(b.cbuf().is_some());
    }
}
