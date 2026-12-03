//! C-168 v10 phase **F3e** (`docs/C-168_V10_F16_PROPUNERE.md` §32, session 343): [`crate::opt_step_h16`] without the
//! table walk. On the board (os-553) `opt_step_h16` cost exactly what the 13 `f16_copy` it replaces cost; the listing
//! shows every thread reading the table entry by entry, waiting for each read before the next (up to 13 times).
//!
//! `tools/nak/opt_step.comp` with `-DH16 -DWARP`, compiled by the **first** NAK tool (Mesa 25.0.7, the compiler of
//! [`crate::opt_step::OPT_STEP`]). The constants and the table are those of [`crate::opt_step_h16`] (`tab` at 0x78,
//! `nr` at 0x80, [`oh::Entry`] of 16 bytes). At the top, before the `i < n` test, lane k < nr of each warp reads entry k
//! once; the lanes vote on which entry holds the warp's first element, the lowest wins, and its entry goes to every lane
//! (4 shuffles). After the AdamW step, a thread with `lo ≤ i < hi` writes `f16(w)` at `dst + 2·(i − lo)`, as before.
//!
//! The vote is right only when no warp touches two pieces, so [`fits`] adds to [`oh::Args::fits`]: at most
//! [`MAX_ENTRIES`] (32, one per lane) entries, `lo` on a multiple of 32, `hi` on a multiple of 32 or equal to `n`. #513's
//! pieces all sit on multiples of 256. The CPU model is `gpu_sim::cmdproc::opt_step_h16_v2_on_cpu`. Tested **only in
//! SIMULARE** (T356); nothing here ran on a board.

use crate::opt_step_h16 as oh;

/// `tools/nak/out/opt_step_h16_v2.sm86.sass` (Mesa NAK 25.0.7, SM 8.6).
pub const OPT_STEP_H16_V2: &[u8] =
    include_bytes!("../../../tools/nak/out/opt_step_h16_v2.sm86.sass");
/// SHA-256 of [`OPT_STEP_H16_V2`] (checked by a test; written in the note).
pub const OPT_STEP_H16_V2_SHA256: &str =
    "b34af779ecced52f452ef15c9d6402089f4bc572a1b6cd8b85286fe4d4f7b8e4";
/// Registers per thread (NAK dump `opt_step_h16_v2.sm86.txt`).
pub const REGISTERS: u32 = 19;
/// Threads per block: 256 (as `opt_step`).
pub const BLOCK: [u32; 3] = oh::BLOCK;
/// Threads per warp: the vote's unit; every piece edge sits on a multiple of it.
pub const WARP: u32 = 32;
/// The most entries: one per lane of a warp.
pub const MAX_ENTRIES: u32 = WARP;

/// What the driver lets through for `opt_step_h16_v2`: [`oh::Args::fits`], at most [`MAX_ENTRIES`] entries, every
/// `lo` on a multiple of [`WARP`], every `hi` on a multiple of [`WARP`] or equal to `n`.
pub fn fits(a: &oh::Args) -> bool {
    a.fits()
        && a.entries.len() <= MAX_ENTRIES as usize
        && a.entries
            .iter()
            .all(|e| e.lo.is_multiple_of(WARP) && (e.hi.is_multiple_of(WARP) || e.hi == a.step.n))
}

/// Constant buffer 0: the same bytes as [`oh::Args::cbuf`]; `None` when [`fits`] says no.
pub fn cbuf(a: &oh::Args) -> Option<[u8; oh::CBUF_BYTES]> {
    if !fits(a) {
        return None;
    }
    a.cbuf()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opt_step as os;
    use crate::sha256::digest as sha256;
    use alloc::vec::Vec;

    #[test]
    fn opt_step_h16_v2_is_the_compiled_one() {
        let hex: alloc::string::String = sha256(OPT_STEP_H16_V2)
            .iter()
            .map(|b| alloc::format!("{b:02x}"))
            .collect();
        assert_eq!(hex, OPT_STEP_H16_V2_SHA256);
        assert_eq!(OPT_STEP_H16_V2.len() % 16, 0);
        assert_ne!(OPT_STEP_H16_V2, oh::OPT_STEP_H16);
        assert_ne!(OPT_STEP_H16_V2, os::OPT_STEP);
    }

    fn args(n: u32, pieces: &[(u32, u32)]) -> oh::Args {
        oh::Args {
            step: os::Args {
                g: 0x1000_0000,
                coef: 0x0f00_0000,
                w: 0x2000_0000,
                m: 0x3000_0000,
                v: 0x4000_0000,
                n,
                mode: os::Mode::AdamW,
                scalars: [-1e-3, 0.999_99, 0.1, 0.999, 0.001, 0.5, -2e-3, 1e-8],
            },
            tab: 0x6000_0000,
            entries: pieces
                .iter()
                .enumerate()
                .map(|(k, &(lo, hi))| oh::Entry {
                    lo,
                    hi,
                    dst: 0x5000_0000 + 0x10_0000 * k as u64,
                })
                .collect(),
        }
    }

    #[test]
    fn opt_step_h16_v2_refusals() {
        let ok = args(1 << 20, &[(0, 4096), (8192, 8192 + 768)]);
        assert!(fits(&ok));
        assert_eq!(cbuf(&ok), ok.cbuf());
        // hi = n need not sit on 32
        assert!(fits(&args(1000, &[(32, 1000)])));
        assert!(fits(&args(1000, &[])));
        let many: Vec<(u32, u32)> = (0..=MAX_ENTRIES).map(|k| (64 * k, 64 * k + 32)).collect();
        assert!(oh::Args::fits(&args(1 << 20, &many)), "v1 ia 33");
        for b in [
            args(1 << 20, &many),
            args(1 << 20, &[(16, 4096)]),
            args(1 << 20, &[(0, 4100)]),
            args(1000, &[(32, 999)]),
            args(1 << 20, &[(4096, 0)]),
        ] {
            assert!(!fits(&b), "{b:?}");
            assert_eq!(cbuf(&b), None);
        }
    }
}
