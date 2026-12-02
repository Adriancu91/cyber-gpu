//! C-168 v10 phase **F4e** (`docs/C-168_V10_F16_PROPUNERE.md` §26, session 334): the cross-entropy launch that writes
//! the loss and **only** the binary16 copy of its gradient — the f32 `dlogits` is not written. On #513, once the tied
//! head's backward reads the copy for both products ([`crate::v10_head`] with `dx`), nothing reads `dlogits` f32
//! (inventory T347), so the 4·n bytes the step wrote there (lot 6: 201 MB) are dropped.
//!
//! `tools/nak/xent.comp` with `-DH16 -DO16`, compiled by the **first** NAK tool (Mesa 25.0.7, the compiler of
//! [`crate::xent::XENT`] and [`crate::xent_h16::XENT_H16`]). The constants are **those of `xent_h16`**
//! ([`crate::xent_h16::Args`], 0x58 bytes, `dlogits` at 0x38 kept but unused), so a launch moves from `xent_h16` to
//! `xent_o16` by its program address alone.
//!
//! The CPU model is `gpu_sim::cmdproc::xent_o16_on_cpu`. Tested **only in SIMULARE** (T347); nothing here has run on
//! a board.

use crate::xent_h16 as xh;

/// `tools/nak/out/xent_o16.sm86.sass` (Mesa NAK 25.0.7, SM 8.6).
pub const XENT_O16: &[u8] = include_bytes!("../../../tools/nak/out/xent_o16.sm86.sass");
/// SHA-256 of [`XENT_O16`] (checked by a test; written in the note).
pub const XENT_O16_SHA256: &str =
    "200457e0f69fcad83cf6e5d0dfd2b6ff03e5cbe6dcf76c78e1b9be6d314c84b4";
/// Registers per thread (NAK dump `xent_o16.sm86.txt`).
pub const REGISTERS: u32 = 19;
/// Threads per block: 256, one block per row (as `xent`).
pub const BLOCK: [u32; 3] = xh::BLOCK;
/// Shared memory: the 8 warp results, one barrier (as `xent`).
pub const SHARED: crate::qmd::SharedMemory = xh::SHARED;
/// Bytes of constant buffer 0 the program reads: `xent_h16`'s.
pub const CBUF_BYTES: usize = xh::CBUF_BYTES;

/// One launch: the same arguments as [`xh::Args`] (the program does not write `xent.dlogits`, but the field stays in
/// the constants and the same checks apply, so the cbuf is byte for byte `xent_h16`'s).
pub type Args = xh::Args;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sha256::digest as sha256;

    #[test]
    fn xent_o16_is_the_compiled_one() {
        let hex: alloc::string::String = sha256(XENT_O16)
            .iter()
            .map(|b| alloc::format!("{b:02x}"))
            .collect();
        assert_eq!(hex, XENT_O16_SHA256);
        assert_eq!(XENT_O16.len() % 16, 0);
        assert_ne!(XENT_O16, xh::XENT_H16);
        assert_ne!(XENT_O16, crate::xent::XENT);
        const { assert!(REGISTERS <= xh::REGISTERS) };
    }
}
