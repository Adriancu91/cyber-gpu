//! C-168 v10 phase **F4f** (`docs/C-168_V10_F16_PROPUNERE.md` §30, session 338): [`crate::xent_o16`] with the row of
//! logits read **once** into registers (64 values per thread, 256 threads: rows up to [`MAX_V`] = 16 384 values)
//! instead of three times (max, sum, write). The same arithmetic in the same order → the same loss and the same
//! binary16 copy as `xent_o16`, bit for bit (the CPU model `gpu_sim::cmdproc::xent_r_on_cpu`, T351).
//!
//! `tools/nak/xent.comp` with `-DH16 -DO16 -DR64`, compiled by the **first** NAK tool (Mesa 25.0.7, the compiler of
//! `xent`, `xent_h16`, `xent_o16`, rebuilt in the cloud in session 338: those three came out with the same SHA-256).
//! The constants are `xent_o16`'s (= `xent_h16`'s), so a launch moves from `xent_o16` to `xent_r` by its program
//! address and register count alone. Tested **only in SIMULARE** (T351); nothing here has run on a board.

use gpu_core::error::{GpuError, GpuResult};

use crate::xent_h16 as xh;

/// `tools/nak/out/xent_r.sm86.sass` (Mesa NAK 25.0.7, SM 8.6).
pub const XENT_R: &[u8] = include_bytes!("../../../tools/nak/out/xent_r.sm86.sass");
/// SHA-256 of [`XENT_R`] (checked by a test; written in the note).
pub const XENT_R_SHA256: &str = "243657539f337f38e0b07111b606735a091a297cb1141f0e9d6bfb0e366b39c5";
/// Registers per thread (NAK dump `xent_r.sm86.txt`: "Num GPRs: 199"; no local memory). With 256 threads one block
/// fits on an SM at a time (65 536 registers).
pub const REGISTERS: u32 = 199;
/// Threads per block: 256, one block per row (as `xent`).
pub const BLOCK: [u32; 3] = xh::BLOCK;
/// Shared memory: the 8 warp results, one barrier (as `xent`).
pub const SHARED: crate::qmd::SharedMemory = xh::SHARED;
/// Bytes of constant buffer 0 the program reads: `xent_h16`'s.
pub const CBUF_BYTES: usize = xh::CBUF_BYTES;
/// The longest row the program holds: 64 values per thread × 256 threads.
pub const MAX_V: u32 = 64 * 256;

/// One launch: the arguments of [`xh::Args`] (as `xent_o16`).
pub type Args = xh::Args;

/// The cbuf of one `xent_r` launch: [`xh::Args::cbuf`] after the row-length check (v ≤ [`MAX_V`]).
pub fn cbuf(a: &Args) -> GpuResult<[u8; xh::CBUF_BYTES]> {
    if a.xent.v > MAX_V {
        return Err(GpuError::InvalidArgument(
            "xent_r: randul are peste 16 384 de valori",
        ));
    }
    a.cbuf()
        .ok_or(GpuError::InvalidArgument("xent_r: argumentele refuzate"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sha256::digest as sha256;

    #[test]
    fn xent_r_is_the_compiled_one() {
        let hex: alloc::string::String = sha256(XENT_R)
            .iter()
            .map(|b| alloc::format!("{b:02x}"))
            .collect();
        assert_eq!(hex, XENT_R_SHA256);
        assert_eq!(XENT_R.len() % 16, 0);
        assert_ne!(XENT_R, crate::xent_o16::XENT_O16);
        const { assert!(REGISTERS <= 255) };
    }
}
