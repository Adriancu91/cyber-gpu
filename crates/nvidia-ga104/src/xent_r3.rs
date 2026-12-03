//! C-168 v10 phase **F4h** (`docs/C-168_V10_F16_PROPUNERE.md` §38, session 347): [`crate::xent_r`] without the
//! per-value conditions. `xent_r` kept the 64 indices and the 64 "k < v" masks of every thread alive between its three
//! passes (199 registers, one block per SM; §37). `xent_r3` picks once, on v (the same for every thread): a row of
//! exactly [`MAX_V`] = 16 384 values (64 × 256, the #513 vocabulary) takes the register path with no condition per
//! value (one row pointer + constant offsets; the maximum re-read from shared memory at the write, so `exp` is
//! recomputed instead of kept) — **79 registers**, three blocks per SM; any shorter row takes the `xent_o16` loop
//! (three reads), unchanged. Both paths give `xent_r`'s bits (the CPU model `gpu_sim::cmdproc::xent_r3_on_cpu`, T363).
//!
//! `tools/nak/xent.comp` with `-DH16 -DO16 -DR64 -DRX -DRFULL`, the **first** NAK tool (Mesa 25.0.7, rebuilt in the
//! cloud in session 347: `xent`, `xent_h16`, `xent_o16`, `xent_r` came out with the same SHA-256). The constants are
//! `xent_o16`'s, so a launch moves to `xent_r3` by its program address and register count alone. Tested **only in
//! SIMULARE** (T363); nothing here has run on a board.

use gpu_core::error::{GpuError, GpuResult};

use crate::xent_h16 as xh;

/// `tools/nak/out/xent_r3.sm86.sass` (Mesa NAK 25.0.7, SM 8.6).
pub const XENT_R3: &[u8] = include_bytes!("../../../tools/nak/out/xent_r3.sm86.sass");
/// SHA-256 of [`XENT_R3`] (checked by a test; written in the note).
pub const XENT_R3_SHA256: &str = "ae0cc0db150b05c2b44972e3e16d64bc2d13ce586aa4ca210d67018b526a9d76";
/// Registers per thread (NAK dump `xent_r3.sm86.txt`: "Num GPRs: 79"; no local memory). With 256 threads three
/// blocks fit on an SM at a time (65 536 registers; `xent_r`: one).
pub const REGISTERS: u32 = 79;
/// Threads per block: 256, one block per row (as `xent`).
pub const BLOCK: [u32; 3] = xh::BLOCK;
/// Shared memory: the 8 warp results + the row maximum (36 B; the QMD rounds to 256 B as for `xent`), one barrier.
pub const SHARED: crate::qmd::SharedMemory = crate::qmd::SharedMemory {
    bytes: 9 * 4,
    ..xh::SHARED
};
/// Bytes of constant buffer 0 the program reads: `xent_h16`'s.
pub const CBUF_BYTES: usize = xh::CBUF_BYTES;
/// The longest row the program takes; exactly this length takes the register path, shorter rows the loop.
pub const MAX_V: u32 = 64 * 256;

/// One launch: the arguments of [`xh::Args`] (as `xent_o16`).
pub type Args = xh::Args;

/// The cbuf of one `xent_r3` launch: [`xh::Args::cbuf`] after the row-length check (v ≤ [`MAX_V`]).
pub fn cbuf(a: &Args) -> GpuResult<[u8; xh::CBUF_BYTES]> {
    if a.xent.v > MAX_V {
        return Err(GpuError::InvalidArgument(
            "xent_r3: randul are peste 16 384 de valori",
        ));
    }
    a.cbuf()
        .ok_or(GpuError::InvalidArgument("xent_r3: argumentele refuzate"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sha256::digest as sha256;

    #[test]
    fn xent_r3_is_the_compiled_one() {
        let hex: alloc::string::String = sha256(XENT_R3)
            .iter()
            .map(|b| alloc::format!("{b:02x}"))
            .collect();
        assert_eq!(hex, XENT_R3_SHA256);
        assert_eq!(XENT_R3.len() % 16, 0);
        assert_ne!(XENT_R3, crate::xent_r::XENT_R);
        const { assert!(REGISTERS <= 80) };
        const { assert!(SHARED.bytes <= 256) };
    }
}
