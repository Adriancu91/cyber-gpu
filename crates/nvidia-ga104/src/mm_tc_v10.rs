//! C-168 point 3, **v10** phase F1 (`docs/C-168_V10_F16_PROPUNERE.md`, session 313): the `_nt` training matmul of v9
//! with both operands read as **binary16** from the board's memory instead of f32 — half the bytes, half the load
//! instructions, no conversion in the K loop. Two programs from `tools/nak/mm_tc_v9.comp` with `-DOPB_T -DOPF16`
//! (second NAK tool, Mesa 26.3.1, SM 8.6):
//!
//! - [`MM_TC_V10_NT`]: 128×128 blocks, 256 threads (v9_nt's geometry);
//! - [`MM_TC_V10N_NT`]: 128×64 blocks, 128 threads (v9n_nt's).
//!
//! The product is `C[m, n] = A[m, k]·B[n, k]ᵀ (+ bias)` with A and B stored K-major as halves (element (r, p) at byte
//! `2·(r·k + p)`), C and the bias f32 — the same constant buffer as `mm_tc` ([`tc::Args::cbuf`], push constants at
//! 0x700; `a` / `b` are the addresses of the f16 copies). **The same bits as `mm_tc` / `mm_tc_v9*_nt`** on the f32
//! operands the copies were made from, provided the copies were rounded to nearest-even ([`to_f16`], what
//! `f16vec4(vec4)` does inside v9): the same halves reach the same tensor-core chain in the same order. Who writes the
//! copies is phase F3 (the producers); until then only a probe would fill them. Products refused by [`fits`] stay on
//! v9 / v8. The CPU model is `gpu_sim::cmdproc::mm_tc_v10*_nt_on_cpu`. Tested **only in SIMULARE**; nothing here has
//! run on a board.

use alloc::vec::Vec;

use crate::mm_tc as tc;
use crate::mm_tc_v9::{BLOCK, BLOCK_K, BLOCK_M, BLOCK_N, SHARED, SHARED_N};
use crate::qmd::SharedMemory;

/// `tools/nak/out2/mm_tc_v10_nt.sm86.sass`: 128×128, op(B) = Bᵀ, A and B f16.
pub const MM_TC_V10_NT: &[u8] = include_bytes!("../../../tools/nak/out2/mm_tc_v10_nt.sm86.sass");
/// `tools/nak/out2/mm_tc_v10n_nt.sm86.sass`: 128×64, op(B) = Bᵀ, A and B f16.
pub const MM_TC_V10N_NT: &[u8] = include_bytes!("../../../tools/nak/out2/mm_tc_v10n_nt.sm86.sass");

/// One of the two programs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Program {
    pub name: &'static str,
    pub code: &'static [u8],
    /// SHA-256 of `code` (`sh tools/nak/build2.sh <name>`; checked by a test).
    pub sha256: &'static str,
    /// Registers per thread (NAK dump `Num GPRs`). **Use this one in the QMD.**
    pub registers: u32,
    /// `true` = 128×64 blocks of 128 threads; `false` = 128×128 blocks of 256 threads.
    pub narrow: bool,
}

pub const V10_NT: Program = Program {
    name: "mm_tc_v10_nt",
    code: MM_TC_V10_NT,
    sha256: "e1696f06190443ae40464ea769d3a2e7ed7f5379b33972affc1f94ff91ae46b2",
    registers: 112,
    narrow: false,
};
pub const V10N_NT: Program = Program {
    name: "mm_tc_v10n_nt",
    code: MM_TC_V10N_NT,
    sha256: "7d4d931878e8078b64c823de4fb71591dd09e5cea633fe2f360e0f3c577c9bb5",
    registers: 136,
    narrow: true,
};
/// Both, in a fixed order.
pub const PROGRAMS: [Program; 2] = [V10_NT, V10N_NT];

/// Bytes of constant buffer 0: as `mm_tc` (push constants at 0x700).
pub const CBUF_BYTES: usize = tc::CBUF_BYTES;

impl Program {
    /// Columns of C per block.
    pub const fn block_ncols(&self) -> u32 {
        if self.narrow { 64 } else { 128 }
    }
    /// Threads per block.
    pub const fn block(&self) -> [u32; 3] {
        if self.narrow { BLOCK_N } else { BLOCK }
    }
    /// Shared memory per block (v9's: the stages were already f16).
    pub const fn shared(&self) -> SharedMemory {
        if self.narrow { SHARED_N } else { SHARED }
    }
    /// The grid: one block per 128 × [`Self::block_ncols`] piece of C (exact: [`fits`] holds).
    pub fn grid(&self, args: &tc::Args) -> [u32; 3] {
        [args.n / self.block_ncols(), args.m / BLOCK_M, 1]
    }
}

/// May `p` run this product (with `a` / `b` the addresses of the f16 copies)? Flags exactly TB (+ BIAS), m % 128,
/// n % block width, k % 32 (all non-zero; a K-major row of halves is then whole 16-byte groups), A and B addresses
/// multiples of 16, C a multiple of 4. Then no load, fragment or store of the program falls outside its matrix.
pub fn fits(p: &Program, args: &tc::Args) -> bool {
    args.flags & !tc::BIAS == tc::TB
        && args.m != 0
        && args.n != 0
        && args.k != 0
        && args.m.is_multiple_of(BLOCK_M)
        && args.n.is_multiple_of(p.block_ncols())
        && args.k.is_multiple_of(BLOCK_K)
        && args.a.is_multiple_of(16)
        && args.b.is_multiple_of(16)
        && args.c.is_multiple_of(4)
}

/// The v10 program for this product and block width, if one fits. `None` → stay on v9 / v8.
pub fn pick(args: &tc::Args, narrow: bool) -> Option<Program> {
    PROGRAMS
        .iter()
        .find(|p| p.narrow == narrow)
        .filter(|p| fits(p, args))
        .copied()
}

/// The f16 copy a producer must write: every value rounded to nearest-even (`F2F.F16.F32`, the conversion inside
/// `mm_tc` / v9), as little-endian bytes. This is the CPU oracle of the copy, not a program.
pub fn to_f16(x: &[f32]) -> Vec<u8> {
    x.iter()
        .flat_map(|&v| gpu_compute::mma::f32_to_f16(v).to_le_bytes())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::occupancy::{Kernel, Reserve, SM86, blocks_per_sm};
    use crate::sha256::digest as sha256;

    #[test]
    fn programs_are_the_compiled_ones() {
        for p in PROGRAMS {
            assert_eq!(p.code.len() % 16, 0, "{}", p.name);
            let hex: alloc::string::String = sha256(p.code)
                .iter()
                .map(|b| alloc::format!("{b:02x}"))
                .collect();
            assert_eq!(hex, p.sha256, "{}", p.name);
            for q in crate::mm_tc_v9::PROGRAMS {
                assert_ne!(p.code, q.code, "{} {}", p.name, q.name);
            }
        }
        assert_ne!(V10_NT.code, V10N_NT.code);
    }

    /// R3 (CALCUL, the listing): the same blocks per SM as v9_nt / v9n_nt at 64 and 100 KiB.
    #[test]
    fn occupancy_r3() {
        for (p, q) in [
            (V10_NT, crate::mm_tc_v9::V9_NT),
            (V10N_NT, crate::mm_tc_v9::V9N_NT),
        ] {
            assert!(p.registers <= q.registers, "{}", p.name);
            let k = |name, registers| Kernel {
                name,
                threads: p.block()[0],
                registers,
                shared_bytes: p.shared().bytes,
            };
            for step in [64 << 10, crate::qmd::SM_CONFIG_STEP_100K] {
                for r in [Reserve::None, Reserve::OneKib] {
                    let a = blocks_per_sm(&SM86, &k(p.name, p.registers), step, r)
                        .unwrap()
                        .blocks;
                    let b = blocks_per_sm(&SM86, &k(q.name, q.registers), step, r)
                        .unwrap()
                        .blocks;
                    assert_eq!(a, b, "{} {step} {r:?}", p.name);
                }
            }
        }
    }

    #[test]
    fn fits_and_pick() {
        let a = |m, n, k, flags| tc::Args {
            a: 0x1000,
            b: 0x2000,
            c: 0x3000,
            bias: 0,
            m,
            n,
            k,
            flags,
        };
        let fwd = a(6144, 2304, 768, tc::TB);
        assert_eq!(pick(&fwd, true), Some(V10N_NT));
        assert_eq!(pick(&fwd, false), Some(V10_NT));
        assert_eq!(V10N_NT.grid(&fwd), [36, 48, 1]);
        assert_eq!(V10_NT.grid(&fwd), [18, 48, 1]);
        // only _nt
        assert_eq!(pick(&a(6144, 768, 2304, 0), true), None);
        assert_eq!(pick(&a(768, 2304, 6144, tc::TA), true), None);
        assert_eq!(pick(&a(768, 768, 768, tc::TA | tc::TB), true), None);
        assert_eq!(pick(&a(6144, 2304, 784, tc::TB), true), None); // k % 32
        assert_eq!(pick(&a(6100, 2304, 768, tc::TB), true), None); // m % 128
        assert_eq!(pick(&a(6144, 2336, 768, tc::TB), true), None); // n % 64
        assert_eq!(pick(&a(6144, 2240, 768, tc::TB), false), None); // n % 128
        assert_eq!(pick(&tc::Args { a: 0x1008, ..fwd }, true), None);
        assert_eq!(pick(&tc::Args { b: 0x2008, ..fwd }, true), None);
        assert_eq!(pick(&tc::Args { c: 0x3002, ..fwd }, true), None);
        assert_eq!(
            pick(
                &tc::Args {
                    flags: tc::TB | 8,
                    ..fwd
                },
                true
            ),
            None
        );
        assert!(
            pick(
                &tc::Args {
                    flags: tc::TB | tc::BIAS,
                    bias: 0x4000,
                    ..fwd
                },
                true
            )
            .is_some()
        );
        assert_eq!(pick(&a(0, 2304, 768, tc::TB), true), None);
    }

    #[test]
    fn the_copy_is_nearest_even() {
        let b = to_f16(&[
            1.0,
            1.0 + 1.0 / 2048.0,
            1.0 + 3.0 / 2048.0,
            -65504.0,
            1.0e-8,
        ]);
        let h: Vec<u16> = b
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect();
        assert_eq!(h, [0x3c00, 0x3c00, 0x3c02, 0xfbff, 0x0000]);
    }
}
