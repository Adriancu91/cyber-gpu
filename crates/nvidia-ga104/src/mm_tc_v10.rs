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

use gpu_core::error::{GpuError, GpuResult};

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

// C-168 p.3 v10 F4a (session 320, `docs/C-168_V10_F16_PROPUNERE.md` §15–§16): dX (`_nn`, B stored k × n) and dW
// (`_tn`, A stored k × m, B stored k × n) with every operand read as **binary16**. The same source with `-DOPF16`; of
// the two ways of the transposed operand (T1 = the opposite layout in shared memory, T2 = the transpose in registers)
// each program is the one with the better NAK listing (§16, test T333a): T1 on the wide ones, T2 on the narrow ones.

/// `tools/nak/out2/mm_tc_v10_nn.sm86.sass` (T1): 128×128, op(A) = A, op(B) = B (stored k × n), A and B f16.
pub const MM_TC_V10_NN: &[u8] = include_bytes!("../../../tools/nak/out2/mm_tc_v10_nn.sm86.sass");
/// `tools/nak/out2/mm_tc_v10n_nn_t2.sm86.sass` (T2): 128×64, as [`MM_TC_V10_NN`].
pub const MM_TC_V10N_NN: &[u8] =
    include_bytes!("../../../tools/nak/out2/mm_tc_v10n_nn_t2.sm86.sass");
/// `tools/nak/out2/mm_tc_v10_tn.sm86.sass` (T1): 128×128, op(A) = Aᵀ (A stored k × m), B stored k × n, f16.
pub const MM_TC_V10_TN: &[u8] = include_bytes!("../../../tools/nak/out2/mm_tc_v10_tn.sm86.sass");
/// `tools/nak/out2/mm_tc_v10n_tn_t2.sm86.sass` (T2): 128×64, as [`MM_TC_V10_TN`].
pub const MM_TC_V10N_TN: &[u8] =
    include_bytes!("../../../tools/nak/out2/mm_tc_v10n_tn_t2.sm86.sass");

pub const V10_NN: Program = Program {
    name: "mm_tc_v10_nn",
    code: MM_TC_V10_NN,
    sha256: "ddf24862fc2e81135037ae62f804b38814279cdce843b7b89c38d179ab21f394",
    registers: 120,
    narrow: false,
};
pub const V10N_NN: Program = Program {
    name: "mm_tc_v10n_nn_t2",
    code: MM_TC_V10N_NN,
    sha256: "f02fe140bd0fc88271c462b5116cfda378e72cdadf6cefda8c7b0daa765986c3",
    registers: 144,
    narrow: true,
};
pub const V10_TN: Program = Program {
    name: "mm_tc_v10_tn",
    code: MM_TC_V10_TN,
    sha256: "73e5d19420cddb5b899aa606d8a8ccc93a20911653d893fc02512d471ee7ac56",
    registers: 112,
    narrow: false,
};
pub const V10N_TN: Program = Program {
    name: "mm_tc_v10n_tn_t2",
    code: MM_TC_V10N_TN,
    sha256: "e98b99572258c001a72c68ce79bca25a9bcad9e1b94eb440e47142b0e930e507",
    registers: 136,
    narrow: true,
};
/// The four F4a programs (dX wide / narrow, dW wide / narrow), in a fixed order.
pub const PROGRAMS_DX_DW: [Program; 4] = [V10_NN, V10N_NN, V10_TN, V10N_TN];
/// All six v10 programs: [`PROGRAMS`] then [`PROGRAMS_DX_DW`].
pub const PROGRAMS_ALL: [Program; 6] = [V10_NT, V10N_NT, V10_NN, V10N_NN, V10_TN, V10N_TN];

// C-210 VITEZA nr. 5 step (3) (session 490, `docs/C-210_V5_ADUNAREA_IN_COADA.md` §3): the tied head's dW added
// straight into the accumulator. `mm_tc_v10_tn` with `-DADD`: the ending reads each element of C before writing
// `fadd.ftz(C, v)` (the adder of `vadd`). Not in [`PROGRAMS_ALL`] ([`layout`] / [`pick_layout`] never return it):
// only [`cbuf_tn_add`] builds its constant buffer. Off by default: no step list uses it yet.

/// `tools/nak/out2/mm_tc_v10_tn_add.sm86.sass` (T1): [`MM_TC_V10_TN`] with C = C + v in the ending.
pub const MM_TC_V10_TN_ADD: &[u8] =
    include_bytes!("../../../tools/nak/out2/mm_tc_v10_tn_add.sm86.sass");
pub const V10_TN_ADD: Program = Program {
    name: "mm_tc_v10_tn_add",
    code: MM_TC_V10_TN_ADD,
    sha256: "e770b1bb0d3fa2d85c605e49a029f0f985f757e15aa7622bc0c1aa9ea8c575a7",
    registers: 112,
    narrow: false,
};

/// May [`V10_TN_ADD`] add this product into C? [`fits_layout`] of [`V10_TN`] with the flags exactly TA (no BIAS:
/// dW has none), and C (m · n f32) sharing no byte with A (k · m halves) or B (k · n halves): the blocks read A and
/// B while other blocks already write C.
pub fn fits_tn_add(args: &tc::Args) -> bool {
    let (m, n, k) = (u64::from(args.m), u64::from(args.n), u64::from(args.k));
    let c_end = args.c.saturating_add(4 * m * n);
    let apart = |x: u64, len: u64| c_end <= x || x.saturating_add(len) <= args.c;
    args.flags == tc::TA
        && fits_layout(&V10_TN, args)
        && apart(args.a, 2 * k * m)
        && apart(args.b, 2 * k * n)
}

/// The constant buffer of [`V10_TN_ADD`] (the same layout as `mm_tc`): refused unless [`fits_tn_add`].
pub fn cbuf_tn_add(args: &tc::Args) -> GpuResult<[u8; CBUF_BYTES]> {
    if !fits_tn_add(args) {
        return Err(GpuError::InvalidArgument(
            "v10 tn_add: produsul nu incape (TA fara BIAS, aliniere, C separat de A si B)",
        ));
    }
    args.cbuf()
        .ok_or(GpuError::InvalidArgument("v10 tn_add: argumente invalide"))
}

/// Bytes [`V10_TN_ADD`] reads in addition to [`V10_TN`] for an m × n product: C once, 4 · m · n.
pub const fn tn_add_read_bytes(m: u64, n: u64) -> u64 {
    4 * m * n
}

/// The transposes a v10 program is built for, as `mm_tc` flags: TB (`_nt`), 0 (`_nn`), TA (`_tn`). `None` for a
/// program that is not one of [`PROGRAMS_ALL`].
pub fn layout(p: &Program) -> Option<u32> {
    if !PROGRAMS_ALL.contains(p) {
        return None;
    }
    Some(if p.name.contains("_nt") {
        tc::TB
    } else if p.name.contains("_tn") {
        tc::TA
    } else {
        0
    })
}

/// [`fits`] for any of the six programs: flags exactly [`layout`] (+ BIAS), the same alignment rules (m % 128,
/// n % block width, k % 32, A / B addresses multiples of 16, C a multiple of 4). m % 128 and n % 64 also make every
/// stored row of a transposed operand (m or n halves) whole 16-byte groups.
pub fn fits_layout(p: &Program, args: &tc::Args) -> bool {
    let Some(l) = layout(p) else {
        return false;
    };
    args.flags & !tc::BIAS == l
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

/// The v10 program (any of the six) for this product and block width, if one fits. `None` → stay on v9 / v8.
/// [`pick`] stays as it was (`_nt` only).
pub fn pick_layout(args: &tc::Args, narrow: bool) -> Option<Program> {
    PROGRAMS_ALL
        .iter()
        .find(|p| p.narrow == narrow && fits_layout(p, args))
        .copied()
}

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

    /// F4a: the four dX / dW programs are the compiled ones, at least the blocks per SM of their v9 counterparts (K3).
    #[test]
    fn dx_dw_programs_and_occupancy_k3() {
        for p in PROGRAMS_DX_DW {
            let hex: alloc::string::String = sha256(p.code)
                .iter()
                .map(|b| alloc::format!("{b:02x}"))
                .collect();
            assert_eq!(hex, p.sha256, "{}", p.name);
            for q in PROGRAMS_ALL {
                assert!(q == p || q.code != p.code, "{} {}", p.name, q.name);
            }
            let q = match (p.narrow, layout(&p)) {
                (false, Some(0)) => crate::mm_tc_v9::V9_NN,
                (true, Some(0)) => crate::mm_tc_v9::V9N_NN,
                (false, Some(tc::TA)) => crate::mm_tc_v9::V9_TN,
                (true, Some(tc::TA)) => crate::mm_tc_v9::V9N_TN,
                _ => unreachable!(),
            };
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
                    // never fewer blocks than v9; v10_nn (120 registers against 136) gets 2 at 100 KiB where
                    // v9_nn gets 1 (256 threads × 136 > 32 768 registers) — the only difference (§16)
                    assert!(a >= b, "{} {step} {r:?}", p.name);
                    let more = p.name == "mm_tc_v10_nn" && step == crate::qmd::SM_CONFIG_STEP_100K;
                    assert_eq!(a > b, more, "{} {step} {r:?}: {a} / {b}", p.name);
                }
            }
        }
    }

    #[test]
    fn fits_and_pick_layout() {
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
        // #513 lot 6: qkv forward, qkv dX, qkv dW
        let fwd = a(3072, 2304, 768, tc::TB);
        let dx = a(3072, 768, 2304, 0);
        let dw = a(2304, 768, 3072, tc::TA);
        assert_eq!(pick_layout(&fwd, true), Some(V10N_NT));
        assert_eq!(pick_layout(&fwd, false), Some(V10_NT));
        assert_eq!(pick_layout(&dx, true), Some(V10N_NN));
        assert_eq!(pick_layout(&dx, false), Some(V10_NN));
        assert_eq!(pick_layout(&dw, true), Some(V10N_TN));
        assert_eq!(pick_layout(&dw, false), Some(V10_TN));
        // pick (F1) unchanged: _nt only
        assert_eq!(pick(&dx, true), None);
        assert_eq!(pick(&dw, false), None);
        assert_eq!(layout(&crate::mm_tc_v10::V10_NT), Some(tc::TB));
        let other = Program {
            name: "mm_tc_v10_nn",
            code: MM_TC_V10_NT,
            ..V10_NN
        };
        assert_eq!(layout(&other), None);
        assert!(!fits_layout(&other, &dx));
        // both transposed: no program
        assert_eq!(pick_layout(&a(768, 768, 768, tc::TA | tc::TB), true), None);
        assert_eq!(pick_layout(&a(3072, 768, 2320, 0), true), None); // k % 32
        assert_eq!(pick_layout(&a(2304, 800, 3072, tc::TA), true), None); // n % 64
        assert_eq!(pick_layout(&a(2240, 768, 3072, tc::TA), true), None); // m % 128
        assert_eq!(pick_layout(&a(3072, 832, 2304, 0), false), None); // n % 128
        assert_eq!(pick_layout(&tc::Args { a: 0x1008, ..dx }, true), None);
        assert_eq!(pick_layout(&tc::Args { b: 0x2008, ..dw }, true), None);
        assert_eq!(pick_layout(&tc::Args { c: 0x3002, ..dw }, false), None);
        assert!(
            pick_layout(
                &tc::Args {
                    flags: tc::BIAS,
                    bias: 0x4000,
                    ..dx
                },
                true
            )
            .is_some()
        );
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
