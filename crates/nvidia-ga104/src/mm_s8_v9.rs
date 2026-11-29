//! C-169 I3 (`docs/C-169_I3_MM_S8_V9.md`, session 309): the int8 matmul on the tensor cores **on the v9 skeleton** —
//! `C[m, n] = A[m, k] · B[n, k]ᵀ (+ bias[n])`, A and B signed 8-bit, C and bias signed 32-bit, the same job and the
//! same bits as [`crate::mm_s8`] with flags `TB`. Two programs from one source (`tools/nak/mm_s8_v9.comp`, second NAK
//! tool, Mesa 26.3.1, SM 8.6, `imma.m16n8k32.i8.i8`):
//!
//! - [`V9N_NT`] — 128×64 blocks of 128 threads: **the one proposed for the board** (clean K loop on the listing:
//!   ~142 instructions per slice of 64, 32 `imma`, 16 `ldsm`, 6 + 6 accesses of 16 bytes, 28 register moves);
//! - [`V9_NT`] — 128×128 blocks of 256 threads: correct, but NAK 26.3.1 cycles every accumulator through one aligned
//!   register group (~1 225 instructions per slice, 436 moves; CALCUL, session 309). Kept for one board comparison.
//!
//! **One layout only**: both operands K-major (op(A) stored [m, k], op(B) stored [n, k] = `mm_tc`'s TB, the Q8_0 weight
//! layout): `ldmatrix` has no 8-bit transpose, so the producer of the int8 copies writes them this way. The flags word
//! must be exactly TB (+ BIAS); no bound checks: m % 128, n % block width, k % 64, A / B / C (and the bias when used) at
//! multiples of 16 ([`fits`]). The same constant buffer as `mm_tc` ([`tc::Args::cbuf`], push constants at 0x700).
//! Shared memory = v9's: two stages of (128 + BN) rows × 80 B (64 int8 + 16 of padding). The CPU models are
//! `gpu_sim::cmdproc::mm_s8_v9_nt_on_cpu` / `mm_s8_v9n_nt_on_cpu`. Tested **only in SIMULARE**; nothing here has run
//! on a board.

use crate::mm_tc as tc;
use crate::qmd::{MAX_SHARED_BYTES, SharedMemory};

/// `tools/nak/out2/mm_s8_v9_nt.sm86.sass`: 128×128 blocks, 256 threads.
pub const MM_S8_V9_NT: &[u8] = include_bytes!("../../../tools/nak/out2/mm_s8_v9_nt.sm86.sass");
/// `tools/nak/out2/mm_s8_v9n_nt.sm86.sass`: 128×64 blocks, 128 threads.
pub const MM_S8_V9N_NT: &[u8] = include_bytes!("../../../tools/nak/out2/mm_s8_v9n_nt.sm86.sass");

/// One of the two programs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Program {
    pub name: &'static str,
    pub code: &'static [u8],
    /// SHA-256 of `code` (`sh tools/nak/build2.sh <name>`; identical in two builds; checked by a test).
    pub sha256: &'static str,
    /// Registers per thread (NAK dump `Num GPRs`). **Use this one in the QMD.**
    pub registers: u32,
    /// `true` = 128×64 blocks of 128 threads; `false` = 128×128 blocks of 256 threads.
    pub narrow: bool,
}

pub const V9_NT: Program = Program {
    name: "mm_s8_v9_nt",
    code: MM_S8_V9_NT,
    sha256: "329c5dace7fdfaf310a533ce739d1b15a1389a1d6999516f931ddf57165b48b8",
    registers: 112,
    narrow: false,
};
pub const V9N_NT: Program = Program {
    name: "mm_s8_v9n_nt",
    code: MM_S8_V9N_NT,
    sha256: "a4f44a16a4a073b7bf95137122b2f82dbdfe1a397df7f6f446387a7424c9af88",
    registers: 128,
    narrow: true,
};
/// Both, the narrow one (proposed for the board) first.
pub const PROGRAMS: [Program; 2] = [V9N_NT, V9_NT];

/// Rows of C per block.
pub const BLOCK_M: u32 = 128;
/// K per slice (k must be a multiple of it).
pub const BLOCK_K: u32 = 64;
/// Shared memory of the 128×128 program: two stages of (128 + 128) rows × 80 B; the output scratch reuses them.
pub const SHARED: SharedMemory = SharedMemory {
    bytes: 2 * (128 + 128) * 80,
    max_bytes: MAX_SHARED_BYTES,
    barriers: 1,
};
/// Shared memory of the 128×64 program: two stages of (128 + 64) rows × 80 B.
pub const SHARED_N: SharedMemory = SharedMemory {
    bytes: 2 * (128 + 64) * 80,
    max_bytes: MAX_SHARED_BYTES,
    barriers: 1,
};
/// Bytes of constant buffer 0: as `mm_tc` (push constants at 0x700).
pub const CBUF_BYTES: usize = tc::CBUF_BYTES;

impl Program {
    /// Columns of C per block.
    pub const fn block_ncols(&self) -> u32 {
        if self.narrow { 64 } else { 128 }
    }
    /// Threads per block.
    pub const fn block(&self) -> [u32; 3] {
        if self.narrow {
            [128, 1, 1]
        } else {
            [256, 1, 1]
        }
    }
    /// Shared memory per block.
    pub const fn shared(&self) -> SharedMemory {
        if self.narrow { SHARED_N } else { SHARED }
    }
    /// The grid: one block per 128 × [`Self::block_ncols`] piece of C (exact: [`fits`] holds).
    pub fn grid(&self, args: &tc::Args) -> [u32; 3] {
        [args.n / self.block_ncols(), args.m / BLOCK_M, 1]
    }
}

/// May `p` run this product? Flags exactly TB (+ BIAS), m % 128, n % block width, k % 64 (all non-zero), A, B, C at
/// multiples of 16 and the bias too when BIAS is set. Then no load, no fragment and no store of the program falls
/// outside its matrix. `false` → [`crate::mm_s8`].
pub fn fits(p: &Program, args: &tc::Args) -> bool {
    let bias_ok = args.flags & tc::BIAS == 0 || (args.bias != 0 && args.bias.is_multiple_of(16));
    args.flags & !tc::BIAS == tc::TB
        && args.m != 0
        && args.n != 0
        && args.k != 0
        && args.m.is_multiple_of(BLOCK_M)
        && args.n.is_multiple_of(p.block_ncols())
        && args.k.is_multiple_of(BLOCK_K)
        && args.a.is_multiple_of(16)
        && args.b.is_multiple_of(16)
        && args.c.is_multiple_of(16)
        && bias_ok
}

/// The program of this block width for this product, if it fits. `None` → [`crate::mm_s8`].
pub fn pick(args: &tc::Args, narrow: bool) -> Option<Program> {
    PROGRAMS
        .iter()
        .find(|p| p.narrow == narrow)
        .filter(|p| fits(p, args))
        .copied()
}

/// Constant buffer 0 for one product: exactly [`tc::Args::cbuf`]; `None` also when no v9 program fits.
pub fn cbuf(p: &Program, args: &tc::Args) -> Option<[u8; CBUF_BYTES]> {
    if !fits(p, args) {
        return None;
    }
    args.cbuf()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::occupancy::{Kernel, Reserve, SM86, blocks_per_sm, blocks_without_shared};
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
            assert_ne!(p.code, crate::mm_s8::MM_S8);
        }
        assert_ne!(V9_NT.code, V9N_NT.code);
    }

    /// J1 / J4 (CALCUL): 112 / 128 registers → by registers 2 (wide) / 4 (narrow) blocks per SM; shared memory binds
    /// first: @64 KiB 1 / 2, @100 KiB 2 / 3 (both readings of the 1 KiB reserve).
    #[test]
    fn occupancy_at_64_and_100_kib() {
        for p in PROGRAMS {
            let k = Kernel {
                name: p.name,
                threads: p.block()[0],
                registers: p.registers,
                shared_bytes: p.shared().bytes,
            };
            let by_regs = blocks_without_shared(&SM86, &k).unwrap().blocks;
            assert_eq!(by_regs, if p.narrow { 4 } else { 2 }, "{}", p.name);
            for r in [Reserve::None, Reserve::OneKib] {
                let at64 = blocks_per_sm(&SM86, &k, 64 << 10, r).unwrap().blocks;
                let at100 = blocks_per_sm(&SM86, &k, crate::qmd::SM_CONFIG_STEP_100K, r)
                    .unwrap()
                    .blocks;
                assert_eq!(at64, if p.narrow { 2 } else { 1 }, "{} {r:?}", p.name);
                assert_eq!(at100, if p.narrow { 3 } else { 2 }, "{} {r:?}", p.name);
            }
        }
        assert_eq!((SHARED.bytes, SHARED_N.bytes), (40_960, 30_720));
        const { assert!(SHARED.bytes <= MAX_SHARED_BYTES) };
    }

    #[test]
    fn fits_and_pick_on_the_i2_forms() {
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
        // the three forms of os-529, with both operands K-major (TB)
        let qkv = a(6144, 2304, 768, tc::TB);
        let dx = a(6144, 768, 2304, tc::TB);
        let dw = a(2304, 768, 6144, tc::TB);
        for f in [qkv, dx, dw] {
            assert_eq!(pick(&f, true), Some(V9N_NT));
            assert_eq!(pick(&f, false), Some(V9_NT));
            assert_eq!(cbuf(&V9N_NT, &f), f.cbuf());
        }
        assert_eq!(V9N_NT.grid(&qkv), [36, 48, 1]);
        assert_eq!(V9_NT.grid(&qkv), [18, 48, 1]);
        assert_eq!(V9N_NT.grid(&dw), [12, 18, 1]);
        assert_eq!(V9_NT.grid(&dw), [6, 18, 1]);
        // one layout only: no other transposes
        for fl in [0, tc::TA, tc::TA | tc::TB, tc::TB | 8] {
            assert_eq!(pick(&tc::Args { flags: fl, ..qkv }, true), None, "{fl}");
        }
        // not aligned
        assert_eq!(pick(&a(6144, 2304, 800, tc::TB), true), None); // k % 64 (800 = 25 x 32)
        assert_eq!(pick(&a(6100, 2304, 768, tc::TB), true), None); // m % 128
        assert_eq!(pick(&a(6144, 2336, 768, tc::TB), true), None); // n % 64
        assert_eq!(pick(&a(6144, 2240, 768, tc::TB), false), None); // n % 128
        assert!(pick(&a(6144, 2240, 768, tc::TB), true).is_some());
        assert_eq!(pick(&tc::Args { a: 0x1008, ..qkv }, true), None);
        assert_eq!(pick(&tc::Args { b: 0x2004, ..qkv }, true), None);
        assert_eq!(pick(&tc::Args { c: 0x3004, ..qkv }, true), None);
        assert_eq!(pick(&a(0, 2304, 768, tc::TB), true), None);
        // BIAS: an address that is a multiple of 16
        let with_bias = |bias| tc::Args {
            flags: tc::TB | tc::BIAS,
            bias,
            ..qkv
        };
        assert!(pick(&with_bias(0x4000), true).is_some());
        assert_eq!(pick(&with_bias(0x4004), true), None);
        assert_eq!(pick(&with_bias(0), true), None);
        assert_eq!(cbuf(&V9N_NT, &with_bias(0x4004)), None);
    }
}
