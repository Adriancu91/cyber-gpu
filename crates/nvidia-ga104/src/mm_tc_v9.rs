//! C-168 point 3 (`docs/C-168_P3_V9_PROPUNERE.md`, `docs/C-168_P3_V9_LISTARE.md`, session 296): the training matmul on
//! the tensor cores, **version 9** — the same job and the same bits as `mm_tc`, with far fewer integer instructions
//! per `hmma` (counted on the NAK listing: 2–6 per `hmma` in the K loop, v8r / v8n 17–19 counted the same way).
//! Six programs from one source (`tools/nak/mm_tc_v9.comp`, second NAK tool, Mesa 26.3.1, SM 8.6):
//!
//! - 128×128 blocks, 256 threads: [`MM_TC_V9_NN`], [`MM_TC_V9_NT`], [`MM_TC_V9_TN`];
//! - 128×64 blocks, 128 threads: [`MM_TC_V9N_NN`], [`MM_TC_V9N_NT`], [`MM_TC_V9N_TN`].
//!
//! `_nt` = op(B) = Bᵀ ([`tc::TB`]), `_tn` = op(A) = Aᵀ ([`tc::TA`]), `_nn` = neither. **The transposes are fixed in the
//! program**: the flags word is read only for [`tc::BIAS`], so a program launched with TA / TB bits that are not its
//! own would compute another product — [`pick`] and [`fits`] refuse that. There are no bound checks either: only
//! products with m a multiple of 128, n a multiple of the block width, k a multiple of 32 and the `mm_tc_v4` alignment
//! ([`fits`]). The same constant buffer as `mm_tc` ([`tc::Args::cbuf`], push constants at 0x700).
//!
//! Shared memory: two stages of (128 + BN) rows × 80 B (32 f16 + 8 of padding): 40 960 B (v9) / 30 720 B (v9n). At
//! the 64 KiB step that is **1 block per SM for v9 and 2 for v9n** (shared-bound; registers would allow 2 / 3) — the
//! 100 KiB step of SM 8.6 would give 2 / 3, but [`crate::qmd`] does not encode it (new for the board, not done here).
//! The CPU model is `gpu_sim::cmdproc::mm_tc_v9_*_on_cpu`. Tested **only in SIMULARE**; nothing here has run on a board.

use crate::mm_tc as tc;
use crate::qmd::{MAX_SHARED_BYTES, SharedMemory};

/// `tools/nak/out2/mm_tc_v9_nn.sm86.sass`: 128×128, op(A) = A, op(B) = B.
pub const MM_TC_V9_NN: &[u8] = include_bytes!("../../../tools/nak/out2/mm_tc_v9_nn.sm86.sass");
/// `tools/nak/out2/mm_tc_v9_nt.sm86.sass`: 128×128, op(B) = Bᵀ.
pub const MM_TC_V9_NT: &[u8] = include_bytes!("../../../tools/nak/out2/mm_tc_v9_nt.sm86.sass");
/// `tools/nak/out2/mm_tc_v9_tn.sm86.sass`: 128×128, op(A) = Aᵀ.
pub const MM_TC_V9_TN: &[u8] = include_bytes!("../../../tools/nak/out2/mm_tc_v9_tn.sm86.sass");
/// `tools/nak/out2/mm_tc_v9n_nn.sm86.sass`: 128×64, op(A) = A, op(B) = B.
pub const MM_TC_V9N_NN: &[u8] = include_bytes!("../../../tools/nak/out2/mm_tc_v9n_nn.sm86.sass");
/// `tools/nak/out2/mm_tc_v9n_nt.sm86.sass`: 128×64, op(B) = Bᵀ.
pub const MM_TC_V9N_NT: &[u8] = include_bytes!("../../../tools/nak/out2/mm_tc_v9n_nt.sm86.sass");
/// `tools/nak/out2/mm_tc_v9n_tn.sm86.sass`: 128×64, op(A) = Aᵀ.
pub const MM_TC_V9N_TN: &[u8] = include_bytes!("../../../tools/nak/out2/mm_tc_v9n_tn.sm86.sass");

/// One of the six programs.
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
    /// The TA / TB bits this program computes (`tc::TA`, `tc::TB` or 0).
    pub trans: u32,
}

pub const V9_NN: Program = Program {
    name: "mm_tc_v9_nn",
    code: MM_TC_V9_NN,
    sha256: "d495cb3c1b5fe1f1437118a3c6a016ce42af6ed66b814c6274e250916c9b92c4",
    registers: 136,
    narrow: false,
    trans: 0,
};
pub const V9_NT: Program = Program {
    name: "mm_tc_v9_nt",
    code: MM_TC_V9_NT,
    sha256: "148df34daa4ef678e0115a605db104e9cc2235e4bc164ebdf90f861b46e81ce8",
    registers: 128,
    narrow: false,
    trans: tc::TB,
};
pub const V9_TN: Program = Program {
    name: "mm_tc_v9_tn",
    code: MM_TC_V9_TN,
    sha256: "17c55b37a1bae218918f0dfd234c9e795de6c4589f74fc34940c782bb4fb665d",
    registers: 128,
    narrow: false,
    trans: tc::TA,
};
pub const V9N_NN: Program = Program {
    name: "mm_tc_v9n_nn",
    code: MM_TC_V9N_NN,
    sha256: "1580e6d01c39194466bfecb43c4a4a5f6119852c9d5a2a1f65551098a5d725ef",
    registers: 168,
    narrow: true,
    trans: 0,
};
pub const V9N_NT: Program = Program {
    name: "mm_tc_v9n_nt",
    code: MM_TC_V9N_NT,
    sha256: "a301ef695ce49b4598630acfb27d1feaed853698ffc6f342ba484fa68fec39b3",
    registers: 160,
    narrow: true,
    trans: tc::TB,
};
pub const V9N_TN: Program = Program {
    name: "mm_tc_v9n_tn",
    code: MM_TC_V9N_TN,
    sha256: "47d1626d2c502d54cca5d027a3bc74ff974be4dfd59471f734cec8bb197be2e9",
    registers: 160,
    narrow: true,
    trans: tc::TA,
};
/// All six, in a fixed order.
pub const PROGRAMS: [Program; 6] = [V9_NN, V9_NT, V9_TN, V9N_NN, V9N_NT, V9N_TN];

/// Threads per block of the 128×128 programs.
pub const BLOCK: [u32; 3] = [256, 1, 1];
/// Threads per block of the 128×64 programs.
pub const BLOCK_N: [u32; 3] = [128, 1, 1];
/// Rows of C per block (all six).
pub const BLOCK_M: u32 = 128;
/// K per slice (k must be a multiple of it).
pub const BLOCK_K: u32 = 32;
/// Shared memory of the 128×128 programs: two stages of (128 + 128) rows × 80 B; the output scratch reuses them.
pub const SHARED: SharedMemory = SharedMemory {
    bytes: 2 * (128 + 128) * 80,
    max_bytes: MAX_SHARED_BYTES,
    barriers: 1,
};
/// Shared memory of the 128×64 programs: two stages of (128 + 64) rows × 80 B.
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
        if self.narrow { BLOCK_N } else { BLOCK }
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

/// May `p` run this product? Its own TA / TB bits (no other flag but BIAS), m % 128, n % block width, k % 32 (all
/// non-zero), and [`crate::mm_tc_v4::fits`] (stored rows multiples of 4, A and B addresses multiples of 16). Then no
/// load, no fragment and no store of the program falls outside its matrix. `false` → v8 / v7 / `mm_tc_pf`.
pub fn fits(p: &Program, args: &tc::Args) -> bool {
    args.flags & !(tc::TA | tc::TB | tc::BIAS) == 0
        && args.flags & (tc::TA | tc::TB) == p.trans
        && args.m != 0
        && args.n != 0
        && args.k != 0
        && args.m.is_multiple_of(BLOCK_M)
        && args.n.is_multiple_of(p.block_ncols())
        && args.k.is_multiple_of(BLOCK_K)
        && args.c.is_multiple_of(4)
        && crate::mm_tc_v4::fits(args)
}

/// The v9 program for this product and block width, if one fits: the one whose TA / TB bits are the product's
/// (TA and TB together has none). `None` → stay on v8 / v7.
pub fn pick(args: &tc::Args, narrow: bool) -> Option<Program> {
    PROGRAMS
        .iter()
        .find(|p| p.narrow == narrow && p.trans == args.flags & (tc::TA | tc::TB))
        .filter(|p| fits(p, args))
        .copied()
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
            assert_ne!(p.code, crate::mm_tc_v8r::MM_TC_V8R);
        }
        for (i, p) in PROGRAMS.iter().enumerate() {
            for q in &PROGRAMS[i + 1..] {
                assert_ne!(p.code, q.code, "{} {}", p.name, q.name);
            }
        }
    }

    /// X2 (CALCUL, the listing): registers ≤ 168 on v9n (3 blocks by registers), ≤ 128 on v9 _nt / _tn (2 blocks);
    /// v9 _nn has 136 (1 block). At the 64 KiB step shared memory binds first: 1 (v9) / 2 (v9n) blocks per SM.
    #[test]
    fn occupancy_at_64_kib() {
        for p in PROGRAMS {
            let k = Kernel {
                name: p.name,
                threads: p.block()[0],
                registers: p.registers,
                shared_bytes: p.shared().bytes,
            };
            let by_regs = blocks_without_shared(&SM86, &k).unwrap().blocks;
            let want_regs = match (p.narrow, p.trans) {
                (true, _) => 3,
                (false, 0) => 1,
                (false, _) => 2,
            };
            assert_eq!(by_regs, want_regs, "{}", p.name);
            for r in [Reserve::None, Reserve::OneKib] {
                let b = blocks_per_sm(&SM86, &k, 64 << 10, r).unwrap().blocks;
                assert_eq!(b, if p.narrow { 2 } else { 1 }, "{}", p.name);
            }
        }
        assert_eq!((SHARED.bytes, SHARED_N.bytes), (40_960, 30_720));
    }

    /// Z2 (`docs/C-168_P3_V9_TREAPTA_100K.md`, CALCUL): at the 100 KiB step v9n goes 2 → 3 blocks per SM, v9 _nt / _tn
    /// 1 → 2, v9 _nn stays 1 (registers), with both readings of the 1 KiB reserve.
    #[test]
    fn occupancy_at_100_kib_z2() {
        for p in PROGRAMS {
            let k = Kernel {
                name: p.name,
                threads: p.block()[0],
                registers: p.registers,
                shared_bytes: p.shared().bytes,
            };
            let want = match (p.narrow, p.trans) {
                (true, _) => 3,
                (false, 0) => 1,
                (false, _) => 2,
            };
            for r in [Reserve::None, Reserve::OneKib] {
                let at64 = blocks_per_sm(&SM86, &k, 64 << 10, r).unwrap().blocks;
                let at100 = blocks_per_sm(&SM86, &k, crate::qmd::SM_CONFIG_STEP_100K, r)
                    .unwrap()
                    .blocks;
                assert_eq!(at100, want, "{} {r:?}", p.name);
                assert!(at100 >= at64, "{}", p.name);
            }
        }
    }

    #[test]
    fn fits_and_pick_on_the_513_forms() {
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
        // forward (TB), dX (none), dW (TA) at lot 6
        let fwd = a(6144, 2304, 768, tc::TB);
        let dx = a(6144, 768, 2304, 0);
        let dw = a(768, 2304, 6144, tc::TA);
        assert_eq!(pick(&fwd, true), Some(V9N_NT));
        assert_eq!(pick(&fwd, false), Some(V9_NT));
        assert_eq!(pick(&dx, true), Some(V9N_NN));
        assert_eq!(pick(&dw, true), Some(V9N_TN));
        assert_eq!(V9N_NT.grid(&fwd), [36, 48, 1]);
        assert_eq!(V9_NT.grid(&fwd), [18, 48, 1]);
        // the program's transposes only
        assert!(!fits(&V9N_NN, &fwd));
        assert!(fits(&V9N_NT, &fwd));
        // TA and TB together: no program
        assert_eq!(pick(&a(768, 768, 768, tc::TA | tc::TB), true), None);
        // not aligned: refused
        assert_eq!(pick(&a(6144, 2304, 784, tc::TB), true), None); // k % 32
        assert_eq!(pick(&a(6100, 2304, 768, tc::TB), true), None); // m % 128
        assert_eq!(pick(&a(6144, 2336, 768, tc::TB), true), None); // n % 64
        assert_eq!(pick(&a(6144, 2240, 768, tc::TB), false), None); // n % 128
        assert!(pick(&a(6144, 2240, 768, tc::TB), true).is_some());
        assert_eq!(pick(&tc::Args { a: 0x1008, ..fwd }, true), None);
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
}
