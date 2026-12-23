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

// ---- C-169 S3a (session 314, `docs/C-169_PAS_8BITI_PLAN.md` §11): the scale back in the ending -----------------------

/// `tools/nak/out2/mm_s8_v9_nt_rs.sm86.sass`: `mm_s8_v9.comp` with `-DRESCALE`, 128×128 blocks, 256 threads.
pub const MM_S8_V9_NT_RS: &[u8] =
    include_bytes!("../../../tools/nak/out2/mm_s8_v9_nt_rs.sm86.sass");
/// `tools/nak/out2/mm_s8_v9n_nt_rs.sm86.sass`: `mm_s8_v9.comp` with `-DV9N -DRESCALE`, 128×64 blocks, 128 threads.
pub const MM_S8_V9N_NT_RS: &[u8] =
    include_bytes!("../../../tools/nak/out2/mm_s8_v9n_nt_rs.sm86.sass");

/// `mm_s8_v9_nt` whose ending writes `y = (f32(p) · sa[r]) · sb[c] (+ bias[c], f32)` instead of the i32 sum.
pub const V9_NT_RS: Program = Program {
    name: "mm_s8_v9_nt_rs",
    code: MM_S8_V9_NT_RS,
    sha256: "235d62ee59a4e13ae4a42fed808d8d434f16f548d6766bc4db4c6fa58b7dbc5b",
    registers: 112,
    narrow: false,
};
/// `mm_s8_v9n_nt` with the scale back in the ending: **the one proposed for the step** (S3a).
pub const V9N_NT_RS: Program = Program {
    name: "mm_s8_v9n_nt_rs",
    code: MM_S8_V9N_NT_RS,
    sha256: "4671a8ce5d2e25da49fb815c971cc1d41b55bcb03ef9e9555c55131c934fbb44",
    registers: 128,
    narrow: true,
};
/// Both scale-back programs, the narrow one first.
pub const RS_PROGRAMS: [Program; 2] = [V9N_NT_RS, V9_NT_RS];

/// Where the two scale vectors go in constant buffer 0 (after `mm_s8`'s 48 bytes at 0x700).
pub const SA_AT: usize = tc::PUSH_BASE + 0x30;
pub const SB_AT: usize = tc::PUSH_BASE + 0x38;

/// One product with the scale back in the ending: `mm.c` receives f32 (m × n), `mm.bias` (with BIAS) is f32 [n],
/// `sa` f32 [m] (one scale per row of op(A)), `sb` f32 [n] (one per row of op(B)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RsArgs {
    pub mm: tc::Args,
    pub sa: u64,
    pub sb: u64,
}

/// May `p` (one of [`RS_PROGRAMS`]) run this product? [`fits`] for the product, plus `sa` at a multiple of 4 and `sb`
/// at a multiple of 16 (read as vec4), both non-zero, and K small enough that every sum stays in i32.
pub fn fits_rs(p: &Program, args: &RsArgs) -> bool {
    fits(p, &args.mm)
        && args.sa != 0
        && args.sb != 0
        && args.sa.is_multiple_of(4)
        && args.sb.is_multiple_of(16)
        && (args.mm.k as usize) <= gpu_compute::q8_step::MAX_K
}

/// The scale-back program of this block width for this product, if it fits. `None` → the separate chain
/// (`mm_s8_v9*_nt` then `crate::q8_step::RESCALE`).
pub fn pick_rs(args: &RsArgs, narrow: bool) -> Option<Program> {
    RS_PROGRAMS
        .iter()
        .find(|p| p.narrow == narrow)
        .filter(|p| fits_rs(p, args))
        .copied()
}

/// Constant buffer 0: [`tc::Args::cbuf`] with `sa` at 0x730 and `sb` at 0x738; `None` when the program does not fit.
pub fn cbuf_rs(p: &Program, args: &RsArgs) -> Option<[u8; CBUF_BYTES]> {
    if !fits_rs(p, args) {
        return None;
    }
    let mut cb = args.mm.cbuf()?;
    cb[SA_AT..SA_AT + 8].copy_from_slice(&args.sa.to_le_bytes());
    cb[SB_AT..SB_AT + 8].copy_from_slice(&args.sb.to_le_bytes());
    Some(cb)
}

// ---- C-169 S3b (session 315, `docs/C-169_PAS_8BITI_PLAN.md` §13): today's tails after the scale, narrow only -------
/// `tools/nak/out2/mm_s8_v9n_nt_rs_res.sm86.sass`: `-DV9N -DRESCALE -DRES`.
pub const MM_S8_V9N_NT_RS_RES: &[u8] =
    include_bytes!("../../../tools/nak/out2/mm_s8_v9n_nt_rs_res.sm86.sass");
/// `tools/nak/out2/mm_s8_v9n_nt_rs_geluf.sm86.sass`: `-DV9N -DRESCALE -DGELU_FWD`.
pub const MM_S8_V9N_NT_RS_GELUF: &[u8] =
    include_bytes!("../../../tools/nak/out2/mm_s8_v9n_nt_rs_geluf.sm86.sass");
/// `tools/nak/out2/mm_s8_v9n_nt_rs_gelu.sm86.sass`: `-DV9N -DRESCALE -DGELU`.
pub const MM_S8_V9N_NT_RS_GELU: &[u8] =
    include_bytes!("../../../tools/nak/out2/mm_s8_v9n_nt_rs_gelu.sm86.sass");

/// [`V9N_NT_RS`] then `C = y + res` (the residual add of `vadd`, one f32 add): `out` and `proj` forward.
pub const V9N_NT_RS_RES: Program = Program {
    name: "mm_s8_v9n_nt_rs_res",
    code: MM_S8_V9N_NT_RS_RES,
    sha256: "c55daace4a4daeaa4b24e34872c1f7b7b514bba0caed8c5fd8459218b3ada63f",
    registers: 128,
    narrow: true,
};
/// [`V9N_NT_RS`] (C = u) and `act = gelu_tr` mode 0 of u: `fc` forward.
pub const V9N_NT_RS_GELUF: Program = Program {
    name: "mm_s8_v9n_nt_rs_geluf",
    code: MM_S8_V9N_NT_RS_GELUF,
    sha256: "a74c137a569e82d1c25b33df043df4bc231dda41770457055acf4adf61986cc2",
    registers: 128,
    narrow: true,
};
/// [`V9N_NT_RS`] without bias, then `C = v · GELU'(u)` (u at the bias slot, `mm_tc_gelu`'s store): `proj` dX.
pub const V9N_NT_RS_GELU: Program = Program {
    name: "mm_s8_v9n_nt_rs_gelu",
    code: MM_S8_V9N_NT_RS_GELU,
    sha256: "74fbdba179f4244cba592f2a81ee8a4774a602a5374df01679b1912557f79321",
    registers: 128,
    narrow: true,
};
/// The three tail programs, in [`Tail`] order.
pub const TAIL_PROGRAMS: [Program; 3] = [V9N_NT_RS_RES, V9N_NT_RS_GELUF, V9N_NT_RS_GELU];

// C-169 S7 (session 349, docs/C-169_PAS_8BITI_PLAN.md §48): the four step programs compiled with -DPF — the ending's
// reads of the next 16x8 piece (sa, sb, bias, res / u) issued before the current piece is worked. The same Args, block,
// grid, shared memory and registers (128) as the program each one replaces, the same arithmetic on the same values:
// the OS loads the `_pf` code where it loads today's (or at a new address given in `q8_train::Q8Programs`) and
// nothing else changes. Compiled (CALCUL); nothing here has run on a board.
pub const MM_S8_V9N_NT_RS_PF: &[u8] =
    include_bytes!("../../../tools/nak/out2/mm_s8_v9n_nt_rs_pf.sm86.sass");
pub const MM_S8_V9N_NT_RS_RES_PF: &[u8] =
    include_bytes!("../../../tools/nak/out2/mm_s8_v9n_nt_rs_res_pf.sm86.sass");
pub const MM_S8_V9N_NT_RS_GELUF_PF: &[u8] =
    include_bytes!("../../../tools/nak/out2/mm_s8_v9n_nt_rs_geluf_pf.sm86.sass");
pub const MM_S8_V9N_NT_RS_GELU_PF: &[u8] =
    include_bytes!("../../../tools/nak/out2/mm_s8_v9n_nt_rs_gelu_pf.sm86.sass");

/// [`V9N_NT_RS`] with the ending's reads issued one piece ahead (S7).
pub const V9N_NT_RS_PF: Program = Program {
    name: "mm_s8_v9n_nt_rs_pf",
    code: MM_S8_V9N_NT_RS_PF,
    sha256: "bdcceab2da21df99b1877ea0e11cce0c0580b64d366121e4b1fda5271192d55d",
    registers: 128,
    narrow: true,
};
/// [`V9N_NT_RS_RES`] with the ending's reads (sa, sb, bias, res) issued one piece ahead (S7).
pub const V9N_NT_RS_RES_PF: Program = Program {
    name: "mm_s8_v9n_nt_rs_res_pf",
    code: MM_S8_V9N_NT_RS_RES_PF,
    sha256: "4e9c9abb5a9eb70e0a7b1f88c71d1b39ef3168b5ec00dcd2d36d6b1dcdc4de28",
    registers: 128,
    narrow: true,
};
/// [`V9N_NT_RS_GELUF`] with the ending's reads (sa, sb, bias) issued one piece ahead (S7).
pub const V9N_NT_RS_GELUF_PF: Program = Program {
    name: "mm_s8_v9n_nt_rs_geluf_pf",
    code: MM_S8_V9N_NT_RS_GELUF_PF,
    sha256: "3831b6e858fee413bdc66edcc0d16afd0849b94276db585a8174289e1e16e3a5",
    registers: 128,
    narrow: true,
};
/// [`V9N_NT_RS_GELU`] with the ending's reads (sa, sb, u) issued one piece ahead (S7).
pub const V9N_NT_RS_GELU_PF: Program = Program {
    name: "mm_s8_v9n_nt_rs_gelu_pf",
    code: MM_S8_V9N_NT_RS_GELU_PF,
    sha256: "761c5d1fd7aeae41cee10588992e8602595646a98e71317f362d2d62f02961a0",
    registers: 128,
    narrow: true,
};
/// The four S7 programs, in the order of the programs they replace: [`V9N_NT_RS`], then the [`TAIL_PROGRAMS`].
pub const PF_PROGRAMS: [Program; 4] = [
    V9N_NT_RS_PF,
    V9N_NT_RS_RES_PF,
    V9N_NT_RS_GELUF_PF,
    V9N_NT_RS_GELU_PF,
];

/// The S7 twin of a step program (`None` for any other program): the same QMD fields, another code.
pub fn pf_of(p: &Program) -> Option<Program> {
    [V9N_NT_RS, V9N_NT_RS_RES, V9N_NT_RS_GELUF, V9N_NT_RS_GELU]
        .iter()
        .zip(PF_PROGRAMS)
        .find(|(q, _)| q.name == p.name && q.code == p.code)
        .map(|(_, pf)| pf)
}

/// Where `res` / `act` go in constant buffer 0 (after `sa`, `sb`). [`Tail::GeluBack`] puts u at the bias slot instead.
pub const TAIL_AT: usize = tc::PUSH_BASE + 0x40;

/// Which of today's tails follows the scale.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tail {
    /// `C = (y + bias) + res`; `tail` = res, f32 [m, n].
    Res,
    /// `C = u = y + bias`, `act = gelu(u)`; `tail` = act, f32 [m, n] (written).
    GeluFwd,
    /// `C = y · GELU'(u)` (no bias); `tail` = u, f32 [m, n].
    GeluBack,
}

impl Tail {
    /// The program of this tail.
    pub const fn program(self) -> Program {
        match self {
            Tail::Res => V9N_NT_RS_RES,
            Tail::GeluFwd => V9N_NT_RS_GELUF,
            Tail::GeluBack => V9N_NT_RS_GELU,
        }
    }
}

/// One product with the scale and a tail in the ending: [`RsArgs`] plus the tail's f32 [m, n] matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TailArgs {
    pub rs: RsArgs,
    pub tail: Tail,
    pub mat: u64,
}

impl TailArgs {
    /// Does `[va, va + len)` overlap any matrix or vector the launch reads or writes, other than the tail's own?
    fn tail_overlaps(&self) -> bool {
        let a = &self.rs.mm;
        let (m, n, k) = (u64::from(a.m), u64::from(a.n), u64::from(a.k));
        let (va, len) = (self.mat, 4 * m * n);
        let over = |x: u64, xl: u64| va < x + xl && x < va + len;
        over(a.a, m * k)
            || over(a.b, n * k)
            || over(a.c, 4 * m * n)
            || over(self.rs.sa, 4 * m)
            || over(self.rs.sb, 4 * n)
            || (a.flags & tc::BIAS != 0 && over(a.bias, 4 * n))
    }
}

/// May the tail program run this product? [`fits_rs`] for [`V9N_NT_RS`], the tail matrix non-zero, at a multiple of 16
/// and overlapping nothing else; for [`Tail::GeluBack`] no BIAS (u takes the bias slot). `false` → the separate chain
/// ([`V9N_NT_RS`] then `vadd` / `gelu_tr`).
pub fn fits_tail(args: &TailArgs) -> bool {
    fits_rs(&V9N_NT_RS, &args.rs)
        && args.mat != 0
        && args.mat.is_multiple_of(16)
        && !args.tail_overlaps()
        && (args.tail != Tail::GeluBack || args.rs.mm.flags & tc::BIAS == 0)
}

/// Constant buffer 0: [`cbuf_rs`] plus the tail matrix at [`TAIL_AT`] (u at the bias slot for [`Tail::GeluBack`]);
/// `None` when the program does not fit.
pub fn cbuf_tail(args: &TailArgs) -> Option<[u8; CBUF_BYTES]> {
    if !fits_tail(args) {
        return None;
    }
    let mut cb = cbuf_rs(&V9N_NT_RS, &args.rs)?;
    let at = match args.tail {
        Tail::GeluBack => tc::PUSH_BASE + 0x18,
        _ => TAIL_AT,
    };
    cb[at..at + 8].copy_from_slice(&args.mat.to_le_bytes());
    Some(cb)
}

// ---- C-210 VITEZA nr. 5 step (2) (session 489, `docs/C-210_V5_ADUNAREA_IN_COADA.md` §2): dW added into `acc` ------
// No new program: [`V9N_NT_RS_RES`] run with its tail matrix AT C (`res = C = acc`) is `acc = y + acc`. On the NAK
// listing every one of its 16 global stores of C is preceded, with no other global store in between, by the 16-byte
// load of `res` with the same offset register, and the stored value is the sum with the loaded one: each element of
// C is read, then written, by the one thread that owns it, and never read after that. A PARTIAL overlap of `res` and
// C would be a race between threads and stays refused ([`fits_tail`] still refuses `res` = C as before).

/// May the micro-batches 1 … n−1 of a dW product add straight into `acc` ([`cbuf_rs_add`])? [`fits_rs`] for
/// [`V9N_NT_RS_RES`] with `mm.c` = `acc`, no BIAS (dW has none), and `acc` overlapping neither A, B nor the scales.
pub fn fits_rs_add(args: &RsArgs) -> bool {
    let a = &args.mm;
    let (m, n, k) = (u64::from(a.m), u64::from(a.n), u64::from(a.k));
    let (va, len) = (a.c, 4 * m * n);
    let over = |x: u64, xl: u64| va < x + xl && x < va + len;
    fits_rs(&V9N_NT_RS_RES, args)
        && a.flags == tc::TB
        && a.c != 0
        && !(over(a.a, m * k) || over(a.b, n * k) || over(args.sa, 4 * m) || over(args.sb, 4 * n))
}

/// Constant buffer 0 of [`V9N_NT_RS_RES`] for `acc = y + acc` (`acc` = `args.mm.c`, also written at [`TAIL_AT`]);
/// `None` when it does not fit ([`fits_rs_add`]).
pub fn cbuf_rs_add(args: &RsArgs) -> Option<[u8; CBUF_BYTES]> {
    if !fits_rs_add(args) {
        return None;
    }
    let mut cb = cbuf_rs(&V9N_NT_RS_RES, args)?;
    cb[TAIL_AT..TAIL_AT + 8].copy_from_slice(&args.mm.c.to_le_bytes());
    Some(cb)
}

/// One micro-batch of a dW product straight into `acc` (`args.mm.c`): [`crate::colsum_tab::SumInto::Write`] (micro-
/// batch 0) = [`V9N_NT_RS`], `acc = y`; [`crate::colsum_tab::SumInto::Add`] (1 … n−1) = [`V9N_NT_RS_RES`] with
/// `res = acc`, `acc = y + acc`. The program and its constant buffer, or `None` when the product does not fit.
pub fn dw_into(
    args: &RsArgs,
    into: crate::colsum_tab::SumInto,
) -> Option<(Program, [u8; CBUF_BYTES])> {
    use crate::colsum_tab::SumInto;
    match into {
        SumInto::Write if fits_rs_add(args) => Some((V9N_NT_RS, cbuf_rs(&V9N_NT_RS, args)?)),
        SumInto::Write => None,
        SumInto::Add => Some((V9N_NT_RS_RES, cbuf_rs_add(args)?)),
    }
}

// ---- C-169 §63 (session 359, `docs/C-169_PAS_8BITI_PLAN.md` §63–§64): the split probe's MEASURING program -----------
/// `tools/nak/out2/mm_s8_v9n_nt_rs_ns.sm86.sass`: `mm_s8_v9.comp` with `-DV9N -DRESCALE -DNOSTORE`.
pub const MM_S8_V9N_NT_RS_NS: &[u8] =
    include_bytes!("../../../tools/nak/out2/mm_s8_v9n_nt_rs_ns.sm86.sass");

/// D2 of the probe `--mm-s8-desparte`: [`V9N_NT_RS`]'s K loop (the same 127 instructions on the listing) and value y,
/// but an element of C is written only when its f32 bits equal the sentinel at [`SENTINEL_AT`] — with
/// [`PROBE_SENTINEL`] nothing is written, so the launch times the ending without its stores. A MEASURING program:
/// never in the step (C stays unwritten). The same block, grid, shared memory and registers (128) as [`V9N_NT_RS`].
pub const V9N_NT_RS_NS: Program = Program {
    name: "mm_s8_v9n_nt_rs_ns",
    code: MM_S8_V9N_NT_RS_NS,
    sha256: "646e2173cdec9843fa66824b59a3bb8ae452b2a95b758989ce35f4ffad1c35d2",
    registers: 128,
    narrow: true,
};

/// Where the sentinel (u32, f32 bits) goes in constant buffer 0 (after `sa`, `sb`; 0x744 stays 0).
pub const SENTINEL_AT: usize = tc::PUSH_BASE + 0x40;

/// A sentinel no element of C can take: a signalling NaN. The board's FMUL / FADD return finite values, ±inf or the
/// quiet canonical NaN, never a signalling one, so with this sentinel [`V9N_NT_RS_NS`] writes nothing.
pub const PROBE_SENTINEL: u32 = 0x7fa5_5a5a;

/// Constant buffer 0 for [`V9N_NT_RS_NS`]: [`cbuf_rs`] (for [`V9N_NT_RS`]: the same checks) plus `sentinel` at
/// [`SENTINEL_AT`]; `None` when the product does not fit.
pub fn cbuf_rs_ns(args: &RsArgs, sentinel: u32) -> Option<[u8; CBUF_BYTES]> {
    let mut cb = cbuf_rs(&V9N_NT_RS, args)?;
    cb[SENTINEL_AT..SENTINEL_AT + 4].copy_from_slice(&sentinel.to_le_bytes());
    Some(cb)
}

// ---- C-169 §70 (session 365, `docs/C-169_PAS_8BITI_PLAN.md` §69–§71): the persistent program --------------------
/// `tools/nak/out2/mm_s8_v9n_nt_rs_pp.sm86.sass`: `mm_s8_v9.comp` with `-DV9N -DRESCALE -DPERSIST`.
pub const MM_S8_V9N_NT_RS_PP: &[u8] =
    include_bytes!("../../../tools/nak/out2/mm_s8_v9n_nt_rs_pp.sm86.sass");

/// [`V9N_NT_RS`] with persistent blocks: at most [`PP_GRID`] blocks, block b works the 128×64 tiles b, b + 144, …
/// (tile t = row tile t / (n / 64), column tile t % (n / 64)), at most [`PP_ROUNDS`] of them, and issues the loads of
/// its next tile's first slice before the ending of the current one. Every tile runs `_rs`'s K loop and ending (the
/// six rounds are written one after the other: 100 080 B, 6 clean K loops of 117–128 instructions, 32 `imma` each):
/// the same bits in C. 160 registers (3 blocks of 128 threads still fit on an SM: 3 × 20 480 ≤ 65 536); the same block
/// and shared memory as [`V9N_NT_RS`]; the grid is [`grid_pp`], cbuf0 [`cbuf_rs_pp`]. SIMULARE only.
pub const V9N_NT_RS_PP: Program = Program {
    name: "mm_s8_v9n_nt_rs_pp",
    code: MM_S8_V9N_NT_RS_PP,
    sha256: "9210c22a0db46462af4b4bad8a0154189633405b6f8978bb4e6bbb0be09151e0",
    registers: 160,
    narrow: true,
};

/// Blocks of the persistent grid (`PP_GRID` in `mm_s8_v9.comp`): 48 SM × 3 blocks of 30 KiB.
pub const PP_GRID: u32 = 144;
/// Where `tiles_x` (u32, n / 64) and `tiles` (u32, all tiles) go in constant buffer 0 (after `sa`, `sb`).
pub const TILES_X_AT: usize = tc::PUSH_BASE + 0x40;
pub const TILES_AT: usize = tc::PUSH_BASE + 0x44;

/// The most tiles one persistent block works (`PP_ROUNDS` in `mm_s8_v9.comp`): 6 × 144 = 864 = the largest product of
/// the step at lot 6 (`inainte qkv`).
pub const PP_ROUNDS: u32 = 6;

/// 128×64 tiles of the product (`None` when [`V9N_NT_RS`] does not fit it, or above [`PP_ROUNDS`] × [`PP_GRID`]:
/// such a product stays on [`V9N_NT_RS`]).
pub fn tiles_pp(args: &RsArgs) -> Option<u32> {
    fits_rs(&V9N_NT_RS, args).then_some(())?;
    (args.mm.n / 64)
        .checked_mul(args.mm.m / BLOCK_M)
        .filter(|t| *t <= PP_ROUNDS * PP_GRID)
}

/// The persistent grid: `[min(tiles, 144), 1, 1]` (`None` when the product does not fit).
pub fn grid_pp(args: &RsArgs) -> Option<[u32; 3]> {
    Some([tiles_pp(args)?.min(PP_GRID), 1, 1])
}

/// Constant buffer 0 for [`V9N_NT_RS_PP`]: [`cbuf_rs`] for [`V9N_NT_RS`] (the same checks) plus `tiles_x` at
/// [`TILES_X_AT`] and `tiles` at [`TILES_AT`]; `None` when the product does not fit.
pub fn cbuf_rs_pp(args: &RsArgs) -> Option<[u8; CBUF_BYTES]> {
    let tiles = tiles_pp(args)?;
    let mut cb = cbuf_rs(&V9N_NT_RS, args)?;
    cb[TILES_X_AT..TILES_X_AT + 4].copy_from_slice(&(args.mm.n / 64).to_le_bytes());
    cb[TILES_AT..TILES_AT + 4].copy_from_slice(&tiles.to_le_bytes());
    Some(cb)
}

// ---- C-169 §77 (session 373, `docs/C-169_PAS_8BITI_PLAN.md` §77): the producers write q8_wmax's partial maxima ---------
/// `tools/nak/out2/mm_s8_v9n_nt_rs_gelu_pm.sm86.sass`: `mm_s8_v9.comp` with `-DV9N -DRESCALE -DGELU -DPMAX`.
pub const MM_S8_V9N_NT_RS_GELU_PM: &[u8] =
    include_bytes!("../../../tools/nak/out2/mm_s8_v9n_nt_rs_gelu_pm.sm86.sass");
/// `tools/nak/out2/mm_s8_v9n_nt_rs_geluf_pm.sm86.sass`: `mm_s8_v9.comp` with `-DV9N -DRESCALE -DGELU_FWD -DPMAX`.
pub const MM_S8_V9N_NT_RS_GELUF_PM: &[u8] =
    include_bytes!("../../../tools/nak/out2/mm_s8_v9n_nt_rs_geluf_pm.sm86.sass");

/// [`V9N_NT_RS_GELU`] (the same C, bit for bit) that also writes, from the values it stores, the partial maxima
/// `q8_wmax` would take from C: row partials on 64 columns [m, n/64], then column partials [m/64, n] (f32 ≥ +0), at the
/// `pm` of [`PM_AT`]. `proj` dX → the dY of the `fc` pair. SIMULARE only; nothing here has run on a board.
pub const V9N_NT_RS_GELU_PM: Program = Program {
    name: "mm_s8_v9n_nt_rs_gelu_pm",
    code: MM_S8_V9N_NT_RS_GELU_PM,
    sha256: "86473cbeed1b0d8b2d3e556e03699e3c2f7e2320cd0e85c925369d5fbf0660f8",
    registers: 128,
    narrow: true,
};
/// [`V9N_NT_RS_GELUF`] (the same C and act, bit for bit) that also writes `act`'s partial maxima in the form of
/// [`V9N_NT_RS_GELU_PM`]. `fc` forward → the X of the `proj` pair. SIMULARE only.
pub const V9N_NT_RS_GELUF_PM: Program = Program {
    name: "mm_s8_v9n_nt_rs_geluf_pm",
    code: MM_S8_V9N_NT_RS_GELUF_PM,
    sha256: "002f6d0667d15223eae73b072c5260ec26fb440d9bc6e14df3f6c439626215d8",
    registers: 128,
    narrow: true,
};
/// Where `pm` (u64, a multiple of 16) goes in constant buffer 0 (after `sa`, `sb` and the tail slot, which
/// [`Tail::GeluBack`] leaves unused).
pub const PM_AT: usize = tc::PUSH_BASE + 0x48;

/// Floats of the partials one `_pm` launch writes for C [m, n]: m · n/64 + m/64 · n.
pub const fn pm_floats(m: u32, n: u32) -> u64 {
    m as u64 * (n / 64) as u64 + (m / 64) as u64 * n as u64
}

impl Tail {
    /// C-169 §77: the `_pm` twin of this tail's program (`None` for [`Tail::Res`]: its C is not a pair's matrix).
    pub const fn program_pm(self) -> Option<Program> {
        match self {
            Tail::Res => None,
            Tail::GeluFwd => Some(V9N_NT_RS_GELUF_PM),
            Tail::GeluBack => Some(V9N_NT_RS_GELU_PM),
        }
    }
}

/// May the `_pm` program of `args.tail` run with the partials at `pm`? [`fits_tail`], a tail with a `_pm` program,
/// `pm` non-zero at a multiple of 16 and its [`pm_floats`] overlapping nothing the launch reads or writes.
pub fn fits_tail_pm(args: &TailArgs, pm: u64) -> bool {
    let a = &args.rs.mm;
    let (m, n, k) = (u64::from(a.m), u64::from(a.n), u64::from(a.k));
    let len = 4 * pm_floats(a.m, a.n);
    let over = |x: u64, xl: u64| pm < x + xl && x < pm + len;
    fits_tail(args)
        && args.tail.program_pm().is_some()
        && pm != 0
        && pm.is_multiple_of(16)
        && !(over(a.a, m * k)
            || over(a.b, n * k)
            || over(a.c, 4 * m * n)
            || over(args.rs.sa, 4 * m)
            || over(args.rs.sb, 4 * n)
            || over(args.mat, 4 * m * n)
            || (a.flags & tc::BIAS != 0 && over(a.bias, 4 * n)))
}

/// Constant buffer 0 for the `_pm` program of `args.tail`: [`cbuf_tail`] plus `pm` at [`PM_AT`]; `None` when it does
/// not fit ([`fits_tail_pm`]).
pub fn cbuf_tail_pm(args: &TailArgs, pm: u64) -> Option<[u8; CBUF_BYTES]> {
    if !fits_tail_pm(args, pm) {
        return None;
    }
    let mut cb = cbuf_tail(args)?;
    cb[PM_AT..PM_AT + 8].copy_from_slice(&pm.to_le_bytes());
    Some(cb)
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
    fn rs_programs_are_the_compiled_ones() {
        for p in RS_PROGRAMS {
            assert_eq!(p.code.len() % 16, 0, "{}", p.name);
            let hex: alloc::string::String = sha256(p.code)
                .iter()
                .map(|b| alloc::format!("{b:02x}"))
                .collect();
            assert_eq!(hex, p.sha256, "{}", p.name);
            for q in PROGRAMS {
                assert_ne!(p.code, q.code, "{} {}", p.name, q.name);
            }
        }
        assert_ne!(V9_NT_RS.code, V9N_NT_RS.code);
    }

    /// K4 (CALCUL): the ending does not lower the blocks per SM (shared memory binds, as for the i32 programs).
    #[test]
    fn rs_occupancy_as_the_i32_programs() {
        for (p, q) in RS_PROGRAMS.iter().zip([V9N_NT, V9_NT]) {
            assert_eq!(p.shared(), q.shared());
            assert_eq!(p.block(), q.block());
            let kr = |x: &Program| Kernel {
                name: x.name,
                threads: x.block()[0],
                registers: x.registers,
                shared_bytes: x.shared().bytes,
            };
            for at in [64 << 10, crate::qmd::SM_CONFIG_STEP_100K] {
                assert_eq!(
                    blocks_per_sm(&SM86, &kr(p), at, Reserve::OneKib)
                        .unwrap()
                        .blocks,
                    blocks_per_sm(&SM86, &kr(&q), at, Reserve::OneKib)
                        .unwrap()
                        .blocks,
                    "{} @{at}",
                    p.name
                );
            }
        }
    }

    #[test]
    fn fits_rs_and_cbuf_rs() {
        let mm = tc::Args {
            a: 0x1000,
            b: 0x2000,
            c: 0x3000,
            bias: 0x4000,
            m: 1024,
            n: 2304,
            k: 768,
            flags: tc::TB | tc::BIAS,
        };
        let r = RsArgs {
            mm,
            sa: 0x5004,
            sb: 0x6000,
        };
        assert_eq!(pick_rs(&r, true), Some(V9N_NT_RS));
        assert_eq!(pick_rs(&r, false), Some(V9_NT_RS));
        let cb = cbuf_rs(&V9N_NT_RS, &r).unwrap();
        assert_eq!(&cb[..SA_AT], &mm.cbuf().unwrap()[..SA_AT]);
        assert_eq!(&cb[SA_AT..SA_AT + 8], &0x5004u64.to_le_bytes());
        assert_eq!(&cb[SB_AT..SB_AT + 8], &0x6000u64.to_le_bytes());
        assert_eq!((SA_AT, SB_AT), (0x730, 0x738));
        // the scales: sa at 4, sb at 16, both present
        for bad in [
            RsArgs { sa: 0, ..r },
            RsArgs { sb: 0, ..r },
            RsArgs { sa: 0x5002, ..r },
            RsArgs { sb: 0x6004, ..r },
        ] {
            assert_eq!(pick_rs(&bad, true), None, "{bad:?}");
            assert_eq!(cbuf_rs(&V9N_NT_RS, &bad), None);
        }
        // the product's own rules still hold (one layout, alignment)
        let other = RsArgs {
            mm: tc::Args {
                flags: tc::TA,
                ..mm
            },
            ..r
        };
        assert_eq!(pick_rs(&other, true), None);
        let k_bad = RsArgs {
            mm: tc::Args { k: 800, ..mm },
            ..r
        };
        assert_eq!(pick_rs(&k_bad, true), None);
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

    /// L1 / L4 (CALCUL): the tail programs are the compiled ones, all different, and keep 3 blocks per SM at 100 KiB.
    #[test]
    fn tail_programs_are_the_compiled_ones() {
        for (t, p) in [Tail::Res, Tail::GeluFwd, Tail::GeluBack]
            .into_iter()
            .zip(TAIL_PROGRAMS)
        {
            assert_eq!(t.program(), p);
            assert!(p.narrow);
            assert_eq!(p.code.len() % 16, 0, "{}", p.name);
            let hex: alloc::string::String = sha256(p.code)
                .iter()
                .map(|b| alloc::format!("{b:02x}"))
                .collect();
            assert_eq!(hex, p.sha256, "{}", p.name);
            assert_ne!(p.code, V9N_NT_RS.code);
            let k = Kernel {
                name: p.name,
                threads: p.block()[0],
                registers: p.registers,
                shared_bytes: p.shared().bytes,
            };
            for r in [Reserve::None, Reserve::OneKib] {
                let at100 = blocks_per_sm(&SM86, &k, crate::qmd::SM_CONFIG_STEP_100K, r)
                    .unwrap()
                    .blocks;
                assert_eq!(at100, 3, "{} {r:?}", p.name);
            }
        }
        assert_ne!(V9N_NT_RS_RES.code, V9N_NT_RS_GELUF.code);
        assert_ne!(V9N_NT_RS_GELUF.code, V9N_NT_RS_GELU.code);
    }

    /// P1 (C-169 §77, CALCUL): the `_pm` programs are the compiled ones, differ from today's, keep today's QMD fields
    /// (block, 128 registers, shared memory → 3 blocks per SM at 100 KiB), and `pm` sits after the tail slot.
    #[test]
    fn pm_programs_are_the_compiled_ones_with_the_same_fields() {
        for (old, t) in [
            (V9N_NT_RS_GELU, Tail::GeluBack),
            (V9N_NT_RS_GELUF, Tail::GeluFwd),
        ] {
            let p = t.program_pm().unwrap();
            assert_eq!(t.program(), old);
            let hex: alloc::string::String = sha256(p.code)
                .iter()
                .map(|b| alloc::format!("{b:02x}"))
                .collect();
            assert_eq!(hex, p.sha256, "{}", p.name);
            assert_eq!(p.code.len() % 16, 0);
            assert_ne!(p.code, old.code);
            assert_eq!((p.registers, p.narrow), (old.registers, old.narrow));
            assert_eq!(p.block(), old.block());
            assert_eq!(p.shared(), old.shared());
        }
        assert_eq!(Tail::Res.program_pm(), None);
        assert_eq!(PM_AT, TAIL_AT + 8);
        assert_eq!(pm_floats(128, 64), 128 + 2 * 64);
    }

    /// G1 / G2 (CALCUL, S7): the `_pf` programs are the compiled ones, differ from today's, and keep today's QMD
    /// fields (block, registers, shared memory → 3 blocks per SM at 100 KiB), so only the program address changes.
    #[test]
    fn pf_programs_are_the_compiled_ones_with_the_same_fields() {
        let today = [V9N_NT_RS, V9N_NT_RS_RES, V9N_NT_RS_GELUF, V9N_NT_RS_GELU];
        for (old, p) in today.iter().zip(PF_PROGRAMS) {
            assert_eq!(pf_of(old), Some(p));
            assert_eq!(p.code.len() % 16, 0, "{}", p.name);
            let hex: alloc::string::String = sha256(p.code)
                .iter()
                .map(|b| alloc::format!("{b:02x}"))
                .collect();
            assert_eq!(hex, p.sha256, "{}", p.name);
            assert_ne!(p.code, old.code, "{}", p.name);
            assert_eq!(p.registers, old.registers, "{}", p.name);
            assert_eq!(p.narrow, old.narrow, "{}", p.name);
            assert_eq!(p.block(), old.block(), "{}", p.name);
            assert_eq!(p.shared(), old.shared(), "{}", p.name);
            assert_eq!(alloc::format!("{}_pf", old.name), p.name);
            let k = Kernel {
                name: p.name,
                threads: p.block()[0],
                registers: p.registers,
                shared_bytes: p.shared().bytes,
            };
            let at100 = blocks_per_sm(&SM86, &k, crate::qmd::SM_CONFIG_STEP_100K, Reserve::None)
                .unwrap()
                .blocks;
            assert_eq!(at100, 3, "{}", p.name);
        }
        for (i, a) in PF_PROGRAMS.iter().enumerate() {
            assert_eq!(pf_of(a), None);
            for b in &PF_PROGRAMS[i + 1..] {
                assert_ne!(a.code, b.code);
            }
        }
        assert_eq!(pf_of(&V9_NT_RS), None);
        assert_eq!(pf_of(&V9N_NT), None);
    }

    #[test]
    fn fits_tail_and_cbuf_tail() {
        let rs = RsArgs {
            mm: tc::Args {
                a: 0x10_0000,
                b: 0x20_0000,
                c: 0x30_0000,
                bias: 0x40_0000,
                m: 256,
                n: 128,
                k: 768,
                flags: tc::TB | tc::BIAS,
            },
            sa: 0x50_0000,
            sb: 0x60_0000,
        };
        let res = TailArgs {
            rs,
            tail: Tail::Res,
            mat: 0x70_0000,
        };
        let cb = cbuf_tail(&res).unwrap();
        assert_eq!(
            &cb[..TAIL_AT],
            &cbuf_rs(&V9N_NT_RS, &rs).unwrap()[..TAIL_AT]
        );
        assert_eq!(&cb[TAIL_AT..TAIL_AT + 8], &0x70_0000u64.to_le_bytes());
        let geluf = TailArgs {
            tail: Tail::GeluFwd,
            ..res
        };
        assert_eq!(cbuf_tail(&geluf).unwrap(), cb);
        // GELU': u at the bias slot, no BIAS
        let mut rs_nb = rs;
        rs_nb.mm.flags = tc::TB;
        rs_nb.mm.bias = 0;
        let back = TailArgs {
            rs: rs_nb,
            tail: Tail::GeluBack,
            mat: 0x70_0000,
        };
        let cb = cbuf_tail(&back).unwrap();
        assert_eq!(&cb[0x718..0x720], &0x70_0000u64.to_le_bytes());
        assert_eq!(&cb[TAIL_AT..TAIL_AT + 8], &[0u8; 8]);
        assert!(!fits_tail(&TailArgs { rs, ..back }), "GELU' with BIAS");
        for bad in [
            TailArgs { mat: 0, ..res },
            TailArgs {
                mat: 0x70_0004,
                ..res
            },
            TailArgs {
                mat: 0x30_0000,
                ..res
            }, // = C
            TailArgs {
                mat: 0x2f_ff00,
                ..res
            }, // runs into C
            TailArgs {
                mat: 0x40_0000,
                ..res
            }, // = bias
            TailArgs {
                mat: 0x5f_fff0,
                ..res
            }, // runs into sb
            TailArgs {
                mat: 0x10_0000,
                ..geluf
            }, // = A
        ] {
            assert!(!fits_tail(&bad), "{bad:?}");
            assert_eq!(cbuf_tail(&bad), None);
        }
        // the product must still fit the narrow program
        let mut rs_k = rs;
        rs_k.mm.k = 96;
        assert!(!fits_tail(&TailArgs { rs: rs_k, ..res }));
    }
}
