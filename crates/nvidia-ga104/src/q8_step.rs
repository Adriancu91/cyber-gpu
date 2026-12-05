//! C-169 leg I, "8 bits in the step" (`docs/C-169_PAS_8BITI_PLAN.md`, session 312): the four small programs around
//! [`crate::mm_s8_v9`] that turn an f32 Linear product into an int8 one (second NAK tool, Mesa 26.3.1, SM 8.6):
//!
//! - [`ROWS`] (`tools/nak/q8_rows.comp`): x [rows, cols] f32 → q [rows, cols] int8 + one scale per row;
//! - [`COLMAX`] (`q8_colmax.comp`): the per-column maxima of 64-row chunks (first pass of the per-column scale);
//! - [`COLS_T`] (`q8_cols_t.comp`): the scale of each column from those maxima, q [cols, rows] int8 (transposed: the
//!   rows of x are the summed dimension, along the row of the copy, as `mm_s8_v9n_nt` reads it);
//! - [`RESCALE`] (`q8_rescale.comp`): y = (f32(p) · s_A[r]) · s_B[c] (+ bias[c]) in place over the int32 result.
//!
//! The arithmetic (division, FTZ, rounding) is `gpu_compute::q8_step::*_gpu_order`; the CPU stand-ins are
//! `gpu_sim::cmdproc::q8_*_on_cpu`. `q8_rows` / `q8_cols_t` are built with `FMA_EXACT=1`
//! (`tools/nak/spv_fma_exact.py`): without it NAK split two of the division's FMAs into FMUL + FADD. Push constants at
//! cbuf 0 + 0x700 (NVK 26.3.1, [`crate::mm_tc::PUSH_BASE`]). Tested **only in SIMULARE**; nothing here has run on a
//! board.

use crate::mm_tc as tc;
use crate::qmd::{MAX_SHARED_BYTES, SharedMemory};

/// One of the four programs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Program {
    pub name: &'static str,
    pub code: &'static [u8],
    /// SHA-256 of `code` (`sh tools/nak/build2.sh <name>`; checked by a test).
    pub sha256: &'static str,
    /// Registers per thread (NAK dump `Num GPRs`).
    pub registers: u32,
    /// Shared memory per block (NAK dump `Shared size`) and barriers.
    pub shared: SharedMemory,
}

const fn shared(bytes: u32, barriers: u8) -> SharedMemory {
    SharedMemory {
        bytes,
        max_bytes: MAX_SHARED_BYTES,
        barriers,
    }
}

pub const ROWS: Program = Program {
    name: "q8_rows",
    code: include_bytes!("../../../tools/nak/out2/q8_rows.sm86.sass"),
    sha256: "5b974681718147e2a8e13f529d53f116cf14b8432396e8e662bb4e155b77e39a",
    registers: 24,
    shared: shared(32, 1),
};
pub const COLMAX: Program = Program {
    name: "q8_colmax",
    code: include_bytes!("../../../tools/nak/out2/q8_colmax.sm86.sass"),
    sha256: "b4cb52047783b4517da4e21574410dba331b12bdb1c137b02478fdfd75a15d11",
    registers: 24,
    shared: shared(0, 0),
};
pub const COLS_T: Program = Program {
    name: "q8_cols_t",
    code: include_bytes!("../../../tools/nak/out2/q8_cols_t.sm86.sass"),
    sha256: "cefc5361861b08f60999b7242ed4408cd2dc14db30508c9f0c785a999b183903",
    registers: 24,
    shared: shared(256, 1),
};
pub const RESCALE: Program = Program {
    name: "q8_rescale",
    code: include_bytes!("../../../tools/nak/out2/q8_rescale.sm86.sass"),
    sha256: "86ad249e86d480b9341b9aa61987d9fc8306a3f348b89fe312f7fb32aa184227",
    registers: 24,
    shared: shared(0, 0),
};
/// C-169 S2b (`docs/C-169_PAS_8BITI_PLAN.md` §28, session 328): [`COLS_T`] with the 64 × 64 int8 block staged in
/// shared memory and written along the rows of the copy (16 neighbouring threads = the 64 contiguous bytes of one
/// column), instead of one 4-byte word per thread in 32 different rows. Same push constants ([`ColsTArgs`]), grid,
/// block and arithmetic as [`COLS_T`], so the same bits; only the shared memory (4 608 B) differs. It keeps the
/// name `q8_cols_t` (it takes [`COLS_T`]'s place: same address in `q8_train::Q8Programs`, same timing rows). Listed
/// and SIMULATED only; not yet run on a board.
pub const COLS_T_V2: Program = Program {
    name: "q8_cols_t",
    code: include_bytes!("../../../tools/nak/out2/q8_cols_t_v2.sm86.sass"),
    sha256: "533fd020b9c107345b7c89da4888de0983387c3ad885ae759a365222ae133cc4",
    registers: 24,
    shared: shared(4608, 1),
};
/// C-169 S2c (`docs/C-169_PAS_8BITI_PLAN.md` §40, session 342): [`COLS_T_V2`] with the column-maximum prologue spread
/// over all 256 threads (4 per column, then the maximum of the 4 from shared memory) instead of 64 threads reading
/// the `rows/64` partials one after the other. The partials are >= +0 and never NaN, so the maximum is the same in
/// any order: same push constants, grid, block, arithmetic and bits as [`COLS_T`]; same shared memory as v2 (4 608 B;
/// the 256 group maxima reuse the first 256 words of the int8 block). Keeps the name `q8_cols_t`. Listed and
/// SIMULATED only; not yet run on a board.
pub const COLS_T_V3: Program = Program {
    name: "q8_cols_t",
    code: include_bytes!("../../../tools/nak/out2/q8_cols_t_v3.sm86.sass"),
    sha256: "18b73bacebcab05530173c379ebb0b90f304aacc7859b945df0276a41addf829",
    registers: 24,
    shared: shared(4608, 1),
};
/// C-169 S5-B (`docs/C-169_PAS_8BITI_PLAN.md` §43, session 345): [`ROWS`] + [`COLMAX`] of one weight matrix in one
/// pass (`tools/nak/q8_rows_cm.comp`): one block per 64 rows, each warp 8 whole rows (row maximum by `subgroupMax`,
/// then the int8 row written as [`ROWS`] writes it), the partial column maxima of the 64 rows taken with `atomicMax`
/// on the bits of |x| in shared memory and written in [`COLMAX`]'s form, so [`COLS_T`] (v1 / v2 / v3) follows
/// unchanged. Same bits as [`ROWS`] + [`COLMAX`] (the maximum of values ≥ +0, not NaN, does not depend on the order).
/// Push constants [`RowsCmArgs`]. Listed and SIMULATED only; not yet run on a board.
pub const ROWS_CM: Program = Program {
    name: "q8_rows_cm",
    code: include_bytes!("../../../tools/nak/out2/q8_rows_cm.sm86.sass"),
    sha256: "881073c6ab5f88b8c1b279d4fba3c438255821151144b430dda940da5f88a144",
    registers: 24,
    shared: shared(12_288, 1),
};
/// C-173 (1b) (`docs/C-169_PAS_8BITI_PLAN.md` §51–§52, session 351): the first of three programs that remake the int8
/// copies of **all** the weight matrices of the step in one launch each, driven by one [`WTable`] (`tools/nak/q8_wmax.comp`):
/// 64 × 128 tiles, the partial row maxima (k/128 per row) and the partial column maxima in [`COLMAX`]'s form. Push
/// constants [`WArgs`]. Listed and SIMULATED only; not yet run on a board.
pub const WMAX: Program = Program {
    name: "q8_wmax",
    code: include_bytes!("../../../tools/nak/out2/q8_wmax.sm86.sass"),
    sha256: "4a14f38eb6ecb4d182e65dec58c389a0adf8b0fe9891df1f53946d3190be182e",
    registers: 24,
    shared: shared(4096, 1),
};
/// C-173 (1b): the scales of every row and column of every matrix of the [`WTable`] from [`WMAX`]'s partial maxima
/// (`tools/nak/q8_wscale.comp`, one thread per row and per column, the same `q8_scale` as [`ROWS`] / [`COLS_T`]).
pub const WSCALE: Program = Program {
    name: "q8_wscale",
    code: include_bytes!("../../../tools/nak/out2/q8_wscale.sm86.sass"),
    sha256: "fc120442730b801c1fa10c4fca797963e8a6996ee85cd4c1baca5d59c9fc01dc",
    registers: 24,
    shared: shared(0, 0),
};
/// C-173 (1b): both int8 copies (W↔ as [`ROWS`] writes it, W↕ᵀ as [`COLS_T`] writes it) of every matrix of the
/// [`WTable`] with [`WSCALE`]'s scales (`tools/nak/q8_wq.comp`, 64 × 64 tiles, 4 × 4 values per thread, the transposed
/// block through 4 352 B of shared memory). Same bits as [`ROWS`] + [`COLMAX`] + [`COLS_T`].
pub const WQ: Program = Program {
    name: "q8_wq",
    code: include_bytes!("../../../tools/nak/out2/q8_wq.sm86.sass"),
    sha256: "3ae5756537f58efc10f33bdb1ae2ee4f2b78b77558bbee145ce896b364b0480c",
    registers: 32,
    shared: shared(4352, 1),
};
/// C-169 §65 (session 360): [`WMAX`] for the `-wqa` pairs on **H-row tiles** (H × 128, H from the arguments, the last
/// tile possibly shorter; `tools/nak/q8_wmax_cs.comp`) with, for entry 0 of the table (the pair's dY) when `p0` ≠ 0, the
/// first pass of its bias column sum folded in: threads 0…127 add their column over the tile's rows in order from 0.0
/// (one `fadd.ftz` per row, as `colsum_part`) — with H = `colsum_part::default_chunk(t)` the partials are
/// `colsum_part`'s. Its table is [`WTable::encode_h`]; push constants [`WCsArgs`]. Listed and SIMULATED only; not yet
/// run on a board.
pub const WMAX_CS: Program = Program {
    name: "q8_wmax_cs",
    code: include_bytes!("../../../tools/nak/out2/q8_wmax_cs.sm86.sass"),
    sha256: "82689bfd0156f28aaa114382bd1828f0580a6865c53b93d4c1c34795a9a59cc5",
    registers: 24,
    shared: shared(4096, 1),
};
/// C-169 §65: [`WSCALE`] over [`WMAX_CS`]'s partials — the column maximum from ⌈n/H⌉ partials
/// (`tools/nak/q8_wscale_h.comp`). Push constants [`WScaleHArgs`]. Listed and SIMULATED only.
pub const WSCALE_H: Program = Program {
    name: "q8_wscale_h",
    code: include_bytes!("../../../tools/nak/out2/q8_wscale_h.sm86.sass"),
    sha256: "a773cb5ecc4d80a4705341e94e672f9e8dae94739cbf034ee0f624caa5b78306",
    registers: 24,
    shared: shared(0, 0),
};
/// C-169 §72 (U) (session 367): [`WSCALE`] with its two loops pipelined one turn ahead — the 8 loads of the next turn
/// issued before the maxima of this one, so 8 loads are in flight in place of 1 (`tools/nak/q8_wscale_u.comp`). Same
/// table, push constants ([`WArgs`]) and grid as [`WSCALE`]; the same scales (the maximum of values ≥ +0, not NaN, does
/// not depend on the grouping). Listed and SIMULATED only; not yet run on a board.
pub const WSCALE_U: Program = Program {
    name: "q8_wscale_u",
    code: include_bytes!("../../../tools/nak/out2/q8_wscale_u.sm86.sass"),
    sha256: "d9cb7556049f834e2dde31e16b2d7e605bd9be28c58294ae635e5c1921b15037",
    registers: 32,
    shared: shared(0, 0),
};
/// C-169 §72 (F) (session 367): [`WMAX`] that also makes the scales, so [`WSCALE`] is not launched
/// (`tools/nak/q8_wmax.comp` with `-DSCALE`). After its partials, each block takes one ticket (`atomicAdd`) on the
/// counter of its row strip and one on that of its column strip; the block with the last ticket of a strip puts the
/// counter back to 0 and makes the strip's scales from all its tiles' partials (`membar.gpu` before the tickets and
/// after them, coherent loads), as [`WSCALE`] makes them. Nobody waits for anybody. Push constants [`WScArgs`]; the
/// counter area [`WTable::encode_sc_counters`] (zeroed by the driver when it makes the plan). Listed and SIMULATED only;
/// not yet run on a board.
pub const WMAX_SC: Program = Program {
    name: "q8_wmax_sc",
    code: include_bytes!("../../../tools/nak/out2/q8_wmax_sc.sm86.sass"),
    sha256: "6827623c98c478df430fb42b43ae7282c139f827598537f520f47916503db5db",
    registers: 32,
    shared: shared(4096, 1),
};
/// C-169 §75 (session 370): [`ROWS`] with ONE WARP PER ROW (`tools/nak/q8_rows_w.comp`): blocks of 32 threads, the
/// same grid (one block per row) and the same push constants ([`RowsArgs`]); lane l reads the vec4s l + 32r of its
/// row once into registers, `subgroupMax`, no barrier, no shared memory. The maximum does not depend on the order, so
/// the bits are [`ROWS`]' bits. Takes cols ≤ [`ROWS_W_MAX_COLS`] ([`RowsArgs::fits_w`]). Listed and SIMULATED only;
/// not yet run on a board.
pub const ROWS_W: Program = Program {
    name: "q8_rows_w",
    code: include_bytes!("../../../tools/nak/out2/q8_rows_w.sm86.sass"),
    sha256: "6e57607d5e5c70eaf5d4b3d959a119dda59752ee0636460c43564cac9bda0fb7",
    registers: 136,
    shared: shared(0, 0),
};
/// Threads per block of [`ROWS_W`] and of `ln_fwd_q8_w` (`crate::ln_fwd::LN_FWD_Q8_W`): one warp.
pub const BLOCK_W: [u32; 3] = [32, 1, 1];
/// The widest row [`ROWS_W`] takes: 24 vec4 per lane.
pub const ROWS_W_MAX_COLS: u32 = 3072;

/// The two of C-169 §72.
pub const SC_PROGRAMS: [Program; 2] = [WSCALE_U, WMAX_SC];
/// The two of C-169 §65.
pub const CS_PROGRAMS: [Program; 2] = [WMAX_CS, WSCALE_H];
/// The three, in the order they run.
pub const W_PROGRAMS: [Program; 3] = [WMAX, WSCALE, WQ];
/// Bytes of one [`WTable`] entry.
pub const W_ENTRY_BYTES: usize = 64;

/// One weight matrix W [n, k] f32 and where its two int8 copies and their scales go (as `q8_train::WeightCopy`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WEntry {
    pub w: u64,
    pub q_rows: u64,
    pub s_rows: u64,
    pub q_cols: u64,
    pub s_cols: u64,
    pub n: u32,
    pub k: u32,
}

impl WEntry {
    /// n % 64, k % 128, W at 16 bytes, the copies and scales at 4.
    pub fn fits(&self) -> bool {
        self.n != 0
            && self.k != 0
            && self.n.is_multiple_of(TILE)
            && self.k.is_multiple_of(128)
            && self.w.is_multiple_of(16)
            && [self.q_rows, self.s_rows, self.q_cols, self.s_cols]
                .iter()
                .all(|a| a.is_multiple_of(4))
    }
    /// Blocks in [`WMAX`] (64 × 128 tiles), [`WSCALE`] (256 rows or columns), [`WQ`] (64 × 64 tiles).
    pub fn blocks(&self) -> [u32; 3] {
        let (n, k) = (self.n, self.k);
        [
            (n / 64) * (k / 128),
            (n + k).div_ceil(256),
            (n / 64) * (k / 64),
        ]
    }
    /// Floats of partial maxima: [n, k/128] for the rows, then [n/64, k] for the columns.
    pub fn part_floats(&self) -> u64 {
        u64::from(self.n) * u64::from(self.k / 128) + u64::from(self.n / 64) * u64::from(self.k)
    }
}

/// The table the three programs read (`tools/nak/q8_wtab.glsl`): one 64-byte entry per matrix — w, q_rows, s_rows,
/// q_cols, s_cols (u64), n, k, the first block of the matrix in [`WMAX`] / [`WSCALE`] / [`WQ`] and the offset of its
/// partial maxima (floats) — the blocks and the partials numbered matrix after matrix.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WTable {
    pub entries: alloc::vec::Vec<WEntry>,
}

impl WTable {
    /// The total blocks of each program (`None`: empty, a matrix that does not fit, or more than 2³¹ blocks / 2³²
    /// partials).
    pub fn blocks(&self) -> Option<[u32; 3]> {
        if self.entries.is_empty() || !self.entries.iter().all(WEntry::fits) {
            return None;
        }
        let mut s = [0u32; 3];
        let mut p = 0u64;
        for e in &self.entries {
            for (a, b) in s.iter_mut().zip(e.blocks()) {
                *a = a.checked_add(b).filter(|v| *v < (1 << 31))?;
            }
            p += e.part_floats();
        }
        (p <= u64::from(u32::MAX)).then_some(s)
    }
    /// Bytes of the partial maxima of all matrices.
    pub fn part_bytes(&self) -> u64 {
        4 * self.entries.iter().map(WEntry::part_floats).sum::<u64>()
    }
    /// The table as the programs read it (`None` as [`WTable::blocks`]).
    pub fn encode(&self) -> Option<alloc::vec::Vec<u8>> {
        self.blocks()?;
        let mut v = alloc::vec::Vec::with_capacity(W_ENTRY_BYTES * self.entries.len());
        let (mut first, mut pofs) = ([0u32; 3], 0u64);
        for e in &self.entries {
            for a in [e.w, e.q_rows, e.s_rows, e.q_cols, e.s_cols] {
                v.extend_from_slice(&a.to_le_bytes());
            }
            for a in [e.n, e.k, first[0], first[1], first[2], pofs as u32] {
                v.extend_from_slice(&a.to_le_bytes());
            }
            for (a, b) in first.iter_mut().zip(e.blocks()) {
                *a += b;
            }
            pofs += e.part_floats();
        }
        Some(v)
    }
}

// ---- C-169 §77 (session 373, `docs/C-169_PAS_8BITI_PLAN.md` §77): the partial maxima made by the producers ---------
/// Bit 31 of an entry's `pofs`: its partial maxima were written by the product that made the matrix
/// (`mm_s8_v9::V9N_NT_RS_GELU_PM` / `_GELUF_PM`) — row partials on 64 columns ([n, k/64]), column partials in [`WMAX`]'s
/// form ([n/64, k]) at the low 31 bits (floats from `part`). Such an entry has no [`WMAX`] block; only [`WSCALE_G`]
/// reads its partials ([`WSCALE`] would misread them: the drivers never give it such a table).
pub const PM_BIT: u32 = 1 << 31;

/// C-169 §77: [`WSCALE`] compiled with `-DPMAX` (`tools/nak/q8_wscale.comp`): for an entry with [`PM_BIT`] the row scale
/// is the max of k/64 partials (the producer's) instead of k/128; every other entry exactly as [`WSCALE`]. The same
/// push constants [`WArgs`], blocks and grid. Listed and SIMULATED only; not yet run on a board.
pub const WSCALE_G: Program = Program {
    name: "q8_wscale_g",
    code: include_bytes!("../../../tools/nak/out2/q8_wscale_g.sm86.sass"),
    sha256: "b51d10ffb158c91fd3ddd4a02e8d9c58784e3108c324da1af179ca22437e20af",
    registers: 24,
    shared: shared(0, 0),
};

impl WEntry {
    /// C-169 §77: floats of the partials a producer writes for this matrix: [n, k/64] for the rows, then [n/64, k].
    pub fn pm_part_floats(&self) -> u64 {
        u64::from(self.n) * u64::from(self.k / 64) + u64::from(self.n / 64) * u64::from(self.k)
    }
}

impl WTable {
    /// C-169 §77: [`WTable::blocks`] when the entries with `moved[i] = Some(off)` have their partials made by a producer
    /// at float `off` from `part`: no [`WMAX`] block for them, the others' partials numbered one after the other from 0
    /// as today. `None` as [`WTable::blocks`], or when `moved` has another length, an `off` reaches bit 31, a moved
    /// area overlaps the others' partials or another moved area, or no block is left for [`WMAX`].
    pub fn blocks_pm(&self, moved: &[Option<u32>]) -> Option<[u32; 3]> {
        if moved.len() != self.entries.len() {
            return None;
        }
        self.blocks()?;
        let mut s = [0u32; 3];
        let mut areas: alloc::vec::Vec<(u64, u64)> = alloc::vec::Vec::new();
        let mut p = 0u64;
        for (e, m) in self.entries.iter().zip(moved) {
            let b = e.blocks();
            match m {
                Some(off) => {
                    let (a, len) = (u64::from(*off), e.pm_part_floats());
                    if a + len > u64::from(PM_BIT) {
                        return None;
                    }
                    areas.push((a, len));
                    s[1] += b[1];
                    s[2] += b[2];
                }
                None => {
                    for (a, b) in s.iter_mut().zip(b) {
                        *a += b;
                    }
                    p += e.part_floats();
                }
            }
        }
        areas.push((0, p));
        for (i, x) in areas.iter().enumerate() {
            for y in &areas[i + 1..] {
                if x.1 != 0 && y.1 != 0 && x.0 < y.0 + y.1 && y.0 < x.0 + x.1 {
                    return None;
                }
            }
        }
        (s[0] != 0).then_some(s)
    }
    /// C-169 §77: bytes of the partials [`WMAX`] still writes (the entries that are not moved).
    pub fn part_bytes_pm(&self, moved: &[Option<u32>]) -> u64 {
        4 * self
            .entries
            .iter()
            .zip(moved)
            .filter(|(_, m)| m.is_none())
            .map(|(e, _)| e.part_floats())
            .sum::<u64>()
    }
    /// C-169 §77: the table of [`WTable::blocks_pm`] as [`WMAX`], [`WSCALE_G`] and [`WQ`] read it — a moved entry has
    /// `pofs = off | PM_BIT` and adds no [`WMAX`] block (`None` as [`WTable::blocks_pm`]).
    pub fn encode_pm(&self, moved: &[Option<u32>]) -> Option<alloc::vec::Vec<u8>> {
        self.blocks_pm(moved)?;
        let mut v = alloc::vec::Vec::with_capacity(W_ENTRY_BYTES * self.entries.len());
        let (mut first, mut pofs) = ([0u32; 3], 0u64);
        for (e, m) in self.entries.iter().zip(moved) {
            for a in [e.w, e.q_rows, e.s_rows, e.q_cols, e.s_cols] {
                v.extend_from_slice(&a.to_le_bytes());
            }
            let po = m.map_or(pofs as u32, |off| off | PM_BIT);
            for a in [e.n, e.k, first[0], first[1], first[2], po] {
                v.extend_from_slice(&a.to_le_bytes());
            }
            let b = e.blocks();
            if m.is_none() {
                first[0] += b[0];
                pofs += e.part_floats();
            }
            first[1] += b[1];
            first[2] += b[2];
        }
        Some(v)
    }
}

impl WEntry {
    /// C-169 §65: [`WEntry::fits`] and H a multiple of 8 (≥ 8) — the matrix in [`WMAX_CS`] / [`WSCALE_H`].
    pub fn fits_h(&self, h: u32) -> bool {
        self.fits() && h >= 8 && h.is_multiple_of(8)
    }
    /// Blocks in [`WMAX_CS`] (H × 128 tiles, the last one possibly shorter) and [`WSCALE_H`] (as [`WSCALE`]).
    pub fn blocks_h(&self, h: u32) -> [u32; 2] {
        [
            self.n.div_ceil(h) * (self.k / 128),
            (self.n + self.k).div_ceil(256),
        ]
    }
    /// Floats of partial maxima on H-row tiles: [n, k/128] for the rows, then [⌈n/H⌉, k] for the columns.
    pub fn part_floats_h(&self, h: u32) -> u64 {
        u64::from(self.n) * u64::from(self.k / 128)
            + u64::from(self.n.div_ceil(h)) * u64::from(self.k)
    }
}

impl WTable {
    /// C-169 §65: the blocks of [`WMAX_CS`] and [`WSCALE_H`] with H-row tiles (`None` as [`WTable::blocks`], or H not a
    /// multiple of 8).
    pub fn blocks_h(&self, h: u32) -> Option<[u32; 2]> {
        if self.entries.is_empty() || !self.entries.iter().all(|e| e.fits_h(h)) {
            return None;
        }
        let mut s = [0u32; 2];
        let mut p = 0u64;
        for e in &self.entries {
            for (a, b) in s.iter_mut().zip(e.blocks_h(h)) {
                *a = a.checked_add(b).filter(|v| *v < (1 << 31))?;
            }
            p += e.part_floats_h(h);
        }
        (p <= u64::from(u32::MAX)).then_some(s)
    }
    /// Bytes of the partial maxima of all matrices on H-row tiles.
    pub fn part_bytes_h(&self, h: u32) -> u64 {
        4 * self.entries.iter().map(|e| e.part_floats_h(h)).sum::<u64>()
    }
    /// The table [`WMAX_CS`] / [`WSCALE_H`] read: [`WTable::encode`] with the first blocks of the two programs and the
    /// partial offsets laid out with H (the first block of [`WQ`] as in [`WTable::encode`]). [`WQ`] keeps reading the
    /// table of [`WTable::encode`].
    pub fn encode_h(&self, h: u32) -> Option<alloc::vec::Vec<u8>> {
        self.blocks_h(h)?;
        self.blocks()?;
        let mut v = alloc::vec::Vec::with_capacity(W_ENTRY_BYTES * self.entries.len());
        let (mut first, mut q, mut pofs) = ([0u32; 2], 0u32, 0u64);
        for e in &self.entries {
            for a in [e.w, e.q_rows, e.s_rows, e.q_cols, e.s_cols] {
                v.extend_from_slice(&a.to_le_bytes());
            }
            for a in [e.n, e.k, first[0], first[1], q, pofs as u32] {
                v.extend_from_slice(&a.to_le_bytes());
            }
            for (a, b) in first.iter_mut().zip(e.blocks_h(h)) {
                *a += b;
            }
            q += e.blocks()[2];
            pofs += e.part_floats_h(h);
        }
        Some(v)
    }
}

impl WEntry {
    /// C-169 §72 (F): the strip counters of the matrix in [`WMAX_SC`]: n/64 row strips (64 rows, k/128 tiles each),
    /// then k/128 column strips (128 columns, n/64 tiles each).
    pub fn sc_counters(&self) -> u32 {
        self.n / 64 + self.k / 128
    }
}

impl WTable {
    /// C-169 §72 (F): the words of the counter area [`WMAX_SC`] reads at `cnt` — one header word per matrix (where
    /// its counters start, after the header), then the counters of every matrix (`None` as [`WTable::blocks`]).
    pub fn sc_counter_words(&self) -> Option<u32> {
        self.blocks()?;
        let c: u64 = self.entries.len() as u64
            + self
                .entries
                .iter()
                .map(|e| u64::from(e.sc_counters()))
                .sum::<u64>();
        u32::try_from(c).ok()
    }
    /// C-169 §72 (F): the counter area as the driver writes it once when it makes the plan: the header (cofs[e]),
    /// then all counters 0. Every launch of [`WMAX_SC`] leaves the counters 0 again (the last ticket of a strip puts
    /// its counter back), so the same area serves every launch of the step and the next step.
    pub fn encode_sc_counters(&self) -> Option<alloc::vec::Vec<u8>> {
        let words = self.sc_counter_words()? as usize;
        let mut v = alloc::vec::Vec::with_capacity(4 * words);
        let mut o = 0u32;
        for e in &self.entries {
            v.extend_from_slice(&o.to_le_bytes());
            o += e.sc_counters();
        }
        v.resize(4 * words, 0);
        Some(v)
    }
}

/// C-169 §72 (F): the push constants of [`WMAX_SC`]: `{ tab, part, count, blocks, cnt }` at 0x700 / 0x708 / 0x710 /
/// 0x714 / 0x718 — [`WArgs`] plus the counter area ([`WTable::encode_sc_counters`], at 4 bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WScArgs {
    pub tab: u64,
    pub part: u64,
    pub count: u32,
    pub blocks: u32,
    pub cnt: u64,
}

impl WScArgs {
    pub fn fits(&self) -> bool {
        WArgs {
            tab: self.tab,
            part: self.part,
            count: self.count,
            blocks: self.blocks,
        }
        .fits()
            && self.cnt != 0
            && self.cnt.is_multiple_of(4)
    }
    pub fn cbuf(&self) -> Option<[u8; CBUF_BYTES]> {
        self.fits().then(|| {
            cb(
                &[self.tab, self.part],
                &[
                    self.count,
                    self.blocks,
                    self.cnt as u32,
                    (self.cnt >> 32) as u32,
                ],
            )
        })
    }
    /// The grid of [`WMAX`]: one block per 64 × 128 tile, all matrices in one launch.
    pub fn grid(&self) -> [u32; 3] {
        [self.blocks, 1, 1]
    }
}

/// C-169 §65: the push constants of [`WMAX_CS`]: `{ tab, part, count, blocks, p0, h }` at 0x700 / 0x708 / 0x710 / 0x714
/// / 0x718 / 0x720. `p0` = 0: no column sum (only the maxima); otherwise entry 0's bias column sum, [⌈n/H⌉, k] f32.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WCsArgs {
    pub tab: u64,
    pub part: u64,
    pub count: u32,
    pub blocks: u32,
    pub p0: u64,
    pub h: u32,
}

impl WCsArgs {
    pub fn fits(&self) -> bool {
        WArgs {
            tab: self.tab,
            part: self.part,
            count: self.count,
            blocks: self.blocks,
        }
        .fits()
            && self.p0.is_multiple_of(4)
            && self.h >= 8
            && self.h.is_multiple_of(8)
    }
    pub fn cbuf(&self) -> Option<[u8; CBUF_BYTES]> {
        self.fits().then(|| {
            cb(
                &[self.tab, self.part],
                &[
                    self.count,
                    self.blocks,
                    self.p0 as u32,
                    (self.p0 >> 32) as u32,
                    self.h,
                ],
            )
        })
    }
    pub fn grid(&self) -> [u32; 3] {
        [self.blocks, 1, 1]
    }
}

/// C-169 §65: the push constants of [`WSCALE_H`]: `{ tab, part, count, blocks, h }` at 0x700 / 0x708 / 0x710 / 0x714 /
/// 0x718.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WScaleHArgs {
    pub tab: u64,
    pub part: u64,
    pub count: u32,
    pub blocks: u32,
    pub h: u32,
}

impl WScaleHArgs {
    pub fn fits(&self) -> bool {
        WArgs {
            tab: self.tab,
            part: self.part,
            count: self.count,
            blocks: self.blocks,
        }
        .fits()
            && self.h >= 8
            && self.h.is_multiple_of(8)
    }
    pub fn cbuf(&self) -> Option<[u8; CBUF_BYTES]> {
        self.fits()
            .then(|| cb(&[self.tab, self.part], &[self.count, self.blocks, self.h]))
    }
    pub fn grid(&self) -> [u32; 3] {
        [self.blocks, 1, 1]
    }
}

/// The push constants of [`WMAX`] / [`WSCALE`] / [`WQ`]: `{ tab, part, count, blocks }` at 0x700 / 0x708 / 0x710 /
/// 0x714 (`part` unused by [`WQ`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WArgs {
    pub tab: u64,
    pub part: u64,
    pub count: u32,
    pub blocks: u32,
}

impl WArgs {
    pub fn fits(&self) -> bool {
        self.count != 0
            && self.blocks != 0
            && self.tab != 0
            && self.tab.is_multiple_of(16)
            && self.part != 0
            && self.part.is_multiple_of(4)
    }
    pub fn cbuf(&self) -> Option<[u8; CBUF_BYTES]> {
        self.fits()
            .then(|| cb(&[self.tab, self.part], &[self.count, self.blocks]))
    }
    /// One block per tile (or per 256 rows and columns), all matrices in one launch.
    pub fn grid(&self) -> [u32; 3] {
        [self.blocks, 1, 1]
    }
}

/// All four.
pub const PROGRAMS: [Program; 4] = [ROWS, COLMAX, COLS_T, RESCALE];
/// Threads per block (all four).
pub const BLOCK: [u32; 3] = [256, 1, 1];
/// Rows per chunk of [`COLMAX`] and per tile of [`COLS_T`]; columns per tile of [`COLS_T`].
pub const TILE: u32 = 64;
/// Bytes of constant buffer 0 (as `mm_tc`).
pub const CBUF_BYTES: usize = tc::CBUF_BYTES;

fn cb(words64: &[u64], words32: &[u32]) -> [u8; CBUF_BYTES] {
    let mut c = [0u8; CBUF_BYTES];
    let mut o = tc::PUSH_BASE;
    for w in words64 {
        c[o..o + 8].copy_from_slice(&w.to_le_bytes());
        o += 8;
    }
    for w in words32 {
        c[o..o + 4].copy_from_slice(&w.to_le_bytes());
        o += 4;
    }
    c
}

/// `q8_rows`: push `{ x, q, s, cols }` at 0x700 / 0x708 / 0x710 / 0x718.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowsArgs {
    pub x: u64,
    pub q: u64,
    pub s: u64,
    pub rows: u32,
    pub cols: u32,
}

impl RowsArgs {
    /// cols % 4 == 0, x at 16 bytes, q and s at 4 (one 16-byte load and one 32-bit store per 4 values).
    pub fn fits(&self) -> bool {
        self.rows != 0
            && self.cols != 0
            && self.cols.is_multiple_of(4)
            && self.x.is_multiple_of(16)
            && self.q.is_multiple_of(4)
            && self.s.is_multiple_of(4)
    }
    pub fn cbuf(&self) -> Option<[u8; CBUF_BYTES]> {
        self.fits()
            .then(|| cb(&[self.x, self.q, self.s], &[self.cols]))
    }
    /// One block per row.
    pub fn grid(&self) -> [u32; 3] {
        [self.rows, 1, 1]
    }

    /// What [`ROWS_W`] also needs (C-169 §75): [`Self::fits`] and cols ≤ [`ROWS_W_MAX_COLS`].
    pub fn fits_w(&self) -> bool {
        self.fits() && self.cols <= ROWS_W_MAX_COLS
    }
}

/// `q8_colmax`: push `{ x, part, rows, cols }` at 0x700 / 0x708 / 0x710 / 0x714; `part` = [rows / 64, cols] f32.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColmaxArgs {
    pub x: u64,
    pub part: u64,
    pub rows: u32,
    pub cols: u32,
}

impl ColmaxArgs {
    pub fn fits(&self) -> bool {
        self.rows != 0
            && self.cols != 0
            && self.rows.is_multiple_of(TILE)
            && self.x.is_multiple_of(4)
            && self.part.is_multiple_of(4)
    }
    pub fn cbuf(&self) -> Option<[u8; CBUF_BYTES]> {
        self.fits()
            .then(|| cb(&[self.x, self.part], &[self.rows, self.cols]))
    }
    pub fn grid(&self) -> [u32; 3] {
        [self.cols.div_ceil(256), self.rows / TILE, 1]
    }
}

/// `q8_cols_t`: push `{ x, part, q, s, rows, cols }` at 0x700 … 0x718 / 0x720 / 0x724; q = [cols, rows] int8.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColsTArgs {
    pub x: u64,
    pub part: u64,
    pub q: u64,
    pub s: u64,
    pub rows: u32,
    pub cols: u32,
}

impl ColsTArgs {
    pub fn fits(&self) -> bool {
        self.rows != 0
            && self.cols != 0
            && self.rows.is_multiple_of(TILE)
            && self.cols.is_multiple_of(TILE)
            && [self.x, self.part, self.q, self.s]
                .iter()
                .all(|a| a.is_multiple_of(4))
    }
    pub fn cbuf(&self) -> Option<[u8; CBUF_BYTES]> {
        self.fits().then(|| {
            cb(
                &[self.x, self.part, self.q, self.s],
                &[self.rows, self.cols],
            )
        })
    }
    pub fn grid(&self) -> [u32; 3] {
        [self.cols / TILE, self.rows / TILE, 1]
    }
}

/// `q8_rows_cm` (C-169 S5-B): push `{ x, q, s, part, cols }` at 0x700 / 0x708 / 0x710 / 0x718 / 0x720; q = [rows,
/// cols] int8 and s = [rows] as [`RowsArgs`], part = [rows / 64, cols] f32 as [`ColmaxArgs`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowsCmArgs {
    pub x: u64,
    pub q: u64,
    pub s: u64,
    pub part: u64,
    pub rows: u32,
    pub cols: u32,
}

impl RowsCmArgs {
    /// rows % 64, cols % 128 and ≤ 3 072 (the shared column maxima), x at 16 bytes, q / s / part at 4.
    pub fn fits(&self) -> bool {
        self.rows != 0
            && self.rows.is_multiple_of(TILE)
            && self.cols != 0
            && self.cols.is_multiple_of(128)
            && self.cols <= 3072
            && self.x.is_multiple_of(16)
            && [self.q, self.s, self.part]
                .iter()
                .all(|a| a.is_multiple_of(4))
    }
    pub fn cbuf(&self) -> Option<[u8; CBUF_BYTES]> {
        self.fits()
            .then(|| cb(&[self.x, self.q, self.s, self.part], &[self.cols]))
    }
    /// One block per 64 rows.
    pub fn grid(&self) -> [u32; 3] {
        [self.rows / TILE, 1, 1]
    }
}

/// `q8_rescale`: push `{ p, y, sa, sb, bias, m, n, has_bias }` at 0x700 … 0x720 / 0x728 / 0x72c / 0x730. `p` and `y`
/// are the same buffer (in place).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RescaleArgs {
    pub p: u64,
    pub sa: u64,
    pub sb: u64,
    /// 0 = no bias.
    pub bias: u64,
    pub m: u32,
    pub n: u32,
}

impl RescaleArgs {
    pub fn fits(&self) -> bool {
        self.m != 0
            && self.n != 0
            && (self.m as u64) * (self.n as u64) <= u32::MAX as u64
            && [self.p, self.sa, self.sb, self.bias]
                .iter()
                .all(|a| a.is_multiple_of(4))
    }
    pub fn cbuf(&self) -> Option<[u8; CBUF_BYTES]> {
        self.fits().then(|| {
            cb(
                &[self.p, self.p, self.sa, self.sb, self.bias],
                &[self.m, self.n, (self.bias != 0) as u32],
            )
        })
    }
    pub fn grid(&self) -> [u32; 3] {
        [(self.m * self.n).div_ceil(256), 1, 1]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sha256::digest as sha256;

    #[test]
    fn programs_are_the_compiled_ones() {
        for p in PROGRAMS
            .iter()
            .chain([&COLS_T_V2, &COLS_T_V3, &ROWS_CM, &ROWS_W, &WSCALE_G])
            .chain(W_PROGRAMS.iter())
            .chain(CS_PROGRAMS.iter())
            .chain(SC_PROGRAMS.iter())
        {
            assert_eq!(p.code.len() % 16, 0, "{}", p.name);
            let hex: alloc::string::String = sha256(p.code)
                .iter()
                .map(|b| alloc::format!("{b:02x}"))
                .collect();
            assert_eq!(hex, p.sha256, "{}", p.name);
        }
    }

    #[test]
    fn sc_args_and_counter_area() {
        let a = WScArgs {
            tab: 0x1000,
            part: 0x2000,
            count: 2,
            blocks: 288,
            cnt: 0x3_0000_0004,
        };
        let c = a.cbuf().unwrap();
        assert_eq!(&c[0x710..0x718], &[2, 0, 0, 0, 0x20, 1, 0, 0]);
        assert_eq!(&c[0x718..0x720], &0x3_0000_0004u64.to_le_bytes());
        assert_eq!(WScArgs { cnt: 0, ..a }.cbuf(), None);
        assert_eq!(WScArgs { cnt: 0x3002, ..a }.cbuf(), None);
        let e = |n, k| WEntry {
            w: 0x1000,
            q_rows: 0x1000,
            s_rows: 0x1000,
            q_cols: 0x1000,
            s_cols: 0x1000,
            n,
            k,
        };
        let t = WTable {
            entries: alloc::vec![e(3072, 2304), e(3072, 768)],
        };
        assert_eq!(t.sc_counter_words(), Some(2 + (48 + 18) + (48 + 6)));
        let z = t.encode_sc_counters().unwrap();
        assert_eq!(z.len(), 4 * 122);
        assert_eq!(&z[..8], &[0, 0, 0, 0, 66, 0, 0, 0]);
        assert!(z[8..].iter().all(|b| *b == 0));
        assert_eq!(
            WTable {
                entries: alloc::vec![e(100, 128)]
            }
            .encode_sc_counters(),
            None
        );
    }

    #[test]
    fn constants_grids_and_refusals() {
        let r = RowsArgs {
            x: 0x1000,
            q: 0x2000,
            s: 0x3000,
            rows: 3072,
            cols: 768,
        };
        let c = r.cbuf().unwrap();
        assert_eq!(&c[0x700..0x708], &0x1000u64.to_le_bytes());
        assert_eq!(&c[0x718..0x71c], &768u32.to_le_bytes());
        assert_eq!(r.grid(), [3072, 1, 1]);
        assert_eq!(RowsArgs { cols: 770, ..r }.cbuf(), None);
        assert_eq!(RowsArgs { x: 0x1004, ..r }.cbuf(), None);
        let m = ColmaxArgs {
            x: 0x1000,
            part: 0x2000,
            rows: 3072,
            cols: 2304,
        };
        assert_eq!(m.grid(), [9, 48, 1]);
        assert_eq!(&m.cbuf().unwrap()[0x714..0x718], &2304u32.to_le_bytes());
        assert_eq!(ColmaxArgs { rows: 3000, ..m }.cbuf(), None);
        let t = ColsTArgs {
            x: 0x1000,
            part: 0x2000,
            q: 0x3000,
            s: 0x4000,
            rows: 3072,
            cols: 2304,
        };
        assert_eq!(t.grid(), [36, 48, 1]);
        let tc = t.cbuf().unwrap();
        assert_eq!(&tc[0x718..0x720], &0x4000u64.to_le_bytes());
        assert_eq!(&tc[0x720..0x728], &[0x00, 0x0c, 0, 0, 0x00, 0x09, 0, 0]);
        assert_eq!(ColsTArgs { cols: 2300, ..t }.cbuf(), None);
        let s = RescaleArgs {
            p: 0x1000,
            sa: 0x2000,
            sb: 0x3000,
            bias: 0x4000,
            m: 3072,
            n: 2304,
        };
        let sc = s.cbuf().unwrap();
        assert_eq!(&sc[0x708..0x710], &0x1000u64.to_le_bytes());
        assert_eq!(&sc[0x730..0x734], &1u32.to_le_bytes());
        assert_eq!(
            &RescaleArgs { bias: 0, ..s }.cbuf().unwrap()[0x730..0x734],
            &[0; 4]
        );
        assert_eq!(s.grid(), [27_648, 1, 1]);
        assert_eq!(RescaleArgs { sb: 0x3002, ..s }.cbuf(), None);
    }
}
