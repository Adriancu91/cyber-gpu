//! C-173 (1a) step 2 (`docs/C-169_PAS_8BITI_PLAN.md` §59, session 356): the second pass of **every** split column
//! sum of the step (the gradients of the biases and of LayerNorm's γ / β) in one launch, driven by a [`Table`] of
//! 32-byte entries (`tools/nak/colsum_tab.comp`, second NAK tool, Mesa 26.3.1, SM 8.6).
//!
//! Today each sum's second pass is one [`crate::colsum`] launch in bias mode over the G rows of partials that
//! [`crate::colsum_part`] wrote (3–12 blocks each, 98 launches per step at #513). Nothing reads dB / dγ / dβ before
//! the gradient norm, so the step can keep each sum's partials in an area of its own and run [`COLSUM_TAB`] once,
//! before the first `gnorm`. Thread k of an entry adds the G rows of column k in order from 0.0 — `colsum`'s own
//! loop — so the sums are the same bits. Push constants at cbuf 0 + 0x700 ([`crate::mm_tc::PUSH_BASE`]).
//! CPU stand-in: `gpu_sim::cmdproc::colsum_tab_on_cpu`. Tested **only in SIMULARE**; nothing here has run on a board.

use crate::mm_tc as tc;
use crate::q8_step::Program;
use crate::qmd::{MAX_SHARED_BYTES, SharedMemory};

/// `tools/nak/out2/colsum_tab.sm86.sass` (`sh tools/nak/build2.sh colsum_tab`).
pub const COLSUM_TAB: Program = Program {
    name: "colsum_tab",
    code: include_bytes!("../../../tools/nak/out2/colsum_tab.sm86.sass"),
    sha256: "ae2e021dbdb1f426a7a7ef65104b3d1e4dc23281a2694246980d2dae81f7c1c0",
    registers: 24,
    shared: SharedMemory {
        bytes: 0,
        max_bytes: MAX_SHARED_BYTES,
        barriers: 0,
    },
};
/// Bytes of one [`Table`] entry.
pub const ENTRY_BYTES: usize = 32;
/// Threads per block (one column each).
pub const BLOCK: [u32; 3] = [256, 1, 1];
/// Bytes of constant buffer 0 a launch fills.
pub const CBUF_BYTES: usize = tc::CBUF_BYTES;

/// One sum: the `[rows, c]` f32 partials at `src` (as `colsum_part` writes them), the `[c]` f32 result at `dst`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    pub src: u64,
    pub dst: u64,
    pub rows: u32,
    pub c: u32,
}

impl Entry {
    /// Non-empty, both addresses set and at 4 bytes.
    pub fn fits(&self) -> bool {
        self.rows != 0
            && self.c != 0
            && self.src != 0
            && self.dst != 0
            && self.src.is_multiple_of(4)
            && self.dst.is_multiple_of(4)
    }
    /// ⌈c/256⌉ blocks.
    pub fn blocks(&self) -> u32 {
        self.c.div_ceil(256)
    }
    /// Bytes of the partials it reads.
    pub fn src_bytes(&self) -> u64 {
        4 * u64::from(self.rows) * u64::from(self.c)
    }
}

/// The table [`COLSUM_TAB`] reads: src, dst (u64), rows, c, the first block of the entry, 0 — the blocks numbered entry
/// after entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Table {
    pub entries: alloc::vec::Vec<Entry>,
}

impl Table {
    /// The launch's blocks (`None`: empty, an entry that does not fit, ≥ 2³¹ blocks, or a sum that lands on any
    /// entry's partials or on another sum — all blocks run at once).
    pub fn blocks(&self) -> Option<u32> {
        if self.entries.is_empty() || !self.entries.iter().all(Entry::fits) {
            return None;
        }
        let meets = |a0: u64, a1: u64, b0: u64, b1: u64| a0 < b1 && b0 < a1;
        for (i, x) in self.entries.iter().enumerate() {
            let (d0, d1) = (x.dst, x.dst + 4 * u64::from(x.c));
            for (j, y) in self.entries.iter().enumerate() {
                if meets(d0, d1, y.src, y.src + y.src_bytes())
                    || (i != j && meets(d0, d1, y.dst, y.dst + 4 * u64::from(y.c)))
                {
                    return None;
                }
            }
        }
        let mut s = 0u32;
        for e in &self.entries {
            s = s.checked_add(e.blocks()).filter(|v| *v < (1 << 31))?;
        }
        Some(s)
    }
    /// The table as the program reads it (`None` as [`Table::blocks`]).
    pub fn encode(&self) -> Option<alloc::vec::Vec<u8>> {
        self.blocks()?;
        let mut v = alloc::vec::Vec::with_capacity(ENTRY_BYTES * self.entries.len());
        let mut first = 0u32;
        for e in &self.entries {
            v.extend_from_slice(&e.src.to_le_bytes());
            v.extend_from_slice(&e.dst.to_le_bytes());
            for a in [e.rows, e.c, first, 0] {
                v.extend_from_slice(&a.to_le_bytes());
            }
            first += e.blocks();
        }
        Some(v)
    }
}

/// Push constants `{ tab, count, blocks }` at 0x700 / 0x708 / 0x70c.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Args {
    pub tab: u64,
    pub count: u32,
    pub blocks: u32,
}

impl Args {
    /// The arguments of `table` placed at `tab` (16-byte aligned); `None` if the table is refused.
    pub fn of(table: &Table, tab: u64) -> Option<Self> {
        let blocks = table.blocks()?;
        let a = Args {
            tab,
            count: u32::try_from(table.entries.len()).ok()?,
            blocks,
        };
        a.fits().then_some(a)
    }
    pub fn fits(&self) -> bool {
        self.count != 0 && self.blocks != 0 && self.tab != 0 && self.tab.is_multiple_of(16)
    }
    pub fn cbuf(&self) -> Option<[u8; CBUF_BYTES]> {
        if !self.fits() {
            return None;
        }
        let mut c = [0u8; CBUF_BYTES];
        let o = tc::PUSH_BASE;
        c[o..o + 8].copy_from_slice(&self.tab.to_le_bytes());
        c[o + 8..o + 12].copy_from_slice(&self.count.to_le_bytes());
        c[o + 12..o + 16].copy_from_slice(&self.blocks.to_le_bytes());
        Some(c)
    }
    pub fn grid(&self) -> [u32; 3] {
        [self.blocks, 1, 1]
    }
}

/// C-210 VITEZA nr. 5 step (1) (`docs/C-210_V5_ADUNAREA_IN_COADA.md`, session 488): `tools/nak/colsum_tab.comp` with
/// `-DADD` (`sh tools/nak/build2.sh colsum_tab_add`). The same table, but word 7 of an entry is its mode ([`AddTable`]):
/// 0 writes the sum as [`COLSUM_TAB`], 1 adds it to what is at `dst` (one `fadd.ftz`, the same add as `vadd`), so a
/// micro-batch's sums can land straight in the accumulator. Same push constants, block and grid as [`COLSUM_TAB`]; no
/// step list uses it yet (off by default). CPU stand-in: `gpu_sim::cmdproc::colsum_tab_add_on_cpu`. Tested **only in
/// SIMULARE**; nothing here has run on a board.
pub const COLSUM_TAB_ADD: Program = Program {
    name: "colsum_tab_add",
    code: include_bytes!("../../../tools/nak/out2/colsum_tab_add.sm86.sass"),
    sha256: COLSUM_TAB_ADD_SHA256,
    registers: COLSUM_TAB_ADD_REGISTERS,
    shared: SharedMemory {
        bytes: 0,
        max_bytes: MAX_SHARED_BYTES,
        barriers: 0,
    },
};

/// What [`COLSUM_TAB_ADD`] does with one entry's sum (word 7 of the entry).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SumInto {
    /// `dst = s` (word 7 = 0), as [`COLSUM_TAB`].
    Write,
    /// `dst = dst + s` (word 7 = 1).
    Add,
}

impl SumInto {
    /// Word 7 of the entry.
    pub fn word(self) -> u32 {
        match self {
            SumInto::Write => 0,
            SumInto::Add => 1,
        }
    }
}

/// The table [`COLSUM_TAB_ADD`] reads: a [`Table`] plus one [`SumInto`] per entry. The same refusals as [`Table::blocks`]
/// (an `Add` entry also reads its `dst`, which already may not meet any partials or another sum), plus a mode list of
/// another length.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AddTable {
    pub table: Table,
    pub into: alloc::vec::Vec<SumInto>,
}

impl AddTable {
    /// Every entry in mode `into` (all [`SumInto::Write`]: the bytes of [`Table::encode`]).
    pub fn all(table: Table, into: SumInto) -> Self {
        let n = table.entries.len();
        AddTable {
            table,
            into: alloc::vec![into; n],
        }
    }
    /// The launch's blocks (`None`: as [`Table::blocks`], or a mode list of another length).
    pub fn blocks(&self) -> Option<u32> {
        if self.into.len() != self.table.entries.len() {
            return None;
        }
        self.table.blocks()
    }
    /// True if at least one entry adds (such a table must never go to [`COLSUM_TAB`], which requires word 7 = 0).
    pub fn adds(&self) -> bool {
        self.into.contains(&SumInto::Add)
    }
    /// The table as [`COLSUM_TAB_ADD`] reads it (`None` as [`AddTable::blocks`]).
    pub fn encode(&self) -> Option<alloc::vec::Vec<u8>> {
        self.blocks()?;
        let mut v = self.table.encode()?;
        for (i, m) in self.into.iter().enumerate() {
            let at = ENTRY_BYTES * i + 28;
            v[at..at + 4].copy_from_slice(&m.word().to_le_bytes());
        }
        Some(v)
    }
    /// The push constants (the same layout as [`COLSUM_TAB`]); `None` if refused.
    pub fn args(&self, tab: u64) -> Option<Args> {
        self.blocks()?;
        Args::of(&self.table, tab)
    }
}

/// V5-5 CALCUL: the extra bytes the `Add` entries read (their `dst`, 4 bytes per column).
pub fn add_read_bytes(t: &AddTable) -> u64 {
    t.table
        .entries
        .iter()
        .zip(&t.into)
        .filter(|(_, m)| **m == SumInto::Add)
        .map(|(e, _)| 4 * u64::from(e.c))
        .sum()
}
/// SHA-256 of `tools/nak/out2/colsum_tab_add.sm86.sass` (Mesa 26.3.1, rebuilt in session 488; `colsum_tab` from the same
/// source without `-DADD` came out unchanged, `ae2e021d…`).
pub const COLSUM_TAB_ADD_SHA256: &str =
    "8620f24a5e1493fd805f4f13aa76975ab4a01d294a7b3d7240bcd1622800908c";
/// `Num GPRs` of the NAK dump (the same 24 as [`COLSUM_TAB`]).
pub const COLSUM_TAB_ADD_REGISTERS: u32 = 24;
