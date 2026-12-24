//! C-210 R-3, the "sure" part (`docs/C-210_R3_ZONE_MOARTE.md`): the check that goes with
//! [`Plan::with_dead_zones_out`](crate::train_step::Plan::with_dead_zones_out). The plan takes `dlogits` and `dwide`
//! out of the arena and points them at a guard window without pages; whether a launch could still write there is a
//! property of the **final** packed list (after every rewrite of the head, of the 8-bit chain and of the tables), so
//! the OS runs [`check`] on that list once, before the first step, and refuses the step if it fails.
//!
//! The rule (the second reviewer's proposal Z-2 (3), `BUGET-FATA-IN-FATA.md` §2): no constant buffer of a QMD and no
//! table byte names an address inside the window, except the `dlogits` field (constant offset 0x38) of a launch
//! whose program the caller lists as quiet — `xent_o16`, `xent_r`, `xent_r3`, `xent_ko16`: their NAK listings never
//! load `c[0x0][0x38]` / `c[0x0][0x3c]` (T517, read from `tools/nak/out/*.sm86.txt`), while `xent` does. Every
//! 4-aligned 64-bit word is looked at (as T515 does); a number that only looks like an address in the window is
//! refused too — the check fails closed.
//!
//! Pure function on host memory: nothing here touches the board or a register. Our own code (`docs/PROVENANCE.md`).

use alloc::format;
use alloc::string::String;

use nvidia_rm570::regs::qmd_v03_00 as q;

use crate::train_step::DeadZones;
use crate::v10_step::words;

/// Why [`check`] refused the list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Violation {
    /// QMD `k` (or its constant buffer, `cbuf` = true) is not inside the zone: it cannot be checked.
    Outside { k: usize, cbuf: bool },
    /// QMD `k` (program `prog`) names `word`, inside the guard window, at constant offset `at`.
    Qmd {
        k: usize,
        prog: u64,
        at: usize,
        word: u64,
    },
    /// The table at `va` names `word`, inside the guard window, at byte `at`.
    Table { va: u64, at: usize, word: u64 },
}

impl Violation {
    /// One line for the OS report (Romanian, as the board reports).
    pub fn line(&self) -> String {
        match *self {
            Violation::Outside { k, cbuf: false } => {
                format!("R-3 REFUZAT: QMD-ul {k} in afara zonei")
            }
            Violation::Outside { k, cbuf: true } => {
                format!("R-3 REFUZAT: cbuf-ul QMD-ului {k} in afara zonei")
            }
            Violation::Qmd { k, prog, at, word } => format!(
                "R-3 REFUZAT: QMD-ul {k} (program {prog:#x}) numeste zona moarta la cbuf + {at:#x}: {word:#x}"
            ),
            Violation::Table { va, at, word } => format!(
                "R-3 REFUZAT: tabelul de la {va:#x} numeste zona moarta la + {at:#x}: {word:#x}"
            ),
        }
    }
}

/// The constant-buffer offset of `dlogits` in `xent` / `xent_k` and in every program built on them.
pub const DLOGITS_FIELD: usize = 0x38;

/// What [`check`] saw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scan {
    /// QMDs looked at.
    pub qmds: usize,
    /// Constant-buffer bytes looked at.
    pub cbuf_bytes: usize,
    /// Table bytes looked at.
    pub table_bytes: usize,
    /// Quiet launches that carry `dlogits` (the guard) at 0x38: one error launch per list.
    pub quiet: usize,
}

fn u64_at(b: &[u8], i: usize) -> u64 {
    let mut w = [0u8; 8];
    w.copy_from_slice(&b[i..i + 8]);
    u64::from_le_bytes(w)
}

/// The check of the final list: `zone` at `zone_va` holds the QMDs `qmds` and their constant buffers 0; `tables` =
/// `(va, bytes)` of every table the list points into (`-wq`, `-wqa`, `-cst`, `-pmax`: written once before step 1);
/// `quiet` = the board addresses of the programs that keep `dlogits` in their constants without loading it.
/// Refused (with the QMD, the offset and the word): a QMD or a constant buffer outside the zone, a word inside the
/// window anywhere but at 0x38 of a quiet launch, a quiet launch whose 0x38 is not exactly `dlogits`, a table word
/// inside the window.
pub fn check(
    zone: &[u8],
    zone_va: u64,
    qmds: &[u64],
    tables: &[(u64, &[u8])],
    dead: &DeadZones,
    quiet: &[u64],
) -> Result<Scan, Violation> {
    let (g0, gl) = dead.window();
    let g1 = g0.saturating_add(gl);
    let inside = |x: u64| x >= g0 && x < g1;
    let qn = nvidia_rm570::QMD_SIZE;
    let mut scan = Scan {
        qmds: 0,
        cbuf_bytes: 0,
        table_bytes: 0,
        quiet: 0,
    };
    for (k, &qva) in qmds.iter().enumerate() {
        let off = qva
            .checked_sub(zone_va)
            .map(|o| o as usize)
            .filter(|o| o.checked_add(qn).is_some_and(|e| e <= zone.len()))
            .ok_or(Violation::Outside { k, cbuf: false })?;
        let w = words(zone, off);
        let prog = u64::from(q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER.get(&w))
            | u64::from(q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_UPPER.get(&w)) << 32;
        let cva = u64::from(q::NVC6C0_QMDV03_00_CONSTANT_BUFFER_ADDR_LOWER(0).get(&w))
            | u64::from(q::NVC6C0_QMDV03_00_CONSTANT_BUFFER_ADDR_UPPER(0).get(&w)) << 32;
        let size = (q::NVC6C0_QMDV03_00_CONSTANT_BUFFER_SIZE_SHIFTED4(0).get(&w) as usize) << 4;
        let coff = cva
            .checked_sub(zone_va)
            .map(|o| o as usize)
            .filter(|o| o.checked_add(size).is_some_and(|e| e <= zone.len()))
            .ok_or(Violation::Outside { k, cbuf: true })?;
        let cb = &zone[coff..coff + size];
        let is_quiet = quiet.contains(&prog);
        let mut i = 0;
        while i + 8 <= cb.len() {
            let x = u64_at(cb, i);
            if inside(x) {
                if is_quiet && i == DLOGITS_FIELD && x == dead.guard {
                    scan.quiet += 1;
                } else {
                    return Err(Violation::Qmd {
                        k,
                        prog,
                        at: i,
                        word: x,
                    });
                }
            }
            i += 4;
        }
        scan.qmds += 1;
        scan.cbuf_bytes += size;
    }
    for &(tva, tb) in tables {
        let mut i = 0;
        while i + 8 <= tb.len() {
            let x = u64_at(tb, i);
            if inside(x) {
                return Err(Violation::Table {
                    va: tva,
                    at: i,
                    word: x,
                });
            }
            i += 4;
        }
        scan.table_bytes += tb.len();
    }
    Ok(scan)
}
