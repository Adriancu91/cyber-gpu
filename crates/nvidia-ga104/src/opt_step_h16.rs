//! C-168 v10 phase **F3c** (`docs/C-168_V10_F16_PROPUNERE.md` §18, session 322): the optimizer step that also writes
//! the binary16 copies of the weights the `_nt` products read on v10 — so the step no longer needs the 13 `f16_copy`
//! launches that re-read those pieces after `opt_step` wrote them (F3b).
//!
//! `tools/nak/opt_step.comp` with `-DH16`, compiled by the **first** NAK tool (Mesa 25.0.7, the compiler of
//! [`crate::opt_step::OPT_STEP`]): the step itself is [`crate::opt_step`]'s (same constants up to 0x78); two fields are
//! added at the end — `tab` (0x78) and `nr` (0x80). After writing its new w, thread i walks the table (entries
//! [`Entry`] `{lo, hi, dst}`, sorted, apart), stops at the first entry with `i < lo`, and when `lo ≤ i < hi` writes
//! `f16(w)` (to nearest, ties to even — the conversion of [`crate::mm_tc_v10::to_f16`]) at `dst + 2·(i − lo)`.
//! `nr = 0` is exactly `opt_step`.
//!
//! The table comes from the F3b plan ([`entries_from_copies`] over `v10_step::V10Plan::copies`: the same `bh`
//! addresses), 16 bytes per entry. The CPU model is `gpu_sim::cmdproc::opt_step_h16_on_cpu`. Tested **only in
//! SIMULARE** (T335); nothing here has run on a board, and nothing binds it into the step yet (F3d).

use alloc::vec::Vec;

use gpu_core::error::{GpuError, GpuResult};

use crate::f16_copy as fc;
use crate::opt_step as os;

/// `tools/nak/out/opt_step_h16.sm86.sass` (Mesa NAK 25.0.7, SM 8.6).
pub const OPT_STEP_H16: &[u8] = include_bytes!("../../../tools/nak/out/opt_step_h16.sm86.sass");
/// SHA-256 of [`OPT_STEP_H16`] (checked by a test; written in the note).
pub const OPT_STEP_H16_SHA256: &str =
    "8783091a77c8462286a8dcbbe68ae5697597486d338b7272063e5c02fca176d3";
/// Registers per thread (NAK dump `opt_step_h16.sm86.txt`).
pub const REGISTERS: u32 = 19;
/// Threads per block: 256 (as `opt_step`).
pub const BLOCK: [u32; 3] = os::BLOCK;
/// Where the table address sits in constant buffer 0.
pub const TAB_OFF: usize = os::CBUF_BYTES;
/// Where the number of entries sits in constant buffer 0.
pub const NR_OFF: usize = os::CBUF_BYTES + 8;
/// Bytes of constant buffer 0 the program reads.
pub const CBUF_BYTES: usize = NR_OFF + 4;
/// Bytes of one table entry: `lo`, `hi` (u32), `dst` (u64), little-endian.
pub const ENTRY_BYTES: usize = 16;
/// The most entries the driver writes (the program walks them one by one; #513 needs 13).
pub const MAX_ENTRIES: u32 = 64;

fn bad(why: &'static str) -> GpuError {
    GpuError::InvalidArgument(why)
}

/// One piece of the flat weight buffer that gets an f16 copy: elements `lo..hi` → `dst` (2 bytes each).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    pub lo: u32,
    pub hi: u32,
    pub dst: u64,
}

impl Entry {
    /// Bytes of the copy.
    pub fn bytes(&self) -> u64 {
        2 * u64::from(self.hi.saturating_sub(self.lo))
    }
}

/// The table as the program reads it.
pub fn table_bytes(entries: &[Entry]) -> Vec<u8> {
    let mut out = Vec::with_capacity(ENTRY_BYTES * entries.len());
    for e in entries {
        out.extend_from_slice(&e.lo.to_le_bytes());
        out.extend_from_slice(&e.hi.to_le_bytes());
        out.extend_from_slice(&e.dst.to_le_bytes());
    }
    out
}

/// The entries of the F3b plan's `f16_copy` launches (`v10_step::V10Plan::copies`) over the flat weight buffer at
/// `w` holding `n` numbers: `lo = (src − w) / 4`, `hi = lo + n`, `dst` unchanged; sorted by `lo`. Refused: a piece
/// outside the weights or not on a number, two pieces that overlap, more than [`MAX_ENTRIES`].
pub fn entries_from_copies(w: u64, n: u32, copies: &[fc::Args]) -> GpuResult<Vec<Entry>> {
    if copies.len() > MAX_ENTRIES as usize {
        return Err(bad("opt-h16: prea multe bucati"));
    }
    let mut out = Vec::with_capacity(copies.len());
    for c in copies {
        let off = c
            .src
            .checked_sub(w)
            .ok_or(bad("opt-h16: bucata inaintea greutatilor"))?;
        if !off.is_multiple_of(4) {
            return Err(bad("opt-h16: bucata nu incepe pe un numar"));
        }
        let lo = off / 4;
        let hi = lo + u64::from(c.n);
        if c.n == 0 || hi > u64::from(n) {
            return Err(bad("opt-h16: bucata in afara greutatilor"));
        }
        out.push(Entry {
            lo: lo as u32,
            hi: hi as u32,
            dst: c.dst,
        });
    }
    out.sort_by_key(|e| e.lo);
    if out.windows(2).any(|p| p[0].hi > p[1].lo) {
        return Err(bad("opt-h16: bucati suprapuse"));
    }
    Ok(out)
}

fn overlap(a: u64, al: u64, b: u64, bl: u64) -> bool {
    al != 0 && bl != 0 && a < b.saturating_add(bl) && b < a.saturating_add(al)
}

/// One launch: the step ([`os::Args`]) + the table at `tab` (GPU address, 16-byte aligned) with `entries`.
#[derive(Clone, Debug, PartialEq)]
pub struct Args {
    pub step: os::Args,
    pub tab: u64,
    pub entries: Vec<Entry>,
}

impl Args {
    /// What the driver lets through: the step's own checks ([`os::Args::cbuf`]); at most [`MAX_ENTRIES`] entries,
    /// sorted, apart, each `lo < hi ≤ n`, `dst` even; the table at 16 bytes (non-zero when there are entries); no copy
    /// over g, coef, w, m, v (when AdamW), the table, or another copy.
    pub fn fits(&self) -> bool {
        let s = &self.step;
        if s.cbuf().is_none() || self.entries.len() > MAX_ENTRIES as usize {
            return false;
        }
        if self.entries.is_empty() {
            return true;
        }
        let n4 = 4 * u64::from(s.n);
        let adam = s.mode == os::Mode::AdamW;
        let tab_len = (ENTRY_BYTES * self.entries.len()) as u64;
        if self.tab == 0 || !self.tab.is_multiple_of(16) {
            return false;
        }
        let mut busy: Vec<(u64, u64)> =
            alloc::vec![(s.g, n4), (s.coef, 4), (s.w, n4), (self.tab, tab_len)];
        if adam {
            busy.push((s.m, n4));
            busy.push((s.v, n4));
        }
        let mut prev_hi = 0u32;
        for (k, e) in self.entries.iter().enumerate() {
            if e.lo >= e.hi
                || e.hi > s.n
                || (k > 0 && e.lo < prev_hi)
                || e.dst == 0
                || !e.dst.is_multiple_of(2)
            {
                return false;
            }
            prev_hi = e.hi;
            if busy.iter().any(|&(a, l)| overlap(a, l, e.dst, e.bytes())) {
                return false;
            }
            busy.push((e.dst, e.bytes()));
        }
        true
    }

    /// Constant buffer 0: [`os::Args::cbuf`] + `tab` at 0x78, `nr` at 0x80 (NAK dump). `None` when [`Self::fits`]
    /// says no.
    pub fn cbuf(&self) -> Option<[u8; CBUF_BYTES]> {
        if !self.fits() {
            return None;
        }
        let base = self.step.cbuf()?;
        let mut cb = [0u8; CBUF_BYTES];
        cb[..os::CBUF_BYTES].copy_from_slice(&base);
        cb[TAB_OFF..TAB_OFF + 8].copy_from_slice(&self.tab.to_le_bytes());
        cb[NR_OFF..NR_OFF + 4].copy_from_slice(&(self.entries.len() as u32).to_le_bytes());
        Some(cb)
    }

    /// The grid: the step's (⌈n / 256⌉ blocks).
    pub fn grid(&self) -> [u32; 3] {
        self.step.grid()
    }

    /// Numbers that get an f16 copy.
    pub fn copied(&self) -> u64 {
        self.entries.iter().map(|e| u64::from(e.hi - e.lo)).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sha256::digest as sha256;

    #[test]
    fn opt_step_h16_is_the_compiled_one() {
        let hex: alloc::string::String = sha256(OPT_STEP_H16)
            .iter()
            .map(|b| alloc::format!("{b:02x}"))
            .collect();
        assert_eq!(hex, OPT_STEP_H16_SHA256);
        assert_eq!(OPT_STEP_H16.len() % 16, 0);
        assert_ne!(OPT_STEP_H16, os::OPT_STEP);
    }

    fn step() -> os::Args {
        os::Args {
            g: 0x1000_0000,
            coef: 0x0f00_0000,
            w: 0x2000_0000,
            m: 0x3000_0000,
            v: 0x4000_0000,
            n: 1 << 20,
            mode: os::Mode::AdamW,
            scalars: [-1e-3, 0.999_99, 0.1, 0.999, 0.001, 0.5, -2e-3, 1e-8],
        }
    }

    #[test]
    fn opt_step_h16_constants_and_refusals() {
        let e = alloc::vec![
            Entry {
                lo: 0,
                hi: 4096,
                dst: 0x5000_0000
            },
            Entry {
                lo: 8192,
                hi: 8192 + 768,
                dst: 0x5000_2000
            },
        ];
        let a = Args {
            step: step(),
            tab: 0x6000_0000,
            entries: e.clone(),
        };
        let cb = a.cbuf().unwrap();
        assert_eq!(&cb[..os::CBUF_BYTES], &step().cbuf().unwrap()[..]);
        assert_eq!(&cb[0x78..0x80], &0x6000_0000u64.to_le_bytes());
        assert_eq!(&cb[0x80..0x84], &2u32.to_le_bytes());
        assert_eq!(a.grid(), step().grid());
        assert_eq!(a.copied(), 4096 + 768);
        let t = table_bytes(&e);
        assert_eq!(t.len(), 32);
        assert_eq!(&t[16..20], &8192u32.to_le_bytes());
        assert_eq!(&t[24..32], &0x5000_2000u64.to_le_bytes());
        // no entries = opt_step's constants + 0
        let z = Args {
            step: step(),
            tab: 0,
            entries: Vec::new(),
        };
        assert_eq!(&z.cbuf().unwrap()[0x78..0x84], &[0u8; 12]);
        let with = |f: &dyn Fn(&mut Args)| {
            let mut b = a.clone();
            f(&mut b);
            b
        };
        for b in [
            with(&|b| b.tab = 0),
            with(&|b| b.tab = 0x6000_0008),
            with(&|b| b.entries.swap(0, 1)),
            with(&|b| b.entries[1].lo = 4000),
            with(&|b| b.entries[0].hi = 0),
            with(&|b| b.entries[1].hi = (1 << 20) + 1),
            with(&|b| b.entries[0].dst = 0x5000_0001),
            with(&|b| b.entries[0].dst = 0),
            with(&|b| b.entries[1].dst = 0x5000_1000), // over the first copy
            with(&|b| b.entries[0].dst = 0x2000_0000 + 64), // over w
            with(&|b| b.entries[0].dst = 0x4000_0000), // over v
            with(&|b| b.entries[0].dst = 0x6000_0000 - 16), // over the table
            with(&|b| b.step.n = 0),
            with(&|b| {
                b.entries = (0..=MAX_ENTRIES)
                    .map(|k| Entry {
                        lo: 16 * k,
                        hi: 16 * k + 8,
                        dst: 0x5000_0000 + 64 * u64::from(k),
                    })
                    .collect()
            }),
        ] {
            assert!(!b.fits(), "{b:?}");
            assert_eq!(b.cbuf(), None);
        }
        // SGD: m, v are not touched, a copy may sit there
        let mut s = a.clone();
        s.step.mode = os::Mode::Sgd;
        s.entries[0].dst = 0x4000_0000;
        assert!(s.fits());
    }

    #[test]
    fn entries_from_the_f3b_copies() {
        let w = 0x2000_0000u64;
        let copies = [
            fc::Args {
                src: w + 4 * 9000,
                dst: 0x5010_0000,
                n: 2304,
            },
            fc::Args {
                src: w,
                dst: 0x5000_0000,
                n: 4096,
            },
        ];
        let e = entries_from_copies(w, 1 << 20, &copies).unwrap();
        assert_eq!(
            e,
            [
                Entry {
                    lo: 0,
                    hi: 4096,
                    dst: 0x5000_0000
                },
                Entry {
                    lo: 9000,
                    hi: 9000 + 2304,
                    dst: 0x5010_0000
                },
            ]
        );
        for bad in [
            alloc::vec![fc::Args {
                src: w - 16,
                dst: 0x5000_0000,
                n: 8
            }],
            alloc::vec![fc::Args {
                src: w + 2,
                dst: 0x5000_0000,
                n: 8
            }],
            alloc::vec![fc::Args {
                src: w + 4 * ((1 << 20) - 8),
                dst: 0x5000_0000,
                n: 16
            }],
            alloc::vec![
                fc::Args {
                    src: w,
                    dst: 0x5000_0000,
                    n: 4096
                },
                fc::Args {
                    src: w + 4 * 4000,
                    dst: 0x5010_0000,
                    n: 8
                },
            ],
        ] {
            assert!(entries_from_copies(w, 1 << 20, &bad).is_err());
        }
    }
}
