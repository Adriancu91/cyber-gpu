//! C-183 A0 (lipsa L2) — reading Kronos's window list `ferestre.bin` (KFE1, version 1): the start and the mixture
//! group of every training window, in the order the Windows loop draws them, so a run in the OS sees the same data.
//!
//! The format is Kronos's (`FORMAT.md` in the start package, hub `integrare/kronos/PACHET_OS.md`, read as a
//! specification; the writer is `cyberspace/unelte/pachet_os.py`); this code is ours. Little-endian:
//! `KFE1`, version u32, steps u64, accumulation u32, batch u32, context u32, K u32, group count G u32, G names
//! (u32 length + UTF-8), then N = steps × accumulation × batch starts (i64), then N groups (u8; 255 = no mixture).
//! Window i = (step × accumulation + micro) × batch + j. Pure functions, no I/O, no panics on any input.

use alloc::string::String;
use alloc::vec::Vec;

use gpu_core::error::{GpuError, GpuResult};

use crate::run_loop::Phase;

/// The file's first four bytes.
pub const MAGIC: &[u8; 4] = b"KFE1";
/// The only version known.
pub const VERSION: u32 = 1;
/// The group of a window drawn without a mixture (uniform draw).
pub const NO_GROUP: u8 = 255;
/// Bytes before the group names.
pub const FIXED_HEADER: usize = 36;

fn bad(why: &'static str) -> GpuError {
    GpuError::InvalidArgument(why)
}

/// A parsed `ferestre.bin`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Windows {
    pub steps: u64,
    pub accumulation: u32,
    pub batch: u32,
    pub context: u32,
    pub k: u32,
    pub groups: Vec<String>,
    starts: Vec<i64>,
    group_of: Vec<u8>,
}

/// The size of a file with these numbers and group names (`None` on overflow).
pub fn file_size(steps: u64, accumulation: u32, batch: u32, group_names: &[&str]) -> Option<u64> {
    let n = steps
        .checked_mul(accumulation as u64)?
        .checked_mul(batch as u64)?;
    let names: u64 = group_names.iter().map(|g| 4 + g.len() as u64).sum();
    (FIXED_HEADER as u64)
        .checked_add(names)?
        .checked_add(n.checked_mul(9)?)
}

struct Cursor<'a> {
    f: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> GpuResult<&'a [u8]> {
        let end = self.at.checked_add(n).ok_or(bad("kfe1: fisier taiat"))?;
        let s = self.f.get(self.at..end).ok_or(bad("kfe1: fisier taiat"))?;
        self.at = end;
        Ok(s)
    }
    fn u32(&mut self) -> GpuResult<u32> {
        let mut a = [0u8; 4];
        a.copy_from_slice(self.take(4)?);
        Ok(u32::from_le_bytes(a))
    }
    fn u64(&mut self) -> GpuResult<u64> {
        let mut a = [0u8; 8];
        a.copy_from_slice(self.take(8)?);
        Ok(u64::from_le_bytes(a))
    }
}

impl Windows {
    /// Parses a whole file. Any inconsistency (magic, version, size, a negative start, an unknown group) is an error.
    pub fn parse(f: &[u8]) -> GpuResult<Windows> {
        let mut c = Cursor { f, at: 0 };
        if c.take(4)? != MAGIC {
            return Err(bad("kfe1: nu incepe cu KFE1"));
        }
        if c.u32()? != VERSION {
            return Err(bad("kfe1: alta versiune decat 1"));
        }
        let steps = c.u64()?;
        let accumulation = c.u32()?;
        let batch = c.u32()?;
        let context = c.u32()?;
        let k = c.u32()?;
        let n_groups = c.u32()?;
        if n_groups > NO_GROUP as u32 {
            return Err(bad("kfe1: prea multe grupe"));
        }
        let mut groups = Vec::with_capacity(n_groups as usize);
        for _ in 0..n_groups {
            let n = c.u32()? as usize;
            let name =
                core::str::from_utf8(c.take(n)?).map_err(|_| bad("kfe1: nume care nu e UTF-8"))?;
            groups.push(String::from(name));
        }
        let n = steps
            .checked_mul(accumulation as u64)
            .and_then(|x| x.checked_mul(batch as u64))
            .and_then(|x| usize::try_from(x).ok())
            .ok_or(bad("kfe1: prea multe ferestre"))?;
        let need = n
            .checked_mul(9)
            .and_then(|x| x.checked_add(c.at))
            .ok_or(bad("kfe1: prea multe ferestre"))?;
        if need != f.len() {
            return Err(bad("kfe1: marimea nu se potriveste cu antetul"));
        }
        let starts: Vec<i64> = c
            .take(8 * n)?
            .as_chunks::<8>()
            .0
            .iter()
            .map(|q| i64::from_le_bytes(*q))
            .collect();
        if starts.iter().any(|&s| s < 0) {
            return Err(bad("kfe1: inceput negativ"));
        }
        let group_of = c.take(n)?.to_vec();
        if group_of
            .iter()
            .any(|&g| g != NO_GROUP && g as u32 >= n_groups)
        {
            return Err(bad("kfe1: grupa necunoscuta"));
        }
        Ok(Windows {
            steps,
            accumulation,
            batch,
            context,
            k,
            groups,
            starts,
            group_of,
        })
    }

    /// Number of windows (steps × accumulation × batch).
    pub fn len(&self) -> usize {
        self.starts.len()
    }

    /// True when the file holds no window.
    pub fn is_empty(&self) -> bool {
        self.starts.is_empty()
    }

    /// Index of window `j` of micro-batch `micro` of step `step` (`None` outside the file).
    pub fn index(&self, step: u64, micro: u32, j: u32) -> Option<usize> {
        if step >= self.steps || micro >= self.accumulation || j >= self.batch {
            return None;
        }
        let i = (step * self.accumulation as u64 + micro as u64) * self.batch as u64 + j as u64;
        usize::try_from(i).ok()
    }

    /// Start of window `i`, in tokens, in the W2 token string.
    pub fn start(&self, i: usize) -> Option<i64> {
        self.starts.get(i).copied()
    }

    /// Group of window `i` (an index into [`Windows::groups`], or [`NO_GROUP`]).
    pub fn group(&self, i: usize) -> Option<u8> {
        self.group_of.get(i).copied()
    }

    /// The `batch` starts of one micro-batch.
    pub fn batch_starts(&self, step: u64, micro: u32) -> Option<&[i64]> {
        let i = self.index(step, micro, 0)?;
        self.starts.get(i..i + self.batch as usize)
    }

    /// Tokens per window: context + K in the patch phase, context + 1 after (the starts do not depend on the phase).
    pub fn window_len(&self, phase: Phase) -> u64 {
        match phase {
            Phase::Patches => self.context as u64 + self.k as u64,
            Phase::Tokens => self.context as u64 + 1,
        }
    }

    /// How many windows of each group (the last entry counts [`NO_GROUP`]): the check Kronos made against the runs.
    pub fn group_counts(&self, steps: u64) -> Vec<u64> {
        let mut out = alloc::vec![0u64; self.groups.len() + 1];
        let per_step = self.accumulation as u64 * self.batch as u64;
        let n = steps.min(self.steps).saturating_mul(per_step) as usize;
        for &g in &self.group_of[..n.min(self.group_of.len())] {
            let slot = if g == NO_GROUP {
                self.groups.len()
            } else {
                g as usize
            };
            out[slot] += 1;
        }
        out
    }
}

/// Writes a file (for tests and host tools; the OS only reads). `starts.len()` must be steps × accumulation × batch.
#[allow(clippy::too_many_arguments)]
pub fn write(
    steps: u64,
    accumulation: u32,
    batch: u32,
    context: u32,
    k: u32,
    group_names: &[&str],
    starts: &[i64],
    groups: &[u8],
) -> GpuResult<Vec<u8>> {
    let size = file_size(steps, accumulation, batch, group_names).ok_or(bad("kfe1: prea mare"))?;
    let n = (size as usize - FIXED_HEADER) - group_names.iter().map(|g| 4 + g.len()).sum::<usize>();
    if starts.len() * 9 != n || groups.len() != starts.len() {
        return Err(bad("kfe1: numarul ferestrelor nu se potriveste"));
    }
    let mut b = Vec::with_capacity(size as usize);
    b.extend_from_slice(MAGIC);
    b.extend_from_slice(&VERSION.to_le_bytes());
    b.extend_from_slice(&steps.to_le_bytes());
    for v in [accumulation, batch, context, k, group_names.len() as u32] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    for g in group_names {
        b.extend_from_slice(&(g.len() as u32).to_le_bytes());
        b.extend_from_slice(g.as_bytes());
    }
    for s in starts {
        b.extend_from_slice(&s.to_le_bytes());
    }
    b.extend_from_slice(groups);
    Ok(b)
}
