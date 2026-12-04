//! C-160 point 4 — training program 3: LayerNorm forward over rows that keeps the row statistics
//! (`tools/nak/ln_fwd.comp`, compiled by Mesa NAK 25.0.7 for SM 8.6). One block of 256 threads per row of `c`
//! numbers (any `c`, two passes over the row in memory):
//!
//! `μ = Σx / c`, `var = Σ(x − μ)² / c`, `rstd = 1/√(var + eps)`, `y = (x − μ)·rstd·γ + β`; `mean[r] = μ`,
//! `rstd[r] = rstd` for the backward programs (`ln_back`, `colsum`).
//!
//! One `MUFU.RSQ` per row (approximate on the board), so the CPU model (`gpu_compute::layer::ln_fwd_gpu256`) takes
//! 1/√ correctly rounded and both are judged against the f64 training oracle (`gpu_compute::train::layernorm_rows`,
//! `layernorm_stats`) within a margin written before the measurement. Tested **only in SIMULARE** (T157).

use crate::qmd::{MAX_SHARED_BYTES, SharedMemory};

/// `tools/nak/out/ln_fwd.sm86.sass` (Mesa NAK 25.0.7, SM 8.6).
pub const LN_FWD: &[u8] = include_bytes!("../../../tools/nak/out/ln_fwd.sm86.sass");
/// SHA-256 of [`LN_FWD`] (checked by a test; written in the note).
pub const LN_FWD_SHA256: &str = "895fc7988e387cd8ff279695996f5a78e3f326874fa8013aac5efea31e9f2204";
/// Registers per thread (NAK dump `ln_fwd.sm86.txt`).
pub const REGISTERS: u32 = 19;
/// Threads per block: 256 (8 warps); one block per row.
pub const BLOCK: [u32; 3] = [256, 1, 1];
/// Shared memory: the 8 warp results (`parts[8]`), reused by both sums; one barrier.
pub const SHARED: SharedMemory = SharedMemory {
    bytes: 8 * 4,
    max_bytes: MAX_SHARED_BYTES,
    barriers: 1,
};
/// Bytes of constant buffer 0 the program reads (push constants end at 0x64).
pub const CBUF_BYTES: usize = 0x64;

/// One launch: GPU virtual addresses, the number of rows, numbers per row and ε.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Args {
    /// `[rows, c]` f32: the input.
    pub x: u64,
    /// `[c]` f32: γ.
    pub gamma: u64,
    /// `[c]` f32: β.
    pub beta: u64,
    /// `[rows, c]` f32, written: the output.
    pub y: u64,
    /// `[rows]` f32, written: μ of every row.
    pub mean: u64,
    /// `[rows]` f32, written: 1/√(var + eps) of every row.
    pub rstd: u64,
    pub rows: u32,
    pub c: u32,
    /// ε (Kronos: 1e-5).
    pub eps: f32,
}

impl Args {
    /// `1/c` as the program receives it (f32, correctly rounded).
    pub fn inv_c(&self) -> f32 {
        1.0 / self.c as f32
    }

    /// Constant buffer 0 as NVK lays it out for this program (NAK dump): the workgroup base at 0x0/0x4 (left 0),
    /// x/γ/β/y/μ/rstd at 0x28/0x30/0x38/0x40/0x48/0x50, c at 0x58, 1/c at 0x5c, ε at 0x60. `None` for an empty
    /// launch, a missing address or an ε that is not a positive finite number.
    pub fn cbuf(&self) -> Option<[u8; CBUF_BYTES]> {
        if self.rows == 0 || self.c == 0 || !(self.eps > 0.0 && self.eps.is_finite()) {
            return None;
        }
        let vas = [self.x, self.gamma, self.beta, self.y, self.mean, self.rstd];
        if vas.contains(&0) {
            return None;
        }
        let mut cb = [0u8; CBUF_BYTES];
        for (i, va) in vas.iter().enumerate() {
            let off = 0x28 + 8 * i;
            cb[off..off + 8].copy_from_slice(&va.to_le_bytes());
        }
        cb[0x58..0x5c].copy_from_slice(&self.c.to_le_bytes());
        cb[0x5c..0x60].copy_from_slice(&self.inv_c().to_bits().to_le_bytes());
        cb[0x60..0x64].copy_from_slice(&self.eps.to_bits().to_le_bytes());
        Some(cb)
    }

    /// The grid: one block per row.
    pub fn grid(&self) -> [u32; 3] {
        [self.rows, 1, 1]
    }
}

// --- C-169 S3c (`docs/C-169_PAS_8BITI_PLAN.md` §15, session 316): LayerNorm forward that also rounds its row to 8 bits ---

/// `tools/nak/out2/ln_fwd_q8.sm86.sass`: `tools/nak/ln_fwd.comp` with `-DQ8`, second NAK tool (Mesa 26.3.1, SM 8.6),
/// `FMA_EXACT=1` (the division of `q8_div.glsl`). y, μ and rstd as [`LN_FWD`]; in addition the row of y rounded to 8 bits
/// exactly as `q8_rows` does it (`gpu_compute::q8_step::quantize_rows_gpu_order`): q `[rows, c]` int8 and s `[rows]`.
/// One launch instead of `ln_fwd` + `q8_rows`. Tested **only in SIMULARE** (T328).
pub const LN_FWD_Q8: &[u8] = include_bytes!("../../../tools/nak/out2/ln_fwd_q8.sm86.sass");
/// SHA-256 of [`LN_FWD_Q8`] (checked by a test; written in the note).
pub const LN_FWD_Q8_SHA256: &str =
    "048d65d5593ece980f8acfca08d91b095ef29129418f8863246d4067e4ff8680";
/// Registers per thread (NAK dump `ln_fwd_q8.sm86.txt`).
pub const Q8_REGISTERS: u32 = 24;
/// Shared memory: `int qv[1024]` (the rounded row, packed 4 per word on the way out) + `parts[8]`; one barrier.
pub const Q8_SHARED: SharedMemory = SharedMemory {
    bytes: 4096 + 8 * 4,
    max_bytes: MAX_SHARED_BYTES,
    barriers: 1,
};
/// The longest row [`LN_FWD_Q8`] takes: y is kept in registers, at most 4 values per thread.
pub const Q8_MAX_C: u32 = 1024;
/// Bytes of constant buffer 0 (NVK 26.3.1 puts the push constants at 0x700, as `mm_tc`).
pub const Q8_CBUF_BYTES: usize = crate::mm_tc::CBUF_BYTES;
/// Where the push constants start in constant buffer 0 (NVK 26.3.1).
pub const Q8_PUSH_BASE: usize = crate::mm_tc::PUSH_BASE;

/// One launch of [`LN_FWD_Q8`]: today's [`Args`] plus the int8 copy and the row scales.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Q8Args {
    pub ln: Args,
    /// `[rows, c]` int8, written: y rounded per row (as `q8_rows` writes it).
    pub q: u64,
    /// `[rows]` f32, written: the scale of every row.
    pub s: u64,
}

fn overlaps(a: u64, la: u64, b: u64, lb: u64) -> bool {
    a < b.saturating_add(lb) && b < a.saturating_add(la)
}

impl Q8Args {
    /// What the program takes: today's conditions, `c` a multiple of 4 and ≤ [`Q8_MAX_C`], every address at 4 bytes,
    /// q and s apart from each other and from every other buffer (they are written while x, γ, β are read and y, μ,
    /// rstd written).
    pub fn fits(&self) -> bool {
        let l = &self.ln;
        if l.rows == 0
            || l.c == 0
            || !l.c.is_multiple_of(4)
            || l.c > Q8_MAX_C
            || !(l.eps > 0.0 && l.eps.is_finite())
        {
            return false;
        }
        let rows = u64::from(l.rows);
        let c = u64::from(l.c);
        let bufs = [
            (l.x, 4 * rows * c),
            (l.gamma, 4 * c),
            (l.beta, 4 * c),
            (l.y, 4 * rows * c),
            (l.mean, 4 * rows),
            (l.rstd, 4 * rows),
        ];
        let (q, s) = ((self.q, rows * c), (self.s, 4 * rows));
        let all = [bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], q, s];
        if all.iter().any(|(va, _)| *va == 0 || !va.is_multiple_of(4)) {
            return false;
        }
        if overlaps(q.0, q.1, s.0, s.1) {
            return false;
        }
        !bufs
            .iter()
            .any(|b| overlaps(q.0, q.1, b.0, b.1) || overlaps(s.0, s.1, b.0, b.1))
    }

    /// Constant buffer 0 (NAK dump): x/γ/β/y/μ/rstd/q/s at 0x700 … 0x738, c at 0x740, 1/c at 0x744, ε at 0x748.
    /// `None` when [`Self::fits`] says no.
    pub fn cbuf(&self) -> Option<[u8; Q8_CBUF_BYTES]> {
        if !self.fits() {
            return None;
        }
        let l = &self.ln;
        let mut cb = [0u8; Q8_CBUF_BYTES];
        let vas = [l.x, l.gamma, l.beta, l.y, l.mean, l.rstd, self.q, self.s];
        for (i, va) in vas.iter().enumerate() {
            let off = Q8_PUSH_BASE + 8 * i;
            cb[off..off + 8].copy_from_slice(&va.to_le_bytes());
        }
        let o = Q8_PUSH_BASE + 0x40;
        cb[o..o + 4].copy_from_slice(&l.c.to_le_bytes());
        cb[o + 4..o + 8].copy_from_slice(&l.inv_c().to_bits().to_le_bytes());
        cb[o + 8..o + 12].copy_from_slice(&l.eps.to_bits().to_le_bytes());
        Some(cb)
    }

    /// The grid: one block per row (as [`Args::grid`]).
    pub fn grid(&self) -> [u32; 3] {
        self.ln.grid()
    }
}

/// C-169 §75 (session 370): `tools/nak/out2/ln_fwd_q8_w.sm86.sass` — [`LN_FWD_Q8`] with ONE WARP PER ROW
/// (`tools/nak/ln_fwd_q8_w.comp`, second NAK tool, `FMA_EXACT=1`): blocks of [`Q8W_BLOCK`] (32 threads), the same grid
/// (one block per row) and the same constant buffer ([`Q8Args::cbuf`]); the row read once into registers, no barrier,
/// no shared memory. Every sum in the order of [`LN_FWD_Q8`] (lane l makes the chains of the old threads l + 32w), so
/// the same y, μ, rstd, q and s (T397, SIMULARE). Takes c % 128 == 0 ([`Q8Args::fits_w`]). Not yet run on a board.
pub const LN_FWD_Q8_W: &[u8] = include_bytes!("../../../tools/nak/out2/ln_fwd_q8_w.sm86.sass");
/// SHA-256 of [`LN_FWD_Q8_W`] (checked by a test; written in the note).
pub const LN_FWD_Q8_W_SHA256: &str =
    "bc81e27dfab6d5075c478f36b050db35158b2987be7155e761c4074108e0643f";
/// Registers per thread (NAK dump `ln_fwd_q8_w.sm86.txt`).
pub const Q8W_REGISTERS: u32 = 144;
/// No shared memory, no barrier.
pub const Q8W_SHARED: SharedMemory = SharedMemory {
    bytes: 0,
    max_bytes: MAX_SHARED_BYTES,
    barriers: 0,
};
/// Threads per block of [`LN_FWD_Q8_W`]: one warp per row.
pub const Q8W_BLOCK: [u32; 3] = [32, 1, 1];

impl Q8Args {
    /// What [`LN_FWD_Q8_W`] also needs: [`Self::fits`] and c % 128 == 0 (every lane holds c / 32 values, the packing
    /// goes by 128 numbers).
    pub fn fits_w(&self) -> bool {
        self.fits() && self.ln.c.is_multiple_of(128)
    }
}

// --- C-168 v10 F3a (`docs/C-168_V10_F16_PROPUNERE.md` §11, session 317): LayerNorm forward that also writes y as f16 ---

/// `tools/nak/out2/ln_fwd_h16.sm86.sass`: `tools/nak/ln_fwd.comp` with `-DH16`, second NAK tool (Mesa 26.3.1, SM 8.6).
/// y, μ and rstd as [`LN_FWD`]; in addition `yh [rows, c]` binary16 = y converted to nearest, ties to even (the
/// conversion `mm_tc` / v9 apply to their operands, `crate::mm_tc_v10::to_f16`), so `mm_tc_v10*` on yh gives the bits
/// `mm_tc` gives on y. One launch, +2 bytes written per number. Tested **only in SIMULARE** (T329).
pub const LN_FWD_H16: &[u8] = include_bytes!("../../../tools/nak/out2/ln_fwd_h16.sm86.sass");
/// SHA-256 of [`LN_FWD_H16`] (checked by a test; written in the note).
pub const LN_FWD_H16_SHA256: &str =
    "13744557c2cfdfde20e464c8489e06c5a942144bf200acf8ce73f8a307c52d3b";
/// Registers per thread (NAK dump `ln_fwd_h16.sm86.txt`).
pub const H16_REGISTERS: u32 = 24;
/// Shared memory: the 8 warp results, one barrier (as [`SHARED`]).
pub const H16_SHARED: SharedMemory = SHARED;
/// Bytes of constant buffer 0 (NVK 26.3.1 puts the push constants at 0x700, as `mm_tc`).
pub const H16_CBUF_BYTES: usize = crate::mm_tc::CBUF_BYTES;
/// Where the push constants start in constant buffer 0 (NVK 26.3.1).
pub const H16_PUSH_BASE: usize = crate::mm_tc::PUSH_BASE;

/// One launch of [`LN_FWD_H16`]: today's [`Args`] plus the address of the f16 copy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct H16Args {
    pub ln: Args,
    /// `[rows, c]` binary16, written: y rounded to nearest-even. At 16 bytes (what `mm_tc_v10::fits` asks of A).
    pub yh: u64,
}

impl H16Args {
    /// What the driver sends: today's conditions, x … rstd at 4 bytes, yh at 16 bytes and apart from every other
    /// buffer (it is written while x, γ, β are read and y, μ, rstd written).
    pub fn fits(&self) -> bool {
        let l = &self.ln;
        if l.rows == 0 || l.c == 0 || !(l.eps > 0.0 && l.eps.is_finite()) {
            return false;
        }
        let rows = u64::from(l.rows);
        let c = u64::from(l.c);
        let bufs = [
            (l.x, 4 * rows * c),
            (l.gamma, 4 * c),
            (l.beta, 4 * c),
            (l.y, 4 * rows * c),
            (l.mean, 4 * rows),
            (l.rstd, 4 * rows),
        ];
        if bufs.iter().any(|(va, _)| *va == 0 || !va.is_multiple_of(4)) {
            return false;
        }
        if self.yh == 0 || !self.yh.is_multiple_of(16) {
            return false;
        }
        let h = (self.yh, 2 * rows * c);
        !bufs.iter().any(|b| overlaps(h.0, h.1, b.0, b.1))
    }

    /// Constant buffer 0 (NAK dump): x/γ/β/y/μ/rstd/yh at 0x700 … 0x730, c at 0x738, 1/c at 0x73c, ε at 0x740.
    /// `None` when [`Self::fits`] says no.
    pub fn cbuf(&self) -> Option<[u8; H16_CBUF_BYTES]> {
        if !self.fits() {
            return None;
        }
        let l = &self.ln;
        let mut cb = [0u8; H16_CBUF_BYTES];
        let vas = [l.x, l.gamma, l.beta, l.y, l.mean, l.rstd, self.yh];
        for (i, va) in vas.iter().enumerate() {
            let off = H16_PUSH_BASE + 8 * i;
            cb[off..off + 8].copy_from_slice(&va.to_le_bytes());
        }
        let o = H16_PUSH_BASE + 0x38;
        cb[o..o + 4].copy_from_slice(&l.c.to_le_bytes());
        cb[o + 4..o + 8].copy_from_slice(&l.inv_c().to_bits().to_le_bytes());
        cb[o + 8..o + 12].copy_from_slice(&l.eps.to_bits().to_le_bytes());
        Some(cb)
    }

    /// The grid: one block per row (as [`Args::grid`]).
    pub fn grid(&self) -> [u32; 3] {
        self.ln.grid()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sha256::digest as sha256;

    fn q8(rows: u32, c: u32) -> Q8Args {
        Q8Args {
            ln: Args {
                x: 0x1000_0000,
                gamma: 0x2000_0000,
                beta: 0x2100_0000,
                y: 0x3000_0000,
                mean: 0x4000_0000,
                rstd: 0x4100_0000,
                rows,
                c,
                eps: 1e-5,
            },
            q: 0x5000_0000,
            s: 0x6000_0000,
        }
    }

    #[test]
    fn ln_fwd_q8_is_the_compiled_one() {
        let hex: alloc::string::String = sha256(LN_FWD_Q8)
            .iter()
            .map(|b| alloc::format!("{b:02x}"))
            .collect();
        assert_eq!(hex, LN_FWD_Q8_SHA256);
        assert_eq!(LN_FWD_Q8.len() % 16, 0);
    }

    #[test]
    fn ln_fwd_q8_w_is_the_compiled_one() {
        let hex: alloc::string::String = sha256(LN_FWD_Q8_W)
            .iter()
            .map(|b| alloc::format!("{b:02x}"))
            .collect();
        assert_eq!(hex, LN_FWD_Q8_W_SHA256);
        assert_eq!(LN_FWD_Q8_W.len() % 16, 0);
        assert_ne!(LN_FWD_Q8_W, LN_FWD_Q8);
    }

    #[test]
    fn ln_fwd_q8_constants_and_refusals() {
        let a = q8(3072, 768);
        let cb = a.cbuf().unwrap();
        assert_eq!(&cb[0x700..0x708], &0x1000_0000u64.to_le_bytes());
        assert_eq!(&cb[0x730..0x738], &0x5000_0000u64.to_le_bytes());
        assert_eq!(&cb[0x738..0x740], &0x6000_0000u64.to_le_bytes());
        assert_eq!(&cb[0x740..0x744], &768u32.to_le_bytes());
        assert_eq!(&cb[0x744..0x748], &(1.0f32 / 768.0).to_bits().to_le_bytes());
        assert_eq!(&cb[0x748..0x74c], &1e-5f32.to_bits().to_le_bytes());
        assert_eq!(a.grid(), [3072, 1, 1]);
        assert!(q8(1, 1024).fits());
        for bad in [
            q8(4, 1028),
            q8(4, 766),
            q8(0, 768),
            Q8Args { q: 0, ..q8(4, 768) },
            Q8Args {
                s: 0x6000_0002,
                ..q8(4, 768)
            },
            // q over y, s over μ, q over s
            Q8Args {
                q: 0x3000_0000 + 64,
                ..q8(4, 768)
            },
            Q8Args {
                s: 0x4000_0008,
                ..q8(4, 768)
            },
            Q8Args {
                s: 0x5000_0000 + 3000,
                ..q8(4, 768)
            },
        ] {
            assert!(!bad.fits(), "{bad:?}");
            assert_eq!(bad.cbuf(), None);
        }
        // just touching (no overlap) is fine: q ends where s starts
        assert!(
            Q8Args {
                s: 0x5000_0000 + 4 * 768,
                ..q8(4, 768)
            }
            .fits()
        );
    }

    fn h16(rows: u32, c: u32) -> H16Args {
        H16Args {
            ln: q8(rows, c).ln,
            yh: 0x5000_0000,
        }
    }

    #[test]
    fn ln_fwd_h16_is_the_compiled_one() {
        let hex: alloc::string::String = sha256(LN_FWD_H16)
            .iter()
            .map(|b| alloc::format!("{b:02x}"))
            .collect();
        assert_eq!(hex, LN_FWD_H16_SHA256);
        assert_eq!(LN_FWD_H16.len() % 16, 0);
        assert_ne!(LN_FWD_H16, LN_FWD);
        assert_ne!(LN_FWD_H16, LN_FWD_Q8);
    }

    #[test]
    fn ln_fwd_h16_constants_and_refusals() {
        let a = h16(3072, 768);
        let cb = a.cbuf().unwrap();
        assert_eq!(&cb[0x700..0x708], &0x1000_0000u64.to_le_bytes());
        assert_eq!(&cb[0x728..0x730], &0x4100_0000u64.to_le_bytes());
        assert_eq!(&cb[0x730..0x738], &0x5000_0000u64.to_le_bytes());
        assert_eq!(&cb[0x738..0x73c], &768u32.to_le_bytes());
        assert_eq!(&cb[0x73c..0x740], &(1.0f32 / 768.0).to_bits().to_le_bytes());
        assert_eq!(&cb[0x740..0x744], &1e-5f32.to_bits().to_le_bytes());
        assert_eq!(a.grid(), [3072, 1, 1]);
        assert!(h16(1, 4096).fits()); // any c, as ln_fwd
        for bad in [
            h16(0, 768),
            h16(4, 0),
            H16Args {
                yh: 0,
                ..h16(4, 768)
            },
            H16Args {
                yh: 0x5000_0008,
                ..h16(4, 768)
            },
            // yh over y, over rstd, over x
            H16Args {
                yh: 0x3000_0000 + 4096,
                ..h16(4, 768)
            },
            H16Args {
                yh: 0x4100_0000 - 16,
                ..h16(4, 768)
            },
            H16Args {
                yh: 0x1000_0000,
                ..h16(4, 768)
            },
        ] {
            assert!(!bad.fits(), "{bad:?}");
            assert_eq!(bad.cbuf(), None);
        }
        assert!(
            H16Args {
                yh: 0x4100_0000 + 16,
                ..h16(4, 768)
            }
            .fits()
        );
    }
}
