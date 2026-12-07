//! C-173 F, step F-a (`docs/C-173_ATENTIA_PROPRIE_PLAN.md` §13, plan and predictions F-1 … F-7 written before this
//! code; Adrian's "Da flash", hub `DECIZII.md` 7 Dec 2026 13:15): the CPU **oracle of FlashAttention, variant F7** —
//! what the four planned programs compute, in their order, with the same f16 rounding of every product operand as
//! today's tensor-core programs (Q, K, V, P, dO, dS → binary16; products added in f32 by [`mma::mma16_hw`] with the
//! adder fitted in os-335, [`GA104_OS335`]).
//!
//! - [`fwd`] (`attn_fwd_fa`): per head and 64-row tile, **one pass** over the key tiles kt ≤ rt: S = Q·Kᵀ,
//!   x = S·scale (masked above the diagonal), the running maximum m and sum l (the old sum and the rows of O scaled by
//!   ex2((m_old − m)·log2e) when the maximum grows), P = ex2((x − m)·log2e) rounded to f16, O += P·V. At the end
//!   att = O·(1/l) and **lse** = m·log2e + log2(l) (base 2, one f32 per row). P is never stored.
//! - [`dsum`] (`attn_dsum`): D = Σ_e f16(dO)·O per row of a head (an `ffma` chain over e = 0 … 63, the order of
//!   today's `dot`; dO rounded to f16 as in the products, which brings dQ / dK closer to f64 — T441). Mathematically
//!   equal to today's dot = Σ_j P·dP, other bits.
//! - [`back`] = `attn_back_kv_fa` then the dQ pass: per key tile kt, over the row tiles qt ≥ kt: S again,
//!   P = ex2(x·log2e − lse), dV += Pᵀ·dO, dP = dO·Vᵀ, dS = (P·(dP − D))·scale (today's tail expression), dK += dSᵀ·Q,
//!   dS written once in f16; then per row tile rt: dQ = Σ_{kt ≤ rt} dS·K from the f16 dS.
//!
//! Not the same bits as today (Adrian accepted that: the comparison is against the f64 attention / PyTorch within
//! the oracle's tolerances). `MUFU.EX2` / `MUFU.LG2` / `MUFU.RCP` are modelled correctly rounded. **SIMULARE /
//! PROCESOR only:** nothing here is evidence of what the RTX 3070 Ti does.

use alloc::vec::Vec;

use crate::layer::{AttnShape, ex2_ftz, mul_ftz};
use crate::math::{add_f32_ftz, fma_f32_ftz, ftz};
use crate::mm_tc::F16_MAX;
use crate::mma::{self, GA104_OS335, f16_to_f32, f32_to_f16};

/// The tile edge (rows of a row tile, keys of a key tile, the head width).
pub const TILE: usize = 64;
const STEP: usize = 16;
/// log2(e) as the programs encode it (`0x3fb8aa3b`).
const LOG2E: u32 = 0x3fb8_aa3b;
/// The programs' "minus infinity" (−f32::MAX).
const NEG: f32 = -f32::MAX;

/// Planted mistakes, to show the comparisons are not blind ([`FlashVariant::PROGRAM`] is the plan).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlashVariant {
    /// MISTAKE: O (and l) not rescaled when the running maximum grows.
    pub no_rescale: bool,
    /// MISTAKE: the backward pass forgets the causal mask on the diagonal tile.
    pub no_diag_mask_back: bool,
}

impl FlashVariant {
    /// The planned programs.
    pub const PROGRAM: FlashVariant = FlashVariant {
        no_rescale: false,
        no_diag_mask_back: false,
    };
}

/// What the forward pass leaves: `att` [B·T, C] and `lse` [B, H, T] (base 2).
#[derive(Clone, Debug, PartialEq)]
pub struct FlashFwd {
    pub att: Vec<f32>,
    pub lse: Vec<f32>,
}

/// What the backward pass leaves: `dqkv` [B·T, 3C] (dQ, dK, dV columns of every head) and the f16 bits of dS
/// [B, H, T, T] (0 above the diagonal; what `attn_back_kv_fa` writes and the dQ pass reads).
#[derive(Clone, Debug, PartialEq)]
pub struct FlashBack {
    pub dqkv: Vec<f32>,
    pub ds16: Vec<u16>,
}

fn h16(x: f32) -> Option<u16> {
    (x.is_finite() && x.abs() <= F16_MAX).then(|| f32_to_f16(x))
}

fn log2e() -> f32 {
    f32::from_bits(LOG2E)
}

/// log2(x) for a finite x > 0, correctly rounded to f32 up to the last bit (f64: exponent + 2·atanh series).
pub fn lg2(x: f32) -> f32 {
    let x = x as f64;
    let bits = x.to_bits();
    let e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (1023u64 << 52));
    let z = (m - 1.0) / (m + 1.0);
    let z2 = z * z;
    let (mut term, mut sum) = (z, 0.0f64);
    let mut k = 1.0f64;
    while k < 80.0 {
        sum += term / k;
        term *= z2;
        k += 2.0;
    }
    (e as f64 + 2.0 * sum / core::f64::consts::LN_2) as f32
}

fn check(s: &AttnShape, qkv: &[f32]) -> Option<(usize, usize)> {
    let (nq, _, _) = s.sizes()?;
    (s.d() == TILE && s.t.is_multiple_of(TILE) && qkv.len() == nq).then_some((s.t, s.c))
}

/// The f16 bits of a 64 × 64 tile of a row-major matrix with leading dimension `ld`.
fn tile16(m: &[f32], ld: usize, row0: usize, col0: usize) -> Option<Vec<u16>> {
    let mut out = alloc::vec![0u16; TILE * TILE];
    for r in 0..TILE {
        for e in 0..TILE {
            out[r * TILE + e] = h16(m[(row0 + r) * ld + col0 + e])?;
        }
    }
    Some(out)
}

/// acc (64 × 64, f32) += A·B with A(r, k), B(k, c) given as f16 bits, K = `klen` (a multiple of 16), in the programs'
/// 16 × 16 × 16 steps (k ascending).
fn prod_into(
    acc: &mut [f32],
    a: &dyn Fn(usize, usize) -> u16,
    b: &dyn Fn(usize, usize) -> u16,
    klen: usize,
) -> Option<()> {
    let mut ha = [0u16; STEP * STEP];
    let mut hb = [0u16; STEP * STEP];
    for r0 in (0..TILE).step_by(STEP) {
        for c0 in (0..TILE).step_by(STEP) {
            let mut c = [0.0f32; STEP * STEP];
            for i in 0..STEP {
                c[i * STEP..(i + 1) * STEP]
                    .copy_from_slice(&acc[(r0 + i) * TILE + c0..(r0 + i) * TILE + c0 + STEP]);
            }
            for k0 in (0..klen).step_by(STEP) {
                for i in 0..STEP {
                    for q in 0..STEP {
                        ha[i * STEP + q] = a(r0 + i, k0 + q);
                        hb[q * STEP + i] = b(k0 + q, c0 + i);
                    }
                }
                c = mma::mma16_hw(&ha, &hb, &c, GA104_OS335)?;
            }
            for i in 0..STEP {
                acc[(r0 + i) * TILE + c0..(r0 + i) * TILE + c0 + STEP]
                    .copy_from_slice(&c[i * STEP..(i + 1) * STEP]);
            }
        }
    }
    Some(())
}

/// The forward pass ([`FlashFwd`]). `None` for a shape the programs do not take (d ≠ 64, T not a multiple of 64, a
/// wrong `qkv` length) or a Q / K / V value that is not a finite binary16.
pub fn fwd(s: &AttnShape, qkv: &[f32], scale: f32) -> Option<FlashFwd> {
    fwd_with(s, qkv, scale, FlashVariant::PROGRAM)
}

/// [`fwd`] with a chosen variant.
pub fn fwd_with(s: &AttnShape, qkv: &[f32], scale: f32, v: FlashVariant) -> Option<FlashFwd> {
    let (t, c) = check(s, qkv)?;
    let nt = t / TILE;
    let mut att = alloc::vec![0.0f32; s.batch * t * c];
    let mut lse = alloc::vec![0.0f32; s.batch * s.heads * t];
    for b in 0..s.batch {
        for h in 0..s.heads {
            for rt in 0..nt {
                let tile = fwd_tile_with(s, qkv, scale, (b, h, rt), v)?;
                for r in 0..TILE {
                    let row = (b * t + rt * TILE + r) * c + h * TILE;
                    att[row..row + TILE].copy_from_slice(&tile.att[r * TILE..(r + 1) * TILE]);
                    lse[(b * s.heads + h) * t + rt * TILE + r] = tile.lse[r];
                }
            }
        }
    }
    Some(FlashFwd { att, lse })
}

/// What one row tile of one head gives (`attn_fwd_fa`, one block's row tile): `att` 64 rows × the head's 64 columns,
/// `lse` its 64 rows.
#[derive(Clone, Debug, PartialEq)]
pub struct FlashFwdTile {
    pub att: Vec<f32>,
    pub lse: Vec<f32>,
}

/// One row tile `(b, h, rt)` of [`fwd`] — exactly what `tools/nak/attn_fwd_fa.comp` computes for it (session 430,
/// step F-b): per key tile kt ≤ rt, S = Q·Kᵀ; per row the tile maximum, mn = max(m, tile max),
/// corr = ex2((m − mn)·log2e); the row sum kept as **4 quarter sums** (quarter q = the columns 4q + 16m + i, the
/// program's thread q of the row), each l_q = l_q·corr then + p for its columns in ascending order (p = 0 where
/// masked); P rounded to f16; O·corr element by element, then O += P·V **skipping the 16-steps of zeros past the
/// diagonal** (on the diagonal tile the rows r0 … r0 + 15 take only the steps k0 < r0 + 16, as the program's warps).
/// At the end L = ((0 + l_0) + l_1) + l_2) + l_3, att = O·(1/L), lse = m·log2e + log2(L). The gpu-sim stand-in of
/// `attn_fwd_fa` calls this. `None` for a bad shape / index or a value that is not a finite binary16.
pub fn fwd_tile(
    s: &AttnShape,
    qkv: &[f32],
    scale: f32,
    (b, h, rt): (usize, usize, usize),
) -> Option<FlashFwdTile> {
    fwd_tile_with(s, qkv, scale, (b, h, rt), FlashVariant::PROGRAM)
}

/// [`fwd_tile`] with a chosen variant.
pub fn fwd_tile_with(
    s: &AttnShape,
    qkv: &[f32],
    scale: f32,
    (b, h, rt): (usize, usize, usize),
    v: FlashVariant,
) -> Option<FlashFwdTile> {
    let (t, c) = check(s, qkv)?;
    if b >= s.batch || h >= s.heads || rt >= t / TILE {
        return None;
    }
    let ld = 3 * c;
    let r0 = b * t + rt * TILE;
    let q16 = tile16(qkv, ld, r0, h * TILE)?;
    let mut m = [NEG; TILE];
    let mut l = [[0.0f32; 4]; TILE];
    let mut o = alloc::vec![0.0f32; TILE * TILE];
    for kt in 0..=rt {
        let k0 = b * t + kt * TILE;
        let k16 = tile16(qkv, ld, k0, c + h * TILE)?;
        let v16 = tile16(qkv, ld, k0, 2 * c + h * TILE)?;
        let mut st = alloc::vec![0.0f32; TILE * TILE];
        prod_into(
            &mut st,
            &|r, k| q16[r * TILE + k],
            &|k, j| k16[j * TILE + k],
            TILE,
        )?;
        let mut p16 = alloc::vec![0u16; TILE * TILE];
        for r in 0..TILE {
            let lim = if kt == rt { r } else { TILE - 1 };
            let mut xs = [NEG; TILE];
            let mut tmax = NEG;
            for (j, x) in xs.iter_mut().enumerate().take(lim + 1) {
                *x = mul_ftz(st[r * TILE + j], scale);
                tmax = ftz(tmax).max(ftz(*x));
            }
            let mn = ftz(m[r]).max(tmax);
            let corr = if v.no_rescale {
                1.0
            } else {
                ex2_ftz(mul_ftz(add_f32_ftz(m[r], -mn), log2e()))
            };
            for lq in l[r].iter_mut() {
                *lq = mul_ftz(*lq, corr);
            }
            for (j, &x) in xs.iter().enumerate() {
                let p = if j <= lim {
                    ex2_ftz(mul_ftz(add_f32_ftz(x, -mn), log2e()))
                } else {
                    0.0
                };
                let q = (j >> 2) & 3;
                l[r][q] = add_f32_ftz(l[r][q], p);
                p16[r * TILE + j] = f32_to_f16(p);
            }
            for e in 0..TILE {
                o[r * TILE + e] = mul_ftz(o[r * TILE + e], corr);
            }
            m[r] = mn;
        }
        let diag = kt == rt;
        prod_into_rows(
            &mut o,
            &|r, j| p16[r * TILE + j],
            &|j, e| v16[j * TILE + e],
            &|rb| if diag { rb + STEP } else { TILE },
        )?;
    }
    let mut att = alloc::vec![0.0f32; TILE * TILE];
    let mut lse = alloc::vec![0.0f32; TILE];
    for r in 0..TILE {
        let big_l = l[r].iter().fold(0.0f32, |acc, &x| add_f32_ftz(acc, x));
        let inv = ftz(1.0 / big_l);
        for e in 0..TILE {
            att[r * TILE + e] = mul_ftz(o[r * TILE + e], inv);
        }
        lse[r] = add_f32_ftz(mul_ftz(m[r], log2e()), lg2(big_l));
    }
    Some(FlashFwdTile { att, lse })
}

/// [`prod_into`] with K per 16-row block: the rows r0 … r0 + 15 take the 16-steps k0 < `klen(r0)` (the program's
/// diagonal-tile skip of P·V: steps holding only zeros are not issued).
fn prod_into_rows(
    acc: &mut [f32],
    a: &dyn Fn(usize, usize) -> u16,
    b: &dyn Fn(usize, usize) -> u16,
    klen: &dyn Fn(usize) -> usize,
) -> Option<()> {
    let mut ha = [0u16; STEP * STEP];
    let mut hb = [0u16; STEP * STEP];
    for r0 in (0..TILE).step_by(STEP) {
        for c0 in (0..TILE).step_by(STEP) {
            let mut c = [0.0f32; STEP * STEP];
            for i in 0..STEP {
                c[i * STEP..(i + 1) * STEP]
                    .copy_from_slice(&acc[(r0 + i) * TILE + c0..(r0 + i) * TILE + c0 + STEP]);
            }
            for k0 in (0..klen(r0).min(TILE)).step_by(STEP) {
                for i in 0..STEP {
                    for q in 0..STEP {
                        ha[i * STEP + q] = a(r0 + i, k0 + q);
                        hb[q * STEP + i] = b(k0 + q, c0 + i);
                    }
                }
                c = mma::mma16_hw(&ha, &hb, &c, GA104_OS335)?;
            }
            for i in 0..STEP {
                acc[(r0 + i) * TILE + c0..(r0 + i) * TILE + c0 + STEP]
                    .copy_from_slice(&c[i * STEP..(i + 1) * STEP]);
            }
        }
    }
    Some(())
}

/// D [B, H, T] = Σ_e f16(dO)·O over the head's 64 columns (`fmul` then an `ffma` chain, e ascending; dO rounded to binary16 as the
/// products see it, O = att in f32). `None` for a bad shape or lengths.
pub fn dsum(s: &AttnShape, dout: &[f32], att: &[f32]) -> Option<Vec<f32>> {
    let (_, no, _) = s.sizes()?;
    if s.d() != TILE || dout.len() != no || att.len() != no {
        return None;
    }
    let (t, c) = (s.t, s.c);
    let mut d = alloc::vec![0.0f32; s.batch * s.heads * t];
    for b in 0..s.batch {
        for h in 0..s.heads {
            for i in 0..t {
                let row = (b * t + i) * c + h * TILE;
                let h16v = |e: usize| f16_to_f32(f32_to_f16(dout[row + e]));
                // the first link is a multiply (`attn_dsum`'s listing: NAK turns fma(a, b, 0) into fmul.ftz; they
                // differ only in the sign of an exact zero), then the fma chain
                let mut acc = mul_ftz(h16v(0), att[row]);
                for e in 1..TILE {
                    acc = fma_f32_ftz(h16v(e), att[row + e], acc);
                }
                d[(b * s.heads + h) * t + i] = acc;
            }
        }
    }
    Some(d)
}

/// The backward pass ([`FlashBack`]): `attn_back_kv_fa` (dK, dV, dS in f16) then the dQ pass. `None` for a bad shape
/// or lengths, or a value the programs would read that is not a finite binary16 (Q, K, V, dO, dS).
pub fn back(
    s: &AttnShape,
    qkv: &[f32],
    dout: &[f32],
    lse: &[f32],
    d: &[f32],
    scale: f32,
) -> Option<FlashBack> {
    back_with(s, qkv, dout, lse, d, scale, FlashVariant::PROGRAM)
}

/// [`back`] with a chosen variant.
#[allow(clippy::too_many_arguments)]
pub fn back_with(
    s: &AttnShape,
    qkv: &[f32],
    dout: &[f32],
    lse: &[f32],
    d: &[f32],
    scale: f32,
    v: FlashVariant,
) -> Option<FlashBack> {
    let (t, c) = check(s, qkv)?;
    let (_, no, np) = s.sizes()?;
    let nrow = s.batch * s.heads * t;
    if dout.len() != no || lse.len() != nrow || d.len() != nrow {
        return None;
    }
    let ld = 3 * c;
    let nt = t / TILE;
    let mut dqkv = alloc::vec![0.0f32; qkv.len()];
    let mut ds16 = alloc::vec![0u16; np];
    for b in 0..s.batch {
        for h in 0..s.heads {
            let bh = b * s.heads + h;
            // ---- attn_back_kv_fa: one block per key tile
            for kt in 0..nt {
                let tile = back_kv_tile_with(s, qkv, dout, lse, d, scale, (b, h, kt), v)?;
                let k0 = b * t + kt * TILE;
                for j in 0..TILE {
                    for e in 0..TILE {
                        dqkv[(k0 + j) * ld + c + h * TILE + e] = tile.dk[j * TILE + e];
                        dqkv[(k0 + j) * ld + 2 * c + h * TILE + e] = tile.dv[j * TILE + e];
                    }
                }
                for (n, dsh) in tile.ds16.iter().enumerate() {
                    let qt = kt + n;
                    for i in 0..TILE {
                        let row = bh * t + qt * TILE + i;
                        ds16[row * t + kt * TILE..row * t + kt * TILE + TILE]
                            .copy_from_slice(&dsh[i * TILE..(i + 1) * TILE]);
                    }
                }
            }
            // ---- the dQ pass: one block per row tile, dQ = Σ_{kt ≤ rt} dS·K
            for rt in 0..nt {
                let r0 = b * t + rt * TILE;
                let mut dq = alloc::vec![0.0f32; TILE * TILE];
                for kt in 0..=rt {
                    let k16 = tile16(qkv, ld, b * t + kt * TILE, c + h * TILE)?;
                    let base = (bh * t + rt * TILE) * t + kt * TILE;
                    let dsr = &ds16;
                    prod_into(
                        &mut dq,
                        &|i, j| dsr[base + i * t + j],
                        &|j, e| k16[j * TILE + e],
                        TILE,
                    )?;
                }
                for i in 0..TILE {
                    for e in 0..TILE {
                        dqkv[(r0 + i) * ld + h * TILE + e] = dq[i * TILE + e];
                    }
                }
            }
        }
    }
    Some(FlashBack { dqkv, ds16 })
}

/// What one key tile of one head gives (`attn_back_kv_fa`, one block's key tile): dK and dV, 64 keys × the head's 64
/// columns, and the f16 bits of dS for every row tile qt = kt, kt + 1, … (64 × 64 each, row i, key j; 0 above the
/// diagonal on the diagonal tile).
#[derive(Clone, Debug, PartialEq)]
pub struct FlashBackKvTile {
    pub dk: Vec<f32>,
    pub dv: Vec<f32>,
    pub ds16: Vec<Vec<u16>>,
}

/// One key tile `(b, h, kt)` of [`back`]'s first part — what `tools/nak/attn_back_kv_fa.comp` computes for it (step
/// F-c): per row tile qt = kt … nt − 1 in order: S = Q·Kᵀ and dP = dO·Vᵀ (fresh sums), then per element (j ≤ i on the
/// diagonal tile, 0 elsewhere above it) x = S·scale, P = ex2(x·log2e − lse), dS = (P·(dP − D))·scale, P and dS rounded
/// to f16; dV += Pᵀ·dO and dK += dSᵀ·Q (all four 16-steps of the row tile, zeros included, as the program). The gpu-sim
/// stand-in of `attn_back_kv_fa` calls this. `None` for a bad shape / index / length or a value the program would read
/// that is not a finite binary16 (Q, K, V, dO, dS).
#[allow(clippy::too_many_arguments)]
pub fn back_kv_tile(
    s: &AttnShape,
    qkv: &[f32],
    dout: &[f32],
    lse: &[f32],
    d: &[f32],
    scale: f32,
    at: (usize, usize, usize),
) -> Option<FlashBackKvTile> {
    back_kv_tile_with(s, qkv, dout, lse, d, scale, at, FlashVariant::PROGRAM)
}

/// [`back_kv_tile`] with a chosen variant.
#[allow(clippy::too_many_arguments)]
pub fn back_kv_tile_with(
    s: &AttnShape,
    qkv: &[f32],
    dout: &[f32],
    lse: &[f32],
    d: &[f32],
    scale: f32,
    (b, h, kt): (usize, usize, usize),
    v: FlashVariant,
) -> Option<FlashBackKvTile> {
    let (t, c) = check(s, qkv)?;
    let (_, no, _) = s.sizes()?;
    let nrow = s.batch * s.heads * t;
    let nt = t / TILE;
    if dout.len() != no || lse.len() != nrow || d.len() != nrow {
        return None;
    }
    if b >= s.batch || h >= s.heads || kt >= nt {
        return None;
    }
    let ld = 3 * c;
    let bh = b * s.heads + h;
    let k0 = b * t + kt * TILE;
    let k16 = tile16(qkv, ld, k0, c + h * TILE)?;
    let v16 = tile16(qkv, ld, k0, 2 * c + h * TILE)?;
    let mut dk = alloc::vec![0.0f32; TILE * TILE];
    let mut dv = alloc::vec![0.0f32; TILE * TILE];
    let mut tiles = Vec::with_capacity(nt - kt);
    for qt in kt..nt {
        let q0 = b * t + qt * TILE;
        let q16 = tile16(qkv, ld, q0, h * TILE)?;
        let do16 = tile16(dout, c, q0, h * TILE)?;
        let mut st = alloc::vec![0.0f32; TILE * TILE];
        prod_into(
            &mut st,
            &|i, k| q16[i * TILE + k],
            &|k, j| k16[j * TILE + k],
            TILE,
        )?;
        let mut dp = alloc::vec![0.0f32; TILE * TILE];
        prod_into(
            &mut dp,
            &|i, e| do16[i * TILE + e],
            &|e, j| v16[j * TILE + e],
            TILE,
        )?;
        let mut p16 = alloc::vec![0u16; TILE * TILE];
        let mut dsh = alloc::vec![0u16; TILE * TILE];
        for i in 0..TILE {
            let row = bh * t + qt * TILE + i;
            let lim = if qt == kt && !v.no_diag_mask_back {
                i
            } else {
                TILE - 1
            };
            for j in 0..=lim {
                let x = mul_ftz(st[i * TILE + j], scale);
                let p = ex2_ftz(add_f32_ftz(mul_ftz(x, log2e()), -lse[row]));
                let dsv = mul_ftz(mul_ftz(p, add_f32_ftz(dp[i * TILE + j], -d[row])), scale);
                p16[i * TILE + j] = f32_to_f16(p);
                dsh[i * TILE + j] = h16(dsv)?;
            }
        }
        // dV += Pᵀ·dO, dK += dSᵀ·Q (rows = keys, K = the 64 rows of the row tile)
        prod_into(
            &mut dv,
            &|j, i| p16[i * TILE + j],
            &|i, e| do16[i * TILE + e],
            TILE,
        )?;
        prod_into(
            &mut dk,
            &|j, i| dsh[i * TILE + j],
            &|i, e| q16[i * TILE + e],
            TILE,
        )?;
        tiles.push(dsh);
    }
    Some(FlashBackKvTile {
        dk,
        dv,
        ds16: tiles,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lg2_is_exact_on_powers_and_close_elsewhere() {
        for e in -20..20 {
            let x = f32::from_bits(((e + 127) as u32) << 23);
            assert_eq!(lg2(x), e as f32);
        }
        for &x in &[1.5f32, 3.0, 10.0, 0.3, 123.456] {
            let want = (x as f64).log2();
            let got = lg2(x) as f64;
            assert!((got - want).abs() <= want.abs() * 1.2e-7 + 1e-12, "{x}");
        }
    }

    #[test]
    fn refuses_bad_shapes() {
        let s = AttnShape {
            batch: 1,
            t: 96,
            c: 128,
            heads: 2,
        };
        let qkv = alloc::vec![0.0f32; 96 * 3 * 128];
        assert!(fwd(&s, &qkv, 0.125).is_none());
        let s = AttnShape {
            batch: 1,
            t: 64,
            c: 96,
            heads: 3,
        };
        let qkv = alloc::vec![0.0f32; 64 * 3 * 96];
        assert!(fwd(&s, &qkv, 0.125).is_none());
    }
}
