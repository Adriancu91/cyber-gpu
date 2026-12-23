//! C-169 leg I, "8 bits in the step" (S1a, SIMULARE only): the oracle of the
//! int8 training step's Linear products, written from the specification of
//! Kronos A (`cyberspace/module/model_q8.py`, read as a specification) in its
//! F32 mode, plus the model of what the GPU programs will compute.
//!
//! For `C = A · B` summed over K, each operand is rounded to 8 bits with one
//! scale per row of the dimension that is **not** summed:
//! `s = max|row| / 127` (f32 division), `q = round_half_even(x / s)` (f32
//! division, then to an integer, ties to even), clamped to [−127, 127]; a row
//! of zeros gets `s = 1` and `q = 0`. The integer product is exact (what
//! `mm_s8_v9n_nt` computes, bit for bit on the board since os-531); the scale
//! goes back as `y = (f32(p) · s_A) · s_B`, then `+ bias`.
//!
//! The GPU product reads both operands with K along the row (`mm_tc::TB`), so
//! whoever rounds writes the int8 copy already laid out for it
//! (`docs/C-169_PAS_8BITI_PLAN.md` §2):
//! - forward `Y = X·Wᵀ`: [`quantize_rows`] on X and on W;
//! - `dX = dY·W`: [`quantize_rows`] on dY, [`quantize_cols_t`] on W;
//! - `dW = dYᵀ·X`: [`quantize_cols_t`] on dY and on X (T, the tokens, is summed).
//!
//! The `*_gpu_order` functions model the planned GPU programs: the division is
//! an approximate reciprocal (`MUFU.RCP`, modelled as the correctly rounded
//! reciprocal moved by a chosen number of ulps) corrected with three FMAs, and
//! every operation flushes subnormals (NAK's default on SM86). They are a
//! model, never evidence of what the RTX 3070 Ti does.
//!
//! Nothing here runs on a GPU.

use alloc::vec;
use alloc::vec::Vec;

use gpu_core::error::{GpuError, GpuResult};

use crate::math::{fma_f32_ftz, ftz};
use crate::mm_tc::TB;
use crate::mma_s8::{ProductS8, mm_s8_wrap};

/// The largest magnitude of a rounded value.
pub const LIMIT: f32 = 127.0;
/// The longest summed dimension allowed: `K · 127² < 2³¹` keeps every sum in i32.
pub const MAX_K: usize = (i32::MAX as usize) / (127 * 127);

fn bad(why: &'static str) -> GpuError {
    GpuError::InvalidArgument(why)
}

/// An operand rounded to 8 bits: `q` laid out as the product reads it, one scale per row of `q`.
#[derive(Clone, Debug, PartialEq)]
pub struct Quant {
    /// The numbers, `s.len()` rows of `q.len() / s.len()`.
    pub q: Vec<i8>,
    /// One scale per row of `q`.
    pub s: Vec<f32>,
}

/// Round half to even for |v| < 2²²: adding and removing 1.5·2²³ leaves an
/// integer, and IEEE addition rounds ties to even.
fn round_even(v: f32) -> f32 {
    const MAGIC: f32 = 12_582_912.0; // 1.5 · 2²³
    (v + MAGIC) - MAGIC
}

/// `round_half_even(v)` clamped to ±127, as an integer (what `q8_round` in `tools/nak/q8_div.glsl` does).
pub fn round_q(v: f32) -> i8 {
    let r = round_even(v);
    r.clamp(-LIMIT, LIMIT) as i8
}

fn check(x: &[f32], rows: usize, cols: usize) -> GpuResult<()> {
    if rows == 0 || cols == 0 || rows.checked_mul(cols) != Some(x.len()) {
        return Err(bad("q8: marimi nepotrivite"));
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(bad("q8: valoare infinita sau NaN"));
    }
    Ok(())
}

fn scale_of(m: f32) -> f32 {
    let s = m / LIMIT;
    if s > 0.0 { s } else { 1.0 }
}

/// `x` [rows, cols] → `q` [rows, cols], one scale per row (the oracle, Kronos A in F32).
pub fn quantize_rows(x: &[f32], rows: usize, cols: usize) -> GpuResult<Quant> {
    check(x, rows, cols)?;
    let mut q = vec![0i8; rows * cols];
    let mut s = vec![0f32; rows];
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        let sr = scale_of(row.iter().fold(0f32, |m, v| m.max(v.abs())));
        for (o, v) in q[r * cols..(r + 1) * cols].iter_mut().zip(row) {
            *o = round_q(v / sr);
        }
        s[r] = sr;
    }
    Ok(Quant { q, s })
}

/// `x` [rows, cols] → `q` [cols, rows] (transposed), one scale per column of `x`
/// (the oracle, Kronos A in F32). The rows of `x` are what the product sums.
pub fn quantize_cols_t(x: &[f32], rows: usize, cols: usize) -> GpuResult<Quant> {
    check(x, rows, cols)?;
    let mut s = vec![0f32; cols];
    for (c, sc) in s.iter_mut().enumerate() {
        *sc = scale_of((0..rows).fold(0f32, |m, r| m.max(x[r * cols + c].abs())));
    }
    let mut q = vec![0i8; rows * cols];
    for c in 0..cols {
        for r in 0..rows {
            q[c * rows + r] = round_q(x[r * cols + c] / s[c]);
        }
    }
    Ok(Quant { q, s })
}

/// The correctly rounded reciprocal moved by `ulps` (the model of `MUFU.RCP`,
/// whose published maximum error is 1 ulp; the exact bits are NECUNOSCUT).
pub fn rcp_model(b: f32, ulps: i32) -> f32 {
    let r = ftz(1.0 / ftz(b));
    if r == 0.0 || !r.is_finite() {
        return r;
    }
    ftz(f32::from_bits(
        (r.to_bits() as i32).wrapping_add(ulps) as u32
    ))
}

fn mul_ftz(a: f32, b: f32) -> f32 {
    ftz(ftz(a) * ftz(b))
}

/// `2^k` for −126 ≤ k ≤ 127 (built from the exponent bits, as the program does).
fn pow2(k: i32) -> f32 {
    f32::from_bits(((k + 127) as u32) << 23)
}

/// The unbiased exponent of a normal f32.
fn exponent(v: f32) -> i32 {
    ((v.to_bits() >> 23) & 0xff) as i32 - 127
}

/// The division core on normalised operands: `r = rcp(b)`, one Newton step
/// `r = fma(fma(−b, r, 1), r, r)`, `q0 = a·r`, then `corrections` times the
/// remainder `e = fma(−b, q, a)` and `q = fma(e, r, q)` (Markstein's correction).
fn div_core(a: f32, b: f32, ulps: i32, corrections: u32) -> f32 {
    let r0 = rcp_model(b, ulps);
    let r = fma_f32_ftz(fma_f32_ftz(-b, r0, 1.0), r0, r0);
    let mut q = mul_ftz(a, r);
    for _ in 0..corrections {
        let e = fma_f32_ftz(-b, q, a);
        q = fma_f32_ftz(e, r, q);
    }
    q
}

fn div_with(a: f32, b: f32, ulps: i32, corrections: u32) -> f32 {
    let (a, b) = (ftz(a), ftz(b));
    if a == 0.0 || b == 0.0 || !a.is_finite() || !b.is_finite() {
        return ftz(a / b); // outside our domain (refused before); only for completeness
    }
    // Both operands brought to [1, 2) by exact powers of two, so that the
    // remainder never becomes subnormal (FTZ would flush it: the first version,
    // without this step, was one ulp off for |a| below ~2e-31, found by the test).
    let (ea, eb) = (exponent(a), exponent(b));
    let q = div_core(a * pow2(-ea), b * pow2(-eb), ulps, corrections);
    let d = ea - eb;
    let h = d / 2;
    ftz(q * pow2(h) * pow2(d - h))
}

/// The planned GPU division `a / b` (correctly rounded on our domain, see the
/// tests): both operands normalised to [1, 2) by exact powers of two, the
/// [`div_core`] with one correction, the exponent put back, every operation
/// flushing subnormals.
pub fn div_gpu(a: f32, b: f32, ulps: i32) -> f32 {
    div_with(a, b, ulps, CORRECTIONS)
}

/// How many remainder corrections the program does (§3 of the plan wrote one).
pub const CORRECTIONS: u32 = 1;

/// The scale `max / 127` as the planned programs compute it (1 for a zero maximum).
pub fn scale_gpu_order(m: f32, ulps: i32) -> f32 {
    let s = div_gpu(m, LIMIT, ulps);
    if s > 0.0 { s } else { 1.0 }
}

/// [`quantize_rows`] as the planned `q8_rows` program computes it (`ulps` = the error of `MUFU.RCP`).
pub fn quantize_rows_gpu_order(x: &[f32], rows: usize, cols: usize, ulps: i32) -> GpuResult<Quant> {
    check(x, rows, cols)?;
    let mut q = vec![0i8; rows * cols];
    let mut s = vec![0f32; rows];
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        let sr = scale_gpu_order(row.iter().fold(0f32, |m, v| m.max(ftz(*v).abs())), ulps);
        for (o, v) in q[r * cols..(r + 1) * cols].iter_mut().zip(row) {
            *o = round_q(div_gpu(*v, sr, ulps));
        }
        s[r] = sr;
    }
    Ok(Quant { q, s })
}

/// [`quantize_cols_t`] as the planned `q8_colmax` + `q8_cols_t` programs compute it.
pub fn quantize_cols_t_gpu_order(
    x: &[f32],
    rows: usize,
    cols: usize,
    ulps: i32,
) -> GpuResult<Quant> {
    check(x, rows, cols)?;
    let mut s = vec![0f32; cols];
    for (c, sc) in s.iter_mut().enumerate() {
        *sc = scale_gpu_order(
            (0..rows).fold(0f32, |m, r| m.max(ftz(x[r * cols + c]).abs())),
            ulps,
        );
    }
    let mut q = vec![0i8; rows * cols];
    for c in 0..cols {
        for r in 0..rows {
            q[c * rows + r] = round_q(div_gpu(x[r * cols + c], s[c], ulps));
        }
    }
    Ok(Quant { q, s })
}

// e25-revizie-motor K3 (docs/C-210_K2_K5_K3.md): what today's programs do with values that are not numbers. The
// functions above refuse them (the oracle's domain); the board does not check. MODEL, DEDUS from the public PTX
// documentation of min / max (a NaN operand gives the other operand) and from the bit operations of q8_div.glsl,
// NEMASURAT on the board.

/// `q8_div` of `tools/nak/q8_div.glsl` for EVERY input (NaN and ±infinity included): the same bit operations, no
/// shortcut. On finite inputs it is [`div_gpu`]; a non-finite `a` takes exponent 128, `q8_pow2(-128)` is −infinity
/// (the bits `0xff80_0000`), and the remainder becomes `inf − inf` = NaN, so the quotient is NaN.
pub fn div_board(a: f32, b: f32, ulps: i32) -> f32 {
    let (a, b) = (ftz(a), ftz(b));
    if a == 0.0 {
        return 0.0;
    }
    if a.is_finite() && b.is_finite() && b != 0.0 {
        return div_gpu(a, b, ulps);
    }
    let (ea, eb) = (exponent(a), exponent(b));
    let q = div_core(a * pow2(-ea), b * pow2(-eb), ulps, CORRECTIONS);
    let d = ea - eb;
    let h = d / 2;
    ftz(q * pow2(h) * pow2(d - h))
}

/// `q8_round` as the board computes it: `clamp` = `min(max(v, −127), 127)`, and `FMNMX` with a NaN operand gives the
/// other one, so a NaN comes out −127 (MODEL, DEDUS). Finite values: [`round_q`].
pub fn round_board(v: f32) -> i8 {
    if v.is_nan() {
        -(LIMIT as i8)
    } else {
        round_q(v)
    }
}

/// `q8_scale` as the board computes it: `s > 0 ? s : 1` is false for NaN too, so a NaN scale becomes 1.
pub fn scale_board(m: f32, ulps: i32) -> f32 {
    let s = div_board(m, LIMIT, ulps);
    if s > 0.0 { s } else { 1.0 }
}

/// How many values of `x` are not finite numbers (the counter K3 proposes, here on the host).
pub fn count_nonfinite(x: &[f32]) -> usize {
    x.iter().filter(|v| !v.is_finite()).count()
}

fn check_shape(x: &[f32], rows: usize, cols: usize) -> GpuResult<()> {
    if rows == 0 || cols == 0 || rows.checked_mul(cols) != Some(x.len()) {
        return Err(bad("q8: marimi nepotrivite"));
    }
    Ok(())
}

/// [`quantize_rows_gpu_order`] for any input, as the board does it (MODEL): no finiteness check, the maximum ignores
/// NaN (`f32::max` and `FMNMX` alike), then [`scale_board`] and [`round_board`] of [`div_board`].
pub fn quantize_rows_board(x: &[f32], rows: usize, cols: usize, ulps: i32) -> GpuResult<Quant> {
    check_shape(x, rows, cols)?;
    let mut q = vec![0i8; rows * cols];
    let mut s = vec![0f32; rows];
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        let sr = scale_board(row.iter().fold(0f32, |m, v| m.max(ftz(*v).abs())), ulps);
        for (o, v) in q[r * cols..(r + 1) * cols].iter_mut().zip(row) {
            *o = round_board(div_board(*v, sr, ulps));
        }
        s[r] = sr;
    }
    Ok(Quant { q, s })
}

/// [`quantize_cols_t_gpu_order`] for any input, as the board does it (MODEL; see [`quantize_rows_board`]).
pub fn quantize_cols_t_board(x: &[f32], rows: usize, cols: usize, ulps: i32) -> GpuResult<Quant> {
    check_shape(x, rows, cols)?;
    let mut s = vec![0f32; cols];
    for (c, sc) in s.iter_mut().enumerate() {
        *sc = scale_board(
            (0..rows).fold(0f32, |m, r| m.max(ftz(x[r * cols + c]).abs())),
            ulps,
        );
    }
    let mut q = vec![0i8; rows * cols];
    for c in 0..cols {
        for r in 0..rows {
            q[c * rows + r] = round_board(div_board(x[r * cols + c], s[c], ulps));
        }
    }
    Ok(Quant { q, s })
}

fn rescale_with(
    p: &[i32],
    m: usize,
    n: usize,
    sa: &[f32],
    sb: &[f32],
    bias: Option<&[f32]>,
    gpu: bool,
) -> GpuResult<Vec<f32>> {
    let mul: fn(f32, f32) -> f32 = if gpu { mul_ftz } else { |a, b| a * b };
    let add: fn(f32, f32) -> f32 = if gpu {
        |a, b| ftz(ftz(a) + ftz(b))
    } else {
        |a, b| a + b
    };
    if p.len() != m * n || sa.len() != m || sb.len() != n || bias.is_some_and(|b| b.len() != n) {
        return Err(bad("q8: marimi nepotrivite la scara"));
    }
    let mut y = vec![0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let v = mul(mul(p[r * n + c] as f32, sa[r]), sb[c]);
            y[r * n + c] = match bias {
                Some(b) => add(v, b[c]),
                None => v,
            };
        }
    }
    Ok(y)
}

/// The scale back: `y[r, c] = (f32(p) · sa[r]) · sb[c] (+ bias[c])` (the oracle).
pub fn rescale(
    p: &[i32],
    m: usize,
    n: usize,
    sa: &[f32],
    sb: &[f32],
    bias: Option<&[f32]>,
) -> GpuResult<Vec<f32>> {
    rescale_with(p, m, n, sa, sb, bias, false)
}

/// [`rescale`] as the planned `q8_rescale` program computes it (`precise`: two
/// `FMUL.FTZ` and one `FADD.FTZ`, no contraction into an FMA).
pub fn rescale_gpu_order(
    p: &[i32],
    m: usize,
    n: usize,
    sa: &[f32],
    sb: &[f32],
    bias: Option<&[f32]>,
) -> GpuResult<Vec<f32>> {
    rescale_with(p, m, n, sa, sb, bias, true)
}

/// The integer product as the GPU computes it: both operands with K along the
/// row (`a` [m, k], `b` [n, k], flags exactly `TB`, as `mm_s8_v9n_nt`).
pub fn product_tb(a: &Quant, b: &Quant, m: usize, n: usize, k: usize) -> GpuResult<Vec<i32>> {
    if k > MAX_K {
        return Err(bad("q8: K prea mare (suma ar iesi din i32)"));
    }
    if a.q.len() != m * k || a.s.len() != m || b.q.len() != n * k || b.s.len() != n {
        return Err(bad("q8: operanzi nepotriviti"));
    }
    let p = ProductS8 {
        a: &a.q,
        b: &b.q,
        bias: None,
        m,
        n,
        k,
        flags: TB,
    };
    mm_s8_wrap(&p).ok_or(bad("q8: produs invalid"))
}

/// Which way the operands are rounded: the oracle or the planned GPU programs (with the `MUFU.RCP` error in ulps).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    Oracle,
    Gpu(i32),
}

fn rows_in(o: Order, x: &[f32], r: usize, c: usize) -> GpuResult<Quant> {
    match o {
        Order::Oracle => quantize_rows(x, r, c),
        Order::Gpu(u) => quantize_rows_gpu_order(x, r, c, u),
    }
}

fn cols_t_in(o: Order, x: &[f32], r: usize, c: usize) -> GpuResult<Quant> {
    match o {
        Order::Oracle => quantize_cols_t(x, r, c),
        Order::Gpu(u) => quantize_cols_t_gpu_order(x, r, c, u),
    }
}

fn back(
    o: Order,
    p: &[i32],
    m: usize,
    n: usize,
    a: &Quant,
    b: &Quant,
    bias: Option<&[f32]>,
) -> GpuResult<Vec<f32>> {
    match o {
        Order::Oracle => rescale(p, m, n, &a.s, &b.s, bias),
        Order::Gpu(_) => rescale_gpu_order(p, m, n, &a.s, &b.s, bias),
    }
}

/// Forward (Kronos Q1): `y [t, n] = X [t, k] · W [n, k]ᵀ (+ bias)`.
pub fn linear_fwd(
    o: Order,
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    t: usize,
    k: usize,
    n: usize,
) -> GpuResult<Vec<f32>> {
    let xq = rows_in(o, x, t, k)?;
    let wq = rows_in(o, w, n, k)?;
    let p = product_tb(&xq, &wq, t, n, k)?;
    back(o, &p, t, n, &xq, &wq, bias)
}

/// Kronos Q2: `dX [t, k] = dY [t, n] · W [n, k]`; W rounded per column (per input) and transposed to [k, n].
pub fn linear_dx(
    o: Order,
    dy: &[f32],
    w: &[f32],
    t: usize,
    k: usize,
    n: usize,
) -> GpuResult<Vec<f32>> {
    let gq = rows_in(o, dy, t, n)?;
    let wq = cols_t_in(o, w, n, k)?;
    let p = product_tb(&gq, &wq, t, k, n)?;
    back(o, &p, t, k, &gq, &wq, None)
}

/// Kronos Q3: `dW [n, k] = dY [t, n]ᵀ · X [t, k]`; both rounded per column and transposed (the tokens are summed).
pub fn linear_dw(
    o: Order,
    dy: &[f32],
    x: &[f32],
    t: usize,
    k: usize,
    n: usize,
) -> GpuResult<Vec<f32>> {
    let gq = cols_t_in(o, dy, t, n)?;
    let xq = cols_t_in(o, x, t, k)?;
    let p = product_tb(&gq, &xq, n, k, t)?;
    back(o, &p, n, k, &gq, &xq, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        /// Uniform in [−1, 1).
        fn unit(&mut self) -> f32 {
            (self.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        }
        fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.unit() * scale).collect()
        }
    }

    // --- the specification written a second time, directly (std, independent of the module) ---
    fn spec_scale(m: f32) -> f32 {
        let s = m / 127.0;
        if s > 0.0 { s } else { 1.0 }
    }
    fn spec_q(v: f32) -> i8 {
        v.round_ties_even().clamp(-127.0, 127.0) as i8
    }
    fn spec_rows(x: &[f32], rows: usize, cols: usize) -> (Vec<i8>, Vec<f32>) {
        let mut q = Vec::new();
        let mut s = Vec::new();
        for r in 0..rows {
            let row = &x[r * cols..(r + 1) * cols];
            let sr = spec_scale(row.iter().map(|v| v.abs()).fold(0.0, f32::max));
            q.extend(row.iter().map(|v| spec_q(v / sr)));
            s.push(sr);
        }
        (q, s)
    }
    /// Per column, NOT transposed: q[r][c].
    fn spec_cols(x: &[f32], rows: usize, cols: usize) -> (Vec<i8>, Vec<f32>) {
        let s: Vec<f32> = (0..cols)
            .map(|c| spec_scale((0..rows).map(|r| x[r * cols + c].abs()).fold(0.0, f32::max)))
            .collect();
        let q = (0..rows * cols)
            .map(|i| spec_q(x[i] / s[i % cols]))
            .collect();
        (q, s)
    }
    fn spec_back(p: i64, sa: f32, sb: f32) -> f32 {
        (i32::try_from(p).unwrap() as f32 * sa) * sb
    }
    fn spec_fwd(x: &[f32], w: &[f32], b: Option<&[f32]>, t: usize, k: usize, n: usize) -> Vec<f32> {
        let (qx, sx) = spec_rows(x, t, k);
        let (qw, sw) = spec_rows(w, n, k);
        let mut y = vec![0f32; t * n];
        for i in 0..t {
            for j in 0..n {
                let p: i64 = (0..k)
                    .map(|p| qx[i * k + p] as i64 * qw[j * k + p] as i64)
                    .sum();
                let v = spec_back(p, sx[i], sw[j]);
                y[i * n + j] = b.map_or(v, |b| v + b[j]);
            }
        }
        y
    }
    fn spec_dx(dy: &[f32], w: &[f32], t: usize, k: usize, n: usize) -> Vec<f32> {
        let (qg, sg) = spec_rows(dy, t, n);
        let (qw, sw) = spec_cols(w, n, k);
        let mut y = vec![0f32; t * k];
        for i in 0..t {
            for j in 0..k {
                let p: i64 = (0..n)
                    .map(|p| qg[i * n + p] as i64 * qw[p * k + j] as i64)
                    .sum();
                y[i * k + j] = spec_back(p, sg[i], sw[j]);
            }
        }
        y
    }
    fn spec_dw(dy: &[f32], x: &[f32], t: usize, k: usize, n: usize) -> Vec<f32> {
        let (qg, sg) = spec_cols(dy, t, n);
        let (qx, sx) = spec_cols(x, t, k);
        let mut y = vec![0f32; n * k];
        for i in 0..n {
            for j in 0..k {
                let p: i64 = (0..t)
                    .map(|p| qg[p * n + i] as i64 * qx[p * k + j] as i64)
                    .sum();
                y[i * k + j] = spec_back(p, sg[i], sx[j]);
            }
        }
        y
    }
    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }
    fn transpose_i8(q: &[i8], rows: usize, cols: usize) -> Vec<i8> {
        (0..rows * cols)
            .map(|i| q[(i % rows) * cols + i / rows])
            .collect()
    }

    /// Rows whose magnitudes span many binades, a zero row and exact ties.
    fn mixed(rng: &mut Rng, rows: usize, cols: usize) -> Vec<f32> {
        let mut x = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            let e = (r as i32 % 41) - 20;
            let sc = 2f32.powi(e * 3);
            for _ in 0..cols {
                x.push(if r == 3 { 0.0 } else { rng.unit() * sc });
            }
        }
        x
    }

    // H1
    #[test]
    fn rows_and_cols_match_the_specification() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for &(rows, cols) in &[(1, 1), (5, 7), (64, 96), (41, 130)] {
            let x = mixed(&mut rng, rows, cols);
            let r = quantize_rows(&x, rows, cols).unwrap();
            assert_eq!((r.q, r.s), spec_rows(&x, rows, cols));
            let c = quantize_cols_t(&x, rows, cols).unwrap();
            let (sq, ss) = spec_cols(&x, rows, cols);
            assert_eq!(c.s, ss);
            assert_eq!(c.q, transpose_i8(&sq, rows, cols));
        }
    }

    #[test]
    fn ties_go_to_even_and_zero_rows_get_scale_one() {
        // max 127 → s = 1 exactly, so x / s = x.
        let x = [
            127.0, 2.5, 3.5, -2.5, -3.5, 0.5, 1.5, -0.5, 126.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0,
        ];
        let r = quantize_rows(&x, 2, 9).unwrap();
        assert_eq!(&r.q[..9], &[127, 2, 4, -2, -4, 0, 2, 0, 126]);
        assert_eq!(r.s, vec![1.0, 1.0]);
        assert!(r.q[9..].iter().all(|v| *v == 0));
        // the largest magnitude always lands on ±127 (never clamped further)
        let mut rng = Rng(7);
        let y = rng.vec(4096, 3.0e-3);
        let q = quantize_rows(&y, 16, 256).unwrap();
        for row in q.q.chunks(256) {
            assert_eq!(row.iter().map(|v| v.unsigned_abs()).max(), Some(127));
        }
        assert!(quantize_rows(&[1.0, f32::NAN], 1, 2).is_err());
        assert!(quantize_rows(&[1.0, 2.0], 1, 3).is_err());
        assert!(quantize_cols_t(&[], 0, 3).is_err());
    }

    // H2
    #[test]
    fn gpu_division_is_correctly_rounded_on_our_domain() {
        let mut rng = Rng(0x2545_f491_4f6c_dd1d);
        let mut checked = 0u64;
        for ulps in -2..=2 {
            for _ in 0..4000 {
                // s = a normal scale, from 2^-100 to 2^100
                let e = (rng.next() % 200) as i32 - 100;
                let s = (1.0 + (rng.next() >> 41) as f32 / (1u64 << 23) as f32) * 2f32.powi(e);
                assert_eq!(
                    div_gpu(s * 127.0, 127.0, ulps).to_bits(),
                    ((s * 127.0) / 127.0).to_bits()
                );
                for _ in 0..64 {
                    let a = rng.unit() * 127.0 * s;
                    assert_eq!(
                        div_gpu(a, s, ulps).to_bits(),
                        (a / s).to_bits(),
                        "a={a:e} s={s:e} ulps={ulps}"
                    );
                    checked += 1;
                }
                // near the half-integers, where a wrong last bit would change q
                for h in [0.5f32, 1.5, 2.5, 63.5, 126.5] {
                    let a0 = h * s;
                    let mut a = f32::from_bits(a0.to_bits() - 3);
                    for _ in 0..7 {
                        assert_eq!(
                            div_gpu(a, s, ulps).to_bits(),
                            (a / s).to_bits(),
                            "a={a:e} s={s:e} ulps={ulps}"
                        );
                        a = f32::from_bits(a.to_bits() + 1);
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 1_500_000);
    }

    #[test]
    fn division_sweep_over_every_61st_divisor_and_the_bug_the_first_version_had() {
        let mut rng = Rng(0x0123_4567_89ab_cdef);
        let mut n = 0u64;
        for m in (0u32..(1 << 23)).step_by(61) {
            let b = f32::from_bits((127 << 23) | m); // [1, 2)
            for ulps in -1..=1 {
                for _ in 0..4 {
                    let a = rng.unit() * 127.0 * b;
                    assert_eq!(
                        div_gpu(a, b, ulps).to_bits(),
                        (a / b).to_bits(),
                        "a={a:e} b={b:e} ulps={ulps}"
                    );
                    n += 1;
                }
            }
        }
        assert!(n > 1_600_000);
        // the first version (no normalisation, one correction): the remainder of a small
        // quotient is subnormal, FTZ flushes it, the last bit is wrong
        let (a, b) = (-3.306_959_2e-31f32, 1.350_425_8e-30f32);
        assert_ne!(div_core(a, b, 0, 1).to_bits(), (a / b).to_bits());
        assert_ne!(div_core(a, b, 0, 2).to_bits(), (a / b).to_bits());
        assert_eq!(div_gpu(a, b, 0).to_bits(), (a / b).to_bits());
    }

    #[test]
    fn gpu_rounding_equals_the_oracle_and_the_ftz_exception_is_real() {
        let mut rng = Rng(11);
        for ulps in -2..=2 {
            let x = mixed(&mut rng, 41, 130);
            assert_eq!(
                quantize_rows_gpu_order(&x, 41, 130, ulps).unwrap(),
                quantize_rows(&x, 41, 130).unwrap()
            );
            assert_eq!(
                quantize_cols_t_gpu_order(&x, 41, 130, ulps).unwrap(),
                quantize_cols_t(&x, 41, 130).unwrap()
            );
        }
        // the known exception (§3 of the plan): a row whose largest value is subnormal
        let tiny = [1.0e-39f32, -5.0e-40, 2.0e-40];
        let o = quantize_rows(&tiny, 1, 3).unwrap();
        let g = quantize_rows_gpu_order(&tiny, 1, 3, 0).unwrap();
        assert_eq!(o.q[0], 127);
        assert_eq!(g.q, vec![0, 0, 0]);
        assert_eq!(g.s, vec![1.0]);
    }

    // H3
    #[test]
    fn the_three_products_match_kronos_a() {
        let mut rng = Rng(0xdead_beef_cafe_f00d);
        // small shapes, then a slice of #513 (t, k, n): qkv (k 768), out (k 3 072, cut)
        for &(t, k, n) in &[(8, 16, 24), (64, 96, 32), (128, 768, 64), (64, 1536, 32)] {
            let x = rng.vec(t * k, 2.0);
            let w = rng.vec(n * k, 0.05);
            let b = rng.vec(n, 0.1);
            let dy = rng.vec(t * n, 1.0e-3);
            for o in [Order::Oracle, Order::Gpu(-1), Order::Gpu(1)] {
                let y = linear_fwd(o, &x, &w, Some(&b), t, k, n).unwrap();
                assert_eq!(
                    bits(&y),
                    bits(&spec_fwd(&x, &w, Some(&b), t, k, n)),
                    "fwd {t}x{k}x{n} {o:?}"
                );
                let gx = linear_dx(o, &dy, &w, t, k, n).unwrap();
                assert_eq!(
                    bits(&gx),
                    bits(&spec_dx(&dy, &w, t, k, n)),
                    "dx {t}x{k}x{n} {o:?}"
                );
                let gw = linear_dw(o, &dy, &x, t, k, n).unwrap();
                assert_eq!(
                    bits(&gw),
                    bits(&spec_dw(&dy, &x, t, k, n)),
                    "dw {t}x{k}x{n} {o:?}"
                );
            }
            // close to the f32 products (a sanity check on the scales, not the verdict)
            let gw = linear_dw(Order::Oracle, &dy, &x, t, k, n).unwrap();
            let exact: Vec<f64> = (0..n * k)
                .map(|i| {
                    (0..t)
                        .map(|p| dy[p * n + i / k] as f64 * x[p * k + i % k] as f64)
                        .sum()
                })
                .collect();
            let norm = exact.iter().map(|v| v * v).sum::<f64>().sqrt();
            let err = gw
                .iter()
                .zip(&exact)
                .map(|(a, b)| (*a as f64 - b).powi(2))
                .sum::<f64>()
                .sqrt();
            assert!(err / norm < 0.05, "dW relative error {}", err / norm);
        }
    }

    // H4
    #[test]
    fn dw_needs_the_transposed_copies() {
        let mut rng = Rng(3);
        let (t, k, n) = (64, 32, 48);
        let dy = rng.vec(t * n, 1.0);
        let x = rng.vec(t * k, 1.0);
        let good = linear_dw(Order::Oracle, &dy, &x, t, k, n).unwrap();
        // dY rounded per column but left as [t, n] (not transposed), read by the product as [n, t]
        let g = quantize_cols_t(&dy, t, n).unwrap();
        let wrong_g = Quant {
            q: transpose_i8(&g.q, n, t),
            s: g.s.clone(),
        };
        let xq = quantize_cols_t(&x, t, k).unwrap();
        let p = product_tb(&wrong_g, &xq, n, k, t).unwrap();
        let bad = rescale(&p, n, k, &wrong_g.s, &xq.s, None).unwrap();
        let differ = good
            .iter()
            .zip(&bad)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert!(differ > good.len() * 9 / 10, "only {differ} differ");
    }

    #[test]
    fn rescale_order_and_refusals() {
        // (p·sa)·sb is not p·(sa·sb) in general: the order is part of the bits
        let (p, sa, sb) = (16_515_841i32, 1.1f32, 0.3f32);
        let ours = rescale(&[p], 1, 1, &[sa], &[sb], None).unwrap()[0];
        assert_eq!(ours.to_bits(), ((p as f32 * sa) * sb).to_bits());
        assert_eq!(
            rescale_gpu_order(&[p], 1, 1, &[sa], &[sb], Some(&[0.25])).unwrap()[0],
            ours + 0.25
        );
        assert!(rescale(&[1, 2], 1, 1, &[1.0], &[1.0], None).is_err());
        let a = Quant {
            q: vec![1; 4],
            s: vec![1.0; 2],
        };
        assert!(product_tb(&a, &a, 2, 2, 3).is_err());
        assert!(product_tb(&a, &a, 2, 2, MAX_K + 1).is_err());
        assert_eq!(MAX_K, 133_144);
    }
}
