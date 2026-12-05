//! C-180 step 1 (session 378, `docs/C-180_D3H_PLAN.md`): a CPU model of the rate-probe programs with **f16 sums**
//! on the tensor cores (`hmma.16816.f16`): `mm_tc_d3h` (f16 accumulators for the whole K loop) and `mm_tc_d3p` (f16 sums
//! per K slice of 32, promoted into f32). Used by `gpu-sim` (the command-processor stand-ins) and by
//! `nvidia_ga104::mm_tc_diag` (which also holds the bound a board run is judged by). The order / precision of the
//! tensor cores' f16 sums is not documented: this is a HYPOTHESIS, never an oracle bit for bit.

/// How a C-180 probe program sums along K.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SumF16 {
    /// `mm_tc_d3h`: the accumulators are f16 for the whole K loop (one f16 rounding after every hmma of 16).
    Whole,
    /// `mm_tc_d3p`: every K slice of 32 (two hmma) is summed in an f16 accumulator started at 0, then converted and
    /// added to the f32 accumulator ("promotion").
    PerSlice32,
    /// `mm_tc_d3q128` / `mm_tc_d3q256` (C-180 step 1b, session 387): the f16 sums carried across L / 32 slices in an f16
    /// accumulator started at 0, converted and added to the f32 accumulator once every L of K (and once more at the end
    /// if slices are left over). L is a multiple of 32; `Promoted(32)` sums like [`SumF16::PerSlice32`].
    Promoted(usize),
}

impl SumF16 {
    /// How many f16 roundings one output element can carry in the bound of [`loop_ran`]: every hmma of 16 for
    /// [`SumF16::Whole`]; two hmma plus the f32 add (counted as one more, generously) for [`SumF16::PerSlice32`].
    pub fn roundings(self, k: usize) -> usize {
        match self {
            SumF16::Whole => k / 16,
            SumF16::PerSlice32 => 3,
            // L / 16 hmma roundings in a run of L, plus the f32 add (counted as one more, as for PerSlice32)
            SumF16::Promoted(l) => l / 16 + 1,
        }
    }
}

/// A model of the two programs on the CPU (op(B) = Bᵀ, A m × k, B n × k, both already tiled if the caller wants
/// the probe's product): the inputs rounded to f16, every hmma's 16 products summed exactly (f64) onto the f16
/// accumulator and rounded to f16 once. **A HYPOTHESIS**: the tensor cores' internal order / precision for f16 sums is
/// not documented, so a board run is judged by [`loop_ran`] (a bound), never bit for bit against this model.
/// `None` if k is not a non-zero multiple of 32, the slices are too short, or a `Promoted(L)` has L not a non-zero
/// multiple of 32.
pub fn f16_sum_model(
    a: &[f32],
    b: &[f32],
    bias: Option<&[f32]>,
    m: usize,
    n: usize,
    k: usize,
    kind: SumF16,
) -> Option<alloc::vec::Vec<f32>> {
    use crate::mm_tc::round_f16;
    if k == 0 || !k.is_multiple_of(32) || a.len() < m * k || b.len() < n * k {
        return None;
    }
    if let SumF16::Promoted(l) = kind
        && (l == 0 || !l.is_multiple_of(32))
    {
        return None;
    }
    if bias.is_some_and(|x| x.len() < n) {
        return None;
    }
    let piece = |r: usize, c: usize, q0: usize| -> f64 {
        (q0..q0 + 16)
            .map(|q| round_f16(a[r * k + q]) as f64 * round_f16(b[c * k + q]) as f64)
            .sum()
    };
    let mut out = alloc::vec::Vec::with_capacity(m * n);
    for r in 0..m {
        for c in 0..n {
            let v = match kind {
                SumF16::Whole => {
                    let mut h = 0.0f32;
                    for q0 in (0..k).step_by(16) {
                        h = round_f16((h as f64 + piece(r, c, q0)) as f32);
                    }
                    h
                }
                SumF16::PerSlice32 => {
                    let mut f = 0.0f32;
                    for q0 in (0..k).step_by(32) {
                        let t = round_f16(piece(r, c, q0) as f32);
                        let t = round_f16((t as f64 + piece(r, c, q0 + 16)) as f32);
                        f += t;
                    }
                    f
                }
                SumF16::Promoted(l) => {
                    // the f16 run restarts at 0 every L of K; a shorter last run is promoted too
                    let (mut f, mut h) = (0.0f32, 0.0f32);
                    for q0 in (0..k).step_by(16) {
                        h = round_f16((h as f64 + piece(r, c, q0)) as f32);
                        if (q0 + 16) % l == 0 || q0 + 16 == k {
                            f += h;
                            h = 0.0;
                        }
                    }
                    f
                }
            };
            out.push(v + bias.map_or(0.0, |x| x[c]));
        }
    }
    Some(out)
}
