//! T399 (CALCUL, paper only): C-178 — what a doubled f16-with-f32-sums tensor rate would be worth to the #513 step on
//! 8 bits, and what f16 sums (full rate on GeForce Ampere, no unlock) could be worth at most. Inputs: the MEASURED
//! profile of os-588 (cycle `ciclu-auto-20261204-2339`, `-cst` row, lot 6 x 512), the MEASURED `d3` probe of os-523
//! (`ldsm` + `hmma` + barrier only: 40.3 TFLOP/s) and the public peak of the GA104 RTX 3070 Ti (43.5 TFLOP/s f16 with
//! f32 sums, 87.0 with f16 sums, 174 TOPS int8, dense, at 1.77 GHz; DEDUS, not measured by us). Nothing runs on a
//! board, nothing writes a register. Note: `docs/C-178_TENSOR_RATE.md`.

/// The step, us (MEASURED, os-588 row 448, the record).
const STEP: f64 = 71_528.0;
/// Same configuration, the profiled row (2339), us.
const STEP_PROFILED: f64 = 71_690.0;

/// Programs on `hmma` with f32 sums (MEASURED, us): attention dS, dqkv, forward; head dX, logits, dW.
const ATTN: [f64; 3] = [5_865.0, 5_462.0, 3_148.0];
const HEAD: [f64; 3] = [2_497.0, 2_405.0, 2_118.0];
/// Programs on `imma` (int8): untouched by any f16 rate.
const INT8: [f64; 4] = [11_950.0, 3_809.0, 3_612.0, 3_054.0];

/// FLOP (CALCUL): one head product = 2 x 3072 x 16384 x 768; attention = 7 products x 1.36 GFLOP x 12 layers.
const HEAD_GFLOP: f64 = 2.0 * 3072.0 * 16384.0 * 768.0 / 1e9;
const ATTN_GFLOP: f64 = 7.0 * 1.36 * 12.0;
/// The practical ceiling today (MEASURED d3), TFLOP/s.
const D3: f64 = 40.3;
const WINDOWS: f64 = 39_115.0;

fn sym(us: f64) -> f64 {
    6.0 * 512.0 / (us * 1e-6)
}

#[test]
fn t399a_where_the_f16_time_is() {
    let attn: f64 = ATTN.iter().sum();
    let head: f64 = HEAD.iter().sum();
    let int8: f64 = INT8.iter().sum();
    println!(
        "kt c399a: hmma f32 = {:.0} us ({:.1} %), int8 = {int8:.0} us ({:.1} %)",
        attn + head,
        100.0 * (attn + head) / STEP_PROFILED,
        100.0 * int8 / STEP_PROFILED
    );
    assert!(((attn + head) - 21_495.0).abs() < 1.0);
    assert!((int8 - 22_425.0).abs() < 1.0);
    // ~30 % of the step is on f16-with-f32-sums tensor programs, ~31 % on int8 (0 gain from any f16 unlock)
    assert!((0.29..0.31).contains(&((attn + head) / STEP_PROFILED)));
}

#[test]
fn t399b_how_tensor_bound() {
    // head: 77.3 GFLOP per product, at 31-37 TFLOP/s = 77-91 % of the d3 ceiling -> mostly tensor time
    assert!((HEAD_GFLOP - 77.3).abs() < 0.1);
    for us in HEAD {
        let tf = HEAD_GFLOP / (us * 1e-6) / 1e3;
        assert!(tf > 30.0 && tf < 37.0, "{tf}");
        assert!(tf / D3 > 0.76 && tf / D3 < 0.92);
    }
    // attention: 114 GFLOP in 14.5 ms = ~7.9 TFLOP/s = ~20 % of d3 -> mostly NOT tensor time
    let attn_us: f64 = ATTN.iter().sum();
    let tf = ATTN_GFLOP / (attn_us * 1e-6) / 1e3;
    assert!(tf > 7.5 && tf < 8.2, "{tf}");
}

/// Gain if the tensor part runs twice as fast. Bounds: `lo` = only half the tensor time saved where tensor time
/// overlaps with other work; `hi` = the whole half saved.
fn doubled() -> (f64, f64) {
    let head_t = HEAD_GFLOP / D3 * 1e3; // us per product at today's practical ceiling
    let attn_t = ATTN_GFLOP / D3 * 1e3;
    // head: each product keeps its non-tensor rest (us - head_t), tensor time halves; lo: a quarter of the rest
    // stays exposed again
    let head_hi: f64 = HEAD.iter().map(|_| head_t / 2.0).sum();
    let head_lo = head_hi * 0.65;
    let attn_hi = attn_t / 2.0;
    let attn_lo = attn_hi * 0.25;
    (head_lo + attn_lo, head_hi + attn_hi)
}

#[test]
fn t399c_doubled_rate_gain() {
    let (lo, hi) = doubled();
    println!(
        "kt c399c: rata dubla f16+f32: -{lo:.0} ... -{hi:.0} us pe pas; {:.0} ... {:.0} simb/s ({:.1} ... {:.1} % Windows)",
        sym(STEP - lo),
        sym(STEP - hi),
        100.0 * sym(STEP - lo) / WINDOWS,
        100.0 * sym(STEP - hi) / WINDOWS
    );
    assert!(lo > 2_000.0 && lo < 2_300.0);
    assert!(hi > 4_200.0 && hi < 4_400.0);
    // at most ~+6.5 % on the step, far from the +25-50 % announced for bf16 training: our Linear layers are int8
    assert!(hi / STEP < 0.065);
}

#[test]
fn t399d_windows_reference_with_unlock() {
    // announced (users, not verified): training +25 ... +50 % with bf16
    let lo = WINDOWS * 1.25;
    let hi = WINDOWS * 1.50;
    let ours_now = sym(STEP);
    let (_, g) = doubled();
    let ours_unlocked = sym(STEP - g);
    println!(
        "kt c399d: reperul deblocat {lo:.0} ... {hi:.0}; noi azi {:.1} ... {:.1} %, noi deblocati pana la {:.1} %",
        100.0 * ours_now / hi,
        100.0 * ours_now / lo,
        100.0 * ours_unlocked / lo
    );
    assert!(ours_now / WINDOWS > 1.09);
    assert!(ours_now / hi > 0.73 && ours_now / lo < 0.88);
}
