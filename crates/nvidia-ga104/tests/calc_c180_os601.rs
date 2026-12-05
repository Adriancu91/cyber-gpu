//! T412 (CALCUL on the board's MEASURED numbers): os-601, `--proba-d3h` (C-180 step 1, `docs/C-180_D3H_PLAN.md` §3):
//! the rate probe with f16 sums — `mm_tc_d3h` (f16 accumulators over the whole K loop) and `mm_tc_d3p` (f16 sums
//! on K slices of 32, promoted into f32) next to the witness `mm_tc_d3_noldg`, qkv-513 at batch 6
//! (m 6144, n 2304, k 768), at 64 KiB and 100 KiB, one start (journal 485 in
//! `Cyber-hub/rezultate/os-automat/2026-12-05/`, lines 7884-7905; core clock read after the chain: 1 785 MHz).
//! Nothing here runs on a board; the numbers are copied from the journal and judged against H1-H3 and the decision
//! rule, written before the code (`docs/C-180_D3H_PLAN.md` §3). Note: `docs/C-180_OS601.md`.

use nvidia_ga104::mm_tc_diag::{C180_BASELINE, D3H, D3P};
use nvidia_ga104::occupancy::{Kernel, Reserve, SM86, blocks_per_sm};

/// Median ns, [64 KiB, 100 KiB] (MEASURED, the journal's hex values).
const D3: [u32; 2] = [0x0009_1800, 0x0008_3620];
const D3H_NS: [u32; 2] = [0x0006_c5a0, 0x0005_7200];
const D3P_NS: [u32; 2] = [0x000c_62a0, 0x0009_3480];
/// The OS's own per-mille values (MEASURED).
const D3H_PM: [u32; 2] = [0x2e8, 0x297];
const D3P_PM: [u32; 2] = [0x551, 0x461];
/// "bucla intreaga" / "aceiasi biti" flags, all 1 (MEASURED).
const LOOP_OK: [u32; 6] = [1, 1, 1, 1, 1, 1];
/// Core clock after the chain, MHz (MEASURED, `kd ceasul nucleului` = 0x6f9).
const CLOCK_MHZ: f64 = 1785.0;
/// qkv-513 at batch 6.
const M: f64 = 6144.0;
const N: f64 = 2304.0;
const K: f64 = 768.0;
/// The K slices of 32 per accumulator: 768 / 32.
const SLICES: f64 = 24.0;

fn flops() -> f64 {
    2.0 * M * N * K
}

fn tflops(ns: u32) -> f64 {
    flops() / (ns as f64 * 1e-9) / 1e12
}

/// Public peak (GA102/GA104 whitepaper, DEDUS): 48 SMs x 512 f16 FMA per clock with f16 sums (256 with f32 sums).
fn peak(fma_per_sm: f64) -> f64 {
    48.0 * fma_per_sm * 2.0 * CLOCK_MHZ * 1e6 / 1e12
}

#[test]
fn t412a_h1_and_the_os_per_mille() {
    // H1: both loops ran whole, the witness has the same bits as mm_tc repeated -> CONFIRMED.
    assert!(LOOP_OK.iter().all(|&f| f == 1));
    // The OS's per-mille = floor(1000 * x / d3), recomputed from the medians.
    for s in 0..2 {
        assert_eq!(D3H_PM[s], 1000 * D3H_NS[s] / D3[s]);
        assert_eq!(D3P_PM[s], 1000 * D3P_NS[s] / D3[s]);
    }
    assert_eq!(D3H_PM, [744, 663]);
    assert_eq!(D3P_PM, [1361, 1121]);
}

#[test]
fn t412b_h2_h3_and_the_rule() {
    // H2: d3h <= 0.34 ms (>= x1.6 vs d3, >= 64 TFLOP/s) -> MISSED at both steps (0.357 at 100 KiB: 5 % over).
    assert!(D3H_NS.iter().all(|&ns| ns > 340_000));
    assert!(D3H_NS[1] < 360_000);
    let speedup: Vec<f64> = (0..2).map(|s| D3[s] as f64 / D3H_NS[s] as f64).collect();
    assert!((speedup[0] - 1.343).abs() < 0.001 && (speedup[1] - 1.508).abs() < 0.001);
    let t = [tflops(D3H_NS[0]), tflops(D3H_NS[1])];
    assert!(
        (t[0] - 49.0).abs() < 0.1 && (t[1] - 60.9).abs() < 0.1,
        "{t:?}"
    );
    // H2b: 0.256-0.290 ms -> MISSED.
    assert!(D3H_NS.iter().all(|&ns| ns > 290_000));
    // H3: d3p in 0.30-0.42 ms -> MISSED: slower than d3 at both steps.
    assert!(D3P_NS.iter().zip(D3).all(|(&p, d)| p > d));
    // The rule written before (§3): d3h >= 0.85 d3 -> stop: NO (744, 663). d3p <= 0.75 d3 -> step 2: NO.
    // d3h fast but d3p >= 0.9 d3 -> a separate plan (longer slices, or direct f16 sums only for the logits).
    assert!(D3H_PM.iter().all(|&p| p < 850));
    assert!(D3P_PM.iter().all(|&p| p >= 900));
}

#[test]
fn t412c_against_the_peak_at_the_measured_clock() {
    // d3 is at ~91-92 % of the f32-sum peak at 100 KiB (as os-523), d3h only at ~70 % of the f16-sum peak.
    let p32 = peak(256.0);
    let p16 = peak(512.0);
    assert!((p32 - 43.9).abs() < 0.1 && (p16 - 87.7).abs() < 0.1);
    let d3 = tflops(D3[1]) / p32;
    let d3h = tflops(D3H_NS[1]) / p16;
    assert!((0.91..0.93).contains(&d3), "{d3}");
    assert!((0.69..0.70).contains(&d3h), "{d3h}");
    // At 64 KiB: 0.83 (d3) / 0.56 (d3h): the double rate needs the warps that 64 KiB does not give.
    assert!((0.82..0.84).contains(&(tflops(D3[0]) / p32)));
    assert!((0.55..0.57).contains(&(tflops(D3H_NS[0]) / p16)));
}

#[test]
fn t412d_occupancy_explains_the_64k_gap() {
    // Same blocks per SM for the three (H0); 64 KiB -> 2 blocks (2 warps per SM partition), 100 KiB -> 3.
    let k = |p: &nvidia_ga104::mm_tc_v9::Program| Kernel {
        name: p.name,
        threads: p.block()[0],
        registers: p.registers,
        shared_bytes: p.shared().bytes,
    };
    for p in [C180_BASELINE, D3H, D3P] {
        for r in [Reserve::None, Reserve::OneKib] {
            let b64 = blocks_per_sm(&SM86, &k(&p), 64 << 10, r).unwrap().blocks;
            let b100 = blocks_per_sm(&SM86, &k(&p), nvidia_ga104::qmd::SM_CONFIG_STEP_100K, r)
                .unwrap()
                .blocks;
            assert_eq!((b64, b100), (2, 3), "{} {r:?}", p.name);
        }
    }
    // 2 -> 3 blocks: d3 gains 10 %, d3h 20 % -> d3h is more latency-bound (ldsm + barrier + fewer warps).
    let g = |x: [u32; 2]| x[0] as f64 / x[1] as f64;
    assert!((g(D3) - 1.107).abs() < 0.001);
    assert!((g(D3H_NS) - 1.244).abs() < 0.001);
}

#[test]
fn t412e_promotion_cost_and_the_next_probe() {
    // The cost of promotion per K slice of 32 (d3p - d3h) / 24, us: 15.3 (64 KiB) / 10.3 (100 KiB).
    let per = |s: usize| (D3P_NS[s] - D3H_NS[s]) as f64 / SLICES / 1000.0;
    assert!((per(0) - 15.33).abs() < 0.01 && (per(1) - 10.27).abs() < 0.01);
    // CALCUL (public CUDA guide, cc 8.6: 16 conversions f16->f32 per clock per SM, DEDUS): 64 f2f x 128 threads per
    // block and slice = 512 clocks, the same as the slice's 32 hmma.f16 x 4 warps at 512 FMA/clock -> the conversion
    // alone doubles the f16 loop; measured +69 % (100 KiB) / +83 % (64 KiB).
    let conv_clocks = 64.0 * 128.0 / 16.0;
    let tc_clocks = 32.0 * 4.0 * 2048.0 / 512.0;
    assert_eq!(conv_clocks, tc_clocks);
    let extra = |s: usize| D3P_NS[s] as f64 / D3H_NS[s] as f64 - 1.0;
    assert!((extra(1) - 0.690).abs() < 0.001 && (extra(0) - 0.829).abs() < 0.001);
    // Linear model (promotion cost proportional to the number of promotions) for the next probe, per mille of d3:
    // promote every L of K. L = 128 -> 6 promotions, L = 256 -> 3.
    let model = |s: usize, l: f64| {
        let ns = D3H_NS[s] as f64 + (D3P_NS[s] - D3H_NS[s]) as f64 * 32.0 / l;
        1000.0 * ns / D3[s] as f64
    };
    let q: Vec<u32> = [(1, 128.0), (1, 256.0), (0, 128.0), (0, 256.0)]
        .iter()
        .map(|&(s, l)| model(s, l).round() as u32)
        .collect();
    assert_eq!(q, [778, 720, 899, 822]);
}

#[test]
fn t412f_what_it_is_worth_in_the_step() {
    // os-588 profile (MEASURED, the C-178 table): head forward mm_tc_v10_nt 2 405 us (K = 768), dX 2 497 (K = 16 384),
    // dW 2 118 (K = 3 072); their tensor share 0.77-0.91 (C-178 T399b).
    let fwd = 2405.0;
    let gain = |us: f64, share: f64, pm: f64| us * share * (1.0 - pm / 1000.0);
    // Logits with direct f16 sums (= d3h): 64 KiB-like 744 / 100 KiB 663.
    let lo = gain(fwd, 0.77, 744.0);
    let hi = gain(fwd, 0.91, 663.0);
    assert!(
        (lo - 474.1).abs() < 0.5 && (hi - 737.6).abs() < 0.5,
        "{lo} {hi}"
    );
    // Inside the center's "option" band (0.3-0.8 ms), never "default" (>= 0.8 ms); and it changes the bits -> the
    // Kronos gate. The whole head with promotion every 256 (720-821 per mille, model above), upper bound:
    let all_hi = gain(fwd, 0.91, 663.0) + gain(2497.0, 0.91, 720.0) + gain(2118.0, 0.91, 720.0);
    assert!((all_hi - 1913.6).abs() < 0.5, "{all_hi}");
    // C-178 had -2.2 ... -4.3 ms for the ideal double rate; the measured ceiling is lower (~-0.5 ... -1.9 ms).
    assert!(all_hi < 2200.0);
}
