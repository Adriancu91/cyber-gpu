//! T386b–c (CALCUL, no board): C-173 "pieces left" — the 25 LayerNorm column sums (dγ, dβ) that `colsum_part`
//! still makes in the 8-bit step after `-csw`. Question: can the LayerNorm-backward block make them itself, with the
//! same bits, and is it worth a row on the board? Study: `docs/C-169_PAS_8BITI_PLAN.md` §67 (T386a, in
//! `sim_c168_p3_treapta_pe_lansare.rs`, checks the list: every LayerNorm sum reads exactly the inputs of the
//! `ln_back_res` / `ln_back` right before it).
//!
//! Measured (os-576, cycle 09:01, lot 6, `rezultate/os-automat/2026-12-04/`): `ln_back_res` 1 957 µs / 24 launches,
//! `colsum_part` 3 416 µs / 73 launches (48 bias + 25 LayerNorm).

const T: u64 = 6 * 512;
const C: u64 = 768;
const LN_RES: u64 = 24;
/// `default_chunk(3 072)` and the number of chunks (T386a).
const CHUNK: u64 = 56;
const G: u64 = 55;

/// Bytes one `ln_back_res` moves at least: x, dy, dres read, dx written (γ, μ, rstd are < 0.1 %).
fn ln_back_res_bytes() -> u64 {
    4 * T * C * 4
}

/// Bytes one LayerNorm `colsum_part` moves: dy and x read, μ / rstd per row, p0 / p1 written.
fn ln_part_bytes() -> u64 {
    2 * T * C * 4 + 8 * T + 2 * G * C * 4
}

/// Bytes one bias `colsum_part` reads (dY, [t, n]); the 48 bias sums of #513 have n = 2 304 / 768 / 3 072 / 768.
fn bias_bytes_step() -> u64 {
    12 * (T * (2_304 + 768 + 3_072 + 768) * 4)
}

#[test]
fn t386b_bytes_and_time_today() {
    assert_eq!(T.div_ceil(CHUNK), G);
    let res = ln_back_res_bytes();
    assert_eq!(res, 37_748_736);
    // os-576: 1 957 µs / 24 = 81.5 µs per launch -> 463 GB/s (the program is already at the memory's speed)
    let res_us = 1_957.0 / LN_RES as f64;
    let gbps_res = res as f64 / res_us / 1e3;
    assert!((460.0..466.0).contains(&gbps_res), "{gbps_res}");
    // colsum_part: 48 bias (1.02 GB) + 25 LayerNorm (0.47 GB) in 3 416 µs -> one speed per byte
    let ln = 25 * ln_part_bytes();
    let bias = bias_bytes_step();
    assert_eq!(bias, 1_019_215_872);
    assert!((478e6..484e6).contains(&(ln as f64)), "{ln}"); // 0.47 GB read + 8 MB of partials written
    let gbps_part = (ln + bias) as f64 / 3_416.0 / 1e3;
    assert!((434.0..440.0).contains(&gbps_part), "{gbps_part}");
    let ln_us = ln as f64 / gbps_part / 1e3;
    assert!((1_085.0..1_105.0).contains(&ln_us), "{ln_us}"); // ~1.1 ms, ~44 µs per launch
    let per_launch = ln_part_bytes() as f64 / gbps_part / 1e3;
    assert!((43.0..44.0).contains(&per_launch), "{per_launch}");
}

/// The fused program `ln_back_res_cs`: one block per chunk (G = 55 at lot 6), the block walks its 56 rows in order
/// doing exactly `ln_back_res` on each, and thread t adds its columns (t, t+256, t+512) in order -> the partials of
/// `colsum_part` bit for bit, without reading dy and x a second time. The price: only 55 blocks (one per SM), so the
/// time per row is set by the latency of the loads, not by the bandwidth.
#[test]
fn t386c_fused_band() {
    let res_us = 1_957.0 / LN_RES as f64; // 81.5
    let part_us = 43.8;
    let today = res_us + part_us; // ~125 µs per LayerNorm, 24 of them
    // Best case: the fused block keeps the memory as busy as today's ln_back_res (463 GB/s) and adds only the
    // partials it writes (338 KB).
    let partial_writes = 2 * G * C * 4;
    assert_eq!(partial_writes, 337_920);
    let best = (ln_back_res_bytes() + partial_writes) as f64 / 463.0 / 1e3;
    assert!((82.0..83.0).contains(&best), "{best}");
    // Latency model, per row (DEDUS, GA104 DRAM under load 0.6–0.8 µs, the block's reduction + barriers ~0.2–0.3):
    //   (a) as ln_back_res is written (dres read in the second pass): 2 round trips  -> 1.4–1.9 µs per row
    //   (b) dres loaded in the first pass with x / dy (no bit changes):  1 round trip -> 0.8–1.1 µs per row
    let rows = CHUNK as f64;
    let a = (rows * 1.4, rows * 1.9);
    let b = (rows * 0.8, rows * 1.1);
    // the time is the larger of the latency bound and the bandwidth bound
    let fused_a = (a.0.max(best), a.1.max(best));
    let fused_b = (b.0.max(best), b.1.max(best));
    let gain = |f: (f64, f64)| ((today - f.1) * 24.0, (today - f.0) * 24.0);
    let (ga_lo, ga_hi) = gain(fused_a);
    let (gb_lo, gb_hi) = gain(fused_b);
    // (a): 0.44–1.02 ms per step; (b): the latency bound (45–62 µs) is under the bandwidth bound -> ~1.02 ms
    assert!((400.0..480.0).contains(&ga_lo), "{ga_lo}");
    assert!((1_000.0..1_050.0).contains(&ga_hi), "{ga_hi}");
    assert!((gb_lo - ga_hi).abs() < 1e-9, "{gb_lo}");
    assert!((gb_hi - ga_hi).abs() < 1e-9);
    // the ceiling: the 0.47 GB of the 24 sums, no more (the 25th, of the final LayerNorm, stays on colsum_part)
    assert!(ga_hi < 24.0 * part_us + 1.0);
}

#[test]
fn t386d_lot2_is_not_the_row() {
    // lot 2: t = 1 024, chunk 32 -> 32 blocks on 48 SMs; the fused program would have 32 rows per block.
    let t: u64 = 1_024;
    let (chunk, g) = (32u64, 32u64);
    assert_eq!(t.div_ceil(chunk), g);
    let res = (4 * t * C * 4) as f64 / 463.0 / 1e3; // ~27 µs
    let part = (2 * t * C * 4) as f64 / 437.0 / 1e3; // ~14 µs
    let today = res + part;
    let fused = (32.0 * 0.8_f64.max(0.0), 32.0 * 1.9); // 26–61 µs
    // somewhere between -0.4 and +0.5 ms per step: the comparison on the board is at lot 6 only
    let lo = (today - fused.1) * 24.0;
    let hi = (today - fused.0) * 24.0;
    assert!(lo < 0.0 && hi > 0.0, "{lo} {hi}");
}
