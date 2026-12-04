//! T396a–e (CALCUL, plan only; nothing runs on a board): C-169 §75, the two "row" programs of the 8-bit step —
//! `ln_fwd_q8` (24 launches, 1 466 µs on os-579) and `q8_rows` (24 launches, 1 844 µs) — run at ~350–385 GB/s while the
//! copies and 1b run at 530–560 GB/s. Written BEFORE any code.
//!
//! Today both use one workgroup of 256 threads per row; a row of 768 f32 gives each thread 3 values (`ln_fwd_q8`) or
//! 0–1 vec4 (`q8_rows`, 192 of 256 threads busy), and `ln_fwd_q8` passes 6 barriers per row (listing
//! `tools/nak/out2/ln_fwd_q8.sm86.txt`). The plan: ONE WARP PER ROW, the row kept in registers, no barrier, no shared
//! memory — with the same order of every floating-point sum, so the same bits.

/// #513, lot 6: t = 3 072 tokens, E = 768, the fc width 3 072, 12 layers.
const T: u64 = 6 * 512;
const E: u64 = 768;
const F: u64 = 3072;
const LAYERS: u64 = 12;

/// MEASURED, os-579 row `-wqa` (ciclu-auto-20261204-1355, profile on 10 steps): ln_fwd_q8 1 466 µs / 24,
/// q8_rows 1 844 µs / 24 (12 on the A of `out` [t, 768], 12 on the A of `proj` [t, 3 072]).
const LNQ_US: f64 = 1_466.0;
const ROWS_US: f64 = 1_844.0;
/// MEASURED, os-582 (T390): the fixed start of a wave of blocks, 8.0–9.5 µs.
const WAVE_FIXED_US: (f64, f64) = (8.0, 9.5);
/// MEASURED speeds of programs that stream memory well: 1b on the weights ~530 GB/s (os-571), copies ~560 GB/s.
const GOOD_BW: (f64, f64) = (520.0, 560.0);

/// Bytes moved by one `ln_fwd_q8` launch on [t, E]: x read once from memory (the 2 re-reads hit L1), y f32 written,
/// q int8 written, s / mean / rstd one float per row, γ / β once.
fn lnq_bytes() -> u64 {
    T * E * 4 + T * E * 4 + T * E + 3 * T * 4 + 2 * E * 4
}

/// Bytes moved by one `q8_rows` launch on [t, c]: x read (the re-read hits L1 / L2), q int8, s.
fn rows_bytes(c: u64) -> u64 {
    T * c * 4 + T * c + T * 4
}

#[test]
fn t396a_today_speeds() {
    assert_eq!(lnq_bytes(), 21_276_672);
    let lnq_per = LNQ_US / 24.0;
    let lnq_gbs = lnq_bytes() as f64 / (lnq_per * 1e3);
    assert!((345.0..352.0).contains(&lnq_gbs), "{lnq_gbs}");
    // Even with the fixed start taken away, ln_fwd_q8 streams at ~400 GB/s.
    let net = lnq_bytes() as f64 / ((lnq_per - WAVE_FIXED_US.0) * 1e3);
    assert!((395.0..410.0).contains(&net), "{net}");

    let per_layer = rows_bytes(E) + rows_bytes(F);
    assert_eq!(per_layer, 59_006_976); // = §62 (59.0 MB per layer)
    let rows_gbs = (per_layer * LAYERS) as f64 / (ROWS_US * 1e3);
    assert!((380.0..388.0).contains(&rows_gbs), "{rows_gbs}");
    // Both are well under the 520–560 GB/s that 1b and the copies reach on the same board.
    assert!(lnq_gbs < 0.7 * GOOD_BW.1 && rows_gbs < 0.7 * GOOD_BW.1);
}

/// Why (DEDUS from the shape, ~65 %): a block of 256 threads on one row of 3 KiB issues its loads only at the start
/// of each pass; in between it waits on barriers / shuffles / the RSQ. Six blocks per SM (1 536 threads / 256) are at
/// most 6 rows = 18 KiB in flight per SM, and only for a part of each block's life. One warp per row: every lane
/// loads its 24 values at once; with ~64 registers 32 rows (warps) per SM -> 96 KiB in flight per SM.
#[test]
fn t396b_rows_in_flight() {
    let blocks_today = 1536 / 256;
    let in_flight_today = blocks_today * E * 4;
    assert_eq!(in_flight_today, 18_432);
    // Little's law at ~560 GB/s and ~0.7 µs loaded latency: ~392 KB in flight over 48 SMs = ~8.2 KB per SM.
    let need_per_sm = 560e9 * 0.7e-6 / 48.0;
    assert!((8_000.0..8_400.0).contains(&need_per_sm), "{need_per_sm}");
    // Today: 18 KiB only while all 6 blocks are in their load phase; at ~45 % of the time the average is ~8 KB ->
    // just at the limit, which fits ~400 GB/s net (t396a). One warp per row, 64 registers -> 65 536 / (64 * 32) =
    // 32 warps = 32 rows per SM:
    let warps = 65_536 / (64 * 32);
    assert_eq!(warps, 32);
    let in_flight_new = warps * E * 4;
    assert_eq!(in_flight_new, 98_304);
    assert!(in_flight_new as f64 > 10.0 * need_per_sm);
    // Grid: 8 rows per block of 256 threads -> 384 blocks for t = 3 072; 4 blocks per SM -> 2 waves.
    assert_eq!(T / 8, 384);
    assert_eq!((T / 8).div_ceil(48 * 4), 2);
}

/// The same bits (the argument, CALCUL on the order of operations). `ln_fwd_q8` today: thread t (warp w = t / 32,
/// lane l = t % 32) adds x[k] for k = t, t + 256, t + 512 in that order from 0.0; butterfly xor 16..1 inside the warp
/// (every lane ends with the same bits); then r = W0 + W1 + ... + W7 in order. One warp per row: lane l holds the 8
/// "old threads" t = l + 32 w (w = 0..7), i.e. the values k = l + 32 * idx with idx = w + 8 j; it makes the 8 old
/// per-thread sums in the old order, runs the 5 butterfly steps on all 8 at once (the partner of old lane l is lane
/// l ^ m in both), then adds W0..W7 in order. Every addition is the same pair of operands in the same order.
#[test]
fn t396c_same_order() {
    // The map old thread t -> (lane, slot) and back is a bijection over the 768 values of a row.
    let mut seen = vec![false; E as usize];
    for t in 0..256u64 {
        let (lane, w) = (t % 32, t / 32);
        for j in 0..(E / 256) {
            let k_old = t + 256 * j;
            let idx = w + 8 * j;
            let k_new = lane + 32 * idx;
            assert_eq!(k_old, k_new);
            assert!(!seen[k_new as usize]);
            seen[k_new as usize] = true;
        }
    }
    assert!(seen.iter().all(|&s| s));
    // The butterfly partner of old lane l at step m is old lane l ^ m of the same old warp = new lane l ^ m, same slot.
    for t in 0..256u64 {
        for m in [16u64, 8, 4, 2, 1] {
            let partner_old = (t / 32) * 32 + ((t % 32) ^ m);
            assert_eq!(partner_old % 32, (t % 32) ^ m);
            assert_eq!(partner_old / 32, t / 32);
        }
    }
    // The maximum (q8 scale) and q8_rows' maximum do not depend on the order (values >= +0, no NaN): any layout.
}

/// The packing of q (4 int8 per 32-bit word, as q8_rows writes them) without shared memory: word i = 32 r + l holds
/// k = 128 r + 4 l + b, owned by lane (4 l + b) % 32 in slot 4 r + (4 l + b) / 32. One shuffle per (r, b, m) with the
/// source slot fixed (4 r + m, a constant register), the destination keeps it when (4 l + b) / 32 = m: 16 shuffles per
/// word round, 6 rounds for E = 768 -> 96 shuffles per row, ~400 instructions per row in all.
#[test]
fn t396d_packing_and_alu() {
    for r in 0..(E / 128) {
        for l in 0..32u64 {
            for b in 0..4u64 {
                let k = 128 * r + 4 * l + b;
                let (src_lane, src_slot) = (k % 32, k / 32);
                assert_eq!(src_lane, (4 * l + b) % 32);
                assert_eq!(src_slot, 4 * r + (4 * l + b) / 32);
                assert!((4 * l + b) / 32 < 4);
            }
        }
    }
    let shuffles = (E / 128) * 4 * 4;
    assert_eq!(shuffles, 96);
    // ALU: 3 072 rows / 48 SMs = 64 rows per SM, ~400 warp instructions each, 4 issued per clock at ~1.77 GHz.
    let us = (T / 48 * 400) as f64 / 4.0 / 1.77e3;
    assert!(us < 4.0, "{us}"); // far under the ~45 µs of memory per launch
}

/// The prediction bands (§75), as arithmetic on the measured numbers: new launch = fixed start + bytes / good speed.
#[test]
fn t396e_bands() {
    let lnq_per = LNQ_US / 24.0;
    let new_lnq = |bw: f64, fixed: f64| fixed + lnq_bytes() as f64 / (bw * 1e3);
    let (lnq_lo, lnq_hi) = (
        new_lnq(GOOD_BW.1, WAVE_FIXED_US.0),
        new_lnq(GOOD_BW.0, WAVE_FIXED_US.1),
    );
    assert!(lnq_lo > 45.0 && lnq_hi < 51.0, "{lnq_lo} {lnq_hi}");
    let lnq_gain = (
        -(lnq_per - lnq_lo) * 24.0 / 1e3,
        -(lnq_per - lnq_hi) * 24.0 / 1e3,
    );
    assert!(lnq_gain.0 < -0.36 && lnq_gain.1 > -0.28, "{lnq_gain:?}");

    let rows_per_layer = ROWS_US / LAYERS as f64;
    let new_rows = |bw: f64, fixed: f64| {
        2.0 * fixed + (rows_bytes(E) + rows_bytes(F)) as f64 / (bw * 1e3)
    };
    let (rows_lo, rows_hi) = (
        new_rows(GOOD_BW.1, WAVE_FIXED_US.0),
        new_rows(GOOD_BW.0, WAVE_FIXED_US.1),
    );
    assert!(rows_lo > 120.0 && rows_hi < 133.0, "{rows_lo} {rows_hi}");
    let rows_gain = (
        -(rows_per_layer - rows_lo) * LAYERS as f64 / 1e3,
        -(rows_per_layer - rows_hi) * LAYERS as f64 / 1e3,
    );
    assert!(rows_gain.0 < -0.38 && rows_gain.1 > -0.28, "{rows_gain:?}");
    // Together -0.53…-0.75 ms per step (written as the wider band -0.35…-0.9 in §75, confidence ~50 %).
    let total = (lnq_gain.0 + rows_gain.0, lnq_gain.1 + rows_gain.1);
    assert!(total.0 < -0.70 && total.1 > -0.60, "{total:?}");
    // Launches unchanged (591); the step only swaps two program addresses, registers and the grid in 48 QMDs.
}
