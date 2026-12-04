//! T392a–d (CALCUL, plan only; nothing runs on a board): C-169 §72, where the 49 `q8_wscale` launches of the 8-bit step
//! (952 µs on os-579, 48 of them ~19.2 µs on a dX / dW pair) can go. Written BEFORE any code.
//!
//! Three candidates: (A) `q8_wq` makes the scales itself from the partial maxima of `q8_wmax` (the idea noted after
//! os-579); (U) `q8_wscale` kept, its two loops with 8 independent loads in flight instead of one; (F) the LAST block
//! of each row strip / column strip of `q8_wmax` (an `atomicAdd` ticket per strip, reset by that block) makes the
//! scales of its strip — no launch, no work done twice. The numbers below decide between them.

/// #513, lot 6: t = 3 072 tokens; the (in, out) widths of the 4 Linears of a layer; 12 layers.
const T: u64 = 6 * 512;
const LINEARS: [(u64, u64); 4] = [(768, 2304), (768, 768), (768, 3072), (3072, 768)];
const LAYERS: u64 = 12;
/// The 4 weight shapes (rows n, cols k) of a layer, as in T367.
const WEIGHTS: [(u64, u64); 4] = [(2304, 768), (768, 768), (3072, 768), (768, 3072)];

/// MEASURED, os-579 row `-wqa` (ciclu-auto-20261204-1355): q8_wscale 952 µs / 49, q8_wmax 4 239 µs / 49,
/// q8_wq 6 528 µs / 49; the weights' own launch (1b, os-571) 31 µs.
const WSCALE_US: f64 = 952.0;
const WSCALE_W_US: f64 = 31.0;
const WQ_US: f64 = 6_528.0;
/// MEASURED, os-582 (T390): the fixed start of one wave of blocks, 8.0–9.5 µs (D2 per wave).
const WAVE_FIXED_US: (f64, f64) = (8.0, 9.5);

/// The 96 pair entries (dY [t, out] and X [t, in] of the 48 pairs): rows = t, cols = the width.
fn pair_cols() -> Vec<u64> {
    let mut v = Vec::new();
    for _ in 0..LAYERS {
        for &(i, o) in &LINEARS {
            v.push(o);
            v.push(i);
        }
    }
    v
}

#[test]
fn t392a_today_per_pair_launch() {
    let per_pair = (WSCALE_US - WSCALE_W_US) / 48.0;
    assert!((19.1..19.3).contains(&per_pair), "{per_pair}");
    // What one pair launch reads: the row partials [t, w/128] and the column partials [t/64, w] of both entries.
    let floats: Vec<u64> = LINEARS
        .iter()
        .map(|&(i, o)| (T * o / 128 + T / 64 * o) + (T * i / 128 + T / 64 * i))
        .collect();
    assert_eq!(floats, vec![221_184, 110_592, 276_480, 276_480]);
    // <= 1.1 MB per launch: at 600 GB/s that is < 2 µs; the rest is the fixed start (one wave, 8–9.5 µs) and the
    // chain of 48 column loads one after the other (the listing out2/q8_wscale.sm86.txt, block 20: one
    // ld.global per iteration, the fmnmx waits for it) — ~0.2 µs each from L2 -> ~10 µs. DEDUS, ~70 %.
    let max_bytes = *floats.iter().max().unwrap() * 4;
    assert!(max_bytes as f64 / 600e3 < 2.0);
    let chain = per_pair - WAVE_FIXED_US.1;
    assert!((9.0..11.5).contains(&chain), "{chain}");
}

/// (A): every 64 x 64 tile of `q8_wq` reads the w/128 row partials of its 64 rows and the t/64 = 48 column partials
/// of its 64 columns. Each scale is then made (w/64) or 48 times over.
#[test]
fn t392b_a_reads_too_much() {
    let cols = pair_cols();
    assert_eq!(cols.len(), 96);
    let extra_floats: u64 = cols
        .iter()
        .map(|&w| {
            let blocks = (T / 64) * (w / 64);
            blocks * (64 * (w / 128) + 64 * (T / 64))
        })
        .sum();
    let extra_gb = extra_floats as f64 * 4.0 / 1e9;
    assert!((1.84..1.86).contains(&extra_gb), "{extra_gb}");
    // ... as many bytes as q8_wq reads of dY and X themselves (1.81 GB):
    let w_gb = cols.iter().map(|&w| T * w * 4).sum::<u64>() as f64 / 1e9;
    assert!((1.80..1.82).contains(&w_gb), "{w_gb}");
    // Even from L2 at three times the speed of the pair programs today (4.66 GB in 10.09 ms -> 462 GB/s), the extra
    // reads cost more than the launch they remove: 1.85 GB / 1.39 TB/s = 1.33 ms > 0.92 ms.
    let cost_ms = extra_gb / (3.0 * 462.0) * 1e3;
    assert!(cost_ms > (WSCALE_US - WSCALE_W_US) / 1e3, "{cost_ms}");
    // q8_wq already takes 6.5 ms; +~20 % at the very best. (A) is rejected.
    assert!(cost_ms / (WQ_US / 1e3) > 0.2);
}

/// (F): the tickets. One counter per row strip (64 rows: w/128 tiles of `q8_wmax`) and per column strip (128 columns:
/// t/64 tiles); the block that draws the last ticket of a strip makes its scales and puts the counter back to 0.
/// Every scale is made exactly once (no extra reads beyond what `q8_wscale` reads today).
#[test]
fn t392c_f_counters_and_launches() {
    // Pair launches: counters per pair = both entries.
    let per_pair: Vec<u64> = LINEARS
        .iter()
        .map(|&(i, o)| (T / 64 + o / 128) + (T / 64 + i / 128))
        .collect();
    assert_eq!(per_pair, vec![120, 108, 126, 126]);
    // One counter zone (the pairs run one after the other and every launch leaves it at 0): 126 words, + the weights'.
    let w_counters: u64 = LAYERS * WEIGHTS.iter().map(|&(n, k)| n / 64 + k / 128).sum::<u64>();
    assert_eq!(w_counters, 1_800);
    let zone = (126 + w_counters) * 4;
    assert!(zone <= 8 * 1024, "{zone}");
    // Tickets drawn per step: 2 per block of q8_wmax (row strip + column strip).
    let pair_blocks: u64 = pair_cols().iter().map(|&w| (T / 64) * (w / 128)).sum();
    let w_blocks: u64 = LAYERS
        * WEIGHTS
            .iter()
            .map(|&(n, k)| (n / 64) * (k / 128))
            .sum::<u64>();
    assert_eq!((pair_blocks, w_blocks), (55_296, 10_368));
    assert!(2 * (pair_blocks + w_blocks) < 140_000); // atomics on L2: far below anything that shows
    // Launches: 591 -> 542 (the 49 q8_wscale go; nothing else changes in the list).
    assert_eq!(591 - 49, 542);
}

/// The prediction bands (§72), as arithmetic on the measured numbers.
#[test]
fn t392d_bands() {
    // (F): -0.952 ms (all of q8_wscale) + what q8_wmax gains: a fence + 2 tickets per block (~1 µs per wave, 2–3
    // waves per pair launch) and the tail of the last strips (8 loads in flight: 6 rounds of ~0.25 µs + fence and
    // ticket ~1 µs -> ~2.5 µs). Per launch +3…+8 µs -> +0.15…+0.39 ms over 49.
    let (lo_add, hi_add) = (49.0 * 3.0 / 1e3, 49.0 * 8.0 / 1e3);
    let f_band = (-(WSCALE_US / 1e3) + lo_add, -(WSCALE_US / 1e3) + hi_add);
    assert!(f_band.0 < -0.79 && f_band.1 > -0.57, "{f_band:?}");
    // (U): the launch stays (one wave, 8–9.5 µs fixed), the chain of 48 loads becomes 6 rounds (~1.5–3 µs):
    // per pair 9.5–12.5 µs instead of 19.2 -> -0.32…-0.46 ms.
    let per_pair = (WSCALE_US - WSCALE_W_US) / 48.0;
    let u_band = (
        -(per_pair - 9.5) * 48.0 / 1e3,
        -(per_pair - 12.5) * 48.0 / 1e3,
    );
    assert!(u_band.0 < -0.45 && u_band.1 > -0.33, "{u_band:?}");
    // F is the bigger lever by ~0.25–0.35 ms; U is the fallback without atomics.
    assert!(f_band.0 < u_band.0 && f_band.1 < u_band.1);
}
