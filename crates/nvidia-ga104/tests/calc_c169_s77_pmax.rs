//! T400b-d (CALCUL, C-169 §77 — written BEFORE any code): "the maxima in the producers". The partial maxima `q8_wmax`
//! reads today from dY of the Fc pairs and X of the Proj pairs would be made by the products that write those matrices
//! (`mm_s8_v9n_nt_rs_gelu` = proj-dX+gelu, `mm_s8_v9n_nt_rs_geluf` = fc+gelu forward), in the ending, from the values
//! they already hold. Numbers from the board are MEASURED (os-588, set b row `ciclu-auto-20261204-2339`, the profile
//! copied in T398); everything else here is arithmetic on them. Nothing runs on a board. T400a (the producers on the
//! #513 list) is in `sim_c168_p3_treapta_pe_lansare.rs`.

/// q8_wmax on the 48 pairs, us per step (MEASURED: 4 243 us over 49 launches, 622 of them the weights' launch).
const WMAX_PAIRS_US: f64 = 4_243.0 - 622.0;
const PAIRS: f64 = 48.0;
/// q8_wscale on the 48 pairs (MEASURED: 953 us over 49, 31 the weights').
const WSCALE_PAIRS_US: f64 = 953.0 - 31.0;
/// The producers today (MEASURED, profile of os-588 / the 00:59 cycle of 5 dec): 12 launches each.
const GELUF_US: f64 = 3_810.0;
const GELU_US: f64 = 3_609.0;
/// The start of a wave of blocks, us (MEASURED os-582, T390: 8 ... 9.5 us).
const WAVE_US: [f64; 2] = [8.0, 9.5];

const T: f64 = 3_072.0; // 6 x 512 tokens
const LAYERS: f64 = 12.0;
/// Columns (of T rows) q8_wmax reads per layer: qkv 2 304 + 768, out 768 + 768, fc 3 072 + 768, proj 768 + 3 072.
const COLS_PER_LAYER: f64 = 12_288.0;
/// The columns that move to the producers per layer: dY of fc (3 072) + X of proj (3 072).
const MOVED_PER_LAYER: f64 = 6_144.0;

fn gb(cols: f64) -> f64 {
    cols * T * 4.0 / 1e9
}

#[test]
fn t400b_what_q8_wmax_reads_today() {
    let bytes = gb(LAYERS * COLS_PER_LAYER);
    let per_launch = WMAX_PAIRS_US / PAIRS;
    let bw = bytes / (WMAX_PAIRS_US * 1e-6);
    // the variable part, without one wave start per launch
    let bw_var = [WAVE_US[1], WAVE_US[0]].map(|w| bytes / ((WMAX_PAIRS_US - PAIRS * w) * 1e-6));
    println!(
        "kt c400b: q8_wmax pe perechi {WMAX_PAIRS_US} us ({per_launch:.1} pe lansare), {bytes:.3} GB, {bw:.0} GB/s ({:.0}...{:.0} fara pornirea valului)",
        bw_var[0], bw_var[1]
    );
    assert!((bytes - 1.812).abs() < 0.001);
    assert!((per_launch - 75.4).abs() < 0.1);
    assert!(bw > 495.0 && bw < 505.0);
    // near the card's memory (608 GB/s on paper): the program waits on the reads, it is not slow in itself
    assert!(bw_var[1] < 608.0 && bw_var[0] > 550.0);
    // half of the columns move
    assert_eq!(MOVED_PER_LAYER / COLS_PER_LAYER, 0.5);
}

/// The gain band of the plan (the predictions P4 / P5 of §77 are these numbers).
fn band() -> (f64, f64, f64) {
    let moved = gb(LAYERS * MOVED_PER_LAYER);
    // gross: the moved bytes at the measured average (high) or at the variable-part speed (low)
    let gross_hi = WMAX_PAIRS_US * 0.5;
    let gross_lo = moved / 560.0 * 1e6;
    // the producers: the partials written (rows [t, n/64] + columns [t/64, n], f32) + the maxima in the ending
    let part_bytes = (T * 3_072.0 / 64.0 * 2.0) * 4.0;
    let write_us = part_bytes / 560.0e9 * 1e6;
    let per_launch = [write_us + 2.0, write_us + 8.0];
    let producers = per_launch.map(|u| 24.0 * u);
    // q8_wscale reads twice the row partials of the 24 moved entries (n/64 per row instead of n/128)
    let wscale_more = 24.0 * (T * 3_072.0 / 128.0 * 4.0) / 560.0e9 * 1e6;
    let net_best = -gross_hi + producers[0] + wscale_more;
    let net_worst = -gross_lo + producers[1] + wscale_more;
    (net_best, net_worst, part_bytes)
}

#[test]
fn t400c_gain_band() {
    let (best, worst, part_bytes) = band();
    let geluf_each = GELUF_US / 12.0;
    let gelu_each = GELU_US / 12.0;
    println!(
        "kt c400c: castig net {best:.0} ... {worst:.0} us pe pas; partiale {:.2} MB pe lansare de producator ({geluf_each:.0} / {gelu_each:.0} us azi)",
        part_bytes / 1e6
    );
    // P5 of §77: -1.3 ... -1.7 ms (written band -0.9 ... -1.9)
    assert!(best < -1_650.0 && best > -1_800.0);
    assert!(worst < -1_250.0 && worst > -1_450.0);
    // the producers' share: under 3 % of their own time today
    const { assert!(24.0 * 10.0 / (GELUF_US + GELU_US) < 0.035) };
    // the rule (>= 0.8 ms, the same numbers) -> default: the whole band is above it
    assert!(worst < -800.0);
    // q8_wscale stays (its 922 us are not touched by this plan)
    const { assert!(WSCALE_PAIRS_US > 900.0) };
}

#[test]
fn t400d_vram_zone() {
    // X of proj lives from the forward to the backward of its layer: one partial area per layer;
    // dY of fc is made right before the fc pair: one area, reused layer after layer.
    let per_matrix = (T * 3_072.0 / 64.0 + T / 64.0 * 3_072.0) * 4.0;
    let zone = (LAYERS + 1.0) * per_matrix;
    println!(
        "kt c400d: zona partialelor {:.2} MB ({:.2} MB pe matrice)",
        zone / 1e6,
        per_matrix / 1e6
    );
    assert!((per_matrix - 1_179_648.0).abs() < 1.0);
    assert!(zone < 16.0e6);
}
