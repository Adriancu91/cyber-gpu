//! T404b-d (CALCUL, C-169 §81 — written BEFORE any code): "the maxima in the producers", step 2a. After §77 step 1
//! (dY of fc, X of proj), `q8_wmax` still reads, per layer, X of qkv / fc (LayerNorm forward), X of out (the attention
//! forward), dY of qkv (the attention backward) and dY of out / proj (`ln_back_res`). T404a (in
//! `sim_c168_p3_treapta_pe_lansare.rs`) found the writers on the #513 list. Step 2a takes only the two attention
//! programs, whose result tiles are already §77's shapes (64 rows x 64 columns, one writer per tile, stored from shared
//! memory): `attn_fwd_tc` (att = X of out, [t, 768]) and `attn_back_tile_tc16_v4` (dqkv = dY of qkv, [t, 2 304]).
//! Numbers from the board are MEASURED (os-588 profile, cycle `ciclu-auto-20261205-0131`, `-wqa -cst`); everything else
//! is arithmetic on them. Nothing runs on a board.

/// q8_wmax on the 48 pairs, us per step (MEASURED: 4 242 us over 49 launches, 622 the weights' launch).
const WMAX_PAIRS_US: f64 = 4_242.0 - 622.0;
/// The two attention programs today (MEASURED, same profile): 12 launches each.
const ATTN_FWD_US: f64 = 3_137.0;
const ATTN_BACK_US: f64 = 5_471.0;
/// Memory speed of the variable part of q8_wmax (T400b: 560 ... 572 GB/s without the wave starts).
const BW_LO: f64 = 560.0e9;

const T: f64 = 3_072.0; // 6 x 512 tokens
const LAYERS: f64 = 12.0;
const COLS_PER_LAYER: f64 = 12_288.0;
/// Step 1 (§77): dY of fc + X of proj.
const STEP1: f64 = 6_144.0;
/// Step 2a: X of out (768) + dY of qkv (2 304).
const STEP2A: f64 = 768.0 + 2_304.0;
/// Left after 2a: X of qkv + X of fc (LayerNorm) + dY of out + dY of proj (`ln_back_res` / the last `ln_back`).
const LEFT: f64 = 4.0 * 768.0;

/// Floats of the partials of one [t, n] matrix in §77's shapes: rows on 64 columns + columns on 64 rows.
fn pm_floats(n: f64) -> f64 {
    T * n / 64.0 + T / 64.0 * n
}

#[test]
fn t404b_what_is_left() {
    assert_eq!(STEP1 + STEP2A + LEFT, COLS_PER_LAYER);
    let gb = |c: f64| LAYERS * c * T * 4.0 / 1e9;
    println!(
        "kt c404b: q8_wmax citeste azi {:.3} GB; dupa pasul 1 {:.3}; dupa 2a {:.3} (LayerNorm + ln_back_res, 25 %)",
        gb(COLS_PER_LAYER),
        gb(COLS_PER_LAYER - STEP1),
        gb(LEFT)
    );
    assert!((gb(STEP2A) - 0.453).abs() < 0.001);
    assert_eq!(STEP2A / COLS_PER_LAYER, 0.25);
    // every pair keeps exactly one q8_wmax entry after 2a (qkv: X, out: dY, fc: X, proj: dY) -> no pair loses
    // all its blocks (the driver rule "q8_wmax keeps a block" of §80 holds without change)
    let per_pair_left = [768.0, 768.0, 768.0, 768.0];
    assert_eq!(per_pair_left.iter().sum::<f64>(), LEFT);
}

/// The band of §81 (the predictions Q4 / Q5 are these numbers): (best, worst, producers lo, producers hi).
fn band() -> (f64, f64, f64, f64) {
    // gross: the moved columns at the measured average speed of q8_wmax (high) or at the variable-part speed (low)
    let gross_hi = WMAX_PAIRS_US * STEP2A / COLS_PER_LAYER;
    let gross_lo = LAYERS * STEP2A * T * 4.0 / BW_LO * 1e6;
    // the producers: partials written + the ending (per 64 x 64 tile: ~32 shared reads, ~40 max, 4-5 shuffles,
    // 1-2 barriers). attn_fwd_tc: 576 tiles per launch; attn_back_tile_tc16_v4: 3 x 576.
    let write_fwd = 4.0 * pm_floats(768.0) / BW_LO * 1e6;
    let write_back = 4.0 * pm_floats(2_304.0) / BW_LO * 1e6;
    let fwd = [write_fwd + 1.0, write_fwd + 5.0];
    let back = [write_back + 3.0, write_back + 10.0];
    let prod = [12.0 * (fwd[0] + back[0]), 12.0 * (fwd[1] + back[1])];
    // q8_wscale_g reads n/64 row partials instead of n/128 for the moved entries
    let wscale_more = LAYERS * (T * (768.0 + 2_304.0) / 128.0 * 4.0) / BW_LO * 1e6;
    (
        -gross_hi + prod[0] + wscale_more,
        -gross_lo + prod[1] + wscale_more,
        prod[0],
        prod[1],
    )
}

#[test]
fn t404c_gain_band() {
    let (best, worst, plo, phi) = band();
    println!(
        "kt c404c: castig net {best:.0} ... {worst:.0} us pe pas; producatorii +{plo:.0} ... +{phi:.0} us (azi {ATTN_FWD_US} + {ATTN_BACK_US})"
    );
    // Q5 of §81: -0.6 ... -0.85 ms (written band -0.4 ... -1.0)
    assert!(best < -800.0 && best > -870.0);
    assert!(worst < -580.0 && worst > -650.0);
    // the producers' share: under 2.5 % of their own time today
    assert!(phi / (ATTN_FWD_US + ATTN_BACK_US) < 0.025);
    // the rule (>= 0.8 ms -> default, 0.3 ... 0.8 -> option): the band straddles 0.8 -> most likely "option"
    assert!(best < -800.0 && worst > -800.0 && worst < -300.0);
}

#[test]
fn t404d_vram_zone() {
    // §80 gives every region the size of the largest partial set (1 179 648 B: [t, 3 072])
    let region = 4.0 * pm_floats(3_072.0);
    let att = 4.0 * pm_floats(768.0);
    let dqkv = 4.0 * pm_floats(2_304.0);
    assert!((region - 1_179_648.0).abs() < 1.0);
    assert!(att <= region && dqkv <= region);
    // lives: X of proj and att both live from the forward to the backward of their layer -> 24 regions; dY of fc and
    // dqkv are short (producer -> the pair's dX); at most one extra region for them (the fc one starts at the very
    // launch where the layer's X-of-proj life ends, and §80 reuses a region only when the old life ended BEFORE)
    let uniform = (24.0 + 1.0) * region;
    // with regions sized per class it would be 12 x (X proj) + 12 x att + 1 x (dY fc) + 1 x dqkv
    let sized = 13.0 * region + 12.0 * att + dqkv;
    println!(
        "kt c404d: zona partialelor {:.2} MB cu regiuni egale (azi 15,34), {:.2} MB pe marimi; att {:.0} B, dqkv {:.0} B",
        uniform / 1e6,
        sized / 1e6,
        att,
        dqkv
    );
    assert!(uniform < 30.0e6);
    assert!(sized < 20.0e6);
}
