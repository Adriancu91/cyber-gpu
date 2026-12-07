//! T436 (CALCUL + the board's MEASURED profile, written BEFORE any code): C-173 point 3 again, the centre's order of
//! 7 Dec 2026 11:35 ("Adrian finds 112 % little: first our own attention program"), plan part 2 in
//! `docs/C-173_ATENTIA_PROPRIE_PLAN.md` §10. The profile is os-620's witness row (`ciclu-auto-20261207-1045.txt`,
//! `--pas-q8`, lot 6, MEASURED); os-576's A2 row (MEASURED, §9) gives the lesson used for F1. Byte counts come from the
//! shader sources (`attn_fwd_tc.comp`, `attn_back_tile0_tc_v4.comp -DV5`, `attn_back_tile_tc16_v4.comp`); every time
//! effect below is DEDUS. Nothing here runs on a board.

const B: u64 = 6;
const H: u64 = 12;
const T: u64 = 512;
const D: u64 = 64;
const LAYERS: u64 = 12;
/// One 64 x 64 f32 tile of [B, H, T, T].
const TILE: u64 = 64 * 64 * 4;

/// os-620 witness (7 Dec 10:45), per program over the 12 layers, us (MEASURED).
const FWD_US: f64 = 3_135.0; // attn_fwd_tc
const DS_US: f64 = 5_856.0; // attn_back_tile0_tc_v5 (shown as _v4 in the profile)
const DQKV_US: f64 = 5_428.0; // attn_back_tile_tc16_v4
/// The board's step of the witness (AD4, os-611 §4: 70.254 ms).
const STEP_US: f64 = 70_254.0;
/// os-576 (MEASURED): the dS program v5 and v6 (v6 = v5 + one product, dP neither written nor read back).
const DS_V5_US: f64 = 5_851.0;
const DS_V6_US: f64 = 6_987.0;
/// The board's memory speed used in every earlier plan (GB/s).
const MEM_GBPS: f64 = 608.0;

fn heads() -> u64 {
    B * H
}
/// Tiles at or below the diagonal per head (kt <= rt), 8 row tiles at T = 512.
fn lower() -> u64 {
    let nt = T / 64;
    nt * (nt + 1) / 2
}
/// One product over all heads of a layer: 36 tile pairs x 72 heads x 64^3 x 2 FLOP.
fn product_flop() -> f64 {
    (lower() * heads() * 64 * 64 * D * 2) as f64
}

#[test]
fn t436a_the_attention_today() {
    let att = FWD_US + DS_US + DQKV_US;
    assert_eq!(att, 14_419.0);
    // 20.5 % of the step (it was 19.2 % of 78.2 ms on 3 Dec: the rest got faster, the attention did not)
    assert!((att / STEP_US - 0.2052).abs() < 0.0005, "{}", att / STEP_US);
    // the forward pass does 3 products (S, S again, P V) and reaches 15.6 TFLOP/s with them: it is compute bound
    let fwd_tflops = 3.0 * product_flop() * LAYERS as f64 / (FWD_US * 1e-6) / 1e12;
    assert!((fwd_tflops - 15.6).abs() < 0.05, "{fwd_tflops}");
    // one product of the forward program over the 12 layers
    assert!((FWD_US / 3.0 - 1_045.0).abs() < 0.5);
}

#[test]
fn t436b_the_a2_lesson_bytes_reread_by_the_same_block_cost_little() {
    // A2 removed 85 MB per layer (dP written in pass 1, read back in pass 2 by the same block) and added one product.
    let dp_bytes = 2 * lower() * heads() * TILE;
    assert_eq!(dp_bytes, 84_934_656);
    let extra = DS_V6_US - DS_V5_US;
    assert!((extra - 1_136.0).abs() < 0.5);
    // at the full memory speed those bytes would have been 1.68 ms per step; if a product costs what the forward pass
    // pays for one (1.045 ms), the bytes saved by A2 were worth only -0.09 ms: they stayed (mostly) in L2.
    let full_ms = (dp_bytes * LAYERS) as f64 / (MEM_GBPS * 1e9) * 1e3;
    assert!((full_ms - 1.676).abs() < 0.001, "{full_ms}");
    let bytes_worth_us = FWD_US / 3.0 - extra;
    assert!((-100.0..0.0).contains(&bytes_worth_us), "{bytes_worth_us}");
}

#[test]
fn t436c_f1_s_kept_from_pass_1() {
    // F1: attn_fwd_tc writes S (f32, as the accumulator gave it) in pass 1 at the place where pass 2 writes P, and pass 2
    // reads it back (the same thread, the same address) instead of loading K and doing the product again. The same bits:
    // pass 2 recomputes S today with the same code, so the f32 values are equal; the f32 store/load is exact.
    // The same traffic shape as A2's dP, mirrored: +85 MB per layer (write + read by the same block), -1 product.
    let s_bytes = 2 * lower() * heads() * TILE;
    assert_eq!(s_bytes * LAYERS, 1_019_215_872);
    let product_us = FWD_US / 3.0;
    // bounds: bytes at 0..0.3 ms (the A2 lesson, rounded up) -> the step -0.75...-1.05 ms; all at full memory speed
    // (no L2 help) -> +0.63 ms slower. The prediction keeps a wide band: -0.3...-1.0 ms.
    let best = -product_us;
    let lesson = -product_us + 300.0;
    let no_l2 = -product_us + 1_676.0;
    assert_eq!(best, -1_045.0);
    assert_eq!(lesson, -745.0);
    assert!((no_l2 - 631.0).abs() < 0.5);
}

#[test]
fn t436d_d1_ds_stored_as_f16() {
    // D1: the dS program stores dS already rounded to f16 (packFloat2x16 of the same f32 = the f16 attn_back_tile_tc16_v4
    // makes at its load today: float16_t(f32), RNE); tc16 reads 8 numbers per 128-bit load instead of 4 in passes 0
    // and 1. The same bits by construction (one rounding, done earlier). P stays f32 (the dS arithmetic needs it).
    let l = lower() * heads();
    let write_saved = l * TILE / 2; // dS written once, half the bytes
    let read_saved = 2 * l * TILE / 2; // dS read twice by tc16 (rows for dQ, columns for dK)
    assert_eq!(write_saved, 21_233_664);
    assert_eq!(read_saved, 42_467_328);
    let per_step = (write_saved + read_saved) * LAYERS;
    assert_eq!(per_step, 764_411_904);
    // at the full memory speed 1.26 ms; these bytes go to DRAM (written by one program, read by the next: 42.5 MB per
    // layer does not fit the 4 MiB L2), but tc16 waits on load latency more than on bandwidth (os-457), so the
    // prediction is lower: -0.3...-1.1 ms. The dS buffer itself: 75.5 -> 37.7 MB.
    let full_ms = per_step as f64 / (MEM_GBPS * 1e9) * 1e3;
    assert!((full_ms - 1.257).abs() < 0.001, "{full_ms}");
    assert_eq!(B * H * T * T * 4 / 2, 37_748_736);
}

#[test]
fn t436e_flashattention_with_other_bits_and_with_the_same_bits() {
    let flop = product_flop() * LAYERS as f64;
    assert!((flop / 1e9 - 16.31).abs() < 0.01);
    // F (FlashAttention-2 shape, OTHER bits): forward 2 products (online maximum), backward 4 (dK, dV kernel) + 3 (dQ
    // kernel, no atomics) = 9; the row term D = rowsum(dO * O) instead of today's `dot` chain. At 11...15.6 TFLOP/s:
    let f_lo = 9.0 * flop / 15.6e12 * 1e3;
    let f_hi = 9.0 * flop / 11.0e12 * 1e3;
    assert!(
        (f_lo - 9.41).abs() < 0.01 && (f_hi - 13.35).abs() < 0.01,
        "{f_lo} {f_hi}"
    );
    // vs 14.42 ms today: -1.1...-5.0 ms per step (DEDUS, wide: none of these programs exists)
    // F-exact (the SAME bits): two-pass forward (3), a `dot` pass in today's order (S, dP: 2), dK dV (4), dQ (3) = 12.
    let e_lo = 12.0 * flop / 15.6e12 * 1e3;
    let e_hi = 12.0 * flop / 11.0e12 * 1e3;
    assert!(e_lo > 12.5 && e_hi > 17.7, "{e_lo} {e_hi}");
    // -> at best 1.9 ms better, likely worse than today's 14.42: not planned.
    // The memory both would free at lot 6: P of every layer (12 x 75.5 MB) + the dS buffer; twice that at lot 12.
    let p_all = LAYERS * B * H * T * T * 4;
    assert_eq!(p_all, 905_969_664);
    assert_eq!(p_all + B * H * T * T * 4, 981_467_136);
}
