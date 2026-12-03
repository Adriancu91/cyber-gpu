//! T372 (CALCUL + the board's MEASURED profile): C-173 (2), the plan for our own attention program
//! (`docs/C-173_ATENTIA_PROPRIE_PLAN.md`). Counts, from the shader sources, how many bytes of the [B, H, T, T] matrices
//! (P, dP, dS) each attention program moves per layer of #513 at lot 6, and what stages A1 / A2 / B / C would take away.
//! The profile numbers are copied from os-568's witness row (`ciclu-auto-20261203-2054.txt`, MEASURED). Nothing here
//! runs on a board; the time effects are DEDUS from bytes / the rate the dS program reaches today.

const B: u64 = 6;
const H: u64 = 12;
const T: u64 = 512;
const D: u64 = 64;
const LAYERS: u64 = 12;
/// One 64 x 64 f32 tile.
const TILE: u64 = 64 * 64 * 4;

/// os-568 witness, per program over the 12 layers, us (MEASURED).
const FWD_US: f64 = 3_156.0; // attn_fwd_tc
const DS_US: f64 = 6_389.0; // attn_back_tile0_tc_v4
const DQKV_US: f64 = 5_471.0; // attn_back_tile_tc16_v4
const STEP_US: f64 = 78_186.0;
/// mm_tc_v6 on the board (os-483, MEASURED, 17.2 TFLOP/s on qkv-513).
const TC_TFLOPS: f64 = 17.2;

fn nt() -> u64 {
    T / 64
}
/// Tiles at or below the diagonal (kt <= rt) per head, and above it.
fn lower() -> u64 {
    nt() * (nt() + 1) / 2
}
fn upper() -> u64 {
    nt() * (nt() - 1) / 2
}
fn heads() -> u64 {
    B * H
}

/// [B, H, T, T] tile traffic per layer of each program today (tiles of 16 KiB), from the sources:
/// fwd: P written on the lower tiles.
/// dS (tile0_tc_v4): pass 1 reads P, writes dP; pass 2 reads dP and P, writes dS (lower), writes 0 (upper).
/// dqkv (tc16_v4): pass 0 reads dS (row), pass 1 reads dS (column), pass 2 reads P.
fn today() -> (u64, u64, u64) {
    let l = lower() * heads();
    let u = upper() * heads();
    (l, 2 * l + 3 * l + u, 3 * l)
}

#[test]
fn t372a_shapes_and_bytes() {
    assert_eq!((nt(), lower(), upper()), (8, 36, 28));
    assert_eq!(lower() * heads(), 2_592);
    assert_eq!(upper() * heads(), 2_016);
    let (f, s, q) = today();
    assert_eq!((f, s, q), (2_592, 14_976, 7_776));
    // bytes per layer: fwd 42.5 MB, dS 245.4 MB, dqkv 127.4 MB
    assert_eq!(f * TILE, 42_467_328);
    assert_eq!(s * TILE, 245_366_784);
    assert_eq!(q * TILE, 127_401_984);
    // the full dS buffer [B, H, T, T] f32 = 75.5 MB of the arena (what stage B frees)
    assert_eq!(B * H * T * T * 4, 75_497_472);
}

#[test]
fn t372b_the_ds_program_is_memory_bound() {
    let (_, s, _) = today();
    let gbps = (s * TILE * LAYERS) as f64 / (DS_US * 1e-6) / 1e9;
    // 461 GB/s = 76 % of the board's 608 GB/s: the dS program moves bytes, it barely computes (1 product).
    assert!((gbps - 460.9).abs() < 0.5, "{gbps}");
    // the attention is 19.2 % of the 8-bit step
    let att = FWD_US + DS_US + DQKV_US;
    assert_eq!(att, 15_016.0);
    assert!((att / STEP_US - 0.192).abs() < 0.001);
}

#[test]
fn t372c_floor_from_the_products() {
    // one product over all heads of a layer (36 lower tile pairs x 72 heads x 64^3 x 2) = 1.36 GFLOP
    let prod = (lower() * heads() * 64 * 64 * D * 2) as f64;
    assert!((prod / 1e9 - 1.359).abs() < 0.001);
    // today 3 (fwd, two passes) + 1 (dP) + 3 (dQ, dK, dV) = 7 products
    let floor_ms = 7.0 * prod * LAYERS as f64 / (TC_TFLOPS * 1e12) * 1e3;
    assert!((floor_ms - 6.64).abs() < 0.01, "{floor_ms}");
}

#[test]
fn t372d_stages_bytes() {
    let l = lower() * heads();
    let u = upper() * heads();
    let rate = 460.9e9; // the dS program's rate today (T372b)
    let ms_step = |tiles: u64| (tiles * TILE * LAYERS) as f64 / rate * 1e3;
    // A1: no zero writes above the diagonal (nobody reads them; attn_fwd_tc already skips them for P).
    assert_eq!(u * TILE, 33_030_144);
    assert!((ms_step(u) - 0.86).abs() < 0.01);
    // A2: dP not stored between the passes, recomputed in pass 2 (+1 product): -l writes -l reads.
    assert!((ms_step(2 * l) - 2.21).abs() < 0.01);
    // A1 + A2: the dS program 14 976 -> 7 776 tiles (P twice, dS once written ... and dS read as dP is gone).
    let (_, s, _) = today();
    assert_eq!(s - u - 2 * l, 3 * l);
    // B: dS never in memory: the dot program reads P once; dqkv reads P three times (instead of dS twice + P once).
    let b_dot = l;
    let b_dqkv = 3 * l;
    let (f, _, q) = today();
    assert_eq!(b_dqkv, q);
    assert_eq!((3 * l) - b_dot, 2 * l);
    assert!((ms_step(2 * l) - 2.21).abs() < 0.01);
    // C (FlashAttention-2 style, P never stored): -f writes, -4 l reads (dot + 3 dqkv passes), +4 products.
    assert_eq!(f + b_dot + b_dqkv, 5 * l);
    // extra products: A2 +1, B +2 (instead of A2's 1), C +4 more
    let prod_ms = 1.359e9 * LAYERS as f64 / (TC_TFLOPS * 1e12) * 1e3;
    assert!((prod_ms - 0.948).abs() < 0.001);
}
