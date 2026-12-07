//! T440 (CALCUL, written BEFORE any code of the programs): C-173 F — FlashAttention in full, approved by Adrian on
//! 7 Dec 2026 13:15 ("Da flash", hub `DECIZII.md` / `COMENZI.md`): the attention's numbers may differ from today's
//! within the oracle's tolerances (compared with PyTorch on Windows), for −1…−5 ms per step and ~1 GB of VRAM for the
//! bigger batch. Plan and predictions: `docs/C-173_ATENTIA_PROPRIE_PLAN.md` §13. The times are os-620's MEASURED
//! profile (the 10:45 witness, `--pas-q8`, lot 6) and T436's per-product cost; the arena sizes are today's
//! [`Plan::bytes`]; every effect below is DEDUS. Nothing here runs on (or simulates) the board.

use gpu_compute::train;
use nvidia_ga104::train_step::Plan;

const HEAP: u64 = nvidia_ga104::mmu::VA_BASE + 0x100_0000;
const MIB: f64 = 1_048_576.0;
const T: usize = 512;
const H: usize = 12;
const LAYERS: usize = 12;
const C: usize = 768;

/// os-620 witness (MEASURED), µs over the 12 layers.
const FWD_US: f64 = 3_135.0;
const DS_US: f64 = 5_856.0;
const DQKV_US: f64 = 5_428.0;
const STEP6: f64 = 70_254.0;
/// os-620 (MEASURED): VRAM free before the arena; the OS's reserve; the zones after the arena (T439).
const VRAM_FREE: f64 = 7_474.0;
const RESERVE: f64 = 256.0;
const ZONES_FIXED: f64 = 162.0 + 1.0 + 28.0 + 9.6 + 3.0;
const ZONES_PER_SEQ: f64 = 3.0 + 16.0 + 3.17 + 2.65 + 2.44;
/// T439c: the part of the step that does not grow with the batch, low / high end (µs).
const FIXED_LO: f64 = 5_525.0 + 1_624.0 + 173.0;
const FIXED_HI: f64 = 0.2017 * STEP6;
const MEM_GBPS: f64 = 608.0;

fn att6() -> f64 {
    FWD_US + DS_US + DQKV_US
}

/// One product of the attention over the 12 layers at lot 6 (T436a: the forward program's rate, 15.6 TFLOP/s) and at
/// 11 TFLOP/s (the slow end used in §10.2 for programs with more registers / one block per SM).
fn product_us() -> (f64, f64) {
    let fast = FWD_US / 3.0;
    (fast, fast * 15.6 / 11.0)
}

/// Bytes of the lower-triangle (kt ≤ rt) 64 × 64 tiles of one layer, `elem` bytes per element, at batch `b`.
fn lower_tiles_bytes(b: usize, elem: usize) -> f64 {
    let nt = T / 64;
    (nt * (nt + 1) / 2 * b * H * 64 * 64 * elem) as f64
}

fn arena_today(b: usize) -> f64 {
    let inputs: Vec<u32> = (0..b * T).map(|i| ((i * 7_919) % 16_384) as u32).collect();
    Plan::new_tiles3(train::M513, b, T, &inputs, HEAP)
        .unwrap()
        .bytes() as f64
        / MIB
}

/// F (variant F7, §13.2): no P per layer, the dS buffer in f16 (half of today's f32), + the row log-sum-exp of every
/// layer (B·H·T f32 per layer) and one D buffer (B·H·T f32, shared by the layers).
fn arena_flash(b: usize) -> f64 {
    let p = (LAYERS * b * H * T * T * 4) as f64;
    let ds_half = (b * H * T * T * 2) as f64;
    let lse = (LAYERS * b * H * T * 4) as f64;
    let d = (b * H * T * 4) as f64;
    arena_today(b) - (p + ds_half - lse - d) / MIB
}

fn need(arena: f64, b: usize) -> f64 {
    arena + ZONES_FIXED + ZONES_PER_SEQ * b as f64 + RESERVE
}

fn tok_s(b: f64, us: f64) -> f64 {
    b * T as f64 / (us / 1e6)
}

/// The F7 attention at lot 6 over the 12 layers (µs), low / high end.
fn flash6() -> (f64, f64) {
    let (pf, ps) = product_us();
    // forward: 2 products (S, P·V), the O rescaling in registers (+0 … +5 %); no P written.
    let fwd = (2.0 * pf, 2.0 * ps * 1.05);
    // dK dV per key tile: 4 products (S again, Pᵀ·dO, dP = dO·Vᵀ, dSᵀ·Q) + dS written once in f16 (lower tiles).
    let ds_w = lower_tiles_bytes(6, 2) * LAYERS as f64 / (MEM_GBPS * 1e9) * 1e6;
    let kv = (4.0 * pf, 4.0 * ps + ds_w);
    // dQ = dS·K reading the f16 dS: 1 product, at the rate of today's dQKV program per product at worst
    // (5 428 / 3 = 1 809 µs: it waits on memory), plus the dS read at full memory speed.
    let dq = (pf, DQKV_US / 3.0 + ds_w);
    // D = Σ_e dO∘O per row: reads dO and O (B·T·C f32 each) per layer, + 12 launches.
    let d_bytes = (6 * T * C * 4 * 2 * LAYERS) as f64;
    let d = (
        d_bytes / (MEM_GBPS * 1e9) * 1e6,
        d_bytes / (MEM_GBPS * 1e9) * 1e6 + 12.0 * 10.0,
    );
    (fwd.0 + kv.0 + dq.0 + d.0, fwd.1 + kv.1 + dq.1 + d.1)
}

#[test]
fn t440a_products_and_variants() {
    let (pf, ps) = product_us();
    assert!(
        (pf - 1_045.0).abs() < 0.5 && (ps - 1_482.0).abs() < 1.0,
        "{pf} {ps}"
    );
    // Today: 7 products (fwd 3, dS 1, dQKV 3) in 14.42 ms; P (f32) and dS (f32) through the memory.
    assert_eq!(att6(), 14_419.0);
    // F9 = FlashAttention-2 as published (no atomics): fwd 2 + dK dV 4 + dQ 3 (S, dP, dS·K recomputed) = 9 products.
    // F7 (chosen) = fwd 2 + dK dV 4 + dQ 1 (dS written once in f16 by the dK dV program) = 7 products.
    let f9 = (9.0 * pf, 9.0 * ps);
    let (f7_lo, f7_hi) = flash6();
    assert!((7_600.0..7_700.0).contains(&f7_lo), "{f7_lo}");
    assert!((12_150.0..12_200.0).contains(&f7_hi), "{f7_hi}");
    // F7 beats F9 at both ends (F9: 9.4 … 13.3 ms): the 2 extra products cost more than the f16 dS round trip (≤ 0.84 ms).
    let ds_rt = 2.0 * lower_tiles_bytes(6, 2) * LAYERS as f64 / (MEM_GBPS * 1e9) * 1e6;
    assert!((830.0..850.0).contains(&ds_rt), "{ds_rt}");
    assert!(2.0 * pf > ds_rt);
    assert!(f7_hi < f9.1 && f7_lo < f9.0);
    // The gain on the step at lot 6: −2.2 … −6.7 ms (today 14.42 → 7.7 … 12.2 ms).
    let gain = (att6() - f7_hi, att6() - f7_lo);
    assert!((2_200.0..2_300.0).contains(&gain.0), "{gain:?}");
    assert!((6_700.0..6_760.0).contains(&gain.1), "{gain:?}");
}

#[test]
fn t440b_memory_and_the_biggest_batch() {
    // Per sequence: today 532.05 MiB; F7 removes P (12 layers × 12 MiB = 144) and half of dS (6), adds the
    // log-sum-exp (0.28 MiB) and D (0.02 MiB) → ~382.3 MiB per sequence.
    let per_today = (arena_today(12) - arena_today(6)) / 6.0;
    let per_flash = (arena_flash(12) - arena_flash(6)) / 6.0;
    assert!((531.5..532.5).contains(&per_today));
    assert!((382.0..382.6).contains(&per_flash), "{per_flash}");
    // At lot 6: ~0.9 GiB freed (906 MiB of P, 36 of dS).
    let freed6 = arena_today(6) - arena_flash(6);
    assert!((895.0..900.0).contains(&freed6), "{freed6}");
    // The biggest batch in 7 474 MiB: 13 (~190 MiB to spare; lot 14 is ~220 MiB short). Lot 12 fits with ~600 MiB to spare — without
    // the "P rebuilt" code of C-173_LOT_MARE_PLAN.md §5 step 2 (F supersedes it).
    assert!(need(arena_flash(12), 12) <= VRAM_FREE);
    let spare12 = VRAM_FREE - need(arena_flash(12), 12);
    assert!((590.0..615.0).contains(&spare12), "{spare12}");
    assert!(need(arena_flash(13), 13) <= VRAM_FREE);
    assert!(need(arena_flash(14), 14) > VRAM_FREE);
}

#[test]
fn t440c_step_predictions() {
    let w6 = tok_s(6.0, STEP6);
    let (f_lo, f_hi) = flash6();
    // Lot 6 with F7: the step 70.25 → 63.5 … 68.0 ms (+3.3 … +10.6 % symbols per second, 115 … 124 % of Windows).
    let s6 = (STEP6 - (att6() - f_lo), STEP6 - (att6() - f_hi));
    assert!((63_400.0..63_550.0).contains(&s6.0), "{s6:?}");
    assert!((67_950.0..68_100.0).contains(&s6.1), "{s6:?}");
    let g6 = (tok_s(6.0, s6.1) / w6 - 1.0, tok_s(6.0, s6.0) / w6 - 1.0);
    assert!(
        (0.032..0.034).contains(&g6.0) && (0.105..0.107).contains(&g6.1),
        "{g6:?}"
    );
    // Lot 12 with F7 (one pass, no accumulation): the fixed part stays, the rest (attention included) doubles →
    // 112.9 … 128.7 ms, +9.2 … +24.5 % (122 … 139 % of Windows).
    let s12 = |fixed: f64, att: f64| fixed + 2.0 * (STEP6 - fixed - att6() + att);
    let best = s12(FIXED_HI, f_lo);
    let worst = s12(FIXED_LO, f_hi);
    let g12 = (tok_s(12.0, worst) / w6 - 1.0, tok_s(12.0, best) / w6 - 1.0);
    assert!(
        (0.090..0.093).contains(&g12.0) && (0.243..0.246).contains(&g12.1),
        "{g12:?}"
    );
}
