//! T454 (CALCUL on MEASURED board numbers, written BEFORE any F7 number from the board: os-629 had not run when this was
//! pushed): C-173 F — the time model of the attention recalibrated on the four restructurings already measured, as the
//! hub's command centre asked on 8 Dec 2026 00:20 ("two attention predictions wrong in the same direction: recalibrate
//! the attention's time model on these numbers before FlashAttention"). Plan and verdicts: `docs/C-173_ATENTIA_PROPRIE_PLAN.md`
//! §25. The original F-6 / F-7 bands (§13.4, T440) stay as they were written; this adds F-6' / F-7', judged too.
//!
//! MEASURED inputs: os-576 (4 Dec, dS v4 / v5 / v6, `docs/C-157_OS576.md`, T380), os-624 (7 Dec, witness / F1 / D1, T452),
//! os-620 (7 Dec, lot 6 / 8 / 9: the step's fixed part and its part per sequence, T444). Byte counts = CALCUL from the
//! shapes (#513: B 6, H 12, T 512, d 64, 12 layers) and the programs' headers in `tools/nak/`. Every effect = DEDUS.
//! Nothing here runs on (or simulates) the board.

const MS_PER_GB_PEAK: f64 = 1.0 / 0.608; // 608 GB/s, the RTX 3070 Ti's nominal memory speed
const LAYERS: f64 = 12.0;
const GB: f64 = 1e9;

/// One lower-triangle (kt <= rt) set of 64 x 64 tiles of one layer at lot 6 (72 heads x 36 tiles), bytes per element.
fn lower(elem: f64) -> f64 {
    72.0 * 36.0 * 64.0 * 64.0 * elem
}
/// [B T, C] f32 of one layer at lot 6 (att, O, dO, ...).
fn btc() -> f64 {
    6.0 * 512.0 * 768.0 * 4.0
}
fn gb_step(bytes_per_layer: f64) -> f64 {
    bytes_per_layer * LAYERS / GB
}

/// MEASURED (os-624 witness, µs over 12 layers): forward, dS (v5), dQKV (tc16_v4); and D1's dQKV (reading f16 dS).
const FWD: f64 = 3_145.0;
const DS_V5: f64 = 5_856.0;
const DQKV: f64 = 5_459.0;
const DQKV_D1: f64 = 5_560.0;
const STEP6: f64 = 70_338.0;
/// MEASURED (os-576): dS v4 / v5 / v6.
const DS4: f64 = 6_363.0;
const DS5_576: f64 = 5_851.0;
const DS6: f64 = 6_987.0;
/// MEASURED (os-624): F1's forward and D1's dS.
const FWD_F1: f64 = 4_866.0;
const DS_D1: f64 = 5_856.0 + 501.0;
/// MEASURED (os-620, T444): step(b) = fixed + b * per_seq, µs.
const FIXED: f64 = 11_170.0;
const PER_SEQ: f64 = 9_880.0;

/// The four restructurings, as (DRAM bytes removed per step in GB, products added per step, measured change in µs, the
/// midpoint the old model predicted in µs). Products are counted over the 12 layers (one = one 64 x 64 x 64 product on
/// every lower tile of every layer).
fn deltas() -> [(&'static str, f64, f64, f64, f64); 4] {
    [
        // A1: dS v5 = v4 without the zeros right of the diagonal tile (33 MB per layer) — a pure removal of writes.
        (
            "A1",
            gb_step(lower(4.0) * 64.0 / 36.0 - lower(4.0)),
            0.0,
            DS5_576 - DS4,
            -600.0,
        ),
        // A2: dP never written nor re-read (85 MB per layer), one product more.
        ("A2", gb_step(2.0 * lower(4.0)), 1.0, DS6 - DS5_576, -800.0),
        // F1: S written in pass 1 and re-read in pass 2 (85 MB per layer more), one product less.
        ("F1", -gb_step(2.0 * lower(4.0)), -1.0, FWD_F1 - FWD, -650.0),
        // D1: dS written in f16 (21 MB less written per layer, 64-bit stores, a buffer barrier) + read in f16
        // by two passes of dQKV (42.5 MB less read per layer).
        (
            "D1",
            gb_step(lower(2.0) + 2.0 * lower(2.0)),
            0.0,
            (DS_D1 - DS_V5) + (DQKV_D1 - DQKV),
            -700.0,
        ),
    ]
}

#[test]
fn t454a_no_linear_model_fits_the_four() {
    let d = deltas();
    // A1 alone (the only pure removal) gives the rate of a removed write: ~1.29 ms per GB = ~78 % of the peak's 1.64.
    let a1_rate = -d[0].3 / d[0].1 / 1e3;
    assert!((1.25..1.33).contains(&a1_rate), "{a1_rate}");
    assert!(a1_rate < MS_PER_GB_PEAK);
    // A2 and F1 are exact opposites in (bytes, products), yet BOTH got slower: no t = a * GB + b * products fits them
    // (it would need +1 136 = -(+1 721)). So the time of the attention programs is not set by bytes and products alone:
    // what costs is changing how a block works (passes, barriers, store widths), measured below as the "miss".
    assert!((d[1].1 + d[2].1).abs() < 1e-9 && (d[1].2 + d[2].2).abs() < 1e-9);
    assert!(d[1].3 > 0.0 && d[2].3 > 0.0);
    // D1 removed bytes and still got slower (+0.60 ms over its two programs).
    assert!(d[3].1 > 0.7 && d[3].3 > 500.0, "{:?}", d[3]);
}

#[test]
fn t454b_the_old_model_was_optimistic_on_every_restructuring() {
    // Miss = measured - predicted midpoint. A1 (no restructuring) within +0.09 ms; the three restructurings
    // +1.25 ... +2.37 ms each, always in the same direction (slower than predicted).
    let d = deltas();
    let miss: Vec<f64> = d.iter().map(|x| x.3 - x.4).collect();
    assert!(miss[0].abs() < 100.0, "{miss:?}");
    for m in &miss[1..] {
        assert!((1_200.0..2_400.0).contains(m), "{miss:?}");
    }
}

/// F7 per program (µs over 12 layers, lot 6), low / high end, by analogy with the measured programs (§25.2).
fn f7_programs() -> [(&'static str, f64, f64); 4] {
    let a1_rate = 1.29e3; // µs per GB, a removed DRAM write/read (A1)
    // attn_fwd_fa: today's forward without the P write (42.5 MB per layer, removed as at A1) and without pass 2's S
    // (F1: worth ~0); + the O rescale and 128 registers: 0 ... +0.45 ms; at best the single pass halves the K loads
    // (-0.5 ms more).
    let p_write = gb_step(lower(4.0)) * a1_rate;
    let fwd = (FWD - p_write - 500.0, FWD - p_write + 450.0);
    // attn_dsum: reads O and dO (2 x [B T, C] f32 per layer), at the A1 rate ... the peak + 12 launches (10 µs each).
    let dsum_gb = gb_step(2.0 * btc());
    let dsum = (
        dsum_gb * MS_PER_GB_PEAK * 1e3 * 0.95,
        dsum_gb * a1_rate + 120.0 + 100.0,
    );
    // attn_back_kv_fa replaces dS (v5) + the dK, dV passes of tc16_v4 (2/3 of dQKV). DRAM removed per layer: P read twice
    // by dS + once by the dV pass, dP written and re-read, dS f32 written and re-read by the dK pass; added: dS in f16
    // (21 MB written). Removed at the A1 rate; then the restructuring miss (0 ... +2.37 ms, T454b) and D1's f16 stores
    // without its barrier (0 ... +0.5 ms) on the high end only.
    let today = DS_V5 + DQKV * 2.0 / 3.0;
    let removed =
        gb_step(3.0 * lower(4.0) + 2.0 * lower(4.0) + lower(4.0) + lower(4.0) - lower(2.0));
    let kv_lo = today - removed * a1_rate;
    let kv = (kv_lo, kv_lo + 2_370.0 + 500.0);
    // dQ pass (-DDQ_ONLY) = pass 0 of D1's dQKV (which already read f16): a third of 5.560 ms, +0 ... +0.15 alone.
    let dq = (DQKV_D1 / 3.0, DQKV_D1 / 3.0 + 150.0);
    [
        ("attn_fwd_fa", fwd.0, fwd.1),
        ("attn_dsum", dsum.0, dsum.1),
        ("attn_back_kv_fa", kv.0, kv.1),
        ("dq (tc16 -DH16 -DDQ_ONLY)", dq.0, dq.1),
    ]
}

fn f7_total() -> (f64, f64) {
    f7_programs()
        .iter()
        .fold((0.0, 0.0), |a, p| (a.0 + p.1, a.1 + p.2))
}

#[test]
fn t454c_f6_prime_per_program_and_total() {
    let p = f7_programs();
    let near = |v: f64, lo: f64, hi: f64| (lo..hi).contains(&v);
    assert!(
        near(p[0].1, 1_960.0, 2_020.0) && near(p[0].2, 2_910.0, 2_970.0),
        "{:?}",
        p[0]
    );
    assert!(
        near(p[1].1, 340.0, 360.0) && near(p[1].2, 500.0, 520.0),
        "{:?}",
        p[1]
    );
    assert!(
        near(p[2].1, 5_200.0, 5_250.0) && near(p[2].2, 8_070.0, 8_120.0),
        "{:?}",
        p[2]
    );
    assert!(
        near(p[3].1, 1_850.0, 1_860.0) && near(p[3].2, 2_000.0, 2_010.0),
        "{:?}",
        p[3]
    );
    let (lo, hi) = f7_total();
    let today = FWD + DS_V5 + DQKV;
    assert_eq!(today, 14_460.0);
    // F-6': the attention 14.46 -> 9.4 ... 13.5 ms (the old F-6: 7.7 ... 12.2), the step at lot 6 70.34 -> 65.3 ... 69.4 ms
    // (the old F-6: 63.5 ... 68.0): the gain -0.9 ... -5.0 ms instead of -2.2 ... -6.7.
    assert!(
        near(lo, 9_390.0, 9_450.0) && near(hi, 13_520.0, 13_580.0),
        "{lo} {hi}"
    );
    let step = (STEP6 - (today - lo), STEP6 - (today - hi));
    assert!(
        near(step.0, 65_250.0, 65_350.0) && near(step.1, 69_380.0, 69_460.0),
        "{step:?}"
    );
    // The decision line of §13.4 (gain >= 1.0 ms -> default) sits inside the band, near its slow end.
    assert!(today - hi < 1_000.0 && today - lo > 1_000.0);
}

#[test]
fn t454d_f7_prime_batch_12() {
    // os-620's line: step(b) = 11.17 + 9.88 b ms; F7 takes (today - F7) / 6 off every sequence.
    let (lo, hi) = f7_total();
    let today = FWD + DS_V5 + DQKV;
    let s12 = |att: f64| FIXED + 12.0 * (PER_SEQ - (today - att) / 6.0);
    let (best, worst) = (s12(lo), s12(hi));
    assert!((119_600.0..119_800.0).contains(&best), "{best}");
    assert!((127_850.0..127_950.0).contains(&worst), "{worst}");
    let tok = |b: f64, us: f64| b * 512.0 / (us / 1e6);
    let w6 = tok(6.0, STEP6);
    let g = (tok(12.0, worst) / w6 - 1.0, tok(12.0, best) / w6 - 1.0);
    // F-7': lot 12 = 119.6 ... 127.9 ms, +10.0 ... +17.6 % symbols per second over the lot-6 witness (the old F-7: +9.2 ... +24.5 %).
    assert!(
        (0.097..0.101).contains(&g.0) && (0.174..0.178).contains(&g.1),
        "{g:?}"
    );
}
