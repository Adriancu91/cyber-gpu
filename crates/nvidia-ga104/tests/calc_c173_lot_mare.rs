//! T439 (CALCUL, written BEFORE any code or board row): the centre's point 2 of 7 Dec 11:35 — a bigger batch on the
//! 8-bit step of #513 (`docs/C-173_LOT_MARE_PLAN.md`). The arena sizes come from today's [`Plan::bytes`] (the same
//! function the OS uses for `--lot-513 N`); the other zones and the step times are the board's MEASURED numbers of
//! os-620 (the 10:45 witness, `Cyber-hub/rezultate/os-automat/2026-12-07/ciclu-auto-20261207-1045.txt`) and of the
//! 2 Dec 8-bit rows at batch 2 / 6 (`2026-12-02/ciclu-auto-20261202-0558 / 0628 / 0808 / 0823 / 0838`). Nothing
//! here runs on (or simulates) the board; every prediction is DEDUS.

use gpu_compute::train;
use nvidia_ga104::train_step::Plan;

const HEAP: u64 = nvidia_ga104::mmu::VA_BASE + 0x100_0000;
const MIB: f64 = 1_048_576.0;
const T: usize = 512;

/// os-620 (MEASURED): VRAM free and the longest free piece before the arena, MiB.
const VRAM_FREE: f64 = 7_474.0;
/// os-620 (MEASURED): the arena the OS chose at batch 6, MiB (4 689 in the check line, 4 690 rounded up).
const ARENA6_MEASURED: f64 = 4_689.0;
/// The reserve the OS keeps (DECIZII 25 nov 11:52 / 11:55), MiB.
const RESERVE: f64 = 256.0;

/// Zones placed after the arena (MEASURED at batch 6 / batch 2 by os-620 and the notes' lines), MiB, as
/// fixed + per-sequence: q8 weights 162 + the rest 1 + 3·B; the v10 head's f16 copies 28; the head's f16 dY 16·B;
/// the -wqa pairs 3.17·B; the -cst sums 9.6 + 2.65·B; the -pmax maxima 2.44·B; the launch zone ~3.
const ZONES_FIXED: f64 = 162.0 + 1.0 + 28.0 + 9.6 + 3.0;
const ZONES_PER_SEQ: f64 = 3.0 + 16.0 + 3.17 + 2.65 + 2.44;

/// os-620 (MEASURED): the board step at batch 6, µs, and its launches.
const STEP6: f64 = 70_254.0;
const LAUNCHES: f64 = 494.0;
/// The stages that do not depend on the batch (MEASURED, os-620 profile): opt (gnorm ×2, descale, opt_step), q8
/// (the weights' int8 copies), f16 (the head table's copy).
const FIXED_KNOWN: f64 = 5_525.0 + 1_624.0 + 173.0;
/// 2 Dec 8-bit rows, same build (MEASURED): batch 2 (two rows) and batch 6 (three rows), µs, 827 launches.
const DEC2_LOT2: [f64; 2] = [40_555.0, 40_597.0];
const DEC2_LOT6: [f64; 3] = [86_800.0, 86_584.0, 86_901.0];
/// Windows / PyTorch reference, symbols per second (the hub's comparison number).
const WINDOWS: f64 = 39_115.0;

fn arena_mib(bsz: usize, p_only: bool) -> f64 {
    let inputs: Vec<u32> = (0..bsz * T)
        .map(|i| ((i * 7_919) % 16_384) as u32)
        .collect();
    let plan = if p_only {
        Plan::new_p_only_tiles3(train::M513, bsz, T, &inputs, HEAP).unwrap()
    } else {
        Plan::new_tiles3(train::M513, bsz, T, &inputs, HEAP).unwrap()
    };
    plan.bytes() as f64 / MIB
}

/// Everything the step needs at batch `b`, plus the reserve, MiB.
fn need_mib(b: usize, p_only: bool) -> f64 {
    arena_mib(b, p_only) + ZONES_FIXED + ZONES_PER_SEQ * b as f64 + RESERVE
}

fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

/// Step time at batch `b` from the batch-6 witness: the fixed part `f` stays, the rest grows with the batch.
fn step_us(b: f64, f: f64) -> f64 {
    f + (STEP6 - f) * b / 6.0
}

fn tok_s(b: f64, us: f64) -> f64 {
    b * T as f64 / (us / 1e6)
}

#[test]
fn t439a_arena_matches_the_board() {
    let a6 = arena_mib(6, false);
    assert!((a6 - ARENA6_MEASURED).abs() < 1.0, "{a6}");
    // Per sequence: 532.05 MiB with P kept per layer, 400.0 MiB with one shared P (rebuilt in the backward pass).
    let per = (arena_mib(12, false) - a6) / 6.0;
    let per_p = (arena_mib(12, true) - arena_mib(6, true)) / 6.0;
    assert!((531.5..532.5).contains(&per), "{per}");
    assert!((399.5..400.5).contains(&per_p), "{per_p}");
    // The saving is (L - 1)·H·T²·4 B per sequence = 11 · 12 · 512² · 4 B = 132 MiB.
    assert!(((per - per_p) - 132.0).abs() < 0.5);
    // The fixed part = w, g, m, v in f32 = 16 B per parameter (98 032 128) = 1 496 MiB.
    let fixed = a6 - 6.0 * per;
    assert!((fixed - 16.0 * 98_032_128.0 / MIB).abs() < 1.0, "{fixed}");
}

#[test]
fn t439b_what_fits_in_8_gib() {
    // Batch 6 today: ~5.06 GiB used of 8 GiB (62 %), not "under a third"; ~2.16 GiB left above the reserve.
    let used6 = need_mib(6, false) - RESERVE;
    assert!((5_050.0..5_070.0).contains(&used6), "{used6}");
    assert!((0.61..0.63).contains(&(used6 / 8_192.0)));
    // Today's path: batch 9 fits, 10 does not (75 MiB short).
    assert!(need_mib(9, false) <= VRAM_FREE);
    assert!(need_mib(10, false) > VRAM_FREE);
    assert!((60.0..90.0).contains(&(need_mib(10, false) - VRAM_FREE)));
    // With P rebuilt in the backward pass (same bits, one shared buffer): batch 12 fits with ~390 MiB to spare, 13 not.
    assert!(need_mib(12, true) <= VRAM_FREE);
    assert!((370.0..410.0).contains(&(VRAM_FREE - need_mib(12, true))));
    assert!(need_mib(13, true) > VRAM_FREE);
}

#[test]
fn t439c_fixed_part_of_the_step() {
    // 2 Dec: batch 2 → 6 added 46.2 ms for 4 sequences; the fixed part was ~17.5 ms = ~20 % of the batch-6 step.
    let (t2, t6) = (mean(&DEC2_LOT2), mean(&DEC2_LOT6));
    let per = (t6 - t2) / 4.0;
    let f = t2 - 2.0 * per;
    assert!((11_500.0..11_600.0).contains(&per), "{per}");
    assert!((17_400.0..17_600.0).contains(&f), "{f}");
    let frac = f / t6;
    assert!((0.20..0.205).contains(&frac), "{frac}");
    // Today: at least the known fixed stages (10.4 %), at most the same fraction as 2 Dec (20.2 %).
    let lo = FIXED_KNOWN;
    let hi = frac * STEP6;
    assert!((lo / STEP6 - 0.104).abs() < 0.001);
    assert!((14_100.0..14_250.0).contains(&hi), "{hi}");
    // Per launch, the high end means ~14 µs not shared by the batch on top of the known stages.
    assert!(((hi - lo) / LAUNCHES - 14.0).abs() < 0.5);
}

#[test]
fn t439d_predictions() {
    let (lo, hi) = (FIXED_KNOWN, 0.2017 * STEP6);
    let w = tok_s(6.0, STEP6);
    assert!((43_700.0..43_750.0).contains(&w));
    // L8 (today's path): +2.7 ... +5.3 %.
    let g8 = (
        tok_s(8.0, step_us(8.0, lo)) / w - 1.0,
        tok_s(8.0, step_us(8.0, hi)) / w - 1.0,
    );
    assert!(
        (0.026..0.028).contains(&g8.0) && (0.052..0.054).contains(&g8.1),
        "{g8:?}"
    );
    // L9 (today's path, the largest that fits): +3.6 ... +7.2 %, i.e. 115.8 ... 119.9 % of Windows.
    let s9 = (step_us(9.0, lo), step_us(9.0, hi));
    assert!(
        (101_700.0..101_750.0).contains(&s9.0) && (98_250.0..98_350.0).contains(&s9.1),
        "{s9:?}"
    );
    let g9 = (tok_s(9.0, s9.0) / w - 1.0, tok_s(9.0, s9.1) / w - 1.0);
    assert!(
        (0.035..0.037).contains(&g9.0) && (0.071..0.073).contains(&g9.1),
        "{g9:?}"
    );
    let win9 = (tok_s(9.0, s9.0) / WINDOWS, tok_s(9.0, s9.1) / WINDOWS);
    assert!(
        (1.157..1.159).contains(&win9.0) && (1.198..1.200).contains(&win9.1),
        "{win9:?}"
    );
    // L12 (P rebuilt): + R = 11 of 12 layers × attn_fwd_tc at batch 12 (2 × 3 135 µs) × 0.51 ... 1.0 → 2.9 ... 5.8 ms.
    let attn12 = 2.0 * 3_135.0 * 11.0 / 12.0;
    let r = (0.51 * attn12, attn12);
    assert!(
        (2_900.0..2_950.0).contains(&r.0) && (5_700.0..5_760.0).contains(&r.1),
        "{r:?}"
    );
    let best = step_us(12.0, hi) + r.0;
    let worst = step_us(12.0, lo) + r.1;
    let g12 = (tok_s(12.0, worst) / w - 1.0, tok_s(12.0, best) / w - 1.0);
    assert!(
        (0.010..0.012).contains(&g12.0) && (0.086..0.088).contains(&g12.1),
        "{g12:?}"
    );
    // Against today's accumulation (lot 6 × 2, MEASURED +2.42 %): batch 12 in one pass drops the vadd and the second
    // weight copies but pays the P rebuild → the band straddles it (ahead unless R is high and the fixed part small).
    assert!(g12.1 > 0.0242 && g12.0 < 0.0242);
}

#[test]
fn t439e_recipe_rows() {
    // The lab recipe = 96 rows per optimizer step; accumulation only in powers of 2 (T414 A6).
    let ok = |b: usize| 96 % b == 0 && (96 / b).is_power_of_two();
    assert!(ok(6) && ok(12) && ok(3));
    assert!(!ok(8) && !ok(9) && !ok(10));
}
