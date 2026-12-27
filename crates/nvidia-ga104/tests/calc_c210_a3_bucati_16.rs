//! T534 (CALCUL, host only; `docs/C-210_A3_PREDICTIE.md` §4, predictions A3-1…A3-9 and A3-C1…A3-C3 pushed before
//! this test, `146a9b6`; session 529): the OS request `2ea6c31` (P6-641, A3) runs the night's row at 16 × 768 on the
//! patch phase (`--faza-bucati --mareste-16`). From the library's own plans: (C1) R-3 on the patch plan at 16 layers
//! against 12; (C2) the OS gate on the patch phase = `model_mare::budget(16, 6, 4, shared)` minus R-3 of the patch plan
//! (R-8 = 0 there: P stays whole), at the MEASURED 7 474 MiB; (C3) the free VRAM after the arena on the patch phase,
//! from P626's MEASURED 4 786 MiB minus the library's difference 12 → 16 (patch arena + `acc` + zones). Nothing here
//! runs on (or simulates) the RTX 3070 Ti.

use nvidia_ga104::grad_accum::Accum;
use nvidia_ga104::model_mare as mm;
use nvidia_ga104::train_step::Plan;

const VA: u64 = nvidia_ga104::mmu::VA_BASE;
const ARENA: u64 = VA + (1 << 30);
/// R-3's guard window (made up, far above everything).
const GUARD: u64 = VA + (64 << 30);
const MIB: f64 = (1u64 << 20) as f64;
/// The patch phase of the night: batch 6, T = 128, k = 4 windows per sequence, n = 4 micro-batches.
const BATCH: usize = 6;
const T: usize = 128;
const K: usize = 4;
const N: usize = 4;
/// MEASURED: free VRAM after the arena on P626's patch phase (12 × 768, `cand-834m`).
const P626_FREE_AFTER: i64 = 4_786;

fn patch_plan(layers: usize) -> Plan {
    let w: Vec<u32> = (0..BATCH * (T + 1) * K)
        .map(|i| ((i * 7919) % 16_384) as u32)
        .collect();
    Plan::new_patches_resident_tiles3(mm::arch(layers), BATCH, T, K, &w, ARENA)
        .unwrap()
        .with_colsum_split()
        .with_fused_back()
        .with_fused_gelu()
        .with_fused_gelu_fwd()
        .with_fused_res_fwd()
}

/// Arena after R-3, `acc`, the budget's zones: what the patch phase holds, bytes.
fn patch_hold(layers: usize) -> (u64, u64, u64, u64) {
    let p = patch_plan(layers);
    let r = p.clone().with_dead_zones_out(GUARD).unwrap();
    let acc = Accum::new(&p, N).unwrap().extra_bytes();
    let zones = mm::budget(mm::arch(layers), BATCH, N, true).unwrap().zones;
    (p.bytes() - r.bytes(), r.bytes(), acc, zones)
}

fn flops_per_token(layers: f64, ctx: f64) -> f64 {
    let (e, v) = (768.0, 16_384.0);
    6.0 * (layers * 12.0 * e * e + v * e) + 12.0 * layers * ctx * e
}

#[test]
fn t534_a3_patch_phase_16() {
    let (r3_12, ar12, acc12, z12) = patch_hold(12);
    let (r3_16, ar16, acc16, z16) = patch_hold(16);
    println!(
        "T534 bucati 12: arena dupa R-3 {:.4} MiB, R-3 -{:.4} MiB, acc {:.4} MiB, zone {:.4} MiB",
        ar12 as f64 / MIB,
        r3_12 as f64 / MIB,
        acc12 as f64 / MIB,
        z12 as f64 / MIB
    );
    println!(
        "T534 bucati 16: arena dupa R-3 {:.4} MiB, R-3 -{:.4} MiB, acc {:.4} MiB, zone {:.4} MiB",
        ar16 as f64 / MIB,
        r3_16 as f64 / MIB,
        acc16 as f64 / MIB,
        z16 as f64 / MIB
    );
    // C1: the two R-3 zones (dlogits + dwide) do not depend on the layers.
    let c1 = r3_16 == r3_12 && (r3_16 as f64 / MIB - 57.0).abs() < 0.01;

    // C2: the OS gate on the patch phase (e25 A3 §3): budget on tokens, minus R-3 of the patch plan, R-8 = 0.
    let b = mm::budget(mm::arch(16), BATCH, N, true).unwrap();
    let total = b.total() - r3_16;
    let free = mm::VRAM_FREE_MEASURED_MIB;
    let margin = free as i64 - mm::RESERVE_MIB as i64 - total.div_ceil(1 << 20) as i64;
    let word = if margin < 0 {
        "NU INCAPE"
    } else if (margin as u64) < mm::AT_LIMIT_MIB {
        "LA LIMITA"
    } else {
        "INCAPE"
    };
    println!(
        "T534 poarta pe bucati la {free} MiB: budget {:.0} MiB - R-3 bucati {:.0} MiB = {:.0} MiB -> marja {margin:+} MiB, {word}",
        b.total() as f64 / MIB,
        r3_16 as f64 / MIB,
        total as f64 / MIB
    );
    let c2 = word == "LA LIMITA" && (250..=470).contains(&margin);

    // C3: free after the arena on the patch phase, from P626's measured figure.
    let d = (ar16 + acc16 + z16) - (ar12 + acc12 + z12);
    let free_after = P626_FREE_AFTER - (d as f64 / MIB).ceil() as i64;
    println!(
        "T534 liber dupa arena pe bucati la 16: {P626_FREE_AFTER} - {:.1} MiB (arena {:.1} + acc {:.1} + zone {:.1}) = {free_after} MiB",
        d as f64 / MIB,
        (ar16 - ar12) as f64 / MIB,
        (acc16 - acc12) as f64 / MIB,
        (z16 - z12) as f64 / MIB
    );
    let c3 = (3_900..=4_350).contains(&free_after);

    // A3-7's arithmetic: flops per token at T = 128, 16 against 12 layers, on P626's 88.4 ms.
    let ratio = flops_per_token(16.0, T as f64) / flops_per_token(12.0, T as f64);
    println!(
        "T534 pasul pe bucati: raportul aritmeticii {ratio:.4} -> {:.1} ms (din 88,4)",
        88.4 * ratio
    );
    println!("T534 A3-C1 {c1} | A3-C2 {c2} | A3-C3 {c3}");
    // The test checks the method; a NU is written down in the doc, not hidden.
    assert!(r3_16 > 0 && ar16 > ar12 && acc16 > acc12);
    assert!(c1, "A3-C1: R-3 pe bucati la 16 = la 12");
}
