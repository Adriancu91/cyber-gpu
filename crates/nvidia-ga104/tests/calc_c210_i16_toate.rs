//! T527 (CALCUL, host only; `docs/C-210_NOAPTEA2_PREDICTII.md` §3, predictions I16-1…I16-4 pushed before this test,
//! `b032239`; session 517): 16 × 768 at 6 × 4 with every saving of the night — the shared chain zones, R-3
//! (`Plan::with_dead_zones_out`) and R-8 (`Plan::with_folded_p`); "weights once" and the guard take no memory. The arena
//! savings are the library's own plans at 16 layers; the gate is `model_mare::gate` minus those savings. Nothing here
//! runs on (or simulates) the RTX 3070 Ti.

use nvidia_ga104::model_mare::{self as mm, Form, State};
use nvidia_ga104::train_step::Plan;

const VA: u64 = nvidia_ga104::mmu::VA_BASE;
const ARENA: u64 = VA + (1 << 30);
/// R-3's guard window (made up, far above everything).
const GUARD: u64 = VA + (64 << 30);
const MIB: f64 = (1u64 << 20) as f64;
/// Free VRAM before the arena (MiB): DEDUS at T516 C1 from the Z row (between the two MEASURED 7 372 / 7 474).
const FREE: u64 = 7_454;

fn plan(layers: usize) -> Plan {
    let inputs: Vec<u32> = (0..6 * 512u32).map(|i| (i * 7919) % 16_384).collect();
    Plan::new_tiles3(mm::arch(layers), 6, 512, &inputs, ARENA)
        .unwrap()
        .with_mm_tile()
        .with_colsum_split()
        .with_fused_back()
        .with_fused_gelu()
        .with_fused_gelu_fwd()
        .with_fused_res_fwd()
}

#[test]
fn t527_16x768_every_saving() {
    // The 12-layer figures of T517 / T525 first (same chain): the method reproduces them.
    let a12 = plan(12);
    let r3_12 = a12.bytes() - plan(12).with_dead_zones_out(GUARD).unwrap().bytes();
    let r8_12 = a12.bytes() - plan(12).with_folded_p().unwrap().bytes();
    assert_eq!(r3_12, 239_075_840, "R-3 at 12 = T517");
    assert_eq!(r8_12, 396_361_728, "R-8 at 12 = T525");

    let a = plan(16);
    let r3 = a.bytes() - plan(16).with_dead_zones_out(GUARD).unwrap().bytes();
    let r8 = a.bytes() - plan(16).with_folded_p().unwrap().bytes();
    let fr = plan(16)
        .with_folded_p()
        .unwrap()
        .with_dead_zones_out(GUARD)
        .unwrap();
    let rf = plan(16)
        .with_dead_zones_out(GUARD)
        .unwrap()
        .with_folded_p()
        .unwrap();
    let both = a.bytes() - fr.bytes();
    let (r3m, r8m) = (r3 as f64 / MIB, r8 as f64 / MIB);
    println!(
        "T527 16 x 768 lot 6: arena {:.4} MiB; R-3 -{r3m:.4} MiB; R-8 -{r8m:.4} MiB; impreuna -{:.4} MiB (ordinea: {})",
        a.bytes() as f64 / MIB,
        both as f64 / MIB,
        if fr == rf { "aceeasi" } else { "ALTA" }
    );
    let i16_1 = (r3m - 228.0).abs() <= 0.1;
    let i16_2 = (r8m - 504.0).abs() <= 0.1;
    let i16_3 = both == r3 + r8 && fr == rf;

    let f = Form {
        layers: 16,
        batch: 6,
        n: 4,
        shared: true,
        state: State::Board,
        p_only: false,
    };
    let (b, fit) = mm::gate(&f, FREE).unwrap();
    let total = b.total() - both;
    let margin = FREE as i64 - mm::RESERVE_MIB as i64 - total.div_ceil(1 << 20) as i64;
    let free_after = FREE as i64 - total.div_ceil(1 << 20) as i64;
    let word = if margin < 0 {
        "NU INCAPE"
    } else if (margin as u64) < mm::AT_LIMIT_MIB {
        "LA LIMITA"
    } else {
        "INCAPE"
    };
    println!(
        "T527 poarta la {FREE} MiB: zone comune {:.0} MiB ({}), cu R-3 + R-8 {:.0} MiB -> marja {margin:+} MiB peste rezerva, {word}; liber dupa arena (socotit) {free_after} MiB",
        b.total() as f64 / MIB,
        fit.word(),
        total as f64 / MIB
    );
    let i16_4 = word == "INCAPE" && (850..=1_150).contains(&margin);
    println!("T527 I16-1 {i16_1} | I16-2 {i16_2} | I16-3 {i16_3} | I16-4 {i16_4}");
    // The test checks the method (12-layer figures above) and records the predictions; a NU is written down, not hidden.
    assert!(r3 > 0 && r8 > 0 && both <= a.bytes());
}
