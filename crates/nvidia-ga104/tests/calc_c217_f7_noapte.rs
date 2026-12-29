//! T544 (C-217 (D), `docs/C-217_F7_RASPUNS.md` §1, predictions F7C-1…F7C-5 pushed before this test, `ccb73eb`):
//! the FlashAttention F7 plan against the night's token plan at 16 x 768, batch 6. CALCUL only: plans and launch
//! lists are built on the host, nothing is sent anywhere and nothing here has run on a board.

use gpu_compute::train::{AdamW, Recipe};
use nvidia_ga104::model_mare as mm;
use nvidia_ga104::train_step::{LOSS_SCALE_513, Plan};

const VA: u64 = nvidia_ga104::mmu::VA_BASE;
const ARENA: u64 = VA + (1 << 30);
const GUARD: u64 = VA + (256 << 30);
const MIB: f64 = (1u64 << 20) as f64;

fn token_plan(layers: usize, b: usize) -> Plan {
    let x: Vec<u32> = (0..b as u32 * 512).map(|i| (i * 7919) % 16_384).collect();
    Plan::new_tiles3(mm::arch(layers), b, 512, &x, ARENA)
        .unwrap()
        .with_mm_tile()
        .with_colsum_split()
        .with_fused_back()
        .with_fused_gelu()
        .with_fused_gelu_fwd()
        .with_fused_res_fwd()
}

#[test]
fn t544_f7_pe_planul_noptii() {
    let o = AdamW::new(&[], 1e-3, 0.9, 0.999, 1e-8, 0.1);
    let base = token_plan(16, 6);
    let night = base
        .clone()
        .with_folded_p()
        .unwrap()
        .with_dead_zones_out(GUARD)
        .unwrap();

    // F7C-1: F7 on the night's plan (P folded) is refused.
    let c1 = night.clone().with_flash();
    let ok1 = matches!(&c1, Err(e) if format!("{e:?}").contains("R-8"));
    println!(
        "T544 F7C-1 with_flash pe planul noptii: {c1:?} -> {ok1}",
        c1 = c1.as_ref().err()
    );

    // F7C-2 (a): R-3 then F7 -> R-3 dropped without a refusal.
    let a = base
        .clone()
        .with_dead_zones_out(GUARD)
        .unwrap()
        .with_flash();
    let ok2a = matches!(&a, Ok(p) if p.dead_zones().is_none());
    println!(
        "T544 F7C-2a R-3 apoi F7: {} -> {ok2a}",
        match &a {
            Ok(p) => format!("primit, dead_zones {:?}", p.dead_zones().is_some()),
            Err(e) => format!("refuzat {e:?}"),
        }
    );
    // F7C-2 (b): F7 then R-3 -> taken by the library.
    let flash = base.clone().with_flash().unwrap();
    let b = flash.clone().with_dead_zones_out(GUARD);
    let ok2b = matches!(&b, Ok(p) if p.dead_zones().is_some() && p.flash());
    println!(
        "T544 F7C-2b F7 apoi R-3: {} -> {ok2b}",
        match &b {
            Ok(p) => format!("primit, dead_zones {:?}", p.dead_zones().is_some()),
            Err(e) => format!("refuzat {e:?}"),
        }
    );

    // F7C-3: F7 alone (no R-8, no R-3) against the night.
    let d3 = flash.bytes() as i64 - night.bytes() as i64;
    let ok3 = (d3 + 437_895_168).abs() <= 1 << 20;
    println!(
        "T544 F7C-3 arena F7 {} B, noaptea {} B: {d3:+} B = {:+.1} MiB -> {ok3}",
        flash.bytes(),
        night.bytes(),
        d3 as f64 / MIB
    );

    // F7C-4: F7 + R-3 (when the library takes it) against the night.
    let (d4, ok4) = match &b {
        Ok(p) => {
            let d = p.bytes() as i64 - night.bytes() as i64;
            (Some(d), (d + 676_970_496).abs() <= 1 << 20)
        }
        Err(_) => (None, false),
    };
    println!(
        "T544 F7C-4 F7 + R-3 fata de noapte: {} -> {ok4}",
        d4.map(|d| format!("{d:+} B = {:+.1} MiB", d as f64 / MIB))
            .unwrap_or_else(|| String::from("nu se aplica"))
    );

    // F7C-5: the accumulated step (4 micro-batches) on the 16-layer F7 plan.
    let lf = flash.step_mixed_flash_accum(Recipe::AdamW513, &o, 1, LOSS_SCALE_513, 4);
    let lm = base
        .step_mixed_accum(Recipe::AdamW513, &o, 1, LOSS_SCALE_513, 4)
        .unwrap();
    let ok5 = matches!(&lf, Ok(l) if l.len() == lm.len());
    println!(
        "T544 F7C-5 lista F7 adunata pe 4: {} lansari, fara F7 {} -> {ok5}",
        lf.as_ref().map(|l| l.len()).unwrap_or(0),
        lm.len()
    );

    println!(
        "T544 rezultat: F7C-1 {ok1}, F7C-2a {ok2a}, F7C-2b {ok2b}, F7C-3 {ok3}, F7C-4 {ok4}, F7C-5 {ok5}"
    );
    // Read after the predictions (`ccb73eb`): all five DA; from now on the test keeps them.
    assert!(ok1 && ok2a && ok2b && ok3 && ok4 && ok5);
}
