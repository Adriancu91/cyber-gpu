//! T552 (C-216, proba-24 a patra pe OS `e4c4413` / `cand-908e`, P6-680; `docs/C-216_PROBA24_A_PATRA_VERDICT.md` §3–§4,
//! predictions T552-1…T552-8 pushed before this test, `87a0506`). CALCUL only, host arithmetic with the library:
//! (a) the token-phase staging of one batch against the number of its distinct ids — checked on today's MEASURED
//! stagings of the 24-layer probe (3 × 512), then on the night's shape (16 layers, 6 × 512, 4 micro-batches) to find
//! from how many distinct ids a micro-batch passes the night's old spacing; (b) the forms table at 24 × 768 3 × 8 on
//! today's MEASURED free memory. Nothing here runs on (or simulates) the board.

use gpu_compute::train::{AdamW, Recipe};
use nvidia_ga104::batch_ram;
use nvidia_ga104::model_mare as mm;
use nvidia_ga104::q8_train as qt;
use nvidia_ga104::train_step::{self as ts, MixedLaunch, Plan};
use nvidia_ga104::v10_head as vh;

const VA: u64 = nvidia_ga104::mmu::VA_BASE;
const ARENA: u64 = VA + (1 << 30);
const GUARD: u64 = VA + (256 << 30);
const MIB: u64 = 1 << 20;
/// MEASURED on `cand-908e` (30 Dec, row 2: 24 × 768, token phase, 3 × 512 × 8): `VRAM liber` before the arena, the
/// free memory after it, the gate's margin.
const FREE_8: i64 = 7_473;
const RESERVE: i64 = 256;
const FREE_AFTER_24: i64 = 1_079;
const MARGIN_24: i64 = 832;
const TAB: u64 = 16_384 * 768 * 4;

fn up_mib(x: u64) -> u64 {
    x.div_ceil(1 << 20) << 20
}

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

/// The staging of one token batch of `plan`'s shape whose inputs use exactly `c` distinct ids.
fn staging_with(plan: &Plan, c: usize) -> (u64, u64) {
    let rows = plan.batch * plan.len;
    let x: Vec<u32> = (0..rows).map(|i| (i % c) as u32).collect();
    let y = vec![0u32; rows];
    let v = batch_ram::via_ram(&plan.rebatch(&x).unwrap(), &x, &y, 0).unwrap();
    (v.staging.len() as u64, (v.loss_at.0 + v.loss_at.1) as u64)
}

fn da(b: bool) -> &'static str {
    if b { "DA" } else { "NU" }
}

#[test]
fn t552_staging_against_distinct_ids_and_the_night() {
    // T552-1: today's MEASURED stagings of the 24-layer probe, token phase, 3 × 512 (report 0124, steps 1258-1269).
    let p24 = token_plan(24, 3).resident().unwrap();
    let seen: [(usize, u64, u64); 6] = [
        (469, 28_928, 28_672),
        (762, 30_976, 30_720),
        (820, 31_488, 31_232),
        (768, 31_232, 30_976),
        (555, 29_440, 29_184),
        (620, 29_952, 29_696),
    ];
    let mut t1 = true;
    for (c, st, end) in seen {
        let got = staging_with(&p24, c);
        println!(
            "T552-1 24 x 768 3 x 512: {c} distincte -> tranzit {} B, capatul pierderilor {} B (MASURAT {st} / {end})",
            got.0, got.1
        );
        t1 &= got == (st, end);
    }
    let max24 = batch_ram::staging_len_max(&p24).unwrap();
    println!("T552-1 staging_len_max 24 x 768 3 x 512 = {max24} B (raportul OS: 37376)");
    t1 &= max24 == 37_376;

    // T552-2: the night's shape, 16 layers, 6 × 512; the first batch's MEASURED stagings 59 648 / 60 160 B.
    let p16 = token_plan(16, 6).resident().unwrap();
    let rows = 6 * 512;
    let table: Vec<(usize, u64, u64)> = (1..=rows)
        .map(|c| {
            let (s, e) = staging_with(&p16, c);
            (c, s, e)
        })
        .collect();
    let range = |st: u64| {
        let cs: Vec<usize> = table.iter().filter(|r| r.1 == st).map(|r| r.0).collect();
        (cs.first().copied(), cs.last().copied())
    };
    let (a0, a1) = range(59_648);
    let (b0, b1) = range(60_160);
    println!(
        "T552-2 16 x 768 6 x 512: tranzitul 59648 B la {a0:?}...{a1:?} distincte; 60160 B la {b0:?}...{b1:?}"
    );
    let t2 = a0.is_some() && b0.is_some() && a0.unwrap() >= 1_400 && b1.unwrap() <= 2_100;

    // T552-3: from how many distinct ids a micro-batch passes the old spacing (61 440 = 59 648 rounded to 4 KiB).
    let old = 59_648u64.next_multiple_of(4096);
    assert_eq!(old, 60_160u64.next_multiple_of(4096));
    let over = table.iter().find(|r| r.1 > old).map(|r| (r.0, r.1));
    println!(
        "T552-3 spatiul vechi al noptii {old} B: primul lot peste el la {over:?} (distincte, tranzit B)"
    );
    let t3 = match (over, a1) {
        (Some((c, _)), Some(top)) => (100..=300).contains(&(c - top)),
        _ => false,
    };
    // every shape step of the staging: where it grows (for the note: distinct -> bytes)
    let mut steps = Vec::new();
    for w in table.windows(2) {
        if w[1].1 != w[0].1 && w[1].0 >= 1_300 && w[1].0 <= 2_400 {
            steps.push(format!("{}->{}", w[1].0, w[1].1));
        }
    }
    println!(
        "T552-3 treptele tranzitului 1300...2400 distincte: {}",
        steps.join(" ")
    );

    // T552-4: the night's largest staging and the new spacing
    let max16 = batch_ram::staging_len_max(&p16).unwrap();
    let a_new = max16.next_multiple_of(4096);
    let need = 3 * a_new + max16;
    println!(
        "T552-4 staging_len_max 16 x 768 6 x 512 = {max16} B -> spatiul nou {a_new} B; 4 micro-loturi {need} B (<= 32 MiB)"
    );
    let t4 = max16 > old && need <= 32 << 20;

    println!(
        "T552 noaptea: T552-1 {}, T552-2 {}, T552-3 {}, T552-4 {}",
        da(t1),
        da(t2),
        da(t3),
        da(t4)
    );
    assert!(t1, "T552-1: biblioteca nu reface tranzitul MASURAT");
    assert!(t4, "T552-4");
}

fn list(plan: &Plan) -> Vec<MixedLaunch> {
    let opt = AdamW::new(&[], 1e-3, 0.9, 0.999, 1e-8, 0.1);
    let l = plan
        .step_mixed(Recipe::AdamW513, &opt, 1, ts::LOSS_SCALE_513)
        .unwrap();
    ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(l).unwrap()).unwrap()).unwrap()
}

/// The `-pmax` zone of the plan's 8-bit chain (as T548 / T550).
fn pmax_bytes(plan: &Plan) -> u64 {
    let list = list(plan);
    let bytes = 4 * plan.n_params as u64;
    let (w, g) = ((plan.w, bytes), (plan.g, bytes));
    let base = up_mib(ARENA + plan.bytes());
    let p = qt::plan(&list, w, g, base).unwrap();
    let f16 = up_mib(p.base + p.bytes);
    let v = qt::plan_v10_head(&list, &p, w, f16).unwrap();
    let cap = up_mib(f16 + v.f16_bytes);
    let h = vh::plan(&list, &v, cap, true).unwrap();
    let after = up_mib(cap + h.f16_bytes);
    let a = p.wq_area(after, w, g).unwrap();
    let d = p.dyx_area(up_mib(a.table + a.bytes), w, g, &a).unwrap();
    let mut av = vec![
        (ARENA, plan.bytes()),
        (p.base, p.bytes),
        (f16, after - f16),
        (a.table, a.bytes),
        (d.base, d.bytes),
    ];
    let c = qt::cst_area(&list, up_mib(d.base + d.bytes), &av).unwrap();
    av.push((c.base, c.bytes));
    p.pmax_area(&d, up_mib(c.base + c.bytes), w, g, &av)
        .unwrap()
        .bytes
}

#[test]
fn t552_forms_at_24_on_todays_measure() {
    // T552-5: the OS gate on the token phase at 24 × 768, 3 × 8 (R-8 + R-3 taken out of the arena, as T539)
    let mut bt = mm::budget(mm::arch(24), 3, 8, true).unwrap();
    let acc = bt.acc;
    let t = token_plan(24, 3);
    let saved = t.bytes()
        - t.with_folded_p()
            .unwrap()
            .with_dead_zones_out(GUARD)
            .unwrap()
            .bytes();
    bt.arena -= saved;
    let margin = FREE_8 - RESERVE - bt.total().div_ceil(MIB) as i64;
    println!("T552-5 poarta 24 x 768 3 x 8 pe simboluri: marja {margin} MiB (MASURAT {MARGIN_24})");
    let t5 = (margin - MARGIN_24).abs() <= 40;

    // T552-6: no `acc` (the token table stays)
    let noacc = (acc - TAB) as f64 / MIB as f64;
    println!("T552-6 fara acc la 24 x 768: +{noacc:.1} MiB");
    let t6 = (noacc - 650.0).abs() <= 2.0;

    // T552-7: R-4 (`act` + `ln`) and the `-pmax` zone it frees, on the 3 × 512 micro-batch plan
    let base = token_plan(24, 3);
    let both = token_plan(24, 3)
        .with_act_recompute()
        .unwrap()
        .with_ln_recompute()
        .unwrap();
    let act = token_plan(24, 3).with_act_recompute().unwrap();
    let ln = token_plan(24, 3).with_ln_recompute().unwrap();
    let pm = pmax_bytes(&base) - pmax_bytes(&act);
    let r4 = (base.bytes() - both.bytes() + pm) as f64 / MIB as f64;
    println!(
        "T552-7 R-4 la 24 x 768 3 x 512: act -{:.1} MiB, ln -{:.1} MiB, ambele -{:.1} MiB, -pmax -{:.1} MiB; total +{r4:.1} MiB",
        (base.bytes() - act.bytes()) as f64 / MIB as f64,
        (base.bytes() - ln.bytes()) as f64 / MIB as f64,
        (base.bytes() - both.bytes()) as f64 / MIB as f64,
        pm as f64 / MIB as f64
    );
    let t7 = (600.0..=700.0).contains(&r4);

    // T552-8: the free memory with all three, on today's MEASURED 1 079 MiB
    let all = FREE_AFTER_24 as f64 + noacc + r4;
    println!(
        "T552-8 24 x 768 3 x 8 liber: azi {FREE_AFTER_24} | fara acc {:.0} | + ln {:.0} | + act + ln {:.0} MiB",
        FREE_AFTER_24 as f64 + noacc,
        FREE_AFTER_24 as f64 + noacc + (base.bytes() - ln.bytes()) as f64 / MIB as f64,
        all
    );
    let t8 = (2_330.0..=2_430.0).contains(&all);
    println!(
        "T552 formele: T552-5 {}, T552-6 {}, T552-7 {}, T552-8 {}",
        da(t5),
        da(t6),
        da(t7),
        da(t8)
    );
}
