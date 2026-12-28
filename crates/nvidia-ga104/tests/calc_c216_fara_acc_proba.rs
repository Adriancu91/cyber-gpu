//! T541 (CALCUL, host only; `docs/C-216_E_FARA_ACC_PROBA.md`, predictions FA-1…FA-5 pushed before this test,
//! `32c16aa`). The board probe of "no `acc`" (VITEZA nr. 5, variant A) at 16 × 768, batch 6 × 4, token phase, and the
//! optional base probe at 12 × 768: the gain the OS should report in `liber dupa arena` (FA-2), the sign count its guard
//! should apply on micro-batches 1 … n−1 (FA-3, C-4), and the gate with `tab` in place of `acc` (FA-5, C-5).
//! Nothing here runs on (or simulates) any board.

use gpu_compute::train::{AdamW, Recipe};
use nvidia_ga104::grad_accum::{self as ga, NoG};
use nvidia_ga104::model_mare as mm;
use nvidia_ga104::train_step::{LOSS_SCALE_513, Plan};

const VA: u64 = nvidia_ga104::mmu::VA_BASE;
const ARENA: u64 = VA + (1 << 30);
const GUARD: u64 = VA + (256 << 30);
const MIB: u64 = 1 << 20;
const FREE_8: i64 = 7_474;
const RESERVE: i64 = 256;
const TAB: u64 = 16_384 * 768 * 4;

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

/// The OS gate on the token phase (as T537 / T539): (total bytes, acc bytes).
fn gate(layers: usize, b: usize, n: usize) -> (u64, u64) {
    let mut bt = mm::budget(mm::arch(layers), b, n, true).unwrap();
    let t = token_plan(layers, b);
    let saved = t.bytes()
        - t.with_folded_p()
            .unwrap()
            .with_dead_zones_out(GUARD)
            .unwrap()
            .bytes();
    bt.arena -= saved;
    (bt.total(), bt.acc)
}

fn margin(bytes: u64) -> i64 {
    FREE_8 - RESERVE - bytes.div_ceil(MIB) as i64
}

#[test]
fn t541_fara_acc_proba() {
    let o = AdamW::new(&[], 1e-3, 0.9, 0.999, 1e-8, 0.1);
    // (layers, gain MiB predicted, signs predicted)
    let mut all = true;
    for (layers, want_saved, want_signs) in
        [(16usize, 455_202_816u64, 194usize), (12, 341_796_864, 146)]
    {
        let p = token_plan(layers, 6);
        let l = p
            .step_mixed_accum(Recipe::AdamW513, &o, 1, LOSS_SCALE_513, 4)
            .unwrap();
        let cut = ga::opt_start(&l).unwrap();
        let map = ga::no_g_map(&l[..cut], p.g, p.n_params).unwrap();
        let signs = map.add_mask().iter().filter(|x| **x).count();
        let ng = NoG::new(&p, 4, &map).unwrap();
        let saved = ng.saved_vs_accum(&p);
        let (total, acc) = gate(layers, 6, 4);
        let m_today = margin(total);
        let m_noacc = margin(total - (acc - TAB));
        let ok = saved == want_saved
            && signs == want_signs
            && ng.extra_bytes() == TAB
            && acc - TAB == saved;
        println!(
            "T541 {layers} x 768, 6 x 4: castig {saved} B = {:.1} MiB (liber dupa arena +{}), semne {signs}, tab {} MiB, acc {} MiB; poarta azi {} MiB {m_today:+}, fara acc {} MiB {m_noacc:+} -> {ok}",
            saved as f64 / MIB as f64,
            saved / MIB,
            TAB / MIB,
            acc / MIB,
            total / MIB,
            (total - (acc - TAB)) / MIB,
        );
        if layers == 16 {
            // FA-5: today's gate is the measured 6.182 MiB / +1.035 (I16, PF-4; the OS prints the MiB rounded down,
            // the margin from the rounded-up size); with tab in place of acc
            let ok5 = total / MIB == 6_182
                && m_today == 1_035
                && (total - (acc - TAB)) / MIB == 5_748
                && (m_noacc - 1_469).abs() <= 1;
            println!("T541 FA-5 16 x 768: poarta 6182 -> 5748, marja 1035 -> {m_noacc:+} -> {ok5}");
            all &= ok5;
        }
        all &= ok;
    }
    assert!(all);
}
