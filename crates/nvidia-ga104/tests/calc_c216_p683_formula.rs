//! T555 (C-216, hand-off `e25-revizie-motor` P683-RAPORT §2; predictions T555-1…T555-3 in
//! `docs/C-216_P683_CONFIRMARE.md` §1, pushed before this test, `7ba9f0f`). CALCUL only, host arithmetic: the review's
//! closed formula for one token micro-batch (6 × 512) staging, read by them from our code, checked against the library
//! for EVERY distinct count 1…3 072 (they checked the 48 measured points). Nothing here runs on (or simulates) the board.

use nvidia_ga104::batch_ram;
use nvidia_ga104::model_mare as mm;
use nvidia_ga104::train_step::Plan;

const VA: u64 = nvidia_ga104::mmu::VA_BASE;
const ARENA: u64 = VA + (1 << 30);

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
        .resident()
        .unwrap()
}

/// Library: (staging bytes, loss end) of one token batch whose inputs use exactly `c` distinct ids (as T552 / T554).
fn library(p: &Plan, c: usize) -> (u64, u64) {
    let rows = p.batch * p.len;
    let x: Vec<u32> = (0..rows).map(|i| (i % c) as u32).collect();
    let y = vec![0u32; rows];
    let v = batch_ram::via_ram(&p.rebatch(&x).unwrap(), &x, &y, 0).unwrap();
    (v.staging.len() as u64, (v.loss_at.0 + v.loss_at.1) as u64)
}

/// The review's formula (P683-RAPORT §2): 49 408 + 256 · (⌈d/64⌉ + ⌈(d+1)/64⌉); loss end = staging − 256.
fn review(d: u64) -> (u64, u64) {
    let t = 49_408 + 256 * (d.div_ceil(64) + (d + 1).div_ceil(64));
    (t, t - 256)
}

#[test]
fn t555_review_formula_matches_the_library_for_every_count() {
    let p = token_plan(16, 6);
    let mut diff = Vec::new();
    let mut lib = Vec::with_capacity(3_072);
    for d in 1..=3_072usize {
        let got = library(&p, d);
        lib.push(got);
        if got != review(d as u64) {
            diff.push((d, got, review(d as u64)));
        }
    }
    println!(
        "T555-1 formula reviziei = biblioteca: {} / 3072 (diferente: {:?})",
        3_072 - diff.len(),
        &diff[..diff.len().min(5)]
    );
    let t1 = diff.is_empty();

    let first = |f: &dyn Fn(&(u64, u64)) -> u64, lim: u64| {
        lib.iter().position(|v| f(v) > lim).map(|i| i + 1)
    };
    let a = first(&|v| v.0, 73_728);
    let b = first(&|v| v.0, 61_440);
    let c = first(&|v| v.1, 61_440);
    println!(
        "T555-3 pragurile din biblioteca: tranzit > 73728 de la {a:?}, > 61440 de la {b:?}; pierderile > 61440 de la {c:?}"
    );
    let t3 = a == Some(3_009) && b == Some(1_473) && c == Some(1_536);
    println!(
        "T555: T555-1 {}, T555-3 {}",
        if t1 { "DA" } else { "NU" },
        if t3 { "DA" } else { "NU" }
    );
    assert!(t1, "T555-1: formula reviziei difera de biblioteca");
}
