//! T551 (C-216, proba-24 a patra pe OS `e4c4413`, P6-680; predarea `e25-revizie-motor` P680 §2 R69-3). CALCUL only,
//! host arithmetic: [`nvidia_ga104::batch_ram::staging_len_max`] on the plans the OS gives it — a resident plan with
//! **two batch slots** (`with_batch_slots_patches` / `with_batch_slots`, either slot's view), not only the one-slot plan
//! T549b checked. R69-3 asked whether the call (`gpu_i14.rs` r. 19557, `?`) could refuse the board's plan and stop the
//! row before step 1. Nothing here runs on (or simulates) the board.

use nvidia_ga104::batch_ram;
use nvidia_ga104::model_mare as mm;
use nvidia_ga104::train_step::Plan;

const VA: u64 = nvidia_ga104::mmu::VA_BASE;
const ARENA: u64 = VA + (1 << 30);

/// Windows of the probe's patch shape whose input patches use exactly `c` distinct ids (as T549b).
fn windows_with(c: usize, b: usize, n: usize, k: usize) -> Vec<u32> {
    let mut w = vec![0u32; b * (n + 1) * k];
    for t in 0..b {
        for i in 0..n * k {
            w[t * (n + 1) * k + i] = ((t * n * k + i) % c) as u32;
        }
    }
    w
}

#[test]
fn t551_staging_len_max_on_two_slot_plans() {
    // Row 1 of the probe: the patch phase, 3 x 128 x K 4, 24 layers (the plan options of T549b).
    let (b, n, k) = (3usize, 128usize, 4usize);
    let one = Plan::new_patches_resident_tiles3(
        mm::arch(24),
        b,
        n,
        k,
        &windows_with(700, b, n, k),
        ARENA,
    )
    .unwrap()
    .with_colsum_split()
    .with_fused_back()
    .with_fused_gelu()
    .with_fused_gelu_fwd()
    .with_fused_res_fwd();
    let max1 = batch_ram::staging_len_max(&one).unwrap();
    let two = one.clone().with_batch_slots_patches().unwrap();
    assert_eq!(two.batch_slots(), 2);
    let views = [two.clone(), two.slot(0).unwrap(), two.slot(1).unwrap()];
    for v in &views {
        assert_eq!(batch_ram::staging_len_max(v).unwrap(), max1);
    }
    assert_eq!(max1, 26_880);
    // Every batch of the shape, on either slot, stays inside the maximum (1 … 1536 distinct ids).
    for s in 0..2 {
        let p = two.slot(s).unwrap();
        for c in (1..=1536).step_by(17).chain([1536]) {
            let w = windows_with(c, b, n, k);
            let v = batch_ram::via_ram_patches(&p.rebatch_patches(&w).unwrap(), &w, 0).unwrap();
            assert!(v.staging.len() as u64 <= max1);
        }
    }
    // The OS's layout (P6-680): 8 micro-batches, 0 … 6 at (j + 1) · a_stage, the last one's staging after them.
    let a_stage = max1.next_multiple_of(4096);
    let need = 7 * a_stage + max1;
    assert_eq!((a_stage, need), (28_672, 227_584));
    assert!(need <= 32 << 20);

    // Row 2: the token phase (the same check, `with_batch_slots`); a small resident token plan of the 24-layer shape.
    let (tb, tl) = (2usize, 64usize);
    let x0: Vec<u32> = (0..tb * tl).map(|i| (i % 50) as u32).collect();
    let tone = Plan::new(mm::arch(24), tb, tl, &x0, ARENA)
        .unwrap()
        .resident()
        .unwrap();
    let tmax = batch_ram::staging_len_max(&tone).unwrap();
    let ttwo = tone.clone().with_batch_slots().unwrap();
    for v in [ttwo.clone(), ttwo.slot(0).unwrap(), ttwo.slot(1).unwrap()] {
        assert_eq!(batch_ram::staging_len_max(&v).unwrap(), tmax);
        for c in [1usize, 50, 64, 100, tb * tl] {
            let x: Vec<u32> = (0..tb * tl).map(|i| (i % c) as u32).collect();
            let y = vec![0u32; tb * tl];
            let r = batch_ram::via_ram(&v.rebatch(&x).unwrap(), &x, &y, 0).unwrap();
            assert!(r.staging.len() as u64 <= tmax);
        }
    }
    println!(
        "T551 staging_len_max: bucati 3 x 128 x 4: {max1} B pe planul cu un loc, cu doua locuri si pe fiecare loc (nu refuza); \
         a_stage {a_stage} B, 8 micro-loturi {need} B <= 32 MiB; simboluri {tb} x {tl}: {tmax} B la fel pe ambele locuri"
    );
}
