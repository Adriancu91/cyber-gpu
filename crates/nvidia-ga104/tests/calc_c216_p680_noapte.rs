//! T554 (C-216, the P6-680 probe on the night's shape, `cand-908f` = OS `b976dc1`, 30 Dec 05:42; predictions
//! T554-1…T554-5 in `docs/C-216_P6-680_NOAPTE_VERDICT.md` §2, pushed before this test, `7a36d31`). CALCUL only, host
//! arithmetic with the library: why the board's row reads an old spacing of 73 728 B where T552 had 61 440 B. The
//! shape (16 × 768, 6 × 512 × 4) is the same; the old spacing was the FIRST batch's staging rounded up to 4 KiB, so it
//! follows the data (synthetic MT19937 batches here, ~2 800 distinct ids; the night's real data, ~1 300). Nothing here
//! runs on (or simulates) the board.

use nvidia_ga104::batch_ram;
use nvidia_ga104::model_mare as mm;
use nvidia_ga104::train_step::Plan;

const VA: u64 = nvidia_ga104::mmu::VA_BASE;
const ARENA: u64 = VA + (1 << 30);

/// The 48 distinct counts MEASURED today (report 0554, steps 1-12, four micro-batches each).
const SEEN: [usize; 48] = [
    2785, 2802, 2783, 2798, 2797, 2831, 2816, 2778, 2815, 2821, 2786, 2805, 2818, 2782, 2800, 2822,
    2780, 2817, 2801, 2805, 2800, 2813, 2786, 2809, 2785, 2813, 2840, 2813, 2813, 2821, 2787, 2808,
    2777, 2787, 2796, 2816, 2795, 2772, 2789, 2785, 2807, 2804, 2799, 2803, 2814, 2789, 2830, 2819,
];
/// The matching MEASURED stagings (same order).
const SEEN_ST: [u64; 48] = [
    71936, 71936, 71936, 71936, 71936, 72448, 72192, 71936, 71936, 72448, 71936, 71936, 72448,
    71936, 71936, 72448, 71936, 72448, 71936, 71936, 71936, 71936, 71936, 71936, 71936, 71936,
    72448, 71936, 71936, 72448, 71936, 71936, 71936, 71936, 71936, 72192, 71936, 71936, 71936,
    71936, 71936, 71936, 71936, 71936, 71936, 71936, 72448, 72448,
];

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

/// (staging bytes, loss end) of one token batch whose inputs use exactly `c` distinct ids (as T552).
fn staging_with(p: &Plan, c: usize) -> (u64, u64) {
    let rows = p.batch * p.len;
    let x: Vec<u32> = (0..rows).map(|i| (i % c) as u32).collect();
    let y = vec![0u32; rows];
    let v = batch_ram::via_ram(&p.rebatch(&x).unwrap(), &x, &y, 0).unwrap();
    (v.staging.len() as u64, (v.loss_at.0 + v.loss_at.1) as u64)
}

fn da(b: bool) -> &'static str {
    if b { "DA" } else { "NU" }
}

#[test]
fn t554_old_spacing_follows_the_first_batch() {
    let p = token_plan(16, 6);

    // T554-1: today's MEASURED stagings (and the six named loss ends) at byte
    let mut t1 = true;
    for (c, st) in SEEN.iter().zip(SEEN_ST) {
        t1 &= staging_with(&p, *c).0 == st;
    }
    let named: [(usize, u64, u64); 6] = [
        (2785, 71_936, 71_680),
        (2815, 71_936, 71_680),
        (2816, 72_192, 71_936),
        (2817, 72_448, 72_192),
        (2831, 72_448, 72_192),
        (2840, 72_448, 72_192),
    ];
    for (c, st, end) in named {
        let got = staging_with(&p, c);
        println!("T554-1 16 x 768 6 x 512: {c} distincte -> {got:?} (MASURAT {st} / {end})");
        t1 &= got == (st, end);
    }

    // T554-2: the old spacing = the first batch's staging rounded up to 4 KiB
    let t2 = 71_936u64.next_multiple_of(4096) == 73_728
        && 59_648u64.next_multiple_of(4096) == 61_440
        && 60_160u64.next_multiple_of(4096) == 61_440;
    println!(
        "T554-2 71936 -> {}, 59648 -> {}, 60160 -> {}",
        71_936u64.next_multiple_of(4096),
        59_648u64.next_multiple_of(4096),
        60_160u64.next_multiple_of(4096)
    );

    // T554-3: the shape's largest staging and the new spacing (do not depend on the data)
    let max = batch_ram::staging_len_max(&p).unwrap();
    let new = max.next_multiple_of(4096);
    println!("T554-3 staging_len_max {max} B -> spatiul nou {new} B (raportul: 74240 / 77824)");
    let t3 = max == 74_240 && new == 77_824;

    // T554-4: from how many distinct ids a batch of the I16 row would pass ITS old spacing (73 728 B)
    let over = (1..=6 * 512).find(|&c| staging_with(&p, c).0 > 73_728);
    println!("T554-4 pragul randului I16 (spatiul vechi 73728 B): {over:?} distincte");
    let t4 = matches!(over, Some(c) if (2_900..=3_072).contains(&c));

    // T554-5: today's mean against the uniform-draw mean (16 384 ids, 3 072 draws)
    let (n, k) = (16_384f64, 3_072f64);
    let mu = n * (1.0 - (1.0 - 1.0 / n).powf(k));
    let var = n * (1.0 - 1.0 / n).powf(k) + n * (n - 1.0) * (1.0 - 2.0 / n).powf(k)
        - (n * (1.0 - 1.0 / n).powf(k)).powi(2);
    let mean = SEEN.iter().sum::<usize>() as f64 / SEEN.len() as f64;
    let tol = 3.0 * var.sqrt() / (SEEN.len() as f64).sqrt();
    println!(
        "T554-5 media masurata {mean:.1}, sintetic {mu:.1} +/- {tol:.1} (sigma {:.1})",
        var.sqrt()
    );
    let t5 = (mean - mu).abs() <= tol;

    println!(
        "T554: T554-1 {}, T554-2 {}, T554-3 {}, T554-4 {}, T554-5 {}",
        da(t1),
        da(t2),
        da(t3),
        da(t4),
        da(t5)
    );
    assert!(t1, "T554-1: biblioteca nu reface tranzitul MASURAT");
    assert!(t2 && t3, "T554-2 / T554-3");
}
