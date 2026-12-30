//! T553 (C-216, the `e25-revizie-motor` hand-over P680-RAPORT §2, R70-1; `docs/C-216_R70_BUCATI.md`, predictions
//! T553-1…T553-7 pushed before this test, `e9a060e`). CALCUL only, host arithmetic with the library: from how many
//! distinct ids one micro-batch of the 16 × 768 night passes the night's old spacing, on BOTH phases (patches 6 × 128 × 4,
//! old spacing 40 960 B; tokens 6 × 512, old spacing 61 440 B), with the ids scrambled (positions and values) instead of
//! in order, and with two overflow criteria: (t) the whole staging past the spacing, (p) the loss end past it. Nothing
//! here runs on (or simulates) the board.

use nvidia_ga104::batch_ram;
use nvidia_ga104::model_mare as mm;
use nvidia_ga104::train_step::Plan;

const VA: u64 = nvidia_ga104::mmu::VA_BASE;
const ARENA: u64 = VA + (1 << 30);
const OLD_PATCH: u64 = 40_960;
const OLD_TOKEN: u64 = 61_440;
/// The largest distinct count of the night's first batches (MEASURED stagings 38 912 / 60 160 B, 552 and P680-RAPORT).
const FIRST_TOP: usize = 1_343;

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// `rows` ids using exactly `c` distinct values. `scrambled`: positions by a stride coprime with `c` and values
/// spread over 1…vocab−1 (never 0, so never equal to the 0 of the target slots); otherwise `i % c` (as e25 / T552).
fn ids(rows: usize, c: usize, vocab: usize, scrambled: bool) -> Vec<u32> {
    if !scrambled {
        return (0..rows).map(|i| (i % c) as u32).collect();
    }
    let mut a = 1_237 % c.max(1);
    while c > 1 && (a == 0 || gcd(a, c) != 1) {
        a += 1;
    }
    let a = a.max(1);
    (0..rows)
        .map(|i| {
            let v = (i * a) % c;
            (1 + (v * 7_919 + 101) % (vocab - 1)) as u32
        })
        .collect()
}

fn patch_plan(layers: usize, b: usize) -> Plan {
    let w = windows(b, 128, 4, &ids(b * 128 * 4, 700, 16_384, false));
    Plan::new_patches_resident_tiles3(mm::arch(layers), b, 128, 4, &w, ARENA)
        .unwrap()
        .with_colsum_split()
        .with_fused_back()
        .with_fused_gelu()
        .with_fused_gelu_fwd()
        .with_fused_res_fwd()
}

/// Windows [B, (n+1)·K]: the n input patches of each text from `inp`, the last patch (targets only) 0.
fn windows(b: usize, n: usize, k: usize, inp: &[u32]) -> Vec<u32> {
    let mut w = vec![0u32; b * (n + 1) * k];
    for t in 0..b {
        for i in 0..n * k {
            w[t * (n + 1) * k + i] = inp[t * n * k + i];
        }
    }
    w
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
        .resident()
        .unwrap()
}

/// (staging bytes, loss end) of one patch batch with `c` distinct ids.
fn patch_st(p: &Plan, c: usize, scrambled: bool) -> (u64, u64) {
    let b = p.batch;
    let w = windows(b, 128, 4, &ids(b * 128 * 4, c, p.arch.vocab, scrambled));
    let v = batch_ram::via_ram_patches(&p.rebatch_patches(&w).unwrap(), &w, 0).unwrap();
    (v.staging.len() as u64, (v.loss_at.0 + v.loss_at.1) as u64)
}

/// (staging bytes, loss end) of one token batch with `c` distinct ids.
fn token_st(p: &Plan, c: usize, scrambled: bool) -> (u64, u64) {
    let rows = p.batch * p.len;
    let x = ids(rows, c, p.arch.vocab, scrambled);
    let y = vec![0u32; rows];
    let v = batch_ram::via_ram(&p.rebatch(&x).unwrap(), &x, &y, 0).unwrap();
    (v.staging.len() as u64, (v.loss_at.0 + v.loss_at.1) as u64)
}

fn da(b: bool) -> &'static str {
    if b { "DA" } else { "NU" }
}

/// First `c` with the staging (t) / the loss end (p) past `old`, on a table (c, staging, end).
fn thresholds(t: &[(usize, u64, u64)], old: u64) -> (Option<usize>, Option<usize>) {
    (
        t.iter().find(|r| r.1 > old).map(|r| r.0),
        t.iter().find(|r| r.2 > old).map(|r| r.0),
    )
}

#[test]
fn t553_night_thresholds_on_both_phases() {
    // T553-1: today's MEASURED patch stagings at 24 × 768, 3 × 128 × 4 (P680-RAPORT §2 / report 0050), ids scrambled.
    let p24 = patch_plan(24, 3);
    let seen: [(usize, u64, u64); 8] = [
        (544, 18_944, 18_688),
        (746, 20_480, 20_224),
        (786, 20_992, 20_736),
        (425, 17_920, 17_664),
        (820, 20_992, 20_736),
        (721, 20_480, 20_224),
        (483, 18_432, 18_176),
        (447, 17_920, 17_664),
    ];
    let mut ok1 = 0;
    for (c, s, e) in seen {
        let g = patch_st(&p24, c, true);
        println!("T553-1 24 x 768 3 x 128 x 4, amestecat: {c} -> {g:?} (MASURAT {s} / {e})");
        ok1 += usize::from(g == (s, e));
    }
    let t1 = ok1 == seen.len();
    println!("T553-1 calibrarea: {ok1} / {}", seen.len());

    // T553-2 / T553-3 / T553-7: the night's patch phase, 12 and 16 layers, 6 × 128 × 4.
    let mut t2 = true;
    let mut t3 = true;
    let mut t7 = true;
    let mut patch_t = None;
    for layers in [12usize, 16] {
        let p = patch_plan(layers, 6);
        let rows = 6 * 128 * 4;
        let mut diff = 0;
        let mut tab = Vec::with_capacity(rows);
        for c in 1..=rows {
            let a = patch_st(&p, c, true);
            let o = patch_st(&p, c, false);
            diff += usize::from(a != o);
            tab.push((c, a.0, a.1));
        }
        let (tt, tp) = thresholds(&tab, OLD_PATCH);
        let max = batch_ram::staging_len_max(&p).unwrap();
        let new = max.next_multiple_of(4096);
        println!(
            "T553 bucati {layers} straturi 6 x 128 x 4: amestecat != in ordine la {diff} / {rows}; prag (t) {tt:?}, (p) {tp:?} \
             (spatiul vechi {OLD_PATCH}); staging_len_max {max} -> spatiul nou {new}; 4 micro-loturi {} B",
            3 * new + max
        );
        t2 &= diff == 0;
        t3 &= tt == Some(1_600) && tp == Some(1_601);
        t7 &= max == 52_992 && new == 53_248 && 3 * new + max <= 32 << 20;
        if layers == 16 {
            patch_t = tt;
        }
    }

    // T553-4 / T553-5: the night's token phase, 16 layers, 6 × 512.
    let p16 = token_plan(16, 6);
    let rows = 6 * 512;
    let mut diff = 0;
    let mut tab = Vec::with_capacity(rows);
    for c in 1..=rows {
        let a = token_st(&p16, c, true);
        let o = token_st(&p16, c, false);
        diff += usize::from(a != o);
        tab.push((c, a.0, a.1));
    }
    let (tt, tp) = thresholds(&tab, OLD_TOKEN);
    println!(
        "T553 simboluri 16 straturi 6 x 512: amestecat != in ordine la {diff} / {rows}; prag (t) {tt:?}, (p) {tp:?} (spatiul vechi {OLD_TOKEN})"
    );
    let t4 = diff == 0 && tt == Some(1_473);
    let t5 = matches!(tp, Some(c) if (1_473..=1_475).contains(&c));

    // T553-6: which phase is tighter against the first batches' largest distinct count.
    let (rt, rp) = (
        tt.map(|c| c as i64 - FIRST_TOP as i64),
        patch_t.map(|c| c as i64 - FIRST_TOP as i64),
    );
    println!("T553-6 rezerva fata de {FIRST_TOP}: simboluri {rt:?}, bucati {rp:?}");
    let t6 = matches!((rt, rp), (Some(a), Some(b)) if a < b);

    println!(
        "T553: T553-1 {}, T553-2 {}, T553-3 {}, T553-4 {}, T553-5 {}, T553-6 {}, T553-7 {}",
        da(t1),
        da(t2),
        da(t3),
        da(t4),
        da(t5),
        da(t6),
        da(t7)
    );
    assert!(t7, "T553-7: staging_len_max pe bucati");
}
