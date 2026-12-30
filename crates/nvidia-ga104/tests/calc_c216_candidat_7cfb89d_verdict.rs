//! T558 (C-216, the probe of the night-1 candidate OS `7cfb89d`, `cand-908g`, run by the command centre on 30 Dec
//! 17:35, cycle report `ciclu-auto-20261230-1744.txt`). CALCUL only: the rule C7-0…C7-7 was written BEFORE the board
//! ran (`docs/C-216_CANDIDAT_7cfb89d_REGULA.md` §1, commit `7b1ab51`); this test reads the MEASURED rows verbatim and
//! applies that rule mechanically, plus the step-1…12 transit rows against the same rows of the witness (`b976dc1`,
//! report 0554). Nothing here runs on (or simulates) the board. C7-4 (disk sums) and C7-5 (list end) come from the
//! centre's reading of the raw report, which is not in the hub; they are recorded as such, not re-derived here.

/// MEASURED rows (prefix `kronos: lant: gpu0: kronos --gpu: antrenare #513 pe placa (arena in VRAM): ` cut).
const BANC: &str = "banc antrenare: sistem OS commit 7cfb89daa2420c50f845142b24df2f4f69885e77 | model #513 | lot 6 x 512 | precizie mixt (f16 pe mm_tc, sume f32) | loturi sintetice MT19937 0x164 | atentia pe placi gen 3 | pasi 200 | ms pe pas 347.995 | simb/s 8827";
const RP1: &str = "rata pe pas (RP-1): 200 pasi, pierderile si normele SHA-256 b1e75b686157278d; cu greutatile de la capat SHA-256 e212f0c14e9f9797 (aceleasi sume = aceiasi biti); liber dupa arena 1280 MiB";
const TRANZIT: &str = "tranzitul micro-loturilor (P6-680, C-216): spatiul fiecaruia 77824 B = cel mai mare tranzit al formei (74240 B, staging_len_max; primul lot 71936 B, spatiul vechi 73728 B); verificarea pe pas: DA (un micro-lot mai mare = oprit, nimic trimis pentru el)";
const ZONA: &str = "zona de comenzi pe toti cei 200 pasi ai rularii (CALCUL pe taietura acestei rulari, biblioteca simulate_guard_steps, Cyber-GPU 545; P6-672): 200 / 200 pasi, cel mult 124080 octeti si 12 intrari GPFIFO (din 1024) in zbor, 0 amanari -> zona de 128 KiB NU opreste rularea la niciun pas";
const PASI: &str = "NU TRECE (vezi randurile de mai sus); rularea lunga (--pasi-513 200, P6-431): 200 / 200 pasi, toate pierderile si normele numere: DA";
const PAS: &str = "pasul intreg pe pasii 2..200: media 349566 us, mediana 347994 us, cel mai scurt 324299 us, cel mai lung 688361 us (media = timpul real pe pas)";
const VECIN: &str = "tranzitul pe procesor (P6-680, A), pasii 1-12: primul micro-lot 0-1 (cu vecin dupa el) peste spatiul vechi de 73728 B: niciunul; micro-lotul 2 (fara vecin dupa el, RO67-2) peste el: niciunul; ultimul micro-lot peste el (coada listei sub micro-lotul 0): niciunul";

/// Steps 1-12, four micro-batches each: distinct ids and staging bytes MEASURED at 17:44 (`7cfb89d`).
const DIST_1744: [usize; 48] = [
    2785, 2802, 2783, 2798, 2797, 2831, 2816, 2778, 2815, 2821, 2786, 2805, 2818, 2782, 2800, 2822,
    2780, 2817, 2801, 2805, 2800, 2813, 2786, 2809, 2785, 2813, 2840, 2813, 2813, 2821, 2787, 2808,
    2777, 2787, 2796, 2816, 2795, 2772, 2789, 2785, 2807, 2804, 2799, 2803, 2814, 2789, 2830, 2819,
];
const ST_1744: [u64; 48] = [
    71936, 71936, 71936, 71936, 71936, 72448, 72192, 71936, 71936, 72448, 71936, 71936, 72448,
    71936, 71936, 72448, 71936, 72448, 71936, 71936, 71936, 71936, 71936, 71936, 71936, 71936,
    72448, 71936, 71936, 72448, 71936, 71936, 71936, 71936, 71936, 72192, 71936, 71936, 71936,
    71936, 71936, 71936, 71936, 71936, 71936, 71936, 72448, 72448,
];
/// The number right after `key` in `row` (digits only, stops at the first non-digit).
fn num_after(row: &str, key: &str) -> Option<u64> {
    let rest = &row[row.find(key)? + key.len()..];
    let d: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    d.parse().ok()
}

fn da(b: bool) -> &'static str {
    if b { "DA" } else { "NU" }
}

#[test]
fn t558_rule_c7_on_the_measured_rows() {
    // C7-0: the probe ran on the candidate.
    let c0 = BANC.contains("sistem OS commit 7cfb89d");
    // C7-1: the bit sums, no tolerance.
    let c1 = RP1.contains("SHA-256 b1e75b686157278d;")
        && RP1.contains("de la capat SHA-256 e212f0c14e9f9797");
    // C7-2: 200 / 200, all numbers, the new spacing checked on every step, 0 deferrals in the command zone.
    let c2 = PASI.contains("200 / 200 pasi, toate pierderile si normele numere: DA")
        && num_after(TRANZIT, "spatiul fiecaruia ") == Some(77_824)
        && TRANZIT.contains("verificarea pe pas: DA")
        && ZONA.contains("200 / 200 pasi")
        && num_after(ZONA, "cel mult ") == Some(124_080)
        && ZONA.contains(" 0 amanari");
    // C7-3: free VRAM after the arena 1 280 ± 2 MiB.
    let free = num_after(RP1, "liber dupa arena ").unwrap();
    let c3 = free.abs_diff(1280) <= 2;
    // C7-6 (inf.): median full step 348 ± 3.5 ms.
    let med_us = num_after(PAS, "mediana ").unwrap();
    let c6 = med_us.abs_diff(348_000) <= 3_500;
    // C7-7 (inf.): no micro-batch over 73 728 B on steps 1-12; distinct ids within ~2 750 … ~2 860.
    let c7 = ST_1744.iter().all(|&s| s <= 73_728)
        && DIST_1744.iter().all(|&d| (2_750..=2_860).contains(&d))
        && VECIN.matches("niciunul").count() == 3;
    // Same synthetic batches as the witness: the 48 rows are identical at byte to those of report 0554 (diffed on the
    // report files, 558); their mean 2 802,3 is the one the motor review computed on report 0554 (T555-2).
    let sum_d: usize = DIST_1744.iter().sum();
    let sum_s: u64 = ST_1744.iter().sum();
    let same = sum_d == 134_512 && sum_s == 3_458_048;

    println!(
        "T558: C7-0 {} C7-1 {} C7-2 {} C7-3 {} (liber {free}) C7-6 {} ({med_us} us) C7-7 {} (max {} B); la fel ca 0554: {}",
        da(c0),
        da(c1),
        da(c2),
        da(c3),
        da(c6),
        da(c7),
        ST_1744.iter().max().unwrap(),
        da(same)
    );
    assert!(c0 && c1 && c2 && c3, "C7-0…C7-3");
    assert!(c6 && c7 && same, "informative rows");
    // C7-4 / C7-5: from the centre's reading (raw report not in the hub) — DA / DA; the verdict TRECE needs them too.
}
