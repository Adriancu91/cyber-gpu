//! T563 (C-216, the P6-680 hand-over; `docs/C-216_NOAPTEA1_N3B_VERDICT.md`). CALCUL only, host arithmetic: the rule
//! written before the night (553: N-1b, N-3b; 551: N-1) applied mechanically to the MEASURED rows of the first run of
//! night 1 (report `ciclu-auto-20261231-1944.txt`, patch phase, candidate `cc24ac5`, cyber-gpu `29fecfc`), and the
//! library checked against the same 48 measured micro-batches. Written AFTER the numbers were seen: the check against
//! the library is a calibration, not a prediction. Nothing here runs on (or simulates) the board.

use nvidia_ga104::batch_ram;
use nvidia_ga104::model_mare as mm;
use nvidia_ga104::train_step::Plan;

const VA: u64 = nvidia_ga104::mmu::VA_BASE;
const ARENA: u64 = VA + (1 << 30);
const OLD_PATCH: u64 = 40_960;

/// The P6-680 rows of the report, verbatim (lines 415-428, prefix `kronos: lant: gpu0: kronos --gpu: antrenare #513
/// pe placa (arena in VRAM): ` removed).
const SPACE_ROW: &str = "tranzitul micro-loturilor (P6-680, C-216): spatiul fiecaruia 53248 B = cel mai mare tranzit al formei (52992 B, staging_len_max; primul lot 37888 B, spatiul vechi 40960 B); verificarea pe pas: DA (un micro-lot mai mare = oprit, nimic trimis pentru el)";
const STEP_ROWS: [&str; 12] = [
    "pasul 1: distincte 1215 / 1229 / 1319 / 1166 (lungimea listei dst, RO66-1); tranzit 37888 / 38400 / 38912 / 37888 B; capatul pierderilor 37632 / 38144 / 38656 / 37632 B (fata de 40960)",
    "pasul 2: distincte 1170 / 1103 / 1193 / 1180 (lungimea listei dst, RO66-1); tranzit 37888 / 37376 / 37888 / 37888 B; capatul pierderilor 37632 / 37120 / 37632 / 37632 B (fata de 40960)",
    "pasul 3: distincte 1353 / 1232 / 1238 / 1213 (lungimea listei dst, RO66-1); tranzit 39424 / 38400 / 38400 / 37888 B; capatul pierderilor 39168 / 38144 / 38144 / 37632 B (fata de 40960)",
    "pasul 4: distincte 1243 / 1234 / 1217 / 1321 (lungimea listei dst, RO66-1); tranzit 38400 / 38400 / 38400 / 38912 B; capatul pierderilor 38144 / 38144 / 38144 / 38656 B (fata de 40960)",
    "pasul 5: distincte 1279 / 984 / 1340 / 1226 (lungimea listei dst, RO66-1); tranzit 38400 / 36352 / 38912 / 38400 B; capatul pierderilor 38144 / 36096 / 38656 / 38144 B (fata de 40960)",
    "pasul 6: distincte 1222 / 1224 / 1321 / 1175 (lungimea listei dst, RO66-1); tranzit 38400 / 38400 / 38912 / 37888 B; capatul pierderilor 38144 / 38144 / 38656 / 37632 B (fata de 40960)",
    "pasul 7: distincte 1232 / 1319 / 1174 / 1213 (lungimea listei dst, RO66-1); tranzit 38400 / 38912 / 37888 / 37888 B; capatul pierderilor 38144 / 38656 / 37632 / 37632 B (fata de 40960)",
    "pasul 8: distincte 1292 / 1211 / 1223 / 1212 (lungimea listei dst, RO66-1); tranzit 38912 / 37888 / 38400 / 37888 B; capatul pierderilor 38656 / 37632 / 38144 / 37632 B (fata de 40960)",
    "pasul 9: distincte 1193 / 1179 / 1187 / 1224 (lungimea listei dst, RO66-1); tranzit 37888 / 37888 / 37888 / 38400 B; capatul pierderilor 37632 / 37632 / 37632 / 38144 B (fata de 40960)",
    "pasul 10: distincte 1237 / 1195 / 1208 / 1112 (lungimea listei dst, RO66-1); tranzit 38400 / 37888 / 37888 / 37376 B; capatul pierderilor 38144 / 37632 / 37632 / 37120 B (fata de 40960)",
    "pasul 11: distincte 1259 / 1240 / 1185 / 914 (lungimea listei dst, RO66-1); tranzit 38400 / 38400 / 37888 / 35840 B; capatul pierderilor 38144 / 38144 / 37632 / 35584 B (fata de 40960)",
    "pasul 12: distincte 1217 / 1270 / 1264 / 1132 (lungimea listei dst, RO66-1); tranzit 38400 / 38400 / 38400 / 37376 B; capatul pierderilor 38144 / 38144 / 38144 / 37120 B (fata de 40960)",
];

/// The four numbers after `key` (`a / b / c / d`).
fn four(row: &str, key: &str) -> [u64; 4] {
    let rest = &row[row.find(key).expect("key") + key.len()..];
    let mut out = [0u64; 4];
    for (i, part) in rest.split(" / ").take(4).enumerate() {
        let digits: String = part
            .trim()
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        out[i] = digits.parse().expect("number");
    }
    out
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// The scrambled ids of T553 (positions by a stride coprime with `c`, values never 0).
fn ids(rows: usize, c: usize, vocab: usize) -> Vec<u32> {
    let mut a = 1_237 % c.max(1);
    while c > 1 && (a == 0 || gcd(a, c) != 1) {
        a += 1;
    }
    let a = a.max(1);
    (0..rows)
        .map(|i| (1 + (((i * a) % c) * 7_919 + 101) % (vocab - 1)) as u32)
        .collect()
}

fn windows(b: usize, n: usize, k: usize, inp: &[u32]) -> Vec<u32> {
    let mut w = vec![0u32; b * (n + 1) * k];
    for t in 0..b {
        for i in 0..n * k {
            w[t * (n + 1) * k + i] = inp[t * n * k + i];
        }
    }
    w
}

fn patch_plan() -> Plan {
    let w = windows(6, 128, 4, &ids(6 * 128 * 4, 700, 16_384));
    Plan::new_patches_resident_tiles3(mm::arch(16), 6, 128, 4, &w, ARENA)
        .unwrap()
        .with_colsum_split()
        .with_fused_back()
        .with_fused_gelu()
        .with_fused_gelu_fwd()
        .with_fused_res_fwd()
}

fn patch_st(p: &Plan, c: usize) -> (u64, u64) {
    let w = windows(6, 128, 4, &ids(6 * 128 * 4, c, p.arch.vocab));
    let v = batch_ram::via_ram_patches(&p.rebatch_patches(&w).unwrap(), &w, 0).unwrap();
    (v.staging.len() as u64, (v.loss_at.0 + v.loss_at.1) as u64)
}

#[test]
fn t563_night1_patch_phase_rule_and_library() {
    // N-3b (553, 90 %): `spatiul fiecaruia 53248 B` on the patch phase and the per-step check DA.
    let n3b = SPACE_ROW.contains("spatiul fiecaruia 53248 B")
        && SPACE_ROW.contains("verificarea pe pas: DA");

    // N-1b (553, informative, 75 %): no micro-batch 0…2 above the old patch spacing 40 960 B on steps 1-12.
    let mut worst = 0u64;
    let mut worst_all = 0u64;
    let mut seen = Vec::new();
    for row in STEP_ROWS {
        let d = four(row, "distincte ");
        let t = four(row, "tranzit ");
        let e = four(row, "capatul pierderilor ");
        worst = worst.max(t[..3].iter().copied().max().unwrap());
        worst_all = worst_all.max(t.iter().copied().max().unwrap());
        for i in 0..4 {
            seen.push((d[i] as usize, t[i], e[i]));
        }
    }
    let n1b = worst <= OLD_PATCH;
    println!(
        "T563 N-3b {}; N-1b {} (micro-loturile 0-2: cel mai mare tranzit {worst} B; toate 4: {worst_all} B; vechiul spatiu {OLD_PATCH} B)",
        if n3b { "DA" } else { "NU" },
        if n1b { "DA" } else { "NU" }
    );

    // Calibration (after the numbers): the library on the 48 MEASURED micro-batches of the real night data.
    let p = patch_plan();
    let max = batch_ram::staging_len_max(&p).unwrap();
    let mut same = 0;
    for &(c, t, e) in &seen {
        let g = patch_st(&p, c);
        if g == (t, e) {
            same += 1;
        } else {
            println!("T563 abatere: {c} distincte -> biblioteca {g:?}, MASURAT ({t}, {e})");
        }
    }
    println!(
        "T563 biblioteca: {same} / {} micro-loturi la octet; staging_len_max {max} -> {} (MASURAT 52992 -> 53248)",
        seen.len(),
        max.next_multiple_of(4096)
    );
    assert_eq!(seen.len(), 48);
    assert!(n3b && n1b, "regula 553 pe randurile MASURATE");
    assert_eq!((max, max.next_multiple_of(4096)), (52_992, 53_248));
    assert_eq!(same, seen.len(), "biblioteca = randurile MASURATE");
}
