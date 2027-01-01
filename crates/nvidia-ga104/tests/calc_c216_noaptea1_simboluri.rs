//! T566 (C-216, the P6-680 hand-over, second half; `docs/C-216_NOAPTEA1_N1_VERDICT.md`). CALCUL only, host arithmetic:
//! the rule written before the night (551: N-1, informative; 554: N-3) applied mechanically to the MEASURED rows of row 7
//! of night 1 (report `ciclu-auto-20270101-0221.txt`, token phase after the patch -> token switch, candidate `cc24ac5`,
//! cyber-gpu `29fecfc`), and the library checked against the same 48 measured micro-batches. Written AFTER the numbers
//! were seen: the check against the library is a calibration, not a prediction. Nothing here runs on (or simulates) the
//! board.

use nvidia_ga104::batch_ram;
use nvidia_ga104::model_mare as mm;
use nvidia_ga104::train_step::Plan;

const VA: u64 = nvidia_ga104::mmu::VA_BASE;
const ARENA: u64 = VA + (1 << 30);
const OLD_TOKEN: u64 = 61_440;

/// The P6-680 rows of the report, verbatim (lines 458-471, prefix `kronos: lant: gpu0: kronos --gpu: antrenare #513
/// pe placa (arena in VRAM): ` removed; the step rows also without `tranzitul pe procesor (P6-680, A), `).
const SPACE_ROW: &str = "tranzitul micro-loturilor (P6-680, C-216): spatiul fiecaruia 77824 B = cel mai mare tranzit al formei (74240 B, staging_len_max; primul lot 59136 B, spatiul vechi 61440 B); verificarea pe pas: DA (un micro-lot mai mare = oprit, nimic trimis pentru el)";
const SUMMARY_ROW: &str = "tranzitul pe procesor (P6-680, A), pasii 129527-129538: primul micro-lot 0-1 (cu vecin dupa el) peste spatiul vechi de 61440 B: niciunul; micro-lotul 2 (fara vecin dupa el, RO67-2) peste el: niciunul; ultimul micro-lot peste el (coada listei sub micro-lotul 0): niciunul";
const STEP_ROWS: [&str; 12] = [
    "pasul 129527: distincte 1242 / 1199 / 1296 / 1293 (lungimea listei dst, RO66-1); tranzit 59648 / 59136 / 60160 / 60160 B; capatul pierderilor 59392 / 58880 / 59904 / 59904 B (fata de 61440)",
    "pasul 129528: distincte 1240 / 1293 / 1332 / 1195 (lungimea listei dst, RO66-1); tranzit 59648 / 60160 / 60160 / 59136 B; capatul pierderilor 59392 / 59904 / 59904 / 58880 B (fata de 61440)",
    "pasul 129529: distincte 1299 / 1189 / 1121 / 1194 (lungimea listei dst, RO66-1); tranzit 60160 / 59136 / 58624 / 59136 B; capatul pierderilor 59904 / 58880 / 58368 / 58880 B (fata de 61440)",
    "pasul 129530: distincte 1212 / 1234 / 1183 / 1178 (lungimea listei dst, RO66-1); tranzit 59136 / 59648 / 59136 / 59136 B; capatul pierderilor 58880 / 59392 / 58880 / 58880 B (fata de 61440)",
    "pasul 129531: distincte 1258 / 1245 / 1163 / 1194 (lungimea listei dst, RO66-1); tranzit 59648 / 59648 / 59136 / 59136 B; capatul pierderilor 59392 / 59392 / 58880 / 58880 B (fata de 61440)",
    "pasul 129532: distincte 1082 / 1249 / 1199 / 1191 (lungimea listei dst, RO66-1); tranzit 58112 / 59648 / 59136 / 59136 B; capatul pierderilor 57856 / 59392 / 58880 / 58880 B (fata de 61440)",
    "pasul 129533: distincte 1245 / 1281 / 1254 / 1272 (lungimea listei dst, RO66-1); tranzit 59648 / 60160 / 59648 / 59648 B; capatul pierderilor 59392 / 59904 / 59392 / 59392 B (fata de 61440)",
    "pasul 129534: distincte 1260 / 1227 / 1232 / 1204 (lungimea listei dst, RO66-1); tranzit 59648 / 59648 / 59648 / 59136 B; capatul pierderilor 59392 / 59392 / 59392 / 58880 B (fata de 61440)",
    "pasul 129535: distincte 1168 / 1118 / 1210 / 1425 (lungimea listei dst, RO66-1); tranzit 59136 / 58624 / 59136 / 61184 B; capatul pierderilor 58880 / 58368 / 58880 / 60928 B (fata de 61440)",
    "pasul 129536: distincte 1274 / 1286 / 1174 / 1318 (lungimea listei dst, RO66-1); tranzit 59648 / 60160 / 59136 / 60160 B; capatul pierderilor 59392 / 59904 / 58880 / 59904 B (fata de 61440)",
    "pasul 129537: distincte 1185 / 1295 / 1093 / 1135 (lungimea listei dst, RO66-1); tranzit 59136 / 60160 / 58624 / 58624 B; capatul pierderilor 58880 / 59904 / 58368 / 58368 B (fata de 61440)",
    "pasul 129538: distincte 1242 / 1306 / 1003 / 1289 (lungimea listei dst, RO66-1); tranzit 59648 / 60160 / 57600 / 60160 B; capatul pierderilor 59392 / 59904 / 57344 / 59904 B (fata de 61440)",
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

/// (staging bytes, loss end) of one token batch whose inputs use exactly `c` distinct ids (as T552 / T554).
fn staging_with(p: &Plan, c: usize) -> (u64, u64) {
    let rows = p.batch * p.len;
    let x: Vec<u32> = (0..rows).map(|i| (i % c) as u32).collect();
    let y = vec![0u32; rows];
    let v = batch_ram::via_ram(&p.rebatch(&x).unwrap(), &x, &y, 0).unwrap();
    (v.staging.len() as u64, (v.loss_at.0 + v.loss_at.1) as u64)
}

#[test]
fn t566_night1_token_phase_rule_and_library() {
    // N-3 (554, 95 %) on the real night data: `spatiul fiecaruia 77824 B` and the per-step check DA.
    let n3 = SPACE_ROW.contains("spatiul fiecaruia 77824 B")
        && SPACE_ROW.contains("verificarea pe pas: DA");

    // N-1 (551, informative, 70 %): on the CPU-side transit rows no micro-batch 0…2 above the old spacing 61 440 B.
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
    let n1 = worst <= OLD_TOKEN;
    let os_says_none = SUMMARY_ROW.matches(": niciunul").count() == 3;
    println!(
        "T566 N-3 {}; N-1 {} (micro-loturile 0-2: cel mai mare tranzit {worst} B; toate 4: {worst_all} B; vechiul spatiu {OLD_TOKEN} B); randul OS 'niciunul' x3: {}",
        if n3 { "DA" } else { "NU" },
        if n1 { "DA" } else { "NU" },
        if os_says_none { "DA" } else { "NU" }
    );

    // Calibration (after the numbers): the library on the 48 MEASURED micro-batches of the real night data.
    let p = token_plan(16, 6);
    let max = batch_ram::staging_len_max(&p).unwrap();
    let mut same = 0;
    for &(c, t, e) in &seen {
        let g = staging_with(&p, c);
        if g == (t, e) {
            same += 1;
        } else {
            println!("T566 abatere: {c} distincte -> biblioteca {g:?}, MASURAT ({t}, {e})");
        }
    }
    println!(
        "T566 biblioteca: {same} / {} micro-loturi la octet; staging_len_max {max} -> {} (MASURAT 74240 -> 77824)",
        seen.len(),
        max.next_multiple_of(4096)
    );
    assert_eq!(seen.len(), 48);
    assert!(
        n3 && n1 && os_says_none,
        "regula 551 / 554 pe randurile MASURATE"
    );
    assert_eq!((max, max.next_multiple_of(4096)), (74_240, 77_824));
    assert_eq!(same, seen.len(), "biblioteca = randurile MASURATE");
}
