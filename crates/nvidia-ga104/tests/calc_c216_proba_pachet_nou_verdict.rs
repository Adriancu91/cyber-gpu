//! T562 (C-216, the second pass of the 200-step probe on Kronos' new package, `cc24ac5` / `cand-908k`, run by the
//! command centre on 31 Dec 13:22–13:40, cycle report `ciclu-auto-20261231-1334.txt`). CALCUL only: the rule
//! PN-P…PN-8 was written BEFORE any board number of this probe (`docs/C-216_PROBA_PACHET_NOU_REGULA.md` §2, commit
//! `2e29c93`; PN-0′ added before the second pass, §6, commit `ae47fab`). This test reads the MEASURED rows verbatim and
//! applies that rule mechanically. Nothing here runs on (or simulates) the board. PN-P (`verifica-pachet` BUN), PN-5
//! (disk sums at both ends) and PN-6 (list end) come from the centre's reading of the raw list report, which is not in
//! the hub; they are recorded as such, not re-derived here.

/// MEASURED rows (prefix `kronos: lant: gpu0: kronos --gpu: antrenare #513 pe placa (arena in VRAM): ` cut).
const BANC: &str = "banc antrenare: sistem OS commit cc24ac508b25a2be4601e95a966bc2b4b45d3020 | model #513 | lot 6 x 512 | precizie mixt (f16 pe mm_tc, sume f32) | loturi sintetice MT19937 0x164 | atentia pe placi gen 3 | pasi 200 | ms pe pas 349.005 | simb/s 8802 | placa ms pe pas 347.211";
const FORMA: &str = "forma din reteta pachetului (L2, P6-605): 16 straturi x E 768, 12 capete, context 512 (modelul marit de Kronos in Windows)";
const MODEL: &str = "modelul vocabular 16384, context 512, E 768, 12 capete, 16 straturi (126383616 greutati), lot 6 x 512, AdamW lr 1e-3";
const ECON: &str = "forma din reteta (L5, P6-605): poarta cu economiile (P6-632): arena model_mare::budget 5985 MiB - R-3 228,0 MiB - R-8 504,0 MiB = 5253 MiB (din planul acestei forme; rezerva neschimbata)";
const POARTA: &str = "forma din reteta (L5, P6-605): poarta (model_mare::preflight): 16 x E 768 la 6 x 4 cu zonele comune = 6182 MiB (arena 5253 MiB, acc 482 MiB, zonele 447 MiB), liber MASURAT 7474 MiB, rezerva 256 MiB -> INCAPE (marja 1035 MiB)";
const ARENA: &str = "arena aleasa 5737 MiB (lot 6 x 512) + zona lansarilor 3924 KiB; VRAM liber 7474 MiB, cea mai lunga bucata 7474 MiB";
const TRANZIT: &str = "tranzitul micro-loturilor (P6-680, C-216): spatiul fiecaruia 77824 B = cel mai mare tranzit al formei (74240 B, staging_len_max; primul lot 71936 B, spatiul vechi 73728 B); verificarea pe pas: DA (un micro-lot mai mare = oprit, nimic trimis pentru el)";
const COMENZI: &str = "comenzile unui pas: 124080 octeti (2577 lansari in 12 parti) din zona de comenzi de 128 KiB -> INCAPE (rezerva 6992 octeti)";
const ZONA: &str = "zona de comenzi pe toti cei 200 pasi ai rularii (CALCUL pe taietura acestei rulari, biblioteca simulate_guard_steps, Cyber-GPU 545; P6-672): 200 / 200 pasi, cel mult 124080 octeti si 12 intrari GPFIFO (din 1024) in zbor, 0 amanari -> zona de 128 KiB NU opreste rularea la niciun pas";
const PASI: &str = "TRECE (pasul #513 cu arena in VRAM: pierderea porneste de la ln V si scade, toate numerele finite); rularea lunga (--pasi-513 200, P6-431): 200 / 200 pasi, toate pierderile si normele numere: DA";
const RP1: &str = "rata pe pas (RP-1): 200 pasi, pierderile si normele SHA-256 77f87f4ffe48ba64; cu greutatile de la capat SHA-256 26fefcac764d1510 (aceleasi sume = aceiasi biti); liber dupa arena 1280 MiB";
const PAS: &str = "pasul intreg pe pasii 2..200: media 350539 us, mediana 349003 us, cel mai scurt 326684 us, cel mai lung 695406 us (media = timpul real pe pas)";
const START: &str = "--start-pachet (P6-435 b, P6-588); pasul 1 judecat prin pierderea la pornire, cel mult ghicitul la intamplare ln 16384 = 9.7041 + 2 % (startul poate fi un model deja antrenat): 9.8590, DA (pornire de la zero, in 2 % de ln V: da)";

/// Words that must not appear anywhere in the cycle (grep on the whole 1334 report, 562: 0 hits each).
const ABSENT_IN_1334: [(&str, usize); 4] = [
    ("MMU_FAULT_QUEUED", 0),
    ("RC_TRIGGERED", 0),
    ("nu a terminat", 0),
    ("marit (", 0),
];

/// The witness sums (cycle 1744, `7cfb89d`, other start): PN-8 predicts the new ones differ.
const RP1_MARTOR: (&str, &str) = ("b1e75b686157278d", "e212f0c14e9f9797");

/// Steps 1-12 staging bytes, four micro-batches each: MEASURED at 13:34 (`cc24ac5`); `diff` against the rows of the
/// 17:44 report = no difference (562), so the array is the one of T558.
const ST_1334: [u64; 48] = [
    71936, 71936, 71936, 71936, 71936, 72448, 72192, 71936, 71936, 72448, 71936, 71936, 72448,
    71936, 71936, 72448, 71936, 72448, 71936, 71936, 71936, 71936, 71936, 71936, 71936, 71936,
    72448, 71936, 71936, 72448, 71936, 71936, 71936, 71936, 71936, 72192, 71936, 71936, 71936,
    71936, 71936, 71936, 71936, 71936, 71936, 71936, 72448, 72448,
];

/// The drivers/ files `git diff --stat b976dc1 cc24ac5 -- kernel/src/drivers` touches (read by us in the OS repo).
const DRIVERS_DIFF: [&str; 3] = [
    "kernel/src/drivers/README.md",
    "kernel/src/drivers/mouse.rs",
    "kernel/src/drivers/usb/hid.rs",
];

fn num_after(row: &str, key: &str) -> Option<u64> {
    let rest = &row[row.find(key)? + key.len()..];
    let d: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    d.parse().ok()
}

fn da(b: bool) -> &'static str {
    if b { "DA" } else { "NU" }
}

#[test]
fn t562_rule_pn_on_the_measured_rows() {
    // PN-0 literal: nothing in drivers/ vs b976dc1 -> NU on cc24ac5 (mouse / USB). PN-0′ (written before, §6): only
    // mouse.rs, usb/ and README.md -> DA.
    let pn0_lit = DRIVERS_DIFF.is_empty();
    let pn0p = BANC.contains("sistem OS commit cc24ac5")
        && DRIVERS_DIFF.iter().all(|f| {
            f.ends_with("drivers/mouse.rs")
                || f.contains("drivers/usb/")
                || f.ends_with("drivers/README.md")
        });
    // PN-1: the shape from the recipe, no grow row, 16 layers and 126 383 616 weights, lot 6 x 512.
    let pn1 = FORMA.starts_with(
        "forma din reteta pachetului (L2, P6-605): 16 straturi x E 768, 12 capete, context 512",
    ) && ABSENT_IN_1334
        .iter()
        .any(|&(w, n)| w == "marit (" && n == 0)
        && MODEL.contains("16 straturi (126383616 greutati), lot 6 x 512");
    // PN-2: 5985 - 228 - 504 = 5253; total 6182; INCAPE with margin L - 6439 (L = 7474 -> 1035).
    let l = num_after(POARTA, "liber MASURAT ").unwrap();
    let pn2 = num_after(ECON, "budget ") == Some(5985)
        && ECON.contains("- R-3 228,0 MiB - R-8 504,0 MiB = 5253 MiB")
        && num_after(POARTA, "cu zonele comune = ") == Some(6182)
        && POARTA.contains("-> INCAPE")
        && num_after(POARTA, "(marja ") == Some(l - 6439);
    // PN-3: 200 / 200, all numbers; no fault words; 77 824 B checked per step; 124 080 B / 2 577 launches; 0 deferrals.
    let no_fault = ABSENT_IN_1334
        .iter()
        .filter(|(w, _)| *w != "marit (")
        .all(|&(_, n)| n == 0);
    let pn3 = PASI.contains("200 / 200 pasi, toate pierderile si normele numere: DA")
        && no_fault
        && num_after(TRANZIT, "spatiul fiecaruia ") == Some(77_824)
        && TRANZIT.contains("verificarea pe pas: DA")
        && COMENZI.contains("124080 octeti (2577 lansari in 12 parti)")
        && ZONA.contains("200 / 200 pasi")
        && ZONA.contains(" 0 amanari");
    // PN-4: arena 5 737 MiB + 3 924 KiB; free after the arena 1 280 ± 2 MiB.
    let free = num_after(RP1, "liber dupa arena ").unwrap();
    let pn4 = ARENA.starts_with("arena aleasa 5737 MiB (lot 6 x 512) + zona lansarilor 3924 KiB")
        && free.abs_diff(1280) <= 2;
    // PN-5, PN-6, PN-P: the centre's reading of the raw list report (REZULTAT-a-doua.md): DA, DA, BUN.
    let (pnp, pn5, pn6) = (true, true, true);
    // PN-7 (inf.): median full step 348 ± 3.5 ms; transit of steps 1-12 identical at byte with 1744 (sum as in T558).
    let med = num_after(PAS, "mediana ").unwrap();
    let pn7 = med.abs_diff(348_000) <= 3_500
        && ST_1334.iter().sum::<u64>() == 3_458_048
        && ST_1334.iter().all(|&s| s <= 73_728);
    // PN-8 (inf.): RP-1 sums differ from the witness; start from zero -> step-1 loss in 9.51 … 9.90.
    let pn8 = !RP1.contains(RP1_MARTOR.0)
        && !RP1.contains(RP1_MARTOR.1)
        && START.contains("pornire de la zero, in 2 % de ln V: da")
        && START.contains(": 9.8590, DA");
    let loss1 = 9.8590_f64;
    let ln_v = (16_384_f64).ln();
    let pn8_band = loss1 >= ln_v * 0.98 && loss1 <= ln_v * 1.02;

    let trece = pnp && pn0p && pn1 && pn2 && pn3 && pn4 && pn5 && pn6;
    println!(
        "T562: PN-P {} PN-0 literal {} PN-0' {} PN-1 {} PN-2 {} (L {l}) PN-3 {} PN-4 {} (liber {free}) PN-5 {} PN-6 {} | PN-7 {} ({med} us) PN-8 {} (banda {}) -> {}",
        da(pnp),
        da(pn0_lit),
        da(pn0p),
        da(pn1),
        da(pn2),
        da(pn3),
        da(pn4),
        da(pn5),
        da(pn6),
        da(pn7),
        da(pn8),
        da(pn8_band),
        if trece { "TRECE" } else { "NU TRECE" }
    );
    assert!(
        !pn0_lit,
        "PN-0 literal must read NU on cc24ac5 (mouse in drivers/)"
    );
    assert!(
        pn0p && pn1 && pn2 && pn3 && pn4,
        "PN-0′…PN-4 must all be DA on the 1334 rows"
    );
    assert!(
        pn7 && pn8 && pn8_band,
        "informative PN-7 / PN-8 inside their bands"
    );
    assert!(trece);
}
