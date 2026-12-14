//! T471 (CALCUL, written BEFORE any K1 run in the OS, `docs/C-201_P3_K1_REGULA.md`): the rule re-registered for the
//! K1 runs 1.6 / 1.7 (C-201 point 3): N1–N3 with the recipe's budget as the normal end, R-S1…R-S3, D1–D3 on quarters
//! asked only after an R-S2 `No`, and this crate's advice before the night. The `cand-691c` rows are MEASURED on the
//! board (copied unchanged from the hub for T470, `tests/date/c197_cand691c_os_1214_1809.txt`); every other line is
//! SYNTHETIC, in the OS formats (`gpu_i14.rs`, `gpu_golden.rs`, `auto.rs`), made here to check the reader. Nothing
//! here runs on (or simulates) the board.

use nvidia_ga104::c197_verdict::Answer;
use nvidia_ga104::c201_k1::*;

const CAND691C: &str = include_str!("date/c197_cand691c_os_1214_1809.txt");
const P: &str = "kronos: lant: gpu0: kronos --gpu: antrenare #513 pe placa (arena in VRAM)";

/// SYNTHETIC: one `procesorul in pasul` row; `prep` / `wait` µs, the rest fixed (whole = prep + wait + 14 000).
fn cpu(step: u64, prep: u64, wait: u64, nodes: u64) -> String {
    format!(
        "{P}: procesorul in pasul {step} (us): pregatit aici 2000, partile lui trimise aici 3000, pasul urmator pregatit \
         {prep}, asteptarea partilor {wait}, partile urmatoare trimise 3000, tabloul sub sarcina 2000, rezultatele + \
         jurnalul + randul 2000, tabloul dupa pas 2000; alocatorul a parcurs {nodes} noduri\n"
    )
}

/// SYNTHETIC: a whole K1 report of `n` steps. `slow` = from the middle on, preparation grows (the board waits);
/// `end_note` = the long-run line's note; `heap_after` MiB after the steps (766 before).
fn k1(n: u64, slow: bool, end_note: &str, heap_after: u64, chain: &str) -> String {
    let mut s = String::from(
        "== test pe placa din lista automata (P6-96, C-143): raport Cyber Universe OS ==\n",
    );
    s += &format!(
        "{P}: arena aleasa 1620 MiB (lot 6 x 512) + zona lansarilor 2956 KiB; VRAM liber 7474 MiB, cea mai lunga \
         bucata 7474 MiB, rezerva pastrata >= 256 MiB (fara plafon fix; DECIZII 25 nov 11:52/11:55)\n"
    );
    for k in 1..=6u64 {
        s += &format!(
            "pe parcurs 2026-12-16 01:00: #513 pasul {} din {n}: pierderea medie pe ultimii 5000 pasi 1.9000, pasul \
             intreg mediu 272000 us; heap 40 / 96 MiB; punct de control dupa pasul {}: 1121 MiB intr-un fisier, sha256 \
             0123456789abcdef, recitit\n",
            k * n / 6,
            k * n / 6
        );
    }
    s += &format!(
        "{P}: procesorul in pasi (P6-396): heap-ul inainte de pasi: folosit 766 MiB din 1261 MiB mapati; dupa pasi: \
         folosit {heap_after} MiB din 4255 MiB mapati\n"
    );
    let mut step = 100;
    while step <= n {
        let late = slow && step > n / 2;
        // Board alone: 255 ms waited after a 10 ms preparation; slow = the preparation outgrows the board.
        let (prep, wait, nodes) = if late {
            (400_000, 1_000, 900_000)
        } else {
            (10_000, 245_000, 20_000)
        };
        s += &cpu(step, prep, wait, nodes);
        step += 100;
    }
    s += &format!(
        "{P}: pierderea la pornire 4.6600, la ultimul pas 1.7700; greutatile la sfarsit: 98032128 citite, 0 care nu sunt numere\n"
    );
    s += &format!(
        "{P}: TRECE (pasul #513 cu arena in VRAM, toate numerele finite); rularea lunga (--pasi-513 80000, P6-431): \
         {n} / {n} pasi{end_note}, toate pierderile si normele numere: DA; pierderea medie pe ferestre de 500: prima \
         4.1000, ultima 1.7800\n"
    );
    s += "kronos: lant: gpu0: kw ceas termic rezumat: 1800 citiri, temperatura 41..68 grade C, puterea maxima 281000 mW\n";
    s += &format!(
        "REZULTAT TEST PLACA: kronos: lant: gpu0: rezultat lant: {chain}; antrenare #513 pe placa (arena in VRAM): TRECE (pasul)\n"
    );
    s
}

const BUDGET: &str = " (oprita la bugetul retetei dupa pasul 64000 din 80000, P6-435 f)";
const URGENT: &str = " (oprita de urgenta din hub dupa pasul 64000 din 80000, C-200)";
const CHAIN_OK: &str = "toti pasii au trecut (5150 scrieri)";

#[test]
fn t471a_calc_steps_in_budget() {
    // CALCUL: 152 min and 304 min at 271.1 ms per lot 6 × 4 step.
    assert_eq!(predicted_steps(K1_2H_BUDGET_S, K1_STEP_US), 33_640);
    assert_eq!(predicted_steps(K1_NIGHT_BUDGET_S, K1_STEP_US), 67_281);
    assert_eq!(predicted_steps(10, 0), 0);
}

#[test]
fn t471b_synthetic_budget_end_is_a_good_night() {
    let t = k1(64_000, false, BUDGET, 790, CHAIN_OK);
    assert_eq!(parse_end(&t), Some(RunEnd::Budget));
    let v = judge(&t, Some(278_000));
    assert_eq!(v.night.n1_heat, Answer::Yes);
    assert_eq!(v.night.n2_memory, Answer::Yes);
    assert_eq!(v.n3_errors, Answer::Yes);
    assert_eq!(
        (v.leak.rs1_heap, v.leak.rs2_speed, v.leak.rs3_power),
        (Answer::Yes, Answer::Yes, Answer::Yes)
    );
    assert_eq!(v.slow.d1_processor, Answer::NotApplicable);
    assert!(v.has_verdict() && v.good());
    assert_eq!(gate_for_night(&v, Answer::Yes), Gate::Ready);
    // G1 of the P6-470 probe not judged yet: the centre decides without this crate's advice.
    assert_eq!(gate_for_night(&v, Answer::Undecided), Gate::Undecided);
    // All steps (no note) is a normal end too.
    let all = k1(64_000, false, "", 790, CHAIN_OK);
    assert_eq!(parse_end(&all), Some(RunEnd::AllSteps));
    assert_eq!(judge(&all, Some(278_000)).n3_errors, Answer::Yes);
}

#[test]
fn t471c_synthetic_urgent_or_ore_max_is_n3_no() {
    // The OS writes n / R with n = R after an urgent stop too; the old N3 (3.8) would say `Yes`, the K1 rule says `No`.
    let t = k1(64_000, false, URGENT, 790, CHAIN_OK);
    assert_eq!(parse_end(&t), Some(RunEnd::Urgent));
    let v = judge(&t, Some(278_000));
    assert_eq!(v.n3_errors, Answer::No);
    assert!(v.has_verdict() && !v.good());
    assert_eq!(gate_for_night(&v, Answer::Yes), Gate::NotReady);
    // No final report (`== INTRERUPT`): N3 undecided, the night has no verdict.
    let cut = format!("{}== INTRERUPT\n", t.split("REZULTAT").next().unwrap());
    let v = judge(&cut, None);
    assert_eq!(v.n3_errors, Answer::Undecided);
    assert!(!v.has_verdict());
}

#[test]
fn t471d_synthetic_slow_run_asks_d1_d3() {
    // The second half: preparation 400 ms, the board waits 1 ms, the allocator walks 45 × more.
    let t = k1(64_000, true, BUDGET, 790, CHAIN_OK);
    let v = judge(&t, Some(140_000));
    assert_eq!(v.leak.rs2_speed, Answer::No);
    assert_eq!(v.leak.rs3_power, Answer::No);
    assert_eq!(
        (v.slow.d1_processor, v.slow.d2_allocator, v.slow.d3_prep),
        (Answer::Yes, Answer::Yes, Answer::Yes)
    );
    assert_eq!(gate_for_night(&v, Answer::Yes), Gate::NotReady);
    // The heap: +40 MiB over 64 000 steps ≤ 31.25 MiB? No → R-S1 `No` (N2 still `Yes`: ≤ 64 MiB between `pe parcurs`).
    let h = judge(&k1(64_000, false, BUDGET, 806, CHAIN_OK), Some(278_000));
    assert_eq!(
        (h.leak.rs1_heap, h.night.n2_memory),
        (Answer::No, Answer::Yes)
    );
}

#[test]
fn t471e_measured_cand691c_under_the_k1_reader() {
    // MEASURED (cand-691c, 20 000 steps, lot 6 without accumulation): only the heap row and the processor rows are in
    // the copy, so N1–N3 stay undecided, R-S1 / R-S2 `Yes` as in T470, D1–D3 not asked.
    let v = judge(CAND691C, None);
    assert_eq!(v.end, None);
    assert_eq!(v.n3_errors, Answer::Undecided);
    assert_eq!(
        (v.leak.rs1_heap, v.leak.rs2_speed),
        (Answer::Yes, Answer::Yes)
    );
    assert_eq!(v.leak.rs3_power, Answer::Undecided);
    assert_eq!(v.slow.d1_processor, Answer::NotApplicable);
    assert!(!v.has_verdict());
    assert_eq!(gate_for_night(&v, Answer::Yes), Gate::Undecided);
}
