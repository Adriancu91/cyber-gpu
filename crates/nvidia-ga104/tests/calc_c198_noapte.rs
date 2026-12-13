//! T467 (CALCUL, written BEFORE the repeated night 13→14 Dec, `docs/C-198_3.8_VERDICT_NOAPTE.md`): the verdict of a
//! night in the OS (N1 heat, N2 memory, N3 the board's errors, N4 the E10 retry). The 11 Dec 18:03 rows are MEASURED on
//! the board, copied unchanged from the hub (`rezultate/os-automat/2026-12-11/ciclu-auto-20261211-1803.txt`) into
//! `tests/date/c198_noapte_os_1211_1803.txt`; every other line is SYNTHETIC, in the OS formats (`gpu_i14.rs`,
//! `gpu_golden.rs`, `ciclu.rs`, `auto.rs`), made here to check the reader. Nothing here runs on (or simulates) the board.

use nvidia_ga104::c197_verdict::Answer;
use nvidia_ga104::c198_noapte::*;

const DEC11: &str = include_str!("date/c198_noapte_os_1211_1803.txt");
const P: &str = "kronos: lant: gpu0: kronos --gpu: antrenare #513 pe placa (arena in VRAM)";

fn progress(step: u64, heap: u64, mean_us: u64) -> String {
    format!(
        "pe parcurs 2026-12-14 01:00: #513 pasul {step} din 400000: pierderea medie pe ultimii 20000 pasi 1.2500, \
         pasul intreg mediu {mean_us} us; heap {heap} / 96 MiB; punct de control dupa pasul {step}: 1121 MiB intr-un \
         fisier, sha256 0123456789abcdef, recitit\n"
    )
}

/// A whole night in the OS formats: `temp_max` °C, `heap_end` MiB, `done` steps of 400 000, the chain's stop.
fn night(temp_max: u32, heap_end: u64, done: u64, chain: &str, tail: &str) -> String {
    let mut s = String::from(
        "== test pe placa din lista automata (P6-96, C-143): raport Cyber Universe OS ==\n",
    );
    s += &format!(
        "{P}: arena aleasa 6013 MiB (lot 6 x 512) + zona lansarilor 2956 KiB; VRAM liber 7474 MiB, cea mai lunga \
         bucata 7474 MiB, rezerva pastrata >= 256 MiB (fara plafon fix; DECIZII 25 nov 11:52/11:55)\n"
    );
    for k in 1..=20u64 {
        let heap = if k == 20 { heap_end } else { 40 };
        s += &progress(k * 20_000, heap, 70_600 + k * 10);
    }
    s += &format!(
        "{P}: pierderea la pornire 1.0191, la ultimul pas 1.2400; greutatile la sfarsit: 98032128 citite, 0 care nu sunt numere\n"
    );
    s += &format!(
        "{P}: TRECE (pasul #513 cu arena in VRAM: pierderea porneste de la ln V si scade, toate numerele finite); rularea \
         lunga (--pasi-513 400000, P6-431): {done} / 400000 pasi, toate pierderile si normele numere: DA; pierderea medie \
         pe ferestre de 500: prima 1.0100, ultima 1.2400\n"
    );
    s += &format!(
        "kronos: lant: gpu0: kw ceas termic rezumat: 2741 citiri, temperatura 41..{temp_max} grade C, puterea maxima \
         280112 mW, citiri cu tabloul neschimbat 12{tail}\n"
    );
    s += &format!(
        "REZULTAT TEST PLACA: kronos: lant: gpu0: rezultat lant: {chain}; antrenare #513 pe placa (arena in VRAM): TRECE (pasul)\n"
    );
    s += "-- gata in 29040000 ms\n";
    s
}

#[test]
fn t467a_measured_dec11_refused_batch_is_memory_no() {
    // MEASURED 11 Dec 18:03: batch 12 asked, NU INCAPE, the OS fell back to batch 2; 200 / 200, 36..63 °C.
    let n = parse_night(DEC11);
    let t = n.thermal.expect("thermal summary");
    assert_eq!(
        (t.reads, t.temp_min_c, t.temp_max_c),
        (403, Some(36), Some(63))
    );
    assert_eq!(t.power_max_mw, Some(259_463));
    assert!(!t.stopped);
    let a = n.arena.expect("arena row");
    assert_eq!((a.arena_mib, a.batch, a.free_mib), (2935, 2, 7474));
    assert_eq!(n.long_run, Some((200, 200, true)));
    assert_eq!(n.chain_ok, Some(true));
    assert_eq!(n.e10, Some(E10::NotSeen));
    let v = judge(&n, 12);
    assert_eq!(v.n1_heat, Answer::Yes);
    assert!(!v.heat_warning);
    assert_eq!(v.n2_memory, Answer::No, "batch 12 refused = memory No");
    assert_eq!(v.n3_errors, Answer::Yes);
    assert_eq!(v.n4_e10, Answer::NotApplicable);
    assert!(v.has_verdict() && !v.good());
    // Judged as a batch-2 night the refusal line still counts.
    assert_eq!(
        judge(&n, 2).n2_memory,
        Answer::No,
        "NU INCAPE on a #513 line is a refusal"
    );
}

#[test]
fn t467b_good_night() {
    let n = parse_night(&night(
        67,
        41,
        400_000,
        "oprit la tur-dupa (5150 scrieri)",
        "",
    ));
    assert_eq!(n.progress.len(), 20);
    assert_eq!(n.heap_first_last_mib, Some((40, 41)));
    let v = judge(&n, 6);
    assert_eq!(
        (v.n1_heat, v.n2_memory, v.n3_errors),
        (Answer::Yes, Answer::Yes, Answer::Yes)
    );
    assert!(v.good() && v.has_verdict());
    assert_eq!(v.median_window_step_us, Some(70_700));
    assert_eq!(v.n4_e10, Answer::NotApplicable);
}

#[test]
fn t467c_first_night_shape_has_no_verdict() {
    // Like 12→13: only the `pe parcurs` rows, then `== INTRERUPT`, no summary, no final rows.
    let mut s = String::from(
        "== test pe placa din lista automata (P6-96, C-143): raport Cyber Universe OS ==\n",
    );
    for k in 1..=19u64 {
        s += &progress(k * 20_000, 40, 70_700);
    }
    s += "== INTRERUPT: nu a terminat (ceasul de siguranta sau o blocare) ==\n";
    let v = judge(&parse_night(&s), 6);
    assert_eq!(v.n1_heat, Answer::Undecided);
    assert_eq!(v.n2_memory, Answer::Undecided);
    assert_eq!(v.n3_errors, Answer::Undecided);
    assert!(!v.has_verdict());
    assert_eq!(v.median_window_step_us, Some(70_700));
}

#[test]
fn t467d_heat() {
    let warn = judge(
        &parse_night(&night(
            82,
            41,
            400_000,
            "toti pasii au trecut (5150 scrieri)",
            "",
        )),
        6,
    );
    assert_eq!(warn.n1_heat, Answer::Yes);
    assert!(warn.heat_warning);
    let hot = judge(
        &parse_night(&night(
            85,
            41,
            400_000,
            "toti pasii au trecut (5150 scrieri)",
            "",
        )),
        6,
    );
    assert_eq!(hot.n1_heat, Answer::No);
    let stop = judge(
        &parse_night(&night(
            66,
            41,
            123_456,
            "oprit la tur-dupa (5150 scrieri)",
            "; oprirea ceasului: OPRESTE (0x08), temperatura cea mai mare citita 66 grade C",
        )),
        6,
    );
    assert_eq!(stop.n1_heat, Answer::No);
    assert_eq!(
        stop.n3_errors,
        Answer::No,
        "123 456 of 400 000 steps with a final report"
    );
    // 0x20 noted by C-197 is read, not judged by N1.
    let c197 = parse_thermal(
        "x: kw ceas termic rezumat: 9 citiri, temperatura 50..66 grade C, puterea maxima 1 mW, citiri cu tabloul \
         neschimbat 0; 0x20 notat (C-197): 3 intinderi, 900 ms in total, cea mai lunga 400 ms, ceasul minim 980 la mie",
    )
    .unwrap();
    assert_eq!((c197.c197_stretches, c197.c197_longest_ms), (3, Some(400)));
}

#[test]
fn t467e_memory_and_errors() {
    let leak = judge(
        &parse_night(&night(
            66,
            300,
            400_000,
            "toti pasii au trecut (1 scrieri)",
            "",
        )),
        6,
    );
    assert_eq!(leak.n2_memory, Answer::No, "heap +260 MiB");
    let chain = judge(
        &parse_night(&night(
            66,
            41,
            400_000,
            "oprit la i8-gsp-init (1500 scrieri)",
            "",
        )),
        6,
    );
    assert_eq!(chain.n3_errors, Answer::No);
    let nan = night(66, 41, 400_000, "toti pasii au trecut (1 scrieri)", "").replace(
        "punct de control dupa pasul 200000: 1121 MiB intr-un fisier, sha256 0123456789abcdef, recitit",
        "punct de control dupa pasul 200000: 1121 MiB intr-un fisier, sha256 0123456789abcdef, recitit; ATENTIE: 7 valori care nu sunt numere",
    );
    let n = parse_night(&nan);
    assert_eq!(n.checkpoint_nonfinite, 7);
    assert_eq!(judge(&n, 6).n2_memory, Answer::No);
}

#[test]
fn t467f_e10_retry() {
    let first = "kronos: lant: gpu0: rezultat lant: oprit la i7-citit (1452 scrieri); E10 recunoscut (GSP-RM oprit singur)";
    let ok = format!(
        "REZULTAT TEST PLACA: kronos: lant: gpu0: rezultat lant: toti pasii au trecut (5150 scrieri); {P}: TRECE (x) \
         (E10 la prima incercare, reincercat o data: {first})\n"
    );
    assert_eq!(parse_night(&ok).e10, Some(E10::RetriedOk));
    assert_eq!(judge(&parse_night(&ok), 6).n4_e10, Answer::Yes);
    let bad = format!(
        "REZULTAT TEST PLACA: kronos: lant: gpu0: rezultat lant: oprit la i7-citit (1452 scrieri) \
         (E10 la prima incercare, reincercat o data: {first})\n"
    );
    assert_eq!(parse_night(&bad).e10, Some(E10::RetriedFailed));
    let none = format!("REZULTAT TEST PLACA: {first}; #513 NU a rulat pe placa\n");
    assert_eq!(parse_night(&none).e10, Some(E10::NotRetried));
    assert_eq!(judge(&parse_night(&none), 6).n4_e10, Answer::No);
}

#[test]
fn t467g_tally_towards_seven_nights() {
    let good = judge(
        &parse_night(&night(
            67,
            41,
            400_000,
            "toti pasii au trecut (1 scrieri)",
            "",
        )),
        6,
    );
    let bad = judge(
        &parse_night(&night(
            86,
            41,
            400_000,
            "toti pasii au trecut (1 scrieri)",
            "",
        )),
        6,
    );
    let none = judge(&parse_night("== INTRERUPT ==\n"), 6);
    assert_eq!(tally(&[good, bad, none, good]), (3, 2));
}
