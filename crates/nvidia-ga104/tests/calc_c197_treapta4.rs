//! T464 (CALCUL pe cifre de pe PLACĂ copiate din hub, nu SIMULARE): C-197 — treapta 4, prima noapte întreagă în OS
//! (`os-673`, 12 dec 18:34 → 13 dec, `test-placa --baza --date-reale --viteza-513 --lot-513 6 --pasi-513 400000
//! --punct-513 20000`). Rularea n-a scris raportul final (P6-444: oprirea la eliberarea memoriei de la capăt), deci
//! rândul de rezumat C-197 lipsește. Aici: (1) regula pentru rândul `antrenare punct-513` (scrisă înaintea cifrei),
//! (2) marginile pasului mediu din ceas (agentul OS din hub: pornit 18:34, ultimul semn 02:41 cu placa la 99 %, tăcere
//! înainte de tura următoare ~02:52), (3) citirea rândurilor `pe parcurs` pentru noaptea repetată.
//! `docs/C-197_TREAPTA4_VERDICT.md`.

use nvidia_ga104::c197_verdict::{
    Answer, mean_step_bounds_us, median_window_step_us, night_no_guard, parse_point_513,
    parse_progress_rows, parse_report, within_permille,
};

/// The reference step of 3A bis (`docs/C-197_3A_BIS_VERDICT.md`), µs.
const REF_3A_BIS_US: u64 = 70_750;

/// Seconds since 12 Dec 00:00 (Bucharest time).
const fn hm(day: u64, h: u64, m: u64) -> u64 {
    day * 86_400 + h * 3_600 + m * 60
}

#[test]
fn t464_no_summary_line_nothing_judged() {
    // A head of the same shape as what the stick kept (the 1 122-byte head of the list's report and the INTRERUPT part;
    // text written here, not copied). No summary line of the thermal watch → `parse_report` answers None, so P1 / P2 / the 0x20 stretches stay undecided.
    let head = "== lista automata ==\nin lucru: test-placa --baza --date-reale --viteza-513 --lot-513 6 --pasi-513 400000 --punct-513 20000\n== INTRERUPT ==\nrularea nu a terminat (ceasul de siguranta sau o blocare)\n";
    assert!(parse_report(head).is_none());
}

#[test]
fn t464_mean_step_bounds_from_the_clock() {
    // Steps + 20 checkpoints + set-up inside [18:34, silence]; silence after 02:40 (board at 99 % in tura 226, 02:41)
    // and before 02:52 (tura 231 never came). Checkpoints 46..98 s each (os-673 has no P6-442: ~65 s; the bounds take the
    // whole measured range), set-up before step 1 at most 300 s.
    let (lo, hi) = mean_step_bounds_us(
        hm(0, 18, 34),
        hm(1, 2, 40),
        hm(1, 2, 52),
        400_000,
        20,
        46,
        98,
        300,
    )
    .unwrap();
    assert_eq!((lo, hi), (67_250, 72_400));
    // ±1 % (the prediction): the interval straddles both bounds → undecided from the clock alone.
    assert_eq!(
        within_permille(lo, hi, REF_3A_BIS_US, 10),
        Answer::Undecided
    );
    // ±5 % (the rule's threshold, here on the mean, not per stretch): the whole interval is inside.
    assert_eq!(within_permille(lo, hi, REF_3A_BIS_US, 50), Answer::Yes);
    // Only if the steps really reached 400 000 (the punct-513 row below decides it).
}

#[test]
fn t464_bounds_reject_bad_inputs() {
    assert_eq!(mean_step_bounds_us(100, 50, 60, 10, 0, 0, 0, 0), None);
    assert_eq!(mean_step_bounds_us(0, 60, 50, 10, 0, 0, 0, 0), None);
    assert_eq!(mean_step_bounds_us(0, 50, 60, 0, 0, 0, 0, 0), None);
    assert_eq!(mean_step_bounds_us(0, 50, 60, 10, 1, 0, 100, 0), None);
}

/// The row as the OS writes it (`antrenare_model513.rs`, `61c14bd`), with an invented SHA (no board figure yet).
const POINT_END: &str = "antrenare punct-513: /cyberdate/punct513.bin: pasul 400000 din 400000; capatul rularii: DA (ultimul pas al rularii); pierderea la pas 1.234567; sha256 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef (citit in 15012 ms); 1130 MiB in 9 bucati; ceasul rularii 0 s";

#[test]
fn t464_point_at_end_means_no_guard() {
    let p = parse_point_513(POINT_END).unwrap();
    assert_eq!(
        (p.step, p.total, p.end_yes, p.stopped_note),
        (Some(400_000), Some(400_000), true, false)
    );
    assert!(p.sha256.is_some());
    assert_eq!(night_no_guard(&p), Answer::Yes);
}

#[test]
fn t464_point_before_end_is_undecided() {
    let row = "antrenare punct-513: /cyberdate/punct513.bin: pasul 380000 din 400000; capatul rularii: NU (o rulare a aceluiasi rand o reia de aici); pierderea la pas 1.2; sha256 NECITIT (eroare); 1130 MiB intr-un fisier; ceasul rularii 0 s";
    let p = parse_point_513(row).unwrap();
    assert_eq!((p.step, p.end_yes, p.sha256), (Some(380_000), false, None));
    // A guard or another stop after step 380 000: the row cannot tell → never "No" from here.
    assert_eq!(night_no_guard(&p), Answer::Undecided);
    let budget = "antrenare punct-513: x: pasul 9000 din 400000; capatul rularii: DA (oprita: buget); pierderea la pas 1; sha256 -";
    let b = parse_point_513(budget).unwrap();
    assert!(b.end_yes && b.stopped_note);
    assert_eq!(night_no_guard(&b), Answer::Undecided);
    let unknown = "antrenare punct-513: x: pasul ? din ?; capatul rularii: necunoscut";
    assert_eq!(
        night_no_guard(&parse_point_513(unknown).unwrap()),
        Answer::Undecided
    );
    assert!(
        parse_point_513(
            "antrenare punct-513: /cyberdate/punct513.bin: niciun punct de citit (lipsa)"
        )
        .is_none()
    );
}

#[test]
fn t464_progress_rows_median() {
    // The format of `gpu_i14.rs` (`61c14bd`), behind the list's `pe parcurs <time>: ` prefix; figures invented.
    let text = "\
pe parcurs 19:01:10: #513 pasul 20000 din 400000: pierderea medie pe ultimii 20000 pasi 1.9000, pasul intreg mediu 70800 us; heap 900 / 1024 MiB; punct de control x
pe parcurs 19:25:30: #513 pasul 40000 din 400000: pierderea medie pe ultimii 20000 pasi 1.8000, pasul intreg mediu 70700 us; heap 901 / 1024 MiB; punct de control y
pe parcurs 19:49:50: #513 pasul 60000 din 400000: pierderea medie pe ultimii 20000 pasi 1.7000, pasul intreg mediu 74500 us; heap 902 / 1024 MiB; punct de control z
pe parcurs 19:50:00: test-placa nr. 2: altceva
";
    let rows = parse_progress_rows(text);
    assert_eq!(rows.len(), 3);
    assert_eq!(
        (rows[2].step, rows[2].total, rows[2].mean_step_us),
        (60_000, 400_000, 74_500)
    );
    let m = median_window_step_us(&rows).unwrap();
    assert_eq!(m, 70_800);
    assert_eq!(within_permille(m, m, REF_3A_BIS_US, 10), Answer::Yes);
    assert_eq!(median_window_step_us(&[]), None);
}
