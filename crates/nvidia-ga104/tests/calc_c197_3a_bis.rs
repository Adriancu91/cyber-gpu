//! T462 (CALCUL pe rânduri scrise de mână în formatul OS-ului; NU cifre de pe placă, NU SIMULARE de placă): C-197 —
//! citirea mecanică a verdictului după treapta 3A bis (`docs/C-197_0X20.md` §4, scris ÎNAINTE de probă;
//! `docs/C-197_3A_BIS_VERDICT.md`). Formatul rândurilor e cel din OS (`gpu_golden.rs`: `watch_summary_line` și rândul
//! „kw 0x20 notat (C-197) la …”, P6-438). Testul nu schimbă nicio regulă: fixează cum se citesc.

use nvidia_ga104::c197_verdict::{Answer, judge, parse_report};

const P: &str = "[ 7215.001] gpu: test-placa";

fn summary(c197: &str, stop: &str) -> String {
    format!(
        "{P}: kw ceas termic rezumat: 14400 citiri, temperatura 41..67 grade C, puterea maxima 284000 mW, citiri cu tabloul neschimbat 0{c197}{stop}\n"
    )
}

#[test]
fn t462_no_0x20_rule_stays() {
    // What the hub shows for 3A bis: no stop, and (if the summary has no C-197 part) no stretch.
    let text = format!("{P}: pas 100000\n{}", summary("", ""));
    let run = parse_report(&text).expect("summary");
    assert_eq!(run.stretches, 0);
    let v = judge(&run, None);
    assert_eq!(v.p1_0x20_back, Answer::No);
    assert_eq!(v.p2_step_within_2pc, Answer::NotApplicable);
    assert_eq!(v.p3_no_guard, Answer::Yes);
    assert_eq!(v.back_to_immediate_stop, Answer::No);
}

#[test]
fn t462_stretches_read_from_os_format() {
    // The exact strings of the OS QEMU test (gpu_tur.rs, P6-438).
    let text = format!(
        "{P}: kw 0x20 notat (C-197) la 51000 ms (60 grade C, ceasul nucleului 1905 MHz, motivele 0x24): lucrul continua\n{}",
        summary(
            "; 0x20 notat (C-197): 1 intinderi, 115000 ms in total, cea mai lunga 115000 ms, ceasul minim 976 la mie din maximul fara 0x20",
            ""
        )
    );
    let run = parse_report(&text).unwrap();
    assert_eq!(
        (
            run.stretches,
            run.ms_total,
            run.ms_longest,
            run.clock_min_permille
        ),
        (1, 115_000, 115_000, Some(976))
    );
    assert_eq!(run.stretch_lines, vec![51_000]);
    assert!(!run.stretch_stop && !run.watch_stop);
    // Step times not in the report: P2 and the 5 % part cannot be decided, P1 / P3 can.
    let v = judge(&run, None);
    assert_eq!(v.p1_0x20_back, Answer::Yes);
    assert_eq!(v.p2_step_within_2pc, Answer::Undecided);
    assert_eq!(v.p3_no_guard, Answer::Yes);
    assert_eq!(v.back_to_immediate_stop, Answer::Undecided);
    // With the step times: +1,5 % → P2 yes, rule stays; +2,1 % → P2 no, rule stays; +5,1 % → back to the stop.
    assert_eq!(judge(&run, Some(15)).p2_step_within_2pc, Answer::Yes);
    assert_eq!(judge(&run, Some(15)).back_to_immediate_stop, Answer::No);
    assert_eq!(judge(&run, Some(21)).p2_step_within_2pc, Answer::No);
    assert_eq!(judge(&run, Some(50)).back_to_immediate_stop, Answer::No);
    assert_eq!(judge(&run, Some(51)).back_to_immediate_stop, Answer::Yes);
    assert_eq!(judge(&run, Some(-20)).p2_step_within_2pc, Answer::Yes);
}

#[test]
fn t462_guards_and_clock() {
    // A guard (stretch line with OPRIRE, or the watch's stop in the summary) → back to the immediate stop.
    let text = format!(
        "{P}: kw 0x20 notat (C-197) la 9000 ms (61 grade C, ceasul nucleului 1900 MHz, motivele 0x24): OPRIRE (garda C-197 sau alt motiv)\n{}",
        summary(
            "; 0x20 notat (C-197): 1 intinderi, 300000 ms in total, cea mai lunga 300000 ms, ceasul minim 974 la mie din maximul fara 0x20",
            "; oprirea ceasului: incetinire, temperatura cea mai mare citita 62 grade C"
        )
    );
    let run = parse_report(&text).unwrap();
    assert!(run.stretch_stop && run.watch_stop);
    let v = judge(&run, Some(0));
    assert_eq!(v.p3_no_guard, Answer::No);
    assert_eq!(v.back_to_immediate_stop, Answer::Yes);
    // The watch's stop in the summary with a stretch but no OPRIRE on the stretch line → still a guard.
    let late = summary(
        "; 0x20 notat (C-197): 1 intinderi, 300000 ms in total, cea mai lunga 300000 ms, ceasul minim 980 la mie din maximul fara 0x20",
        "; oprirea ceasului: incetinire, temperatura cea mai mare citita 61 grade C",
    );
    let v = judge(&parse_report(&late).unwrap(), Some(0));
    assert_eq!(v.p3_no_guard, Answer::No);
    assert_eq!(v.back_to_immediate_stop, Answer::Yes);
    // A stop without any 0x20 (e.g. 85 °C) is the old rule, not a verdict on 0x20.
    let hot = summary(
        "",
        "; oprirea ceasului: fierbinte, temperatura cea mai mare citita 85 grade C",
    );
    let v = judge(&parse_report(&hot).unwrap(), None);
    assert_eq!(v.p1_0x20_back, Answer::No);
    assert_eq!(v.back_to_immediate_stop, Answer::No);
    // Clock 899 ‰ → P3 no (the rule itself only looks at the guards and the step time).
    let low = summary(
        "; 0x20 notat (C-197): 2 intinderi, 8000 ms in total, cea mai lunga 5000 ms, ceasul minim 899 la mie din maximul fara 0x20",
        "",
    );
    let v = judge(&parse_report(&low).unwrap(), Some(3));
    assert_eq!(v.p3_no_guard, Answer::No);
    assert_eq!(v.back_to_immediate_stop, Answer::No);
    // Clock not read → P3 undecided.
    let unread = summary(
        "; 0x20 notat (C-197): 1 intinderi, 1000 ms in total, cea mai lunga 1000 ms, ceasul minim necitit",
        "",
    );
    let run = parse_report(&unread).unwrap();
    assert_eq!(run.clock_min_permille, None);
    assert_eq!(judge(&run, Some(0)).p3_no_guard, Answer::Undecided);
}

#[test]
fn t462_missing_summary_is_not_judged() {
    // Journal rows "kw ceas termic rezumat: 0x20 notat (C-197), intinderi" are not the OS summary line.
    let text =
        format!("{P}: kw ceas termic rezumat: 0x20 notat (C-197), intinderi = 3\n{P}: pas 53289\n");
    assert_eq!(parse_report(&text), None);
}
