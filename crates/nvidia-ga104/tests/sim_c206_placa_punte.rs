//! T496 — C-206 point 5, SIMULARE: what the Claude bridge may say about the video card (`gsp::card_view`), from a
//! copy of the last dashboard and the clock, with synthetic dashboards. Checked: the four views, the 10 s rule, an
//! unknown or backwards age, the 80 / 85 / 70 °C bands, unread sections, and that no stale value is ever presented
//! as current. Nothing here says what the RTX 3070 Ti answers.

use nvidia_ga104::gsp::card_view::{
    Band, CardFacts, CardSnapshot, CardView, bridge_text, classify, may_start_now, reasons_short,
    value_age_ms,
};
use nvidia_ga104::gsp::rusd::{Dashboard, reason};
use nvidia_ga104::gsp::rusd_watch::ThermalLimits;

const L: ThermalLimits = ThermalLimits::PROPOSED;
const PRESENT_POLLING: CardFacts = CardFacts {
    present: true,
    polling: true,
};
const PRESENT_IDLE: CardFacts = CardFacts {
    present: true,
    polling: false,
};

fn dash(temp_c: i32, reasons: u32) -> Dashboard {
    Dashboard {
        temp_x256: Some(temp_c * 256 + 128),
        clk_graphics_mhz: Some(1_800),
        clk_memory_mhz: Some(9_501),
        pstate_mask: Some(1),
        load_gpu: Some(97),
        load_mem: Some(60),
        reasons: Some(reasons),
        avg_power_mw: Some(231_456),
        power_limit_mw: Some(290_000),
        sections: 0x7f,
        busy: 0,
    }
}

fn snap(temp_c: i32, reasons: u32, read_at_ms: u64, value_age_ms: Option<u64>) -> CardSnapshot {
    CardSnapshot {
        dash: dash(temp_c, reasons),
        read_at_ms,
        value_age_ms,
        watch_stopped: false,
    }
}

#[test]
fn t496a_missing_card() {
    let v = classify(
        CardFacts {
            present: false,
            polling: false,
        },
        None,
        1_000,
        &L,
    );
    assert_eq!(v, CardView::Missing);
    assert!(bridge_text(&v, &L).starts_with("placa video: LIPSESTE"));
    assert_eq!(may_start_now(&v, &L), None);
}

#[test]
fn t496b_live_fresh_values_are_measured() {
    let s = snap(75, 0, 100_000, Some(0));
    let v = classify(PRESENT_POLLING, Some(&s), 102_500, &L);
    assert_eq!(
        v,
        CardView::Live {
            snap: s,
            age_ms: 2_500
        }
    );
    let t = bridge_text(&v, &L);
    assert!(t.starts_with("placa video: LUCREAZA"), "{}", t);
    assert!(t.contains("MASURAT acum 2 s: temperatura 75 C, puterea 231.4 W din limita 290 W"));
    assert!(t.contains("ceasul nucleului 1800 MHz, memoria 9501 MHz, stare P0, incarcarea 97 %"));
    assert!(t.contains("sub pragul de avertizare (80 C)"));
    assert!(t.contains("NU ar porni acum"), "75 C > 70 C: {}", t);
    assert_eq!(may_start_now(&v, &L), Some(false));
}

#[test]
fn t496c_the_10_s_rule_includes_the_value_age() {
    // read 4 s ago, but the mark was already 7 s old at reading: 11 s > 10 s.
    let s = snap(60, 0, 100_000, Some(7_000));
    assert_eq!(value_age_ms(&s, 104_000), Some(11_000));
    let v = classify(PRESENT_POLLING, Some(&s), 104_000, &L);
    assert!(matches!(
        v,
        CardView::Silent {
            age_ms: Some(11_000),
            ..
        }
    ));
    let t = bridge_text(&v, &L);
    assert!(t.starts_with("placa video: TABLOU MUT"), "{}", t);
    assert!(!t.contains("MASURAT"), "{}", t);
    assert!(t.contains("ultima citire (NU e de acum)"));
    assert_eq!(may_start_now(&v, &L), None);
    // exactly 10 s is still live (the watch stops only past `silent_ms`).
    let v = classify(PRESENT_POLLING, Some(&s), 103_000, &L);
    assert!(matches!(v, CardView::Live { age_ms: 10_000, .. }));
}

#[test]
fn t496d_unknown_or_backwards_age_is_never_live() {
    let s = snap(50, 0, 100_000, None);
    assert!(matches!(
        classify(PRESENT_POLLING, Some(&s), 100_001, &L),
        CardView::Silent { age_ms: None, .. }
    ));
    let s = snap(50, 0, 100_000, Some(0));
    assert!(matches!(
        classify(PRESENT_POLLING, Some(&s), 99_000, &L),
        CardView::Silent { age_ms: None, .. }
    ));
    let v = classify(PRESENT_POLLING, None, 5, &L);
    assert_eq!(
        v,
        CardView::Silent {
            snap: None,
            age_ms: None
        }
    );
    assert!(bridge_text(&v, &L).contains("varsta ultimei valori necunoscuta"));
}

#[test]
fn t496e_idle_never_says_measured_now() {
    let s = snap(71, 0, 1_000_000, Some(0));
    let v = classify(PRESENT_IDLE, Some(&s), 1_000_000 + 25 * 60_000, &L);
    assert_eq!(
        v,
        CardView::Idle {
            last: Some((s, 25 * 60_000))
        }
    );
    let t = bridge_text(&v, &L);
    assert!(t.starts_with("placa video: ODIHNA"), "{}", t);
    assert!(t.contains("temperatura de acum nu se vede"));
    assert!(t.contains("ultima citire (NU e de acum), acum 25 min: temperatura 71 C"));
    assert!(!t.contains("MASURAT"));
    assert!(!t.contains("paznicul ("));
    assert_eq!(may_start_now(&v, &L), None);
    // a fresh copy while idle is still idle (GSP-RM no longer polls).
    let v = classify(PRESENT_IDLE, Some(&s), 1_000_500, &L);
    assert!(matches!(v, CardView::Idle { last: Some(_) }));
    // nothing since boot.
    let v = classify(PRESENT_IDLE, None, 7, &L);
    assert!(bridge_text(&v, &L).contains("nicio citire de la pornire"));
}

#[test]
fn t496f_bands_at_the_limits() {
    assert_eq!(Band::of(&L, 70), Band::Cool);
    assert_eq!(Band::of(&L, 71), Band::Normal);
    assert_eq!(Band::of(&L, 79), Band::Normal);
    assert_eq!(Band::of(&L, 80), Band::Warn);
    assert_eq!(Band::of(&L, 84), Band::Warn);
    assert_eq!(Band::of(&L, 85), Band::Stop);
    for (t, want) in [
        (70, "la sau sub 70 C, rece"),
        (80, "AVERTIZARE: la sau peste 80 C"),
        (85, "OPRIRE: la sau peste 85 C"),
    ] {
        let s = snap(t, 0, 0, Some(0));
        let txt = bridge_text(&classify(PRESENT_POLLING, Some(&s), 0, &L), &L);
        assert!(txt.contains(want), "{} C: {}", t, txt);
    }
}

#[test]
fn t496g_may_start_only_cool_and_without_stop_reason() {
    let cool = snap(65, 0, 0, Some(0));
    let v = classify(PRESENT_POLLING, Some(&cool), 0, &L);
    assert_eq!(may_start_now(&v, &L), Some(true));
    assert!(bridge_text(&v, &L).contains("o lucrare noua ar putea porni"));
    let thermal = snap(65, reason::SW_THERMAL_SLOWDOWN, 0, Some(0));
    let v = classify(PRESENT_POLLING, Some(&thermal), 0, &L);
    assert_eq!(may_start_now(&v, &L), Some(false));
    assert!(bridge_text(&v, &L).contains("0x20: termic (software) (opreste)"));
    let mut stopped = cool;
    stopped.watch_stopped = true;
    let v = classify(PRESENT_POLLING, Some(&stopped), 0, &L);
    assert_eq!(may_start_now(&v, &L), Some(false));
    assert!(bridge_text(&v, &L).contains("paznicul a oprit lucrarea"));
}

#[test]
fn t496h_unread_sections_say_necitit_and_no_temperature_is_not_live() {
    let mut s = snap(60, 0, 0, Some(0));
    s.dash.avg_power_mw = None;
    s.dash.clk_memory_mhz = None;
    let t = bridge_text(&classify(PRESENT_POLLING, Some(&s), 0, &L), &L);
    assert!(t.contains("puterea necitit"), "{}", t);
    assert!(t.contains("memoria necitit"));
    s.dash.temp_x256 = None;
    let v = classify(PRESENT_POLLING, Some(&s), 0, &L);
    assert!(matches!(v, CardView::Silent { .. }), "{:?}", v);
}

#[test]
fn t496i_reasons_by_name() {
    assert_eq!(reasons_short(0), "niciunul");
    assert_eq!(reasons_short(reason::GPU_IDLE), "0x1: repaus");
    assert_eq!(
        reasons_short(reason::SW_POWER_CAP | reason::HW_POWER_BRAKES_SLOWDOWN | 0x400),
        "0x484: plafonul de putere, franele de putere (opreste), alti biti 0x400"
    );
}
