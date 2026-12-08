//! T456 (CALCUL, written BEFORE any F7 number from the board: os-629 had not run when this was pushed): C-173 F — the
//! reader of the OS's per-program line for `--pas-atentie-fa` (P6-407, from os-630 on) and the verdict against the bands
//! of `docs/C-173_ATENTIA_PROPRIE_PLAN.md` §13.4 (F-6 / F-7) and §25 (F-6' / F-7'), unchanged. Plan: §26.
//!
//! The sample lines are built with the exact format strings of the OS (`kernel/src/drivers/gpu_i14.rs`, P6-405 / P6-407,
//! read from the public `cyber-universe` repo); the numbers in them are INVENTED test values, not board results.

use nvidia_ga104::f7_verdict::{
    F6P_PROGRAMS, F6P_STEP, F7P_STEP12, FaProfile, Place, Rule, judge_f6, judge_f7,
    parse_fa_arena_mib, parse_fa_profile, report_f6, rule,
};

/// The OS's P6-407 line, same format string (`{}.{:03}` ms), with invented values.
fn os_line(steps: u32, us: [u32; 4]) -> String {
    let ms = |u: u32| format!("{}.{:03}", u / 1000, u % 1000);
    let total: u32 = us.iter().sum();
    format!(
        "[ 2301.1] kronos: lant: gpu0: kronos --gpu: antrenare #513 pe placa (arena in VRAM): --pas-atentie-fa pe program (mediana pe {} pasi, ms pe pas): attn_fwd_fa {}, attn_dsum {}, attn_back_kv_fa {}, attn_back_tile_tc16_h16_dq {}; F7 in total {} (Cyber-GPU F-6': 9,4-13,5 ms la #513 lot 6)",
        steps,
        ms(us[0]),
        ms(us[1]),
        ms(us[2]),
        ms(us[3]),
        ms(total)
    )
}

/// The OS's P6-405 line (counts + arena), same format string.
fn os_arena_line(mib: u32) -> String {
    format!(
        "[ 2300.9] kronos: lant: gpu0: kronos --gpu: antrenare #513 pe placa (arena in VRAM): --pas-atentie-fa: 12 attn_fwd_fa, 12 attn_dsum (noi), 12 attn_back_kv_fa, 12 attn_back_tile_tc16_h16_dq pe pas; arena {} MiB (Plan::with_flash; Cyber-GPU, #513 lot 6: 12 / 12 / 12 / 12, 3 826,5 MiB); profilul: timpul lui attn_dsum adunat la kv-ul de dupa el, numele de dinainte de F7",
        mib
    )
}

#[test]
fn t456a_parse_the_os_line_last_wins() {
    let text = format!(
        "alt rand\n{}\n{}\nalt rand",
        os_line(9, [2_000, 400, 6_000, 1_900]),
        os_line(9, [2_410, 432, 8_350, 1_920])
    );
    let p = parse_fa_profile(&text).expect("rândul P6-407");
    assert_eq!(
        p,
        FaProfile {
            steps: 9,
            fwd_us: 2_410,
            dsum_us: 432,
            kv_us: 8_350,
            dq_us: 1_920,
            total_us: 13_112
        }
    );
    assert_eq!(p.programs()[2], ("attn_back_kv_fa", 8_350));
}

#[test]
fn t456b_refusals() {
    // No line at all.
    assert_eq!(parse_fa_profile("nimic"), None);
    // A total that is not the sum of the four.
    let bad =
        os_line(9, [2_000, 400, 6_000, 1_900]).replace("F7 in total 10.300", "F7 in total 11.300");
    assert_ne!(bad, os_line(9, [2_000, 400, 6_000, 1_900]));
    assert_eq!(parse_fa_profile(&bad), None);
    // A value without its three decimals.
    let bad = os_line(9, [2_000, 400, 6_000, 1_900]).replace("attn_dsum 0.400", "attn_dsum 0.4");
    assert_eq!(parse_fa_profile(&bad), None);
    // A missing program.
    let bad = os_line(9, [2_000, 400, 6_000, 1_900]).replace("attn_dsum 0.400, ", "");
    assert_eq!(parse_fa_profile(&bad), None);
    // A bad line does not hide a good one before it.
    let text = format!("{}\n{}", os_line(5, [2_000, 400, 6_000, 1_900]), bad);
    assert_eq!(parse_fa_profile(&text).map(|p| p.steps), Some(5));
}

#[test]
fn t456c_arena() {
    assert_eq!(parse_fa_arena_mib(&os_arena_line(3_826)), Some(3_826));
    // The P6-407 line is not read as the arena line.
    assert_eq!(
        parse_fa_arena_mib(&os_line(9, [2_000, 400, 6_000, 1_900])),
        None
    );
    let v = judge_f7(120_000, 70_338, Some(3_826));
    assert_eq!(v.arena, Some(Place::In));
    assert_eq!(
        judge_f7(120_000, 70_338, Some(3_830)).arena,
        Some(Place::Above)
    );
    assert_eq!(judge_f7(120_000, 70_338, None).arena, None);
}

#[test]
fn t456d_f6_verdict_on_invented_numbers() {
    let p = parse_fa_profile(&os_line(9, [2_410, 432, 8_350, 1_920])).unwrap();
    // Witness 70,338 ms (os-624), invented F7 row 68,200 ms.
    let v = judge_f6(&p, 70_338, 68_200, true);
    assert_eq!(v.attn_f6, Place::Above); // 13,112 > 12,2
    assert_eq!(v.attn_f6p, Place::In); // 9,4–13,5
    assert_eq!(v.programs, [Place::In, Place::In, Place::Above, Place::In]);
    assert!(v.f6pa, "only kv out, slow side");
    assert!(v.kv_replan, "kv 8,35 > 8,1 ms");
    assert_eq!(v.step_f6, Place::Above); // 68,2 > 68,0
    assert_eq!(v.step_f6p, Place::In);
    assert_eq!(v.gain_us, 2_138);
    assert_eq!(v.rule, Rule::Default);
    // Two programs out → F-6'a not confirmed; kv fast → no replan.
    let p2 = FaProfile {
        steps: 9,
        fwd_us: 3_100,
        dsum_us: 432,
        kv_us: 5_000,
        dq_us: 1_920,
        total_us: 10_452,
    };
    let v2 = judge_f6(&p2, 70_338, 66_000, true);
    assert_eq!(
        v2.programs,
        [Place::Above, Place::In, Place::Below, Place::In]
    );
    assert!(!v2.f6pa);
    assert!(!v2.kv_replan);
    // Losses outside the tolerance: out, however fast.
    assert_eq!(judge_f6(&p2, 70_338, 60_000, false).rule, Rule::Out);
}

#[test]
fn t456e_rule_edges() {
    assert_eq!(rule(true, 70_000, 69_000), Rule::Default); // 1,000 ms exactly
    assert_eq!(rule(true, 70_000, 69_001), Rule::BigLotOnly);
    assert_eq!(rule(true, 70_000, 69_700), Rule::BigLotOnly); // 0,300 exactly
    assert_eq!(rule(true, 70_000, 69_701), Rule::Lot12Only);
    assert_eq!(rule(true, 70_000, 71_000), Rule::Lot12Only); // slower
    assert_eq!(rule(false, 70_000, 60_000), Rule::Out);
}

#[test]
fn t456f_f7_gain_matches_the_written_bands() {
    // §25: F-7' 119,6–127,9 ms ↔ +10,0…+17,6 % against the os-624 witness (70,34 ms).
    let fast = judge_f7(F7P_STEP12.lo, 70_340, None);
    let slow = judge_f7(F7P_STEP12.hi, 70_340, None);
    assert_eq!(fast.gain_permille, 176);
    assert_eq!(slow.gain_permille, 100);
    assert_eq!(fast.step_f7p, Place::In);
    assert_eq!(fast.step_f7, Place::In);
    assert_eq!(judge_f7(112_000, 70_340, None).step_f7, Place::Below);
    assert_eq!(judge_f7(130_000, 70_340, None).step_f7p, Place::Above);
}

#[test]
fn t456g_bands_are_the_written_ones() {
    // §25.2, unchanged: the four program bands add up to the F-6' attention band's ends ±, and the step band is §25's.
    let lo: u32 = F6P_PROGRAMS.iter().map(|b| b.lo).sum();
    let hi: u32 = F6P_PROGRAMS.iter().map(|b| b.hi).sum();
    assert_eq!((lo, hi), (9_410, 13_540)); // §25: 9,4–13,5 ms
    assert_eq!((F6P_STEP.lo, F6P_STEP.hi), (65_300, 69_400));
}

#[test]
fn t456h_report_in_words() {
    let p = parse_fa_profile(&os_line(9, [2_410, 432, 8_350, 1_920])).unwrap();
    let r = report_f6(&p, &judge_f6(&p, 70_338, 68_200, true));
    assert_eq!(r.len(), 9);
    assert!(r[0].starts_with("F-6 (vechi) atentia 13,112 ms: PESTE banda"));
    assert!(r[3].contains("attn_back_kv_fa: 8,350 ms") && r[3].ends_with("PESTE banda (mai rau)"));
    assert!(r[8].contains("-2,138 ms") && r[8].contains("IMPLICIT"));
    for l in &r {
        println!("{l}");
    }
}
