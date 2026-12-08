//! T457 (CALCUL pe cifre MĂSURATE): C-173 F — primul rând FlashAttention F7 de pe placă (os-630, ciclurile automate
//! 2026-12-08 07:40 = martorul și 07:56 = același + `--pas-atentie-fa`, aceeași pornire, lot 6, date reale) citit mecanic cu
//! `nvidia_ga104::f7_verdict`, benzile §13.4 / §25 și regula §13.4 neschimbate (scrise înainte de cifre, T456).
//! Plan: `docs/C-173_ATENTIA_PROPRIE_PLAN.md` §27.
//!
//! Rândurile de mai jos sunt copiate din rapoartele OS-ului din hub (`rezultate/os-automat/2026-12-08/`), cu descrierea
//! datelor scurtată (`loturi (date reale)`); cifrele sunt cele MĂSURATE pe placă.

use nvidia_ga104::f7_verdict::{
    LOSS_TOL, Place, Rule, judge_f6, judge_f7, losses_verdict, parse_bench_row, parse_fa_arena_mib,
    parse_fa_profile, rel_devs, report_f6,
};

const WITNESS_0740: &str = "kronos: lant: gpu0: kronos --gpu: antrenare #513 pe placa (arena in VRAM): banc antrenare: sistem OS commit 2f42d3a1d2b455f2be8f84c47d9db8d71d7ba0f6 | model #513 | lot 6 x 512 | precizie mixt (f16 pe mm_tc, sume f32) | loturi (date reale) | atentia pe placi gen 3 | pasi 10 | ms pe pas 70.334 | simb/s 43677 | placa ms pe pas 70.459 | pierderea 1.0191 1.5879 1.7461 1.5478 1.3219 1.7576 1.2462 0.9952 1.6462 1.9514 | norma 2.2185 2.6196 2.6998 2.6540 2.6307 2.8514 2.3075 2.2374 2.5040 2.9290";

const F7_0756: &str = "kronos: lant: gpu0: kronos --gpu: antrenare #513 pe placa (arena in VRAM): --pas-atentie-fa: 12 attn_fwd_fa, 12 attn_dsum (noi), 12 attn_back_kv_fa, 12 attn_back_tile_tc16_h16_dq pe pas; arena 3827 MiB (Plan::with_flash; Cyber-GPU, #513 lot 6: 12 / 12 / 12 / 12, 3 826,5 MiB); profilul: timpul lui attn_dsum adunat la kv-ul de dupa el, numele de dinainte de F7
kronos: lant: gpu0: kronos --gpu: antrenare #513 pe placa (arena in VRAM): --pas-atentie-fa pe program (mediana pe 10 pasi, ms pe pas): attn_fwd_fa 1.539, attn_dsum 0.480, attn_back_kv_fa 4.148, attn_back_tile_tc16_h16_dq 1.876; F7 in total 8.043 (Cyber-GPU F-6': 9,4-13,5 ms la #513 lot 6)
kronos: lant: gpu0: kronos --gpu: antrenare #513 pe placa (arena in VRAM): banc antrenare: sistem OS commit 2f42d3a1d2b455f2be8f84c47d9db8d71d7ba0f6 | model #513 | lot 6 x 512 | precizie mixt (f16 pe mm_tc, sume f32) | loturi (date reale) | atentia pe placi gen 3 | pasi 10 | ms pe pas 63.907 | simb/s 48069 | placa ms pe pas 63.915 | pierderea 1.0187 1.5876 1.7466 1.5471 1.3223 1.7565 1.2475 0.9965 1.6452 1.9502 | norma 2.2145 2.6204 2.6790 2.9156 2.6185 2.8350 2.3031 2.2395 2.4969 2.9087";

/// Atenția martorului os-624 (14,46 ms, §25) — doar pentru câștigul atenției din raport.
const WITNESS_ATTN_US: u32 = 14_460;

#[test]
fn t457a_speed_bands() {
    let w = parse_bench_row(WITNESS_0740).expect("martorul");
    let f = parse_bench_row(F7_0756).expect("rândul F7");
    assert_eq!((w.step_us, f.step_us), (70_334, 63_907));
    let p = parse_fa_profile(F7_0756).expect("P6-407");
    assert_eq!(
        (p.fwd_us, p.dsum_us, p.kv_us, p.dq_us, p.total_us),
        (1_539, 480, 4_148, 1_876, 8_043)
    );
    assert_eq!(parse_fa_arena_mib(F7_0756), Some(3_827));
    assert_eq!(judge_f7(0, 0, Some(3_827)).arena, Some(Place::In)); // F-7a

    let lv = losses_verdict(&w.losses, &f.losses).unwrap();
    let v = judge_f6(&p, w.step_us, f.step_us, lv.ok());
    // Atenția 8,043 ms: în banda veche F-6 (7,7–12,2), SUB F-6' (9,4–13,5).
    assert_eq!((v.attn_f6, v.attn_f6p), (Place::In, Place::Below));
    // Pasul 63,907 ms: în F-6 (63,5–68,0), SUB F-6' (65,3–69,4).
    assert_eq!((v.step_f6, v.step_f6p), (Place::In, Place::Below));
    // Pe program (§25.2): fwd SUB, dsum IN, kv SUB, dQ IN.
    assert_eq!(
        v.programs,
        [Place::Below, Place::In, Place::Below, Place::In]
    );
    assert!(
        !v.f6pa,
        "F-6'a (doar kv afară, pe partea lentă) nu s-a întâmplat"
    );
    assert!(!v.kv_replan);
    assert_eq!(v.gain_us, 6_427);
    println!(
        "atentia: {} -> {} us ({:+})",
        WITNESS_ATTN_US,
        p.total_us,
        p.total_us as i64 - WITNESS_ATTN_US as i64
    );
    for l in report_f6(&p, &v) {
        println!("{l}");
    }
}

#[test]
fn t457b_losses_rule_13_4() {
    let w = parse_bench_row(WITNESS_0740).unwrap();
    let f = parse_bench_row(F7_0756).unwrap();
    let lv = losses_verdict(&w.losses, &f.losses).unwrap();
    println!(
        "pierderi: max {:.3e} la pasul {}; afara {:?}; nesigur {:?}",
        lv.max_rel, lv.worst_step, lv.out_steps, lv.unsure_steps
    );
    // MĂSURAT: pasul 8 (0,9952 -> 0,9965) = 1,31e-3, afară chiar cu rotunjirea în favoare; pasul 7 (1,2462 -> 1,2475) = 1,04e-3,
    // de o parte sau de alta după a 5-a zecimală.
    assert_eq!(lv.worst_step, 8);
    assert!((lv.max_rel - 1.306e-3).abs() < 2e-6);
    assert_eq!(lv.out_steps, vec![8]);
    assert_eq!(lv.unsure_steps, vec![7]);
    assert!(!lv.ok());
    // Regula §13.4 (1), scrisă înainte: pierderile în afara toleranței -> F NU intră, oricât de rapid.
    let p = parse_fa_profile(F7_0756).unwrap();
    let v = judge_f6(&p, w.step_us, f.step_us, lv.ok());
    assert_eq!(v.rule, Rule::Out);
    // Celelalte 8 pierderi sunt în toleranță; cea mai mică abatere = pasul 2.
    let d = rel_devs(&w.losses, &f.losses).unwrap();
    assert_eq!(d.iter().filter(|x| **x <= LOSS_TOL).count(), 8);
}

#[test]
fn t457c_norms_shown_not_judged() {
    // F-6 judecă doar pierderile; normele sunt doar afișate (la placă nu există bandă scrisă înainte pentru ele).
    let w = parse_bench_row(WITNESS_0740).unwrap();
    let f = parse_bench_row(F7_0756).unwrap();
    let d = rel_devs(&w.norms, &f.norms).unwrap();
    let (i, m) = d
        .iter()
        .enumerate()
        .fold((0, 0.0f64), |a, (i, x)| if *x > a.1 { (i, *x) } else { a });
    println!(
        "norme: max {:.3e} la pasul {} ({} -> {})",
        m,
        i + 1,
        w.norms[i],
        f.norms[i]
    );
    assert_eq!(i + 1, 4);
    assert!(m > 0.09 && m < 0.1);
}

#[test]
fn t457d_bench_parser_refusals() {
    assert_eq!(parse_bench_row("nimic"), None);
    // Mai puține norme decât pierderi.
    assert_eq!(
        parse_bench_row("banc antrenare: x | ms pe pas 1.000 | pierderea 1.0 2.0 | norma 1.0"),
        None
    );
    // Fără 3 zecimale la timp.
    assert_eq!(
        parse_bench_row("banc antrenare: x | ms pe pas 1.0 | pierderea 1.0 | norma 1.0"),
        None
    );
    // Ultimul câștigă.
    let two = format!("{WITNESS_0740}\n{F7_0756}");
    assert_eq!(parse_bench_row(&two).unwrap().step_us, 63_907);
    assert_eq!(losses_verdict(&[1.0], &[1.0, 2.0]), None);
    assert_eq!(losses_verdict(&[0.0], &[1.0]), None);
}
