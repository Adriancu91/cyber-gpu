//! T465 (CALCUL, written BEFORE the 200-step probe of C-198 step 1.4, `docs/C-198_1.4_LOT6_ADUNARE4.md`): batch 6 ×
//! accumulation 4 = Kronos's 24 windows per step. The memory and the step time come from the board's MEASURED rows of
//! 7 Dec 11:05 (batch 6 × 2) and 11 Dec 18:03 (batch 12 refused, batch 2 × 2), copied unchanged from the hub into
//! `tests/date/c198_*.txt`; the batch-6 × 4 rows are SYNTHETIC lines in the OS's P6-447 format (`gpu_i14.rs`), made here to
//! check the reader. Nothing here runs on (or simulates) the board.

use gpu_compute::train;
use nvidia_ga104::c197_verdict::Answer;
use nvidia_ga104::c198_lot::*;
use nvidia_ga104::f7_verdict::Place;
use nvidia_ga104::grad_accum::Accum;
use nvidia_ga104::train_step::Plan;

const DEC7: &str = include_str!("date/c198_os_1207_adunare2_lot6.txt");
const DEC11: &str = include_str!("date/c198_os_1211_lot12_si_lot2.txt");
const P: &str = "kronos: lant: gpu0: kronos --gpu: antrenare #513 pe placa (arena in VRAM)";

/// A P6-447 line (`gpu_i14.rs`, `acc_n != 2`) with the given numbers.
fn row4(copies: u64, kib: u64, free: u64) -> String {
    format!(
        "{P}: adunarea N = 4 (--adunare-loturi-4, P6-447): zona acc 373 MiB in arena + {copies} copii ale zonelor lantului, \
         {kib} KiB fiecare, in VRAM (7 zone fiecare, fara suprapuneri; VRAM liber inainte {free} MiB) + 6 zone de comenzi ale \
         lanturilor A in RAM (2956 KiB fiecare) (Cyber-GPU Accum::micro_mixed: micro-lotul 0 pe g = acc, 1 … 2 pe g apoi \
         acc = acc + g, ultimul pe g apoi g = acc + g si optimizatorul pe S x 4)"
    )
}

fn run_rows(ran: u64, nan: u64, board_us: u64, verdict: &str) -> String {
    format!(
        "{P}: pasii lungi (--pasi-513 200, P6-409): {ran} pasi rulati din 200; pierderea medie pe ultimul sfert 1.5\n\
         {P}: pierderea la pornire 1.0191, la ultimul pas 1.4; greutatile la sfarsit: 98032128 citite, {nan} care nu sunt numere\n\
         {P}: timpul pe pas (median, 200 pasi): placa {board_us} us = 45331 simboluri/s la antrenare (lot 6 x 512); pasul intreg {board_us} us = 45331 simboluri/s\n\
         REZULTAT TEST PLACA: kronos: lant: gpu0: rezultat lant: oprit la tur-dupa (2904 scrieri); antrenare mini pe placa (arena in VRAM): TRECE (x); {}: {verdict} (pasul)\n",
        &P["kronos: lant: gpu0: kronos --gpu: ".len()..]
    )
}

#[test]
fn t465a_measured_rows_are_read() {
    // 7 Dec 11:05, batch 6 × 2 (MEASURED): acc 373 MiB, one copy of 381 392 KiB, 2 024 MiB free before it.
    let a = parse_accum_row(DEC7).unwrap();
    assert_eq!(
        a,
        AccumRow {
            n: 2,
            acc_mib: 373,
            copies: 1,
            copy_kib: COPY6_KIB_MEASURED,
            zones_each: 7,
            free_before_mib: FREE6_BEFORE_MIB_MEASURED
        }
    );
    let r = parse_run(DEC7);
    assert_eq!(r.board_median_us, Some(STEP6_N2_US));
    assert_eq!(r.whole_median_us, Some(166_323));
    assert!(r.result_line && r.result_513_passes && !r.refused);
    // 11 Dec 18:03: batch 12 refused (MEASURED), then batch 2 × 2: one copy of 266 208 KiB (= 260 MiB, the number the OS
    // used in its P6-447 prediction), 200 / 200 steps, 0 weights that are not numbers.
    let b = parse_accum_row(DEC11).unwrap();
    assert_eq!(
        (b.n, b.copies, b.copy_kib, b.free_before_mib),
        (2, 1, 266_208, 4_270)
    );
    let r = parse_run(DEC11);
    assert!(r.refused, "lot 12 NU INCAPE");
    assert_eq!(r.steps, Some((200, 200)));
    assert_eq!(r.nonfinite_weights, Some(0));
    assert_eq!(r.board_median_us, Some(62_267));
    assert!(r.result_513_passes);
    // Neither file is a batch-6 × 4 run: R1 has no N = 4 line.
    assert_ne!(judge(DEC7).r1_memory, Answer::Yes);
}

#[test]
fn t465b_memory_at_batch_6_x_4() {
    // The copy grows with the batch: 260 MiB at batch 2, 372.5 MiB at batch 6 (the OS's prediction took the batch-2 one).
    let c6 = COPY6_KIB_MEASURED as f64 / 1024.0;
    assert!((372.0..373.0).contains(&c6), "{c6}");
    // Three copies after the 2 024 MiB measured before the copies: ~903 MiB left, ~647 above the reserve → fits.
    let left = FREE6_BEFORE_MIB_MEASURED as f64 - 3.0 * c6;
    assert!((900.0..910.0).contains(&left), "{left}");
    assert!(left - RESERVE_MIB as f64 > 640.0);
    // A fourth extra copy (batch 6 × 8) would cut into the reserve.
    assert!(FREE6_BEFORE_MIB_MEASURED as f64 - 7.0 * c6 < RESERVE_MIB as f64);
    // In use in total ≈ 6.4 GiB (not ~6.1 GiB).
    let used = 7_474.0 - left;
    assert!((6_560.0..6_580.0).contains(&used), "{used}");
    // acc does not depend on n: 4 · 98 032 128 B, the same at n = 2 and n = 4 (Plan::bytes at batch 6 = the board's 4 689).
    let inputs: Vec<u32> = (0..6 * 512)
        .map(|i| ((i * 7_919) % 16_384) as u32)
        .collect();
    let plan = Plan::new_tiles3(
        train::M513,
        6,
        512,
        &inputs,
        nvidia_ga104::mmu::VA_BASE + 0x100_0000,
    )
    .unwrap();
    assert!(((plan.bytes() >> 20) as i64 - 4_689).abs() <= 1);
    let plan = plan.resident().unwrap();
    let a2 = Accum::new(&plan, 2).unwrap().extra_bytes();
    let a4 = Accum::new(&plan, 4).unwrap().extra_bytes();
    assert_eq!(a2, a4);
    assert_eq!(a4, 4 * 98_032_128);
    assert_eq!(a4 >> 20, 373);
}

#[test]
fn t465c_step_time() {
    // T(4) = T(2) + 2 · (T(2) − T(1)) = 271.07 ms on the board; R3's band is ± 3 % around it.
    let t4 = step_us_for(4, STEP6_N1_US, STEP6_N2_US);
    assert_eq!(t4, 271_071);
    assert_eq!(step_us_for(1, STEP6_N1_US, STEP6_N2_US), STEP6_N1_US);
    assert_eq!(step_us_for(2, STEP6_N1_US, STEP6_N2_US), STEP6_N2_US);
    assert_eq!(R3_STEP_US.place(t4 as u32), Place::In);
    let lo = (t4 as f64 * 0.97) as u32;
    let hi = (t4 as f64 * 1.03) as u32;
    assert!(R3_STEP_US.lo.abs_diff(lo) < 1_000 && R3_STEP_US.hi.abs_diff(hi) < 1_000);
    // ~45 300 symbols/s for 24 windows; Windows (39 115) needs 314.2 ms for the same step → ~116 %.
    let sps = symbols_per_s(KRONOS_WINDOWS, t4);
    assert!((45_200..45_400).contains(&sps), "{sps}");
    let win_us = KRONOS_WINDOWS * 512 * 1_000_000 / 39_115;
    assert!((314_000..314_300).contains(&win_us));
    let pct = sps as f64 / 39_115.0;
    assert!((1.15..1.17).contains(&pct));
    // Steps in K1's 2-hour budget: ~26 560 in the OS against ~22 920 in Windows (CALCUL).
    assert!((26_500..26_600).contains(&(7_200_000_000 / t4)));
    assert!((22_900..22_950).contains(&(7_200_000_000 / win_us)));
}

#[test]
fn t465d_rule_on_the_predicted_report() {
    // The predicted report: 3 copies of 372.5 MiB, 2 020 MiB free before, 200 / 200, 0 not numbers, 271 ms, TRECE.
    let text = format!(
        "{}\n{}",
        row4(3, COPY6_KIB_MEASURED, 2_020),
        run_rows(200, 0, 271_071, "TRECE")
    );
    let a = parse_accum_row(&text).unwrap();
    assert_eq!(
        (a.n, a.copies, a.copy_kib, a.zones_each, a.free_before_mib),
        (4, 3, COPY6_KIB_MEASURED, 7, 2_020)
    );
    assert!((900..=905).contains(&a.free_after_mib()));
    let v = judge(&text);
    assert_eq!(v.r1_memory, Answer::Yes);
    assert_eq!(v.r2_run, Answer::Yes);
    assert_eq!(v.r3_speed, Some(Place::In));
    assert!(v.shape_fits_and_runs);
}

#[test]
fn t465e_planted_faults_are_caught() {
    let good_run = run_rows(200, 0, 271_071, "TRECE");
    // (1) The OS refused: no N = 4 line, a NU INCAPE line → R1 NU, R2 NU.
    let t = format!(
        "{P}: lot 6 x 4 NU INCAPE: arena ...\nREZULTAT TEST PLACA: {}: NU TRECE (x)\n",
        &P[34..]
    );
    let v = judge(&t);
    assert_eq!((v.r1_memory, v.r2_run), (Answer::No, Answer::No));
    assert!(!v.shape_fits_and_runs);
    // (2) Copies too big: under the reserve after them → R1 NU.
    let v = judge(&format!("{}\n{good_run}", row4(3, 600 * 1024, 2_020)));
    assert_eq!(v.r1_memory, Answer::No);
    // (3) Only 2 copies (wrong N plumbing) but room left → R1 NEDECIS, not DA.
    let v = judge(&format!(
        "{}\n{good_run}",
        row4(2, COPY6_KIB_MEASURED, 2_020)
    ));
    assert_eq!(v.r1_memory, Answer::Undecided);
    // (4) A copy outside 360–390 MiB (e.g. the batch-2 size) → R1 NEDECIS.
    let v = judge(&format!("{}\n{good_run}", row4(3, 266_208, 2_020)));
    assert_eq!(v.r1_memory, Answer::Undecided);
    // (5) 199 / 200 steps → R2 NU.
    let v = judge(&format!(
        "{}\n{}",
        row4(3, COPY6_KIB_MEASURED, 2_020),
        run_rows(199, 0, 271_071, "TRECE")
    ));
    assert_eq!(v.r2_run, Answer::No);
    // (6) Weights that are not numbers → R2 NU.
    let v = judge(&format!(
        "{}\n{}",
        row4(3, COPY6_KIB_MEASURED, 2_020),
        run_rows(200, 3, 271_071, "TRECE")
    ));
    assert_eq!(v.r2_run, Answer::No);
    // (7) The #513 part NU TRECE → R2 NU.
    let v = judge(&format!(
        "{}\n{}",
        row4(3, COPY6_KIB_MEASURED, 2_020),
        run_rows(200, 0, 271_071, "NU TRECE")
    ));
    assert_eq!(v.r2_run, Answer::No);
    // (8) Report cut before REZULTAT → R2 NEDECIS.
    let cut: String = good_run.lines().take(3).collect::<Vec<_>>().join("\n");
    let v = judge(&format!("{}\n{cut}", row4(3, COPY6_KIB_MEASURED, 2_020)));
    assert_eq!(v.r2_run, Answer::Undecided);
    // (9) Speed outside the band does not fail anything (R3 is informative).
    let v = judge(&format!(
        "{}\n{}",
        row4(3, COPY6_KIB_MEASURED, 2_020),
        run_rows(200, 0, 300_000, "TRECE")
    ));
    assert_eq!(v.r3_speed, Some(Place::Above));
    assert!(v.shape_fits_and_runs);
}
