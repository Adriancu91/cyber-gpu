//! T466 (CALCUL, written BEFORE the OS probe of C-198 step 2.4, `docs/C-198_2.4_ECRAN_IN_ANTRENARE.md`): the screen
//! alive while the board trains. The screen's size is MEASURED (the OS's `ecran:` row on the workstation); the board's
//! bandwidth is NVIDIA's public specification; the write speeds into BAR1 are ASSUMED bands (no board number yet). The
//! probe rows below are SYNTHETIC lines in the proposed format (§5 of the note), made here to check the reader. Nothing
//! here runs on (or simulates) the board.

use nvidia_ga104::c197_verdict::Answer;
use nvidia_ga104::c198_ecran::*;
use nvidia_ga104::f7_verdict::Place;

const P: &str = "kronos: lant: gpu0: kronos --gpu: antrenare #513 pe placa (arena in VRAM)";

#[allow(clippy::too_many_arguments)]
fn block(
    i: u64,
    b: bool,
    steps: u64,
    whole: u64,
    board: u64,
    frames: u64,
    asked: u64,
    gap: u64,
) -> String {
    let kind = if b {
        "B (sarcina ecranului 10 cadre/s, tot ecranul)"
    } else {
        "A (fara sarcina)"
    };
    format!(
        "{P}: ecran in antrenare (C-198 2.4): bloc {i} {kind}: {steps} pasi, pasul intreg median {whole} us, placa median \
         {board} us, cadre {frames} din {asked} cerute, cel mai lung gol intre cadre {gap} ms"
    )
}

fn tail(ran: u64, asked: u64, nan: u64, verdict: &str) -> String {
    format!(
        "{P}: pasii lungi (--pasi-513 {asked}, P6-409): {ran} pasi rulati din {asked}; pierderea medie pe ultimul sfert 1.5\n\
         {P}: pierderea la pornire 1.0191, la ultimul pas 1.4; greutatile la sfarsit: 98032128 citite, {nan} care nu sunt numere\n\
         REZULTAT TEST PLACA: kronos: lant: gpu0: rezultat lant: oprit la tur-dupa (2904 scrieri); {}: {verdict} (pasul)\n",
        &P["kronos: lant: gpu0: kronos --gpu: ".len()..]
    )
}

/// 8 blocks ABAB… of 50 steps; B blocks get `extra_us` on the whole step and `board_extra` on the board.
fn report(extra_us: u64, board_extra: u64, frames_b: u64, gap_b: u64) -> String {
    let mut s = String::new();
    for i in 0..8u64 {
        let b = i % 2 == 1;
        let whole = 70_330 + (i % 3) * 20 + if b { extra_us } else { 0 };
        let board = 70_300 + (i % 3) * 20 + if b { board_extra } else { 0 };
        let (f, a, g) = if b { (frames_b, 352, gap_b) } else { (0, 0, 0) };
        s.push_str(&block(i + 1, b, 50, whole, board, f, a, g));
        s.push('\n');
    }
    s.push_str(&tail(400, 400, 0, "TRECE"));
    s
}

#[test]
fn t466a_screen_costs_on_the_board() {
    // MEASURED screen: 1920 × 1080 → 30 × 17 = 510 tiles of 64 × 64; one full frame = 8 294 400 bytes.
    assert_eq!(tiles(FB_WIDTH, FB_HEIGHT), 510);
    let full = ScreenLoad::probe();
    assert_eq!(full.bytes_per_frame(), 8_294_400);
    // 10 full frames a second = 82.9 MB/s into BAR1 = 136 ppm (0.014 %) of the board's 608 GB/s.
    assert_eq!(full.bar1_bytes_per_s(), 82_944_000);
    assert_eq!(full.vram_share_ppm(), 136);
    // The monitor's own reads (60 Hz) are 6 times more and are already in every measured step.
    assert_eq!(scanout_share_ppm(), 818);
    // One changed tile (a clock, a progress line) is nothing: 16 KiB.
    let small = ScreenLoad {
        fps: 10,
        tiles_per_frame: 1,
    };
    assert_eq!(small.bytes_per_frame(), 16_263);
    assert!(small.vram_share_ppm() == 0);
}

#[test]
fn t466b_bursts_against_the_one_percent_budget() {
    let full = ScreenLoad::probe();
    // ASSUMED write speeds into BAR1 (write-combined, over PCIe): 2 000 MB/s (pessimistic) and 6 000 MB/s.
    assert_eq!(full.burst_us(2_000), 4_148);
    assert_eq!(full.burst_us(6_000), 1_383);
    assert_eq!(full.busy_per_mille(2_000), 41);
    // The budget: 1 % of the witness step (MEASURED 70 334 µs) and of Kronos's shape (CALCUL 271.1 ms).
    assert_eq!(budget_us(WITNESS_STEP_US), 703);
    assert_eq!(budget_us(KRONOS_SHAPE_STEP_US), 2_711);
    // Worst case: a whole burst on every read that matters → over the budget on single steps (4.1 ms, 12.4 ms).
    let (w1, e1) = delay_per_step_us(WITNESS_STEP_US, &full, 2_000);
    let (w2, e2) = delay_per_step_us(KRONOS_SHAPE_STEP_US, &full, 2_000);
    assert_eq!((w1, w2), (4_148, 12_444));
    assert!(w1 > budget_us(WITNESS_STEP_US) && w2 > budget_us(KRONOS_SHAPE_STEP_US));
    // Expected (only the read that sees the end of the step; a burst running 4.1 % of the time; half a burst): 85 µs
    // = 0.12 % of the witness step, 0.03 % of Kronos's shape → under the budget on the median.
    assert_eq!((e1, e2), (85, 85));
    assert!(e1 * 1000 / WITNESS_STEP_US <= 2);
    // With bursts cut to 4 tiles (64 KiB) the worst case per read drops under 33 µs even at 2 000 MB/s.
    let cut = ScreenLoad {
        fps: 10,
        tiles_per_frame: 4,
    };
    assert!(cut.burst_us(2_000) <= 33);
}

#[test]
fn t466c_reader_and_rule() {
    // +70 µs on the whole step (+1.1 ‰, rounded up to 1 002), board unchanged, every frame on time → E1–E3 Yes, E4 in band.
    let v = judge(&report(70, 0, 352, 140));
    assert_eq!(v.whole_per_mille, Some(1002));
    assert_eq!(
        (v.e1_speed, v.e2_alive, v.e3_run, v.e4_board),
        (Answer::Yes, Answer::Yes, Answer::Yes, Some(Place::In))
    );
    assert!(v.passes);
    assert_eq!(parse_blocks(&report(70, 0, 352, 140)).len(), 8);
    // The medians: A 70 340 µs, B 70 350 + extra. +693 µs = 1 010 ‰ passes; +780 µs = 1 012 ‰ does not.
    assert_eq!(judge(&report(693, 0, 352, 140)).whole_per_mille, Some(1010));
    assert_eq!(judge(&report(693, 0, 352, 140)).e1_speed, Answer::Yes);
    assert_eq!(judge(&report(703, 0, 352, 140)).e1_speed, Answer::No);
    let slow = judge(&report(780, 0, 352, 140));
    assert_eq!(
        (slow.e1_speed, slow.whole_per_mille),
        (Answer::No, Some(1012))
    );
    assert!(!slow.passes);
    // The screen froze in a block (gap 2.5 s) or lost frames (300 of 352 < 90 %) → E2 No.
    assert_eq!(judge(&report(70, 0, 352, 2_500)).e2_alive, Answer::No);
    assert_eq!(judge(&report(70, 0, 300, 140)).e2_alive, Answer::No);
    // The board itself slower in B (+0.5 %) → E4 Above (informative only: E1 still decides).
    let b = judge(&report(400, 350, 352, 140));
    assert_eq!((b.e4_board, b.e1_speed), (Some(Place::Above), Answer::Yes));
}

#[test]
fn t466d_not_enough_is_undecided() {
    // Only 3 blocks of each kind → E1 undecided (the rule asks for at least 4 each, ≥ 25 steps).
    let mut s = String::new();
    for i in 0..6u64 {
        s.push_str(&block(i + 1, i % 2 == 1, 50, 70_330, 70_300, 352, 352, 100));
        s.push('\n');
    }
    let v = judge(&s);
    assert_eq!(
        (v.e1_speed, v.e3_run),
        (Answer::Undecided, Answer::Undecided)
    );
    assert!(!v.passes);
    // A run that stopped (399 of 400) or has a NaN weight → E3 No.
    let stopped =
        report(70, 0, 352, 140).replace("400 pasi rulati din 400", "399 pasi rulati din 400");
    assert_eq!(judge(&stopped).e3_run, Answer::No);
    let nan = report(70, 0, 352, 140).replace(" 0 care nu sunt numere", " 3 care nu sunt numere");
    assert_eq!(judge(&nan).e3_run, Answer::No);
    // Rows with a missing number are skipped, not guessed.
    assert!(
        parse_blocks(&format!(
            "{P}: ecran in antrenare (C-198 2.4): bloc 1 A (fara sarcina): 50 pasi"
        ))
        .is_empty()
    );
}
