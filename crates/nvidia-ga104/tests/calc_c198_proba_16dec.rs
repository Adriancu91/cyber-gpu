//! CALCUL on MEASURED rows (the board, 16 Dec 2026; copied unchanged from the hub): the verdicts of C-198 steps 1.4 and
//! 2.4 by the rules written on 13 Dec, and what the 11:23 run (step 1.6) says. Nothing here runs on (or simulates) the
//! board. See `docs/C-198_PROBA_16DEC_VERDICT.md`.

use nvidia_ga104::c197_verdict::Answer;
use nvidia_ga104::c198_ecran::{self, Kind};
use nvidia_ga104::c198_lot;
use nvidia_ga104::c201_k1::{self, Gate};
use nvidia_ga104::f7_verdict::Place;

const LOT: &str = include_str!("date/c198_lot6x4_os_1216_1052.txt");
const SCREEN: &str = include_str!("date/c198_ecran_ab_os_1216_1059.txt");
const K1: &str = include_str!("date/c201_k1_nerulat_os_1216_1123.txt");

#[test]
fn t476_step_1_4_fits_and_runs() {
    let row = c198_lot::parse_accum_row(LOT).expect("the N = 4 row");
    assert_eq!((row.n, row.copies, row.copy_kib), (4, 3, 381_392));
    assert_eq!(row.free_before_mib, 2_024);
    // The prediction: 860–930 MiB left.
    assert!((860..=930).contains(&row.free_after_mib()));
    let run = c198_lot::parse_run(LOT);
    assert_eq!(run.steps, Some((200, 200)));
    assert_eq!(run.board_median_us, Some(271_974));
    assert_eq!(run.whole_median_us, Some(271_705));
    let v = c198_lot::judge(LOT);
    assert_eq!((v.r1_memory, v.r2_run), (Answer::Yes, Answer::Yes));
    assert_eq!(v.r3_speed, Some(Place::In));
    assert!(v.shape_fits_and_runs);
}

#[test]
fn t477_step_2_4_speed_yes_frames_no() {
    let v = c198_ecran::judge(SCREEN);
    assert_eq!((v.e1_speed, v.whole_per_mille), (Answer::Yes, Some(1_002)));
    assert_eq!(v.e3_run, Answer::Yes);
    assert_eq!(
        (v.e4_board, v.board_per_mille),
        (Some(Place::In), Some(1_002))
    );
    // E2: every B block under 90 % of the frames asked; no gap over 1 s.
    let b: Vec<_> = c198_ecran::parse_blocks(SCREEN)
        .into_iter()
        .filter(|x| x.kind == Kind::B)
        .collect();
    assert_eq!(b.len(), 4);
    assert!(b.iter().all(|x| x.frames * 1000 < x.frames_asked * 900));
    assert!(b.iter().all(|x| x.longest_gap_ms <= 310));
    let sum = |f: fn(&c198_ecran::Block) -> u64| b.iter().map(f).sum::<u64>();
    assert_eq!((sum(|x| x.frames), sum(|x| x.frames_asked)), (82, 149));
    assert_eq!(v.e2_alive, Answer::No);
    assert!(!v.passes);
    // One full frame (1920 x 1080 x 4 B) took 90 484 us: ~92 MB/s, far under the 2 000–6 000 MB/s assumed on 13 Dec.
    assert!(SCREEN.contains("timpul unui cadru in BAR1 median 90484 us"));
    assert_eq!(1920 * 1080 * 4 / 90_484, 91);
}

#[test]
fn t478_step_1_6_did_not_run() {
    let run = c198_lot::parse_run(K1);
    assert!(run.refused && run.result_line && !run.result_513_passes);
    assert_eq!(run.steps, None);
    let v = c201_k1::judge(K1, None);
    assert_eq!(v.end, None);
    assert_eq!(v.n3_errors, Answer::No);
    // Not one step: nothing to read G1 on, and no advice to start the night.
    assert_eq!(
        c201_k1::gate_for_night(&v, Answer::Undecided),
        Gate::NotReady
    );
    // The OS takes 64 MiB + 2 zones of 4 MiB early; the shape 6 x 4 needs 2 slots x 4 micro-batches = 8 zones of 2 956 KiB.
    let early = (64 + 2 * 4) * 1024;
    let asked = |micro: u64| 64 * 1024 + 2 * micro * 2_956;
    assert_eq!((early, asked(4)), (73_728, 89_184));
    assert!(K1.contains("73728 KiB, DA") && K1.contains("nu am 89184 KiB"));
    assert!(asked(1) <= early && asked(2) > early && asked(4) > early);
    // The fix: 2 x n zones of 4 MiB covers n = 1, 2 and 4.
    assert!(
        [1u64, 2, 4]
            .iter()
            .all(|&n| asked(n) <= (64 + 2 * n * 4) * 1024)
    );
}
