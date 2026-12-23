//! T508 (CALCUL, reading of MEASURED reports): the K1 rule (R-K1a / R-K1b, written before the run in
//! `integration/cyber-universe/C-210_K1_taierea.md`) read on the first board run with the clip fix: the M-A night,
//! phase one (`cand-801k`, OS `36dee32`, Cyber-GPU `f4cc9ec`, report `ciclu-auto-20261224-0007`). The lines in
//! `tests/date/k1_*` are copied unchanged from the hub (`rezultate/os-automat/2026-12-24/` and `2026-12-23/`); the
//! reference is K-C1 (`ciclu-auto-20261223-0757`, before the fix). Nothing here runs on (or simulates) the board.
//! See `docs/C-210_K1_VERDICT_M-A.md`.

use nvidia_ga104::c197_verdict::Answer;
use nvidia_ga104::k1_verdict::*;

const MA: &str = include_str!("date/k1_ma_os_1224_0007.txt");
const MA_JOURNAL: &str = include_str!("date/k1_ma_jurnal_594.txt");
const KC1: &str = include_str!("date/k1_kc1_os_1223_0757.txt");

/// T508a: the header and the journal value are read as printed.
#[test]
fn t508a_reads_the_header_and_the_journal() {
    let h = parse_header(MA).expect("header");
    assert_eq!(
        h,
        ClipHeader {
            threshold_milli: 1000,
            micro: 4,
            check_ok: true
        }
    );
    assert_eq!(parse_kt(MA_JOURNAL), Some(1000));
    assert_eq!(parse_start(MA), Some("cf929935833db115"));
    assert_eq!(parse_start(KC1), Some("c014a83e623b1a90"));
    assert_eq!(parse_step1(MA), Some(("7.6508", "5.8737")));
    assert_eq!(parse_step1(KC1), Some(("7.3839", "4.8188")));
    // K-C1 (before the fix) has no clip header at all.
    assert_eq!(parse_header(KC1), None);
}

/// T508b: the verdict on M-A phase one: R-K1a Yes; R-K1b Undecided (K-C1 started from another model).
#[test]
fn t508b_verdict_on_ma_phase_one() {
    let v = judge(MA, Some(MA_JOURNAL), Some(KC1));
    assert_eq!(v.r_k1a, Answer::Yes);
    assert_eq!(v.kt_milli, Some(1000));
    assert_eq!(v.r_k1b, Answer::Undecided);
    assert_eq!(v.r_k1b_why, Some(NoReference::OtherStart));
    let alone = judge(MA, None, None);
    assert_eq!(alone.r_k1a, Answer::Yes);
    assert_eq!(alone.r_k1b_why, Some(NoReference::Missing));
}

/// T508c: the reader is not blind — synthetic edits of the MEASURED lines (marked here) flip the answers.
#[test]
fn t508c_the_reader_sees_a_wrong_threshold_and_a_different_step_one() {
    // SYNTHETIC: the old threshold (0,5) or a failed check -> R-K1a No.
    let half = MA.replace("taierea normei la 1,000", "taierea normei la 0,500");
    assert_eq!(judge(&half, None, None).r_k1a, Answer::No);
    let failed = MA.replace("check_clip: DA", "check_clip: NU");
    assert_eq!(judge(&failed, None, None).r_k1a, Answer::No);
    assert_eq!(judge(KC1, None, None).r_k1a, Answer::Undecided);
    // SYNTHETIC: a reference with the same start: same step 1 -> Yes, another step 1 -> No.
    let same = MA.replace("check_clip: DA", "");
    assert_eq!(judge(MA, None, Some(&same)).r_k1b, Answer::Yes);
    let other = MA.replace("pierderea 7.6508", "pierderea 7.6509");
    let v = judge(MA, None, Some(&other));
    assert_eq!(v.r_k1b, Answer::No);
    assert_eq!(v.r_k1b_why, None);
    assert_eq!(
        judge(MA, None, Some("nimic")).r_k1b_why,
        Some(NoReference::Unreadable)
    );
}
