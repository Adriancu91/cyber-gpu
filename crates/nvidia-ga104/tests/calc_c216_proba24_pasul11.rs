//! T547 (C-216, nota centrului 29 dec 13:15: proba-24 reluată pe `cand-886d` oprită la partea 12 a pasului 11; predictions
//! P11-1…P11-4 pushed before this test, `ccbedb8`, `docs/C-216_PROBA24_PASUL11.md`): 15 steps of the 24 x 768 3 x 8 form on
//! the 1 MiB pushbuffer area, as the OS sends them on the guard's two slots, every part's place written down. CALCUL only:
//! the queue's own placement arithmetic on the host; nothing is sent anywhere and nothing here has run on a board.

use nvidia_ga104::gsp::rmapi::work_channel::ENTRIES;
use nvidia_ga104::gsp::work_queue::{PartPlace, StepCut, trace_guard_steps};

const SPLIT: usize = 255;
const MIB: u64 = 1 << 20;
const STEPS: usize = 15;
/// The largest second piece that still leaves 30 parts before the cut (7 633 − 29 · 255 − 1).
const P2_MAX: usize = 7633 - 29 * 255 - 1;
/// MĂSURAT (both rows): 367.376 octeti, 7.633 lansari, 30 + 1 parti.
const STEP_BYTES: u64 = 367_376;
/// MĂSURAT: "asteptat 0x2c1ff" for part 12 of step 11; the OS's `TOKEN_FIRST` / `STRIDE` (`gpu_i14.rs` r. 298–300).
const WANT_LAST: u32 = 0x2c1ff;
const TOKEN_FIRST: u32 = 0x1_0000;
const STRIDE: u32 = 0x100;

fn never(_: usize) -> bool {
    false
}

fn part(t: &[PartPlace], step: usize, j: usize) -> PartPlace {
    *t.iter().find(|p| p.step == step && p.part == j).unwrap()
}

#[test]
fn t547_proba24_pasul11() {
    let mut ok1 = true;
    let mut ok2 = true;
    let mut ok3 = true;
    let mut ok4 = true;
    let mut highest = 0u64;
    // MĂSURAT: 30 parts up to the cut + 1 after -> the cut lies in (29 * 255, 30 * 255], i.e. p2 = 1 ..= 237 launches.
    for p2 in 1..=P2_MAX {
        let cut = StepCut::guard(7633, 7633 - p2, SPLIT).unwrap();
        assert_eq!(cut.bytes(), STEP_BYTES);
        assert_eq!((cut.p1.len(), cut.p2.len()), (30, 1));
        let (run, t) = trace_guard_steps(MIB, &cut, STEPS, ENTRIES, &never).unwrap();
        // P11-1: 15 / 15, nothing stopped or held back; from step 2 on, every part where it was at step 2.
        let parts = cut.parts();
        let same_as_step2 = (1..STEPS).all(|k| {
            (0..parts).all(|j| {
                let (a, b) = (part(&t, k, j), part(&t, 1, j));
                (a.offset, a.bytes) == (b.offset, b.bytes)
            })
        });
        ok1 &= run.steps == STEPS && run.stopped.is_none() && run.held_back == 0 && same_as_step2;
        // P11-2: part 12 (index 11) of step 11 (index 10) = part 12 of steps 3, 5, 7, 9 (place, length, slot).
        let p12 = part(&t, 10, 11);
        ok2 &= [2usize, 4, 6, 8].iter().all(|&k| {
            let q = part(&t, k, 11);
            (q.offset, q.bytes, q.slot) == (p12.offset, p12.bytes, p12.slot)
        }) && p12.slot == 0
            && p12.bytes == 32 + 48 * 255;
        // P11-3: the highest byte reached stays under two pieces in flight.
        let top = t.iter().map(|p| p.offset + p.bytes).max().unwrap();
        highest = highest.max(top);
        ok3 &= top < 2 * STEP_BYTES;
        // P11-4: at most 31 entries in flight; 15 steps = 465 submissions < 1 024, in order.
        ok4 &= run.max_in_flight_entries <= 31
            && t.len() == STEPS * parts
            && t.iter()
                .enumerate()
                .all(|(i, p)| p.sub as usize == i && p.gp_slot == p.sub);
        if p2 == 1 || p2 == 130 || p2 == P2_MAX {
            let s1 = part(&t, 0, 11);
            println!(
                "T547 p2 = {p2}: {:?}; partea 12: pasul 1 la {:#x}, pasii 2..15 la {:#x} ({} o., locul {}); cel mai sus {:#x}",
                (
                    run.steps,
                    run.sent_ahead,
                    run.held_back,
                    run.max_in_flight_bytes,
                    run.max_in_flight_entries
                ),
                s1.offset,
                p12.offset,
                p12.bytes,
                p12.slot,
                top
            );
        }
    }
    // P11-4 (informative): the measured payload says which submission of the run part 12 of step 11 was.
    let subs = (WANT_LAST - 255 - TOKEN_FIRST) / STRIDE;
    let in_steps = 10 * 31 + 11;
    let before = subs - in_steps as u32;
    println!(
        "T547 P11-4: 0x2c1ff = 0x10000 + 0x100 * {subs} + 255 -> trimiterea nr. {} a rularii; {in_steps} in pasii 1..11 inaintea ei, deci {before} inainte de pasi",
        subs + 1
    );
    ok4 &= subs == 449 && before == 128;
    println!(
        "T547 P11-1 {ok1} · P11-2 {ok2} · P11-3 {ok3} (cel mai sus {highest} o. din {MIB}) · P11-4 {ok4}"
    );
    assert!(ok1 && ok2 && ok3 && ok4);
}
