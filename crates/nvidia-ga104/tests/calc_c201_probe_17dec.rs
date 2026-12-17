//! CALCUL on MEASURED rows (the board, 17 Dec 2026; copied unchanged from the hub, `rezultate/os-automat/2026-12-17/`):
//! G1 on probe F (`cand-739b`, OS `4712194`, `cyber-gpu` `5cfb7fa`), step 2.4 repeated (`cand-708f`, OS `39bb476`), and
//! why the journal of a step with 4 micro-batches grows without end. The rules were written before the probes
//! (`docs/C-197_CAND708C_VERDICT.md` §5, `docs/C-198_2.4_ECRAN_IN_ANTRENARE.md` §6). Nothing here runs on (or simulates)
//! the board. See `docs/C-201_PROBE_17DEC_VERDICT.md`.

use std::sync::atomic::{AtomicUsize, Ordering};

use gpu_core::diag::{Event, Flush, Journal, LiveSink, Routine};
use nvidia_ga104::c197_scurgere::*;
use nvidia_ga104::c197_verdict::Answer;
use nvidia_ga104::c198_ecran::{self, Kind};
use nvidia_ga104::c201_k1::{self, Gate, gate_for_night};
use nvidia_ga104::f7_verdict::Place;
use nvidia_ga104::kronos_fast::*;

const F: &str = include_str!("date/c197_cand739b_os_1217_0709.txt");
const SCREEN: &str = include_str!("date/c198_ecran_ab_os_1217_0802.txt");
const RAPORT_1_6: &str = include_str!("date/c201_raport_1216_1558.txt");
const ONE_STEP: &str = include_str!("date/c201_jurnal_un_pas_os_1217_0719.txt");

#[test]
fn t481_g1_on_probe_f() {
    let v = judge(F, None);
    assert_eq!(v.steps, 20_000);
    let (f, l) = (v.first.unwrap(), v.last.unwrap());
    assert_eq!((f.rows, l.rows), (49, 49));
    // G1: 3 219 → 3 222 µs = 100.1 % (limit 105 %), no growth per step (26 ns before the repair).
    assert_eq!((f.prep_us, l.prep_us), (3_219, 3_222));
    assert_eq!(g1(&v), Answer::Yes);
    assert_eq!(prep_ns_per_step(&v), Some(0));
    // G2, H1, H2 and R-S1 / R-S2 stay as they were.
    assert_eq!(
        (g2(&v), h1(&v), h2(&v)),
        (Answer::Yes, Answer::Yes, Answer::Yes)
    );
    assert_eq!(v.heap_mib, Some((775, 783)));
    assert_eq!((f.whole_us, l.whole_us), (70_477, 70_583));
    assert_eq!((v.rs1_heap, v.rs2_speed), (Answer::Yes, Answer::Yes));
    // The gate needs 1.6's own rows too, and those are lost: G1 alone does not make it `Ready`.
    let run_1_6 = c201_k1::judge(RAPORT_1_6, Some(281_000));
    assert_eq!(gate_for_night(&run_1_6, g1(&v)), Gate::Undecided);
}

#[test]
fn t482_step_2_4_again() {
    let v = c198_ecran::judge(SCREEN);
    assert_eq!((v.e1_speed, v.whole_per_mille), (Answer::Yes, Some(1_002)));
    assert_eq!((v.e2_alive, v.e3_run), (Answer::Yes, Answer::Yes));
    assert_eq!(
        (v.e4_board, v.board_per_mille),
        (Some(Place::In), Some(1_002))
    );
    assert!(v.passes);
    let b: Vec<_> = c198_ecran::parse_blocks(SCREEN)
        .into_iter()
        .filter(|x| x.kind == Kind::B)
        .collect();
    assert!(b.iter().all(|x| (x.frames, x.frames_asked) == (36, 36)));
    assert_eq!(b.iter().map(|x| x.longest_gap_ms).max(), Some(115));
    // One full frame: 90 484 → 7 320 µs (predicted at most 15 000); the memory type says write-combining everywhere.
    assert!(SCREEN.contains("timpul unui cadru in BAR1 median 7320 us"));
    assert!(SCREEN.contains("scrie WC; registrul PAT la fel pe toate"));
}

// ------------------------------------------------------------------------------------------------ the journal

/// The OS's two notes (`GEN_NOTES` in `gpu_i14.rs`).
const NOTES: [&str; 2] = [
    "C-55 gpu lant: fereastra cu Adrian (P6-42)",
    "soneria canalului de lucru (I10): scriere fara recitire",
];

/// The rows of one real step (lot 6 × accumulation 4), back as events.
fn step_events() -> Vec<Event> {
    let hex = |s: &str| u32::from_str_radix(s.trim().trim_start_matches("0x"), 16).unwrap();
    ONE_STEP
        .lines()
        .map(|l| {
            let row = l.split_once("] gpu: ").unwrap().1;
            if let Some(n) = row.strip_prefix("nota: ") {
                Event::Note(NOTES.into_iter().find(|x| *x == n).expect("a known note"))
            } else if let Some(w) = row.strip_prefix("bar0 w ") {
                let (at, rest) = w.split_once(": ").unwrap();
                let (old, rest) = rest.split_once(" <- ").unwrap();
                let (new, after) = rest.split_once(" => ").unwrap();
                Event::MmioWrite {
                    bar: 0,
                    offset: u64::from(hex(at)),
                    before: hex(old),
                    written: hex(new),
                    after: hex(after),
                }
            } else {
                assert!(row.starts_with("valoare kd "), "{row}");
                Event::Value {
                    what: "kd",
                    value: 0,
                }
            }
        })
        .collect()
}

static NOW: AtomicUsize = AtomicUsize::new(0);

/// How many rows went out at once (each one makes the OS write everything held) over `steps` real steps.
fn rows_at_once(r: Routine, events: &[Event], steps: usize) -> usize {
    fn line(_: &Event, f: Flush) {
        if f == Flush::Now {
            NOW.fetch_add(1, Ordering::SeqCst);
        }
    }
    fn flush() {}
    NOW.store(0, Ordering::SeqCst);
    let mut j = Journal::with_live_sink(64, LiveSink { line, flush });
    j.set_routine(Some(r));
    j.set_hold_values(true);
    for _ in 0..steps {
        for e in events {
            j.push(*e);
        }
        j.flush_live(); // once per step, as the OS does
    }
    NOW.load(Ordering::SeqCst)
}

#[test]
fn t483_the_journal_of_a_step_with_4_micro_batches() {
    let ev = step_events();
    assert_eq!(ev.len() as u32, step_rows(4));
    // Today's limit (64 rows): two rows go out at once in every step, so the file takes the whole step.
    assert_eq!(rows_at_once(gen_routine(&NOTES), &ev, 10), 20);
    // With the limit for 4 micro-batches: none.
    assert_eq!(rows_at_once(step_routine(&NOTES, 4), &ev, 10), 0);
    // One micro-batch is exactly today's routine, and fits it (that is why the 20 000-step runs had small journals);
    // 2 already do not fit. The new limit fits every shape up to the OS's own ring.
    assert_eq!(step_routine(&NOTES, 1), gen_routine(&NOTES));
    assert!(step_rows(1) <= GEN_MAX_PENDING && step_rows(2) > GEN_MAX_PENDING);
    for n in 1..=16 {
        assert!(step_rows(n) <= step_routine(&NOTES, n).max_pending, "{n}");
    }
    assert_eq!(step_routine(&NOTES, 1_000).max_pending, STEP_MAX_PENDING);
    // A row that is not routine still goes out at once.
    let mut with_step = ev.clone();
    with_step.push(Event::Note("altceva"));
    assert_eq!(rows_at_once(step_routine(&NOTES, 4), &with_step, 10), 10);
}

#[test]
fn t484_the_size_of_the_journal_file() {
    // MEASURED, lot 6 × accumulation 4: bytes of the journal file after 200 (16 Dec), 400 (17 Dec), 32 990 steps (1.6).
    let (s1, b1) = (200u64, 2_807_144u64);
    let (s2, b2) = (400u64, 5_036_161u64);
    let (s3, b3) = (32_990u64, 361_764_431u64);
    let (early, late) = ((b2 - b1) / (s2 - s1), (b3 - b2) / (s3 - s2));
    assert_eq!((early, late), (11_145, 10_945));
    // The same, from the rows of one step.
    let one = ONE_STEP.len() as u64;
    assert!((10_500..=11_500).contains(&one), "{one}");
    // CALCUL for the K1 night (304 min at the 274 177 µs per step of 1.6).
    let steps = nvidia_ga104::c201_k1::predicted_steps(304 * 60, 274_177);
    let night = b2 + (steps - s2) * late;
    assert_eq!((steps, night), (66_526, 728_785_231));
    // The safety clock leaves 300 s after the last step: 1.6 needed at least this rate (bytes/s) for the copy alone.
    assert_eq!(b3 / 300, 1_205_881);
}
