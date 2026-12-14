//! T469 (CALCUL, host only; `docs/C-197_SCURGEREA_513.md`): the step profile of #513 no longer grows the heap per step.
//! The night 13→14 Dec in the OS (centre note 14 Dec 07:40) saw the heap grow ~75 MiB per 20 000 steps (3 932 bytes per
//! step) while the step went from 71 to 379 ms; `StepProfile::add_step` kept every step as its own block of
//! `launches × 8` bytes (494 launches in the default chain = 3 952 bytes). Here a counting allocator shows that, with
//! the default bound, 50 000 steps after the first allocate nothing, and that the medians stay right. Synthetic
//! numbers; nothing here runs on (or simulates) the board.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering};

use nvidia_ga104::train_profile::{PROFILE_KEEP_STEPS, StepProfile, parse_profiles};
use nvidia_ga104::train_step::{Launch, Prog};

struct Counting;
static ALLOCS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);

// SAFETY: forwards to the system allocator unchanged; only counts.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(l.size() as u64, Ordering::Relaxed);
        // SAFETY: same contract as the caller's.
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: `p` came from `System.alloc` with `l`.
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(n as u64, Ordering::Relaxed);
        // SAFETY: same contract as the caller's.
        unsafe { System.realloc(p, l, n) }
    }
}

#[global_allocator]
static A: Counting = Counting;

/// A profile with `l` launches (four tags in turn; only the names matter to the profile).
fn profile(l: usize) -> StepProfile {
    const TAGS: [&str; 4] = ["inainte:x", "eroarea", "inapoi:cap-dX", "opt:adam"];
    let list: Vec<Launch> = (0..l)
        .map(|k| Launch {
            prog: Prog::Colsum,
            cbuf: [0; 0x100],
            grid: [1, 1, 1],
            tag: TAGS[k % 4],
            layer: None,
        })
        .collect();
    StepProfile::from_launches(&list).unwrap()
}

fn step(n: u64, l: usize) -> Vec<u64> {
    // launch k of step n: 100 + k ns, + n on launch 0 (the step grows slowly: the median must follow).
    (0..l as u64)
        .map(|k| 100 + k + if k == 0 { n } else { 0 })
        .collect()
}

#[test]
fn t469_a_no_allocation_per_step_50000() {
    const L: usize = 494; // the default chain's launches (os-630 … the night 13→14)
    let mut pr = profile(L);
    let steps: Vec<Vec<u64>> = (0..50_001u64).map(|n| step(n, L)).collect();
    pr.add_step(&steps[0]).unwrap();
    let (a0, b0) = (
        ALLOCS.load(Ordering::Relaxed),
        BYTES.load(Ordering::Relaxed),
    );
    for s in &steps[1..] {
        pr.add_step(s).unwrap();
    }
    let (a1, b1) = (
        ALLOCS.load(Ordering::Relaxed),
        BYTES.load(Ordering::Relaxed),
    );
    // Other tests run on other threads and allocate too; a per-step block would be ≥ 50 000 allocations, ~190 MiB.
    assert!(a1 - a0 < 1_000, "{} alocari in 50 000 de pasi", a1 - a0);
    assert!(b1 - b0 < 16 << 20, "{} octeti in 50 000 de pasi", b1 - b0);
    assert_eq!(pr.steps_seen(), 50_001);
    assert!(pr.steps() <= PROFILE_KEEP_STEPS && pr.steps() > PROFILE_KEEP_STEPS / 2);
}

#[test]
fn t469_b_short_runs_unchanged() {
    // ≤ PROFILE_KEEP_STEPS steps: every step kept, the same median as before (the old way, `with_keep(0)`).
    for n in [1u64, 10, 200, 2048] {
        let mut a = profile(20);
        let mut b = profile(20).with_keep(0).unwrap();
        for k in 0..n {
            a.add_step(&step(k * 7 % 13, 20)).unwrap();
            b.add_step(&step(k * 7 % 13, 20)).unwrap();
        }
        assert_eq!(a.steps() as u64, n);
        assert_eq!(a.total_ns(), b.total_ns());
        assert_eq!(a.lines(5), b.lines(5));
    }
}

#[test]
fn t469_c_sampled_median_and_report_row() {
    // 400 000 steps (one night), the step growing by 1 ns per step: the true median is the middle step's.
    const L: usize = 30;
    let mut pr = profile(L);
    for n in 0..400_000u64 {
        pr.add_step(&step(n, L)).unwrap();
    }
    let whole: u64 = (0..L as u64).map(|k| 100 + k).sum();
    let truth = whole + 200_000;
    let got = pr.total_ns();
    assert!(got.abs_diff(truth) <= 256, "median {got}, adevarat {truth}");
    let lines = pr.lines(3);
    assert!(
        lines[0].ends_with("lansari; pasi vazuti 400000, pastrat unul din 256"),
        "{}",
        lines[0]
    );
    let text: String = lines.iter().map(|l| format!("P: {l}\n")).collect();
    let parsed = parse_profiles(&text);
    assert_eq!(parsed.len(), 1);
    assert_eq!(parsed[0].steps as usize, pr.steps());
    assert_eq!(parsed[0].launches as usize, L);
}

#[test]
fn t469_d_bound_set_before_steps_only() {
    let mut pr = profile(4);
    pr.add_step(&[1, 2, 3, 4]).unwrap();
    assert!(pr.clone().with_keep(10).is_err());
    assert!(pr.add_step(&[1, 2, 3]).is_err());
    assert_eq!(profile(4).with_keep(3).unwrap().keep(), 4);
    assert_eq!(profile(4).with_keep(1).unwrap().keep(), 2);
    assert_eq!(profile(4).keep(), PROFILE_KEEP_STEPS);
}
