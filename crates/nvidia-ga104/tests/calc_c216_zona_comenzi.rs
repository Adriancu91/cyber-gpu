//! T545 (C-216, nota centrului 29 dec 04:11, proba-24 pe `cand-886b`; predictions ZC-1…ZC-7 pushed before this test,
//! `3330f81`, `docs/C-216_ZONA_COMENZI.md`): one #513 step's commands against the pushbuffer area, as the OS cuts the
//! step on the guard's two slots. CALCUL only: the queue's own placement arithmetic on the host; nothing is sent
//! anywhere and nothing here has run on a board. (ZC-7 is a SIMULARE unit test in `vram_window.rs`.)

use nvidia_ga104::gsp::rmapi::work_channel::ENTRIES;
use nvidia_ga104::gsp::work_queue::{StepCut, ZoneRun, simulate_guard_steps};

/// `split` on the board: the record zone of one part (`gpu_i14.rs` r. 15442, `STRIDE` 0x100 − 1; the report's
/// "2 parti (255 + 130)").
const SPLIT: usize = 255;
const KIB: u64 = 1024;
const MIB: u64 = 1 << 20;

fn never(_: usize) -> bool {
    false
}

/// 24 x 768, 3 x 8 (proba-24, MĂSURAT: 7.633 lansari, 30 parti pana la taietura + 1 dupa): `p2` launches after the cut.
fn proba24(p2: usize) -> StepCut {
    StepCut::guard(7633, 7633 - p2, SPLIT).unwrap()
}

fn run(zone: u64, cut: &StepCut, steps: usize, no_ahead: &dyn Fn(usize) -> bool) -> ZoneRun {
    simulate_guard_steps(zone, cut, steps, ENTRIES, no_ahead).unwrap()
}

#[test]
fn t545_zona_de_comenzi() {
    // ZC-1: the board's rows at the byte.
    let rows: [(&str, StepCut, u64); 4] = [
        ("proba-24 24x768 3x8", proba24(1), 367_376),
        (
            "PF-4 16x768 6x4",
            StepCut::guard(2577, 2576, SPLIT).unwrap(),
            124_080,
        ),
        (
            "16x768 6x4 (27 dec)",
            StepCut::guard(2573, 2572, SPLIT).unwrap(),
            123_888,
        ),
        (
            "12x768 6x4 fara paza",
            StepCut::one_piece(1964, SPLIT).unwrap(),
            94_528,
        ),
    ];
    let mut ok1 = true;
    for (name, c, want) in &rows {
        let good = c.bytes() == *want;
        ok1 &= good;
        println!(
            "T545 ZC-1 {name}: {} parti ({} + {}), {} lansari, {} octeti (MASURAT {want}) -> {good}",
            c.parts(),
            c.p1.len(),
            c.p2.len(),
            c.launches(),
            c.bytes()
        );
        println!("T545        {}", c.fit_line(128 * KIB));
    }
    ok1 &= rows[0].1.p1.len() == 30 && rows[0].1.p2.len() == 1 && rows[1].1.p1.len() == 11;

    // ZC-2: 128 KiB with 24 x 768 3 x 8 -> stopped at step 1, before anything (the OS refuses on `need` first).
    let c24 = proba24(1);
    let r2 = run(128 * KIB, &c24, 200, &never);
    let ok2 = c24.bytes() > 128 * KIB && r2.stopped == Some((0, "prima bucata")) && r2.steps == 0;
    println!("T545 ZC-2 128 KiB, 24x768 3x8: {r2:?} -> {ok2}");

    // ZC-3: 128 KiB with the PF-4 form, 200 steps: no stop, nothing held back, all 11 parts ahead at steps 2..200.
    let pf4 = &rows[1].1;
    let r3 = run(128 * KIB, pf4, 200, &never);
    let ok3 = r3.stopped.is_none() && r3.held_back == 0 && r3.sent_ahead == 199 * pf4.p1.len();
    println!("T545 ZC-3 128 KiB, PF-4: {r3:?} -> {ok3}");

    // ZC-4: 1 MiB with 24 x 768 3 x 8 for every cut (p2 = 1..=255 launches), with and without steps not prepared ahead.
    let every7 = |k: usize| k.is_multiple_of(7);
    let mut ok4 = true;
    let mut worst = (0u64, 0usize);
    for p2 in 1..=SPLIT {
        let c = proba24(p2);
        for f in [&never as &dyn Fn(usize) -> bool, &every7] {
            let r = run(MIB, &c, 200, f);
            ok4 &= r.stopped.is_none() && r.held_back == 0 && r.steps == 200;
            worst = (
                worst.0.max(r.max_in_flight_bytes),
                worst.1.max(r.max_in_flight_entries),
            );
        }
    }
    println!(
        "T545 ZC-4 1 MiB, 24x768 3x8, p2 = 1..255, cu / fara pasi fara inainte: in zbor cel mult {} octeti, {} intrari -> {ok4}",
        worst.0, worst.1
    );

    // ZC-5 (informative): the smallest page-rounded area with no stop and nothing held back, for a few cuts.
    let mut ok5 = true;
    for p2 in [1usize, 17, 130, 255] {
        let c = proba24(p2);
        let min = (1..=256u64)
            .map(|p| p * 4 * KIB)
            .find(|&z| {
                let r = run(z, &c, 50, &never);
                r.stopped.is_none() && r.held_back == 0
            })
            .unwrap();
        let below = run(min - 4 * KIB, &c, 50, &never);
        let good = min == 0x5A000 && below.stopped == Some((0, "prima bucata"));
        ok5 &= good;
        println!(
            "T545 ZC-5 p2 = {p2}: zona minima {min:#x} ({} KiB), cu o pagina mai putin: {:?} -> {good}",
            min / KIB,
            below.stopped
        );
    }
    // The same at 512 KiB (the smaller proposal) and what the next sizes hold.
    for zone in [384 * KIB, 512 * KIB, MIB] {
        let r = run(zone, &c24, 200, &every7);
        println!(
            "T545 ZC-5 inf. {} KiB: oprit {:?}, amanate {}, trimise inainte {}",
            zone / KIB,
            r.stopped,
            r.held_back,
            r.sent_ahead
        );
    }

    // ZC-6 (informative): GPFIFO entries in flight against the ring.
    let ok6 = worst.1 <= 31 && (worst.1 as u32) < ENTRIES - 1;
    println!(
        "T545 ZC-6 intrari GPFIFO in zbor: cel mult {} din {} -> {ok6}",
        worst.1,
        ENTRIES - 1
    );

    println!(
        "T545 rezultat: ZC-1 {ok1}, ZC-2 {ok2}, ZC-3 {ok3}, ZC-4 {ok4}, ZC-5 {ok5} (inf.), ZC-6 {ok6} (inf.)"
    );
    assert!(ok1 && ok2 && ok3 && ok4);
}
