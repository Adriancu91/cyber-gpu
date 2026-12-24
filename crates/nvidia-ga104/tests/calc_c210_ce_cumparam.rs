//! C-210, the centre's note of 24 Dec 22:05 (`docs/C-210_V4_ZONE_COMUNE_VERDICT.md`), T516, **CALCUL** on MEASURED
//! figures: the probe "VITEZA nr. 4 + zonele comune" (cand-834b, 21:33–21:51) freed 1 117 MiB. What do they buy?
//! (1) the free VRAM before the arena, recovered from the free VRAM MEASURED during training plus the library's budget
//! of the night form; (2) 16 × 768 and 26 × 768 with AdamW's state on the board; (3) a larger micro-batch with fewer
//! accumulations (12 × 2, 24 × 1) and its step per symbol (DEDUS). Predictions C1…C10 were written and pushed
//! before this test (§2 of the note). Nothing here runs on the RTX 3070 Ti.

use nvidia_ga104::model_mare::{self as mm, Fit, Form, State};

const MIB: u64 = 1 << 20;
/// MEASURED (cand-834b, 24 Dec): free VRAM during training with the shared zones (Z) and today's copies (M).
const FREE_Z_TRAIN_MIB: i64 = 2_024;
const FREE_M_TRAIN_MIB: i64 = 907;
/// MEASURED: what the shared zones left free (1 144 176 KiB).
const FREED_MIB: f64 = 1_144_176.0 / 1_024.0;
/// MEASURED medians of the step, ms: M (today), Z (shared zones), O (shared zones + weights once).
const STEP_M_MS: f64 = 272.754;
const STEP_Z_MS: f64 = 274.969;
const STEP_O_MS: f64 = 269.257;
/// MEASURED free before the arena from older probes (23 Dec 18:35, and the older figure).
const FREE_OLD: [i64; 2] = [7_372, 7_474];
/// R-3 (proposed, `docs/C-210_ECONOMIA_MOTORULUI.md` §5): ~390 MiB at batch 6, all three pieces scale with the batch (DEDUS).
const R3_AT_6_MIB: u64 = 390;

fn form(layers: usize, batch: usize, n: usize, shared: bool, p_only: bool) -> Form {
    Form {
        layers,
        batch,
        n,
        shared,
        state: State::Board,
        p_only,
    }
}

fn total_mib(f: &Form) -> i64 {
    mm::budget_form(f).unwrap().total().div_ceil(MIB) as i64
}

/// Margin above the reserve and the gate's word, at `free` MiB, minus `saved` MiB.
fn margin(f: &Form, free: i64, saved: u64) -> (i64, &'static str) {
    let m = free - mm::RESERVE_MIB as i64 - total_mib(f) + saved as i64;
    let w = if m < 0 {
        "NU INCAPE"
    } else if (m as u64) < mm::AT_LIMIT_MIB {
        "LA LIMITA"
    } else {
        "INCAPE"
    };
    (m, w)
}

fn r3(batch: usize) -> u64 {
    R3_AT_6_MIB * batch as u64 / 6
}

fn v(ok: bool) -> &'static str {
    if ok { "DA" } else { "NU" }
}

#[test]
fn t516_ce_cumparam_cu_1117_mib() {
    // ---- the verdict's arithmetic (MEASURED → CALCUL)
    let dz = STEP_Z_MS - STEP_M_MS;
    let dvo = STEP_O_MS - STEP_Z_MS;
    let dmo = STEP_O_MS - STEP_M_MS;
    println!(
        "T516 masurat: Z - M {dz:+.3} ms, O - Z {dvo:+.3} ms (R-V4b: {}), O - M {dmo:+.3} ms ({:+.2} %), eliberat {FREED_MIB:.1} MiB",
        v((-6.0..=-4.0).contains(&dvo)),
        100.0 * dmo / STEP_M_MS
    );

    // ---- C1 / C2: the free VRAM before the arena, from the night form (12 × 768, 6 × 4, state on the board)
    let z12 = form(12, 6, 4, true, false);
    let m12 = form(12, 6, 4, false, false);
    let (tz, tm) = (total_mib(&z12), total_mib(&m12));
    let free_z = tz + FREE_Z_TRAIN_MIB;
    let free_m = tm + FREE_M_TRAIN_MIB;
    let copies = tm - tz;
    println!(
        "T516 C1 noaptea 12 x 768 6 x 4: Z tine {tz} MiB -> liber inaintea arenei {free_z}; M tine {tm} MiB -> {free_m}; vechi {FREE_OLD:?}"
    );
    let c1 = (free_z - free_m).abs() <= 20 && (7_222..=7_624).contains(&free_z);
    println!("C1 {}", v(c1));
    println!(
        "T516 C2 cele 3 copii in biblioteca {copies} MiB fata de {FREED_MIB:.1} masurat: C2 {}",
        v((copies as f64 - FREED_MIB).abs() <= 5.0)
    );

    // ---- C3: the copy acc = g in the library's step
    let bz = mm::budget_form(&z12).unwrap().base;
    let bm = mm::budget_form(&m12).unwrap().base;
    let (sz, sm) = (mm::step_us(&bz) / 1e3, mm::step_us(&bm) / 1e3);
    println!(
        "T516 C3 step_us: Z {sz:.2} ms, M {sm:.2} ms, copia {:+.2} ms fata de {dz:+.3} masurat: C3 {}",
        sz - sm,
        v(((sz - sm) - dz).abs() <= 0.5)
    );
    // The library must hold: the shared zones need less board memory and a copy more on the step.
    assert!(tz < tm && sz > sm);

    // ---- C4 … C9: what fits, at the free VRAM recovered from Z (and at the older 7 372 for comparison)
    let free = free_z;
    let rows: [(&str, Form, u64); 11] = [
        ("16 x 768 6 x 4 zone comune", form(16, 6, 4, true, false), 0),
        (
            "16 x 768 6 x 4 zone comune + R-3",
            form(16, 6, 4, true, false),
            r3(6),
        ),
        (
            "16 x 768 6 x 4 zone comune + P comun",
            form(16, 6, 4, true, true),
            0,
        ),
        ("16 x 768 3 x 8 zone comune", form(16, 3, 8, true, false), 0),
        ("26 x 768 3 x 8 zone comune", form(26, 3, 8, true, false), 0),
        (
            "26 x 768 3 x 8 zone comune + R-3",
            form(26, 3, 8, true, false),
            r3(3),
        ),
        (
            "26 x 768 3 x 8 zone comune + P comun",
            form(26, 3, 8, true, true),
            0,
        ),
        ("26 x 768 6 x 4 zone comune", form(26, 6, 4, true, false), 0),
        (
            "12 x 768 12 x 2 zone comune",
            form(12, 12, 2, true, false),
            0,
        ),
        (
            "12 x 768 12 x 2 zone comune + P comun + R-3",
            form(12, 12, 2, true, true),
            r3(12),
        ),
        ("12 x 768 24 x 1", form(12, 24, 1, false, false), 0),
    ];
    let mut got = Vec::new();
    for (name, f, saved) in rows {
        let (m, w) = margin(&f, free, saved);
        let (m_old, w_old) = margin(&f, FREE_OLD[0], saved);
        let b = mm::budget_form(&f).unwrap();
        let step = mm::step_us(&b.base) / 1e3;
        let ksym = (f.batch * f.n * mm::CTX) as f64 / step;
        println!(
            "T516 {name}: pe placa {} MiB; la {free} marja {m:+} {w}; la 7372 {m_old:+} {w_old}; pasul ~{step:.1} ms (DEDUS), {:.0} simb/s",
            total_mib(&f) - saved as i64,
            ksym * 1e3
        );
        // Our margin is the gate's when nothing is saved.
        if saved == 0 {
            let (_, fit) = mm::gate(&f, free as u64).unwrap();
            let gm = match fit {
                Fit::Fits { margin_mib } | Fit::AtLimit { margin_mib } => margin_mib,
                Fit::NoFit { missing_mib } => -missing_mib,
            };
            assert_eq!(m, gm, "{name}");
        }
        got.push((name, m, w, step));
    }
    let g = |name: &str| *got.iter().find(|r| r.0 == name).unwrap();

    let (m4, w4, _) = {
        let r = g("16 x 768 6 x 4 zone comune");
        (r.1, r.2, r.3)
    };
    println!("C4 {}", v(w4 == "LA LIMITA" && (150..=400).contains(&m4)));
    println!(
        "C5 {}",
        v(g("16 x 768 6 x 4 zone comune + R-3").2 == "INCAPE")
    );
    println!("C6 {}", v(g("16 x 768 3 x 8 zone comune").2 == "INCAPE"));
    let r7 = g("26 x 768 3 x 8 zone comune");
    let r7b = g("26 x 768 6 x 4 zone comune");
    println!(
        "C7 {}",
        v(r7.2 == "NU INCAPE" && (-400..=-100).contains(&r7.1) && r7b.1 < -1_000)
    );
    println!(
        "C8 {}",
        v(g("26 x 768 3 x 8 zone comune + P comun").2 == "INCAPE")
    );
    println!(
        "C9 {}",
        v(g("12 x 768 12 x 2 zone comune").2 == "NU INCAPE"
            && g("12 x 768 24 x 1").2 == "NU INCAPE")
    );

    // ---- C10: the step per symbol at 12 × 2 against 6 × 4 (same 24 windows per step)
    let s122 = g("12 x 768 12 x 2 zone comune").3;
    let gain = 100.0 * (sz - s122) / sz;
    println!(
        "T516 C10 pasul 12 x 2 ~{s122:.1} ms fata de 6 x 4 ~{sz:.1} ms: {gain:.1} % mai rapid pe simbol (DEDUS): C10 {}",
        v((4.0..=10.0).contains(&gain))
    );

    // What the library must hold whatever the predictions say: sharing more never needs more memory.
    assert!(g("16 x 768 6 x 4 zone comune + P comun").1 > m4);
    assert!(g("26 x 768 3 x 8 zone comune + P comun").1 > r7.1);
}
