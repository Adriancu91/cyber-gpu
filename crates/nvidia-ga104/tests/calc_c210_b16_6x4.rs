//! C-210, the centre's note of 24 Dec 07:44 (a) (`docs/C-210_B16_6x4.md`), T511, **CALCUL**: does 16 × 768 at
//! 6 × 4 micro-batches fit on the board with AdamW's state on the board? The library's own gate
//! (`model_mare::gate`) on every form the OS has or could have: today's copies, the shared chain zones, the shared P,
//! "no `acc`" (VITEZA nr. 5: the saving is `acc` minus the 48 MiB token table, as T509), and 3 × 8 for comparison.
//! Predictions B16-1…B16-7 were written before this test (§2 of the note). Nothing here runs on the RTX 3070 Ti.

use nvidia_ga104::model_mare::{self as mm, Fit, Form, State};

/// MEASURED free VRAM before the arena (MiB): the probe of 23 Dec 18:35, and the older figure.
const FREE: [u64; 2] = [7_372, 7_474];
const MIB: u64 = 1 << 20;
/// The token table that "no `acc`" keeps as `tab` (VOCAB × E × 4 bytes = 48 MiB).
const TAB: u64 = (mm::VOCAB * mm::E * 4) as u64;

fn form(batch: usize, n: usize, shared: bool, p_only: bool) -> Form {
    Form {
        layers: 16,
        batch,
        n,
        shared,
        state: State::Board,
        p_only,
    }
}

/// Margin above the reserve (MiB) at `free`, minus `saved` bytes, with the gate's thresholds.
fn margin(f: &Form, free: u64, saved: u64) -> (i64, &'static str) {
    let (b, _) = mm::gate(f, free).unwrap();
    let total = b.total() - saved;
    let m = free as i64 - mm::RESERVE_MIB as i64 - total.div_ceil(MIB) as i64;
    let word = if m < 0 {
        "NU INCAPE"
    } else if (m as u64) < mm::AT_LIMIT_MIB {
        "LA LIMITA"
    } else {
        "INCAPE"
    };
    (m, word)
}

#[test]
fn t511_b16_6x4() {
    let today = form(6, 4, false, false);
    let shared = form(6, 4, true, false);
    let shared_p = form(6, 4, true, true);
    let p_only = form(6, 4, false, true);
    let s38 = form(3, 8, true, false);

    let (bs, _) = mm::gate(&shared, FREE[0]).unwrap();
    assert_eq!(
        bs.base.acc,
        4 * bs.base.n_params as u64,
        "acc = 4 · n_params"
    );
    let no_acc = bs.base.acc - TAB;

    let mut rows = Vec::new();
    for free in FREE {
        for (name, f, saved) in [
            ("ca azi (n-1 copii)", today, 0),
            ("zone comune", shared, 0),
            ("zone comune + P comun", shared_p, 0),
            ("zone comune + fara acc", shared, no_acc),
            ("zone comune + P comun + fara acc", shared_p, no_acc),
            ("P comun fara zone comune", p_only, 0),
            ("zone comune (pentru comparatie)", s38, 0),
        ] {
            let (m, w) = margin(&f, free, saved);
            let (b, fit) = mm::gate(&f, free).unwrap();
            if saved == 0 {
                // Our own margin is the gate's, to the MiB.
                let gm = match fit {
                    Fit::Fits { margin_mib } | Fit::AtLimit { margin_mib } => margin_mib,
                    Fit::NoFit { missing_mib } => -missing_mib,
                };
                assert_eq!(m, gm, "{name}");
            }
            println!(
                "T511 liber {free} MiB | 16 x 768 {} x {} {name}: pe placa {} MiB, marja {m:+} MiB, {w}",
                f.batch,
                f.n,
                (b.total() - saved).div_ceil(MIB)
            );
            rows.push((free, name, m, w));
        }
    }
    let get = |free: u64, name: &str| {
        rows.iter()
            .find(|r| r.0 == free && r.1 == name)
            .map(|r| (r.2, r.3))
            .unwrap()
    };
    let step_ms = mm::step_us(&bs.base) / 1_000.0;
    println!(
        "T511 n_params 16 x 768 = {}; acc {} MiB; fara acc castiga {} MiB; pasul 6 x 4 zone comune ~{step_ms:.0} ms (DEDUS)",
        bs.base.n_params,
        bs.base.acc.div_ceil(MIB),
        no_acc / MIB
    );

    // B16-1 … B16-7: the verdicts, printed; the test asserts only what the library must hold (the gate's words).
    let lo = FREE[0];
    let v = |ok: bool| if ok { "DA" } else { "NU" };
    let (m1, w1) = get(lo, "ca azi (n-1 copii)");
    let (m1h, w1h) = get(FREE[1], "ca azi (n-1 copii)");
    println!(
        "B16-1 {}",
        v(w1 == "NU INCAPE" && w1h == "NU INCAPE" && (-1_300..=-1_000).contains(&m1))
    );
    let _ = m1h;
    let (m2, w2) = get(lo, "zone comune");
    let (_, w2h) = get(FREE[1], "zone comune");
    println!(
        "B16-2 {}",
        v(w2 == "LA LIMITA" && w2h == "LA LIMITA" && (150..=350).contains(&m2))
    );
    let (m3, w3) = get(lo, "zone comune + P comun");
    println!(
        "B16-3 {}",
        v(w3 == "INCAPE" && (1_000..=1_500).contains(&m3))
    );
    let (m4, w4) = get(lo, "zone comune + fara acc");
    println!("B16-4 {}", v(w4 == "INCAPE" && (550..=750).contains(&m4)));
    let (m5, w5) = get(lo, "P comun fara zone comune");
    println!("B16-5 {}", v(w5 == "NU INCAPE" && (-400..0).contains(&m5)));
    let (_, w6) = get(lo, "zone comune (pentru comparatie)");
    println!("B16-6 {}", v(w6 == "INCAPE"));
    println!("B16-7 {}", v((330.0..=380.0).contains(&step_ms)));

    // What the library must hold whatever the predictions say: more sharing never needs more memory.
    assert!(m2 > m1 && m3 > m2 && m4 > m2);
    let (m35, _) = get(lo, "zone comune + P comun + fara acc");
    assert!(m35 > m3 && m35 > m4);
}
