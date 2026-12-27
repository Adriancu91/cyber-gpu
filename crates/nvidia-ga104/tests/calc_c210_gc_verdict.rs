//! C-210, verdict of the short probe GC (`--garda-creste 250`, `cand-857g`, 27 Dec 2026 11:44-12:44, MEASURED by the
//! centre: `rezultate/2026-12-27-workstation-gc/REZULTAT.md`) — T533, CALCUL (pure host functions, no board model).
//! The rules GC-1...GC-5 were written before the probe (`docs/C-210_GARDA_CRESTE_PROBA.md`, commit 1178405) and are not
//! changed here. This test only checks that the unchanged library (`ScaleGuard`, G = 250) gives, character for character,
//! the guard lines the board printed: the three redos at 90 290, the three climbs and the line at the end of the list
//! (97 119). The board strings below are copied from `rezultate/os-automat/2026-12-27/ciclu-auto-20261227-1244.txt`.
//! Nothing here runs on the RTX 3070 Ti.

use nvidia_ga104::nefinit::{MAX_SKIPS_IN_A_ROW, RedoVerdict, S_MIN, ScaleGuard};

const CEIL: f32 = 16_384.0;
const FIRST: u32 = 88_001;
const LIST_END: u32 = 97_119; // `ore-max 1` stopped the list after this step
const BAD: u32 = 90_290;

/// Board lines (report rows 330, 337, 339, 341, 343, 345, 347), the guard part only.
const BOARD_AFTER_REDO: [&str; 3] = [
    "S acum 8192, plafon 16384, podea 1024; pasi sariti 1 (la rand acum 1); 0 pasi buni de la ultima schimbare (creste la 250)",
    "S acum 4096, plafon 16384, podea 1024; pasi sariti 2 (la rand acum 2); 0 pasi buni de la ultima schimbare (creste la 250)",
    "S acum 2048, plafon 16384, podea 1024; pasi sariti 3 (la rand acum 3); 0 pasi buni de la ultima schimbare (creste la 250)",
];
const BOARD_AFTER_CLIMB: [(u32, &str); 3] = [
    (
        90_539,
        "S acum 4096, plafon 16384, podea 1024; pasi sariti 3 (la rand acum 0); 0 pasi buni de la ultima schimbare (creste la 250)",
    ),
    (
        90_789,
        "S acum 8192, plafon 16384, podea 1024; pasi sariti 3 (la rand acum 0); 0 pasi buni de la ultima schimbare (creste la 250)",
    ),
    (
        91_039,
        "S acum 16384, plafon 16384, podea 1024; pasi sariti 3 (la rand acum 0); 0 pasi buni de la ultima schimbare (creste la 250)",
    ),
];
const BOARD_END: &str = "S acum 16384, plafon 16384, podea 1024; pasi sariti 3 (la rand acum 0); 6080 pasi buni de la ultima schimbare (creste la 250)";
/// `cuvantul 1/(S*n) scris si citit inapoi prin placa de 7 ori` (row 347).
const BOARD_WORD_WRITES: u32 = 7;
/// Steps below the ceiling after the overflow (90 290 ... 91 039).
const BOARD_BELOW_CEIL: u32 = 91_039 - 90_290 + 1;

fn line_part(g: &ScaleGuard) -> String {
    let l = g.line();
    let i = l.find("S acum").expect("the guard line has `S acum`");
    l[i..].to_string()
}

#[test]
fn t533_library_gives_the_board_lines() {
    let mut g = ScaleGuard::new(CEIL, S_MIN, 250, MAX_SKIPS_IN_A_ROW).unwrap();
    let (mut redo_lines, mut climbs) = (Vec::new(), Vec::new());
    // the word is written before the first step and again each time S changes (a redo or a climb)
    let mut word_writes = 1u32;
    let mut below_ceil = 0u32;
    for k in FIRST..=LIST_END {
        if k == BAD {
            for s in [8_192.0, 4_096.0, 2_048.0] {
                assert_eq!(g.after_norm_redo(f32::NAN), RedoVerdict::Redo { s });
                redo_lines.push(line_part(&g));
                word_writes += 1;
            }
        }
        if g.s < CEIL {
            below_ceil += 1;
        }
        let step_s = g.s;
        match g.after_norm_redo(0.45) {
            RedoVerdict::Apply { next_s } => {
                if next_s != step_s {
                    climbs.push((k, line_part(&g)));
                    word_writes += 1;
                }
            }
            other => panic!("pasul {k}: asteptam Apply, a iesit {other:?}"),
        }
    }
    for (got, want) in redo_lines.iter().zip(BOARD_AFTER_REDO) {
        println!("T533 refacere: {got}");
        assert_eq!(got, want);
    }
    assert_eq!(redo_lines.len(), 3);
    assert_eq!(climbs.len(), 3);
    for ((k, got), (wk, want)) in climbs.iter().zip(BOARD_AFTER_CLIMB) {
        println!("T533 urcare dupa {k}: {got}");
        assert_eq!((*k, got.as_str()), (wk, want));
    }
    let end = line_part(&g);
    println!("T533 capat: {end}");
    assert_eq!(end, BOARD_END);
    assert_eq!(word_writes, BOARD_WORD_WRITES);
    assert_eq!(below_ceil, BOARD_BELOW_CEIL);
    assert_eq!(below_ceil, 750);
}
