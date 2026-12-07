//! T443 (CALCUL on MEASURED board lines, 7 Dec 15:35 / 15:42 / 15:49, `Cyber-hub/rezultate/os-automat/2026-12-07/
//! ciclu-auto-20261207-1535 / 1542 / 1549.txt`): the rows `--lot-513 8` / `9` asked by `C-173_LOT_lot-8-9.md` reached
//! the board. The arena check ran (the OS printed the arena it would use) but the step did NOT run: the rows carried
//! `--date-reale`, and the OS only has Kronos's S141 oracle at batch 2 or 6 (`real_batches_513` refuses, nothing sent).
//! That was our note's mistake (session 428). What the lines still give: the arena of today's [`Plan::bytes`] at batch 8
//! and 9 is the one the OS computed on the board. Nothing here runs on (or simulates) the board.
//!
//! Also here: the S141 window positions for batch 8 and 9 (steps 1 and 10), drawn by PyTorch 2.15.0+cpu itself with the
//! S141 rule (`torch.Generator().manual_seed(1134)`, `torch.randint(1341190791 - 512 - 1, (lot,), generator=g)` per
//! step), so the OS can check its own draw if it ever allows `--date-reale` at those batches. The same script gives
//! S141's `loturi.i64` at batch 2 and 6 byte for byte (SHA-256 checked against the hub's files). Only the draw: no
//! Kronos data and no loss oracle exist for batch 8 / 9.

use gpu_compute::train;
use nvidia_ga104::train_step::Plan;

const HEAP: u64 = nvidia_ga104::mmu::VA_BASE + 0x100_0000;
const MIB: f64 = 1_048_576.0;
const T: usize = 512;

/// MEASURED (the OS's check line, whole MiB): batch 6 at 15:35, batch 8 at 15:42, batch 9 at 15:49.
const ARENA_MEASURED: [(usize, f64); 3] = [(6, 4_689.0), (8, 5_754.0), (9, 6_286.0)];
/// MEASURED: VRAM free = the longest free piece, the same on all three rows.
const VRAM_FREE: f64 = 7_474.0;
const RESERVE: f64 = 256.0;

/// S141's string length (`integrare/kronos/ORACOL_DATE_REALE`).
const TOTAL: u64 = 1_341_190_791;

/// PyTorch 2.15.0+cpu, S141's rule: steps 1 and 10 at batch 6 (= the hub's table) and at batch 8 and 9.
const POS_L6: [[u64; 6]; 2] = [
    [
        279_145_862,
        518_214_093,
        915_399_206,
        352_686_366,
        165_793_673,
        1_052_688_074,
    ],
    [
        827_259_421,
        577_202_571,
        686_667_938,
        1_242_539_425,
        141_568_109,
        1_173_008_144,
    ],
];
const POS_L8: [[u64; 8]; 2] = [
    [
        279_145_862,
        518_214_093,
        915_399_206,
        352_686_366,
        165_793_673,
        1_052_688_074,
        1_103_452_072,
        372_706_645,
    ],
    [
        186_313_447,
        800_933_765,
        925_192_127,
        113_409_332,
        1_204_173_603,
        1_156_065_390,
        1_013_702_860,
        964_707_082,
    ],
];
const POS_L9: [[u64; 9]; 2] = [
    [
        279_145_862,
        518_214_093,
        915_399_206,
        352_686_366,
        165_793_673,
        1_052_688_074,
        1_103_452_072,
        372_706_645,
        1_034_864_104,
    ],
    [
        1_250_186_603,
        915_948_779,
        775_642_407,
        606_539_254,
        1_105_744_245,
        1_178_381_754,
        160_985_917,
        395_570_126,
        867_320_684,
    ],
];

fn arena_mib(bsz: usize) -> f64 {
    let inputs: Vec<u32> = (0..bsz * T)
        .map(|i| ((i * 7_919) % 16_384) as u32)
        .collect();
    Plan::new_tiles3(train::M513, bsz, T, &inputs, HEAP)
        .unwrap()
        .bytes() as f64
        / MIB
}

#[test]
fn t443a_arena_at_batch_8_and_9_is_the_boards() {
    for (b, want) in ARENA_MEASURED {
        let got = arena_mib(b);
        // The OS prints whole MiB (the plan with all of the row's options): within 1.5 MiB (6: +0.34, 8: +1.12, 9: +1.01 MiB, ~0.02 %).
        assert!(
            (got - want).abs() < 1.5,
            "batch {b}: Plan::bytes {got} MiB, board {want} MiB"
        );
    }
    // T439a's 532 MiB per sequence, now on the board: 6 → 8 → 9.
    let (a6, a8, a9) = (
        ARENA_MEASURED[0].1,
        ARENA_MEASURED[1].1,
        ARENA_MEASURED[2].1,
    );
    assert!(((a8 - a6) / 2.0 - 532.0).abs() <= 1.0);
    assert!(((a9 - a8) - 532.0).abs() <= 1.0);
    // And the arena + reserve fits the longest free piece at 9 with ~930 MiB left for the zones after it (T439b: ~450).
    let left9 = VRAM_FREE - a9 - RESERVE;
    assert!((900.0..960.0).contains(&left9), "{left9}");
}

#[test]
fn t443b_s141_positions_at_batch_8_and_9() {
    // One generator for the whole run: step 1 at batch 8 / 9 starts with step 1 at batch 6 (and 2).
    assert_eq!(POS_L8[0][..6], POS_L6[0]);
    assert_eq!(POS_L9[0][..8], POS_L8[0]);
    // From step 2 on the generator has consumed a different count, so step 10 differs.
    assert_ne!(POS_L8[1][..6], POS_L6[1]);
    assert_ne!(POS_L9[1][..8], POS_L8[1]);
    // Every window fits the string: p + 513 <= TOTAL.
    for p in POS_L8.iter().flatten().chain(POS_L9.iter().flatten()) {
        assert!(*p + 513 <= TOTAL);
    }
}

#[test]
fn t443c_print_the_gaps() {
    for (b, want) in ARENA_MEASURED {
        println!(
            "T443c batch {b}: Plan::bytes {:.2} MiB, board {want} MiB, gap {:+.2}",
            arena_mib(b),
            want - arena_mib(b)
        );
    }
}
