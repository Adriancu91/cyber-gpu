//! T367 (CALCUL, plan only; nothing runs on a board): C-173 (1b), the int8 weight copies of the 8-bit step made in three
//! launches over all 48 matrices instead of 144 small ones (`docs/C-169_PAS_8BITI_PLAN.md` §51, written before code).
//! The lesson of os-566 (T366): count the blocks per launch, not only the bytes.

/// The four weight shapes of one #513 layer, (rows, cols); 12 layers.
const SHAPES: [(u64, u64); 4] = [(2304, 768), (768, 768), (3072, 768), (768, 3072)];
const LAYERS: u64 = 12;
const SMS: u64 = 48;
/// The board's copy speed (MEASURED, T358): 561 862 MB/s of traffic.
const COPY_MB_S: f64 = 561_862.0;
/// Today's stage `q8:copie-greutati` (os-566 witness, MEASURED) and its bytes (T358: ~1 200 MB).
const TODAY_US: f64 = 3_578.0;

fn sum(f: impl Fn(u64, u64) -> u64) -> u64 {
    LAYERS * SHAPES.iter().map(|&(r, c)| f(r, c)).sum::<u64>()
}

#[test]
fn t367_blocks_per_launch() {
    // Pass 1 (maxima): tiles of 64 rows x 256 columns over all 48 matrices in one launch.
    let p1 = sum(|r, c| (r / 64) * c.div_ceil(256));
    assert_eq!(p1, 5_184);
    // Pass 2 (scales): one thread per row and per column, 256 per block.
    let rows = sum(|r, _| r);
    let cols = sum(|_, c| c);
    assert_eq!((rows, cols), (82_944, 64_512));
    let p15 = (rows + cols).div_ceil(256);
    assert_eq!(p15, 576);
    // Pass 3 (both int8 copies): tiles of 64 x 64 (as q8_cols_t).
    let p2 = sum(|r, c| (r / 64) * (c / 64));
    assert_eq!(p2, 20_736);
    // Every launch has at least 12 blocks per SM (q8_rows_cm had at most 1).
    for b in [p1, p15, p2] {
        assert!(b / SMS >= 12, "{b}");
    }
}

#[test]
fn t367_bytes_and_band() {
    let elems = sum(|r, c| r * c);
    assert_eq!(elems, 84_934_656);
    let w = (elems * 4) as f64 / 1e6; // f32 read, MB
    let q = elems as f64 / 1e6; // one int8 copy, MB
    // Partials: row maxima per 256 columns, column maxima per 64 rows (the q8_colmax layout).
    let row_part = sum(|r, c| r * c.div_ceil(256));
    let col_part = sum(|r, c| (r / 64) * c);
    assert_eq!((row_part, col_part), (331_776, 1_327_104));
    let parts = ((row_part + col_part) * 4 * 2) as f64 / 1e6; // written once, read once
    let scales = (sum(|r, c| r + c) * 4 * 2) as f64 / 1e6;
    let total = 2.0 * w + 2.0 * q + parts + scales;
    assert!((total - 863.0).abs() < 2.0, "{total}");
    // At the copy speed: >= 1.54 ms. At today's efficiency of the stage (0.55, T358) 2.80 ms; at 0.70 2.20 ms.
    let min_us = total / COPY_MB_S * 1e6;
    assert!((min_us - 1_536.0).abs() < 5.0, "{min_us}");
    let at = |eff: f64| min_us / eff;
    assert!((at(0.55) - 2_793.0).abs() < 10.0);
    assert!((at(0.70) - 2_194.0).abs() < 10.0);
    // B4 band (written before code): 2.0-2.8 ms -> step -0.7 ... -1.6 ms against today's 3.58 ms.
    assert!(TODAY_US - at(0.55) > 750.0);
    assert!(TODAY_US - at(0.70) < 1_400.0);
    // Launches per step: 144 -> 3 (828 -> 687 with the head, lot 6).
    assert_eq!(828 - 144 + 3, 687);
}
