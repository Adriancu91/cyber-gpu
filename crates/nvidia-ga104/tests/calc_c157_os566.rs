//! T366 (CALCUL on the board's MEASURED numbers): os-566, `q8_rows_cm` for the weight copies in the 8-bit step
//! (`--pas-q8-rcm`, C-169 S5-B). Rows of one start (`ciclu-auto-20261203-1754 / -1810.txt`, OS `bc7e00d`): (1) witness
//! `--pas-q8` (v3 + v10 + cap, the defaults), (2) the same with `--pas-q8-rcm`. Lot 6 x 512, Kronos's real data.
//! Nothing here runs on a board; the numbers are copied from the reports and judged against S4 / S5 written before the
//! code (`docs/C-169_PAS_8BITI_PLAN.md` §43, §45). Note: `docs/C-157_OS566.md`.

/// `placa` per step, us, median over 10 steps (MEASURED).
const WITNESS: f64 = 77_914.0;
const RCM: f64 = 79_808.0;
/// os-561's v3 row (the same command as today's witness, another start; MEASURED).
const OS561_V3: f64 = 77_848.0;

/// Losses and norms of the 10 steps, 4 decimals as printed, x1e4 (MEASURED). Identical on both rows.
const LOSS: [[u32; 10]; 2] = [
    [
        10_191, 15_879, 17_461, 15_478, 13_219, 17_576, 12_462, 9_952, 16_462, 19_514,
    ],
    [
        10_191, 15_879, 17_461, 15_478, 13_219, 17_576, 12_462, 9_952, 16_462, 19_514,
    ],
];
const NORM: [[u32; 10]; 2] = [
    [
        22_185, 26_196, 26_998, 26_540, 26_307, 28_514, 23_075, 22_374, 25_040, 29_290,
    ],
    [
        22_185, 26_196, 26_998, 26_540, 26_307, 28_514, 23_075, 22_374, 25_040, 29_290,
    ],
];

/// Profile by stage (us, median over 10 steps; MEASURED). Witness / rcm.
const STAGE_Q8: [f64; 2] = [3_578.0, 5_612.0];
const STAGE_BACK: [f64; 2] = [49_548.0, 49_469.0];
const STAGE_FWD: [f64; 2] = [17_799.0, 17_766.0];
const STAGE_OPT: [f64; 2] = [5_531.0, 5_527.0];
const STAGE_XENT: [f64; 2] = [1_257.0, 1_256.0];
const STAGE_F16: [f64; 2] = [173.0, 166.0];
const STAGE_LOT: [f64; 2] = [33.0, 34.0];
const LAUNCHES: [u32; 2] = [828, 780];

/// Profile by program (us, launches; MEASURED). Witness / rcm.
const Q8_ROWS: [(f64, u32); 2] = [(6_253.0, 120), (4_897.0, 72)];
const Q8_COLMAX: [(f64, u32); 2] = [(5_439.0, 144), (4_284.0, 96)];
const Q8_ROWS_CM: (f64, u32) = (4_461.0, 48);
const COLS_T_V3: [f64; 2] = [6_513.0, 6_531.0];

/// The four weight shapes of one #513 layer, (rows, cols) of W as the copies see it.
const SHAPES: [(u32, u32); 4] = [(2304, 768), (768, 768), (3072, 768), (768, 3072)];
/// SMs on the RTX 3070 Ti (GA104, public NVIDIA sheet).
const SMS: u32 = 48;

fn sym_per_s(us: f64) -> f64 {
    6.0 * 512.0 / (us * 1e-6)
}

#[test]
fn t366_s5_same_numbers() {
    // S5: the same 10 losses and norms as the witness in the same start.
    assert_eq!(LOSS[0], LOSS[1]);
    assert_eq!(NORM[0], NORM[1]);
}

#[test]
fn t366_s4_time_missed_slower() {
    // S4: step -0.8 ... -1.5 ms predicted; measured +1.89 ms -> MISSED (slower).
    let d = RCM - WITNESS;
    assert_eq!(d, 1_894.0);
    assert!(d > 0.0);
    // q8:copie-greutati 3.57 -> ~2.1-2.7 ms predicted; measured 5.61 ms.
    const { assert!(STAGE_Q8[1] > 2_700.0) };
    assert_eq!(STAGE_Q8[1] - STAGE_Q8[0], 2_034.0);
    // Everything else within +-0.1 ms: the loss is in the copy stage alone.
    for s in [
        STAGE_BACK, STAGE_FWD, STAGE_OPT, STAGE_XENT, STAGE_F16, STAGE_LOT,
    ] {
        assert!((s[1] - s[0]).abs() < 100.0, "{s:?}");
    }
    let sum = |i: usize| {
        STAGE_Q8[i]
            + STAGE_BACK[i]
            + STAGE_FWD[i]
            + STAGE_OPT[i]
            + STAGE_XENT[i]
            + STAGE_F16[i]
            + STAGE_LOT[i]
    };
    // Stage medians do not add up exactly to the step median: 5 / 22 us apart.
    assert_eq!((sum(0) - WITNESS, sum(1) - RCM), (5.0, 22.0));
    // 48 launches fewer, as written (S3).
    assert_eq!(LAUNCHES[0] - LAUNCHES[1], 48);
    // Today's witness = os-561's v3 row within 0.1 %.
    assert!((WITNESS / OS561_V3 - 1.0).abs() < 0.001);
    assert_eq!(sym_per_s(WITNESS).floor() as u32, 39_428);
    assert_eq!(sym_per_s(RCM).floor() as u32, 38_492);
}

#[test]
fn t366_the_new_program_costs_more_than_the_two_it_replaces() {
    // The 48 weight launches taken away from q8_rows and q8_colmax cost (witness - rcm):
    let rows_w = Q8_ROWS[0].0 - Q8_ROWS[1].0;
    let colmax_w = Q8_COLMAX[0].0 - Q8_COLMAX[1].0;
    assert_eq!(
        (Q8_ROWS[0].1 - Q8_ROWS[1].1, Q8_COLMAX[0].1 - Q8_COLMAX[1].1),
        (48, 48)
    );
    assert_eq!(rows_w, 1_356.0);
    assert_eq!(colmax_w, 1_155.0);
    let old = rows_w + colmax_w;
    assert_eq!(old, 2_511.0);
    // q8_rows_cm does the same work in 4.46 ms: x1.78, +1.95 ms.
    assert_eq!(Q8_ROWS_CM.1, 48);
    assert!((Q8_ROWS_CM.0 / old - 1.777).abs() < 0.001);
    assert_eq!(Q8_ROWS_CM.0 - old, 1_950.0);
    // q8_cols_t untouched (18 us).
    assert!((COLS_T_V3[1] - COLS_T_V3[0]).abs() < 30.0);
    // Per launch: 93 us against 28 + 24 us.
    assert_eq!((Q8_ROWS_CM.0 / 48.0).round(), 93.0);
    assert_eq!((rows_w / 48.0).round(), 28.0);
    assert_eq!((colmax_w / 48.0).round(), 24.0);
}

#[test]
fn t366_the_grid_is_the_likely_cause() {
    // Blocks per launch (CALCUL from the sources' grids): q8_rows one block per row, q8_colmax ceil(cols/256) x rows/64,
    // q8_rows_cm rows/64. The new program starts 64x fewer blocks than q8_rows and at most one per SM.
    let mut rows_cm_blocks = Vec::new();
    for (rows, cols) in SHAPES {
        let q8_rows = rows;
        let colmax = cols.div_ceil(256) * (rows / 64);
        let rcm = rows / 64;
        assert_eq!(q8_rows / rcm, 64);
        assert!(colmax >= 3 * rcm);
        assert!(rcm <= SMS);
        rows_cm_blocks.push(rcm);
    }
    assert_eq!(rows_cm_blocks, [36, 12, 48, 12]);
    // Two of the four shapes leave 36 of the 48 SMs idle; the 768 x 3072 block streams 64 x 3072 x 4 B = 768 KiB alone.
    assert_eq!(rows_cm_blocks.iter().filter(|&&b| b == 12).count(), 2);
    assert_eq!(64 * 3072 * 4 / 1024, 768);
    // S6 (`--pas-q8-dy`) uses the same program on dY [t, n] with t = 3072 at lot 6: 48 blocks per launch as well.
    assert_eq!(3072 / 64, SMS);
}
