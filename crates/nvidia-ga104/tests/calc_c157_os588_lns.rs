//! T402a–b (CALCUL, C-157 p.2, session 373): `--pas-q8-lns` on the board (os-588, set c, `ciclu-auto-20261205-0115`,
//! jurnale 455 / 456 / 457) against the predictions N5–N6 of `docs/C-169_PAS_8BITI_PLAN.md` §67. Numbers from the
//! board are MEASURED (the OS's step profile, median over 10 whole steps); everything else is arithmetic on them.
//! Nothing runs on a board here.

/// us per step: the two controls (`-wqa -cst`, rows 455 / 457) and `--pas-q8-lns` (row 456).
const CONTROLS_US: [f64; 2] = [71_714.0, 71_615.0];
const LNS_US: f64 = 74_376.0;
/// The programs `-lns` touches. Control (profile of the 00:59 cycle, the same OS and flags without `-lns`):
const LN_BACK_RES_US: f64 = 1_952.0; // 24 launches
const COLSUM_PART_US: f64 = 3_427.0; // 73 launches
/// With `-lns` (profile of the 01:15 cycle):
const LN_BACK_RES_CS_US: f64 = 5_735.0; // 24 launches
const COLSUM_PART_LNS_US: f64 = 2_466.0; // 49 launches
/// N6: ln_back_res_cs 75…100 us per launch, the step −0.5…−1.1 ms.
const N6_PER_LAUNCH: (f64, f64) = (75.0, 100.0);
/// Rows of one chunk at lot 6 (colsum_part::default_chunk(3 072)) and the chunks = the blocks of ln_back_res_cs.
const CHUNK: f64 = 56.0;
const T: f64 = 3_072.0;

#[test]
fn t402a_the_step_and_the_programs() {
    let control = (CONTROLS_US[0] + CONTROLS_US[1]) / 2.0;
    let d = LNS_US - control;
    let before = LN_BACK_RES_US + COLSUM_PART_US;
    let after = LN_BACK_RES_CS_US + COLSUM_PART_LNS_US;
    let per = LN_BACK_RES_CS_US / 24.0;
    let removed = (COLSUM_PART_US - COLSUM_PART_LNS_US) / 24.0;
    println!(
        "kt c402a: -lns {d:+.0} us pe pas; programele atinse {before:.0} -> {after:.0} us ({:+.0}); ln_back_res_cs {per:.1} us pe lansare (ln_back_res {:.1} + suma scoasa {removed:.1})",
        after - before,
        LN_BACK_RES_US / 24.0
    );
    // the step: +2.7 ms, the opposite sign of N6
    assert!((d - 2_711.5).abs() < 1.0);
    // the touched programs explain it (within the controls' spread of 99 us + the rest of the profile)
    assert!(((after - before) - d).abs() < 150.0);
    // the 24 sums really left colsum_part (40 us each, the plan said 43.8)
    assert!((removed - 40.0).abs() < 0.1);
    // N6 RATAT: 239 us per launch, 2.4 x the top of the band, 2.9 x ln_back_res alone
    assert!(per > 2.0 * N6_PER_LAUNCH.1);
    assert!((per / (LN_BACK_RES_US / 24.0) - 2.94).abs() < 0.01);
    // the rule of §67: a gain under 0.2 ms -> not in; here a loss
    assert!(d > 0.0);
}

#[test]
fn t402b_why_one_block_per_chunk_is_slow() {
    // DEDUS (not measured per row): ln_back_res_cs has one block per chunk -> 55 blocks of 256 threads for 48 SMs, the
    // rows of a chunk one after the other in each block; today's ln_back_res has one block per row (3 072 blocks).
    let blocks = (T / CHUNK).ceil();
    let per = LN_BACK_RES_CS_US / 24.0;
    let per_row = per / CHUNK;
    let warps_per_sm = blocks * 8.0 / 48.0;
    println!(
        "kt c402b: {blocks} blocuri pentru 48 SM ({warps_per_sm:.1} warp-uri pe SM), {per_row:.2} us pe rand in serie (planul: 1,4...1,9)"
    );
    assert_eq!(blocks, 55.0);
    assert!(warps_per_sm < 10.0);
    // ~4.3 us per row in series: about one memory round trip + two block reductions per row, not overlapped
    assert!(per_row > 4.0 && per_row < 4.5);
    // to reach the plan's 1.4…1.9 us per row the chunk's rows would have to overlap ~2.3…3 deep
    assert!(per_row / 1.9 > 2.2 && per_row / 1.4 < 3.1);
}
