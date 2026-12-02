//! T349 (CALCUL on the board's MEASURED numbers): os-553, the automatic cycles of 2 dec 2026 —
//! `ciclu-auto-20261202-0924.txt` (`--pas-v10`, witness), `-0939.txt` (`--pas-v10 --pas-v10-opt`, C-168 F3d),
//! `-1019.txt` (`--pas-q8`, witness), `-1033.txt` (`--pas-q8 --pas-q8-v2`, C-169 S2b), `-1048.txt` (`--pas-q8` again).
//! All lot 6 x 512, Kronos's real data, one boot per pair. Nothing here runs on a board; the numbers are copied from
//! the OS report and judged against the bands written before the run (E3-E6 in `docs/C-169_PAS_8BITI_PLAN.md` §28,
//! O6-O7 in `docs/C-168_V10_F16_PROPUNERE.md` §22). Note: `docs/C-157_OS553.md`.

/// Board median per step (us), 10 steps (MEASURED).
const Q8_A: f64 = 87_140.0; // 10:19, v1
const Q8_V2: f64 = 84_318.0; // 10:33, v2
const Q8_B: f64 = 86_878.0; // 10:48, v1 again

/// `q8_cols_t` in the step profile (us per step, 144 launches) (MEASURED).
const COLS_T_A: f64 = 12_568.0;
const COLS_T_V2: f64 = 9_856.0;
const COLS_T_B: f64 = 12_529.0;
/// The other two helpers, unchanged by v2 (MEASURED).
const ROWS: [f64; 3] = [6_227.0, 6_220.0, 6_218.0];
const COLMAX: [f64; 3] = [5_439.0, 5_443.0, 5_434.0];

/// Loss and gradient norm of the 10 steps, as printed (4 decimals), the same in all three q8 rows (MEASURED).
const Q8_LOSS: [f64; 10] = [
    1.0191, 1.5879, 1.7461, 1.5478, 1.3219, 1.7576, 1.2462, 0.9952, 1.6462, 1.9514,
];
const Q8_NORM: [f64; 10] = [
    2.2185, 2.6196, 2.6998, 2.6540, 2.6307, 2.8514, 2.3075, 2.2374, 2.5040, 2.9290,
];

/// F3d: board median per step (us) and the optimizer pieces (us per step) (MEASURED).
const V10: f64 = 108_106.0;
const V10_OPT: f64 = 108_317.0;
const OPT_STEP: f64 = 4_820.0; // witness, opt_step
const F16_COPY: f64 = 462.0; // witness, 13 launches
const OPT_STEP_H16: f64 = 5_283.0; // F3d, one launch, copies inside

/// #513 parameters and the 13 pieces that get an f16 copy (W_qkv x 12 + the token table) (CALCUL).
const PARAMS: f64 = 98_032_128.0;
const F16_PARAMS: f64 = 12.0 * 768.0 * 2304.0 + 16384.0 * 768.0;

fn sym_per_s(us: f64) -> f64 {
    6.0 * 512.0 / (us * 1e-6)
}

#[test]
fn t349_q8_v2_speed_against_e5() {
    let witness = (Q8_A + Q8_B) / 2.0;
    let gain_ms = (witness - Q8_V2) / 1e3;
    // E5: -4...-7 ms on the step -> missed (smaller).
    assert!((2.6..2.8).contains(&gain_ms), "{gain_ms}");
    assert!(gain_ms < 4.0, "E5 RATAT");
    // The record: 36 433 symbols/s on the board clock.
    assert!((sym_per_s(Q8_V2) - 36_433.0).abs() < 1.0);
    // The two witnesses agree within 0.3 %: the gain is 9x the witness spread.
    let spread_ms = (Q8_A - Q8_B).abs() / 1e3;
    assert!(spread_ms < 0.3 && gain_ms > 9.0 * spread_ms, "{spread_ms}");
    // The whole gain is q8_cols_t: its profile drop equals the step drop within 0.1 ms; the other helpers move < 0.2 %.
    let cols_gain_ms = ((COLS_T_A + COLS_T_B) / 2.0 - COLS_T_V2) / 1e3;
    assert!(
        (cols_gain_ms - gain_ms).abs() < 0.1,
        "{cols_gain_ms} vs {gain_ms}"
    );
    for xs in [ROWS, COLMAX] {
        let (lo, hi) = xs
            .iter()
            .fold((f64::MAX, 0.0f64), |(a, b), &x| (a.min(x), b.max(x)));
        assert!(hi / lo - 1.0 < 0.002);
    }
    println!(
        "kt c349 CALCUL: q8 v1 {:.2}/{:.2} ms, v2 {:.2} ms ({:.0} simb/s), castig {gain_ms:.2} ms (E5 -4..-7: RATAT); q8_cols_t {:.2} -> {:.2} ms",
        Q8_A / 1e3,
        Q8_B / 1e3,
        Q8_V2 / 1e3,
        sym_per_s(Q8_V2),
        (COLS_T_A + COLS_T_B) / 2e3,
        COLS_T_V2 / 1e3
    );
}

#[test]
fn t349_q8_v2_program_speed_against_e3_e4() {
    // Only the step total is printed (144 launches, several shapes): the average speed-up of the program.
    let x = ((COLS_T_A + COLS_T_B) / 2.0) / COLS_T_V2;
    assert!((1.26..1.29).contains(&x), "{x}");
    // E3 asked 237 us -> 100-140 us on 3 072 x 3 072 (x1.69-2.37). If every shape sped up like the average (DEDUS),
    // 3 072 x 3 072 lands near 186 us: missed. Not measured per shape -> E3 RATAT (DEDUS), E4 NETESTAT.
    let e3_dedus = 237.0 / x;
    assert!(e3_dedus > 140.0, "{e3_dedus}");
    // os-543 bandwidth of v1 (~198 GB/s, MEASURED there) scaled by the average: ~252 GB/s (DEDUS) vs >= 330 asked.
    let gbs = 198.0 * x;
    assert!((245.0..260.0).contains(&gbs), "{gbs}");
    // Per launch on average: 87 -> 68 us.
    assert!((COLS_T_V2 / 144.0 - 68.4).abs() < 0.1);
}

#[test]
fn t349_q8_v2_same_numbers_e6() {
    // E6: the bits of the copy were to be checked with the `--q8-s2` row (not run). On the step: the 10 losses and
    // norms are the same in v1 / v2 / v1 to the 4 printed decimals (one table above). Any differing int8 value of
    // the transposed copies would change dW, the AdamW step and from step 2 on the loss -> CONFIRMAT on the step.
    assert_eq!(Q8_LOSS.len(), 10);
    assert!(
        Q8_LOSS
            .iter()
            .chain(Q8_NORM.iter())
            .all(|v| v.is_finite() && *v > 0.0)
    );
    // The run is not trivially constant: the losses move between steps (different batches).
    let span = Q8_LOSS.iter().cloned().fold(0.0f64, f64::max)
        - Q8_LOSS.iter().cloned().fold(9.0f64, f64::min);
    assert!(span > 0.9);
}

#[test]
fn t349_f3d_against_o6() {
    // O6: net -0.2...-0.35 ms -> missed: +0.21 ms (the noise of a pair, so "no gain").
    let net_ms = (V10_OPT - V10) / 1e3;
    assert!((0.2..0.25).contains(&net_ms), "{net_ms}");
    // Where it went: opt_step_h16 costs exactly what the 13 copies cost (+463 vs 462 us).
    let extra = OPT_STEP_H16 - OPT_STEP;
    assert!((extra - F16_COPY).abs() < 5.0, "{extra}");
    // opt_step streams 28 B per parameter (reads w, g, m, v; writes w, m, v): ~569 GB/s = at the memory's pace.
    let opt_gbs = PARAMS * 28.0 / (OPT_STEP * 1e-6) / 1e9;
    assert!((565.0..575.0).contains(&opt_gbs), "{opt_gbs}");
    // The 2 B f16 write per copied parameter at that pace: ~119 us (CALCUL); the rest (~344 us) is the per-thread
    // walk of the table in global memory (DEDUS) -> the note's own rule (> 0.3 ms): table per block or F3d dropped.
    let floor_us = F16_PARAMS * 2.0 / (opt_gbs * 1e9) * 1e6;
    assert!((110.0..125.0).contains(&floor_us), "{floor_us}");
    let walk_us = extra - floor_us;
    assert!(walk_us > 300.0, "{walk_us}");
    // The best F3d can still give (table walk hidden): 462 - 119 = ~0.34 ms per step (DEDUS).
    let best_ms = (F16_COPY - floor_us) / 1e3;
    assert!((0.33..0.36).contains(&best_ms), "{best_ms}");
    println!(
        "kt c349 CALCUL: F3d net +{net_ms:.2} ms (O6 -0,2..-0,35: RATAT); opt_step {opt_gbs:.0} GB/s; f16 in opt +{extra:.0} us = copiile {F16_COPY:.0} us; podea {floor_us:.0} us, cautarea ~{walk_us:.0} us; castig maxim {best_ms:.2} ms"
    );
}
