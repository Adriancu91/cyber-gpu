//! T452 (CALCUL on MEASURED board lines, 7 Dec 2026 22:35 / 22:51 / 23:08, os-624 = OS `dcf43d8`, one boot, real data
//! of Kronos, batch 6, `Cyber-hub/rezultate/os-automat/2026-12-07/ciclu-auto-20261207-2235 / 2251 / 2308.txt`): the
//! witness row (`--pas-q8 ... -pmax --pas-atentie-v5 --date-reale --lot-513 6`), the same + `--pas-atentie-f1` (step
//! F1, `attn_fwd_tc_f1`) and the same + `--pas-atentie-h16` (step D1, dS written in f16 + dQKV reading f16). Here: the
//! verdicts of F1-3 and D1-3, written BEFORE the code (`docs/C-173_ATENTIA_PROPRIE_PLAN.md` §10.3, `a2479cc`), and the
//! reading rule written there (same numbers AND gain >= 0.3 ms -> default; 0.1-0.3 -> option; below -> dropped).
//! Nothing here runs on (or simulates) the board.

const T: f64 = 512.0;
const BATCH: f64 = 6.0;

/// MEASURED: median board step (µs, 10 steps read whole) and launches, rows witness / F1 / D1.
const STEP: [f64; 3] = [70_338.0, 71_983.0, 70_886.0];
const LAUNCHES: [u32; 3] = [494, 494, 494];
/// MEASURED: per program (µs over the 12 layers; the OS profile keeps the old labels): forward attention
/// (`attn_fwd_tc` label), dS (`attn_back_tile0_tc_v4` label), dQKV (`attn_back_tile_tc16_v4` label).
const FWD: [f64; 3] = [3_145.0, 4_866.0, 3_140.0];
const DS: [f64; 3] = [5_856.0, 5_853.0, 6_357.0];
const DQKV: [f64; 3] = [5_459.0, 5_462.0, 5_560.0];
/// MEASURED: the ten losses and gradient norms as printed (4 decimals), identical on the three rows.
const LOSS: [f64; 10] = [
    1.0191, 1.5879, 1.7461, 1.5478, 1.3219, 1.7576, 1.2462, 0.9952, 1.6462, 1.9514,
];
const NORM: [f64; 10] = [
    2.2185, 2.6196, 2.6998, 2.6540, 2.6307, 2.8514, 2.3075, 2.2374, 2.5040, 2.9290,
];
const LOSS_ROWS: [[f64; 10]; 3] = [LOSS, LOSS, LOSS];
const NORM_ROWS: [[f64; 10]; 3] = [NORM, NORM, NORM];

/// Written BEFORE (§10.3): F1-3 forward 3.135 -> 2.1..2.8 ms, step -0.3..-1.0 ms; D1-3 dS + dQKV 11.28 -> 10.2..11.0 ms,
/// step -0.3..-1.1 ms. And the T436c worst case for F1 (no L2 help at all): +0.63 ms net; +1.68 ms memory alone.
const F1_FWD: (f64, f64) = (2_100.0, 2_800.0);
const F1_STEP_GAIN: (f64, f64) = (300.0, 1_000.0);
const F1_WORST_NET: f64 = 630.0;
const F1_MEMORY_NO_L2: f64 = 1_680.0;
const D1_DS_DQKV: (f64, f64) = (10_200.0, 11_000.0);
const D1_STEP_GAIN: (f64, f64) = (300.0, 1_100.0);

fn tok_s(us: f64) -> f64 {
    BATCH * T / (us / 1e6)
}

#[test]
fn t452a_same_numbers_on_all_three_rows() {
    for r in 1..3 {
        assert_eq!(LOSS_ROWS[r], LOSS_ROWS[0], "row {r}");
        assert_eq!(NORM_ROWS[r], NORM_ROWS[0], "row {r}");
        assert_eq!(LAUNCHES[r], LAUNCHES[0]);
    }
    // The witness: 43 675 symbols/s, the same as os-620 / os-624's ~43 700.
    let w = tok_s(STEP[0]);
    assert!((43_600.0..43_750.0).contains(&w), "{w}");
}

#[test]
fn t452b_f1_missed_slower() {
    let d_fwd = FWD[1] - FWD[0];
    let d_step = STEP[1] - STEP[0];
    // F1-3 MISSED: the forward program got slower, not faster.
    assert!(FWD[1] > F1_FWD.1, "{}", FWD[1]);
    assert!(d_step > 0.0 && -d_step < F1_STEP_GAIN.0);
    // +1.72 ms on the program, +1.65 ms on the step: past the worst case written before (+0.63) and about the whole
    // memory cost alone (+1.68): the saved product bought ~nothing.
    assert!((1_700.0..1_740.0).contains(&d_fwd), "{d_fwd}");
    assert!((1_620.0..1_670.0).contains(&d_step), "{d_step}");
    assert!(d_fwd > F1_WORST_NET);
    assert!((d_fwd - F1_MEMORY_NO_L2).abs() < 100.0);
    // The other attention programs did not move (< 10 µs): the slowdown is F1's alone.
    assert!((DS[1] - DS[0]).abs() < 10.0 && (DQKV[1] - DQKV[0]).abs() < 10.0);
    // Symbols per second: 43 675 -> 42 677 (-2.3 %).
    let r = tok_s(STEP[1]) / tok_s(STEP[0]) - 1.0;
    assert!((-0.024..-0.022).contains(&r), "{r}");
}

#[test]
fn t452c_d1_missed_slower() {
    let before = DS[0] + DQKV[0];
    let after = DS[2] + DQKV[2];
    // D1-3 MISSED: dS + dQKV 11.315 -> 11.917 ms (band 10.2-11.0).
    assert!(after > D1_DS_DQKV.1, "{after}");
    assert!((590.0..615.0).contains(&(after - before)));
    // Most of it in the dS writer (+0.50 ms: the f16 half rows behind a barrier with buffer semantics on every key
    // tile, 64-bit stores), the rest in dQKV (+0.10 ms: 64-bit loads and the widening).
    assert!((490.0..510.0).contains(&(DS[2] - DS[0])));
    assert!((95.0..105.0).contains(&(DQKV[2] - DQKV[0])));
    let d_step = STEP[2] - STEP[0];
    assert!(d_step > 0.0 && -d_step < D1_STEP_GAIN.0);
    assert!((540.0..560.0).contains(&d_step), "{d_step}");
    // The forward program did not move.
    assert!((FWD[2] - FWD[0]).abs() < 10.0);
}

#[test]
fn t452d_reading_rule_drops_both() {
    // Rule (§10.3): same numbers AND gain >= 0.3 ms -> default; 0.1..0.3 -> option; below 0.1 -> dropped.
    fn verdict(gain_us: f64) -> &'static str {
        if gain_us >= 300.0 {
            "implicit"
        } else if gain_us >= 100.0 {
            "optiune"
        } else {
            "renuntat"
        }
    }
    assert_eq!(verdict(STEP[0] - STEP[1]), "renuntat");
    assert_eq!(verdict(STEP[0] - STEP[2]), "renuntat");
}

#[test]
fn t452e_what_it_says_about_f7() {
    // F7 drops P from memory (the lesson of F1: attention's memory traffic costs about full price, its products about
    // nothing) but writes dS once as f16 half rows with 64-bit stores and reads them in the dQ pass the D1 way. Upper
    // bound of what D1's path cost here: +0.60 ms of the step; F7's dS writer has no buffer-semantics barrier, so its
    // share is expected below that. The F-6 band (63.5-68.0 ms) stays as written; this is noted as a risk only.
    let d1_path_cost = (DS[2] - DS[0]) + (DQKV[2] - DQKV[0]);
    assert!(d1_path_cost < 700.0);
    let f6_slow_end = 68_000.0;
    assert!(f6_slow_end + d1_path_cost < STEP[0]);
}
