//! T352 (CALCUL on the board's MEASURED numbers): os-554, the automatic cycles of 2 dec 2026 — the combined rows started
//! by the centre twice in the same order (first start `ciclu-auto-20261202-1609 / -1624 / -1640.txt`, second start
//! `-1734 / -1749 / -1805.txt`): (1) the whole f16 path (`--pas-v10` + the head F4c / F4d / F4e), (2) the 8-bit step
//! with `q8_cols_t` v2 and the head forward on v10 (`--pas-q8 --pas-q8-v2 --pas-q8-v10`, C-169 S4e), (3) row 1 +
//! `--pas-v10-opt` (F3d). All lot 6 x 512, Kronos's real data. Nothing here runs on a board; the numbers are copied
//! from the OS report (`gpu-jurnal-373..379`) and judged against the bands written before the runs (W1-W3 in
//! `docs/C-169_PAS_8BITI_PLAN.md` §30). Note: `docs/C-157_OS554.md`.

/// Board median per step (us), 10 steps (MEASURED; `us pe pas placa (median)` in the board journals).
const F16: [f64; 2] = [105_347.0, 104_803.0]; // row 1, starts 1 and 2
const Q8_V10: [f64; 2] = [83_861.0, 83_944.0]; // row 2
const OPT: [f64; 2] = [105_613.0, 105_615.0]; // row 3
/// The 8-bit step with `q8_cols_t` v2 and the head on v9 (os-553, 10:33, another start).
const Q8_V2: f64 = 84_318.0;

/// Profile, us per step (MEASURED).
const HEAD_FWD_V9: f64 = 2_867.0; // inainte:logit on mm_tc_v9_nt, Q8_V2 row
const HEAD_FWD_V10: [f64; 2] = [2_406.0, 2_407.0]; // on mm_tc_v10_nt, rows 2
const TABLE_COPY: [f64; 2] = [171.0, 170.0]; // the one f16_copy (token table), rows 2
/// The head backward and the cross-entropy left on the old programs in the 8-bit rows: cap-dX (`mm_tc_v7`), cap-dW
/// (`mm_tc_v9_tn`), `xent`.
const Q8_HEAD_BACK: [[f64; 3]; 2] = [[3_983.0, 3_106.0, 1_454.0], [4_048.0, 3_106.0, 1_456.0]];
/// The same three on the f16 path rows 1: `mm_tc_v10n_nn_t2`, `mm_tc_v10_tn`, `xent_o16`.
const F16_HEAD_BACK: [[f64; 3]; 2] = [[2_507.0, 2_124.0, 1_254.0], [2_502.0, 2_111.0, 1_253.0]];
/// `opt` rows: `opt_step_h16`; f16 rows: `opt_step` + the 13 `f16_copy`.
const OPT_H16: [f64; 2] = [5_287.0, 5_285.0];
const OPT_PLAIN: [(f64, f64); 2] = [(4_788.0, 461.0), (4_786.0, 462.0)];
/// Stage `inapoi` (us), rows 1 and 3 of each start.
const BACK_F16: [f64; 2] = [69_202.0, 68_970.0];
const BACK_OPT: [f64; 2] = [69_512.0, 69_542.0];

/// Losses of the 10 steps (x1e4 as printed), identical in `--pas-q8` v1, v1 + v2 (os-553) and both rows 2 here.
const Q8_LOSSES: [u32; 10] = [
    10_191, 15_879, 17_461, 15_478, 13_219, 17_576, 12_462, 9_952, 16_462, 19_514,
];
const Q8_LOSSES_V10: [[u32; 10]; 2] = [Q8_LOSSES, Q8_LOSSES];

fn sym_per_s(us: f64) -> f64 {
    6.0 * 512.0 / (us * 1e-6)
}

#[test]
fn t352_w1_w3_q8_head_forward_on_v10() {
    // W1: the same losses and norms as --pas-q8 (the same bits): all 10 steps, both starts.
    for l in Q8_LOSSES_V10 {
        assert_eq!(l, Q8_LOSSES, "W1");
    }
    // W3: the head forward 2.2-2.6 ms on v10, f16_copy 0.15-0.30 ms.
    for (h, c) in HEAD_FWD_V10.iter().zip(TABLE_COPY) {
        assert!((2_200.0..2_600.0).contains(h), "W3 cap {h}");
        assert!((150.0..300.0).contains(&c), "W3 copia {c}");
    }
    // W2: net -0.1...-0.4 ms against --pas-q8 in the same start. No such witness ran; against the other start:
    // -0.46 / -0.37 ms (at the edge), by the pieces -0.29 ms (inside).
    let net: Vec<f64> = Q8_V10.iter().map(|s| (s - Q8_V2) / 1e3).collect();
    assert!(
        (-0.46..-0.45).contains(&net[0]) && (-0.38..-0.37).contains(&net[1]),
        "{net:?}"
    );
    let pieces = (HEAD_FWD_V10[0] + TABLE_COPY[0] - HEAD_FWD_V9) / 1e3;
    assert!((-0.4..-0.1).contains(&pieces), "W2 pe bucati {pieces}");
    // The 8-bit step record: 36 632 sym/s.
    assert!((36_630.0..36_640.0).contains(&sym_per_s(Q8_V10[0])));
    println!(
        "kt c352 W1-W3 CALCUL: W1 aceleasi 10 pierderi (2 porniri); W3 capul {:.0} / {:.0} us, copia {:.0} / {:.0} us; W2 pe bucati {pieces:.2} ms, pe pas fata de os-553 {:.2} / {:.2} ms",
        HEAD_FWD_V10[0], HEAD_FWD_V10[1], TABLE_COPY[0], TABLE_COPY[1], net[0], net[1]
    );
}

#[test]
fn t352_f16_path_and_opt() {
    // Row 1: the fourth and fifth start of the whole f16 path; best 104.80 ms = 29 312 sym/s.
    let best = F16.iter().cloned().fold(f64::MAX, f64::min);
    assert!((29_310.0..29_315.0).contains(&sym_per_s(best)));
    // Row 3 (F3d) costs +0.27 / +0.81 ms against row 1 of the same start...
    let d: Vec<f64> = OPT.iter().zip(F16).map(|(o, f)| (o - f) / 1e3).collect();
    assert!(
        (0.26..0.27).contains(&d[0]) && (0.81..0.82).contains(&d[1]),
        "{d:?}"
    );
    // ...but the program itself only +38 us: the rest is in `inapoi` (+0.31 / +0.57 ms), whose programs F3d does not
    // touch -> the third row of a start is slower (order or warm-up), not the program (DEDUS; separable only by
    // alternating the order).
    for ((h, (p, c)), (bo, bf)) in OPT_H16
        .iter()
        .zip(OPT_PLAIN)
        .zip(BACK_OPT.iter().zip(BACK_F16))
    {
        let prog = h - p - c;
        assert!((30.0..45.0).contains(&prog), "{prog}");
        let back = bo - bf;
        assert!((300.0..600.0).contains(&back), "{back}");
    }
}

#[test]
fn t352_head_back_on_the_8_bit_step() {
    // DEDUS from MEASURED pieces: the 8-bit rows still run cap-dX / cap-dW / xent on the old programs; the f16 path
    // runs them on v10n_nn_t2 / v10_tn / xent_o16. Moving them over: -2.66 / -2.74 ms on the step.
    let mut gains = Vec::new();
    for (q, f) in Q8_HEAD_BACK.iter().zip(F16_HEAD_BACK) {
        let g = (f.iter().sum::<f64>() - q.iter().sum::<f64>()) / 1e3;
        assert!((-2.8..-2.6).contains(&g), "{g}");
        gains.push(g);
    }
    let mean_gain = gains.iter().sum::<f64>() / 2.0;
    let mean_q8 = Q8_V10.iter().sum::<f64>() / 2.0;
    let after = mean_q8 + mean_gain * 1e3;
    assert!((81_100.0..81_300.0).contains(&after), "{after}");
    let s = sym_per_s(after);
    assert!((37_750.0..37_900.0).contains(&s), "{s}");
    println!(
        "kt c352 DEDUS: capul inapoi + eroarea pe f16 peste pasul pe 8 biti: {:.2} / {:.2} ms -> ~{:.1} ms pe pas, ~{s:.0} simb/s",
        gains[0],
        gains[1],
        after / 1e3
    );
}
