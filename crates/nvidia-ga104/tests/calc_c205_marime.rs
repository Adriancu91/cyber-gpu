//! T494 (CALCUL / DEDUS, cloud, no board): C-205 point 2 (Adrian 21 Dec 22:36: "if it helps, we grow the
//! parameters; Kronos proposes the size, with the note and the time estimated"). Kronos needs to know which sizes
//! fit on the RTX 3070 Ti in the OS's training shape (batch 6 x 512, 4 micro-batches = Kronos's 24 windows) and how
//! long one step takes, before it proposes a size. Here:
//!
//! * the arena of each candidate shape comes from today's [`Plan::bytes`] (`Plan::new_tiles3`, the function the OS
//!   uses, which gave the board's 4 689 MiB at batch 6 to < 1 MiB, T439a);
//! * the zones after the arena, the accumulator and the three chain copies of `--adunare-loturi-4` are the board's
//!   MEASURED numbers at #513 (`docs/C-198_1.4_LOT6_ADUNARE4.md` §2), scaled to the candidate by what each zone is
//!   made of (DEDUS);
//! * the step time scales the MEASURED step of night 7 (273 295 µs, `cand-766a`, 20 Dec) by the arithmetic of one
//!   step (DEDUS, ±15 %).
//!
//! Nothing here runs on (or simulates) the board. Changing only the layer count keeps every program and shape of
//! the default chain (more launches of the same programs); a wider E is new shapes for the programs and would need
//! its own SIMULARE checks first.

use gpu_compute::train::{self, Arch};
use nvidia_ga104::train_step::Plan;

const HEAP: u64 = nvidia_ga104::mmu::VA_BASE + 0x100_0000;
const MIB: f64 = 1_048_576.0;
const T: usize = 512;

/// MEASURED (os-620 and every night since): free VRAM / longest piece before the arena, MiB.
const VRAM_FREE: f64 = 7_474.0;
/// DECIZII 25 Nov 11:55: the reserve the OS keeps, MiB.
const RESERVE: f64 = 256.0;
/// MEASURED at #513, batch 6 (T439, `docs/C-173_LOT_MARE_PLAN.md` §1): zones after the arena, MiB.
/// q8 weight copies (int8, scale with the layers' weights) 162 + 1; head f16 copy 28 (vocab x E); -cst fixed 9.6
/// (columns, scale with L x E); launch zone 3.
const Q8_513: f64 = 163.0;
const HEAD16_513: f64 = 28.0;
const CST_FIXED_513: f64 = 9.6;
const LAUNCH_ZONE: f64 = 3.0;
/// Per sequence at #513: head dY f16 16 (T x vocab, not the layers); the rest 3 + 3.17 + 2.65 + 2.44 (layers x T x E).
const HEAD_DY_PER_SEQ: f64 = 16.0;
const LAYER_ZONES_PER_SEQ_513: f64 = 3.0 + 3.17 + 2.65 + 2.44;
/// MEASURED: one copy of the chain zones, batch 6 = 372.5 MiB, batch 2 = 260.0 MiB (`C-198_1.4` §2) →
/// fixed 203.9 + 28.1 per sequence, of which the head dY's 16 per sequence does not grow with the layers.
const COPY6_513: f64 = 381_392.0 / 1024.0;
const COPY2_513: f64 = 266_208.0 / 1024.0;
/// MEASURED: VRAM free before the three copies at #513, batch 6 x 4 (rule R1 of 1.4 passed with F ≈ 2 020 MiB).
const FREE_BEFORE_COPIES_513: f64 = 2_024.0;
/// MEASURED, night 7 (`cand-766a`, 20 Dec, `docs/C-198_3.8_NOPTILE.md`): median step, batch 6 x 4, µs.
const STEP_513_US: f64 = 273_295.0;
/// MEASURED (os-620 profile): the parts of the step that do not grow with the batch (optimizer, q8 copies, f16
/// copy), µs for ONE optimizer step; they scale with the weights.
const STEP_FIXED_513_US: f64 = 5_525.0 + 1_624.0 + 173.0;
/// Windows of one step (24 x 512 tokens).
const TOKENS_PER_STEP: f64 = 24.0 * 512.0;

fn arch(layers: usize, e: usize) -> Arch {
    Arch {
        vocab: 16_384,
        ctx: T,
        n_emb: e,
        heads: e / 64,
        layers,
    }
}

/// Weights of a `kronos_gpt` network (tied head): 12E² + 13E per layer, V·E + T·E + 2E outside.
fn params(a: &Arch) -> f64 {
    let e = a.n_emb as f64;
    a.layers as f64 * (12.0 * e * e + 13.0 * e) + (a.vocab as f64 + a.ctx as f64) * e + 2.0 * e
}

/// Weights inside the layers only (what the int8 copies and the layer zones are made of).
fn layer_params(a: &Arch) -> f64 {
    a.layers as f64 * 12.0 * (a.n_emb as f64).powi(2)
}

/// L x E relative to #513 (what the per-layer activation zones scale with).
fn le(a: &Arch) -> f64 {
    (a.layers * a.n_emb) as f64 / (12.0 * 768.0)
}

struct Fit {
    params_m: f64,
    arena: f64,
    zones: f64,
    acc: f64,
    copy: f64,
    /// MiB left after everything, above the reserve (negative = does not fit).
    margin: f64,
    step_ms: f64,
}

/// MEASURED (T444, os-620, 7 Dec): one chain (forward + backward) at batch b = 11.17 ms + 9.88 ms · b at #513.
const CHAIN_FIXED_US: f64 = 11_170.0;
const CHAIN_PER_SEQ_US: f64 = 9_880.0;
/// MEASURED (`ciclu-auto-20261221-1409`, the weights' upload): host → board through the copy engine, MB/s.
const UPLOAD_MB_S: f64 = 12_228.0;

/// `b` sequences per micro-batch, `n` micro-batches (b · n = 24 windows), `mv_ram` = AdamW's m and v kept in RAM
/// (`Plan::new_tiles3_mv_ram`, `adam_ram`, C-157: in the code, not on the default chain, never in a long run).
fn fit_with(a: Arch, b: usize, n: usize, mv_ram: bool) -> Fit {
    let p = params(&a);
    let lp = layer_params(&a) / layer_params(&train::M513);
    let ve = a.n_emb as f64 / 768.0;
    let inputs: Vec<u32> = (0..b * T).map(|i| ((i * 7_919) % 16_384) as u32).collect();
    let plan = if mv_ram {
        Plan::new_tiles3_mv_ram(a, b, T, &inputs, HEAP)
    } else {
        Plan::new_tiles3(a, b, T, &inputs, HEAP)
    };
    let arena = plan.unwrap().bytes() as f64 / MIB;
    let bf = b as f64;
    let zones = Q8_513 * lp
        + HEAD16_513 * ve
        + CST_FIXED_513 * le(&a)
        + LAUNCH_ZONE
        + bf * (HEAD_DY_PER_SEQ + LAYER_ZONES_PER_SEQ_513 * le(&a));
    let acc = if n > 1 { 4.0 * p / MIB } else { 0.0 };
    let per_seq = (COPY6_513 - COPY2_513) / 4.0;
    let fixed = COPY6_513 - 6.0 * per_seq;
    // The head dY (16 MiB per sequence) stays; the rest of the copy grows with L x E (DEDUS).
    let copy = (fixed + bf * (per_seq - HEAD_DY_PER_SEQ)) * le(&a) + bf * HEAD_DY_PER_SEQ;
    let margin = VRAM_FREE - arena - zones - acc - (n as f64 - 1.0) * copy - RESERVE;
    // Step: night 7's step scaled by the arithmetic, then by the chain's cost at batch b (n chains of b instead of
    // 4 of 6), plus m and v up and down once per step when they live in RAM.
    let chain =
        (CHAIN_FIXED_US + CHAIN_PER_SEQ_US * bf) / (CHAIN_FIXED_US + CHAIN_PER_SEQ_US * 6.0);
    let opt = STEP_FIXED_513_US * p / params(&train::M513);
    let rest = (step_us(&a) - opt) * chain * n as f64 / 4.0;
    let mv = if mv_ram {
        2.0 * 8.0 * p / (UPLOAD_MB_S * 1e6) * 1e6
    } else {
        0.0
    };
    Fit {
        params_m: p / 1e6,
        arena,
        zones,
        acc,
        copy,
        margin,
        step_ms: (opt + rest + mv) / 1000.0,
    }
}

fn fit(a: Arch) -> Fit {
    fit_with(a, 6, 4, false)
}

/// Arithmetic of one token's training (forward + backward ≈ 3 x forward): 6 per weight in the layers and the
/// head, plus the attention's 12·L·T·E (QKᵀ and PV, both ways).
fn flops_per_token(a: &Arch) -> f64 {
    let e = a.n_emb as f64;
    6.0 * (layer_params(a) + a.vocab as f64 * e) + 12.0 * a.layers as f64 * T as f64 * e
}

/// The step scaled from night 7's: the optimizer part with the weights, the rest with the arithmetic (DEDUS).
fn step_us(a: &Arch) -> f64 {
    let m = train::M513;
    let fixed = STEP_FIXED_513_US * params(a) / params(&m);
    fixed + (STEP_513_US - STEP_FIXED_513_US) * flops_per_token(a) / flops_per_token(&m)
}

const CANDIDATES: [(usize, usize); 6] = [
    (12, 768),
    (16, 768),
    (20, 768),
    (24, 768),
    (12, 1024),
    (16, 1024),
];

#[test]
fn t494a_the_baseline_is_the_board() {
    let f = fit(train::M513);
    // 98 032 128 weights (the OS's line), the arena of T439a, the accumulator of 1.4 (373 MiB).
    assert!((f.params_m - 98.032_128).abs() < 1e-6);
    assert!((f.arena - 4_689.0).abs() < 1.0, "{}", f.arena);
    assert!((f.acc - 374.0).abs() < 1.0, "{}", f.acc);
    assert!((f.copy - COPY6_513).abs() < 0.01, "{}", f.copy);
    // Free before the copies: MEASURED 2 024; the sum of the parts gives it within 1.5 %.
    let before = VRAM_FREE - f.arena - f.zones - f.acc;
    assert!(
        (before / FREE_BEFORE_COPIES_513 - 1.0).abs() < 0.015,
        "{before}"
    );
    // About 600-650 MiB above the reserve, as the board showed (1.4 R1: ~647).
    assert!((580.0..680.0).contains(&f.margin), "{}", f.margin);
    // The step is night 7's.
    assert!((f.step_ms - 273.295).abs() < 0.01);
}

#[test]
fn t494b_only_today_size_fits_at_6x4() {
    let mut fits = Vec::new();
    for (l, e) in CANDIDATES {
        let f = fit(arch(l, e));
        if f.margin > 0.0 {
            fits.push((l, e));
        }
    }
    // Every bigger shape misses at batch 6 x 4: 16 layers already lacks ~1 GiB.
    assert_eq!(fits, vec![(12, 768)]);
    let f16 = fit(arch(16, 768));
    assert!((-1_300.0..-800.0).contains(&f16.margin), "{}", f16.margin);
}

#[test]
fn t494c_other_splits_of_the_24_windows() {
    // 2 x 12 at #513 is the board's lot-2 arena (2 560 MiB, MEASURED 11 Dec) and copy (260 MiB): the model meets
    // the second measured point too.
    let two = fit_with(train::M513, 2, 12, false);
    assert!((two.arena - 2_560.0).abs() < 1.0, "{}", two.arena);
    assert!((two.copy - COPY2_513).abs() < 0.01, "{}", two.copy);
    // 3 x 8 at #513 has more room than 6 x 4 but is slower: 8 chains of 3 instead of 4 of 6.
    let a = fit_with(train::M513, 3, 8, false);
    assert!(a.margin > fit(train::M513).margin, "{}", a.margin);
    assert!((305.0..325.0).contains(&a.step_ms), "{}", a.step_ms);
    // 16 layers with m and v on the board: no split of the 24 windows fits (3 x 8 misses by ~150 MiB).
    for (b, n) in [(6, 4), (3, 8), (2, 12), (1, 24)] {
        assert!(
            fit_with(arch(16, 768), b, n, false).margin < 0.0,
            "{b} x {n}"
        );
    }
    // With m and v in RAM, 16 layers fits at 3 x 8 (~800 MiB) but pays m and v up and down every step
    // (2 x 8 B x 126 M at 12.2 GB/s ≈ 165 ms, not overlapped here): ~574 ms, ~2.1 x today's step.
    let r = fit_with(arch(16, 768), 3, 8, true);
    assert!((700.0..900.0).contains(&r.margin), "{}", r.margin);
    assert!((560.0..590.0).contains(&r.step_ms), "{}", r.step_ms);
    // 24 layers (#651's shape) fits in no split, with m and v anywhere.
    for (b, n) in [(6, 4), (3, 8), (2, 12), (1, 24)] {
        for mv in [false, true] {
            assert!(fit_with(arch(24, 768), b, n, mv).margin < 0.0);
        }
    }
}

/// The margin if the micro-batches used the chain zones one after the other instead of n − 1 copies (C-198 1.4
/// §4, "the second variant": new OS code, not written; same bits expected, DEDUS).
fn margin_shared(a: Arch, b: usize, n: usize) -> f64 {
    let f = fit_with(a, b, n, false);
    f.margin + (n as f64 - 1.0) * f.copy
}

#[test]
fn t494g_shared_chain_zones_open_bigger_shapes() {
    // At 6 x 4 the three copies are 1.4 GiB at 16 layers: without them 16 layers fits with ~300 MiB, at the
    // arithmetic's step (~354 ms, 1.30 x today's), no RAM traffic; 20 layers still does not.
    let m16 = margin_shared(arch(16, 768), 6, 4);
    assert!((250.0..350.0).contains(&m16), "{m16}");
    assert!(margin_shared(arch(20, 768), 6, 4) < 0.0);
    assert!(margin_shared(arch(12, 1024), 6, 4) < 0.0);
    let ratio = fit(arch(16, 768)).step_ms / fit(train::M513).step_ms;
    assert!((1.28..1.32).contains(&ratio), "{ratio}");
    // With the zones shared AND 3 x 8, 20 layers fits (~1.4 GiB) and even 24 layers (#651's shape, ~340 MiB, at the
    // edge of this model's accuracy): ~501 / ~594 ms per step.
    let m20 = margin_shared(arch(20, 768), 3, 8);
    assert!((1_300.0..1_450.0).contains(&m20), "{m20}");
    let m24 = margin_shared(arch(24, 768), 3, 8);
    assert!((250.0..450.0).contains(&m24), "{m24}");
    assert!((490.0..510.0).contains(&fit_with(arch(20, 768), 3, 8, false).step_ms));
    assert!((580.0..610.0).contains(&fit_with(arch(24, 768), 3, 8, false).step_ms));
    for (l, e) in CANDIDATES {
        for (b, n) in [(6, 4), (3, 8)] {
            println!(
                "zone pe rand: L {l} E {e} {b}x{n}: marja {:.0} MiB",
                margin_shared(arch(l, e), b, n)
            );
        }
    }
}

#[test]
fn t494d_where_the_memory_goes() {
    // At 16 layers the arena alone grows by ~1.3 GiB (4 more layers of activations and the 16 B per weight of
    // w, g, m, v); m and v (8 B per weight) are 0.9 GiB at 126 M: moving them to RAM (adam_ram, C-157, in the code
    // but not on the default chain) would still leave 16 layers short.
    let f12 = fit(train::M513);
    let f16 = fit(arch(16, 768));
    assert!(
        (1_200.0..1_500.0).contains(&(f16.arena - f12.arena)),
        "{}",
        f16.arena - f12.arena
    );
    let mv16 = 8.0 * params(&arch(16, 768)) / MIB;
    assert!((900.0..1_000.0).contains(&mv16), "{mv16}");
    assert!(f16.margin + mv16 < 0.0, "{}", f16.margin + mv16);
}

#[test]
fn t494e_step_and_tokens_per_hour() {
    for (l, e, lo, hi) in [
        (16, 768, 340.0, 365.0),
        (24, 768, 485.0, 515.0),
        (12, 1024, 430.0, 470.0),
    ] {
        let f = fit(arch(l, e));
        assert!((lo..hi).contains(&f.step_ms), "{l} {e} {}", f.step_ms);
    }
    // Tokens per hour at #513: 12 288 per step → ~162 M per hour.
    let per_h = TOKENS_PER_STEP * 3_600_000.0 / fit(train::M513).step_ms;
    assert!((160e6..163e6).contains(&per_h), "{per_h}");
}

#[test]
fn t494f_print_the_table() {
    println!(
        "L  E     param(M) lot  m,v    arena  zone  acc  copie  marja(MiB)  pas(ms)  simb/ora(M)"
    );
    for (l, e) in CANDIDATES {
        for (b, n) in [(6, 4), (3, 8), (2, 12), (1, 24)] {
            for mv in [false, true] {
                let f = fit_with(arch(l, e), b, n, mv);
                println!(
                    "{l:<2} {e:<5} {:>8.1} {b}x{n:<2} {:<5} {:>6.0} {:>5.0} {:>4.0} {:>6.0} {:>10.0} {:>8.0} {:>10.0}",
                    f.params_m,
                    if mv { "RAM" } else { "placa" },
                    f.arena,
                    f.zones,
                    f.acc,
                    f.copy,
                    f.margin,
                    f.step_ms,
                    TOKENS_PER_STEP * 3_600.0 / f.step_ms / 1e3
                );
            }
        }
    }
}
