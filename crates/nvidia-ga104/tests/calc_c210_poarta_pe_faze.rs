//! T535 (CALCUL, host only; `docs/C-210_A3_VERDICT.md` §4, predictions PF-C1…PF-C3 pushed before this test, `45b439b`;
//! session 530): the centre's question after A3 — the OS gate on a patch-phase run counts `model_mare::budget` (the token
//! arena, P whole) minus the savings of the PATCH plan. P-A judges each phase with its own plan: (C1) the token phase that
//! follows, minus R-3 / R-8 of the token plan; (C2) the patch phase, its real arena after R-3 + `acc` + the zones;
//! (C3) today's formula and `model_mare::worst_fit`. Free VRAM: A3's MEASURED 7 474 MiB. Nothing here runs on (or
//! simulates) the RTX 3070 Ti.

use nvidia_ga104::grad_accum::Accum;
use nvidia_ga104::model_mare::{self as mm, Fit};
use nvidia_ga104::train_step::Plan;

const VA: u64 = nvidia_ga104::mmu::VA_BASE;
const ARENA: u64 = VA + (1 << 30);
/// R-3's guard window (made up, far above everything).
const GUARD: u64 = VA + (64 << 30);
const MIB: u64 = 1 << 20;
/// MEASURED (A3, `cand-857h`): free VRAM before the arena.
const FREE: u64 = 7_474;
const LAYERS: usize = 16;
const BATCH: usize = 6;
const N: usize = 4;

fn token_plan() -> Plan {
    let inputs: Vec<u32> = (0..BATCH as u32 * 512)
        .map(|i| (i * 7919) % 16_384)
        .collect();
    Plan::new_tiles3(mm::arch(LAYERS), BATCH, 512, &inputs, ARENA)
        .unwrap()
        .with_mm_tile()
        .with_colsum_split()
        .with_fused_back()
        .with_fused_gelu()
        .with_fused_gelu_fwd()
        .with_fused_res_fwd()
}

fn patch_plan() -> Plan {
    let w: Vec<u32> = (0..BATCH * 129 * 4)
        .map(|i| ((i * 7919) % 16_384) as u32)
        .collect();
    Plan::new_patches_resident_tiles3(mm::arch(LAYERS), BATCH, 128, 4, &w, ARENA)
        .unwrap()
        .with_colsum_split()
        .with_fused_back()
        .with_fused_gelu()
        .with_fused_gelu_fwd()
        .with_fused_res_fwd()
}

/// The verdict of `bytes` against FREE with the library's thresholds.
fn fit_of(bytes: u64) -> Fit {
    let m = FREE as i64 - mm::RESERVE_MIB as i64 - bytes.div_ceil(MIB) as i64;
    if m < 0 {
        Fit::NoFit { missing_mib: -m }
    } else if (m as u64) < mm::AT_LIMIT_MIB {
        Fit::AtLimit { margin_mib: m }
    } else {
        Fit::Fits { margin_mib: m }
    }
}

fn margin(f: Fit) -> i64 {
    match f {
        Fit::Fits { margin_mib } | Fit::AtLimit { margin_mib } => margin_mib,
        Fit::NoFit { missing_mib } => -missing_mib,
    }
}

#[test]
fn t535_gate_per_phase() {
    let b = mm::budget(mm::arch(LAYERS), BATCH, N, true).unwrap();

    // Today's OS formula (A3): budget minus R-3 of the patch plan (R-8 = 0 there).
    let p = patch_plan();
    let p_r3 = p.clone().with_dead_zones_out(GUARD).unwrap();
    let r3_patch = p.bytes() - p_r3.bytes();
    let today = fit_of(b.total() - r3_patch);
    println!(
        "T535 azi: budget {} MiB - R-3 bucati {} MiB -> {} {:+} MiB; proba {}, rand lung {}",
        b.total() / MIB,
        r3_patch / MIB,
        today.word(),
        margin(today),
        mm::may_start(today, true),
        mm::may_start(today, false)
    );

    // C1: the token phase that follows, with its own plan's savings.
    let t = token_plan();
    let r3_tok = t.bytes() - token_plan().with_dead_zones_out(GUARD).unwrap().bytes();
    let r8_tok = t.bytes() - token_plan().with_folded_p().unwrap().bytes();
    let both = t.bytes()
        - token_plan()
            .with_folded_p()
            .unwrap()
            .with_dead_zones_out(GUARD)
            .unwrap()
            .bytes();
    let tok = fit_of(b.total() - both);
    println!(
        "T535 C1 faza pe simboluri: budget {} MiB - R-3 {:.1} - R-8 {:.1} (impreuna {:.1}) MiB -> {} {:+} MiB",
        b.total() / MIB,
        r3_tok as f64 / MIB as f64,
        r8_tok as f64 / MIB as f64,
        both as f64 / MIB as f64,
        tok.word(),
        margin(tok)
    );
    let c1 = matches!(tok, Fit::Fits { .. }) && (1_000..=1_070).contains(&margin(tok));

    // C2: the patch phase with its real arena (after R-3) + acc + the budget's zones.
    let acc = Accum::new(&p, N).unwrap().extra_bytes();
    let hold = p_r3.bytes() + acc + b.zones;
    let pat = fit_of(hold);
    println!(
        "T535 C2 faza pe bucati: arena {} + acc {} + zone {} = {} MiB -> {} {:+} MiB (A3 MASURAT: 7.474 - 4.020 = 3.454 MiB tinuti)",
        p_r3.bytes() / MIB,
        acc / MIB,
        b.zones / MIB,
        hold / MIB,
        pat.word(),
        margin(pat)
    );
    let c2 = matches!(pat, Fit::Fits { .. }) && margin(pat) >= 3_000;

    // C3: today reproduces A3's +360 LA LIMITA, and the worse of the two phases fits.
    let w = mm::worst_fit(tok, pat);
    let c3 = matches!(today, Fit::AtLimit { margin_mib } if (355..=365).contains(&margin_mib))
        && w == tok
        && matches!(w, Fit::Fits { .. });
    println!(
        "T535 C3 worst_fit = {} {:+} MiB -> rand lung {}",
        w.word(),
        margin(w),
        mm::may_start(w, false)
    );
    println!("T535 PF-C1 {c1} | PF-C2 {c2} | PF-C3 {c3}");

    // worst_fit itself (exact).
    let (f, l, n) = (
        Fit::Fits { margin_mib: 600 },
        Fit::AtLimit { margin_mib: 10 },
        Fit::NoFit { missing_mib: 5 },
    );
    assert_eq!(mm::worst_fit(f, l), l);
    assert_eq!(mm::worst_fit(l, n), n);
    assert_eq!(mm::worst_fit(n, f), n);
    assert_eq!(
        mm::worst_fit(Fit::NoFit { missing_mib: 9 }, n),
        Fit::NoFit { missing_mib: 9 }
    );
    assert_eq!(
        mm::worst_fit(Fit::Fits { margin_mib: 513 }, f),
        Fit::Fits { margin_mib: 513 }
    );
    // The method holds; a NU is written in the doc, not hidden.
    assert!(r3_tok > r3_patch && r8_tok > 0);
    assert!(
        !mm::may_start(today, false),
        "azi: randul lung refuzat la LA LIMITA"
    );
}
