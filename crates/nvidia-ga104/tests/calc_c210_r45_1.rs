//! T536 (CALCUL, host only; `docs/C-210_R45-1_VERIFICARE.md`, session 531): the OS took the patch-phase gate as
//! R45-1 (`cyber-universe` `bdca408`, `gpu_i14.rs` ~16305): on a patch-phase run on the board the gate's arena is the
//! patch plan's bytes after R-3 (`b.arena = probe0.bytes()`), `acc` and the zones stay `model_mare::budget`'s, and
//! `model_mare::preflight` judges. The token run after the change of phase passes the P6-632 gate at its own start
//! (budget minus R-3 / R-8 of the token plan). This test runs the OS formula itself through the library, so the OS
//! row can be read against it, and finds how far the MEASURED free memory may fall before the token phase stops being
//! INCAPE. Free VRAM: A3's MEASURED 7 474 MiB. Nothing here runs on (or simulates) the RTX 3070 Ti.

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

fn margin(f: Fit) -> i64 {
    match f {
        Fit::Fits { margin_mib } | Fit::AtLimit { margin_mib } => margin_mib,
        Fit::NoFit { missing_mib } => -missing_mib,
    }
}

#[test]
fn t536_r45_1_as_the_os_writes_it() {
    // The patch phase, as `bdca408` writes it.
    let mut bp = mm::budget(mm::arch(LAYERS), BATCH, N, true).unwrap();
    let p_r3 = patch_plan().with_dead_zones_out(GUARD).unwrap();
    let before = bp.arena;
    bp.arena = p_r3.bytes();
    let pat = mm::preflight(&bp, FREE);
    println!(
        "T536 R45-1 bucati: arena {} MiB (in locul {} MiB) + acc {} + zone {} = {} MiB -> {} {:+} MiB",
        bp.arena >> 20,
        before >> 20,
        bp.acc >> 20,
        bp.zones >> 20,
        bp.total() >> 20,
        pat.word(),
        margin(pat)
    );
    // The `acc` the budget counts is the patch plan's own (the gradients do not depend on T).
    let acc_patch = Accum::new(&patch_plan(), N).unwrap().extra_bytes();
    let acc_same = acc_patch.abs_diff(bp.acc) < MIB;
    // The OS printed 3 585 MiB, marja 3 632 (P6-644 plan, model T45 of the review).
    let r1 = matches!(pat, Fit::Fits { .. })
        && (3_580..=3_590).contains(&(bp.total() >> 20))
        && (3_627..=3_637).contains(&margin(pat))
        && mm::may_start(pat, false);

    // The token phase after the change, the P6-632 gate at its own start.
    let mut bt = mm::budget(mm::arch(LAYERS), BATCH, N, true).unwrap();
    let both = token_plan().bytes()
        - token_plan()
            .with_folded_p()
            .unwrap()
            .with_dead_zones_out(GUARD)
            .unwrap()
            .bytes();
    bt.arena = bt.arena.saturating_sub(both);
    let tok = mm::preflight(&bt, FREE);
    println!(
        "T536 simboluri la trecere (P6-632): {} MiB -> {} {:+} MiB",
        bt.total() >> 20,
        tok.word(),
        margin(tok)
    );
    let r2 = matches!(tok, Fit::Fits { .. }) && (1_000..=1_070).contains(&margin(tok));

    // The lowest MEASURED free at which the token phase is still INCAPE (a long row starts only then).
    let mut lo = FREE;
    while matches!(mm::preflight(&bt, lo - 1), Fit::Fits { .. }) {
        lo -= 1;
    }
    let mut lo_patch = FREE;
    while matches!(mm::preflight(&bp, lo_patch - 1), Fit::Fits { .. }) {
        lo_patch -= 1;
    }
    println!(
        "T536 liberul minim INCAPE: simboluri {} MiB ({} sub A3), bucati {} MiB; acc acelasi: {}",
        lo,
        FREE - lo,
        lo_patch,
        acc_same
    );
    let r3 = lo < FREE && lo_patch < lo;

    // worst_fit (P-A) gives the token phase's verdict for this shape: R45-1 and P-A agree here.
    let w = mm::worst_fit(tok, pat);
    let r4 = w == tok && mm::may_start(w, false) == mm::may_start(pat, false);
    println!("T536 R1 {r1} | R2 {r2} | R3 {r3} | R4 {r4} | acc {acc_same}");
    assert!(r1 && r2 && r3 && r4 && acc_same);
}
