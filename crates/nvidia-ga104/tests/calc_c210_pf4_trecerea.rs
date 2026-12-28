//! T537 (CALCUL, host only; `docs/C-210_PF4_PROBA_TRECERII.md`, session 535): the numbers behind the prediction for the
//! probe of the change of phase (patches -> tokens) at 16 x 768, lot 6 x 4 (C-210 / C-205, centre note 28 Dec 14:58).
//! It checks, through the library, the arenas the OS prints since P6-656 (T51-1: patches `arena 2713 MiB`, at the change
//! `arena 5986 MiB`, both before R-3 / R-8), the token phase's gate (P6-632: budget minus R-3 / R-8) and its free memory
//! after the arena, at the free VRAM MEASURED at A3 / A4 (7 474 MiB), and the step at which a moved end of the patch
//! phase falls (A4's MEASURED clock: 3 018,1 s after 26 000 steps). Nothing here runs on (or simulates) the RTX 3070 Ti.

use nvidia_ga104::model_mare::{self as mm, Fit};
use nvidia_ga104::train_step::Plan;

const VA: u64 = nvidia_ga104::mmu::VA_BASE;
const ARENA: u64 = VA + (1 << 30);
/// R-3's guard window (made up, far above everything).
const GUARD: u64 = VA + (64 << 30);
/// MEASURED (A3 / A4, `cand-857h` / `cand-857j`): free VRAM before the arena.
const FREE: u64 = 7_474;
/// MEASURED (I16, `cand-857e`): free after the arena on the token plan at 16 x 768 with R-3 / R-8.
const I16_FREE_AFTER: u64 = 1_280;
/// The gate's reserve (`model_mare`).
const RESERVE: u64 = 256;
const LAYERS: usize = 16;
const BATCH: usize = 6;
const N: usize = 4;
/// MEASURED (A4): the recipe's clock after 26 000 patch steps (checkpoint writes left out of the clock).
const A4_CLOCK_S: f64 = 3_018.1;
const A4_STEPS: f64 = 26_000.0;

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

/// The last patch step when the patch phase ends at `s` seconds of the recipe's clock (a step starts while now < s).
fn last_patch_step(s: f64) -> u64 {
    (s / (A4_CLOCK_S / A4_STEPS)).ceil() as u64
}

#[test]
fn t537_pf4_numbers() {
    // T51-1's arenas, before R-3 / R-8 (the OS rows `lot 6 x 128 ... arena 2713` and `lot 6 x 512 ... arena 5986`).
    let pa = patch_plan().bytes() >> 20;
    let ta = token_plan().bytes() >> 20;
    let b = mm::budget(mm::arch(LAYERS), BATCH, N, true).unwrap();
    println!(
        "T537 arene inainte de R-3 / R-8: bucati {} MiB, simboluri {} MiB (budget {} MiB)",
        pa,
        ta,
        b.arena >> 20
    );
    let r1 = pa.abs_diff(2_713) <= 1 && ta.abs_diff(5_986) <= 1;

    // The token phase's gate at its own start (P6-632), as T536.
    let mut bt = mm::budget(mm::arch(LAYERS), BATCH, N, true).unwrap();
    let cut = token_plan()
        .with_folded_p()
        .unwrap()
        .with_dead_zones_out(GUARD)
        .unwrap();
    let both = token_plan().bytes() - cut.bytes();
    bt.arena = bt.arena.saturating_sub(both);
    let tok = mm::preflight(&bt, FREE);
    let need = bt.total() >> 20;
    println!(
        "T537 simboluri la trecere: {} MiB (arena {} + acc {} + zone {}), R-3 + R-8 = {} MiB -> {} {:+} MiB; prag liber {} MiB",
        need,
        bt.arena >> 20,
        bt.acc >> 20,
        bt.zones >> 20,
        both >> 20,
        tok.word(),
        margin(tok),
        need + RESERVE
    );
    let r2 = matches!(tok, Fit::Fits { .. })
        && (1_030..=1_040).contains(&margin(tok))
        && (6_434..=6_444).contains(&(need + RESERVE));

    // Free after the arena on tokens: the library's sum against I16's MEASURED 1 280 MiB (same plan, same free).
    let after = FREE - (cut.bytes() >> 20) - (bt.acc >> 20) - (bt.zones >> 20);
    println!(
        "T537 liber dupa arena pe simboluri: socotit {} MiB, I16 MASURAT {} MiB",
        after, I16_FREE_AFTER
    );
    let r3 = after.abs_diff(I16_FREE_AFTER) <= 30;

    // Where a moved end of the patch phase falls (A4's clock per step: 0,11608 s).
    let k600 = last_patch_step(600.0);
    let k7296 = last_patch_step(7_296.0);
    println!(
        "T537 capatul fazei pe bucati: la 600 s ~ pasul {}, la 7.296 s ~ pasul {}",
        k600, k7296
    );
    let r4 = (5_100..=5_250).contains(&k600) && (62_000..=63_500).contains(&k7296);

    println!("T537 R1 {r1} | R2 {r2} | R3 {r3} | R4 {r4}");
    assert!(r1 && r2 && r3 && r4);
}
