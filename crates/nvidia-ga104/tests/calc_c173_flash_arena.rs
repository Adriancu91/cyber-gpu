//! T448 (CALCUL) — C-173 F step F-d, part 2a (`docs/C-173_ATENTIA_PROPRIE_PLAN.md` §18, predictions A-1…A-5 pushed
//! before the code, `0864d76`): the arena of [`Plan::with_flash`] on [`Plan::bytes`], M513, T = 512 — every layer keeps
//! the row log-sum-exp instead of P, one D buffer after dS, dS kept whole (f32-sized, D1's half rows). The free VRAM,
//! the zones after the arena and the reserve are os-620's MEASURED numbers (as T440b); every conclusion is DEDUS.
//! Nothing here runs on (or simulates) the board.

use gpu_compute::train::{self, AdamW, Recipe};
use nvidia_ga104::train_step::Plan;

const HEAP: u64 = nvidia_ga104::mmu::VA_BASE + 0x100_0000;
const MIB: f64 = 1_048_576.0;
const T: usize = 512;
const H: usize = 12;
const LAYERS: usize = 12;
/// os-620 (MEASURED): VRAM free before the arena; the OS's reserve; the zones after the arena (T439 / T440).
const VRAM_FREE: f64 = 7_474.0;
const RESERVE: f64 = 256.0;
const ZONES_FIXED: f64 = 162.0 + 1.0 + 28.0 + 9.6 + 3.0;
const ZONES_PER_SEQ: f64 = 3.0 + 16.0 + 3.17 + 2.65 + 2.44;

fn inputs(b: usize) -> Vec<u32> {
    (0..b * T).map(|i| ((i * 7_919) % 16_384) as u32).collect()
}

fn today(b: usize) -> Plan {
    Plan::new_tiles3(train::M513, b, T, &inputs(b), HEAP).unwrap()
}

fn flash(b: usize) -> Plan {
    today(b).with_flash().unwrap()
}

fn mib(p: &Plan) -> f64 {
    p.bytes() as f64 / MIB
}

fn need(arena: f64, b: usize) -> f64 {
    arena + ZONES_FIXED + ZONES_PER_SEQ * b as f64 + RESERVE
}

#[test]
fn t448a_per_sequence_and_lot_6() {
    // A-1: per sequence 532.05 → 388.3 … 388.4 MiB
    let per_today = (mib(&today(12)) - mib(&today(6))) / 6.0;
    let per_flash = (mib(&flash(12)) - mib(&flash(6))) / 6.0;
    assert!((531.5..532.5).contains(&per_today), "{per_today}");
    assert!((388.2..388.5).contains(&per_flash), "{per_flash}");
    // exactly: P out (12 layers × H·T²·4), lse in (12 × H·T·4), D in (H·T·4), per sequence
    let exact = (LAYERS * H * T * T * 4) as f64 - (LAYERS * H * T * 4 + H * T * 4) as f64;
    assert!(((per_today - per_flash) - exact / MIB).abs() < 0.01);
    // A-2 (prediction: lot 6 arena ~3 824 MiB, −864.6 … −865): the measured freeing is what is printed below
    let (a6, f6) = (mib(&today(6)), mib(&flash(6)));
    let freed = a6 - f6;
    assert!((862.0..862.5).contains(&freed), "{a6} -> {f6}: {freed}");
    assert!((3_826.0..3_827.0).contains(&f6), "{f6}");
}

#[test]
fn t448b_the_biggest_batch() {
    // A-3: lot 12 fits with ~520–535 MiB, lot 13 with ~100–125 MiB, lot 14 does not
    let spare = |b: usize| VRAM_FREE - need(mib(&flash(b)), b);
    let (s12, s13, s14) = (spare(12), spare(13), spare(14));
    assert!((520.0..535.0).contains(&s12), "{s12}");
    assert!((100.0..125.0).contains(&s13), "{s13}");
    assert!(s14 < 0.0, "{s14}");
    // today lot 12 does not fit at all (why the bigger batch needs F)
    assert!(VRAM_FREE - need(mib(&today(12)), 12) < 0.0);
}

#[test]
fn t448c_today_untouched_and_the_layout() {
    // A-4: a plan without with_flash: no D, not flash, P as big as before; the flash plan: the same addresses up to the
    // first P, lse where P was, D right after dS
    for b in [2usize, 6, 9] {
        let p = today(b);
        assert!(!p.flash() && p.dsum == 0 && p.lse_bytes() == 0);
        let f = flash(b);
        assert!(f.flash());
        assert_eq!(
            (f.w, f.g, f.m, f.v, f.tok, f.tgt, f.xs[0]),
            (p.w, p.g, p.m, p.v, p.tok, p.tgt, p.xs[0])
        );
        let (l0, k0) = (&p.layers[0], &f.layers[0]);
        assert_eq!((k0.ln1, k0.h1, k0.qkv, k0.p), (l0.ln1, l0.h1, l0.qkv, l0.p));
        assert_eq!(f.lse_bytes(), (4 * b * H * T) as u64);
        // layer 0's att follows its lse (256-aligned, then the allocator's 256-byte gap), not a P
        assert_eq!(k0.att, k0.p + f.lse_bytes().next_multiple_of(256) + 256);
        assert!(f.dsum > f.ds && f.dsum - f.ds >= (4 * b * H * T * T) as u64);
        assert!(f.layers.windows(2).all(|w| w[0].p != w[1].p));
        // with_flash twice = once
        assert_eq!(f.clone().with_flash().unwrap(), f);
    }
    // the plan's other forms keep theirs: resident, recompute, two batch slots
    let r = today(6).resident().unwrap().with_batch_slots().unwrap();
    let rf = r.clone().with_flash().unwrap();
    assert!(rf.is_resident() && rf.flash() && rf.bytes() < r.bytes());
    let rc = today(6).with_recompute().unwrap().with_flash().unwrap();
    assert!(rc.recomputes() && rc.flash());
}

#[test]
fn t448d_no_list_yet_and_the_rule() {
    // A-5: the flash plan refuses the step list (today's attention would write P into a log-sum-exp buffer)
    let f = flash(2);
    let params: Vec<Vec<f32>> = train::M513
        .tensors()
        .iter()
        .map(|t| vec![0.01; t.elements()])
        .collect();
    let opt = AdamW::recipe_513(&params);
    assert!(today(2).step(Recipe::AdamW513, &opt, 1).is_ok());
    assert!(f.step(Recipe::AdamW513, &opt, 1).is_err());
    // the F7 programs' rule: T a multiple of 64
    let p = Plan::new_tiles3(train::M513, 2, 500, &inputs(2)[..1000], HEAP).unwrap();
    assert!(p.with_flash().is_err());
}
