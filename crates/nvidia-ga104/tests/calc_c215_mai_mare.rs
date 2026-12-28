//! T538 (CALCUL, host only; `docs/C-215_MAI_MARE.md`, predictions MC-1…MC-5 pushed before this test, `77c003c`).
//! C-215 (C), the "bigger model" study: what each shape takes on the board in both phases of a night, on the path the
//! OS gate calls (`model_mare::budget`, then minus R-8 + R-3 on the token phase as T536; the patch phase's arena is
//! the patch plan after R-3, as R45-1), set against the review's `IESIRE.txt` (e25-revizie-motor, session 57).
//! Then two parked savings counted on the same budgets: no `acc` (VITEZA nr. 5) and Adam's m, v on 16 bits (parked,
//! no program exists). Free VRAM: 7 474 MiB MEASURED (8 GB); 23 856 / 48 430 MiB DEDUS (24 / 48 GB, as the review).
//! Nothing here runs on (or simulates) any board.

use gpu_compute::train::Arch;
use nvidia_ga104::grad_accum::Accum;
use nvidia_ga104::model_mare as mm;
use nvidia_ga104::train_step::Plan;

const VA: u64 = nvidia_ga104::mmu::VA_BASE;
const ARENA: u64 = VA + (1 << 30);
/// R-3's guard window (made up, far above everything).
const GUARD: u64 = VA + (256 << 30);
const MIB: u64 = 1 << 20;
const KIB: u64 = 1 << 10;
const FREE_8: i64 = 7_474;
const FREE_24: i64 = 24_576 - 718 - 2;
const FREE_48: i64 = 49_152 - 718 - 4;
const RESERVE: i64 = 256;

fn arch(layers: usize, e: usize) -> Arch {
    Arch {
        vocab: 16_384,
        ctx: 512,
        n_emb: e,
        heads: e / 64,
        layers,
    }
}

fn token_plan(a: Arch, b: usize) -> Plan {
    let x: Vec<u32> = (0..b as u32 * 512).map(|i| (i * 7919) % 16_384).collect();
    Plan::new_tiles3(a, b, 512, &x, ARENA)
        .unwrap()
        .with_mm_tile()
        .with_colsum_split()
        .with_fused_back()
        .with_fused_gelu()
        .with_fused_gelu_fwd()
        .with_fused_res_fwd()
}

fn patch_plan(a: Arch, b: usize) -> Plan {
    let w: Vec<u32> = (0..b * 129 * 4)
        .map(|i| ((i * 7919) % 16_384) as u32)
        .collect();
    Plan::new_patches_resident_tiles3(a, b, 128, 4, &w, ARENA)
        .unwrap()
        .with_colsum_split()
        .with_fused_back()
        .with_fused_gelu()
        .with_fused_gelu_fwd()
        .with_fused_res_fwd()
}

/// R-8 + R-3 on the token plan, bytes.
fn token_saved(a: Arch, b: usize) -> u64 {
    let t = token_plan(a, b);
    t.bytes()
        - t.with_folded_p()
            .unwrap()
            .with_dead_zones_out(GUARD)
            .unwrap()
            .bytes()
}

/// (token phase, patch phase, acc, weights) as the OS gate counts them; only where `model_mare` accepts the shape.
fn gate(layers: usize, b: usize, n: usize) -> (u64, u64, u64, usize) {
    let a = mm::arch(layers);
    let mut bt = mm::budget(a, b, n, true).unwrap();
    let acc = bt.acc;
    let np = bt.n_params;
    let mut bp = bt;
    bt.arena -= token_saved(a, b);
    bp.arena = patch_plan(a, b).with_dead_zones_out(GUARD).unwrap().bytes();
    (bt.total(), bp.total(), acc, np)
}

/// The zones after the arena, `model_mare`'s formula (its MEASURED constants, r. 58-72), for shapes it refuses.
fn zones(a: &Arch, b: u64) -> u64 {
    let (l, e) = (a.layers as u128, a.n_emb as u128);
    let s = |kib: u64, num: u128, den: u128| ((kib as u128 * num) / den) as u64;
    let (lp, le) = (l * e * e, l * e);
    (s(163 * KIB, lp, 12 * 768 * 768)
        + s(28 * KIB, e, 768)
        + s(9_830, le, 12 * 768)
        + 3 * KIB
        + b * (16 * KIB + s(11_530, le, 12 * 768)))
        * KIB
}

/// Same two phases for any shape (no `check_shape`): the review's way, used only past what `model_mare` accepts.
fn free_form(a: Arch, b: usize, n: usize) -> (u64, u64, u64, usize) {
    let t = token_plan(a, b);
    let acc = Accum::new(&t, n).unwrap().extra_bytes();
    let z = zones(&a, b as u64);
    let tok = t.bytes() - token_saved(a, b) + acc + z;
    let pat = patch_plan(a, b).with_dead_zones_out(GUARD).unwrap().bytes() + acc + z;
    (tok, pat, acc, t.n_params)
}

fn margin(free: i64, bytes: u64) -> i64 {
    free - RESERVE - bytes.div_ceil(MIB) as i64
}

/// The review's `IESIRE.txt` (token MiB, patch MiB) for E 768, 12 … 24 layers.
const REVIEW: [(usize, usize, usize, u64, u64); 12] = [
    (12, 6, 4, 4_826, 2_804),
    (12, 3, 8, 3_450, 2_439),
    (12, 12, 2, 7_576, 3_534),
    (16, 6, 4, 6_185, 3_587),
    (16, 3, 8, 4_429, 3_130),
    (16, 12, 2, 9_696, 4_501),
    (20, 6, 4, 7_544, 4_370),
    (20, 3, 8, 5_407, 3_820),
    (20, 12, 2, 11_816, 5_468),
    (24, 6, 4, 8_903, 5_153),
    (24, 3, 8, 6_386, 4_511),
    (24, 12, 2, 13_936, 6_436),
];

#[test]
fn t538_mai_mare() {
    // MC-1: the OS gate's path against the review's numbers.
    let mut worst = 0i64;
    for &(l, b, n, rt, rp) in REVIEW.iter() {
        let (t, p, acc, np) = gate(l, b, n);
        let (t, p) = (t.div_ceil(MIB), p.div_ceil(MIB));
        let d = (t as i64 - rt as i64)
            .abs()
            .max((p as i64 - rp as i64).abs());
        worst = worst.max(d);
        println!(
            "T538 {l} x 768, {b} x {n}: {:.1} M; simboluri {t} MiB (revizia {rt}), bucati {p} MiB (revizia {rp}), acc {} MiB; 8 GB {:+} / {:+}",
            np as f64 / 1e6,
            acc >> 20,
            margin(FREE_8, t * MIB),
            margin(FREE_8, p * MIB)
        );
    }
    let mc1 = worst <= 5;
    println!("T538 MC-1 cea mai mare diferenta {worst} MiB -> {mc1}");

    // m and v are f32 in today's arena: the mv_ram plan is lighter by exactly 8 bytes per weight.
    let a16 = mm::arch(16);
    let x: Vec<u32> = (0..6u32 * 512).map(|i| (i * 7919) % 16_384).collect();
    let full = Plan::new_tiles3(a16, 6, 512, &x, ARENA).unwrap();
    let mv = Plan::new_tiles3_mv_ram(a16, 6, 512, &x, ARENA).unwrap();
    let mv_f32 = (full.bytes() - mv.bytes()).abs_diff(full.n_params as u64 * 8) < MIB;
    println!(
        "T538 m, v in arena: {} MiB = {} B pe greutate -> f32: {mv_f32}",
        (full.bytes() - mv.bytes()) >> 20,
        (full.bytes() - mv.bytes()) as f64 / full.n_params as f64
    );

    // The two parked savings: no acc (4 B / weight, exact) and m, v on 16 bits (4 B / weight, CALCUL of the layout).
    let with = |l: usize, b: usize, n: usize, no_acc: bool, bf16: bool| {
        let (t, p, acc, np) = if l <= mm::MAX_LAYERS {
            gate(l, b, n)
        } else {
            free_form(arch(l, 768), b, n)
        };
        let cut = if no_acc { acc } else { 0 } + if bf16 { np as u64 * 4 } else { 0 };
        (margin(FREE_8, t - cut), margin(FREE_8, p - cut))
    };
    for (l, b, n) in [(20, 6, 4), (24, 6, 4), (24, 3, 8), (28, 3, 8), (32, 3, 8)] {
        let r = [
            with(l, b, n, false, false),
            with(l, b, n, true, false),
            with(l, b, n, false, true),
            with(l, b, n, true, true),
        ];
        println!(
            "T538 8 GB {l} x 768, {b} x {n}: azi {:+}/{:+} | fara acc {:+}/{:+} | Adam 16 biti {:+}/{:+} | ambele {:+}/{:+}",
            r[0].0, r[0].1, r[1].0, r[1].1, r[2].0, r[2].1, r[3].0, r[3].1
        );
    }
    let fits = |m: (i64, i64)| m.0 >= 0 && m.1 >= 0;
    let mc2 = fits(with(20, 6, 4, false, true));
    let mc3 = fits(with(24, 6, 4, true, true));
    let mc4 = fits(with(28, 3, 8, true, true)) && fits(with(32, 3, 8, true, true));

    // MC-5 and the ceilings: the largest layer count that fits both phases, without new savings.
    let ceiling = |e: usize, b: usize, n: usize, free: i64, from: usize| {
        let mut best = 0;
        for l in from..=96 {
            let (t, p, _, np) = free_form(arch(l, e), b, n);
            if margin(free, t) < 0 || margin(free, p) < 0 {
                break;
            }
            best = l;
            let _ = np;
        }
        best
    };
    let c24_1024 = ceiling(1024, 6, 4, FREE_24, 24);
    let mc5 = (42..=44).contains(&c24_1024);
    for (e, b, n, free, name) in [
        (768, 6, 4, FREE_24, "24 GB"),
        (1024, 6, 4, FREE_24, "24 GB"),
        (1024, 6, 4, FREE_48, "48 GB"),
        (1536, 6, 4, FREE_48, "48 GB"),
        (1536, 3, 8, FREE_48, "48 GB"),
    ] {
        let c = if e == 1024 && free == FREE_24 {
            c24_1024
        } else {
            ceiling(e, b, n, free, 8)
        };
        let (t, p, _, np) = free_form(arch(c.max(1), e), b, n);
        println!(
            "T538 plafon {name} E {e}, {b} x {n}: {c} straturi = {:.0} M greutati (simboluri {} MiB, bucati {} MiB, marja {:+} / {:+})",
            np as f64 / 1e6,
            t.div_ceil(MIB),
            p.div_ceil(MIB),
            margin(free, t),
            margin(free, p)
        );
    }
    println!(
        "T538 MC-1 {mc1} | MC-2 {mc2} | MC-3 {mc3} | MC-4 {mc4} | MC-5 {mc5} (plafon {c24_1024}) | m,v f32 {mv_f32}"
    );
    assert!(mv_f32);
}
