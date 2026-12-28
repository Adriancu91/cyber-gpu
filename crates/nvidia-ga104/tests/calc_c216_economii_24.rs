//! T539 (CALCUL, host only; `docs/C-216_E_ECONOMII_24.md`, predictions VA-1…VA-3, PG-1…PG-6, CL-1 pushed before this
//! test, `607d8b3`). C-216 (E) a + c + d: the plan without `acc` (VITEZA nr. 5, variant A) at 16 / 20 / 24 × 768 on
//! both phases; the OS gate's margins (as T538) for 20 / 24 × 768 at 3 × 8 and, with no `acc` + R-4 (`act`, `h1`,
//! `h2` recomputed; not written yet: counted on the zones' sizes), at 6 × 4; what the chain needs at batch 3 × 8.
//! VA-4 (n = 8 in SIMULARE) is `t539_nog_n8_same_bits` in `sim_c168_p3_treapta_pe_lansare.rs`.
//! Nothing here runs on (or simulates) any board.

use gpu_compute::train::{AdamW, Recipe};
use nvidia_ga104::grad_accum::{self as ga, NoG, NoGRole};
use nvidia_ga104::model_mare as mm;
use nvidia_ga104::q8_train as qt;
use nvidia_ga104::train_step::{self as ts, LOSS_SCALE_513, Plan};

const VA: u64 = nvidia_ga104::mmu::VA_BASE;
const ARENA: u64 = VA + (1 << 30);
const GUARD: u64 = VA + (256 << 30);
const MIB: u64 = 1 << 20;
const FREE_8: i64 = 7_474;
const RESERVE: i64 = 256;
const TAB: u64 = 16_384 * 768 * 4;

fn token_plan(layers: usize, b: usize) -> Plan {
    let x: Vec<u32> = (0..b as u32 * 512).map(|i| (i * 7919) % 16_384).collect();
    Plan::new_tiles3(mm::arch(layers), b, 512, &x, ARENA)
        .unwrap()
        .with_mm_tile()
        .with_colsum_split()
        .with_fused_back()
        .with_fused_gelu()
        .with_fused_gelu_fwd()
        .with_fused_res_fwd()
}

fn patch_plan(layers: usize, b: usize) -> Plan {
    let w: Vec<u32> = (0..b * 129 * 4)
        .map(|i| ((i * 7919) % 16_384) as u32)
        .collect();
    Plan::new_patches_resident_tiles3(mm::arch(layers), b, 128, 4, &w, ARENA)
        .unwrap()
        .with_colsum_split()
        .with_fused_back()
        .with_fused_gelu()
        .with_fused_gelu_fwd()
        .with_fused_res_fwd()
}

fn opt() -> AdamW {
    AdamW::new(&[], 1e-3, 0.9, 0.999, 1e-8, 0.1)
}

/// The OS gate as T538: (token phase, patch phase, acc) bytes.
fn gate(layers: usize, b: usize, n: usize) -> (u64, u64, u64) {
    let a = mm::arch(layers);
    let mut bt = mm::budget(a, b, n, true).unwrap();
    let acc = bt.acc;
    let mut bp = bt;
    let t = token_plan(layers, b);
    let saved = t.bytes()
        - t.with_folded_p()
            .unwrap()
            .with_dead_zones_out(GUARD)
            .unwrap()
            .bytes();
    bt.arena -= saved;
    bp.arena = patch_plan(layers, b)
        .with_dead_zones_out(GUARD)
        .unwrap()
        .bytes();
    (bt.total(), bp.total(), acc)
}

fn margin(bytes: u64) -> i64 {
    FREE_8 - RESERVE - bytes.div_ceil(MIB) as i64
}

/// R-4's zones per layer (`act` + `h1` + `h2`), bytes, from the shapes; checked distinct per layer on the plan.
fn r4_bytes(layers: usize, b: usize) -> u64 {
    let p = token_plan(layers, b);
    let mut seen = std::collections::BTreeSet::new();
    for l in &p.layers {
        assert!(seen.insert(l.act) && seen.insert(l.h1) && seen.insert(l.h2));
    }
    let rows = (b * 512) as u64;
    layers as u64 * (rows * 3072 * 4 + 2 * rows * 768 * 4)
}

fn word(m: i64) -> &'static str {
    if m < 0 {
        "NU INCAPE"
    } else if m < 512 {
        "LA LIMITA"
    } else {
        "INCAPE"
    }
}

#[test]
fn t539_economii_24() {
    let o = opt();
    let mut va1 = true;
    let mut va2 = true;
    let mut va3 = true;
    let mut cl1 = true;
    for layers in [16usize, 20, 24] {
        for (b, n) in [(6usize, 4usize), (3, 8)] {
            // VA-1 / VA-2: the token phase
            let p = token_plan(layers, b);
            let l = p
                .step_mixed_accum(Recipe::AdamW513, &o, 1, LOSS_SCALE_513, n)
                .unwrap();
            let cut = ga::opt_start(&l).unwrap();
            let map = ga::no_g_map(&l[..cut], p.g, p.n_params).unwrap();
            let c = |r| map.count(r);
            let signs = map.add_mask().iter().filter(|x| **x).count();
            let ok1 = c(NoGRole::Dw) == 4 * layers
                && c(NoGRole::ColSum) == 8 * layers + 2
                && c(NoGRole::HeadDw) == 1
                && c(NoGRole::EmbPos) == 1
                && c(NoGRole::EmbTok) == 1
                && map.covered == 4 * p.n_params as u64
                && signs == 12 * layers + 2;
            let ng = NoG::new(&p, n, &map).unwrap();
            let saved = ng.saved_vs_accum(&p);
            let ok2 = saved == 4 * p.n_params as u64 - TAB && ng.extra_bytes() == TAB;
            println!(
                "T539 VA {layers} x 768, {b} x {n}: {:.1} M; dW {} sume {} cap {} poz {} simb {}; acoperit {} / {} B; semne {signs}; castig {saved} B = {:.1} MiB -> VA-1 {ok1} VA-2 {ok2}",
                p.n_params as f64 / 1e6,
                c(NoGRole::Dw),
                c(NoGRole::ColSum),
                c(NoGRole::HeadDw),
                c(NoGRole::EmbPos),
                c(NoGRole::EmbTok),
                map.covered,
                4 * p.n_params as u64,
                saved as f64 / MIB as f64
            );
            va1 &= ok1;
            va2 &= ok2;

            // VA-3: the patch phase
            let pp = patch_plan(layers, b);
            let lp = pp
                .step_mixed_accum(Recipe::AdamW513, &o, 1, LOSS_SCALE_513, n)
                .unwrap();
            let cutp = ga::opt_start(&lp).unwrap();
            let r = ga::no_g_map(&lp[..cutp], pp.g, pp.n_params);
            let ok3 = matches!(&r, Err(e) if format!("{e:?}").contains("atinge g si nu are rol"));
            println!(
                "T539 VA-3 {layers} x 768, {b} x {n} bucati: {r:?} -> {ok3}",
                r = r.as_ref().map(|m| m.covered)
            );
            va3 &= ok3;

            // CL-1: the chain at 3 × 8
            if b == 3 {
                let os = ts::attn_tc_list(l.clone())
                    .and_then(ts::attn0_tc_list)
                    .and_then(ts::attn_fwd_tc_list);
                let q8 = os.as_ref().ok().map(|os| {
                    let bytes = 4 * p.n_params as u64;
                    let base = (p.base + p.bytes()).div_ceil(MIB) * MIB;
                    qt::plan(os, (p.w, bytes), (p.g, bytes), base)
                });
                let ok = os.is_ok()
                    && matches!(q8, Some(Ok(_)))
                    && mm::budget(mm::arch(layers), 3, 8, true).is_ok();
                println!(
                    "T539 CL-1 {layers} x 768, 3 x 8: lista OS {} ({} lansari), q8 {}, poarta (3, 8) primita -> {ok}",
                    os.is_ok(),
                    os.as_ref().map(|v| v.len()).unwrap_or(0),
                    matches!(q8, Some(Ok(_)))
                );
                cl1 &= ok;
            }
        }
    }

    // PG: the gate (T538's path), with the savings
    let row = |layers: usize, b: usize, n: usize, no_acc: bool, r4: bool| {
        let (t, p, acc) = gate(layers, b, n);
        let cut = if no_acc { acc - TAB } else { 0 } + if r4 { r4_bytes(layers, b) } else { 0 };
        (margin(t - cut), margin(p))
    };
    let mut res = Vec::new();
    for (layers, b, n) in [
        (16, 6, 4),
        (16, 3, 8),
        (20, 3, 8),
        (24, 3, 8),
        (20, 6, 4),
        (24, 6, 4),
    ] {
        let r = [
            row(layers, b, n, false, false),
            row(layers, b, n, true, false),
            row(layers, b, n, true, true),
        ];
        println!(
            "T539 poarta {layers} x 768, {b} x {n}: azi {:+} {} / bucati {:+} | fara acc {:+} {} | fara acc + R-4 {:+} {} (R-4 {} MiB)",
            r[0].0,
            word(r[0].0),
            r[0].1,
            r[1].0,
            word(r[1].0),
            r[2].0,
            word(r[2].0),
            r4_bytes(layers, b) >> 20
        );
        res.push(((layers, b), r));
    }
    let get = |l: usize, b: usize| res.iter().find(|x| x.0 == (l, b)).unwrap().1;
    let near = |x: i64, want: i64, tol: i64| (x - want).abs() <= tol;
    let pg1 = near(get(20, 3)[0].0, 1_811, 5) && near(get(20, 3)[0].1, 3_398, 5);
    let pg2 =
        near(get(24, 3)[0].0, 832, 5) && near(get(24, 3)[0].1, 2_707, 5) && get(24, 3)[0].0 >= 512;
    let pg3 = near(get(20, 6)[1].0, 218, 5) && word(get(20, 6)[1].0) == "LA LIMITA";
    let pg4 = get(20, 6)[2].0 >= 512 && near(get(20, 6)[2].0, 1_298, 10);
    let pg5 = word(get(24, 6)[2].0) == "LA LIMITA"
        && near(get(24, 6)[2].0, 263, 10)
        && near(get(24, 6)[1].0, -1_033, 5);
    let pg6 = near(get(20, 6)[0].1, 2_848, 5) && near(get(24, 6)[0].1, 2_065, 5);
    println!(
        "T539 VA-1 {va1} | VA-2 {va2} | VA-3 {va3} | PG-1 {pg1} | PG-2 {pg2} | PG-3 {pg3} | PG-4 {pg4} | PG-5 {pg5} | PG-6 {pg6} | CL-1 {cl1}"
    );
    // Structural facts the note relies on (not predictions): the gate's acc is 4 B / weight exactly.
    let (_, _, acc) = gate(20, 6, 4);
    assert_eq!(acc, 4 * 154_735_104);
}

/// Every address a launch names (as `grad_accum`'s map reads them): the 64-bit words from 0x28 of a plain launch's
/// cbuf, the operands of the tensor-core kinds.
fn named(l: &ts::MixedLaunch) -> Vec<u64> {
    use ts::MixedLaunch as M;
    let words = |cb: &[u8]| -> Vec<u64> {
        cb[0x28..]
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| u64::from_le_bytes(*c))
            .collect()
    };
    match l {
        M::Std(x) | M::AttnTc(x) | M::Attn0Tc(x) | M::AttnFwdTc(x) => words(&x.cbuf),
        M::Tc { args, .. } => vec![args.a, args.b, args.c, args.bias],
        M::TcGelu { args, .. } => vec![args.a, args.b, args.c, args.u],
        M::TcGeluFwd { args, .. } => vec![args.tc.a, args.tc.b, args.tc.c, args.tc.bias, args.act],
        M::TcRes { args, .. } => vec![args.tc.a, args.tc.b, args.tc.c, args.tc.bias, args.res],
    }
}

fn tag(l: &ts::MixedLaunch) -> &'static str {
    use ts::MixedLaunch as M;
    match l {
        M::Std(x) | M::AttnTc(x) | M::Attn0Tc(x) | M::AttnFwdTc(x) => x.tag,
        M::Tc { tag, .. }
        | M::TcGelu { tag, .. }
        | M::TcGeluFwd { tag, .. }
        | M::TcRes { tag, .. } => tag,
    }
}

/// T540 (C-216 E b, R-4 step 1, `docs/C-216_R4_REFAC.md`, predictions R4-2 / R4-3 pushed before this test, `2d6f9f3`),
/// CALCUL: who names each layer's `act` on the night's list (after the attention rewrites), and what one shared `act`
/// zone (with the LayerNorm outputs likewise) saves at the gate. R4-1 / R4-1b are `tools/nak/compara_gelu_q8.py`.
#[test]
fn t540_r4_act_map() {
    let o = opt();
    let want = ["inainte:fc+gelu", "inainte:proj+rez", "inapoi:proj-dW"];
    let mut r42 = true;
    for (layers, b) in [(12usize, 6usize), (24, 3)] {
        let p = token_plan(layers, b);
        let l = p
            .step_mixed(Recipe::AdamW513, &o, 1, LOSS_SCALE_513)
            .unwrap();
        let l =
            ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(l).unwrap()).unwrap()).unwrap();
        let size = (b * 512 * 3072 * 4) as u64;
        let mut zones: Vec<u64> = p.layers.iter().map(|x| x.act).collect();
        let mut ok = true;
        for (k, z) in zones.iter().enumerate() {
            let who: Vec<&str> = l
                .iter()
                .filter(|x| named(x).iter().any(|&a| a >= *z && a < z + size))
                .map(tag)
                .collect();
            if who != want {
                println!("T540 R4-2 {layers} x 768 lot {b}, stratul {k}: {who:?}");
                ok = false;
            }
        }
        zones.sort_unstable();
        let disjoint = zones.windows(2).all(|w| w[0] + size <= w[1]);
        println!(
            "T540 R4-2 {layers} x 768 lot {b}: {} lansari, {} zone act de {} MiB, fiecare numita exact de {want:?}: {ok}; disjuncte: {disjoint}",
            l.len(),
            zones.len(),
            size >> 20
        );
        r42 &= ok && disjoint;
    }
    // R4-3: one shared zone of each kind
    let shared = |layers: usize, b: usize| {
        let rows = (b * 512) as u64;
        let act = (layers as u64 - 1) * rows * 3072 * 4;
        let ln = (layers as u64 - 1) * 2 * rows * 768 * 4;
        (act, ln)
    };
    let acts = [
        shared(12, 6).0,
        shared(20, 6).0,
        shared(24, 6).0,
        shared(24, 3).0,
    ];
    let m = |layers: usize| {
        let (t, _, acc) = gate(layers, 6, 4);
        let (a, ln) = shared(layers, 6);
        margin(t - (acc - TAB) - a - ln)
    };
    let (m20, m24) = (m(20), m(24));
    let r43 = acts == [415_236_096, 717_225_984, 868_220_928, 434_110_464]
        && (m20 - 1_244).abs() <= 10
        && (m24 - 209).abs() <= 10;
    println!(
        "T540 R4-3 castigul act (L-1 straturi): {:?} B; 6 x 4 fara acc + R-4 (act + LN, loc comun): 20 x 768 {m20:+} {}, 24 x 768 {m24:+} {} -> {r43}",
        acts,
        word(m20),
        word(m24)
    );
    println!("T540 R4-2 {r42} | R4-3 {r43}");
}
