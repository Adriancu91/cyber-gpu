//! T548 (CALCUL, host only; `docs/C-216_R4_VERDICT.md` §2, predictions V-1…V-5 pushed before this file, `ab392a7`;
//! session 548): where the 17 MiB of the R-4 board probe (`cand-886f`, 29 Dec: `--act-comun` freed +557 MiB, the arena
//! only 540) come from. The night's 16 × 768 plan at batch 6, the areas the 8-bit chain maps after the arena laid out as
//! T542 does (`-wq -wqa -cst -pmax`, v10 + head f16), without R-4, with the shared `act`, with the shared `h1` / `h2`
//! and with both: the arena and the `-pmax` producers' area. Program addresses are made up; nothing here runs on (or
//! simulates) the board.

use gpu_compute::train::{AdamW, Recipe};
use nvidia_ga104::model_mare as mm;
use nvidia_ga104::q8_linear::Product;
use nvidia_ga104::q8_train::{self as qt, Linear};
use nvidia_ga104::train_step::{self as ts, MixedLaunch, Plan};
use nvidia_ga104::v10_head as vh;

const VA: u64 = nvidia_ga104::mmu::VA_BASE;
const ARENA: u64 = VA + (1 << 30);
const KIB: u64 = 1 << 10;

fn up_mib(x: u64) -> u64 {
    x.div_ceil(1 << 20) << 20
}

fn plan16() -> Plan {
    let inputs: Vec<u32> = (0..6 * 512u32).map(|i| (i * 7919) % 16_384).collect();
    Plan::new_tiles3(mm::arch(16), 6, 512, &inputs, ARENA)
        .unwrap()
        .with_mm_tile()
        .with_colsum_split()
        .with_fused_back()
        .with_fused_gelu()
        .with_fused_gelu_fwd()
        .with_fused_res_fwd()
}

fn list(plan: &Plan) -> Vec<MixedLaunch> {
    let opt = AdamW::new(&[], 1e-3, 0.9, 0.999, 1e-8, 0.1);
    let l = plan
        .step_mixed(Recipe::AdamW513, &opt, 1, ts::LOSS_SCALE_513)
        .unwrap();
    ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(l).unwrap()).unwrap()).unwrap()
}

/// What the chain maps after the arena, in T542's order (the OS's order), and the 8-bit plan of the list.
struct Chain {
    q8: qt::Plan,
    dyx: qt::DyxArea,
    pmax: qt::PmaxArea,
}

fn chain(plan: &Plan) -> Chain {
    let list = list(plan);
    let bytes = 4 * plan.n_params as u64;
    let (w, g) = ((plan.w, bytes), (plan.g, bytes));
    let base = up_mib(ARENA + plan.bytes());
    let p = qt::plan(&list, w, g, base).unwrap();
    let f16 = up_mib(p.base + p.bytes);
    let v = qt::plan_v10_head(&list, &p, w, f16).unwrap();
    let cap = up_mib(f16 + v.f16_bytes);
    let h = vh::plan(&list, &v, cap, true).unwrap();
    let after = up_mib(cap + h.f16_bytes);
    let a = p.wq_area(after, w, g).unwrap();
    let d = p.dyx_area(up_mib(a.table + a.bytes), w, g, &a).unwrap();
    let mut av = vec![
        (ARENA, plan.bytes()),
        (p.base, p.bytes),
        (f16, after - f16),
        (a.table, a.bytes),
        (d.base, d.bytes),
    ];
    let c = qt::cst_area(&list, up_mib(d.base + d.bytes), &av).unwrap();
    av.push((c.base, c.bytes));
    let m = p
        .pmax_area(&d, up_mib(c.base + c.bytes), w, g, &av)
        .unwrap();
    Chain {
        q8: p,
        dyx: d,
        pmax: m,
    }
}

/// The producers whose partials `-pmax` keeps: (layer, linear, product) of each moved entry, sorted.
fn producers(c: &Chain) -> Vec<(u16, Linear, Product)> {
    let mut v: Vec<(u16, Linear, Product)> = c
        .pmax
        .pairs
        .iter()
        .flat_map(|p| p.moved.iter().flatten())
        .map(|&(j, _)| {
            let f = &c.q8.jobs[j];
            (f.layer, f.linear, f.product)
        })
        .collect();
    v.sort_by_key(|&(l, lin, pr)| (l, lin as u8, pr as u8));
    v
}

fn da(b: bool) -> &'static str {
    if b { "DA" } else { "NU" }
}

#[test]
fn t548_r4_on_the_board_the_17_mib() {
    let base = plan16();
    let act = plan16().with_act_recompute().unwrap();
    let ln = plan16().with_ln_recompute().unwrap();
    let both = plan16()
        .with_act_recompute()
        .unwrap()
        .with_ln_recompute()
        .unwrap();

    // V-1: the arena.
    let (sa, sl, sb) = (
        base.bytes() - act.bytes(),
        base.bytes() - ln.bytes(),
        base.bytes() - both.bytes(),
    );
    println!("T548 V-1 arena 16 x 768 lot 6: act -{sa} B, ln -{sl} B, ambele -{sb} B");
    let v1 = sa == 566_234_880 && sl == 283_123_200 && sb == 849_358_080;

    // V-2 … V-5: the chain's areas.
    let cs: Vec<(&str, Chain)> = vec![
        ("martor", chain(&base)),
        ("act", chain(&act)),
        ("ln", chain(&ln)),
        ("ambele", chain(&both)),
    ];
    for (n, c) in &cs {
        println!(
            "T548 {n}: -pmax {} perechi, {} regiuni x {} B, {} B ({} KiB); -wqa {} perechi, {} B",
            c.pmax.pairs.len(),
            c.pmax.regions,
            c.pmax.region_bytes,
            c.pmax.bytes,
            c.pmax.bytes / KIB,
            c.dyx.pairs.len(),
            c.dyx.bytes
        );
    }
    let pr = |i: usize| (cs[i].1.pmax.pairs.len(), cs[i].1.pmax.regions);
    let v2 = pr(0) == (32, 17)
        && pr(1) == (17, 2)
        && pr(2) == (32, 17)
        && pr(3) == (17, 2)
        && cs.iter().all(|(_, c)| c.pmax.region_bytes == 1_179_648);
    let b = |i: usize| cs[i].1.pmax.bytes;
    let v3 = b(0) - b(1) == 17_694_720 && b(2) == b(0) && b(3) == b(1);
    println!(
        "T548 V-3 -pmax martor - act = {} B ({} KiB; rapoartele: 19592 - 2312 = 17280 KiB)",
        b(0) - b(1),
        (b(0) - b(1)) / KIB
    );

    // V-4: who leaves.
    let (p0, p1) = (producers(&cs[0].1), producers(&cs[1].1));
    let gone: Vec<_> = p0.iter().filter(|x| !p1.contains(x)).copied().collect();
    let want_gone: Vec<_> = (0..15u16).map(|l| (l, Linear::Fc, Product::Fwd)).collect();
    let kept_fc_dy = p1
        .iter()
        .filter(|x| x.1 == Linear::Proj && x.2 == Product::Dx)
        .count();
    let v4 = gone == want_gone
        && p1.contains(&(15, Linear::Fc, Product::Fwd))
        && kept_fc_dy == 16
        && p1.len() == 17
        && p1.iter().all(|x| p0.contains(x));
    println!(
        "T548 V-4 pleaca {:?}; raman {} (din care {} proj-dX+gelu = dY-ul lui fc)",
        gone.iter().map(|x| x.0).collect::<Vec<_>>(),
        p1.len(),
        kept_fc_dy
    );

    // V-5: the `-wqa` pairs.
    let v5 = cs.iter().all(|(_, c)| c.dyx.pairs.len() == 64);

    println!(
        "T548 verdict: V-1 {}, V-2 {}, V-3 {}, V-4 {}, V-5 {}",
        da(v1),
        da(v2),
        da(v3),
        da(v4),
        da(v5)
    );
    // V-3 came out NU (session 548, the prediction left as written): the rule asked for exactly the 15 regions
    // (17 694 720 B) and forgot that the area also loses 15 of its 128-byte pair tables (32 → 17 tables, the parts
    // start 256-aligned after them: 4 096 → 2 304 B). What is pinned below is the figure as it is, so a change of the
    // layout shows up; the board's 17 280 KiB is the OS's KiB of the mapped area (`>> 10` on each side).
    let tables = |n: u64| (128 * n).div_ceil(256) * 256;
    let diff = b(0) - b(1);
    assert_eq!(
        diff,
        15 * 1_179_648 + tables(32) - tables(17),
        "T548: -pmax martor - act"
    );
    assert!(
        v1 && v2 && v4 && v5,
        "T548: o predictie NU (vezi randurile de mai sus)"
    );
}

// ---- T548b (CALCUL, the table the centre's note asks for): no `acc` + R-4 together, with the board's costs ----------

fn token_plan(layers: usize) -> Plan {
    let inputs: Vec<u32> = (0..6 * 512u32).map(|i| (i * 7919) % 16_384).collect();
    Plan::new_tiles3(mm::arch(layers), 6, 512, &inputs, ARENA)
        .unwrap()
        .with_mm_tile()
        .with_colsum_split()
        .with_fused_back()
        .with_fused_gelu()
        .with_fused_gelu_fwd()
        .with_fused_res_fwd()
}

/// R-3's guard window (made up, far above everything).
const GUARD: u64 = VA + (256 << 30);
const MIB: u64 = 1 << 20;
/// MEASURED free VRAM before the arena (7 474 MiB, every row of 29 Dec) and the OS's reserve.
const FREE_8: i64 = 7_474;
const RESERVE: i64 = 256;
/// The token table the no-`acc` path keeps (T539).
const TAB: u64 = 16_384 * 768 * 4;
/// MEASURED on `cand-886f` (29 Dec, 16 × 768 6 × 4): the step's median, ms, for I16 / V-R4 / V-LN, and on `cand-886c`
/// (the no-`acc` rerun, 29 Dec 11:49) the step with no `acc` against its own witness.
const STEP_I16: f64 = 348.2;
const STEP_ACT: f64 = 361.7;
const STEP_LN: f64 = 358.1;
const STEP_NOACC_SAVED: f64 = 348.2 - 343.4;

/// The OS gate on the token phase as T539 (R-8 + R-3 taken out of the arena): (total bytes, acc bytes, budget).
fn gate(layers: usize) -> (u64, u64, mm::Budget) {
    let mut bt = mm::budget(mm::arch(layers), 6, 4, true).unwrap();
    let t = token_plan(layers);
    let saved = t.bytes()
        - t.with_folded_p()
            .unwrap()
            .with_dead_zones_out(GUARD)
            .unwrap()
            .bytes();
    bt.arena -= saved;
    (bt.total(), bt.acc, bt)
}

fn margin(bytes: u64) -> i64 {
    FREE_8 - RESERVE - bytes.div_ceil(MIB) as i64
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
fn t548b_no_acc_and_r4_together() {
    // the board's costs per refaced layer and micro-batch chain (MEASURED at 16 layers: 15 layers x 4 chains)
    let per_act = (STEP_ACT - STEP_I16) / 60.0;
    let per_ln = (STEP_LN - STEP_I16) / 60.0;
    println!(
        "T548b costul masurat pe strat refacut si pe lant (16 x 768, 6 x 4): act {per_act:.3} ms, ln {per_ln:.3} ms; fara acc -{STEP_NOACC_SAVED:.1} ms"
    );
    let mut rows = Vec::new();
    for layers in [16usize, 20, 24] {
        let (t, acc, b) = gate(layers);
        let base = token_plan(layers);
        let act = base.bytes() - token_plan(layers).with_act_recompute().unwrap().bytes();
        let ln = base.bytes() - token_plan(layers).with_ln_recompute().unwrap().bytes();
        let (c0, c1) = (
            chain(&base),
            chain(&token_plan(layers).with_act_recompute().unwrap()),
        );
        let pmax = c0.pmax.bytes - c1.pmax.bytes;
        let noacc = acc - TAB;
        let m = |x: u64| margin(t - x);
        let cols = [
            m(0),
            m(noacc),
            m(noacc + ln),
            m(noacc + act + pmax),
            m(noacc + act + pmax + ln),
        ];
        // the step, DEDUS: the measured 16-layer step scaled by the gate's own step model, plus the measured costs
        // scaled by the refaced layers (L - 1) and the no-acc saving by the weights
        let s16 = mm::step_us(&gate(16).2);
        let step = STEP_I16 * mm::step_us(&b) / s16;
        let k = (layers - 1) as f64 * 4.0;
        let noacc_ms = STEP_NOACC_SAVED * b.n_params as f64 / gate(16).2.n_params as f64;
        let both_ms = step - noacc_ms + k * (per_act + per_ln);
        println!(
            "T548b {layers} x 768 6 x 4: azi {:+} | fara acc {:+} | + ln {:+} | + act {:+} | + act + ln {:+} {} \
             (act -{} MiB, ln -{} MiB, -pmax -{:.1} MiB; pasul DEDUS {:.0} -> {:.0} ms cu fara acc + act + ln)",
            cols[0],
            cols[1],
            cols[2],
            cols[3],
            cols[4],
            word(cols[4]),
            act / MIB,
            ln / MIB,
            pmax as f64 / MIB as f64,
            step,
            both_ms
        );
        rows.push((layers, cols, pmax));
    }
    // the gate at 16 reproduces the board's line (marja 1 035 MiB) and no acc the measured +434
    let r16 = rows[0].1;
    assert_eq!(r16[0], 1_035, "T548b: poarta la 16 = randul OS");
    assert_eq!(r16[1] - r16[0], 434, "T548b: fara acc la 16 = +434 MASURAT");
    // -pmax: (L - 1) regions + (L - 1) tables less, at every depth
    for (layers, _, pmax) in &rows {
        let l = *layers as u64;
        let tables = |n: u64| (128 * n).div_ceil(256) * 256;
        assert_eq!(*pmax, (l - 1) * 1_179_648 + tables(2 * l) - tables(l + 1));
    }
}

// ---- T550 (CALCUL, session 550; `docs/C-216_R4_A_DOUA_VERDICT.md` §4, predictions pushed before this, `0c45f37`) ----
// The second R-4 board probe (`cand-908d`, 29 Dec 21:33): I16 / V-R4 / V-R4LN, the same bits, +557 / +827 MiB.

/// MEASURED on `cand-908d`: the step's median, ms, for I16 / V-R4 / V-R4LN, and the reports' free MiB after the arena.
const STEP2_I16: f64 = 347.9;
const STEP2_ACT: f64 = 361.6;
const STEP2_BOTH: f64 = 370.0;
const FREE2: [i64; 3] = [1_280, 1_837, 2_107];

#[test]
fn t550_second_r4_probe_and_the_forms() {
    // T550-1: the bytes freed at 16 x 768 (arena + -pmax) against the reports
    let base = plan16();
    let act = plan16().with_act_recompute().unwrap();
    let both = plan16()
        .with_act_recompute()
        .unwrap()
        .with_ln_recompute()
        .unwrap();
    let pmax = |p: &Plan| chain(p).pmax.bytes;
    let fa = base.bytes() - act.bytes() + pmax(&base) - pmax(&act);
    let fb = base.bytes() - both.bytes() + pmax(&base) - pmax(&both);
    let mib = |b: u64| b as f64 / MIB as f64;
    println!(
        "T550-1 eliberat la 16 x 768: act {fa} B ({:.2} MiB), act + ln {fb} B ({:.2} MiB); rapoartele +{} / +{}",
        mib(fa),
        mib(fb),
        FREE2[1] - FREE2[0],
        FREE2[2] - FREE2[0]
    );
    assert_eq!(fb, 867_054_592);
    assert_eq!(mib(fa).round() as i64, FREE2[1] - FREE2[0]);
    assert_eq!(mib(fb).round() as i64, FREE2[2] - FREE2[0]);

    // T550-3: the per-layer, per-chain cost of each refacing, from the second probe
    let per_act = (STEP2_ACT - STEP2_I16) / 60.0;
    let per_both = (STEP2_BOTH - STEP2_I16) / 60.0;
    let ln_on_act = per_both - per_act;
    println!(
        "T550-3 pe strat si lant: act {per_act:.3} ms, act + ln {per_both:.3} ms, ln peste act {ln_on_act:.3} ms (548: ln singur {:.3})",
        (STEP_LN - STEP_I16) / 60.0
    );

    // T550-2 / T550-4: the forms table again, memory as T548b, the step with the second probe's costs
    let s16 = mm::step_us(&gate(16).2);
    for layers in [16usize, 20, 24] {
        let (t, acc, b) = gate(layers);
        let tp = token_plan(layers);
        let a = tp.bytes() - token_plan(layers).with_act_recompute().unwrap().bytes();
        let l = tp.bytes() - token_plan(layers).with_ln_recompute().unwrap().bytes();
        let p = chain(&tp).pmax.bytes
            - chain(&token_plan(layers).with_act_recompute().unwrap())
                .pmax
                .bytes;
        let noacc = acc - TAB;
        let m = |x: u64| margin(t - x);
        let cols = [
            m(0),
            m(noacc),
            m(noacc + l),
            m(noacc + a + p),
            m(noacc + a + p + l),
        ];
        let step = STEP2_I16 * mm::step_us(&b) / s16;
        let k = (layers - 1) as f64 * 4.0;
        let noacc_ms = STEP_NOACC_SAVED * b.n_params as f64 / gate(16).2.n_params as f64;
        let both_ms = step - noacc_ms + k * per_both;
        println!(
            "T550 {layers} x 768 6 x 4: azi {:+} | fara acc {:+} | + ln {:+} | + act {:+} | + act + ln {:+} {} \
             (pasul DEDUS {:.0} -> {:.0} ms cu fara acc + act + ln)",
            cols[0],
            cols[1],
            cols[2],
            cols[3],
            cols[4],
            word(cols[4]),
            step,
            both_ms
        );
        if layers == 20 {
            assert_eq!(
                (cols[2], cols[4]),
                (560, 1_265),
                "T550-2: coloanele 548 la 20"
            );
        }
        if layers == 24 {
            assert_eq!(cols[4], 235, "T550-2: 24 x 768 la limita");
        }
    }
}
