//! T525a, e, f (CALCUL, host only; `docs/C-210_R8_TRIUNGHI.md` §6, predictions R8T-15…R8T-20 pushed before this code,
//! `11f5e29`; session 513): C-210 R-8 step 2 on the night's list. T517's 487 QMDs (batch 6, the default chain
//! `--pas-q8`, v10 + head f16, `-wq -wqa -cst -pmax`; `attn_back_tile0_tc_v5` in the packer's `v4` slot, as the night)
//! built once for today's arena and once for `Plan::with_folded_p`'s, the areas after the arena at the same address;
//! then `attn_fold::finish_folded` on the folded one. (a) R8T-15 / 16 / 17; (e) R8T-19, R-3 and R-8 together; (f)
//! R8T-20, the plan's refusals. Program addresses are made up; nothing here runs on (or simulates) the board.

use gpu_compute::train::{self, AdamW, Arch, Recipe};
use nvidia_ga104::attn_fold::{self as fold, FoldPrograms};
use nvidia_ga104::mm_tc_v8 as t8;
use nvidia_ga104::q8_train as qt;
use nvidia_ga104::train_step::{self as ts, MixedLaunch, Plan, Prog};
use nvidia_ga104::{v10_head as vh, v10_step as vs, v10_xent_o16 as vo16, v10_xent16 as vx};
use nvidia_rm570::regs::qmd_v03_00 as q;

const VA: u64 = nvidia_ga104::mmu::VA_BASE;
const ZONE: u64 = VA + 0x20_0000;
const ARENA: u64 = VA + (1 << 30);
/// R-3's guard window (made up, far above everything).
const GUARD: u64 = VA + (64 << 30);
const MIB: f64 = (1u64 << 20) as f64;

/// A made-up, aligned program address: slot `i` (the QMDs only carry it).
const fn at(i: u64) -> u64 {
    VA + 0x40_0000 + 0x2_0000 * i
}

/// Today's attention programs in this list: `attn_fwd_tc` (at(69)), v5 in the `v4` slot (at(113)), `tc16_v4` (at(88)).
const TODAY: FoldPrograms = FoldPrograms {
    fwd: at(69),
    back0: at(113),
    back16: at(88),
};
const FOLD: FoldPrograms = FoldPrograms {
    fwd: at(120),
    back0: at(121),
    back16: at(122),
};

fn up_mib(x: u64) -> u64 {
    x.div_ceil(1 << 20) << 20
}

fn plan_513() -> Plan {
    let inputs: Vec<u32> = (0..6 * 512u32).map(|i| (i * 7919) % 16_384).collect();
    Plan::new_tiles3(train::M513, 6, 512, &inputs, ARENA)
        .unwrap()
        .with_mm_tile()
        .with_colsum_split()
        .with_fused_back()
        .with_fused_gelu()
        .with_fused_gelu_fwd()
        .with_fused_res_fwd()
}

struct Areas {
    wq: qt::WqArea,
    dyx: qt::DyxArea,
    cst: qt::CstArea,
    pmax: qt::PmaxArea,
}

struct Step {
    zone: Vec<u8>,
    /// The QMDs to send (after the 8-bit rewrites).
    qmds: Vec<u64>,
    list: Vec<MixedLaunch>,
    /// The QMDs in the list's shape (after the head's rewrites), `n_in` copies first.
    shaped: Vec<u64>,
    n_in: usize,
    areas: Areas,
}

fn step(plan: &Plan, after_arena: u64) -> Step {
    let opt = AdamW::new(&[], 1e-3, 0.9, 0.999, 1e-8, 0.1);
    let l = plan
        .step_mixed(Recipe::AdamW513, &opt, 1, ts::LOSS_SCALE_513)
        .unwrap();
    let list: Vec<MixedLaunch> =
        ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(l).unwrap()).unwrap()).unwrap();
    let prog = |p: Prog| at(p.index() as u64);
    let (mut z, qmds, picks) = ts::pack_mixed_fast_attn14_tiered_nt_filled(
        &list,
        prog,
        &ts::TcPrograms {
            tc: at(60),
            pf: at(61),
            v4: at(62),
            gelu: at(63),
        },
        at(64),
        at(65),
        at(66),
        Some(ts::V8Programs {
            v8: at(67),
            v8n: at(68),
            sms: 48,
            rates: t8::RATES_OS500,
        }),
        t8::LONG_K_OS503,
        at(69),
        Some(ts::GeluFast {
            v7: at(70),
            v8: at(71),
            v8n: at(72),
        }),
        at(73),
        Some(ts::GeluFwdFast {
            v7: at(74),
            v8: at(75),
            v8n: at(76),
        }),
        Some(ts::ResFast {
            v7: at(77),
            v8: at(78),
            v8n: at(79),
            v8r: at(80),
        }),
        Some(ts::V9Programs {
            nn: at(81),
            nt: at(82),
            tn: at(83),
            n_nn: at(84),
            n_nt: at(85),
            n_tn: at(86),
        }),
        Some(ts::AttnTcProgram::Tc16(at(87))),
        Some(ts::AttnTcFast::V4(at(88))),
        ts::Attn0Programs {
            tc: at(89),
            v4: at(113),
        },
        ts::V9TierWide {
            step: ts::V9Step::PerLaunch,
            wide_nt: true,
            wide_tn: true,
        },
        ZONE,
    )
    .unwrap();
    let bytes = 4 * plan.n_params as u64;
    let (w, g) = ((plan.w, bytes), (plan.g, bytes));
    let base = after_arena;
    let p = qt::plan(&list, w, g, base).unwrap();
    let f16 = up_mib(p.base + p.bytes);
    let v = qt::plan_v10_head(&list, &p, w, f16).unwrap();
    let v10 = vs::V10Programs {
        v10_nt: at(90),
        v10n_nt: at(91),
        ln_fwd_h16: at(92),
        f16_copy: at(93),
    };
    let (q1, _) = vs::finish(&mut z, ZONE, &list, &qmds, 0, &picks, &v, v10).unwrap();
    let first = v.copies.len();
    let cap = up_mib(f16 + v.f16_bytes);
    let h = vh::plan(&list, &v, cap, true).unwrap();
    let hp = vh::HeadPrograms {
        v10_tn: at(94),
        v10n_nn: at(95),
        f16_copy: at(93),
    };
    let (q2, k2) = vh::finish(&mut z, ZONE, &list, &q1, first, &picks, &h, hp).unwrap();
    let (q3, _) = vx::finish(&mut z, ZONE, &list, &q2, &k2, first, &h, at(111)).unwrap();
    vo16::finish(&mut z, ZONE, &list, &q3, first, &h, at(112)).unwrap();
    let (qb, n_in, after) = (q3, first, up_mib(cap + h.f16_bytes));
    let (q8, wq) = (
        qt::Q8Programs {
            rows: at(96),
            colmax: at(97),
            cols_t: at(98),
            ln_fwd_q8: at(99),
            rs: at(100),
            rs_res: at(101),
            rs_geluf: at(102),
            rs_gelu: at(103),
        },
        qt::WqPrograms {
            wmax: at(104),
            wscale: at(105),
            wq: at(106),
        },
    );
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
    let o = qt::finish_wq_dyx(
        &mut z, ZONE, &list, &qb, n_in, &picks, &p, q8, &a, wq, &d, 3,
    )
    .unwrap();
    let o = qt::finish_cst(&mut z, ZONE, &list, &qb, n_in, o, &c, at(107)).unwrap();
    let pm = qt::PmaxPrograms {
        gelu_pm: at(108),
        geluf_pm: at(109),
        wscale_g: at(110),
    };
    let out = qt::finish_pmax(&mut z, ZONE, &list, &qb, n_in, o, &p, q8, wq, &d, &m, pm).unwrap();
    Step {
        zone: z,
        qmds: out.0,
        list,
        shaped: qb,
        n_in,
        areas: Areas {
            wq: a,
            dyx: d,
            cst: c,
            pmax: m,
        },
    }
}

fn tables(s: &Step) -> [(u64, &[u8]); 4] {
    let a = &s.areas;
    [
        (a.wq.table, &a.wq.table_bytes[..]),
        (a.dyx.base, &a.dyx.table_bytes[..]),
        (a.cst.base, &a.cst.table_bytes[..]),
        (a.pmax.base, &a.pmax.table_bytes[..]),
    ]
}

fn qmd_word(zone: &[u8], qva: u64) -> [u32; 64] {
    let off = (qva - ZONE) as usize;
    let mut w = [0u32; 64];
    for (i, c) in zone[off..off + 256].chunks(4).enumerate() {
        w[i] = u32::from_le_bytes(c.try_into().unwrap());
    }
    w
}

fn prog_of(zone: &[u8], qva: u64) -> u64 {
    let w = qmd_word(zone, qva);
    u64::from(q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER.get(&w))
        | u64::from(q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_UPPER.get(&w)) << 32
}

/// Today's address → the folded arena's: inside `[base, end]`, minus `cut` for every P zone below it.
struct Map {
    base: u64,
    end: u64,
    ps: Vec<u64>,
    cut: u64,
}

impl Map {
    fn of(a: &Plan, b: &Plan) -> Map {
        let ps: Vec<u64> = a.layers.iter().map(|l| l.p).collect();
        Map {
            base: a.base,
            end: a.base + a.bytes(),
            cut: b.folded_p_saved() / ps.len() as u64,
            ps,
        }
    }
    fn map(&self, x: u64) -> u64 {
        if x < self.base || x > self.end {
            return x;
        }
        x - self.cut * self.ps.iter().filter(|&&p| p < x).count() as u64
    }
}

/// Words that differ (8 bytes at a time): each must be today's word mapped. Returns how many moved.
fn same_up_to_map(a: &[u8], b: &[u8], m: &Map, what: &str) -> usize {
    assert_eq!(a.len(), b.len(), "{what}: alta lungime");
    let mut moved = 0;
    let mut i = 0;
    while i + 8 <= a.len() {
        let x = u64::from_le_bytes(a[i..i + 8].try_into().unwrap());
        let y = u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
        if x != y {
            assert_eq!(
                m.map(x),
                y,
                "{what} + {i:#x}: {x:#x} -> {y:#x} nu e mutarea"
            );
            moved += 1;
        }
        i += 8;
    }
    assert_eq!(a[i..], b[i..], "{what}: coada");
    moved
}

fn da(b: bool) -> &'static str {
    if b { "DA" } else { "NU" }
}

/// R8T-15, R8T-16, R8T-17.
#[test]
fn t525a_night_list_folded() {
    let a = plan_513();
    let b = plan_513().with_folded_p().unwrap();
    // R8T-15
    let saved = a.bytes() - b.bytes();
    let before = |p: &Plan| {
        (
            (p.w, p.g, p.m, p.v, p.tok, p.tgt, p.seg_tok, p.seg_pos),
            (
                p.xs[0],
                p.layers[0].ln1,
                p.layers[0].h1,
                p.layers[0].qkv,
                p.layers[0].p,
            ),
        )
    };
    let r15 = saved == 396_361_728 && b.folded_p_saved() == saved && before(&a) == before(&b);
    println!(
        "T525 R8T-15 arena azi {:.4} MiB, impaturit {:.4} MiB: -{saved} octeti = {:.4} MiB; inaintea primei zone P la fel: {}",
        a.bytes() as f64 / MIB,
        b.bytes() as f64 / MIB,
        saved as f64 / MIB,
        before(&a) == before(&b)
    );
    // R8T-16
    let after = up_mib(ARENA + a.bytes());
    let (sa, mut sb) = (step(&a, after), step(&b, after));
    let m = Map::of(&a, &b);
    let same_q = sa.qmds == sb.qmds && sa.shaped == sb.shaped;
    let moved = same_up_to_map(&sa.zone, &sb.zone, &m, "zona");
    let mut tmoved = 0;
    for ((ta, xa), (tb, xb)) in tables(&sa).into_iter().zip(tables(&sb)) {
        assert_eq!(ta, tb);
        tmoved += same_up_to_map(xa, xb, &m, "tabel");
    }
    let r16 = same_q && sa.qmds.len() == 487 && moved > 0;
    println!(
        "T525 R8T-16 {} QMD-uri (aceleasi adrese: {same_q}); cuvinte mutate: zona {moved}, tabele {tmoved}",
        sa.qmds.len()
    );
    // R8T-17
    let z0 = sb.zone.clone();
    let tb: Vec<(u64, Vec<u8>)> = tables(&sb).iter().map(|(v, x)| (*v, x.to_vec())).collect();
    let tbr: Vec<(u64, &[u8])> = tb.iter().map(|(v, x)| (*v, &x[..])).collect();
    let rep = fold::finish_folded(
        &mut sb.zone,
        ZONE,
        &sb.list,
        &sb.shaped,
        sb.n_in,
        &sb.qmds,
        &tbr,
        &b,
        TODAY,
        FOLD,
    )
    .unwrap();
    // what changed: only program address / register words of the rewritten QMDs
    let regs = |z: &[u8], x: u64| q::NVC6C0_QMDV03_00_REGISTER_COUNT_V.get(&qmd_word(z, x));
    let mut changed_qmds = Vec::new();
    for &x in &sb.qmds {
        if prog_of(&z0, x) != prog_of(&sb.zone, x) {
            changed_qmds.push(x);
        }
    }
    let mut stray = 0;
    for (i, (p, n)) in z0.chunks(4).zip(sb.zone.chunks(4)).enumerate() {
        if p != n {
            let o = 4 * i as u64 + ZONE;
            let inq = changed_qmds.iter().any(|&x| o >= x && o < x + 256);
            if !inq {
                stray += 1;
            }
        }
    }
    let kinds = |z: &[u8], set: FoldPrograms| {
        let c = |v: u64| sb.qmds.iter().filter(|&&x| prog_of(z, x) == v).count();
        (c(set.fwd), c(set.back0), c(set.back16))
    };
    let regs_fwd: Vec<u32> = sb
        .qmds
        .iter()
        .filter(|&&x| prog_of(&sb.zone, x) == FOLD.fwd)
        .map(|&x| regs(&sb.zone, x))
        .collect();
    let regs_back_same = sb
        .qmds
        .iter()
        .filter(|&&x| [FOLD.back0, FOLD.back16].contains(&prog_of(&sb.zone, x)))
        .all(|&x| regs(&sb.zone, x) == regs(&z0, x));
    let r17 = (rep.fwd, rep.back0, rep.back16) == (12, 12, 12)
        && changed_qmds.len() == 36
        && stray == 0
        && kinds(&z0, TODAY) == (12, 12, 12)
        && kinds(&sb.zone, TODAY) == (0, 0, 0)
        && kinds(&sb.zone, FOLD) == (12, 12, 12)
        && regs_fwd.iter().all(|&r| r == fold::FWD_PLAIN_REGISTERS)
        && regs_back_same;
    println!(
        "T525 R8T-17 rescrise {rep:?}; QMD-uri schimbate {}; cuvinte schimbate in afara lor {stray}; azi {:?} -> {:?}, impaturite {:?}; registre inainte {:?}; inapoi neschimbate {regs_back_same}",
        changed_qmds.len(),
        kinds(&z0, TODAY),
        kinds(&sb.zone, TODAY),
        kinds(&sb.zone, FOLD),
        regs_fwd.first()
    );
    println!(
        "T525 R8T-15 {} | R8T-16 {} | R8T-17 {}",
        da(r15),
        da(r16),
        da(r17)
    );
    assert!(r15 && r16 && r17);
}

/// R8T-19: R-3 and R-8 together, in either order; `resident()` keeps both.
#[test]
fn t525e_with_dead_zones_both_orders() {
    let a = plan_513();
    let fr = plan_513()
        .with_folded_p()
        .unwrap()
        .with_dead_zones_out(GUARD)
        .unwrap();
    let rf = plan_513()
        .with_dead_zones_out(GUARD)
        .unwrap()
        .with_folded_p()
        .unwrap();
    let saved = a.bytes() - fr.bytes();
    let res1 = plan_513()
        .with_folded_p()
        .unwrap()
        .with_dead_zones_out(GUARD)
        .unwrap()
        .resident()
        .unwrap();
    let res2 = plan_513()
        .resident()
        .unwrap()
        .with_folded_p()
        .unwrap()
        .with_dead_zones_out(GUARD)
        .unwrap();
    let r19 = fr == rf
        && saved == 396_361_728 + 239_075_840
        && res1 == res2
        && res1.folded_p()
        && res1.dead_zones().is_some();
    println!(
        "T525 R8T-19 ordinea nu conteaza: {}; economia {:.4} MiB (378 + 228); resident() le pastreaza: {} | {}",
        fr == rf,
        saved as f64 / MIB,
        res1 == res2,
        da(r19)
    );
    assert!(r19);
}

/// R8T-20 (the plan's side): every refusal.
#[test]
fn t525f_plan_refusals() {
    let inputs: Vec<u32> = (0..6 * 512u32).map(|i| (i * 7919) % 16_384).collect();
    let i64_: Vec<u32> = (0..6 * 64u32).map(|i| (i * 7919) % 16_384).collect();
    let t3 = || Plan::new_tiles3(train::M513, 6, 512, &inputs, ARENA).unwrap();
    let wide = Arch {
        heads: 24,
        ..train::M513
    };
    let windows: Vec<u32> = (0..6 * 129 * 4u32).map(|i| (i * 7919) % 16_384).collect();
    let cases: Vec<(&str, bool)> = vec![
        (
            "deja impaturit",
            t3().with_folded_p().unwrap().with_folded_p().is_err(),
        ),
        (
            "FlashAttention",
            t3().with_flash().unwrap().with_folded_p().is_err(),
        ),
        (
            "recalculare (P comun)",
            t3().with_recompute().unwrap().with_folded_p().is_err(),
        ),
        (
            "fara _3 (Plan::new)",
            Plan::new(train::M513, 6, 512, &inputs, ARENA)
                .unwrap()
                .with_folded_p()
                .is_err(),
        ),
        (
            "pe bucati",
            Plan::new_patches_resident_tiles3(train::M513, 6, 128, 4, &windows, ARENA)
                .unwrap()
                .with_folded_p()
                .is_err(),
        ),
        (
            "T = 64 (nt = 1)",
            Plan::new_tiles3(train::M513, 6, 64, &i64_, ARENA)
                .unwrap()
                .with_folded_p()
                .is_err(),
        ),
        (
            "d = 32",
            Plan::new_tiles3(wide, 6, 512, &inputs, ARENA)
                .unwrap()
                .with_folded_p()
                .is_err(),
        ),
        (
            "with_flash dupa",
            t3().with_folded_p().unwrap().with_flash().is_err(),
        ),
        (
            "with_recompute dupa",
            t3().with_folded_p().unwrap().with_recompute().is_err(),
        ),
    ];
    for (w, ok) in &cases {
        println!("T525 R8T-20 {w}: refuzat {}", da(*ok));
    }
    assert!(cases.iter().all(|c| c.1), "R8T-20");
    // the P re-launch plan (shared P) is refused too
    let shared = Plan::new_p_recalc(train::M513, 6, 512, &inputs, ARENA).unwrap();
    assert!(shared.with_folded_p().is_err(), "R8T-20: P comun");
}

// ---- T528 (C-210 COADA nr. 44, `docs/C-210_P626_VERDICT.md` §3, predictions FS-1…FS-3 pushed before this code,
// `10175bc`; session 519): the faster scan inside `finish_folded` against the old one, kept here as the reference.

/// The old scan, word for word (before session 519): is any 8-byte word, on every 4-byte step, inside a P zone?
fn naive_first(b: &[u8], zones: &[u64], zbytes: u64) -> Option<usize> {
    let mut i = 0;
    while i + 8 <= b.len() {
        let x = u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
        if zones.iter().any(|&p| x >= p && x < p + zbytes) {
            return Some(i);
        }
        i += 4;
    }
    None
}

fn cbuf_of(zone: &[u8], qva: u64) -> (usize, usize) {
    let w = qmd_word(zone, qva);
    let va = u64::from(q::NVC6C0_QMDV03_00_CONSTANT_BUFFER_ADDR_LOWER(0).get(&w))
        | u64::from(q::NVC6C0_QMDV03_00_CONSTANT_BUFFER_ADDR_UPPER(0).get(&w)) << 32;
    let size = (q::NVC6C0_QMDV03_00_CONSTANT_BUFFER_SIZE_SHIFTED4(0).get(&w) as usize) << 4;
    ((va - ZONE) as usize, size)
}

/// FS-1: the same bytes, report and refusal as the old scan, on the night's list and on 2 000 made-up words written
/// into the other launches' constant buffers and into the tables (inside, at the edges of and just outside a P zone,
/// on 8- and on 4-byte steps).
#[test]
fn t528a_fast_scan_same_as_old() {
    let b = plan_513().with_folded_p().unwrap();
    let after = up_mib(ARENA + plan_513().bytes());
    let sb = step(&b, after);
    let zbytes = fold::zone_bytes(6, 12, 512).unwrap();
    let zones: Vec<u64> = b.layers.iter().map(|l| l.p).collect();
    let tb0: Vec<(u64, Vec<u8>)> = tables(&sb).iter().map(|(v, x)| (*v, x.to_vec())).collect();
    // the attention QMDs (rewritten; their cbufs are checked whole before the scan): left alone here
    let mut z1 = sb.zone.clone();
    {
        let tbr: Vec<(u64, &[u8])> = tb0.iter().map(|(v, x)| (*v, &x[..])).collect();
        fold::finish_folded(
            &mut z1, ZONE, &sb.list, &sb.shaped, sb.n_in, &sb.qmds, &tbr, &b, TODAY, FOLD,
        )
        .unwrap();
    }
    let mut all: Vec<u64> = sb.shaped.iter().chain(&sb.qmds).copied().collect();
    all.sort_unstable();
    all.dedup();
    let attn: Vec<u64> = all
        .iter()
        .copied()
        .filter(|&x| prog_of(&z1, x) != prog_of(&sb.zone, x))
        .collect();
    let others: Vec<u64> = all.iter().copied().filter(|x| !attn.contains(x)).collect();
    // the unchanged list: the old scan finds nothing outside the attention's own `p`
    let clean_others = others.iter().all(|&x| {
        let (co, n) = cbuf_of(&sb.zone, x);
        naive_first(&sb.zone[co..co + n], &zones, zbytes).is_none()
    }) && tb0
        .iter()
        .all(|(_, t)| naive_first(t, &zones, zbytes).is_none());
    let mut seed = 0x5eed_c210_0044_u64;
    let mut rnd = |m: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % m
    };
    let (mut same, mut refused, mut passed, mut n) = (0, 0, 0, 0);
    for _ in 0..2000 {
        let mut z = sb.zone.clone();
        let mut tb = tb0.clone();
        let p = zones[rnd(zones.len() as u64) as usize];
        let val = match rnd(6) {
            0 => p,
            1 => p + zbytes - 1,
            2 => p + zbytes,
            3 => p - 1,
            4 => p + rnd(zbytes),
            _ => rnd(u64::MAX),
        };
        let (bytes, at): (&mut [u8], usize) = if rnd(4) == 0 {
            let t = rnd(tb.len() as u64) as usize;
            let len = tb[t].1.len();
            let at = 4 * rnd(((len - 8) / 4 + 1) as u64) as usize;
            (&mut tb[t].1[..], at)
        } else {
            let x = others[rnd(others.len() as u64) as usize];
            let (co, size) = cbuf_of(&z, x);
            let at = co + 4 * rnd(((size - 8) / 4 + 1) as u64) as usize;
            (&mut z[..], at)
        };
        bytes[at..at + 8].copy_from_slice(&val.to_le_bytes());
        // the old answer
        let old_cbuf = others.iter().any(|&x| {
            let (co, n) = cbuf_of(&z, x);
            naive_first(&z[co..co + n], &zones, zbytes).is_some()
        });
        let old_tab = tb
            .iter()
            .any(|(_, t)| naive_first(t, &zones, zbytes).is_some());
        let want: Result<(), &str> = if old_cbuf {
            Err("R-8: o alta lansare numeste o zona P impaturita")
        } else if old_tab {
            Err("R-8: un tabel numeste o zona P impaturita")
        } else {
            Ok(())
        };
        let before = z.clone();
        let tbr: Vec<(u64, &[u8])> = tb.iter().map(|(v, x)| (*v, &x[..])).collect();
        let got = fold::finish_folded(
            &mut z, ZONE, &sb.list, &sb.shaped, sb.n_in, &sb.qmds, &tbr, &b, TODAY, FOLD,
        );
        n += 1;
        let ok = match (&want, &got) {
            (Err(w), Err(gpu_core::error::GpuError::InvalidArgument(g))) => {
                refused += 1;
                w == g && z == before
            }
            (Ok(()), Ok(r)) => {
                passed += 1;
                // the same 36 rewrites as on the clean list
                (r.fwd, r.back0, r.back16) == (12, 12, 12)
                    && attn.iter().all(|&x| {
                        let o = (x - ZONE) as usize;
                        z[o..o + 256] == z1[o..o + 256]
                    })
            }
            _ => false,
        };
        if ok {
            same += 1;
        } else {
            panic!("T528 FS-1: valoarea {val:#x} la {at:#x}: veche {want:?}, noua {got:?}");
        }
    }
    println!(
        "T528 FS-1 lista curata fara alte nume: {clean_others}; {n} stricaciuni: {same} la fel ca vechea cercetare ({refused} refuzate, {passed} trecute); {}",
        da(clean_others && same == n && refused > 0 && passed > 0)
    );
    assert!(clean_others && same == n && refused > 0 && passed > 0);
}

/// FS-2 (informative, prints only: the CI's machines and builds differ): one call on the night's list.
#[test]
fn t528b_fast_scan_time() {
    let b = plan_513().with_folded_p().unwrap();
    let after = up_mib(ARENA + plan_513().bytes());
    let sb = step(&b, after);
    let tb: Vec<(u64, Vec<u8>)> = tables(&sb).iter().map(|(v, x)| (*v, x.to_vec())).collect();
    let tbr: Vec<(u64, &[u8])> = tb.iter().map(|(v, x)| (*v, &x[..])).collect();
    let zbytes = fold::zone_bytes(6, 12, 512).unwrap();
    let zones: Vec<u64> = b.layers.iter().map(|l| l.p).collect();
    let n = 20;
    let t0 = std::time::Instant::now();
    let mut rep = None;
    for _ in 0..n {
        let mut z = sb.zone.clone();
        rep = Some(
            fold::finish_folded(
                &mut z, ZONE, &sb.list, &sb.shaped, sb.n_in, &sb.qmds, &tbr, &b, TODAY, FOLD,
            )
            .unwrap(),
        );
    }
    let new_ms = t0.elapsed().as_secs_f64() * 1e3 / f64::from(n);
    // the old scan alone, on the same words (the rest of the function is the same)
    let mut all: Vec<u64> = sb.shaped.iter().chain(&sb.qmds).copied().collect();
    all.sort_unstable();
    all.dedup();
    let t1 = std::time::Instant::now();
    let mut hits = 0;
    for _ in 0..n {
        for &x in &all {
            let (co, size) = cbuf_of(&sb.zone, x);
            hits += usize::from(
                naive_first(
                    std::hint::black_box(&sb.zone[co..co + size]),
                    &zones,
                    zbytes,
                )
                .is_some(),
            );
        }
        for (_, t) in &tb {
            hits += usize::from(naive_first(std::hint::black_box(t), &zones, zbytes).is_some());
        }
    }
    let old_scan_ms = t1.elapsed().as_secs_f64() * 1e3 / f64::from(n);
    println!(
        "T528 FS-2 finish_folded {new_ms:.3} ms pe lista (cercetarea veche singura {old_scan_ms:.3} ms; {hits} gasiri = p-ul propriu al celor 36 de lansari ale atentiei x {n}); {:?}; (CALCUL, procesorul acesta, nu workstation-ul)",
        rep
    );
}
