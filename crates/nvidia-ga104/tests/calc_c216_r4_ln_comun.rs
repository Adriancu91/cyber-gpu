//! T543a–c (CALCUL, host only; `docs/C-216_R4_REFAC.md` §6, predictions R4-9, R4-10, R4-11, R4-14 pushed before this
//! file, `f7dd433`): C-216 (E) b R-4 step 3 — `Plan::with_ln_recompute` (`h1` / `h2` shared, rebuilt from LayerNorm) on
//! the night's #513 lot 6 plan (T517's: the default chain `--pas-q8`, v10 + head f16, `-wq -wqa -cst -pmax`): who names
//! `h1` / `h2` today, the arena, the list (22 `refacere:ln*` more, the rest a pure relocation), with step 2 on top in
//! either order, the night's 8-bit packing, the refusals. Program addresses are made up; nothing here runs on (or
//! simulates) the board.

use gpu_compute::train::{self, AdamW, Recipe};
use nvidia_ga104::mm_tc_v8 as t8;
use nvidia_ga104::q8_train as qt;
use nvidia_ga104::train_step::{self as ts, MixedLaunch, Plan, Prog};
use nvidia_ga104::{v10_head as vh, v10_step as vs, v10_xent_o16 as vo16, v10_xent16 as vx};
use nvidia_rm570::regs::qmd_v03_00 as q;

const VA: u64 = nvidia_ga104::mmu::VA_BASE;
const ZONE: u64 = VA + 0x20_0000;
const ARENA: u64 = VA + (1 << 30);
/// The guard window: far above everything the step maps (made up; on the board the OS picks an unmapped hole).
const GUARD: u64 = VA + (64 << 30);
const MIB: f64 = (1u64 << 20) as f64;

/// A made-up, aligned program address: slot `i` (the QMDs only carry it).
const fn at(i: u64) -> u64 {
    VA + 0x40_0000 + 0x2_0000 * i
}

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

/// Everything the step maps after the arena, as the OS lays it out (T473's order).
struct Areas {
    wq: qt::WqArea,
    dyx: qt::DyxArea,
    cst: qt::CstArea,
    pmax: qt::PmaxArea,
}

struct Step {
    zone: Vec<u8>,
    qmds: Vec<u64>,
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
        ts::Attn0Programs { tc: at(89), v4: 0 },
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
        areas: Areas {
            wq: a,
            dyx: d,
            cst: c,
            pmax: m,
        },
    }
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

fn da(b: bool) -> &'static str {
    if b { "DA" } else { "NU" }
}

/// Today's address → the step-3 arena's (layers 1 … L − 1's `h1` / `h2` zones out, into the shared ones).
struct Map {
    base: u64,
    top: u64,
    /// (start of a zone taken out, the shared zone it now is)
    gone: Vec<(u64, u64)>,
    zone: u64,
}

impl Map {
    fn of(a: &Plan, b: &Plan) -> Map {
        let mut gone: Vec<(u64, u64)> = a.layers[1..]
            .iter()
            .flat_map(|l| [(l.h1, b.layers[0].h1), (l.h2, b.layers[0].h2)])
            .collect();
        gone.sort_unstable();
        let zone = (4 * (6 * 512 * 768) as u64).div_ceil(256) * 256 + 256;
        Map {
            base: a.base,
            top: a.base + a.bytes(),
            gone,
            zone,
        }
    }
    fn map(&self, x: u64) -> u64 {
        if x < self.base || x > self.top {
            return x;
        }
        if let Some(&(s, t)) = self
            .gone
            .iter()
            .find(|&&(s, _)| x >= s && x < s + self.zone)
        {
            return t + (x - s);
        }
        x - self.zone * self.gone.iter().filter(|&&(s, _)| s < x).count() as u64
    }
}

fn map_numbers(s: &str, m: &Map) -> String {
    let mut out = String::new();
    let mut num = String::new();
    let flush = |num: &mut String, out: &mut String| {
        if !num.is_empty() {
            let v: u64 = num.parse().unwrap_or(0);
            if v >= m.base && v <= m.top {
                out.push_str(&m.map(v).to_string());
            } else {
                out.push_str(num);
            }
            num.clear();
        }
    };
    for ch in s.chars() {
        if ch.is_ascii_digit() {
            num.push(ch);
        } else {
            flush(&mut num, &mut out);
            out.push(ch);
        }
    }
    flush(&mut num, &mut out);
    out
}

/// One launch as text, its addresses mapped by `m` (`None` = as is).
fn canon(l: &MixedLaunch, m: Option<&Map>) -> String {
    let words = |x: &ts::Launch| -> String {
        let w: Vec<u64> = x
            .cbuf
            .chunks(8)
            .map(|c| {
                let v = u64::from_le_bytes(c.try_into().unwrap());
                match m {
                    Some(m) if v >= m.base && v <= m.top => m.map(v),
                    _ => v,
                }
            })
            .collect();
        format!("{:?} {:?} {} {:?} {:?}", x.prog, x.grid, x.tag, x.layer, w)
    };
    match l {
        MixedLaunch::Std(x) => format!("Std {}", words(x)),
        MixedLaunch::AttnTc(x) => format!("AttnTc {}", words(x)),
        MixedLaunch::Attn0Tc(x) => format!("Attn0Tc {}", words(x)),
        MixedLaunch::AttnFwdTc(x) => format!("AttnFwdTc {}", words(x)),
        other => {
            let s = format!("{other:?}");
            match m {
                Some(m) => map_numbers(&s, m),
                None => s,
            }
        }
    }
}

fn list(plan: &Plan) -> Vec<MixedLaunch> {
    let opt = AdamW::new(&[], 1e-3, 0.9, 0.999, 1e-8, 0.1);
    let l = plan
        .step_mixed(Recipe::AdamW513, &opt, 1, ts::LOSS_SCALE_513)
        .unwrap();
    ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(l).unwrap()).unwrap()).unwrap()
}

/// Every address a launch names (as T540 reads them): the 64-bit words from 0x28 of a plain launch's cbuf, the
/// operands of the tensor-core kinds.
fn named(l: &MixedLaunch) -> Vec<u64> {
    use MixedLaunch as M;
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

fn tag(l: &MixedLaunch) -> &'static str {
    use MixedLaunch as M;
    match l {
        M::Std(x) | M::AttnTc(x) | M::Attn0Tc(x) | M::AttnFwdTc(x) => x.tag,
        M::Tc { tag, .. }
        | M::TcGelu { tag, .. }
        | M::TcGeluFwd { tag, .. }
        | M::TcRes { tag, .. } => tag,
    }
}

fn layer_of(l: &MixedLaunch) -> Option<usize> {
    use MixedLaunch as M;
    match l {
        M::Std(x) | M::AttnTc(x) | M::Attn0Tc(x) | M::AttnFwdTc(x) => x.layer.map(|v| v as usize),
        M::Tc { layer, .. }
        | M::TcGelu { layer, .. }
        | M::TcGeluFwd { layer, .. }
        | M::TcRes { layer, .. } => layer.map(|v| v as usize),
    }
}

const H: u64 = 6 * 512 * 768 * 4;

fn is_rebuild(t: &str) -> bool {
    t == ts::TAG_LN1_RECOMPUTE || t == ts::TAG_LN2_RECOMPUTE
}

/// R4-9: who names each layer's `h1` / `h2` on today's night list.
#[test]
fn t543a_who_names_h1_h2_today() {
    let p = plan_513();
    let l = list(&p);
    let want1 = ["inainte:ln1", "inainte:qkv", "inapoi:qkv-dW"];
    let want2 = ["inainte:ln2", "inainte:fc+gelu", "inapoi:fc-dW"];
    let mut ok = true;
    for (k, w) in p.layers.iter().enumerate() {
        for (z, want) in [(w.h1, &want1), (w.h2, &want2)] {
            let who: Vec<&str> = l
                .iter()
                .filter(|x| named(x).iter().any(|&a| a >= z && a < z + H))
                .map(tag)
                .collect();
            if who != want[..] {
                println!("T543 R4-9 stratul {k}: {who:?}");
                ok = false;
            }
        }
    }
    let mut zones: Vec<u64> = p.layers.iter().flat_map(|w| [w.h1, w.h2]).collect();
    zones.sort_unstable();
    let disjoint = zones.windows(2).all(|w| w[0] + H <= w[1]);
    println!(
        "T543 R4-9 #513 lot 6: {} lansari, {} zone h de {} MiB; h1 numit exact de {want1:?}, h2 de {want2:?}: {ok}; disjuncte: {disjoint}",
        l.len(),
        zones.len(),
        H >> 20
    );
    let r9 = ok && disjoint;
    println!("T543 R4-9 {}", da(r9));
    assert!(r9, "R4-9");
}

/// R4-10 and R4-11.
#[test]
fn t543b_night_list_shared_h() {
    let a = plan_513();
    let b = plan_513().with_ln_recompute().unwrap();
    let saved = a.bytes() - b.bytes();
    let (s1, s2) = (b.layers[0].h1, b.layers[0].h2);
    let all_shared = b.layers.iter().all(|l| l.h1 == s1 && l.h2 == s2) && s1 != s2;
    let (la, lb) = (list(&a), list(&b));
    let m = Map::of(&a, &b);
    // the new launches: where, what (the cbuf of the layer's own forward LayerNorm, the same grid)
    let fwd_of = |l: usize, t: &str| -> Option<ts::Launch> {
        lb.iter().find_map(|x| match x {
            MixedLaunch::Std(s) if s.tag == t && s.layer == Some(l as _) => Some(s.clone()),
            _ => None,
        })
    };
    let mut new_ok = true;
    let mut seen = Vec::new();
    for (i, x) in lb.iter().enumerate() {
        if !is_rebuild(tag(x)) {
            continue;
        }
        let MixedLaunch::Std(g) = x else {
            new_ok = false;
            continue;
        };
        let l = g.layer.unwrap() as usize;
        seen.push((l, g.tag));
        let f = if g.tag == ts::TAG_LN2_RECOMPUTE {
            fwd_of(l, "inainte:ln2")
        } else {
            fwd_of(l, "inainte:ln1")
        };
        let same =
            matches!(&f, Some(f) if f.prog == g.prog && f.cbuf == g.cbuf && f.grid == g.grid);
        let place = if g.tag == ts::TAG_LN2_RECOMPUTE {
            matches!(lb.get(i + 1), Some(y) if tag(y) == ts::TAG_LN1_RECOMPUTE)
        } else {
            matches!(lb.get(i + 1), Some(y) if tag(y) == "inapoi:proj-dX+gelu")
                && matches!(lb.get(i.wrapping_sub(1)), Some(y) if tag(y) == ts::TAG_LN2_RECOMPUTE)
        };
        new_ok &= g.prog == Prog::LnFwd && same && place;
    }
    let want_seen: Vec<(usize, &str)> = (0..11)
        .rev()
        .flat_map(|l| [(l, ts::TAG_LN2_RECOMPUTE), (l, ts::TAG_LN1_RECOMPUTE)])
        .collect();
    let rest: Vec<&MixedLaunch> = lb.iter().filter(|x| !is_rebuild(tag(x))).collect();
    let mut differ = 0;
    if rest.len() == la.len() {
        for (x, y) in la.iter().zip(&rest) {
            if canon(x, Some(&m)) != canon(y, None) {
                if differ < 3 {
                    println!(
                        "T543 R4-10 diferit:\n  azi  {}\n  LN   {}",
                        canon(x, Some(&m)),
                        canon(y, None)
                    );
                }
                differ += 1;
            }
        }
    }
    let raw_differ = la
        .iter()
        .zip(&rest)
        .filter(|(x, y)| canon(x, None) != canon(y, None))
        .count();
    println!(
        "T543 R4-10 fara mutare ar diferi {raw_differ} din {} lansari",
        la.len()
    );
    assert!(raw_differ > 100);
    // step 2 on top, both orders
    let c = plan_513()
        .with_ln_recompute()
        .unwrap()
        .with_act_recompute()
        .unwrap();
    let d = plan_513()
        .with_act_recompute()
        .unwrap()
        .with_ln_recompute()
        .unwrap();
    let lc = list(&c);
    let both_ok = c == d
        && a.bytes() - c.bytes() == 622_862_592
        && lc.len() == 445
        && list(&d).len() == 445
        && c.launches_per_step_mixed(Recipe::AdamW513) == 445;
    // in the combined list: refacere:ln2, refacere:ln1, refacere:gelu, inapoi:proj-dX+gelu
    let order_both = lc.iter().enumerate().all(|(i, x)| {
        tag(x) != ts::TAG_LN1_RECOMPUTE
            || matches!(lc.get(i + 1), Some(y) if tag(y) == ts::TAG_ACT_RECOMPUTE)
    });
    println!(
        "T543 R4-10 arena azi {:.4} MiB, cu h1 / h2 comune {:.4} MiB: -{saved} octeti = {:.4} MiB (ln_shared {:?}); h comune pe toate straturile: {all_shared}; lansari {} -> {} (refaceri {}: {new_ok}); restul la fel dupa mutare: {differ} din {} diferite; launches_per_step_mixed {}; cu pasul 2 peste: arena -{} octeti, lista {}, cele doua ordini acelasi plan {}, ordinea ln2 / ln1 / gelu {order_both}",
        a.bytes() as f64 / MIB,
        b.bytes() as f64 / MIB,
        saved as f64 / MIB,
        b.ln_shared(),
        la.len(),
        lb.len(),
        seen.len(),
        la.len(),
        b.launches_per_step_mixed(Recipe::AdamW513),
        a.bytes() - c.bytes(),
        lc.len(),
        c == d
    );
    let r10 = saved == 207_623_680
        && b.ln_shared() == Some(saved)
        && all_shared
        && lb.len() == la.len() + 22
        && seen == want_seen
        && new_ok
        && rest.len() == la.len()
        && differ == 0
        && b.launches_per_step_mixed(Recipe::AdamW513)
            == a.launches_per_step_mixed(Recipe::AdamW513) + 22
        && both_ok
        && order_both;
    // R4-11: the night's packing
    let ln_prog = at(Prog::LnFwd.index() as u64);
    let count = |s: &Step, p: u64| s.qmds.iter().filter(|&&x| prog_of(&s.zone, x) == p).count();
    let sa = step(&a, up_mib(ARENA + a.bytes()));
    let mut r11 = true;
    for (name, pl, extra) in [("LN", &b, 22usize), ("LN + act", &c, 33)] {
        match std::panic::catch_unwind(|| step(pl, up_mib(ARENA + pl.bytes()))) {
            Ok(sb) => {
                let (na, nb) = (count(&sa, ln_prog), count(&sb, ln_prog));
                let (qa, qb) = (count(&sa, at(99)), count(&sb, at(99)));
                println!(
                    "T543 R4-11 lantul noptii ({name}): QMD-uri azi {} / {} ; ln_fwd azi {na} / {nb}; ln_fwd_q8 (inainte) azi {qa} / {qb}",
                    sa.qmds.len(),
                    sb.qmds.len()
                );
                r11 &= sb.qmds.len() == sa.qmds.len() + extra && nb == na + 22 && qa == qb;
            }
            Err(_) => {
                println!("T543 R4-11 lantul noptii a refuzat lista ({name})");
                r11 = false;
            }
        }
    }
    // the order on the mixed list: every backward launch of layer l naming a shared h comes after layer l's rebuild
    // (the last layer's before any rebuild)
    let mut order_ok = true;
    let mut readers = 0;
    let first_rebuild = lb.iter().position(|x| is_rebuild(tag(x))).unwrap();
    for (i, x) in lb.iter().enumerate() {
        let t = tag(x);
        if !t.starts_with("inapoi:") || is_rebuild(t) {
            continue;
        }
        if !named(x)
            .iter()
            .any(|&v| (v >= s1 && v < s1 + H) || (v >= s2 && v < s2 + H))
        {
            continue;
        }
        readers += 1;
        let l = layer_of(x).unwrap();
        if l == 11 {
            order_ok &= i < first_rebuild;
            continue;
        }
        let rb = lb
            .iter()
            .rposition(|y| tag(y) == ts::TAG_LN1_RECOMPUTE && layer_of(y) == Some(l))
            .unwrap();
        let next = lb
            .iter()
            .position(|y| tag(y) == ts::TAG_LN2_RECOMPUTE && layer_of(y) == Some(l.wrapping_sub(1)))
            .unwrap_or(lb.len());
        order_ok &= rb < i && i < next;
    }
    println!(
        "T543 R4-11 pe lista amestecata: {readers} lansari inapoi numesc un h comun, fiecare dupa refacerea stratului ei: {order_ok}"
    );
    r11 &= order_ok && readers == 24;
    println!("T543 R4-10 {} | R4-11 {}", da(r10), da(r11));
    assert!(r10, "R4-10");
    assert!(r11, "R4-11");
}

/// R4-14.
#[test]
fn t543c_refusals_and_resident() {
    let p = plan_513().with_ln_recompute().unwrap();
    let twice = p.clone().with_ln_recompute().is_err();
    let rc = plan_513()
        .with_recompute()
        .unwrap()
        .with_ln_recompute()
        .is_err();
    let rc_after = p.clone().with_recompute().is_err();
    let fl_after = p.clone().with_flash().is_err();
    let one = {
        let mut ar = train::M513;
        ar.layers = 1;
        let inputs: Vec<u32> = (0..6 * 512u32).map(|i| (i * 7919) % 16_384).collect();
        Plan::new_tiles3(ar, 6, 512, &inputs, ARENA)
            .unwrap()
            .with_ln_recompute()
            .is_err()
    };
    let patches = {
        let windows: Vec<u32> = (0..2 * 129u32 * 4).map(|i| (i * 7919) % 16_384).collect();
        Plan::new_patches_tiles3(train::M513, 2, 128, 4, &windows, ARENA)
            .unwrap()
            .with_ln_recompute()
            .is_err()
    };
    let r1 = plan_513().with_ln_recompute().unwrap().resident().unwrap();
    let r2 = plan_513().resident().unwrap().with_ln_recompute().unwrap();
    let res_ok = r1 == r2 && r1.ln_shared() == Some(207_623_680);
    let slots = r2.clone().with_batch_slots().unwrap();
    let slots_ok = slots.ln_shared() == Some(207_623_680);
    // R-3 and R-8 on top: the same plan in either order
    let e = plan_513()
        .with_ln_recompute()
        .unwrap()
        .with_dead_zones_out(GUARD)
        .unwrap();
    let f = plan_513()
        .with_dead_zones_out(GUARD)
        .unwrap()
        .with_ln_recompute()
        .unwrap();
    let r3_ok = e == f;
    println!(
        "T543 R4-14 refuzuri: a doua oara {twice}, pe recalculare {rc}, recalcularea dupa {rc_after}, flash dupa {fl_after}, un strat {one}, pe bucati {patches}; resident pastreaza: {res_ok}; cu doua locuri de lot: {slots_ok}; cu R-3 in ambele ordini acelasi plan: {r3_ok}"
    );
    let r14 = twice && rc && rc_after && fl_after && one && patches && res_ok && slots_ok && r3_ok;
    println!("T543 R4-14 {}", da(r14));
    assert!(r14, "R4-14");
}

/// R4-11 on the packed night list (a check beyond the written rule, as T542c): who names a shared `h` zone — in its
/// cbuf, or through a row of the `wq` / `dyx` / `cst` / `pmax` tables that holds a shared `h` address — in QMD order,
/// against the 22 `ln_fwd` rebuilds.
#[test]
fn t543d_packed_order_on_the_shared_h() {
    let b = plan_513().with_ln_recompute().unwrap();
    let s = step(&b, up_mib(ARENA + b.bytes()));
    let (s1, s2) = (b.layers[0].h1, b.layers[0].h2);
    let in_h = |v: u64| (v >= s1 && v < s1 + H) || (v >= s2 && v < s2 + H);
    let ln_prog = at(Prog::LnFwd.index() as u64);
    let a = &s.areas;
    let tables = [
        ("wq", a.wq.table, &a.wq.table_bytes[..]),
        ("dyx", a.dyx.base, &a.dyx.table_bytes[..]),
        ("cst", a.cst.base, &a.cst.table_bytes[..]),
        ("pmax", a.pmax.base, &a.pmax.table_bytes[..]),
    ];
    let hits: Vec<(u64, Vec<u64>)> = tables
        .iter()
        .map(|(name, base, t)| {
            let h: Vec<u64> = t
                .chunks(8)
                .enumerate()
                .filter(|(_, w)| w.len() == 8 && in_h(u64::from_le_bytes((*w).try_into().unwrap())))
                .map(|(i, _)| base + 8 * i as u64)
                .collect();
            println!("T543 tabelul {name}: {} cuvinte cu un h comun", h.len());
            (*base, h)
        })
        .collect();
    let mut seq = String::new();
    for &x in &s.qmds {
        if prog_of(&s.zone, x) == ln_prog {
            seq.push('R');
            continue;
        }
        let (c, sz) = cbuf_of(&s.zone, x);
        let words: Vec<u64> = s.zone[c..c + sz]
            .chunks(8)
            .filter(|w| w.len() == 8)
            .map(|w| u64::from_le_bytes(w.try_into().unwrap()))
            .collect();
        let direct = words.iter().any(|&v| in_h(v));
        let via = words.iter().any(|&v| {
            hits.iter()
                .any(|(_, h)| h.iter().any(|&o| o >= v && o < v + 512))
        });
        if direct {
            seq.push('h');
        } else if via {
            seq.push('t');
        }
    }
    println!(
        "T543 ordinea pe lista impachetata (R = refacere ln_fwd, h = numeste h in cbuf, t = printr-un tabel): {seq}"
    );
    // the rule of this extra check: the backward part (from the first R) is 11 groups "RR" + readers, the readers of
    // every group the same pattern as those of the last layer (before the first R) — nothing of one layer read after
    // the next layer's rebuild cannot be seen here, the mixed-list check (t543b) covers the layer of each reader.
    let first = seq.find('R').unwrap();
    let groups: Vec<&str> = seq[first..].split("RR").filter(|g| !g.is_empty()).collect();
    let tail_of_fwd = &seq[..first];
    let last_layer = tail_of_fwd.rsplit("hh").next().unwrap_or("");
    println!(
        "T543 grupuri dupa refaceri: {} {:?}; cititorii ultimului strat (dupa ultimul drum inainte): {last_layer:?}",
        groups.len(),
        groups
    );
    let ok = seq.matches('R').count() == 22
        && seq[first..].starts_with("RR")
        && groups.len() == 11
        && groups.iter().all(|g| *g == groups[0] && !g.is_empty());
    println!(
        "T543 R4-11 (verificare in plus) pe lista impachetata: {}",
        da(ok)
    );
    assert!(ok);
}
/// The constant buffer 0 of a QMD (address, bytes).
fn cbuf_of(zone: &[u8], qva: u64) -> (usize, usize) {
    let w = qmd_word(zone, qva);
    let c = (u64::from(q::NVC6C0_QMDV03_00_CONSTANT_BUFFER_ADDR_LOWER(0).get(&w))
        | u64::from(q::NVC6C0_QMDV03_00_CONSTANT_BUFFER_ADDR_UPPER(0).get(&w)) << 32)
        - ZONE;
    let sz = (q::NVC6C0_QMDV03_00_CONSTANT_BUFFER_SIZE_SHIFTED4(0).get(&w) as u64) << 4;
    (c as usize, sz as usize)
}
