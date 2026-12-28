//! T542a–b (CALCUL, host only; `docs/C-216_R4_REFAC.md` §3, predictions R4-4, R4-5, R4-8 pushed before this file,
//! `1761ff3`): C-216 (E) b R-4 step 2 — `Plan::with_act_recompute` on the night's #513 lot 6 plan (T517's: the default
//! chain `--pas-q8`, v10 + head f16, `-wq -wqa -cst -pmax`): the arena, the list (11 `refacere:gelu` more, the rest a
//! pure relocation), the night's 8-bit packing of the R-4 list, R-3 on top, the refusals. Program addresses are made
//! up; nothing here runs on (or simulates) the board.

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

/// Today's address → the R-4 arena's (layers 1 … L − 1's `act` zones out, into the shared one).
struct Map {
    base: u64,
    top: u64,
    gone: Vec<u64>,
    zone: u64,
    shared: u64,
}

impl Map {
    fn of(a: &Plan, b: &Plan) -> Map {
        let mut gone: Vec<u64> = a.layers[1..].iter().map(|l| l.act).collect();
        gone.sort_unstable();
        let zone = (4 * (6 * 512 * 3072) as u64).div_ceil(256) * 256 + 256;
        Map {
            base: a.base,
            top: a.base + a.bytes(),
            gone,
            zone,
            shared: b.layers[0].act,
        }
    }
    fn map(&self, x: u64) -> u64 {
        if x < self.base || x > self.top {
            return x;
        }
        if let Some(&s) = self.gone.iter().find(|&&s| x >= s && x < s + self.zone) {
            return self.shared + (x - s);
        }
        x - self.zone * self.gone.iter().filter(|&&s| s < x).count() as u64
    }
}

/// Every decimal number in `s` that is an address of today's arena, mapped.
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

fn rd(cb: &[u8; 0x100], at: usize) -> u64 {
    u64::from_le_bytes(cb[at..at + 8].try_into().unwrap())
}

fn list(plan: &Plan) -> Vec<MixedLaunch> {
    let opt = AdamW::new(&[], 1e-3, 0.9, 0.999, 1e-8, 0.1);
    let l = plan
        .step_mixed(Recipe::AdamW513, &opt, 1, ts::LOSS_SCALE_513)
        .unwrap();
    ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(l).unwrap()).unwrap()).unwrap()
}

/// R4-4 and R4-5.
#[test]
fn t542a_night_list_shared_act() {
    let a = plan_513();
    let b = plan_513().with_act_recompute().unwrap();
    let saved = a.bytes() - b.bytes();
    let shared = b.layers[0].act;
    let all_shared = b.layers.iter().all(|l| l.act == shared);
    let (la, lb) = (list(&a), list(&b));
    let m = Map::of(&a, &b);
    // the new launches: where, what
    let tag_of = |x: &MixedLaunch| -> &'static str {
        match x {
            MixedLaunch::Std(l)
            | MixedLaunch::AttnTc(l)
            | MixedLaunch::Attn0Tc(l)
            | MixedLaunch::AttnFwdTc(l) => l.tag,
            MixedLaunch::Tc { tag, .. }
            | MixedLaunch::TcGelu { tag, .. }
            | MixedLaunch::TcGeluFwd { tag, .. }
            | MixedLaunch::TcRes { tag, .. } => tag,
        }
    };
    let mut new_ok = true;
    let mut layers_seen = Vec::new();
    for (i, x) in lb.iter().enumerate() {
        if tag_of(x) != ts::TAG_ACT_RECOMPUTE {
            continue;
        }
        let MixedLaunch::Std(g) = x else {
            new_ok = false;
            continue;
        };
        let l = g.layer.unwrap() as usize;
        layers_seen.push(l);
        let n = 6 * 512 * 3072u64;
        let next_ok = matches!(lb.get(i + 1), Some(y) if tag_of(y) == "inapoi:proj-dX+gelu");
        new_ok &= g.prog == Prog::GeluTr
            && rd(&g.cbuf, 0x28) == b.layers[l].u
            && rd(&g.cbuf, 0x38) == shared
            && u64::from(u32::from_le_bytes(g.cbuf[0x40..0x44].try_into().unwrap())) == n
            && u32::from_le_bytes(g.cbuf[0x44..0x48].try_into().unwrap()) == 0
            && next_ok;
    }
    let rest: Vec<&MixedLaunch> = lb
        .iter()
        .filter(|x| tag_of(x) != ts::TAG_ACT_RECOMPUTE)
        .collect();
    let mut differ = 0;
    if rest.len() == la.len() {
        for (x, y) in la.iter().zip(&rest) {
            if canon(x, Some(&m)) != canon(y, None) {
                if differ < 3 {
                    println!(
                        "T542 R4-4 diferit:\n  azi  {}\n  R-4  {}",
                        canon(x, Some(&m)),
                        canon(y, None)
                    );
                }
                differ += 1;
            }
        }
    }
    // the map is needed: without it most launches differ (their addresses moved)
    let raw_differ = la
        .iter()
        .zip(&rest)
        .filter(|(x, y)| canon(x, None) != canon(y, None))
        .count();
    println!(
        "T542 R4-4 fara mutare ar diferi {raw_differ} din {} lansari",
        la.len()
    );
    assert!(raw_differ > 100);
    let want_layers: Vec<usize> = (0..11).rev().collect();
    println!(
        "T542 R4-4 arena azi {:.4} MiB, cu R-4 {:.4} MiB: -{saved} octeti = {:.4} MiB (act_shared {:?}); act comun pe toate cele 12 straturi: {all_shared}; lansari {} -> {} (refacere pe straturile {layers_seen:?}: {new_ok}); restul la fel dupa mutare: {} din {} diferite; launches_per_step_mixed {}",
        a.bytes() as f64 / MIB,
        b.bytes() as f64 / MIB,
        saved as f64 / MIB,
        b.act_shared(),
        la.len(),
        lb.len(),
        differ,
        la.len(),
        b.launches_per_step_mixed(Recipe::AdamW513)
    );
    let r4 = saved == 415_238_912
        && b.act_shared() == Some(saved)
        && all_shared
        && lb.len() == la.len() + 11
        && layers_seen == want_layers
        && new_ok
        && rest.len() == la.len()
        && differ == 0
        && b.launches_per_step_mixed(Recipe::AdamW513)
            == a.launches_per_step_mixed(Recipe::AdamW513) + 11;
    // R4-5: the night's packing
    let sa = step(&a, up_mib(ARENA + a.bytes()));
    let sb = std::panic::catch_unwind(|| step(&b, up_mib(ARENA + b.bytes())));
    let r5a = match &sb {
        Ok(sb) => {
            let gelu = at(Prog::GeluTr.index() as u64);
            let na = sa
                .qmds
                .iter()
                .filter(|&&x| prog_of(&sa.zone, x) == gelu)
                .count();
            let nb = sb
                .qmds
                .iter()
                .filter(|&&x| prog_of(&sb.zone, x) == gelu)
                .count();
            println!(
                "T542 R4-5 lantul noptii: QMD-uri azi {} / R-4 {}; gelu_tr azi {na} / R-4 {nb}",
                sa.qmds.len(),
                sb.qmds.len()
            );
            sb.qmds.len() == sa.qmds.len() + 11 && nb == na + 11
        }
        Err(_) => {
            println!("T542 R4-5 lantul noptii a refuzat lista R-4");
            false
        }
    };
    let c = plan_513().with_dead_zones_out(GUARD).unwrap();
    let d = plan_513()
        .with_act_recompute()
        .unwrap()
        .with_dead_zones_out(GUARD)
        .unwrap();
    let e = plan_513()
        .with_dead_zones_out(GUARD)
        .unwrap()
        .with_act_recompute()
        .unwrap();
    let r3_same = d.dead_zones().unwrap().saved() == c.dead_zones().unwrap().saved()
        && d.dead_zones().unwrap().saved() == 239_075_840
        && a.bytes() - d.bytes() == 415_238_912 + 239_075_840
        && d == e;
    println!(
        "T542 R4-5 cu R-3 dupa R-4: zona de paza {} octeti (azi {}); arena -{}; R-3 si R-4 in ambele ordini = acelasi plan: {}",
        d.dead_zones().unwrap().saved(),
        c.dead_zones().unwrap().saved(),
        a.bytes() - d.bytes(),
        d == e
    );
    let r5 = r5a && r3_same;
    println!("T542 R4-4 {} | R4-5 {}", da(r4), da(r5));
    assert!(r4, "R4-4");
    assert!(r5, "R4-5");
}

/// R4-8.
#[test]
fn t542b_refusals_and_resident() {
    let p = plan_513().with_act_recompute().unwrap();
    let twice = p.clone().with_act_recompute().is_err();
    let rc = plan_513()
        .with_recompute()
        .unwrap()
        .with_act_recompute()
        .is_err();
    let rc_after = p.clone().with_recompute().is_err();
    let fl_after = p.clone().with_flash().is_err();
    let one = {
        let mut ar = train::M513;
        ar.layers = 1;
        let inputs: Vec<u32> = (0..6 * 512u32).map(|i| (i * 7919) % 16_384).collect();
        Plan::new_tiles3(ar, 6, 512, &inputs, ARENA)
            .unwrap()
            .with_act_recompute()
            .is_err()
    };
    let patches = {
        let windows: Vec<u32> = (0..2 * 129u32 * 4).map(|i| (i * 7919) % 16_384).collect();
        Plan::new_patches_tiles3(train::M513, 2, 128, 4, &windows, ARENA)
            .unwrap()
            .with_act_recompute()
            .is_err()
    };
    // resident: the rebuilt arena keeps R-4 (= R-4 on the resident plan)
    let r1 = plan_513().with_act_recompute().unwrap().resident().unwrap();
    let r2 = plan_513().resident().unwrap().with_act_recompute().unwrap();
    let res_ok = r1 == r2 && r1.act_shared() == Some(415_238_912);
    let slots = r2.clone().with_batch_slots().unwrap();
    let slots_ok = slots.act_shared() == Some(415_238_912);
    println!(
        "T542 R4-8 refuzuri: a doua oara {twice}, pe recalculare {rc}, recalcularea dupa {rc_after}, flash dupa {fl_after}, un strat {one}, pe bucati {patches}; resident pastreaza R-4: {res_ok}; cu doua locuri de lot: {slots_ok}"
    );
    let r8 = twice && rc && rc_after && fl_after && one && patches && res_ok && slots_ok;
    println!("T542 R4-8 {}", da(r8));
    assert!(r8, "R4-8");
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

/// R4-5, the order on the packed night list: who names the shared `act` zone (8-byte words of the cbufs).
#[test]
fn t542c_packed_order_on_the_shared_act() {
    let b = plan_513().with_act_recompute().unwrap();
    let s = step(&b, up_mib(ARENA + b.bytes()));
    let (lo, hi) = (b.layers[0].act, b.layers[0].act + 6 * 512 * 3072 * 4);
    let gelu = at(Prog::GeluTr.index() as u64);
    let mut seq = Vec::new();
    for &x in &s.qmds {
        let (c, sz) = cbuf_of(&s.zone, x);
        let names = s.zone[c..c + sz]
            .chunks(8)
            .filter(|w| w.len() == 8)
            .any(|w| {
                let v = u64::from_le_bytes(w.try_into().unwrap());
                v >= lo && v < hi
            });
        if names {
            let p = prog_of(&s.zone, x);
            seq.push(if p == gelu {
                'R'
            } else {
                ((p - at(0)) / 0x2_0000) as u8 as char
            });
        }
    }
    let txt: String = seq
        .iter()
        .map(|&c| {
            if c == 'R' {
                "R".to_string()
            } else {
                format!("[{}]", c as u32)
            }
        })
        .collect::<Vec<_>>()
        .join(" ");
    println!(
        "T542 R4-5 ordinea celor care numesc act-ul comun (R = refacere, [k] = programul at(k)): {txt}"
    );
    let rs = seq.iter().filter(|&&c| c == 'R').count();
    println!(
        "T542 R4-5 numesc act in cbuf: {} QMD-uri, R {rs}",
        seq.len()
    );
    let a = &s.areas;
    for (name, base, t) in [
        ("wq", a.wq.table, &a.wq.table_bytes[..]),
        ("dyx", a.dyx.base, &a.dyx.table_bytes[..]),
        ("cst", a.cst.base, &a.cst.table_bytes[..]),
        ("pmax", a.pmax.base, &a.pmax.table_bytes[..]),
    ] {
        let hits: Vec<usize> = t
            .chunks(8)
            .enumerate()
            .filter(|(_, w)| {
                w.len() == 8 && {
                    let v = u64::from_le_bytes((*w).try_into().unwrap());
                    v >= lo && v < hi
                }
            })
            .map(|(i, _)| 8 * i)
            .collect();
        println!(
            "T542 tabelul {name} ({base:#x}, {} B): cuvinte in act-ul comun la {hits:?}",
            t.len()
        );
    }
    // who reads the dyx / pmax rows that hold the shared act, in list order (R = refacere of layer l)
    let rows = |base: u64, len: usize, x: u64| -> Option<u64> {
        let (c, sz) = cbuf_of(&s.zone, x);
        s.zone[c..c + sz]
            .chunks(8)
            .filter(|w| w.len() == 8)
            .find_map(|w| {
                let v = u64::from_le_bytes(w.try_into().unwrap());
                (v >= base && v < base + len as u64).then_some(v - base)
            })
    };
    let mut order = Vec::new();
    for &x in &s.qmds {
        let p = prog_of(&s.zone, x);
        if p == gelu {
            order.push("R".to_string());
        } else if let Some(o) = rows(a.dyx.base, a.dyx.table_bytes.len(), x) {
            if (o % 512) <= 64 && (o / 512) < 12 {
                order.push(format!("D{}+{}", o / 512, o % 512));
            }
        } else if let Some(o) = rows(a.pmax.base, a.pmax.table_bytes.len(), x) {
            order.push(format!("P+{o}"));
        }
    }
    println!(
        "T542 ordinea R / D(rand dyx) / P(pmax): {}",
        order.join(" ")
    );
    // In the night's chain the backward pass reads the f32 `act` only through the tables: pmax row 0 (the last layer,
    // before any refacere) and dyx rows 1 … 11. The rule of this extra check: the i-th R is followed by readers of dyx
    // row i only, until the next R; nothing reads dyx row k before the k-th R.
    let mut ok = rs == 11;
    let mut r = 0usize;
    for t in &order {
        if t == "R" {
            r += 1;
        } else if let Some(k) = t.strip_prefix('D') {
            let row: usize = k.split('+').next().unwrap().parse().unwrap();
            ok &= row == r && r >= 1;
        }
    }
    ok &= r == 11 && order.iter().filter(|t| t.starts_with('D')).count() == 33;
    println!(
        "T542 R4-5 (verificare in plus) fiecare rand dyx cu act e citit dupa refacerea lui: {}",
        da(ok)
    );
    assert!(ok);
}
