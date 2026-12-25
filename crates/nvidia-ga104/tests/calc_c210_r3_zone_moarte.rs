//! T517 (CALCUL, host only; `docs/C-210_R3_ZONE_MOARTE.md`): C-210 R-3, the "sure" part — `dlogits` and `dwide`
//! out of the night's arena (`Plan::with_dead_zones_out`) and the check of the final list (`dead_zones::check`).
//! The command list is T515's (= T473's 487 QMDs: batch 6, the default chain `--pas-q8`, v10 + head f16, `-wq -wqa
//! -cst -pmax`), built once for today's arena and once for the R-3 arena, with the zones after the arena at the same
//! address in both. Program addresses are made up; nothing here runs on (or simulates) the board. Predictions R3-1…R3-6
//! were written before this test (§2 of the note, commit f2fb153).

use gpu_compute::train::{self, AdamW, Recipe};
use nvidia_ga104::dead_zones::{self as dz, Violation};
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

/// `xent_o16`'s made-up address in this list (T515's `at(112)`).
const O16: u64 = at(112);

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

/// Today's address `x` → the R-3 arena's.
struct Map {
    base: u64,
    top: u64,
    dl: u64,
    ld: u64,
    dw: u64,
    lw: u64,
    guard: u64,
}

impl Map {
    fn of(a: &Plan, b: &Plan) -> Map {
        let d = b.dead_zones().unwrap();
        Map {
            base: a.base,
            top: a.base + a.bytes(),
            dl: a.dlogits,
            ld: d.dlogits_bytes,
            dw: a.dwide,
            lw: d.dwide_bytes,
            guard: d.guard,
        }
    }
    fn map(&self, x: u64) -> u64 {
        if x < self.base || x >= self.top {
            x
        } else if x >= self.dl && x < self.dl + self.ld {
            self.guard + (x - self.dl)
        } else if x >= self.dw && x < self.dw + self.lw {
            self.guard + self.ld + (x - self.dw)
        } else if x >= self.dw + self.lw {
            x - self.ld - self.lw
        } else if x >= self.dl + self.ld {
            x - self.ld
        } else {
            x
        }
    }
}

/// Compares two byte areas 8 bytes at a time: equal, or today's word mapped = R-3's word. Returns (words that
/// differ, words mapped into the guard window with their offsets).
fn same_up_to_map(a: &[u8], b: &[u8], m: &Map, what: &str) -> (usize, Vec<usize>) {
    assert_eq!(a.len(), b.len(), "{what}: alta lungime");
    let (mut moved, mut into) = (0usize, Vec::new());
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
            if y >= m.guard && y < m.guard + m.ld + m.lw {
                into.push(i);
            }
        }
        i += 8;
    }
    assert_eq!(a[i..], b[i..], "{what}: coada");
    (moved, into)
}

/// R3-1, R3-2, R3-3, R3-5.
#[test]
fn t517a_night_list_relocated_and_checked() {
    let a = plan_513();
    let b = plan_513().with_dead_zones_out(GUARD).unwrap();
    let d = b.dead_zones().unwrap();
    // R3-1
    let saved = a.bytes() - b.bytes();
    println!(
        "T517 R3-1 arena azi {:.4} MiB, cu R-3 {:.4} MiB: -{saved} octeti = {:.4} MiB (dlogits {} + dwide {}); fereastra {:#x} + {}",
        a.bytes() as f64 / MIB,
        b.bytes() as f64 / MIB,
        saved as f64 / MIB,
        d.dlogits_bytes,
        d.dwide_bytes,
        d.window().0,
        d.window().1
    );
    let r1 = saved == 239_075_840 && d.saved() == saved && b.dlogits == GUARD;
    // R3-2
    let after = up_mib(ARENA + a.bytes());
    let (sa, sb) = (step(&a, after), step(&b, after));
    let m = Map::of(&a, &b);
    assert_eq!(sa.qmds, sb.qmds, "aceleasi QMD-uri la aceleasi adrese");
    let progs_same = sa
        .qmds
        .iter()
        .all(|&x| prog_of(&sa.zone, x) == prog_of(&sb.zone, x));
    let (moved, into) = same_up_to_map(&sa.zone, &sb.zone, &m, "zona");
    let mut tmoved = 0;
    for ((ta, xa), (tb, xb)) in tables(&sa).into_iter().zip(tables(&sb)) {
        assert_eq!(ta, tb);
        let (k, inn) = same_up_to_map(xa, xb, &m, "tabel");
        assert!(inn.is_empty(), "un tabel ajunge in fereastra");
        tmoved += k;
    }
    // The only word mapped into the window: the error's cbuf + 0x38.
    let err = sa
        .qmds
        .iter()
        .position(|&x| prog_of(&sa.zone, x) == O16)
        .unwrap();
    let w = qmd_word(&sa.zone, sa.qmds[err]);
    let cva = u64::from(q::NVC6C0_QMDV03_00_CONSTANT_BUFFER_ADDR_LOWER(0).get(&w))
        | u64::from(q::NVC6C0_QMDV03_00_CONSTANT_BUFFER_ADDR_UPPER(0).get(&w)) << 32;
    let field = (cva - ZONE) as usize + dz::DLOGITS_FIELD;
    println!(
        "T517 R3-2 {} QMD-uri, programele la fel: {progs_same}; cuvinte mutate: zona {moved}, tabele {tmoved}; in fereastra: {:?} (campul erorii, QMD-ul {err}: {field:#x})",
        sa.qmds.len(),
        into
    );
    let mut dropped = Vec::new();
    for &o in &into {
        let mut hit = String::from("in nicio zona de QMD / cbuf a listei finale");
        for (k, &x) in sa.qmds.iter().enumerate() {
            let qo = (x - ZONE) as usize;
            let w = qmd_word(&sa.zone, x);
            let c = (u64::from(q::NVC6C0_QMDV03_00_CONSTANT_BUFFER_ADDR_LOWER(0).get(&w))
                | u64::from(q::NVC6C0_QMDV03_00_CONSTANT_BUFFER_ADDR_UPPER(0).get(&w)) << 32)
                - ZONE;
            let sz = (q::NVC6C0_QMDV03_00_CONSTANT_BUFFER_SIZE_SHIFTED4(0).get(&w) as u64) << 4;
            if o >= qo && o < qo + 256 {
                hit = format!("QMD {k} + {:#x}", o - qo);
            }
            if (o as u64) >= c && (o as u64) < c + sz {
                hit = format!(
                    "cbuf QMD {k} + {:#x} (program {:#x})",
                    o as u64 - c,
                    prog_of(&sa.zone, x)
                );
            }
        }
        // The copy `v10_xent16` dropped (its cbuf, `src` = dlogits at 0x700, then its QMD) stays in the zone, unsent.
        if o >= 0x700 {
            let qo = o - 0x700 + nvidia_ga104::f16_copy::CBUF_BYTES;
            if qo + 256 <= sa.zone.len() && prog_of(&sa.zone, ZONE + qo as u64) == at(93) {
                hit = format!(
                    "{hit}; = src-ul copiei f16 scoase de v10_xent16 (QMD-ul ei la {qo:#x}, f16_copy, netrimis)"
                );
                dropped.push(o);
            }
        }
        println!(
            "T517 R3-2 cuvantul de la {o:#x}: {hit}; azi {:#x}",
            u64::from_le_bytes(sa.zone[o..o + 8].try_into().unwrap())
        );
    }
    // The rule of R3-2 (written before): the only word in the window is the error's 0x38. At the letter: NO — the
    // dropped copy's cbuf is a second one (bytes in the zone no QMD of the final list points to). Kept as found.
    let r2 = sa.qmds.len() == 487 && progs_same && into == vec![field] && moved > 0;
    let r2_found = sa.qmds.len() == 487
        && progs_same
        && moved > 0
        && into.len() == 2
        && into[0] == field
        && dropped == vec![into[1]];
    // R3-3
    let scan = dz::check(&sb.zone, ZONE, &sb.qmds, &tables(&sb), &d, &[O16]);
    println!("T517 R3-3 check pe lista R-3: {scan:?}");
    let r3 = matches!(scan, Ok(s) if s.quiet == 1 && s.qmds == 487);
    // R3-5
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools/nak/out/");
    let reads = |p: &str| -> usize {
        let t = std::fs::read_to_string(format!("{root}{p}.sm86.txt")).unwrap();
        t.matches("c[0x0][0x38]").count() + t.matches("c[0x0][0x3c]").count()
    };
    let quiet: Vec<(&str, usize)> = ["xent_o16", "xent_r", "xent_r3", "xent_ko16"]
        .iter()
        .map(|p| (*p, reads(p)))
        .collect();
    let old = reads("xent");
    println!("T517 R3-5 citiri c[0x0][0x38..0x3f] in listari: {quiet:?}; xent: {old}");
    let r5 = quiet.iter().all(|x| x.1 == 0) && old > 0;
    println!(
        "T517 R3-1 {} | R3-2 {} | R3-3 {} | R3-5 {}",
        da(r1),
        da(r2),
        da(r3),
        da(r5)
    );
    println!(
        "T517 R3-2 la litera {}; gasit: mutarea pura + campul erorii + src-ul copiei netrimise = {}",
        da(r2),
        da(r2_found)
    );
    assert!(r1 && !r2 && r2_found && r3 && r5);
}

fn da(b: bool) -> &'static str {
    if b { "DA" } else { "NU" }
}

/// R3-4 and R3-6.
#[test]
fn t517b_refusals_and_resident() {
    let inputs: Vec<u32> = (0..6 * 512u32).map(|i| (i * 7919) % 16_384).collect();
    let plain = Plan::new_tiles3(train::M513, 6, 512, &inputs, ARENA).unwrap();
    let mut ok = Vec::new();
    ok.push((
        "fara with_fused_gelu",
        plain.clone().with_dead_zones_out(GUARD).is_err(),
    ));
    let f = plain.clone().with_fused_gelu();
    ok.push(("paza 0", f.clone().with_dead_zones_out(0).is_err()));
    ok.push((
        "paza nealiniata",
        f.clone().with_dead_zones_out(GUARD + 8).is_err(),
    ));
    ok.push((
        "fereastra peste arena",
        f.clone().with_dead_zones_out(ARENA + (1 << 20)).is_err(),
    ));
    ok.push((
        "fereastra care atinge arena de jos",
        f.clone().with_dead_zones_out(ARENA - (100 << 20)).is_err(),
    ));
    ok.push((
        "de doua ori",
        f.clone()
            .with_dead_zones_out(GUARD)
            .unwrap()
            .with_dead_zones_out(GUARD)
            .is_err(),
    ));
    // Session 505 (e25 R3-LEGAT-OS §2, small): `dwide` placed below `dlogits` → refused, not moved wrong.
    let mut swapped = f.clone();
    let (dl, lr) = (swapped.dlogits, swapped.loss_rows);
    let (dt, dw, dw2) = (swapped.dtmp, swapped.dwide, swapped.dwide2);
    swapped.dtmp = dl - (dw2 - dt) - 256;
    swapped.dwide = swapped.dtmp + (dw - dt);
    swapped.dwide2 = swapped.dtmp + (dw2 - dt);
    let order_ok = swapped.dwide2 < dl && lr > swapped.dtmp;
    ok.push((
        "dwide sub dlogits",
        order_ok && swapped.with_dead_zones_out(GUARD).is_err(),
    ));
    // check: the error not listed as quiet → refused at its 0x38; a table word in dwide → refused.
    let b = plan_513().with_dead_zones_out(GUARD).unwrap();
    let d = b.dead_zones().unwrap();
    let s = step(&b, up_mib(ARENA + plan_513().bytes()));
    let r = dz::check(&s.zone, ZONE, &s.qmds, &tables(&s), &d, &[]);
    println!(
        "T517 R3-4 fara programe tacute: {:?}",
        r.map_err(|v| v.line())
    );
    ok.push((
        "eroarea netacuta",
        matches!(r, Err(Violation::Qmd { at: 0x38, word, .. }) if word == GUARD),
    ));
    let mut bad_table = [0u8; 64];
    bad_table[16..24].copy_from_slice(&b.dwide.to_le_bytes());
    let r = dz::check(
        &s.zone,
        ZONE,
        &s.qmds,
        &[(0x1000, &bad_table[..])],
        &d,
        &[O16],
    );
    ok.push((
        "tabel cu dwide",
        matches!(r, Err(Violation::Table { at: 16, .. })),
    ));
    let r = dz::check(
        &s.zone,
        ZONE,
        &[ZONE + s.zone.len() as u64],
        &[],
        &d,
        &[O16],
    );
    ok.push((
        "QMD in afara zonei",
        matches!(r, Err(Violation::Outside { .. })),
    ));
    // R3-6: resident before or after.
    let r1 = f
        .clone()
        .resident()
        .unwrap()
        .with_dead_zones_out(GUARD)
        .unwrap();
    let r2 = f
        .clone()
        .with_dead_zones_out(GUARD)
        .unwrap()
        .resident()
        .unwrap();
    let r6 =
        r1 == r2 && r1.dead_zones() == f.clone().with_dead_zones_out(GUARD).unwrap().dead_zones();
    println!(
        "T517 R3-6 rezident inainte = dupa: {r6}; economia {:.4} MiB",
        (f.clone().resident().unwrap().bytes() - r1.bytes()) as f64 / MIB
    );
    for (w, b) in &ok {
        println!("T517 R3-4 {w}: {}", da(*b));
    }
    let r4 = ok.iter().all(|x| x.1);
    println!("T517 R3-4 {} | R3-6 {}", da(r4), da(r6));
    assert!(r4 && r6);
}
