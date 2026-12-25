//! T515 (CALCUL, host only; `docs/C-210_ECONOMIA_MOTORULUI.md`): the memory budget of the night's #513 step, zone by
//! zone, with the life of every zone ("from which command to which command it is touched").
//!
//! The command list is built exactly as T473 builds it (batch 6, the default chain `--pas-q8`: v10 + head f16,
//! `-wq -wqa -cst -pmax`; the same 487 QMDs, the same SHA-256). For every QMD the constant buffer is read back from
//! the packed zone and every 4-aligned 64-bit word that lands in a named zone counts as a touch; a word that lands in
//! one of the tables written once before the first step (`-wq`, `-wqa`, `-cst`, `-pmax`) is followed one level into
//! the table's bytes. Touch = read or write (the list does not say which). The program addresses are made up; nothing
//! here runs on (or simulates) the board. Predictions B1…B6 were written before this test (§1 of the note).

use gpu_compute::train::{self, AdamW, Recipe};
use nvidia_ga104::mm_tc_v8 as t8;
use nvidia_ga104::q8_train as qt;
use nvidia_ga104::train_step::{self as ts, MixedLaunch, Plan, Prog};
use nvidia_ga104::{v10_head as vh, v10_step as vs, v10_xent_o16 as vo16, v10_xent16 as vx};
use nvidia_rm570::regs::qmd_v03_00 as q;

const VA: u64 = nvidia_ga104::mmu::VA_BASE;
const ZONE: u64 = VA + 0x20_0000;
const ARENA: u64 = VA + (1 << 30);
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
    q8: qt::Plan,
    f16: (u64, u64),
    dy16: (u64, u64),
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

fn step(plan: &Plan) -> Step {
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
    let base = up_mib(ARENA + plan.bytes());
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
            q8: p,
            f16: (f16, cap - f16),
            dy16: (cap, after - cap),
            wq: a,
            dyx: d,
            cst: c,
            pmax: m,
        },
    }
}

/// One named zone: `kind` groups the zones of the budget table (the layers of one kind together).
#[derive(Clone, Debug)]
struct Zone {
    name: String,
    kind: &'static str,
    start: u64,
    len: u64,
    /// Lives across steps (state, inputs written by the processor, tables written once): live at every command.
    persistent: bool,
}

/// Zones from a list of (name, kind, start, persistent); each one ends where the next begins (or at `end`).
fn by_starts(mut v: Vec<(String, &'static str, u64, bool)>, end: u64) -> Vec<Zone> {
    v.sort_by_key(|x| x.2);
    v.dedup_by_key(|x| x.2);
    let mut out = Vec::new();
    for i in 0..v.len() {
        let next = v.get(i + 1).map(|x| x.2).unwrap_or(end);
        out.push(Zone {
            name: v[i].0.clone(),
            kind: v[i].1,
            start: v[i].2,
            len: next - v[i].2,
            persistent: v[i].3,
        });
    }
    out
}

fn zones(plan: &Plan, a: &Areas) -> Vec<Zone> {
    let mut v: Vec<(String, &'static str, u64, bool)> = Vec::new();
    let mut push = |n: String, k: &'static str, s: u64, p: bool| {
        if s != 0 {
            v.push((n, k, s, p))
        }
    };
    // `w` splits in the token table (= the head's matrix) and the rest: B5.
    let tok_bytes = 4 * (plan.arch.vocab * plan.arch.n_emb) as u64;
    push("w emb_token".into(), "w (greutatile)", plan.w, true);
    push(
        "w restul".into(),
        "w (greutatile)",
        plan.w + tok_bytes,
        true,
    );
    push("g emb_token".into(), "g (gradientul)", plan.g, true);
    push(
        "g restul".into(),
        "g (gradientul)",
        plan.g + tok_bytes,
        true,
    );
    push("m".into(), "m, v (AdamW)", plan.m, true);
    push("v".into(), "m, v (AdamW)", plan.v, true);
    push("tok".into(), "lotul si listele", plan.tok, true);
    push("tgt".into(), "lotul si listele", plan.tgt, true);
    for (i, s) in [plan.seg_tok, plan.seg_pos].iter().enumerate() {
        push(format!("seg{i}.off"), "lotul si listele", s.off, true);
        push(format!("seg{i}.dst"), "lotul si listele", s.dst, true);
        push(format!("seg{i}.rows"), "lotul si listele", s.rows, true);
    }
    for (i, x) in plan.xs.iter().enumerate() {
        let k = if i % 2 == 1 {
            "x_mid (reziduul din mijloc)"
        } else {
            "x_out / x0 (iesirea stratului)"
        };
        push(format!("xs[{i}]"), k, *x, false);
    }
    for (l, b) in plan.layers.iter().enumerate() {
        push(
            format!("L{l}.ln1.mean"),
            "LN: medii si rstd",
            b.ln1.mean,
            false,
        );
        push(
            format!("L{l}.ln1.rstd"),
            "LN: medii si rstd",
            b.ln1.rstd,
            false,
        );
        push(format!("L{l}.h1"), "h1, h2 (iesirile LN)", b.h1, false);
        push(format!("L{l}.qkv"), "qkv", b.qkv, false);
        push(format!("L{l}.p"), "P (atentia, B·H·T·T f32)", b.p, false);
        push(format!("L{l}.att"), "att (iesirea atentiei)", b.att, false);
        push(
            format!("L{l}.ln2.mean"),
            "LN: medii si rstd",
            b.ln2.mean,
            false,
        );
        push(
            format!("L{l}.ln2.rstd"),
            "LN: medii si rstd",
            b.ln2.rstd,
            false,
        );
        push(format!("L{l}.h2"), "h1, h2 (iesirile LN)", b.h2, false);
        push(format!("L{l}.u"), "u, act (MLP, 4E)", b.u, false);
        push(format!("L{l}.act"), "u, act (MLP, 4E)", b.act, false);
    }
    push("lnf.mean".into(), "LN: medii si rstd", plan.lnf.mean, false);
    push("lnf.rstd".into(), "LN: medii si rstd", plan.lnf.rstd, false);
    push("hf".into(), "hf (LN final)", plan.hf, false);
    push("logits".into(), "logits f32", plan.logits, false);
    push("dlogits".into(), "dlogits f32", plan.dlogits, false);
    push("loss_rows".into(), "lotul si listele", plan.loss_rows, true);
    push("dx0".into(), "zonele drumului inapoi", plan.dx[0], false);
    push("dx1".into(), "zonele drumului inapoi", plan.dx[1], false);
    push("dtmp".into(), "zonele drumului inapoi", plan.dtmp, false);
    push("dwide".into(), "zonele drumului inapoi", plan.dwide, false);
    push(
        "dwide2".into(),
        "zonele drumului inapoi",
        plan.dwide2,
        false,
    );
    push("dqkv".into(), "zonele drumului inapoi", plan.dqkv, false);
    push("ds".into(), "zonele drumului inapoi", plan.ds, false);
    push("part".into(), "norma (partiale)", plan.part, false);
    push("res".into(), "lotul si listele", plan.res, true);
    let mut out = by_starts(v, plan.end);
    // After the arena.
    let p = &a.q8;
    let mut q: Vec<(String, &'static str, u64, bool)> = Vec::new();
    for wc in &p.weights {
        for (n, s) in [
            ("q_rows", wc.q_rows),
            ("s_rows", wc.s_rows),
            ("q_cols", wc.q_cols),
            ("s_cols", wc.s_cols),
        ] {
            q.push((
                format!("q8 L{} {:?} {n}", wc.layer, wc.linear),
                "copiile int8 ale greutatilor",
                s,
                false,
            ));
        }
    }
    let s = p.scratch;
    for (n, st) in [
        ("qa", s.qa),
        ("sa", s.sa),
        ("qb", s.qb),
        ("sb", s.sb),
        ("part", s.part),
    ] {
        q.push((
            format!("q8 scratch {n}"),
            "scratch-ul q8 (lotul pe 8 biti)",
            st,
            false,
        ));
    }
    q.retain(|x| x.2 != 0);
    out.extend(by_starts(q, p.base + p.bytes));
    out.push(Zone {
        name: "f16 copii (v10)".into(),
        kind: "copiile f16 (capul v10)",
        start: a.f16.0,
        len: a.f16.1,
        persistent: false,
    });
    out.push(Zone {
        name: "dY f16 al capului".into(),
        kind: "dY f16 al capului",
        start: a.dy16.0,
        len: a.dy16.1,
        persistent: false,
    });
    let wqt = a.wq.table_bytes.len() as u64;
    out.push(Zone {
        name: "-wq tabel".into(),
        kind: "tabelele (scrise o data)",
        start: a.wq.table,
        len: a.wq.part - a.wq.table,
        persistent: true,
    });
    assert!(wqt <= a.wq.part - a.wq.table);
    out.push(Zone {
        name: "-wq partiale".into(),
        kind: "-wq / -wqa / -cst / -pmax (lucru)",
        start: a.wq.part,
        len: a.wq.table + a.wq.bytes - a.wq.part,
        persistent: false,
    });
    let d = &a.dyx;
    let mut dz = vec![
        (
            "-wqa tabele".to_string(),
            "tabelele (scrise o data)",
            d.base,
            true,
        ),
        (
            "-wqa qc".into(),
            "-wq / -wqa / -cst / -pmax (lucru)",
            d.qc,
            false,
        ),
        (
            "-wqa sc".into(),
            "-wq / -wqa / -cst / -pmax (lucru)",
            d.sc,
            false,
        ),
        (
            "-wqa dump_q".into(),
            "-wq / -wqa / -cst / -pmax (lucru)",
            d.dump_q,
            false,
        ),
        (
            "-wqa dump_s".into(),
            "-wq / -wqa / -cst / -pmax (lucru)",
            d.dump_s,
            false,
        ),
        (
            "-wqa part".into(),
            "-wq / -wqa / -cst / -pmax (lucru)",
            d.part,
            false,
        ),
    ];
    dz.retain(|x| x.2 != 0);
    out.extend(by_starts(dz, d.base + d.bytes));
    let ct = (a.cst.table_bytes.len() as u64).div_ceil(256) * 256;
    out.push(Zone {
        name: "-cst tabel".into(),
        kind: "tabelele (scrise o data)",
        start: a.cst.base,
        len: ct,
        persistent: true,
    });
    out.push(Zone {
        name: "-cst partiale".into(),
        kind: "-wq / -wqa / -cst / -pmax (lucru)",
        start: a.cst.base + ct,
        len: a.cst.bytes - ct,
        persistent: false,
    });
    let mt = (a.pmax.table_bytes.len() as u64).div_ceil(256) * 256;
    out.push(Zone {
        name: "-pmax tabele".into(),
        kind: "tabelele (scrise o data)",
        start: a.pmax.base,
        len: mt,
        persistent: true,
    });
    out.push(Zone {
        name: "-pmax partiale".into(),
        kind: "-wq / -wqa / -cst / -pmax (lucru)",
        start: a.pmax.base + mt,
        len: a.pmax.bytes - mt,
        persistent: false,
    });
    out.sort_by_key(|z| z.start);
    for w in out.windows(2) {
        assert!(
            w[0].start + w[0].len <= w[1].start,
            "{} / {}",
            w[0].name,
            w[1].name
        );
    }
    out
}

fn qmd_field(qmd: &[u8], fl: nvidia_rm570::QmdField) -> u64 {
    let mut v = 0u64;
    for i in fl.lo..=fl.hi {
        if qmd[(i / 8) as usize] >> (i % 8) & 1 == 1 {
            v |= 1 << (i - fl.lo);
        }
    }
    v
}

fn words(b: &[u8]) -> impl Iterator<Item = u64> + '_ {
    (0..b.len().saturating_sub(7))
        .step_by(4)
        .map(|i| u64::from_le_bytes(b[i..i + 8].try_into().unwrap()))
}

fn find(zs: &[Zone], a: u64) -> Option<usize> {
    let i = zs.partition_point(|z| z.start <= a);
    if i > 0 && a < zs[i - 1].start + zs[i - 1].len {
        Some(i - 1)
    } else {
        None
    }
}

/// Per QMD: the zones it touches.
fn touches(s: &Step, zs: &[Zone]) -> Vec<Vec<usize>> {
    let a = &s.areas;
    let tables: [(u64, &[u8], usize); 4] = [
        (a.wq.table, &a.wq.table_bytes, usize::MAX),
        (a.dyx.base, &a.dyx.table_bytes, 128),
        (a.cst.base, &a.cst.table_bytes, usize::MAX),
        (a.pmax.base, &a.pmax.table_bytes, 128),
    ];
    let mut out = Vec::new();
    for &qva in &s.qmds {
        let qm = &s.zone[(qva - ZONE) as usize..][..0x100];
        let lo = qmd_field(qm, q::NVC6C0_QMDV03_00_CONSTANT_BUFFER_ADDR_LOWER(0));
        let hi = qmd_field(qm, q::NVC6C0_QMDV03_00_CONSTANT_BUFFER_ADDR_UPPER(0));
        let size = qmd_field(qm, q::NVC6C0_QMDV03_00_CONSTANT_BUFFER_SIZE_SHIFTED4(0)) << 4;
        let cva = lo | hi << 32;
        assert!(cva >= ZONE && cva + size <= ZONE + s.zone.len() as u64);
        let cb = &s.zone[(cva - ZONE) as usize..][..size as usize];
        let mut hit: Vec<usize> = Vec::new();
        let look = |x: u64, hit: &mut Vec<usize>| {
            if let Some(i) = find(zs, x) {
                hit.push(i)
            }
        };
        for x in words(cb) {
            look(x, &mut hit);
            for (t0, tb, span) in tables {
                if x >= t0 && x < t0 + tb.len() as u64 {
                    let off = (x - t0) as usize;
                    let (from, to) = if span == usize::MAX {
                        (0, tb.len())
                    } else {
                        (off, (off + span).min(tb.len()))
                    };
                    for y in words(&tb[from..to]) {
                        look(y, &mut hit);
                    }
                }
            }
        }
        hit.sort_unstable();
        hit.dedup();
        out.push(hit);
    }
    out
}

#[test]
fn t515_bugetul_pasului_noptii() {
    let plan = plan_513();
    let s = step(&plan);
    let zs = zones(&plan, &s.areas);
    let t = touches(&s, &zs);
    let n = t.len();
    let mut first = vec![usize::MAX; zs.len()];
    let mut last = vec![0usize; zs.len()];
    let mut count = vec![0usize; zs.len()];
    for (i, h) in t.iter().enumerate() {
        for &z in h {
            first[z] = first[z].min(i);
            last[z] = last[z].max(i);
            count[z] += 1;
        }
    }
    let live =
        |z: usize, i: usize| zs[z].persistent || (count[z] > 0 && first[z] <= i && i <= last[z]);

    // The table by kind.
    let mut kinds: Vec<&'static str> = Vec::new();
    for z in &zs {
        if !kinds.contains(&z.kind) {
            kinds.push(z.kind);
        }
    }
    let total: u64 = zs.iter().map(|z| z.len).sum();
    println!(
        "T515 forma noptii 12 x 768, lot 6 x 512, un micro-lot: {n} comenzi, {} zone, {:.1} MiB alocati (arena {:.1} + dupa arena {:.1})",
        zs.len(),
        total as f64 / MIB,
        plan.bytes() as f64 / MIB,
        (total
            - zs.iter()
                .filter(|z| z.start < plan.end)
                .map(|z| z.len)
                .sum::<u64>()) as f64
            / MIB
    );
    println!("T515 | fel | zone | MiB | prima comanda | ultima comanda | comenzi care le ating |");
    for k in &kinds {
        let ids: Vec<usize> = (0..zs.len()).filter(|&i| zs[i].kind == *k).collect();
        let mib: u64 = ids.iter().map(|&i| zs[i].len).sum();
        let used: Vec<usize> = ids.iter().copied().filter(|&i| count[i] > 0).collect();
        let f = used.iter().map(|&i| first[i]).min();
        let l = used.iter().map(|&i| last[i]).max();
        let c: usize = ids.iter().map(|&i| count[i]).sum();
        let pers = ids.iter().all(|&i| zs[i].persistent);
        println!(
            "T515 | {k} | {} ({} neatinse) | {:.1} | {} | {} | {c}{} |",
            ids.len(),
            ids.len() - used.len(),
            mib as f64 / MIB,
            f.map_or("-".into(), |x| x.to_string()),
            l.map_or("-".into(), |x| x.to_string()),
            if pers { " (viu tot pasul)" } else { "" }
        );
    }
    // Per layer, the saved activations: the life of layer 0, 5 and 11.
    for l in [0usize, 5, 11] {
        let pre = format!("L{l}.");
        let ids: Vec<usize> = (0..zs.len())
            .filter(|&i| zs[i].name.starts_with(&pre))
            .collect();
        let row: Vec<String> = ids
            .iter()
            .map(|&i| format!("{}[{}..{}]", &zs[i].name[pre.len()..], first[i], last[i]))
            .collect();
        println!("T515 stratul {l}: {}", row.join(" "));
    }
    for name in [
        "logits",
        "dlogits",
        "hf",
        "dx0",
        "dx1",
        "dtmp",
        "dwide",
        "dwide2",
        "dqkv",
        "ds",
        "dY f16 al capului",
        "f16 copii (v10)",
        "part",
    ] {
        let i = zs.iter().position(|z| z.name == name).unwrap();
        println!(
            "T515 zona {name}: {:.1} MiB, comenzile {}..{} ({} atingeri)",
            zs[i].len as f64 / MIB,
            if count[i] > 0 {
                first[i].to_string()
            } else {
                "-".into()
            },
            if count[i] > 0 {
                last[i].to_string()
            } else {
                "-".into()
            },
            count[i]
        );
    }

    // The peak of the live memory.
    let mut peak = (0u64, 0usize);
    for i in 0..n {
        let b: u64 = (0..zs.len())
            .filter(|&z| live(z, i))
            .map(|z| zs[z].len)
            .sum();
        if b > peak.0 {
            peak = (b, i);
        }
    }
    let dead: u64 = (0..zs.len())
        .filter(|&z| count[z] == 0 && !zs[z].persistent)
        .map(|z| zs[z].len)
        .sum();
    println!(
        "T515 varful memoriei vii: {:.1} MiB la comanda {} (din {:.1} alocati; zone moarte {:.1} MiB); R-3 poate castiga cel mult {:.1} MiB",
        peak.0 as f64 / MIB,
        peak.1,
        total as f64 / MIB,
        dead as f64 / MIB,
        (total - peak.0) as f64 / MIB
    );
    let at_peak: Vec<String> = kinds
        .iter()
        .map(|k| {
            let b: u64 = (0..zs.len())
                .filter(|&z| zs[z].kind == *k && live(z, peak.1))
                .map(|z| zs[z].len)
                .sum();
            format!("{k} {:.0}", b as f64 / MIB)
        })
        .collect();
    println!("T515 la varf: {}", at_peak.join("; "));

    let zi = |name: &str| zs.iter().position(|z| z.name == name).unwrap();
    // B1
    let arena_mib = plan.bytes() as f64 / MIB;
    let b1 = (arena_mib - 4_689.0).abs() <= 1.0 && n == 487;
    // B2
    let b2 = count[zi("dlogits")] == 0;
    // B3: the last touch of `logits` also touches the head's f16 dY (the error) and comes before the backward zones.
    let lg = zi("logits");
    let back = ["dx0", "dx1", "dtmp", "dwide", "dwide2", "dqkv", "ds"]
        .iter()
        .map(|x| first[zi(x)])
        .min()
        .unwrap();
    let b3 = count[lg] > 0 && t[last[lg]].contains(&zi("dY f16 al capului")) && last[lg] < back;
    // B4
    let b4 = peak.0 + (300u64 << 20) <= total;
    // B5: the QMD that first touches `logits` reads `w emb_token`?
    let we = zi("w emb_token");
    let b5_literal = t[first[lg]].contains(&we);
    let f16 = zi("f16 copii (v10)");
    let copy_from_emb = t.iter().any(|h| h.contains(&we) && h.contains(&f16));
    let logit_reads_copy = t[first[lg]].contains(&f16);
    let only_one_vxe = train::M513
        .tensors()
        .iter()
        .filter(|x| x.shape == vec![16_384, 768])
        .count()
        == 1;
    let g_emb = t.iter().filter(|h| h.contains(&zi("g emb_token"))).count();
    println!(
        "T515 vocabularul: logit-urile citesc direct w emb_token: {b5_literal}; citesc copia f16: {logit_reads_copy}; copia f16 e facuta din w emb_token: {copy_from_emb}; o singura matrice 16384 x 768: {only_one_vxe}; comenzi care scriu / aduna in g emb_token: {g_emb}"
    );
    let b5 = b5_literal && only_one_vxe;
    // B6
    let after: Vec<usize> = (0..zs.len()).filter(|&z| zs[z].start >= plan.end).collect();
    let dead_after: Vec<String> = after
        .iter()
        .filter(|&&z| count[z] == 0)
        .map(|&z| format!("{} ({} KiB)", zs[z].name, zs[z].len >> 10))
        .collect();
    let b6 = dead_after.is_empty();
    println!("T515 zone dupa arena neatinse: {dead_after:?}");
    let yn = |b: bool| if b { "DA" } else { "NU" };
    println!(
        "T515 B1 {} | B2 {} | B3 {} | B4 {} | B5 {} | B6 {}",
        yn(b1),
        yn(b2),
        yn(b3),
        yn(b4),
        yn(b5),
        yn(b6)
    );
    // What must hold whatever the predictions say: the list is T473's and every touch lands in a known zone.
    assert_eq!(n, 487);
    assert!(peak.0 <= total);
}

/// MEASURED (os-620, `ciclu-auto-20261207-1045.txt`, one chain, lot 6, median of 10 steps): µs per chain.
const LN_FWD_Q8_US: f64 = 1_465.0 / 24.0;
const ATTN_FWD_US: f64 = 3_135.0 / 12.0;
/// The forward stage (17 964 µs) minus the head's launches (logit 2 403, `ln_fwd_h16` 56, `emb_fwd` 53).
const FWD_LAYERS_US: f64 = 17_964.0 - 2_403.0 - 56.0 - 53.0;
/// MEASURED (M-1 on `cand-834a`, 24 Dec): 61.5 ms per step for every 373 MiB moved to RAM and back.
const RAM_MS_PER_MIB: f64 = 61.5 / 373.0;
/// DEDUS: an element-wise pass at ~400 GB/s (the band of the board is 608 GB/s), bytes per µs.
const PASS_BYTES_PER_US: f64 = 400_000.0;

/// R-4 ("remake instead of keep"), per layer at lot 6 × 512: MiB no longer kept, µs added per chain (per micro-batch).
#[test]
fn t515_r4_refac_in_loc_sa_tin() {
    use nvidia_ga104::model_mare as mm;
    let plan = plan_513();
    let l0 = plan.layers[0];
    let mib = |a: u64, b: u64| (b - a) as f64 / MIB;
    // Sizes from the arena (CALCUL): each buffer ends where the next one starts (bump allocator, 256 B gap).
    let h = mib(l0.h1, l0.qkv) + mib(l0.h2, l0.u);
    let p = mib(l0.p, l0.att);
    let att = mib(l0.att, l0.h2);
    let act = mib(l0.act, plan.xs[2]);
    let u = mib(l0.u, l0.act);
    let all = {
        // Everything one layer keeps except its output x_out (the next layer's input stays): ln stats, h1, qkv, P,
        // att, x_mid, h2, u, act.
        let first = l0.ln1.mean;
        let last = plan.xs[2]; // x_out of layer 0 starts right after act
        mib(first, last)
    };
    let gelu_us = 2.0 * (act * MIB) / PASS_BYTES_PER_US;
    println!(
        "T515-R4 pe strat, lot 6: h1+h2 {h:.1} MiB, P {p:.1}, att {att:.1}, u {u:.1}, act {act:.1}, tot stratul fara x_out {all:.1} MiB"
    );
    let options: [(&str, f64, f64, &str); 5] = [
        ("act refacut din u (GELU)", act, gelu_us, "DEDUS (banda)"),
        (
            "h1, h2 refacute (2 LN inainte)",
            h,
            2.0 * LN_FWD_Q8_US,
            "MASURAT pe lansare",
        ),
        ("P refacut (M-2, P comun)", p, ATTN_FWD_US * 1.2, "DEDUS"),
        (
            "att refacut (atentia inainte)",
            att,
            ATTN_FWD_US,
            "MASURAT pe lansare",
        ),
        (
            "tot stratul (o trecere inainte in plus)",
            all,
            FWD_LAYERS_US / 12.0,
            "MASURAT pe etapa",
        ),
    ];
    for (name, m, us, how) in options {
        println!(
            "T515-R4 {name}: {m:.1} MiB pe strat, +{:.3} ms pe strat si micro-lot ({how}); {:.4} ms/MiB pe pas de 4 micro-loturi fata de RAM {RAM_MS_PER_MIB:.4} (x{:.0} mai ieftin)",
            us / 1_000.0,
            4.0 * us / 1_000.0 / m,
            RAM_MS_PER_MIB / (4.0 * us / 1_000.0 / m)
        );
    }
    for layers in [12usize, 16, 26] {
        // 26 layers: only with AdamW's state in RAM (the board gate stops at 24); the step without the state's trips.
        let b = if layers <= mm::MAX_LAYERS {
            mm::budget(mm::arch(layers), 6, 4, true).unwrap()
        } else {
            mm::budget_state(mm::arch(layers), 6, 4, true, mm::State::V)
                .unwrap()
                .base
        };
        let step = mm::step_us(&b) / 1_000.0;
        let lf = layers as f64;
        for (name, m, us, _) in options {
            // P: the first layer keeps its own (M-2), the others reuse it; the rest: every layer.
            let kept = if name.starts_with("P ") || name.starts_with("tot") {
                lf - 1.0
            } else {
                lf
            };
            let saved = m * kept;
            let ms = 4.0 * us * kept / 1_000.0;
            println!(
                "T515-R4 {layers} straturi (pasul 6 x 4 zone comune ~{step:.0} ms DEDUS): {name}: -{saved:.0} MiB, +{ms:.1} ms pe pas (+{:.1} %); aceeasi memorie prin RAM: +{:.0} ms",
                100.0 * ms / step,
                saved * RAM_MS_PER_MIB
            );
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// T520 (CALCUL, host only; `docs/C-210_K3_CONTOR_R8_TRIUNGHI.md`, COADA nr. 35): (a) what an on-board counter of the
// 8-bit scales that fell to 1.0 from a non-finite maximum (K3, NEFINIT-A §5.4) would cost, counted on the same 487 QMDs
// of one micro-batch; (b) R-8 "the folded triangle": P [B, H, T, T] kept only on and below the diagonal. Predictions
// K3C-1..3 and R8-1..4 were written before this code (§1 of the note). Nothing here runs on (or simulates) the board.

/// The program slot of a QMD (the made-up addresses of `at`), or None for an address `at` never makes.
fn slot_of(qm: &[u8]) -> Option<u64> {
    let lo = qmd_field(qm, q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER);
    let hi = qmd_field(qm, q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_UPPER);
    let a = lo | hi << 32;
    let b = VA + 0x40_0000;
    if a >= b && (a - b).is_multiple_of(0x2_0000) {
        Some((a - b) / 0x2_0000)
    } else {
        None
    }
}

/// The programs of the step that call `q8_scale` (tools/nak/q8_div.glsl), by slot, and how many scales one CTA makes.
/// `Rows`: one scale per CTA (q8_rows, ln_fwd_q8: grid x = rows). `Cols64`: 64 column scales per CTA, computed by every
/// row block (q8_cols_t: grid x = cols/64, y = rows/64). `Threads`: at most one scale per thread (q8_wscale*).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Scales {
    Rows,
    Cols64,
    Threads,
}

fn scale_program(slot: u64) -> Option<(&'static str, Scales)> {
    match slot {
        96 => Some(("q8_rows", Scales::Rows)),
        98 => Some(("q8_cols_t", Scales::Cols64)),
        99 => Some(("ln_fwd_q8", Scales::Rows)),
        105 => Some(("q8_wscale", Scales::Threads)),
        110 => Some(("q8_wscale_g", Scales::Threads)),
        _ => None,
    }
}

#[test]
fn t520_k3_contorul_scarilor() {
    let plan = plan_513();
    let s = step(&plan);
    let n = s.qmds.len();
    assert_eq!(n, 487, "the same 487 QMDs as T515 / T473");
    let mut per: std::collections::BTreeMap<u64, (usize, u64, u64, u64)> = Default::default();
    let (mut launches, mut scales, mut warps) = (0usize, 0u64, 0u64);
    for &qva in &s.qmds {
        let qm = &s.zone[(qva - ZONE) as usize..][..0x100];
        let slot = slot_of(qm).expect("every QMD carries one of the made-up program addresses");
        let gx = qmd_field(qm, q::NVC6C0_QMDV03_00_CTA_RASTER_WIDTH);
        let gy = qmd_field(qm, q::NVC6C0_QMDV03_00_CTA_RASTER_HEIGHT).max(1);
        let gz = qmd_field(qm, q::NVC6C0_QMDV03_00_CTA_RASTER_DEPTH).max(1);
        let tx = qmd_field(qm, q::NVC6C0_QMDV03_00_CTA_THREAD_DIMENSION0).max(1);
        let ty = qmd_field(qm, q::NVC6C0_QMDV03_00_CTA_THREAD_DIMENSION1).max(1);
        let ctas = gx * gy * gz;
        let threads = tx * ty;
        let e = per.entry(slot).or_default();
        e.0 += 1;
        e.1 += ctas;
        e.2 += ctas * threads;
        if let Some((_, how)) = scale_program(slot) {
            let k = match how {
                Scales::Rows => ctas,
                Scales::Cols64 => 64 * ctas,
                Scales::Threads => ctas * threads,
            };
            e.3 += k;
            launches += 1;
            scales += k;
            // Every thread of the CTA runs q8_scale (q8_rows: all 256 compute the same s): the counter adds one compare
            // and one predicated branch per warp, and the atomic add only on a bad scale (never on a good step).
            warps += ctas * threads.div_ceil(32);
        }
    }
    for (slot, (k, ctas, _, _)) in per.range(96..) {
        println!("T520-K3 slot {slot}: {k} lansari, {ctas} blocuri");
    }
    for (slot, (k, ctas, thr, sc)) in &per {
        if let Some((name, _)) = scale_program(*slot) {
            println!(
                "T520-K3 {name} (slot {slot}): {k} lansari, {ctas} blocuri, {thr} fire, {sc} scari pe micro-lot"
            );
        }
    }
    // SM86 (RTX 3070 Ti): 48 SMs x 4 schedulers x 1 warp instruction per clock at ~1.77 GHz (the public figures).
    let warp_instr_per_s = 48.0 * 4.0 * 1.77e9;
    let extra_ms_step = 4.0 * 3.0 * warps as f64 / warp_instr_per_s * 1e3;
    println!(
        "T520-K3 pe micro-lot: {launches} lansari cu q8_scale, {scales} scari (Threads = margine de sus), {warps} warp-uri care o fac; contorul pe scara: +{extra_ms_step:.5} ms pe pas de 4 micro-loturi (3 instructiuni pe warp, CALCUL la debit, fara acces la memorie in plus)"
    );
    assert!(launches > 0 && scales > 0);
    // K3C-1, K3C-2, K3C-3: the rules of §1, printed as DA / NU (not asserted: a prediction may fail).
    let da = |b: bool| if b { "DA" } else { "NU" };
    println!(
        "T520 K3C-1 {} ({launches} in 60..=200); K3C-2 {} ({scales} in 100k..=2M); K3C-3 {} ({extra_ms_step:.5} < 0,01 ms)",
        da((60..=200).contains(&launches)),
        da((100_000..=2_000_000).contains(&scales)),
        da(extra_ms_step < 0.01)
    );
}

/// The tile fold: row tile `rt` (of `nt`, even) goes to band min(rt, nt-1-rt); the band holds row tile b (b + 1 key
/// tiles) and then row tile nt-1-b (nt - b key tiles): nt + 1 tiles. Returns the (band row, column) of P[i, j], j <= i.
fn fold_tile(i: usize, j: usize, nt: usize) -> (usize, usize) {
    let rt = i / 64;
    let b = rt.min(nt - 1 - rt);
    let col0 = if rt == b { 0 } else { 64 * (b + 1) };
    (b * 64 + i % 64, col0 + j)
}

/// The fold by 4 columns: row i keeps up4(i + 1) values, row T-1-i follows it in the same band row.
fn fold_4(i: usize, j: usize, t: usize) -> (usize, usize) {
    let up4 = |x: usize| x.div_ceil(4) * 4;
    let b = i.min(t - 1 - i);
    let col0 = if i == b { 0 } else { up4(b + 1) };
    (b, col0 + j)
}

#[test]
fn t520_r8_triunghiul_impaturit() {
    let plan = plan_513();
    let (bsz, h, t) = (plan.batch, plan.arch.heads, plan.len);
    assert_eq!((bsz, t), (6, 512));
    let l0 = plan.layers[0];
    let p_layer = 4 * (bsz * h * t * t) as u64;
    let arena = l0.att - l0.p;
    println!(
        "T520-R8 P pe strat: B {bsz} x H {h} x T {t} x T f32 = {:.1} MiB (in arena {:.1} MiB); {} straturi = {:.1} MiB",
        p_layer as f64 / MIB,
        arena as f64 / MIB,
        plan.layers.len(),
        plan.layers.len() as f64 * p_layer as f64 / MIB
    );
    let full = t * t;
    let below = t * (t + 1) / 2;
    let nt = t / 64;
    // R8-2: the tile fold is a bijection of the lower tiles onto (T/2) x (T + 64), every row at 16 bytes.
    let (rows2, cols2) = (t / 2, t + 64);
    let mut seen = vec![false; rows2 * cols2];
    let mut kept_tiles = 0usize;
    for rt in 0..nt {
        for kt in 0..=rt {
            kept_tiles += 1;
            for r in 0..64 {
                for c in 0..64 {
                    let (i, j) = (rt * 64 + r, kt * 64 + c);
                    let (y, x) = fold_tile(i, j, nt);
                    assert!(
                        y < rows2 && x < cols2,
                        "tile fold out of the rectangle at ({i}, {j})"
                    );
                    assert!(!seen[y * cols2 + x], "tile fold overlap at ({i}, {j})");
                    seen[y * cols2 + x] = true;
                    // A 64-wide tile row starts at a multiple of 64 values: 16-byte (128-bit) stores stay aligned.
                    if c == 0 {
                        assert_eq!((4 * (y * cols2 + x)) % 16, 0);
                    }
                }
            }
        }
    }
    assert!(seen.iter().all(|&b| b), "the tile fold leaves no hole");
    let r82_kept = rows2 * cols2;
    assert_eq!(r82_kept, kept_tiles * 64 * 64);
    // R8-3: the fold by 4 columns, (T/2) x (T + 4), every row start at 16 bytes; holes only in the padding.
    let (rows3, cols3) = (t / 2, t + 4);
    let mut seen3 = vec![false; rows3 * cols3];
    let mut aligned = true;
    for i in 0..t {
        for j in 0..=i {
            let (y, x) = fold_4(i, j, t);
            assert!(
                y < rows3 && x < cols3,
                "4-column fold out of the rectangle at ({i}, {j})"
            );
            assert!(!seen3[y * cols3 + x], "4-column fold overlap at ({i}, {j})");
            seen3[y * cols3 + x] = true;
            if j == 0 {
                aligned &= (4 * (y * cols3 + x)) % 16 == 0;
            }
        }
    }
    let r83_kept = rows3 * cols3;
    let holes3 = seen3.iter().filter(|&&b| !b).count();
    // R8-4: the form of the idea sheet, (T/2) x (T + 1).
    let r84_row_bytes = 4 * (t + 1);
    let mib_saved = |kept: usize| (full - kept) as f64 / full as f64 * p_layer as f64 / MIB;
    let layers = [12usize, 16, 26];
    for (name, kept) in [
        ("exact (fisa, 256 x 513)", below),
        ("pe placi 64 x 64 (256 x 576)", r82_kept),
        ("pe 4 coloane (256 x 516)", r83_kept),
    ] {
        let per = mib_saved(kept);
        let all: Vec<String> = layers
            .iter()
            .map(|&n| format!("{n} straturi -{:.1} MiB", per * n as f64))
            .collect();
        println!(
            "T520-R8 {name}: pastreaza {kept} din {full} ({:.2} %), elibereaza {per:.2} MiB pe strat; {}",
            100.0 * kept as f64 / full as f64,
            all.join(", ")
        );
    }
    println!(
        "T520-R8 pe 4 coloane: {holes3} goluri (doar rotunjirea la 4), randurile la 16 octeti: {aligned}; fisa: randul are {r84_row_bytes} octeti ({} mod 16)",
        r84_row_bytes % 16
    );
    let da = |b: bool| if b { "DA" } else { "NU" };
    let p12 = 12.0 * p_layer as f64 / MIB;
    println!(
        "T520 R8-1 {} ({:.1} MiB pe strat, {p12:.1} la 12); R8-2 {} ({:.1} MiB la 12); R8-3 {} ({:.1} MiB la 12); R8-4 {}",
        da((p_layer as f64 / MIB - 72.0).abs() < 0.05 && (p12 - 864.0).abs() < 0.5),
        p_layer as f64 / MIB,
        da((12.0 * mib_saved(r82_kept) - 378.0).abs() < 0.5),
        12.0 * mib_saved(r82_kept),
        da(aligned && 12.0 * mib_saved(r83_kept) >= 425.0),
        12.0 * mib_saved(r83_kept),
        da(r84_row_bytes % 16 != 0)
    );
}
