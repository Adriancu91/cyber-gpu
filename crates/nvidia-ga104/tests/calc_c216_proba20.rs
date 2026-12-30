//! T556 (C-216, nota centrului 30 dec 11:31: proba 20 × 768 la lotul nopții 6 × 4 cu fără `acc` + R-4; predictions
//! T556-1…T556-6 and the probe's rule P20-1…P20-5 pushed before this test, `docs/C-216_PROBA20_REGULA.md`). CALCUL only,
//! host: the night's token step (16 × 768, 6 × 4, the RAM path, `--greutati-o-data`) rebuilt with the library — the
//! same packer and finishes as T549 — checked first on the MEASURED launch counts of 29 Dec (2 577 / 2 576 / 2 757),
//! then at 20 layers with `act` + `h1` / `h2` shared: launches, the step's command bytes against the 1 MiB area, every
//! guard cut. Program addresses are made up; nothing here runs on (or simulates) the board.
#![allow(dead_code)]

use gpu_compute::train::{AdamW, Recipe};
use nvidia_ga104::mm_tc_v8 as t8;
use nvidia_ga104::q8_train as qt;
use nvidia_ga104::train_step::{self as ts, MixedLaunch, Plan, Prog};
use nvidia_ga104::{v10_head as vh, v10_step as vs, v10_xent_o16 as vo16, v10_xent16 as vx};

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

/// Everything the step maps after the arena, as the OS lays it out (T473's order).
struct Areas {
    wq: qt::WqArea,
    dyx: qt::DyxArea,
    cst: qt::CstArea,
    pmax: qt::PmaxArea,
}

struct Step {
    init: Vec<u64>,
    zone: Vec<u8>,
    qmds: Vec<u64>,
    areas: Areas,
}

fn step(
    plan: &Plan,
    after_arena: u64,
    l: Vec<MixedLaunch>,
    via: &nvidia_ga104::batch_ram::ViaRam,
) -> Step {
    let list: Vec<MixedLaunch> =
        ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(l).unwrap()).unwrap()).unwrap();
    let prog = |p: Prog| at(p.index() as u64);
    let (mut z, qmds, picks) =
        nvidia_ga104::batch_ram::pack_mixed_fast_via_ram_attn14_tiered_nt_filled(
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
            at(120),
            ZONE,
            via,
        )
        .unwrap();
    let n_in = via.copies_in.len();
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
    let (q1, _) = vs::finish(&mut z, ZONE, &list, &qmds, n_in, &picks, &v, v10).unwrap();
    let first = n_in + v.copies.len();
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
        init: qmds.clone(),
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
use nvidia_ga104::grad_accum::{Accum, SharedStepLayout};
use nvidia_ga104::gsp::rmapi::work_channel::ENTRIES;
use nvidia_ga104::gsp::work_queue::{StepCut, simulate_guard_steps};
use nvidia_ga104::model_mare as mm;

fn token(layers: usize, act: bool, ln: bool) -> (Plan, Vec<u32>) {
    let x: Vec<u32> = (0..6 * 512u32).map(|i| (i * 7919) % 16_384).collect();
    let mut p = Plan::new_tiles3(mm::arch(layers), 6, 512, &x, ARENA)
        .unwrap()
        .with_mm_tile()
        .with_colsum_split()
        .with_fused_back()
        .with_fused_gelu()
        .with_fused_gelu_fwd()
        .with_fused_res_fwd();
    if act {
        p = p.with_act_recompute().unwrap();
    }
    if ln {
        p = p.with_ln_recompute().unwrap();
    }
    (p.resident().unwrap(), x)
}

fn launches(layers: usize, act: bool, ln: bool) -> (usize, usize, usize) {
    let (plan, x) = token(layers, act, ln);
    let y = vec![0u32; x.len()];
    let via = nvidia_ga104::batch_ram::via_ram(&plan.rebatch(&x).unwrap(), &x, &y, VA + (40 << 30))
        .unwrap();
    let acc = Accum::new(&plan, 4).unwrap();
    let opt = AdamW::new(&[], 1e-3, 0.9, 0.999, 1e-8, 0.1);
    let l = plan
        .step_mixed_accum(Recipe::AdamW513, &opt, 1, ts::LOSS_SCALE_513, 4)
        .unwrap();
    let full =
        ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(l.clone()).unwrap()).unwrap())
            .unwrap();
    let cut = nvidia_ga104::grad_accum::opt_start(&full).unwrap();
    let s = step(&plan, up_mib(acc.end), l, &via);
    let n_in = via.copies_in.len();
    let pre_cut = s
        .qmds
        .iter()
        .position(|q| *q == s.init[n_in + cut])
        .unwrap();
    let tail = s.qmds.len() - pre_cut;
    let lay = SharedStepLayout {
        n: 4,
        pre_cut,
        batch_copies: n_in,
        weight_copies: 4,
        tail,
    };
    (lay.total().unwrap(), pre_cut, tail)
}

const KIB: u64 = 1 << 10;
const SPLIT: usize = 255;
/// MEASURED (29 Dec, 16 × 768 6 × 4, `ciclu-auto-20261229-1154` / `-1159` / `-2149` / `-2154`): launches per step for
/// the witness, no `acc`, `--act-comun`, `--act-comun --ln-comun`, and the bytes of the two R-4 rows.
const L16: [usize; 4] = [2_577, 2_576, 2_637, 2_757];
const B16: [u64; 2] = [126_960, 132_720];
/// MEASURED free VRAM before the arena (1 MiB command area: 7 473), the OS reserve, the I16 row's gate margin and free
/// memory after the arena (1 035 / 1 280 MiB).
const FREE_1M: i64 = 7_473;
const RESERVE: i64 = 256;
const I16_MARGIN: i64 = 1_035;
const I16_FREE_AFTER: i64 = 1_280;
/// T550 (CALCUL, asserted there): the 20 × 768 6 × 4 forms with the board's 7 474 MiB, -pmax included:
/// no `acc` + ln = +560, no `acc` + act + ln = +1 265.
const T550_ROW1: i64 = 560;
const T550_ROW2: i64 = 1_265;
const MI: u64 = 1 << 20;

fn never(_: usize) -> bool {
    false
}

fn tables(n: u64) -> u64 {
    (128 * n).div_ceil(256) * 256
}

#[test]
fn t556_proba_20_x_768() {
    // T556-1: the library's step = the board's launch counts at 16 x 768 (the no-acc row drops one launch, MEASURED).
    let l16 = [
        launches(16, false, false).0,
        launches(16, true, false).0,
        launches(16, true, true).0,
    ];
    println!(
        "T556-1 16 x 768 6 x 4: martor {}, act {}, act + ln {} (MASURAT {:?})",
        l16[0], l16[1], l16[2], L16
    );
    let t1 = l16 == [L16[0], L16[2], L16[3]] && L16[1] == L16[0] - 1;
    let b16: Vec<u64> = [L16[2], L16[3]]
        .iter()
        .map(|&n| StepCut::guard(n, n - 1, SPLIT).unwrap().bytes())
        .collect();
    let t1 = t1 && b16 == B16;

    // T556-2: 20 x 768 6 x 4, row 1 (no acc + ln) and row 2 (no acc + act + ln): launches, bytes, the areas.
    let base20 = launches(20, false, false).0;
    let ln20 = launches(20, false, true).0 - 1;
    let both20 = launches(20, true, true).0 - 1;
    let rows = [
        ("rand 1 fara acc + ln", ln20),
        ("rand 2 fara acc + act + ln", both20),
    ];
    let mut t2 = base20 * 48 > 128 * KIB as usize;
    let mut t3 = true;
    for (name, n) in rows {
        let cut = StepCut::guard(n, n - 1, SPLIT).unwrap();
        println!(
            "T556-2 20 x 768 {name}: {n} lansari, {} parti; {}",
            cut.parts(),
            cut.fit_line(MI)
        );
        println!("T556-2        cu 128 KiB: {}", cut.fit_line(128 * KIB));
        t2 &= cut.bytes() > 128 * KIB && cut.bytes() < MI / 2;
        // T556-3: 1 MiB at every guard cut, 200 steps, nothing stopped or held back.
        let mut worst = 0u64;
        for p2 in 1..=SPLIT {
            let c = StepCut::guard(n, n - p2, SPLIT).unwrap();
            let r = simulate_guard_steps(MI, &c, 200, ENTRIES, &never).unwrap();
            t3 &= r.stopped.is_none() && r.held_back == 0 && r.steps == 200;
            worst = worst.max(r.max_in_flight_bytes);
        }
        println!("T556-3        1 MiB, taietura 1..255, 200 pasi: in zbor cel mult {worst} octeti");
    }
    println!(
        "T556-2 20 x 768 fara economii: {base20} lansari = {} octeti > 128 KiB",
        base20 * 48
    );

    // T556-4: the micro-batches' staging spacing (P6-680) is the batch's, not the depth's.
    let (p16, _) = token(16, false, false);
    let (p20, _) = token(20, true, true);
    let (s16, s20) = (
        nvidia_ga104::batch_ram::staging_len_max(&p16).unwrap(),
        nvidia_ga104::batch_ram::staging_len_max(&p20).unwrap(),
    );
    println!(
        "T556-4 cel mai mare tranzit 16 x 768: {s16} B, 20 x 768: {s20} B -> spatiul {} B",
        s20.next_multiple_of(4096)
    );
    let t4 = s16 == s20 && s20.next_multiple_of(4096) == 77_824;

    // T556-5: the OS gate's line (the arena only, no -pmax; 7 473 MiB with the 1 MiB area) and free after the arena.
    let pmax20 = 19 * 1_179_648 + tables(40) - tables(21);
    let pmax_mib = pmax20 as f64 / MI as f64;
    let after = I16_FREE_AFTER - I16_MARGIN;
    let free = [T550_ROW1 + after, T550_ROW2 + after];
    let gate_os = [T550_ROW1 - 1, T550_ROW2 - 1 - pmax_mib.round() as i64];
    println!(
        "T556-5 poarta OS (fara -pmax, liber {FREE_1M}): rand 1 marja ~{}, rand 2 marja ~{} (-pmax 20 x 768 = {pmax20} B, {pmax_mib:.2} MiB); \
         liber dupa arena rand 1 ~{}, rand 2 ~{} MiB (rezerva {RESERVE})",
        gate_os[0], gate_os[1], free[0], free[1]
    );
    let t5 = gate_os == [559, 1_243] && free == [805, 1_510];

    println!(
        "T556 rezultat: T556-1 {}, T556-2 {}, T556-3 {}, T556-4 {}, T556-5 {}",
        t1, t2, t3, t4, t5
    );
    assert!(t1, "T556-1: biblioteca nu reface numararea de pe placa");
    assert!(
        t2 && t3 && t4 && t5,
        "T556: o predictie NU (randurile de mai sus)"
    );
}
