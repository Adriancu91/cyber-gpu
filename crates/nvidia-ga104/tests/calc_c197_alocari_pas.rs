//! T473 (CALCUL, host only; `docs/C-197_CAND708A_VERDICT.md`): how many blocks over 4 KiB this crate asks for while the
//! processor prepares one #513 step (batch 6, the default chain `--pas-q8`: v10 + head, `-wqa -cst -pmax`). The OS heap
//! (P6-470) hands blocks of at most 4 KiB out in constant time; every larger one walks its free list. Before 15 Dec
//! 2026 `Plan::job_launches*` made one ~11 KiB block per product; now they are written into one reused block. The
//! packed zone and the QMD list are the same bytes as before (the two SHA-256 below were taken on `7b56d7e`).
//! The program addresses are made up; nothing here runs on (or simulates) the board.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use gpu_compute::train::{self, AdamW, Recipe};
use nvidia_ga104::mm_tc_v8 as t8;
use nvidia_ga104::q8_train as qt;
use nvidia_ga104::train_step::{self as ts, MixedLaunch, Plan, Prog};
use nvidia_ga104::{v10_head as vh, v10_step as vs, v10_xent_o16 as vo16, v10_xent16 as vx};

/// The largest block the OS heap serves from its per-size lists (P6-470, `CACHE_MAX_SIZE`).
const OS_SMALL: usize = 4096;

thread_local! {
    static BIG: Cell<Option<u64>> = const { Cell::new(None) };
}

fn note(size: usize) {
    if size.next_multiple_of(16) > OS_SMALL {
        // `try_with`: a thread being torn down may still allocate.
        let _ = BIG.try_with(|b| b.set(b.get().map(|n| n + 1)));
    }
}

struct Counting;

// SAFETY: forwards to the system allocator unchanged; only counts on the side.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        note(l.size());
        // SAFETY: same contract as the caller's.
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: `p` came from `System` with `l`.
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        note(n);
        // SAFETY: same contract as the caller's.
        unsafe { System.realloc(p, l, n) }
    }
}

#[global_allocator]
static A: Counting = Counting;

/// The blocks over [`OS_SMALL`] this thread asks for during `f`.
fn big<R>(f: impl FnOnce() -> R) -> (R, u64) {
    BIG.with(|b| b.set(Some(0)));
    let r = f();
    (r, BIG.with(|b| b.replace(None)).unwrap())
}

const VA: u64 = nvidia_ga104::mmu::VA_BASE;
const ZONE: u64 = VA + 0x20_0000;
const ARENA: u64 = VA + (1 << 30);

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

struct Step {
    zone: Vec<u8>,
    qmds: Vec<u64>,
    /// Blocks over 4 KiB: the two `q8_train::plan` calls of the OS's step, then everything.
    big_plan: u64,
    big_all: u64,
}

fn step(plan: &Plan) -> Step {
    let opt = AdamW::new(&[], 1e-3, 0.9, 0.999, 1e-8, 0.1);
    let mut big_all = 0;
    let mut add = |n: u64| big_all += n;
    let (list, n) = big(|| -> Vec<MixedLaunch> {
        let l = plan
            .step_mixed(Recipe::AdamW513, &opt, 1, ts::LOSS_SCALE_513)
            .unwrap();
        ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(l).unwrap()).unwrap()).unwrap()
    });
    add(n);
    let prog = |p: Prog| at(p.index() as u64);
    let ((mut z, qmds, picks), n) = big(|| {
        ts::pack_mixed_fast_attn14_tiered_nt_filled(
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
        .unwrap()
    });
    add(n);
    let bytes = 4 * plan.n_params as u64;
    let (w, g) = ((plan.w, bytes), (plan.g, bytes));
    let base = up_mib(ARENA + plan.bytes());
    // The OS plans the 8-bit work twice per step: for v10 / the head, then for `finish`.
    let (_, n1) = big(|| qt::plan(&list, w, g, base).unwrap());
    let (p, n2) = big(|| qt::plan(&list, w, g, base).unwrap());
    add(n1 + n2);
    let f16 = up_mib(p.base + p.bytes);
    let ((qb, n_in, after), n) = big(|| {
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
        // `eroarea` on `xent_h16` / `xent_o16`: the head's copy leaves, so the 8-bit rewrites get the list's shape.
        let (q3, _) = vx::finish(&mut z, ZONE, &list, &q2, &k2, first, &h, at(111)).unwrap();
        vo16::finish(&mut z, ZONE, &list, &q3, first, &h, at(112)).unwrap();
        (q3, first, up_mib(cap + h.f16_bytes))
    });
    add(n);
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
    let (out, n) = big(|| {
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
        qt::finish_pmax(&mut z, ZONE, &list, &qb, n_in, o, &p, q8, wq, &d, &m, pm).unwrap()
    });
    add(n);
    Step {
        zone: z,
        qmds: out.0,
        big_plan: n1 + n2,
        big_all,
    }
}

fn sha(b: &[u8]) -> String {
    nvidia_ga104::sha256::digest(b)
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect()
}

#[test]
fn t473_big_blocks_per_step_and_same_bytes() {
    let plan = plan_513();
    let s = step(&plan);
    let q: Vec<u8> = s.qmds.iter().flat_map(|x| x.to_le_bytes()).collect();
    println!(
        "T473: peste 4 KiB pe pas: q8 plan x2 {}, tot {}; {} QMD-uri, zona {} o",
        s.big_plan,
        s.big_all,
        s.qmds.len(),
        s.zone.len()
    );
    // Same bytes as `7b56d7e` (one block per product) packed.
    assert_eq!((s.qmds.len(), s.zone.len()), (487, 997_376));
    assert_eq!(
        sha(&s.zone),
        "72e6ab5fb2d195620ef393f39e11a1bfa731209a510ab99300059e72cb54f4a1"
    );
    assert_eq!(
        sha(&q),
        "cf719bbff59e0cb89d6e4871861dc2933e07b67bcd1b31111df184f23e2229ec"
    );
    // On `7b56d7e`: 302 in the two plans, 457 in all. Now 16 and 53 (a little room for another `Vec` growth policy).
    assert!(s.big_plan <= 24, "{}", s.big_plan);
    assert!(s.big_all <= 70, "{}", s.big_all);
}
