//! C-209 (Adrian, 22 Dec 23:18: "prepare ahead of time your part for the bigger model — 16-20 layers x E 768 on
//! 8 GB: the shared zones, the memory, the checks — only in simulation and off by default"), T497. **SIMULARE** for
//! the shared chain zones (`Accum::micro_mixed_shared` + `first_copy`, C-205) at n = 8 (the 3 x 8 split that 20
//! layers needs) and at more layers; **CALCUL** for the new `model_mare` module (the memory budget, the preflight,
//! the shape gate, the choice of split). Predictions M1-M6 written before this code: `docs/C-209_MODEL_MARE.md` §3.
//! Harness = T495's (`sim_c205_zone_comune.rs`, the OS's `antrenare mini`), with the layer count a parameter.
//! Nothing here runs on the RTX 3070 Ti.

use std::sync::OnceLock;

use gpu_compute::train::{AdamW, Arch, Recipe};
use gpu_sim::cmdproc::{
    CommandProcessor, GNORM_NEEDS, LN_BACK_NEEDS, LN_BACK_RES_NEEDS, LN_FWD_NEEDS,
    MM_TC_GELU_NEEDS, MM_TC_NEEDS, MM_TRAIN_GELU_NEEDS, MM_TRAIN_NEEDS, Needs, XENT_NEEDS,
    attn_back_on_cpu, attn_back_tile_on_cpu, attn_back_tile0_on_cpu, attn_fwd_on_cpu,
    attn_fwd_tile_on_cpu, attn_p_on_cpu, attn_p_tile_on_cpu, colsum_on_cpu, copy_b128_on_cpu,
    emb_back_on_cpu, emb_fwd_on_cpu, gelu_tr_on_cpu, gnorm_on_cpu, ln_back_on_cpu,
    ln_back_res_on_cpu, ln_fwd_on_cpu, mm_tc_gelu_on_cpu, mm_tc_on_cpu, mm_train_gelu_on_cpu,
    mm_train_on_cpu, opt_step_on_cpu, vadd_on_cpu, xent_on_cpu,
};
use nvidia_ga104::batch_ram::RamCopy;
use nvidia_ga104::grad_accum::{self as ga, Accum};
use nvidia_ga104::mm_tc::MM_TC;
use nvidia_ga104::mm_tc_gelu::MM_TC_GELU;
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::train_step::{
    self as ts, LOSS_SCALE, MixedLaunch, PROGRAMS_ALL_FUSED2, Plan, Prog,
};
use nvidia_ga104::transfer::{self, COPY_B128};
use nvidia_rm570::regs::clc7c0 as c;

const MINI: Arch = Arch {
    vocab: 16_384,
    ctx: 32,
    n_emb: 64,
    heads: 4,
    layers: 2,
};
const B: usize = 2;
const T: usize = 32;
/// Batches generated (3 optimizer steps × 4 micro-batches).
const NB: usize = 12;
const LR: f64 = 1e-3;
const INIT_HALF_WIDTH: f64 = 0.034_641_016;
const S: f32 = LOSS_SCALE;

const VA: u64 = nvidia_ga104::mmu::VA_BASE;
const ZONE: u64 = VA + 0x20_0000;
const REC: u64 = VA + 0x30_0000;
const PUSH: u64 = VA + 0x32_0000;
const PROGS: u64 = VA + 0x40_0000;
/// `mm_tc` / `mm_tc_gelu` after the 23 programs of `PROGRAMS_ALL_FUSED2` (as T199 / T207).
const TC: u64 = PROGS + 0x1_0000 * 23;
const TCG: u64 = PROGS + 0x1_0000 * 24;
const HEAP: u64 = VA + 0x100_0000;

fn prog_va(p: Prog) -> u64 {
    PROGS + 0x1_0000 * p.index() as u64
}

fn needs(s: nvidia_ga104::qmd::SharedMemory) -> Needs {
    Needs {
        shared_bytes: s.bytes,
        barriers: u32::from(s.barriers),
    }
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn initial(a: Arch) -> Vec<Vec<f32>> {
    let mut g = Rng(0x00c1_9e10_2026_1124);
    a.tensors()
        .iter()
        .map(|t| {
            let n = t.elements();
            let leaf = t.name.rsplit('.').nth(1).unwrap_or("");
            if t.name.ends_with("bias") {
                vec![0.0f32; n]
            } else if leaf.starts_with("ln") {
                vec![1.0f32; n]
            } else {
                (0..n)
                    .map(|_| ((g.unit() * 2.0 - 1.0) * INIT_HALF_WIDTH) as f32)
                    .collect()
            }
        })
        .collect()
}

/// `NB` different batches (two rows of 33 symbols each). Batch 3 repeats symbols on purpose (only 8 distinct), so
/// the token segment count changes a lot between steps.
fn batches() -> &'static Vec<(Vec<u32>, Vec<u32>)> {
    static D: OnceLock<Vec<(Vec<u32>, Vec<u32>)>> = OnceLock::new();
    D.get_or_init(|| {
        let mut g = Rng(0x5eed_0000_0000_0204);
        (0..NB)
            .map(|k| {
                let (mut inp, mut tgt) = (Vec::new(), Vec::new());
                for _ in 0..B {
                    let row: Vec<u32> = (0..=T)
                        .map(|_| {
                            let r = g.next();
                            if k == 3 {
                                (r % 8) as u32 * 997
                            } else {
                                (r % MINI.vocab as u64) as u32
                            }
                        })
                        .collect();
                    inp.extend_from_slice(&row[..T]);
                    tgt.extend_from_slice(&row[1..]);
                }
                (inp, tgt)
            })
            .collect()
    })
}

fn board() -> CommandProcessor {
    ts::check_programs().expect("SHA-256 programe");
    let mut cp = CommandProcessor::new();
    for p in PROGRAMS_ALL_FUSED2 {
        let code = p.code();
        let sh = || needs(p.shared().unwrap());
        match p {
            Prog::MmTrain => cp.register_program_with_needs(code, mm_train_on_cpu, MM_TRAIN_NEEDS),
            Prog::Xent => cp.register_program_with_needs(code, xent_on_cpu, XENT_NEEDS),
            Prog::LnFwd => cp.register_program_with_needs(code, ln_fwd_on_cpu, LN_FWD_NEEDS),
            Prog::LnBack => cp.register_program_with_needs(code, ln_back_on_cpu, LN_BACK_NEEDS),
            Prog::Colsum => cp.register_program(code, colsum_on_cpu),
            Prog::GeluTr => cp.register_program(code, gelu_tr_on_cpu),
            Prog::AttnFwd => cp.register_program(code, attn_fwd_on_cpu),
            Prog::AttnBack => cp.register_program(code, attn_back_on_cpu),
            Prog::EmbFwd => cp.register_program(code, emb_fwd_on_cpu),
            Prog::EmbBack => cp.register_program(code, emb_back_on_cpu),
            Prog::Gnorm => cp.register_program_with_needs(code, gnorm_on_cpu, GNORM_NEEDS),
            Prog::OptStep => cp.register_program(code, opt_step_on_cpu),
            Prog::Vadd => cp.register_program(code, vadd_on_cpu),
            Prog::AttnP => cp.register_program(code, attn_p_on_cpu),
            Prog::AttnFwdTile2 | Prog::AttnFwdTile3 => {
                cp.register_program_with_needs(code, attn_fwd_tile_on_cpu, sh())
            }
            Prog::AttnBackTile0_2 | Prog::AttnBackTile0_3 => {
                cp.register_program_with_needs(code, attn_back_tile0_on_cpu, sh())
            }
            Prog::AttnBackTile2 | Prog::AttnBackTile3 => {
                cp.register_program_with_needs(code, attn_back_tile_on_cpu, sh())
            }
            Prog::AttnPTile => cp.register_program_with_needs(code, attn_p_tile_on_cpu, sh()),
            Prog::LnBackRes => {
                cp.register_program_with_needs(code, ln_back_res_on_cpu, LN_BACK_RES_NEEDS)
            }
            Prog::MmTrainGelu => {
                cp.register_program_with_needs(code, mm_train_gelu_on_cpu, MM_TRAIN_GELU_NEEDS)
            }
            other => unreachable!("nu e in PROGRAMS_ALL_FUSED2: {other:?}"),
        };
        cp.mem.write(prog_va(p), code);
    }
    cp.register_program_with_needs(MM_TC, mm_tc_on_cpu, MM_TC_NEEDS);
    cp.mem.write(TC, MM_TC);
    cp.register_program_with_needs(MM_TC_GELU, mm_tc_gelu_on_cpu, MM_TC_GELU_NEEDS);
    cp.mem.write(TCG, MM_TC_GELU);
    cp
}

fn submit(cp: &mut CommandProcessor, first: &mut u32, launches: &[MixedLaunch]) {
    let (zone, qmds) = ts::pack_mixed_gelu(launches, prog_va, TC, TCG, ZONE).unwrap();
    assert!(zone.len() as u64 <= REC - ZONE, "zona de control prea mare");
    cp.mem.write(ZONE, &zone);
    let n = launches.len();
    cp.mem.write(REC, &vec![0u8; 16 * (n + 1)]);
    let mut w = vec![0u32; 2 + transfer::sequence_words_fresh(n)];
    let mut pb = PushBuf::new(&mut w);
    pb.inc(1, c::NVC7C0_SET_OBJECT, &[c::AMPERE_COMPUTE_B])
        .unwrap();
    transfer::encode_sequence_fresh(&mut pb, &qmds, REC, *first).unwrap();
    let nw = pb.len();
    let bytes: Vec<u8> = w[..nw].iter().flat_map(|x| x.to_le_bytes()).collect();
    cp.mem.write(PUSH, &bytes);
    let e = push::gpfifo_entry(PUSH, nw as u32, false).unwrap();
    cp.run_gpfifo(&[(e.entry0, e.entry1)]).unwrap();
    *first = first.wrapping_add(n as u32 + 1);
}

fn put(cp: &mut CommandProcessor, set: Vec<(u64, Vec<u8>)>) {
    for (va, bytes) in set {
        cp.mem.write(va, &bytes);
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    /// `Plan::new` + `resident`.
    Plain,
    /// `Plan::new` + both fusions (`mm_tc_gelu` in the mixed list) + `resident`.
    Fused,
}

fn base_plan(kind: Kind, a: Arch) -> Plan {
    let x = &batches()[0].0;
    let p = Plan::new(a, B, T, x, HEAP).unwrap();
    match kind {
        Kind::Plain => p.resident().unwrap(),
        Kind::Fused => p.with_fused_back().with_fused_gelu().resident().unwrap(),
    }
}

/// The copy program, after `mm_tc_gelu` (as the OS keeps it next to the step's programs, `ctx.copy_va`).
const COPYV: u64 = PROGS + 0x1_0000 * 25;
/// The copy's cbuf + QMD (its own little zone, after the push buffer).
const CZONE: u64 = PUSH + 0x8_0000;

fn board_with_copy() -> CommandProcessor {
    let mut cp = board();
    cp.register_program(COPY_B128, copy_b128_on_cpu);
    cp.mem.write(COPYV, COPY_B128);
    cp
}

/// One copy by the copy program (`transfer::copy_cbuf` / `copy_qmd`), as one submission.
fn submit_copy(cp: &mut CommandProcessor, first: &mut u32, c: RamCopy) {
    let cb = transfer::copy_cbuf(c.src, c.dst, c.bytes).unwrap();
    let q = transfer::copy_qmd(COPYV, CZONE, c.bytes)
        .unwrap()
        .to_bytes()
        .unwrap();
    cp.mem.write(CZONE, &cb);
    cp.mem.write(CZONE + 0x100, &q);
    cp.mem.write(REC, &[0u8; 32]);
    let mut w = vec![0u32; 2 + transfer::sequence_words_fresh(1)];
    let mut pb = PushBuf::new(&mut w);
    pb.inc(1, c::NVC7C0_SET_OBJECT, &[c::AMPERE_COMPUTE_B])
        .unwrap();
    transfer::encode_sequence_fresh(&mut pb, &[CZONE + 0x100], REC, *first).unwrap();
    let nw = pb.len();
    let bytes: Vec<u8> = w[..nw].iter().flat_map(|x| x.to_le_bytes()).collect();
    cp.mem.write(PUSH, &bytes);
    let e = push::gpfifo_entry(PUSH, nw as u32, false).unwrap();
    cp.run_gpfifo(&[(e.entry0, e.entry1)]).unwrap();
    *first = first.wrapping_add(2);
}

#[derive(Clone, Debug, PartialEq)]
struct Run {
    losses: Vec<u32>,
    norms: Vec<u32>,
    weights: Vec<u32>,
    acc: Vec<u32>,
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// `steps` optimizer steps of `n` micro-batches (batch `(s·n + i) % NB`); `shared` = `micro_mixed_shared` + the copy
/// after micro-batch 0, else today's `micro_mixed`.
fn run(kind: Kind, a: Arch, n: usize, steps: usize, shared: bool) -> Run {
    let mut cp = board_with_copy();
    let params = initial(a);
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let data = batches();
    let one = base_plan(kind, a);
    let acc = Accum::new(&one, n).unwrap();
    let pick = |s: usize, i: usize| (s * n + i) % NB;
    let d0 = &data[pick(0, 0)];
    put(
        &mut cp,
        one.rebatch(&d0.0)
            .unwrap()
            .uploads(&params, &d0.0, &d0.1)
            .unwrap(),
    );
    put(&mut cp, acc.uploads(&one));
    put(&mut cp, acc.mixed_uploads(&one, S).unwrap());
    let mut first = 0x7000u32;
    let (mut losses, mut norms) = (Vec::new(), Vec::new());
    for s in 0..steps {
        let mut sum = 0.0f64;
        for i in 0..n {
            let (x, y) = &data[pick(s, i)];
            let plan = one.rebatch(x).unwrap();
            put(&mut cp, plan.batch_uploads(x, y).unwrap());
            let st = s as u32 + 1;
            let list = if shared {
                acc.micro_mixed_shared(&plan, i, Recipe::AdamW513, &opt, st, S)
            } else {
                acc.micro_mixed(&plan, i, Recipe::AdamW513, &opt, st, S)
            }
            .unwrap();
            submit(&mut cp, &mut first, &list);
            if shared && i == 0 {
                submit_copy(&mut cp, &mut first, acc.first_copy(&plan).unwrap());
            }
            let [(lr, ln), (nr, _)] = plan.step_reads();
            let rows = cp.mem.read_f32s(lr, (ln / 4) as usize).unwrap();
            sum += ts::Outcome::mean_loss(&rows) as f64;
            if i + 1 == n {
                norms.push(cp.mem.read_f32s(nr, 1).unwrap()[0].to_bits());
            }
        }
        losses.push(((sum / n as f64) as f32).to_bits());
    }
    Run {
        losses,
        norms,
        weights: bits(&cp.mem.read_f32s(one.w, one.n_params).unwrap()),
        acc: bits(&cp.mem.read_f32s(acc.acc, one.n_params).unwrap()),
    }
}

use nvidia_ga104::model_mare::{self as mm, Fit};

fn same_bits(kind: Kind, a: Arch, n: usize, steps: usize, what: &str) {
    let today = run(kind, a, n, steps, false);
    let shared = run(kind, a, n, steps, true);
    assert_eq!(shared.losses, today.losses, "{what}: pierderile");
    assert_eq!(shared.norms, today.norms, "{what}: normele");
    let dw = shared
        .weights
        .iter()
        .zip(&today.weights)
        .filter(|(x, y)| x != y)
        .count();
    assert_eq!(dw, 0, "{what}: greutatile bit cu bit");
    assert_eq!(shared.acc, today.acc, "{what}: acc");
    assert!(
        today.losses.iter().all(|b| f32::from_bits(*b).is_finite()),
        "{what}: pierderi finite"
    );
    println!(
        "{what}: {} pasi, pierderile {:?}",
        steps,
        today
            .losses
            .iter()
            .map(|b| f32::from_bits(*b))
            .collect::<Vec<_>>()
    );
}

/// M1: the shared zones at n = 8 (the 3 x 8 split), 2 layers, 2 optimizer steps, both plans: bit for bit.
#[test]
fn t497a_shared_zones_at_n8() {
    for kind in [Kind::Plain, Kind::Fused] {
        same_bits(kind, MINI, 8, 2, &format!("M1 {kind:?} n = 8"));
    }
}

/// M2: the shared zones with more layers (8 and 16, E 64), n = 4, 2 optimizer steps: bit for bit.
#[test]
fn t497b_shared_zones_with_more_layers() {
    for layers in [8usize, 16] {
        let a = Arch { layers, ..MINI };
        same_bits(Kind::Plain, a, 4, 2, &format!("M2 L {layers} n = 4"));
    }
}

/// M3: the lists at Kronos's sizes (16 x 768 at 6 x 4, 20 x 768 at 3 x 8, `Plan::new_tiles3`): one list before the
/// cut for every micro-batch, no optimizer in micro-batch 0, today's micro-batch 0 different, the copy accepted.
#[test]
fn t497c_lists_at_kronos_sizes() {
    for (layers, b, n) in [(16usize, 6usize, 4usize), (20, 3, 8)] {
        let a = mm::arch(layers);
        let inputs: Vec<u32> = (0..b * 512)
            .map(|i| ((i * 7_919) % 16_384) as u32)
            .collect();
        let p = Plan::new_tiles3(a, b, 512, &inputs, HEAP)
            .unwrap()
            .resident()
            .unwrap();
        let mut zero = Vec::with_capacity(a.tensors().len());
        for t in a.tensors() {
            zero.push(vec![0.0f32; t.elements()]);
        }
        let opt = AdamW::new(&zero, LR, 0.9, 0.999, 1e-8, 0.1);
        let acc = Accum::new(&p, n).unwrap();
        let l: Vec<Vec<MixedLaunch>> = (0..n)
            .map(|i| {
                acc.micro_mixed_shared(&p, i, Recipe::AdamW513, &opt, 3, S)
                    .unwrap()
            })
            .collect();
        let cut = l[0].len();
        assert!(cut > 0);
        assert_eq!(
            ga::opt_start(&l[0]),
            None,
            "M3 L {layers}: fara optimizator"
        );
        for (i, li) in l.iter().enumerate().skip(1) {
            assert_eq!(
                li[..cut],
                l[0][..],
                "M3 L {layers} {b} x {n}: aceeasi parte la micro-lotul {i}"
            );
        }
        // Today's micro-batch 0 is on g = acc: different, as at 2 layers.
        let today0 = acc
            .micro_mixed(&p, 0, Recipe::AdamW513, &opt, 3, S)
            .unwrap();
        assert_ne!(
            today0, l[0],
            "M3 L {layers}: azi micro-lotul 0 e pe g = acc"
        );
        let c = acc.first_copy(&p).unwrap();
        assert_eq!(
            (c.src, c.dst, c.bytes),
            (p.g, acc.acc, 4 * p.n_params as u64)
        );
        assert!(c.bytes <= transfer::MAX_COPY_BYTES);
        println!(
            "M3: L {layers} {b} x {n}: {} lansari pana la taietura, copia {:.1} MB",
            cut,
            c.bytes as f64 / 1e6
        );
    }
}

fn mib(x: u64) -> f64 {
    x as f64 / 1_048_576.0
}

fn margin(layers: usize, b: usize, n: usize, shared: bool) -> i64 {
    mm::budget(mm::arch(layers), b, n, shared)
        .unwrap()
        .margin_mib(mm::VRAM_FREE_MEASURED_MIB)
}

/// M4: the library's memory = T494's (`calc_c205_marime.rs`), the same intervals.
#[test]
fn t497d_budget_is_t494() {
    let base = mm::budget(mm::arch(12), 6, 4, false).unwrap();
    assert_eq!(base.n_params, 98_032_128);
    assert!(
        (mib(base.arena) - 4_689.0).abs() < 1.0,
        "{}",
        mib(base.arena)
    );
    assert!((mib(base.copy) - 372.45).abs() < 0.1, "{}", mib(base.copy));
    let checks = [
        ("12 x 768 6x4 azi", margin(12, 6, 4, false), 580, 680),
        ("16 x 768 6x4 azi", margin(16, 6, 4, false), -1_300, -800),
        ("16 x 768 6x4 comune", margin(16, 6, 4, true), 250, 350),
        ("20 x 768 3x8 comune", margin(20, 3, 8, true), 1_300, 1_450),
    ];
    for (what, m, lo, hi) in checks {
        println!("M4: {what}: marja {m} MiB");
        assert!((lo..=hi).contains(&m), "M4 {what}: {m}");
    }
    assert!(margin(20, 6, 4, true) < 0, "M4 20 x 768 6x4 comune");
}

/// M5: the gate — verdicts at the MEASURED free VRAM, `may_start`, the refusals.
#[test]
fn t497e_the_gate() {
    let f = |l, b, n, s| {
        let bu = mm::budget(mm::arch(l), b, n, s).unwrap();
        mm::preflight(&bu, mm::VRAM_FREE_MEASURED_MIB)
    };
    assert!(matches!(f(12, 6, 4, false), Fit::Fits { .. }));
    assert!(matches!(f(16, 6, 4, true), Fit::AtLimit { .. }));
    assert!(matches!(f(16, 6, 4, false), Fit::NoFit { .. }));
    assert!(matches!(f(20, 3, 8, true), Fit::Fits { .. }));
    assert!(matches!(f(20, 6, 4, true), Fit::NoFit { .. }));
    for (v, probe, want) in [
        (Fit::Fits { margin_mib: 600 }, false, true),
        (Fit::AtLimit { margin_mib: 300 }, false, false),
        (Fit::AtLimit { margin_mib: 300 }, true, true),
        (Fit::NoFit { missing_mib: 10 }, true, false),
        (Fit::NoFit { missing_mib: 10 }, false, false),
    ] {
        assert_eq!(mm::may_start(v, probe), want, "M5 {v:?} proba {probe}");
    }
    // The band edges.
    let b = mm::budget(mm::arch(12), 6, 4, false).unwrap();
    let total = b.total().div_ceil(1_048_576);
    let at = |free: u64| mm::preflight(&b, free);
    assert_eq!(at(total + 256 + 512), Fit::Fits { margin_mib: 512 });
    assert_eq!(at(total + 256 + 511), Fit::AtLimit { margin_mib: 511 });
    assert_eq!(at(total + 256), Fit::AtLimit { margin_mib: 0 });
    assert_eq!(at(total + 255), Fit::NoFit { missing_mib: 1 });
    // The refusals: other widths, heads, context, too many layers, n not 1/2/4/8, more than 24 windows.
    let k = mm::arch(16);
    for bad in [
        Arch {
            n_emb: 1_024,
            heads: 16,
            ..k
        },
        Arch { heads: 8, ..k },
        Arch { ctx: 256, ..k },
        Arch { layers: 25, ..k },
        Arch { layers: 0, ..k },
        Arch { vocab: 32_768, ..k },
    ] {
        assert!(mm::check_shape(&bad).is_err(), "M5 {bad:?}");
        assert!(mm::budget(bad, 6, 4, true).is_err());
    }
    assert!(mm::budget(k, 8, 3, false).is_err(), "M5 n = 3");
    assert!(mm::budget(k, 6, 8, false).is_err(), "M5 48 de ferestre");
    assert!(mm::budget(k, 24, 1, true).is_err(), "M5 comune la n = 1");
    assert!(mm::budget(k, 0, 4, false).is_err());
    assert_eq!(f(12, 6, 4, false).word(), "INCAPE");
    assert_eq!(f(16, 6, 4, true).word(), "LA LIMITA");
    assert_eq!(f(16, 6, 4, false).word(), "NU INCAPE");
}

/// M6: the choice of split and the step (DEDUS).
#[test]
fn t497f_the_choice() {
    let free = mm::VRAM_FREE_MEASURED_MIB;
    let c = |l| mm::choose(l, free).unwrap().map(|b| (b.batch, b.n));
    assert_eq!(c(12), Some((6, 4)));
    assert_eq!(c(16), Some((3, 8)));
    assert_eq!(c(20), Some((3, 8)));
    assert_eq!(c(24), None);
    let s = |l| mm::step_us(&mm::choose(l, free).unwrap().unwrap()) / 1000.0;
    let (s16, s20) = (s(16), s(20));
    println!("M6: pasul 16 x 3x8 {s16:.1} ms, 20 x 3x8 {s20:.1} ms");
    assert!((395.0..=420.0).contains(&s16), "M6 {s16}");
    assert!((490.0..=510.0).contains(&s20), "M6 {s20}");
    // Today's shape without the shared zones is night 7's step.
    let today = mm::step_us(&mm::budget(mm::arch(12), 6, 4, false).unwrap());
    assert!((today / 1000.0 - 273.295).abs() < 0.01, "{today}");
    for l in [12usize, 16, 20, 24] {
        for (b, n) in [(6, 4), (3, 8)] {
            for sh in [false, true] {
                let bu = mm::budget(mm::arch(l), b, n, sh).unwrap();
                println!(
                    "L {l:<2} {b}x{n} {:<6} arena {:>5.0} acc {:>4.0} zone {:>4.0} copie {:>4.0} x{} -> {:<9} marja {:>6} MiB, pas {:>5.0} ms",
                    if sh { "comune" } else { "azi" },
                    mib(bu.arena),
                    mib(bu.acc),
                    mib(bu.zones),
                    mib(bu.copy),
                    bu.copies,
                    mm::preflight(&bu, free).word(),
                    bu.margin_mib(free),
                    mm::step_us(&bu) / 1000.0
                );
            }
        }
    }
}
