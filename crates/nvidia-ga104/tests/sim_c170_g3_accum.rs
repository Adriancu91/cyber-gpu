//! C-170 G3 (b) — T414, SIMULARE: **gradient accumulation in the engine** (`nvidia_ga104::grad_accum`): one optimizer
//! step over n micro-batches (loss ÷ n, gradients summed in order, clipping 1.0, one AdamW step), as Kronos's lab
//! does (`model_trepte.py`, `pas_optimizator`). On the shape of the OS's `antrenare mini` (vocabulary 16 384, context
//! 32, E 64, 4 heads, 2 layers, batch 2 × 32, AdamW lr 1e-3, clipping 1.0). Predictions A1–A7 written before the code:
//! `docs/C-170_G3_ADUNAREA_LOTURILOR.md`. Nothing here runs on the RTX 3070 Ti.

use std::sync::OnceLock;

use gpu_compute::train::{self, AdamW, Arch, Batch, Recipe};
use gpu_sim::cmdproc::{
    CommandProcessor, GNORM_NEEDS, LN_BACK_NEEDS, LN_BACK_RES_NEEDS, LN_FWD_NEEDS,
    MM_TRAIN_GELU_NEEDS, MM_TRAIN_NEEDS, XENT_NEEDS, attn_back_on_cpu, attn_fwd_on_cpu,
    colsum_on_cpu, emb_back_on_cpu, emb_fwd_on_cpu, gelu_tr_on_cpu, gnorm_on_cpu, ln_back_on_cpu,
    ln_back_res_on_cpu, ln_fwd_on_cpu, mm_train_gelu_on_cpu, mm_train_on_cpu, opt_step_on_cpu,
    vadd_on_cpu, xent_on_cpu,
};
use nvidia_ga104::grad_accum::Accum;
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::train_step::{self as ts, PROGRAMS, Plan, Prog};
use nvidia_ga104::transfer;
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
/// The OS's tolerance against the oracle (os-380).
const TOL: f64 = 1e-3;

const VA: u64 = nvidia_ga104::mmu::VA_BASE;
const ZONE: u64 = VA + 0x20_0000;
const REC: u64 = VA + 0x30_0000;
const PUSH: u64 = VA + 0x32_0000;
const PROGS: u64 = VA + 0x40_0000;
const HEAP: u64 = VA + 0x100_0000;

fn prog_va(p: Prog) -> u64 {
    PROGS + 0x1_0000 * p.index() as u64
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

fn initial() -> Vec<Vec<f32>> {
    let mut g = Rng(0x00c1_9e10_2026_1124);
    MINI.tensors()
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
    for p in PROGRAMS {
        let code = p.code();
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
            other => panic!("program neasteptat in PROGRAMS: {other:?}"),
        };
        cp.mem.write(prog_va(p), code);
    }
    // The two fused programs (order 20:11 step 3), for the plans with both fusions.
    for p in [Prog::LnBackRes, Prog::MmTrainGelu] {
        let code = p.code();
        match p {
            Prog::LnBackRes => {
                cp.register_program_with_needs(code, ln_back_res_on_cpu, LN_BACK_RES_NEEDS)
            }
            _ => cp.register_program_with_needs(code, mm_train_gelu_on_cpu, MM_TRAIN_GELU_NEEDS),
        };
        cp.mem.write(prog_va(p), code);
    }
    cp
}

fn submit(cp: &mut CommandProcessor, first: &mut u32, launches: &[ts::Launch]) {
    let (zone, qmds) = ts::pack(launches, prog_va, ZONE).unwrap();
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
    /// `Plan::new` + both fusions + `resident` + `with_recompute`
    FusedRecompute,
}

fn base_plan(kind: Kind) -> Plan {
    let x = &batches()[0].0;
    let p = Plan::new(MINI, B, T, x, HEAP).unwrap();
    match kind {
        Kind::Plain => p.resident().unwrap(),
        Kind::FusedRecompute => p
            .with_fused_back()
            .with_fused_gelu()
            .resident()
            .unwrap()
            .with_recompute()
            .unwrap(),
    }
}

#[derive(Clone, Debug, PartialEq)]
struct Run {
    /// Mean loss of every optimizer step (mean of its micro-batches).
    losses: Vec<f32>,
    norms: Vec<f32>,
    weights: Vec<Vec<f32>>,
    launches: Vec<usize>,
}

/// `steps` optimizer steps of `n` micro-batches; micro-batch i of step s uses batch `pick(s, i)`.
fn run(kind: Kind, n: usize, steps: usize, pick: &dyn Fn(usize, usize) -> usize) -> Run {
    let mut cp = board();
    let params = initial();
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let data = batches();
    let one = base_plan(kind);
    let acc = Accum::new(&one, n).unwrap();
    let p0 = one.rebatch(&data[pick(0, 0)].0).unwrap();
    let d0 = &data[pick(0, 0)];
    put(&mut cp, p0.uploads(&params, &d0.0, &d0.1).unwrap());
    put(&mut cp, acc.uploads(&one));
    let mut first = 0x7000u32;
    let (mut losses, mut norms, mut launches) = (Vec::new(), Vec::new(), Vec::new());
    for s in 0..steps {
        let (mut sum, mut count, mut norm) = (0.0f64, 0usize, f32::NAN);
        for i in 0..n {
            let (x, y) = &data[pick(s, i)];
            let plan = one.rebatch(x).unwrap();
            put(&mut cp, plan.batch_uploads(x, y).unwrap());
            let list = acc
                .micro(&plan, i, Recipe::AdamW513, &opt, s as u32 + 1)
                .unwrap();
            count += list.len();
            submit(&mut cp, &mut first, &list);
            let [(lr, ln), (nr, _)] = plan.step_reads();
            let rows = cp.mem.read_f32s(lr, (ln / 4) as usize).unwrap();
            sum += ts::Outcome::mean_loss(&rows) as f64;
            if i + 1 == n {
                norm = cp.mem.read_f32s(nr, 1).unwrap()[0];
            }
        }
        losses.push((sum / n as f64) as f32);
        norms.push(norm);
        launches.push(count);
    }
    let weights = one
        .unflat(&cp.mem.read_f32s(one.w, one.n_params).unwrap())
        .unwrap();
    Run {
        losses,
        norms,
        weights,
        launches,
    }
}

/// The plain resident path (T202): one batch per optimizer step, `Plan::step`.
fn run_plain(kind: Kind, steps: usize, pick: &dyn Fn(usize) -> usize) -> Run {
    let mut cp = board();
    let params = initial();
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let data = batches();
    let one = base_plan(kind);
    let d0 = &data[pick(0)];
    put(
        &mut cp,
        one.rebatch(&d0.0)
            .unwrap()
            .uploads(&params, &d0.0, &d0.1)
            .unwrap(),
    );
    let mut first = 0x7000u32;
    let (mut losses, mut norms, mut launches) = (Vec::new(), Vec::new(), Vec::new());
    for s in 0..steps {
        let (x, y) = &data[pick(s)];
        let plan = one.rebatch(x).unwrap();
        put(&mut cp, plan.batch_uploads(x, y).unwrap());
        let list = plan.step(Recipe::AdamW513, &opt, s as u32 + 1).unwrap();
        launches.push(list.len());
        submit(&mut cp, &mut first, &list);
        let [(lr, ln), (nr, _)] = plan.step_reads();
        let rows = cp.mem.read_f32s(lr, (ln / 4) as usize).unwrap();
        losses.push(ts::Outcome::mean_loss(&rows));
        norms.push(cp.mem.read_f32s(nr, 1).unwrap()[0]);
    }
    let weights = one
        .unflat(&cp.mem.read_f32s(one.w, one.n_params).unwrap())
        .unwrap();
    Run {
        losses,
        norms,
        weights,
        launches,
    }
}

fn bits(r: &Run) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    (
        r.losses.iter().map(|x| x.to_bits()).collect(),
        r.norms.iter().map(|x| x.to_bits()).collect(),
        r.weights.iter().flatten().map(|x| x.to_bits()).collect(),
    )
}

/// The CPU oracle of PyTorch's accumulation: per micro-batch the mean loss and its gradient (f64 sums, f32), times
/// 1/n (exact), summed left to right in f32; `clip_grad_norm_(1.0)`; one AdamW step.
fn oracle(
    n: usize,
    steps: usize,
    pick: &dyn Fn(usize, usize) -> usize,
) -> (Vec<f32>, Vec<Vec<f32>>) {
    let mut p = initial();
    let mut adam = AdamW::new(&p, LR, 0.9, 0.999, 1e-8, 0.1);
    let data = batches();
    let inv = 1.0 / n as f32;
    let mut losses = Vec::new();
    for s in 0..steps {
        let mut acc: Option<Vec<Vec<f32>>> = None;
        let mut sum = 0.0f64;
        for i in 0..n {
            let (x, y) = &data[pick(s, i)];
            let b = Batch {
                inputs: x,
                targets: y,
                batch: B,
                len: T,
            };
            let (loss, g) = train::loss_and_grad(&MINI, &p, &b).unwrap();
            sum += loss as f64;
            let g: Vec<Vec<f32>> = g
                .into_iter()
                .map(|t| t.into_iter().map(|v| v * inv).collect())
                .collect();
            acc = Some(match acc {
                None => g,
                Some(a) => a
                    .into_iter()
                    .zip(g)
                    .map(|(u, v)| u.into_iter().zip(v).map(|(p, q)| p + q).collect())
                    .collect(),
            });
        }
        let mut g = acc.unwrap();
        losses.push((sum / n as f64) as f32);
        train::clip_grad_norm(&mut g, 1.0);
        adam.step(&mut p, &g).unwrap();
    }
    (losses, p)
}

fn rel_dev(a: &[Vec<f32>], b: &[Vec<f32>]) -> f64 {
    let (mut d, mut n) = (0.0f64, 0.0f64);
    for (x, y) in a.iter().flatten().zip(b.iter().flatten()) {
        d += (*x as f64 - *y as f64).powi(2);
        n += (*y as f64).powi(2);
    }
    (d / n.max(1e-30)).sqrt()
}

/// A1: `grads_only(1.0)` + `opt_only` = `Plan::step`, launch by launch.
#[test]
fn t414a_split_step_is_step() {
    let params = initial();
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    for kind in [Kind::Plain, Kind::FusedRecompute] {
        let p = base_plan(kind);
        for (recipe, step) in [
            (Recipe::AdamW513, 1u32),
            (Recipe::AdamW513, 7),
            (Recipe::Sgd, 2),
        ] {
            let whole = p.step(recipe, &opt, step).unwrap();
            let mut split = p.grads_only(1.0).unwrap();
            split.extend(p.opt_only(recipe, &opt, step).unwrap());
            assert_eq!(split, whole, "{kind:?} {recipe:?} {step}");
        }
        assert!(p.grads_only(0.0).is_err() && p.grads_only(f32::NAN).is_err());
        assert!(p.opt_only(Recipe::AdamW513, &opt, 0).is_err());
    }
}

/// A2 + A5 + A6: n = 1 is `Plan::step`; the launch counts; the refusals; `acc` after the arena.
#[test]
fn t414b_lists_counts_refusals() {
    let params = initial();
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    for kind in [Kind::Plain, Kind::FusedRecompute] {
        let p = base_plan(kind);
        let a1 = Accum::new(&p, 1).unwrap();
        assert_eq!(
            a1.micro(&p, 0, Recipe::AdamW513, &opt, 3).unwrap(),
            p.step(Recipe::AdamW513, &opt, 3).unwrap(),
            "{kind:?}: n = 1"
        );
        assert_eq!(a1.extra_bytes(), 0);
        assert!(a1.uploads(&p).is_empty());
        let fb = p.grads_only(1.0).unwrap().len();
        let lo = p.opt_only(Recipe::AdamW513, &opt, 1).unwrap().len();
        assert_eq!(lo, 3, "{kind:?}: L_opt = 3");
        for n in [2usize, 4, 8] {
            let a = Accum::new(&p, n).unwrap();
            assert!(a.acc >= p.base + p.bytes(), "{kind:?}: acc dupa arena");
            assert_eq!(a.acc % 0x100, 0);
            assert_eq!(a.extra_bytes(), 4 * p.n_params as u64);
            let plans = vec![p.clone(); n];
            let lists = a.step(&plans, Recipe::AdamW513, &opt, 1).unwrap();
            let total: usize = lists.iter().map(Vec::len).sum();
            assert_eq!(total, n * fb + (n - 1) + lo, "{kind:?} n = {n}: A5");
            // micro-batch 0 = the plain forward/backward with g = acc and the scale 1/n; the others write g
            assert!(
                lists[0]
                    .iter()
                    .all(|l| l.prog != Prog::Vadd || l.tag != "adunare:acc")
            );
            assert_eq!(lists[n - 1].last().unwrap().prog, Prog::OptStep);
            assert_eq!(lists[n - 1][fb].tag, "adunare:final");
            for l in &lists[1..n - 1] {
                assert_eq!(l.len(), fb + 1);
                assert_eq!(l[fb].tag, "adunare:acc");
            }
        }
        for n in [0usize, 3, 6, 12, 128] {
            assert!(Accum::new(&p, n).is_err(), "{kind:?}: n = {n} refuzat");
        }
        let a = Accum::new(&p, 2).unwrap();
        assert!(a.micro(&p, 2, Recipe::AdamW513, &opt, 1).is_err());
        assert!(a.micro(&p, 0, Recipe::AdamW513, &opt, 0).is_err());
        assert!(
            a.step(std::slice::from_ref(&p), Recipe::AdamW513, &opt, 1)
                .is_err()
        );
    }
}

/// A3: n = 2 with the same batch twice = the plain step on that batch, bit for bit (3 optimizer steps).
#[test]
fn t414c_same_batch_twice_is_plain_step() {
    for kind in [Kind::Plain, Kind::FusedRecompute] {
        let acc = run(kind, 2, 3, &|s, _| s);
        let plain = run_plain(kind, 3, &|s| s);
        assert_eq!(bits(&acc), bits(&plain), "{kind:?}: A3 bit cu bit");
        assert!(acc.losses.iter().all(|l| l.is_finite() && *l > 0.0));
    }
}

/// A4: n = 4 on 12 different batches, 3 optimizer steps, against the CPU oracle of PyTorch's accumulation.
#[test]
fn t414d_four_micro_batches_vs_oracle() {
    let pick = |s: usize, i: usize| 4 * s + i;
    let (ol, ow) = oracle(4, 3, &pick);
    for kind in [Kind::Plain, Kind::FusedRecompute] {
        let r = run(kind, 4, 3, &pick);
        let dl = r
            .losses
            .iter()
            .zip(&ol)
            .map(|(a, b)| ((a - b) / b).abs() as f64)
            .fold(0.0, f64::max);
        let dw = rel_dev(&r.weights, &ow);
        eprintln!(
            "T414d {kind:?}: pierderi {:?} / oracol {ol:?}; abaterea greutatilor {dw:.3e}, a pierderilor {dl:.3e}",
            r.losses
        );
        assert!(dl < TOL && dw < TOL, "{kind:?}: A4 oracolul");
        // the accumulation is not the plain step on the first micro-batch
        let plain = run_plain(kind, 3, &|s| 4 * s);
        assert!(
            rel_dev(&r.weights, &plain.weights) > 10.0 * dw,
            "{kind:?}: adunarea conteaza"
        );
        let start = initial();
        assert!(
            rel_dev(&r.weights, &start) > 10.0 * dw,
            "{kind:?}: greutatile s-au miscat"
        );
    }
}

/// A7, CALCUL (not measured): the board memory and traffic of the accumulation for #513.
#[test]
fn t414e_cost_513_calcul() {
    let n_params: usize = train::M513.tensors().iter().map(|t| t.elements()).sum();
    let bytes = 4 * n_params as u64;
    let traffic = Accum::vadd_traffic(n_params);
    eprintln!(
        "T414e #513: n_params {n_params}, acc {:.1} MB, vadd {:.2} GB -> {:.2}-{:.2} ms (450-600 GB/s, CALCUL)",
        bytes as f64 / 1e6,
        traffic as f64 / 1e9,
        traffic as f64 / 600e6,
        traffic as f64 / 450e6
    );
    assert!(
        (95_000_000..=101_000_000).contains(&n_params),
        "#513 ~98 mil."
    );
    assert!((380_000_000..=404_000_000).contains(&bytes));
    let ms_hi = traffic as f64 / 450e6;
    let ms_lo = traffic as f64 / 600e6;
    assert!(ms_lo > 1.9 && ms_hi < 2.7, "A7: 2,0-2,6 ms pe vadd");
}
