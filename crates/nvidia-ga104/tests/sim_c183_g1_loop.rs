//! C-183 G1 — T418, SIMULARE: **the long training loop** (`gpu_compute::run_loop`) driving the engine's optimizer
//! steps on the simulated board — the rate after the clock written into `AdamW::lr` before every step's launch list,
//! N = 2 micro-batches (`grad_accum::Accum`), clipping 1.0, the stop on a loss that is not finite — and the trained
//! weights read back from the board written as a KGR1 F32 file (`gpu_compute::kgr1`). The clock is the test's: 1 s per
//! optimizer step, budget 50 s, warm-up 20 s, cool-down 30 s, so every step has its own rate (the first one 0).
//! Predictions R1–R9 written before the code: `docs/C-183_G1_BUCLA_LUNGA.md`. Nothing here runs on the RTX 3070 Ti.

use gpu_compute::card::{ModelCard, Quant};
use gpu_compute::kgr1;
use gpu_compute::run_loop::{After, ClockLr, LongRun, Next, RunConfig, StopReason};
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

/// The small model of the golden step (vocabulary 256, context 32, E 64, 4 heads, 2 layers).
const A: Arch = train::MIC;
const B: usize = 2;
const T: usize = 32;
/// Micro-batches per optimizer step.
const N: usize = 2;
const PEAK: f64 = 1e-3;
const INIT_HALF_WIDTH: f64 = 0.034_641_016;
/// The OS's tolerance against the oracle (os-380).
const TOL: f64 = 1e-3;

fn clock() -> ClockLr {
    ClockLr {
        peak: PEAK,
        warmup_s: 20.0,
        cooldown_s: 30.0,
    }
}

fn cfg(max_steps: u64, lr: ClockLr) -> RunConfig {
    RunConfig {
        budget_s: 50.0,
        max_steps,
        lr,
        patch_s: 0.0,
        micro: N as u64,
        batch: B as u64,
        ctx: T as u64,
        signal_every_s: 10.0,
    }
}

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

fn initial() -> Vec<Vec<f32>> {
    let mut g = Rng(0x00c1_83a1_2026_1205);
    A.tensors()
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

/// Micro-batch `i` of optimizer step `step` (1, 2, …): two rows of 33 symbols, from its own seed (the same on the board
/// and in the oracle, whatever the order).
fn batch(step: u64, i: usize) -> (Vec<u32>, Vec<u32>) {
    let mut g = Rng(0x5eed_0418_0000_0000 ^ (step << 8) ^ i as u64);
    let (mut inp, mut tgt) = (Vec::new(), Vec::new());
    for _ in 0..B {
        let row: Vec<u32> = (0..=T)
            .map(|_| (g.next() % A.vocab as u64) as u32)
            .collect();
        inp.extend_from_slice(&row[..T]);
        tgt.extend_from_slice(&row[1..]);
    }
    (inp, tgt)
}

struct Out {
    losses: Vec<f32>,
    lrs: Vec<f64>,
    signals: Vec<u64>,
    stop: Option<StopReason>,
    steps: u64,
    weights: Vec<Vec<f32>>,
    /// The first f32 of the board's m area after the run (AdamW's first moment).
    m_nonzero: usize,
}

/// The loop on the simulated board. `nan_before`: write NaN into `ln.bias` on the board before that step.
fn board_run(c: RunConfig, nan_before: Option<u64>) -> Out {
    let mut cp = board();
    let params = initial();
    let mut opt = AdamW::new(&params, PEAK, 0.9, 0.999, 1e-8, 0.1);
    let (x0, y0) = batch(1, 0);
    let one = Plan::new(A, B, T, &x0, HEAP).unwrap().resident().unwrap();
    let acc = Accum::new(&one, N).unwrap();
    put(&mut cp, one.uploads(&params, &x0, &y0).unwrap());
    put(&mut cp, acc.uploads(&one));
    let mut first = 0x7000u32;
    let mut run = LongRun::new(c);
    let (mut losses, mut lrs, mut signals, mut stop) = (Vec::new(), Vec::new(), Vec::new(), None);
    let mut now = 0.0f64;
    loop {
        let (step, lr) = match run.next(now) {
            Next::Stop(_) => break,
            Next::Step { step, lr, .. } => (step, lr),
        };
        if nan_before == Some(step) {
            let off = one.w + 4 * (one.n_params - A.n_emb) as u64;
            cp.mem.write(
                off,
                &vec![f32::NAN; A.n_emb]
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<_>>(),
            );
        }
        opt.lr = lr;
        lrs.push(lr);
        let (mut sum, mut norm) = (0.0f64, f32::NAN);
        for i in 0..N {
            let (x, y) = batch(step, i);
            let plan = one.rebatch(&x).unwrap();
            put(&mut cp, plan.batch_uploads(&x, &y).unwrap());
            let list = acc
                .micro(&plan, i, Recipe::AdamW513, &opt, step as u32)
                .unwrap();
            submit(&mut cp, &mut first, &list);
            let [(lr_va, ln), (nr, _)] = plan.step_reads();
            let rows = cp.mem.read_f32s(lr_va, (ln / 4) as usize).unwrap();
            sum += ts::Outcome::mean_loss(&rows) as f64;
            if i + 1 == N {
                norm = cp.mem.read_f32s(nr, 1).unwrap()[0];
            }
        }
        let loss = (sum / N as f64) as f32;
        losses.push(loss);
        now += 1.0;
        match run.after_step(loss, norm, now).unwrap() {
            After::Continue => {}
            After::Signal(s) => signals.push(s.steps),
            After::Stop(r, _) => {
                stop = Some(r);
                break;
            }
        }
    }
    let steps = run.steps();
    let weights = one
        .unflat(&cp.mem.read_f32s(one.w, one.n_params).unwrap())
        .unwrap();
    let m_nonzero = cp
        .mem
        .read_f32s(one.m, one.n_params)
        .unwrap()
        .iter()
        .filter(|x| **x != 0.0)
        .count();
    Out {
        losses,
        lrs,
        signals,
        stop,
        steps,
        weights,
        m_nonzero,
    }
}

/// The CPU oracle: the same micro-batches, loss ÷ N (exact), gradients summed in order, clipping 1.0, AdamW with
/// the rate of `lr(step)` computed here, independently of the loop.
fn oracle(steps: u64, lr: &dyn Fn(u64) -> f64) -> (Vec<f32>, Vec<Vec<f32>>) {
    let mut p = initial();
    let mut adam = AdamW::new(&p, PEAK, 0.9, 0.999, 1e-8, 0.1);
    let inv = 1.0 / N as f32;
    let mut losses = Vec::new();
    for s in 1..=steps {
        let mut acc: Option<Vec<Vec<f32>>> = None;
        let mut sum = 0.0f64;
        for i in 0..N {
            let (x, y) = batch(s, i);
            let b = Batch {
                inputs: &x,
                targets: &y,
                batch: B,
                len: T,
            };
            let (loss, g) = train::loss_and_grad(&A, &p, &b).unwrap();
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
        losses.push((sum / N as f64) as f32);
        train::clip_grad_norm(&mut g, 1.0);
        adam.lr = lr(s);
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

fn bits(v: &[Vec<f32>]) -> Vec<u32> {
    v.iter().flatten().map(|x| x.to_bits()).collect()
}

/// R2 + R4 + R5 + R7 on one long run: 50 optimizer steps × N = 2, the rate after the clock, against the oracle;
/// the same run at a fixed rate is far from it; the trained weights round-trip through a KGR1 F32 file bit for bit.
#[test]
fn t418b_long_loop_vs_oracle_and_kgr1() {
    let r = board_run(cfg(0, clock()), None);
    assert_eq!(r.steps, 50, "R2: 50 de pasi");
    assert!(r.stop.is_none());
    assert_eq!(r.signals, [10, 20, 30, 40, 50], "R2: semnalele");
    // the rates the loop handed out are the clock's, every one different, the first 0
    for (k, lr) in r.lrs.iter().enumerate() {
        assert_eq!(lr.to_bits(), clock().at(k as f64, 50.0).to_bits());
    }
    assert_eq!(r.lrs[0], 0.0);
    assert!(r.lrs.windows(2).all(|w| w[0] != w[1]));

    let (ol, ow) = oracle(50, &|s| clock().at((s - 1) as f64, 50.0));
    let dl = r
        .losses
        .iter()
        .zip(&ol)
        .map(|(a, b)| ((a - b) / b).abs() as f64)
        .fold(0.0, f64::max);
    let dw = rel_dev(&r.weights, &ow);
    let start = initial();
    let moved = rel_dev(&r.weights, &start);
    eprintln!(
        "T418b: pierderi pas 1 {:.4} / 50 {:.4} (oracol {:.4} / {:.4}); abaterea pierderilor {dl:.3e}, a greutatilor {dw:.3e}; greutatile s-au miscat {moved:.3e}",
        r.losses[0], r.losses[49], ol[0], ol[49]
    );
    assert!(dl < TOL && dw < TOL, "R4: oracolul");
    assert!(moved > 10.0 * dw, "greutatile s-au miscat");

    // R5: the fixed rate gives other weights (the rate really reaches the board)
    let fixed = ClockLr {
        peak: PEAK,
        warmup_s: 0.0,
        cooldown_s: 0.0,
    };
    let rf = board_run(cfg(0, fixed), None);
    let apart = rel_dev(&rf.weights, &r.weights);
    eprintln!("T418b: rata fixa fata de rata dupa ceas {apart:.3e}");
    assert!(apart > 10.0 * dw, "R5: rata conteaza");

    // R7: board weights -> KGR1 F32 -> read back = the same bits; the card
    let keys = kgr1::kronos_f32_keys(&A, "T418 SIMULARE", None);
    let f = kgr1::write_f32(&A, &keys, &r.weights).unwrap();
    let back = kgr1::params_for(&A, kgr1::read_f32(&f).unwrap()).unwrap();
    assert_eq!(bits(&back), bits(&r.weights), "R7: aceiasi biti");
    let card = ModelCard::from_kgr1(&f).unwrap();
    assert_eq!(card.quant, Quant::F32);
    assert!(card.tied_head);
    assert_eq!(card.form(), (A.layers, A.heads, A.n_emb, A.ctx, A.vocab));
    // the pieces the OS writes one after the other are the same file
    let specs = A.tensors();
    let mut pieces = kgr1::header_f32(&keys, &specs);
    for t in &r.weights {
        pieces.extend_from_slice(&kgr1::tensor_bytes(t));
    }
    assert_eq!(pieces, f);
    eprintln!("T418b: fisierul KGR1 F32 {} octeti", f.len());
}

/// R6: step 1 has the rate 0 — the weights stay the start weights bit for bit, AdamW's m has moved.
#[test]
fn t418c_rate_zero_first_step() {
    let r = board_run(cfg(1, clock()), None);
    assert_eq!(r.steps, 1);
    assert_eq!(r.lrs, [0.0]);
    assert_eq!(r.stop, None);
    assert_eq!(
        bits(&r.weights),
        bits(&initial()),
        "R6: greutatile neatinse"
    );
    assert!(r.m_nonzero > 1000, "R6: m s-a miscat ({})", r.m_nonzero);
}

/// R3: NaN put by hand into `ln.bias` on the board before step 4 — the loop stops after step 4, nothing after it.
#[test]
fn t418d_nan_stops_the_loop() {
    let r = board_run(cfg(0, clock()), Some(4));
    assert!(r.losses[..3].iter().all(|l| l.is_finite()));
    assert!(!r.losses[3].is_finite());
    assert_eq!(r.losses.len(), 4);
    assert_eq!(r.steps, 4);
    assert!(
        matches!(r.stop, Some(StopReason::NotFinite { step: 4, .. })),
        "{:?}",
        r.stop
    );
}
