//! C-170 G3 (b) step 2 — T415, SIMULARE: **gradient accumulation on the mixed step** (`Plan::step_mixed_accum`,
//! `grad_accum::Accum::micro_mixed`): the backward pass keeps the loss scale S, the optimizer runs on S·n; the step's
//! list is cut at its first `opt:` launch (`grad_accum::opt_start`). On the shape of the OS's `antrenare mini`
//! (vocabulary 16 384, context 32, E 64, 4 heads, 2 layers, batch 2 × 32, AdamW lr 1e-3, clipping 1.0, S = 1024),
//! every matmul on `mm_tc` / `mm_tc_gelu` (the tensor-core model). Predictions M1–M7 written before the code:
//! `docs/C-170_G3_ADUNAREA_LOTURILOR.md` §6 (commit `e264c3e`). Nothing here runs on the RTX 3070 Ti.

use std::sync::OnceLock;

use gpu_compute::train::{self, AdamW, Arch, Batch, Recipe};
use gpu_sim::cmdproc::{
    CommandProcessor, GNORM_NEEDS, LN_BACK_NEEDS, LN_BACK_RES_NEEDS, LN_FWD_NEEDS,
    MM_TC_GELU_NEEDS, MM_TC_NEEDS, MM_TRAIN_GELU_NEEDS, MM_TRAIN_NEEDS, Needs, XENT_NEEDS,
    attn_back_on_cpu, attn_back_tile_on_cpu, attn_back_tile0_on_cpu, attn_fwd_on_cpu,
    attn_fwd_tile_on_cpu, attn_p_on_cpu, attn_p_tile_on_cpu, colsum_on_cpu, emb_back_on_cpu,
    emb_fwd_on_cpu, gelu_tr_on_cpu, gnorm_on_cpu, ln_back_on_cpu, ln_back_res_on_cpu,
    ln_fwd_on_cpu, mm_tc_gelu_on_cpu, mm_tc_on_cpu, mm_train_gelu_on_cpu, mm_train_on_cpu,
    opt_step_on_cpu, vadd_on_cpu, xent_on_cpu,
};
use nvidia_ga104::grad_accum::{self as ga, Accum};
use nvidia_ga104::mm_tc::MM_TC;
use nvidia_ga104::mm_tc_gelu::MM_TC_GELU;
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::train_step::{
    self as ts, LOSS_SCALE, MIX_TOL_LOSS_REL, MIX_TOL_W_REL_NORM, MixedLaunch, PROGRAMS_ALL_FUSED2,
    Plan, Prog,
};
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

fn base_plan(kind: Kind) -> Plan {
    let x = &batches()[0].0;
    let p = Plan::new(MINI, B, T, x, HEAP).unwrap();
    match kind {
        Kind::Plain => p.resident().unwrap(),
        Kind::Fused => p.with_fused_back().with_fused_gelu().resident().unwrap(),
    }
}

/// What a run leaves (as T414's `Run`).
#[derive(Clone, Debug, PartialEq)]
struct Run {
    losses: Vec<f32>,
    norms: Vec<f32>,
    /// `res + 20` after each optimizer step: the coefficient `opt_step` read (c/S at the plain mixed step).
    coefs: Vec<f32>,
    weights: Vec<Vec<f32>>,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Upload {
    /// `Accum::mixed_uploads` (1/(S·n)).
    Right,
    /// M7, planted: `Plan::mixed_uploads(S)` (1/S) — the likely mistake of the binding.
    PlainInvS,
}

/// `steps` optimizer steps of `n` micro-batches on the mixed step; micro-batch i of step s uses batch `pick(s, i)`.
/// `n = 1` = the plain mixed step (`Accum::micro_mixed` gives `Plan::step_mixed`).
fn run(
    kind: Kind,
    n: usize,
    steps: usize,
    pick: &dyn Fn(usize, usize) -> usize,
    up: Upload,
) -> Run {
    let mut cp = board();
    let params = initial();
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let data = batches();
    let one = base_plan(kind);
    let acc = Accum::new(&one, n).unwrap();
    let d0 = &data[pick(0, 0)];
    put(
        &mut cp,
        one.rebatch(&d0.0)
            .unwrap()
            .uploads(&params, &d0.0, &d0.1)
            .unwrap(),
    );
    put(&mut cp, acc.uploads(&one));
    put(
        &mut cp,
        match up {
            Upload::Right => acc.mixed_uploads(&one, S).unwrap(),
            Upload::PlainInvS => one.mixed_uploads(S).unwrap(),
        },
    );
    let mut first = 0x7000u32;
    let (mut losses, mut norms, mut coefs) = (Vec::new(), Vec::new(), Vec::new());
    for s in 0..steps {
        let (mut sum, mut norm, mut coef) = (0.0f64, f32::NAN, f32::NAN);
        for i in 0..n {
            let (x, y) = &data[pick(s, i)];
            let plan = one.rebatch(x).unwrap();
            put(&mut cp, plan.batch_uploads(x, y).unwrap());
            let list = acc
                .micro_mixed(&plan, i, Recipe::AdamW513, &opt, s as u32 + 1, S)
                .unwrap();
            submit(&mut cp, &mut first, &list);
            let [(lr, ln), (nr, _)] = plan.step_reads();
            let rows = cp.mem.read_f32s(lr, (ln / 4) as usize).unwrap();
            sum += ts::Outcome::mean_loss(&rows) as f64;
            if i + 1 == n {
                norm = cp.mem.read_f32s(nr, 1).unwrap()[0];
                coef = cp.mem.read_f32s(plan.res + ts::RES_COEF_MIXED, 1).unwrap()[0];
            }
        }
        losses.push((sum / n as f64) as f32);
        norms.push(norm);
        coefs.push(coef);
    }
    let weights = one
        .unflat(&cp.mem.read_f32s(one.w, one.n_params).unwrap())
        .unwrap();
    Run {
        losses,
        norms,
        coefs,
        weights,
    }
}

/// The CPU oracle of PyTorch's accumulation (as T414's): loss/n, sum in order, clipping 1.0, one AdamW step.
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

fn max_rel(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| ((x - y) / y).abs() as f64)
        .fold(0.0, f64::max)
}

/// M1 + M2 + M6: the lists.
#[test]
fn t415a_lists_cut_counts_refusals() {
    let params = initial();
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    for kind in [Kind::Plain, Kind::Fused] {
        let p = base_plan(kind);
        for step in [1u32, 5] {
            let plain = p.step_mixed(Recipe::AdamW513, &opt, step, S).unwrap();
            // M1
            assert_eq!(
                p.step_mixed_accum(Recipe::AdamW513, &opt, step, S, 1)
                    .unwrap(),
                plain,
                "{kind:?}: M1"
            );
            let a1 = Accum::new(&p, 1).unwrap();
            assert_eq!(
                a1.micro_mixed(&p, 0, Recipe::AdamW513, &opt, step, S)
                    .unwrap(),
                plain,
                "{kind:?}: M1 micro_mixed"
            );
            let cut = ga::opt_start(&plain).unwrap();
            let tags: Vec<&str> = plain[cut..].iter().map(MixedLaunch::tag).collect();
            assert_eq!(
                tags,
                [
                    "opt:norma-parti",
                    "opt:norma-taiere",
                    ts::TAG_UNSCALE,
                    "opt:pas"
                ],
                "{kind:?}: M2 partea de dupa"
            );
            assert!(plain[..cut].iter().all(|l| !l.tag().starts_with("opt:")));
            for n in [2usize, 4, 8] {
                // M2: the part before the cut is step_mixed's; after it only the norm's threshold moves
                let l = p
                    .step_mixed_accum(Recipe::AdamW513, &opt, step, S, n)
                    .unwrap();
                assert_eq!(ga::opt_start(&l), Some(cut));
                assert_eq!(l[..cut], plain[..cut], "{kind:?} n = {n}: M2 inainte");
                assert_eq!(l.len(), plain.len());
                let diff: Vec<&str> = l[cut..]
                    .iter()
                    .zip(&plain[cut..])
                    .filter(|(a, b)| a != b)
                    .map(|(a, _)| a.tag())
                    .collect();
                assert_eq!(
                    diff,
                    ["opt:norma-parti", "opt:norma-taiere"],
                    "{kind:?} n = {n}: M2 doar pragul normei"
                );
                let a = Accum::new(&p, n).unwrap();
                let plans = vec![p.clone(); n];
                let lists: Vec<Vec<MixedLaunch>> = (0..n)
                    .map(|i| {
                        a.micro_mixed(&plans[i], i, Recipe::AdamW513, &opt, step, S)
                            .unwrap()
                    })
                    .collect();
                assert_eq!(lists[0].len(), cut);
                for li in &lists[1..n - 1] {
                    assert_eq!(li.len(), cut + 1);
                    assert_eq!(li[cut].tag(), "adunare:acc");
                    assert_eq!(li[..cut], plain[..cut]);
                }
                let last = &lists[n - 1];
                assert_eq!(last.len(), plain.len() + 1);
                assert_eq!(last[cut].tag(), "adunare:final");
                assert_eq!(last[cut + 1..], l[cut..]);
                // micro-batch 0 = the plan with g = acc: no launch names the plan's g
                let mut pa = p.clone();
                pa.g = a.acc;
                let la = pa
                    .step_mixed_accum(Recipe::AdamW513, &opt, step, S, n)
                    .unwrap();
                assert_eq!(lists[0][..], la[..cut]);
            }
        }
        // M6
        for n in [0usize, 3, 6, 128] {
            assert!(
                p.step_mixed_accum(Recipe::AdamW513, &opt, 1, S, n).is_err(),
                "n = {n}"
            );
        }
        let a = Accum::new(&p, 4).unwrap();
        assert!(a.opt_scale(1000.0).is_err());
        assert!(a.opt_scale(8_388_608.0).is_err(), "S*n > 2^24");
        assert_eq!(a.opt_scale(S).unwrap(), 4.0 * S);
        assert!(a.micro_mixed(&p, 4, Recipe::AdamW513, &opt, 1, S).is_err());
        assert!(a.micro_mixed(&p, 0, Recipe::AdamW513, &opt, 0, S).is_err());
        assert!(
            a.micro_mixed(&p, 0, Recipe::AdamW513, &opt, 1, 3.0)
                .is_err()
        );
        let up = a.mixed_uploads(&p, S).unwrap();
        assert_eq!(
            up,
            vec![(
                p.res + ts::RES_INV_SCALE,
                (1.0f32 / (4.0 * S)).to_le_bytes().to_vec()
            )]
        );
        assert_eq!(
            Accum::new(&p, 1).unwrap().mixed_uploads(&p, S).unwrap(),
            p.mixed_uploads(S).unwrap()
        );
    }
}

/// M3: n = 2 with the same batch twice = the plain mixed step on that batch, bit for bit; the norm exactly doubled.
#[test]
fn t415b_same_batch_twice_is_the_mixed_step() {
    for kind in [Kind::Plain, Kind::Fused] {
        let acc = run(kind, 2, 3, &|s, _| s, Upload::Right);
        let plain = run(kind, 1, 3, &|s, _| s, Upload::Right);
        let lb = |r: &Run| r.losses.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let wb = |r: &Run| {
            r.weights
                .iter()
                .flatten()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        };
        assert_eq!(lb(&acc), lb(&plain), "{kind:?}: M3 pierderile");
        let twice: Vec<u32> = plain.norms.iter().map(|x| (2.0 * x).to_bits()).collect();
        let got: Vec<u32> = acc.norms.iter().map(|x| x.to_bits()).collect();
        assert_eq!(got, twice, "{kind:?}: M3 norma = 2 x");
        let differ = wb(&acc)
            .iter()
            .zip(wb(&plain))
            .filter(|(a, b)| **a != *b)
            .count();
        eprintln!(
            "T415b {kind:?}: norme {:?} / {:?}; greutati diferite {differ} din {}",
            acc.norms,
            plain.norms,
            wb(&plain).len()
        );
        assert_eq!(differ, 0, "{kind:?}: M3 greutatile bit cu bit");
    }
}

/// M4: n = 4 on 12 different batches, 3 optimizer steps, against the CPU oracle of PyTorch's accumulation.
#[test]
fn t415c_four_micro_batches_vs_oracle() {
    let pick = |s: usize, i: usize| 4 * s + i;
    let (ol, ow) = oracle(4, 3, &pick);
    let pick1 = |s: usize, _: usize| 4 * s;
    let (_, ow1) = oracle(1, 3, &pick1);
    for kind in [Kind::Plain, Kind::Fused] {
        let r = run(kind, 4, 3, &pick, Upload::Right);
        let dl = max_rel(&r.losses, &ol);
        let dw = rel_dev(&r.weights, &ow);
        // the plain mixed step against its own oracle, from the same start
        let r1 = run(kind, 1, 3, &pick1, Upload::Right);
        let dw1 = rel_dev(&r1.weights, &ow1);
        eprintln!(
            "T415c {kind:?}: pierderi {:?} / oracol {ol:?}; abaterea pierderilor {dl:.3e}, a greutatilor {dw:.3e} \
             (pasul mixt fara adunare: {dw1:.3e})",
            r.losses
        );
        assert!(dl < MIX_TOL_LOSS_REL, "{kind:?}: M4 pierderile");
        assert!(dw < MIX_TOL_W_REL_NORM, "{kind:?}: M4 greutatile");
        assert!(
            dw <= 3.0 * dw1.max(1e-7),
            "{kind:?}: M4 cel mult 3 x pasul mixt"
        );
        assert!(
            rel_dev(&r.weights, &r1.weights) > 10.0 * dw,
            "{kind:?}: adunarea conteaza"
        );
    }
}

/// M5: the part before the cut of the plan with g = acc writes no byte of the plan's g.
#[test]
fn t415d_first_micro_batch_leaves_g_alone() {
    let params = initial();
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let data = batches();
    for kind in [Kind::Plain, Kind::Fused] {
        let mut cp = board();
        let one = base_plan(kind);
        let acc = Accum::new(&one, 4).unwrap();
        let (x, y) = &data[0];
        let plan = one.rebatch(x).unwrap();
        put(&mut cp, plan.uploads(&params, x, y).unwrap());
        put(&mut cp, acc.uploads(&one));
        put(&mut cp, acc.mixed_uploads(&one, S).unwrap());
        let pattern: Vec<u8> = (0..4 * one.n_params)
            .map(|k| (k * 37 % 251) as u8)
            .collect();
        cp.mem.write(one.g, &pattern);
        let mut first = 0x7000u32;
        let list = acc
            .micro_mixed(&plan, 0, Recipe::AdamW513, &opt, 1, S)
            .unwrap();
        submit(&mut cp, &mut first, &list);
        let mut after = vec![0u8; 4 * one.n_params];
        cp.mem.read(one.g, &mut after).unwrap();
        assert!(after == pattern, "{kind:?}: M5 g atins de micro-lotul 0");
        let a = cp.mem.read_f32s(acc.acc, one.n_params).unwrap();
        assert!(
            a.iter().all(|v| v.is_finite()) && a.iter().any(|v| *v != 0.0),
            "{kind:?}: acc scris"
        );
    }
}

/// M7: binding the accumulation with the plain step's 1/S (instead of 1/(S·n)) is caught — on the coefficient
/// `opt_step` reads (exactly n times too big), not on the weights: AdamW is almost blind to a constant factor on the
/// gradient (only its ε sees it), so the weights move only a little (T415e prints how much).
#[test]
fn t415e_plain_inverse_scale_is_caught() {
    let pick = |s: usize, i: usize| 4 * s + i;
    let (_, ow) = oracle(4, 3, &pick);
    let right = run(Kind::Plain, 4, 3, &pick, Upload::Right);
    let wrong = run(Kind::Plain, 4, 3, &pick, Upload::PlainInvS);
    let (dr, dw) = (rel_dev(&right.weights, &ow), rel_dev(&wrong.weights, &ow));
    eprintln!(
        "T415e: abaterea greutatilor cu 1/(S*n) {dr:.3e}, cu 1/S {dw:.3e}; coeficientii {:?} / {:?}",
        right.coefs, wrong.coefs
    );
    // step 1: the same gradients and norm, so the coefficient is exactly 4 x too big
    assert_eq!(
        wrong.coefs[0].to_bits(),
        (4.0 * right.coefs[0]).to_bits(),
        "M7: 1/S se vede"
    );
    for c in &right.coefs {
        let c_true = *c as f64 * (4.0 * S) as f64;
        assert!(
            c_true > 0.0 && c_true <= 1.0,
            "coeficientul de taiere in (0, 1]"
        );
    }
    assert!(dw > dr, "M7: greutatile se departeaza (putin) de oracol");
}
