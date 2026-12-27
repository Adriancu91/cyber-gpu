//! C-205 p. 2, the completion Kronos asked for (`stare/kronos.md`, 22 Dec 08:17: "how much new OS code for 16 layers
//! and what step"), T495, **SIMULARE**: `Accum::micro_mixed_shared` + `Accum::first_copy` — every micro-batch of the
//! mixed accumulation on the **same plan** (`g`), micro-batch 0 followed by the copy `acc = g` (the copy program),
//! instead of micro-batch 0 on a copy of the plan with `g = acc`. Then the part before the cut is the same list for
//! every micro-batch, so the OS can run the n chains on one set of chain zones and tables (no n − 1 copies: ~1.1 GiB
//! at 6 × 4 and 12 layers, ~1.4 GiB at 16 layers, `docs/C-205_MARIMEA_PE_PLACA.md`). Predictions Z1–Z4 written before
//! this code: `docs/C-205_ZONE_COMUNE.md` §3. Same shape as T415 (`sim_c170_g3_accum_mixed.rs`, the OS's `antrenare
//! mini`). Nothing here runs on the RTX 3070 Ti.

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

fn initial() -> Vec<Vec<f32>> {
    initial_for(MINI)
}

fn initial_for(arch: Arch) -> Vec<Vec<f32>> {
    let mut g = Rng(0x00c1_9e10_2026_1124);
    arch.tensors()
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
    assert!(submit_try(cp, first, launches), "lista refuzata de SIM");
}

/// [`submit`] that reports a refusal of the simulated board (e.g. `mm_tc` on non-finite f16 inputs) instead of
/// panicking.
fn submit_try(cp: &mut CommandProcessor, first: &mut u32, launches: &[MixedLaunch]) -> bool {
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
    let ok = cp.run_gpfifo(&[(e.entry0, e.entry1)]).is_ok();
    *first = first.wrapping_add(n as u32 + 1);
    ok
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
    base_plan_for(MINI, kind)
}

fn base_plan_for(arch: Arch, kind: Kind) -> Plan {
    let x = &batches()[0].0;
    let p = Plan::new(arch, B, T, x, HEAP).unwrap();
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
    /// T532: (step, micro-batch) of the first list the simulated board refused; the run stops there.
    refused: Option<(usize, usize)>,
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// `steps` optimizer steps of `n` micro-batches (batch `(s·n + i) % NB`); `shared` = `micro_mixed_shared` + the copy
/// after micro-batch 0, else today's `micro_mixed`.
fn run(kind: Kind, n: usize, steps: usize, shared: bool) -> Run {
    run_full(MINI, kind, n, steps, shared, false)
}

/// T532 (ZERO-ACC): bytes that are anything but zero — quiet / signalling NaN, ±inf, the largest f32, random bits.
fn garbage(bytes: usize) -> Vec<u8> {
    let mut g = Rng(0x2e40_acc0_2026_1227);
    let pick = [
        0x7fc0_0001u32,
        0x7f80_0001,
        0x7f80_0000,
        0xff80_0000,
        0x7f7f_ffff,
        0xff7f_ffff,
    ];
    (0..bytes / 4)
        .flat_map(|i| {
            let r = g.next();
            let w = if i % 3 == 0 {
                pick[(r % pick.len() as u64) as usize]
            } else {
                (r >> 7) as u32
            };
            w.to_le_bytes()
        })
        .collect()
}

/// [`run`] on `arch` (its `ctx` may exceed the text length `T`); `dirty` = `acc` starts as [`garbage`] instead of
/// [`Accum::uploads`]' zeros.
fn run_full(arch: Arch, kind: Kind, n: usize, steps: usize, shared: bool, dirty: bool) -> Run {
    let mut cp = board_with_copy();
    let params = initial_for(arch);
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let data = batches();
    let one = base_plan_for(arch, kind);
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
    if dirty {
        cp.mem.write(acc.acc, &garbage(acc.extra_bytes() as usize));
    } else {
        put(&mut cp, acc.uploads(&one));
    }
    put(&mut cp, acc.mixed_uploads(&one, S).unwrap());
    let mut first = 0x7000u32;
    let (mut losses, mut norms) = (Vec::new(), Vec::new());
    let mut refused = None;
    'run: for s in 0..steps {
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
            if !submit_try(&mut cp, &mut first, &list) {
                refused = Some((s + 1, i));
                break 'run;
            }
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
        refused,
    }
}

/// Z1: the lists. The part before the cut is one list for every micro-batch of a plan; micro-batch 0 never names
/// `acc`; 1 … n−1 are today's; n = 1 is the plain mixed step; the copy and the refusals.
#[test]
fn t495a_one_list_for_every_micro_batch() {
    for kind in [Kind::Plain, Kind::Fused] {
        let p = base_plan(kind);
        let opt = AdamW::new(&initial(), LR, 0.9, 0.999, 1e-8, 0.1);
        let one = Accum::new(&p, 1).unwrap();
        assert_eq!(
            one.micro_mixed_shared(&p, 0, Recipe::AdamW513, &opt, 2, S)
                .unwrap(),
            p.step_mixed(Recipe::AdamW513, &opt, 2, S).unwrap(),
            "{kind:?}: Z1 n = 1"
        );
        assert!(one.first_copy(&p).is_err(), "{kind:?}: Z1 n = 1 fara acc");
        for n in [2usize, 4, 8] {
            let a = Accum::new(&p, n).unwrap();
            let l: Vec<Vec<MixedLaunch>> = (0..n)
                .map(|i| {
                    a.micro_mixed_shared(&p, i, Recipe::AdamW513, &opt, 3, S)
                        .unwrap()
                })
                .collect();
            for (i, li) in l.iter().enumerate().skip(1) {
                assert_eq!(
                    *li,
                    a.micro_mixed(&p, i, Recipe::AdamW513, &opt, 3, S).unwrap(),
                    "{kind:?} n = {n}: Z1 micro-lotul {i} = cel de azi"
                );
            }
            let cut = l[0].len();
            assert!(cut > 0);
            assert_eq!(
                ga::opt_start(&l[0]),
                None,
                "{kind:?} n = {n}: Z1 fara optimizator"
            );
            for (i, li) in l.iter().enumerate().skip(1) {
                assert_eq!(
                    li[..cut],
                    l[0][..],
                    "{kind:?} n = {n}: Z1 aceeasi parte la micro-lotul {i}"
                );
            }
            // Today's micro-batch 0 differs (it writes into acc); the shared one does not.
            let today0 = a.micro_mixed(&p, 0, Recipe::AdamW513, &opt, 3, S).unwrap();
            assert_eq!(today0.len(), cut);
            assert_ne!(
                today0, l[0],
                "{kind:?} n = {n}: azi micro-lotul 0 e pe g = acc"
            );
            let mut on_acc = p.clone();
            on_acc.g = a.acc;
            let mut want = on_acc
                .step_mixed_accum(Recipe::AdamW513, &opt, 3, S, n)
                .unwrap();
            want.truncate(cut);
            assert_eq!(today0, want);
            let c = a.first_copy(&p).unwrap();
            assert_eq!(
                (c.src, c.dst, c.bytes),
                (p.g, a.acc, 4 * p.n_params as u64),
                "{kind:?} n = {n}: Z1 copia"
            );
            assert!(
                a.micro_mixed_shared(&p, 0, Recipe::AdamW513, &opt, 0, S)
                    .is_err()
            );
            assert!(
                a.micro_mixed_shared(&p, 0, Recipe::AdamW513, &opt, 1, 3.0)
                    .is_err()
            );
            assert!(
                a.micro_mixed_shared(&p, n, Recipe::AdamW513, &opt, 1, S)
                    .is_err()
            );
        }
        // A plan whose acc is not this accumulation's (another size) is refused.
        let a4 = Accum::new(&p, 4).unwrap();
        let other = Plan::new(Arch { layers: 1, ..MINI }, B, T, &batches()[0].0, HEAP)
            .unwrap()
            .resident()
            .unwrap();
        assert!(a4.first_copy(&other).is_err(), "{kind:?}: Z1 alt plan");
    }
}

/// Z2: the whole run, bit for bit — losses, norms, weights and acc — at n = 2 and 4, 3 optimizer steps.
#[test]
fn t495b_same_bits_as_today() {
    for kind in [Kind::Plain, Kind::Fused] {
        for n in [2usize, 4] {
            let today = run(kind, n, 3, false);
            let shared = run(kind, n, 3, true);
            assert_eq!(
                shared.losses, today.losses,
                "{kind:?} n = {n}: Z2 pierderile"
            );
            assert_eq!(shared.norms, today.norms, "{kind:?} n = {n}: Z2 normele");
            let dw = shared
                .weights
                .iter()
                .zip(&today.weights)
                .filter(|(a, b)| a != b)
                .count();
            assert_eq!(dw, 0, "{kind:?} n = {n}: Z2 greutatile bit cu bit");
            assert_eq!(shared.acc, today.acc, "{kind:?} n = {n}: Z2 acc");
            assert!(today.losses.iter().all(|b| f32::from_bits(*b).is_finite()));
        }
    }
}

/// Z3: after micro-batch 0 and the copy, `acc` = `g` and = what today's micro-batch 0 writes into `acc`.
#[test]
fn t495c_the_copy_is_today_s_acc() {
    for kind in [Kind::Plain, Kind::Fused] {
        let n = 4;
        let params = initial();
        let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
        let (x, y) = &batches()[5];
        let mut got: Vec<Vec<u32>> = Vec::new();
        for shared in [false, true] {
            let mut cp = board_with_copy();
            let one = base_plan(kind);
            let acc = Accum::new(&one, n).unwrap();
            let plan = one.rebatch(x).unwrap();
            put(&mut cp, plan.uploads(&params, x, y).unwrap());
            put(&mut cp, acc.uploads(&one));
            put(&mut cp, acc.mixed_uploads(&one, S).unwrap());
            let mut first = 0x7000u32;
            let list = if shared {
                acc.micro_mixed_shared(&plan, 0, Recipe::AdamW513, &opt, 1, S)
            } else {
                acc.micro_mixed(&plan, 0, Recipe::AdamW513, &opt, 1, S)
            }
            .unwrap();
            submit(&mut cp, &mut first, &list);
            if shared {
                submit_copy(&mut cp, &mut first, acc.first_copy(&plan).unwrap());
                let g = bits(&cp.mem.read_f32s(plan.g, plan.n_params).unwrap());
                let a = bits(&cp.mem.read_f32s(acc.acc, plan.n_params).unwrap());
                assert_eq!(g, a, "{kind:?}: Z3 acc = g");
            }
            let a = bits(&cp.mem.read_f32s(acc.acc, plan.n_params).unwrap());
            assert!(a.iter().any(|&b| b != 0), "{kind:?}: Z3 acc scris");
            got.push(a);
        }
        assert_eq!(got[0], got[1], "{kind:?}: Z3 acc = cel de azi");
    }
}

/// Z4: Kronos's shapes (E 768, batch 6 x 512, n = 4): the copy is accepted at 12, 16 and 20 layers.
#[test]
fn t495d_kronos_shapes_take_the_copy() {
    for layers in [12usize, 16, 20] {
        let a = Arch {
            vocab: 16_384,
            ctx: 512,
            n_emb: 768,
            heads: 12,
            layers,
        };
        let inputs: Vec<u32> = (0..6 * 512)
            .map(|i| ((i * 7_919) % 16_384) as u32)
            .collect();
        let p = Plan::new_tiles3(a, 6, 512, &inputs, HEAP).unwrap();
        let acc = Accum::new(&p, 4).unwrap();
        let c = acc.first_copy(&p).unwrap();
        assert_eq!(c.bytes, 4 * p.n_params as u64, "Z4 L {layers}");
        assert!(c.bytes <= transfer::MAX_COPY_BYTES);
        println!(
            "Z4: L {layers} E 768: n_params {} -> copia g -> acc {:.1} MB",
            p.n_params,
            c.bytes as f64 / 1e6
        );
    }
}

/// T532 (ZERO-ACC, `docs/C-210_ZERO_ACC.md`, predictions ZA-1…ZA-4 written before this test): what the library needs
/// in `acc` before step 1. `acc` starts as garbage instead of 0; the run is compared bit for bit with the zero run.
#[test]
fn t532_what_acc_must_hold_at_start() {
    let long = Arch { ctx: 64, ..MINI };
    for kind in [Kind::Plain, Kind::Fused] {
        for n in [2usize, 4] {
            for (arch, name) in [(MINI, "lungimea = ctx"), (long, "lungimea < ctx")] {
                for shared in [true, false] {
                    let clean = run_full(arch, kind, n, 3, shared, false);
                    let dirty = run_full(arch, kind, n, 3, shared, true);
                    assert!(
                        clean.losses.iter().all(|b| f32::from_bits(*b).is_finite())
                            && clean.norms.iter().all(|b| f32::from_bits(*b).is_finite()),
                        "{kind:?} n = {n} {name}: rularea cu 0 e numere"
                    );
                    assert_eq!(clean.refused, None);
                    let same = dirty == clean;
                    let dw = dirty
                        .weights
                        .iter()
                        .zip(&clean.weights)
                        .filter(|(a, b)| a != b)
                        .count();
                    let bad_w = dirty
                        .weights
                        .iter()
                        .filter(|b| !f32::from_bits(**b).is_finite())
                        .count();
                    let norm_ok = dirty.norms.iter().all(|b| f32::from_bits(*b).is_finite());
                    let za = match (shared, arch.ctx == T) {
                        (true, true) => "ZA-1",
                        (true, false) => "ZA-2",
                        (false, true) => "ZA-3",
                        (false, false) => "ZA-4",
                    };
                    println!(
                        "{za} {kind:?} n = {n} {name} {}: la bit {same}, greutati diferite {dw} / {} (ne-numere {bad_w}), normele {:?}, refuzat {:?}",
                        if shared {
                            "zone comune"
                        } else {
                            "drumul de azi"
                        },
                        clean.weights.len(),
                        dirty
                            .norms
                            .iter()
                            .map(|b| f32::from_bits(*b))
                            .collect::<Vec<_>>(),
                        dirty.refused
                    );
                    if shared || arch.ctx == T {
                        assert!(same, "{za} {kind:?} n = {n}: gunoiul din acc nu conteaza");
                    } else {
                        assert!(
                            !same && (dw > 0 || !norm_ok),
                            "{za} {kind:?} n = {n}: aici acc = 0 e necesar"
                        );
                    }
                }
            }
        }
    }
}
