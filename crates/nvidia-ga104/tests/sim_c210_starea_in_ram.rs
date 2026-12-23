//! C-210 M-1 p. 1 (`docs/C-210_M1_STAREA_IN_RAM.md`), T498, **SIMULARE**: AdamW's state in host RAM on Kronos's
//! step — the mixed step with the accumulation and the shared chain zones (C-205, T495), the optimizer left to
//! `adam_ram` piece by piece: the form **MV** (m and v in RAM, `RamMv`) and the form **V** (only v in RAM, `RamV`, m on
//! the board), against today's run with m, v on the board. Predictions R1–R6 written before this code (§4 of the
//! note). The programs run on the CPU (`gpu_sim::cmdproc::*_on_cpu`), the copy engine is the model of T192, "RAM" is
//! a range of the simulated GPU VAs. Nothing here runs on the RTX 3070 Ti.

use std::sync::OnceLock;

use gpu_compute::train::{AdamW, Arch, Recipe};
use gpu_sim::cmdproc::Event;
use gpu_sim::cmdproc::{
    CommandProcessor, GNORM_NEEDS, LN_BACK_NEEDS, LN_BACK_RES_NEEDS, LN_FWD_NEEDS,
    MM_TC_GELU_NEEDS, MM_TC_NEEDS, MM_TRAIN_GELU_NEEDS, MM_TRAIN_NEEDS, Needs, XENT_NEEDS,
    attn_back_on_cpu, attn_back_tile_on_cpu, attn_back_tile0_on_cpu, attn_fwd_on_cpu,
    attn_fwd_tile_on_cpu, attn_p_on_cpu, attn_p_tile_on_cpu, colsum_on_cpu, copy_b128_on_cpu,
    emb_back_on_cpu, emb_fwd_on_cpu, gelu_tr_on_cpu, gnorm_on_cpu, ln_back_on_cpu,
    ln_back_res_on_cpu, ln_fwd_on_cpu, mm_tc_gelu_on_cpu, mm_tc_on_cpu, mm_train_gelu_on_cpu,
    mm_train_on_cpu, opt_step_on_cpu, vadd_on_cpu, xent_on_cpu,
};
use nvidia_ga104::adam_ram::{self as ar, RamMv, RamV};
use nvidia_ga104::batch_ram::RamCopy;
use nvidia_ga104::grad_accum::Accum;
use nvidia_ga104::mm_tc::MM_TC;
use nvidia_ga104::mm_tc_gelu::MM_TC_GELU;
use nvidia_ga104::model_mare::{self as mm, Fit, State};
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::train_step::{
    self as ts, LOSS_SCALE, Launch, MixedLaunch, PROGRAMS_ALL_FUSED2, Plan, Prog,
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
/// The copy engine's records (2 per piece), between the launch records and the push buffer.
const SYNC: u64 = VA + 0x31_8000;
/// "Host RAM": far from the arena (on the board it is the OS's DMA memory mapped into our VAs).
const RAM: u64 = VA + 0x4000_0000;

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

#[derive(Clone, Debug, PartialEq, Default)]
struct Run {
    losses: Vec<u32>,
    norms: Vec<u32>,
    weights: Vec<u32>,
    acc: Vec<u32>,
    m: Vec<u32>,
    v: Vec<u32>,
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Where {
    Board,
    V,
    Mv,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Fault {
    None,
    /// Piece 1's launch replaced by piece 0's at step 2.
    PieceRepeated,
    /// The copy down of piece 0 lost at step 1 (its RAM v restored after the submission).
    NoCopyDown,
}

fn plan_of(kind: Kind, ram: bool) -> Plan {
    let x = &batches()[0].0;
    let p = if ram {
        Plan::new_mv_ram(MINI, B, T, x, HEAP).unwrap()
    } else {
        Plan::new(MINI, B, T, x, HEAP).unwrap()
    };
    match kind {
        Kind::Plain => p.resident().unwrap(),
        Kind::Fused => p.with_fused_back().with_fused_gelu().resident().unwrap(),
    }
}

enum Opt {
    Board,
    V(RamV),
    Mv(RamMv),
}

/// Where the optimizer pieces' cbufs and QMDs go (after the copy's zone, before the programs).
const OZONE: u64 = CZONE + 0x1_0000;

/// The last micro-batch and the optimizer pieces in **one** submission, as the OS would send them: the mixed list
/// (`before`, packed as `submit` packs it), then per piece the copies, the wait, the launch (`adam_ram`).
fn submit_last(
    cp: &mut CommandProcessor,
    first: &mut u32,
    sync: &mut u32,
    o: &Opt,
    list: &[MixedLaunch],
    l: &[Launch],
) {
    let (zone, before) = ts::pack_mixed_gelu(list, prog_va, TC, TCG, ZONE).unwrap();
    assert!(zone.len() as u64 <= REC - ZONE, "zona de control prea mare");
    cp.mem.write(ZONE, &zone);
    let (oz, pieces) = ts::pack(l, prog_va, OZONE).unwrap();
    assert!(oz.len() as u64 <= PROGS - OZONE);
    cp.mem.write(OZONE, &oz);
    let (n, k) = (before.len(), pieces.len());
    assert!(16 * (n + k + 1) as u64 <= SYNC - REC);
    cp.mem.write(REC, &vec![0u8; 16 * (n + k + 1)]);
    let words = match o {
        Opt::V(_) => ar::step_words_v(n, k),
        Opt::Mv(_) => ar::step_words(n, k),
        Opt::Board => unreachable!(),
    };
    let mut w = vec![0u32; 2 + words];
    let mut pb = PushBuf::new(&mut w);
    pb.inc(1, c::NVC7C0_SET_OBJECT, &[c::AMPERE_COMPUTE_B])
        .unwrap();
    match o {
        Opt::V(rv) => ar::encode_step_v(&mut pb, rv, &before, &pieces, REC, *first, *sync).unwrap(),
        Opt::Mv(rm) => ar::encode_step(&mut pb, rm, &before, &pieces, REC, *first, *sync).unwrap(),
        Opt::Board => unreachable!(),
    }
    let nw = pb.len();
    assert_eq!(nw, w.len(), "cuvintele pasului");
    let bytes: Vec<u8> = w[..nw].iter().flat_map(|x| x.to_le_bytes()).collect();
    cp.mem.write(PUSH, &bytes);
    let e = push::gpfifo_entry(PUSH, nw as u32, false).unwrap();
    cp.run_gpfifo(&[(e.entry0, e.entry1)]).unwrap();
    let mut rec = vec![0u8; 16 * (n + k + 1)];
    cp.mem.read(REC, &mut rec).unwrap();
    transfer::analyze_sequence(&rec, n + k, *first).unwrap();
    let mut sy = vec![0u8; 32 * k];
    cp.mem.read(SYNC, &mut sy).unwrap();
    ar::check_sync(&sy, k, *sync).unwrap();
    *first = first.wrapping_add((n + k) as u32 + 1);
    *sync = sync.wrapping_add(2 * k as u32);
}

/// `steps` optimizer steps of `n` micro-batches (batch `(s·n + i) % NB`), the shared chain zones (micro-batch 0
/// followed by the copy `acc = g`); the state where `wh` says. Returns the run and, for step 1, the events of the
/// optimizer's submission.
fn run(kind: Kind, n: usize, steps: usize, wh: Where, fault: Fault) -> (Run, Vec<Event>) {
    let mut cp = board_with_copy();
    let params = initial();
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let data = batches();
    let ram = wh != Where::Board;
    let one = plan_of(kind, ram);
    let acc = if ram {
        Accum::new_ram(&one, n).unwrap()
    } else {
        Accum::new(&one, n).unwrap()
    };
    let after = acc.end.div_ceil(0x1000) * 0x1000;
    let o = match wh {
        Where::Board => Opt::Board,
        Where::Mv => Opt::Mv(RamMv::new(&one, RAM, after, SYNC).unwrap()),
        Where::V => {
            let stage = (after + 4 * one.n_params as u64).div_ceil(0x1000) * 0x1000;
            Opt::V(RamV::new(&one, after, RAM, stage, SYNC).unwrap())
        }
    };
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
    match &o {
        Opt::V(rv) => put(&mut cp, rv.uploads()),
        Opt::Mv(rm) => put(&mut cp, rm.uploads()),
        Opt::Board => {}
    }
    let (mut first, mut sync) = (0x7000u32, 0x9000u32);
    let mut r = Run::default();
    let mut events = Vec::new();
    for s in 0..steps {
        let mut sum = 0.0f64;
        for i in 0..n {
            let (x, y) = &data[pick(s, i)];
            let plan = one.rebatch(x).unwrap();
            put(&mut cp, plan.batch_uploads(x, y).unwrap());
            let st = s as u32 + 1;
            let last = i + 1 == n;
            if ram {
                let (list, a) = acc.micro_mixed_shared_ram(&plan, i, &opt, st, S).unwrap();
                if !last {
                    submit(&mut cp, &mut first, &list);
                }
                if i == 0 && n > 1 {
                    submit_copy(&mut cp, &mut first, acc.first_copy(&plan).unwrap());
                }
                assert_eq!(a.is_some(), last, "argumentele doar la ultimul micro-lot");
                if let Some(a) = a {
                    let mut l = match &o {
                        Opt::V(rv) => rv.opt_launches(&a).unwrap(),
                        Opt::Mv(rm) => rm.opt_launches(&a).unwrap(),
                        Opt::Board => unreachable!(),
                    };
                    if fault == Fault::PieceRepeated && st == 2 {
                        l[1] = l[0].clone();
                    }
                    let keep = (fault == Fault::NoCopyDown && st == 1).then(|| {
                        let c0 = match &o {
                            Opt::V(rv) => (rv.v, rv.chunks[0]),
                            Opt::Mv(rm) => (rm.v, rm.chunks[0]),
                            Opt::Board => unreachable!(),
                        };
                        let at = c0.0 + 4 * c0.1.off as u64;
                        (at, cp.mem.read_f32s(at, c0.1.n).unwrap())
                    });
                    let ev0 = cp.events.len();
                    submit_last(&mut cp, &mut first, &mut sync, &o, &list, &l);
                    if st == 1 {
                        events = cp.events[ev0..].to_vec();
                    }
                    if let Some((at, v0)) = keep {
                        cp.mem.write_f32s(at, &v0);
                    }
                }
            } else {
                let list = acc
                    .micro_mixed_shared(&plan, i, Recipe::AdamW513, &opt, st, S)
                    .unwrap();
                submit(&mut cp, &mut first, &list);
                if i == 0 && n > 1 {
                    submit_copy(&mut cp, &mut first, acc.first_copy(&plan).unwrap());
                }
            }
            let [(lr, ln), (nr, _)] = plan.step_reads();
            let rows = cp.mem.read_f32s(lr, (ln / 4) as usize).unwrap();
            sum += ts::Outcome::mean_loss(&rows) as f64;
            if last {
                r.norms.push(cp.mem.read_f32s(nr, 1).unwrap()[0].to_bits());
            }
        }
        r.losses.push(((sum / n as f64) as f32).to_bits());
    }
    r.weights = bits(&cp.mem.read_f32s(one.w, one.n_params).unwrap());
    r.acc = bits(&cp.mem.read_f32s(acc.acc, one.n_params).unwrap());
    let (m, v) = match &o {
        Opt::Board => (one.m, one.v),
        Opt::V(rv) => (rv.m, rv.v),
        Opt::Mv(rm) => (rm.m, rm.v),
    };
    r.m = bits(&cp.mem.read_f32s(m, one.n_params).unwrap());
    r.v = bits(&cp.mem.read_f32s(v, one.n_params).unwrap());
    (r, events)
}

fn assert_same(got: &Run, want: &Run, what: &str) {
    assert_eq!(got.losses, want.losses, "{what}: pierderile");
    assert_eq!(got.norms, want.norms, "{what}: normele");
    let dw = got
        .weights
        .iter()
        .zip(&want.weights)
        .filter(|(a, b)| a != b)
        .count();
    assert_eq!(dw, 0, "{what}: greutatile bit cu bit");
    assert_eq!(got.acc, want.acc, "{what}: acc");
    assert_eq!(got.m, want.m, "{what}: m");
    assert_eq!(got.v, want.v, "{what}: v");
    assert!(want.losses.iter().all(|b| f32::from_bits(*b).is_finite()));
    assert!(want.m.iter().any(|&b| b != 0) && want.v.iter().any(|&b| b != 0));
}

/// R1: the form MV = today, bit for bit (losses, norms, weights, acc, m, v), n = 4 and 8, 2 steps, both plans.
#[test]
fn t498a_mv_same_bits_as_today() {
    for kind in [Kind::Plain, Kind::Fused] {
        for n in [4usize, 8] {
            let today = run(kind, n, 2, Where::Board, Fault::None).0;
            let mv = run(kind, n, 2, Where::Mv, Fault::None).0;
            assert_same(&mv, &today, &format!("R1 {kind:?} n = {n} MV"));
            println!(
                "R1 {kind:?} n = {n}: MV = azi la bit, pierderi {:?}",
                today
                    .losses
                    .iter()
                    .map(|b| f32::from_bits(*b))
                    .collect::<Vec<_>>()
            );
        }
    }
}

/// R2: the form V = today, bit for bit (m from the board, v from RAM), n = 4, 2 steps, both plans.
#[test]
fn t498b_v_same_bits_as_today() {
    for kind in [Kind::Plain, Kind::Fused] {
        let today = run(kind, 4, 2, Where::Board, Fault::None).0;
        let v = run(kind, 4, 2, Where::V, Fault::None).0;
        assert_same(&v, &today, &format!("R2 {kind:?} V"));
        println!("R2 {kind:?}: V = azi la bit");
    }
}

/// R3: the lists (the part before the cut is today's at every micro-batch; the last = today minus `opt:pas`), the
/// order of one optimizer submission (copy up, wait, launch, record, copy down), the planted mistakes, the refusals.
#[test]
fn t498c_lists_order_and_mistakes() {
    let params = initial();
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    for kind in [Kind::Plain, Kind::Fused] {
        let p = plan_of(kind, false);
        let q = plan_of(kind, true);
        for n in [1usize, 4, 8] {
            let a = Accum::new(&p, n).unwrap();
            let ar_ = Accum::new_ram(&q, n).unwrap();
            for i in 0..n {
                let today = a
                    .micro_mixed_shared(&p, i, Recipe::AdamW513, &opt, 2, S)
                    .unwrap();
                let (same_plan, args) = a.micro_mixed_shared_ram(&p, i, &opt, 2, S).unwrap();
                let (ram, args_r) = ar_.micro_mixed_shared_ram(&q, i, &opt, 2, S).unwrap();
                assert_eq!(ram.len(), same_plan.len(), "R3 {kind:?} n {n} i {i}");
                if i + 1 < n {
                    assert_eq!(same_plan, today, "R3 {kind:?} n {n} i {i}: = azi");
                    assert!(args.is_none() && args_r.is_none());
                } else {
                    assert_eq!(same_plan.len() + 1, today.len());
                    assert_eq!(
                        same_plan[..],
                        today[..today.len() - 1],
                        "R3 {kind:?} n {n}: azi minus opt:pas"
                    );
                    assert_eq!(today.last().unwrap().tag(), "opt:pas");
                    let (a1, a2) = (args.unwrap(), args_r.unwrap());
                    assert_eq!((a1.m, a1.v, a2.m, a2.v), (0, 0, 0, 0));
                    assert_eq!(a2.n as usize, q.n_params);
                    assert_eq!(a2.g, q.g);
                }
            }
        }
        // The refusals: today's mixed step on a RAM plan, the accumulations crossed, n = 3.
        assert!(q.step_mixed_accum(Recipe::AdamW513, &opt, 1, S, 4).is_err());
        assert!(Accum::new(&q, 4).is_err());
        assert!(Accum::new_ram(&p, 4).is_err());
        assert!(Accum::new_ram(&q, 3).is_err());
        assert!(q.step_mixed_accum_until_opt(&opt, 0, S, 4).is_err());
        assert!(RamV::new(&p, HEAP + 0x1000_0000, RAM, HEAP + 0x2000_0000, SYNC).is_err());
        assert!(
            RamV::new(
                &q,
                HEAP + 0x1000_0000,
                HEAP + 0x1000_0000,
                HEAP + 0x2000_0000,
                SYNC
            )
            .is_err()
        );
        assert!(RamV::new(&q, HEAP + 0x1000_0000, RAM, HEAP + 0x2000_0000, SYNC + 4).is_err());
    }
    // Pieces per step: L + 2 = 4.
    let q = plan_of(Kind::Plain, true);
    assert_eq!(ar::chunks(&q).unwrap().len(), MINI.layers + 2);
    // The order of the V submission, step 1.
    let (_, ev) = run(Kind::Plain, 2, 1, Where::V, Fault::None);
    let acc = Accum::new_ram(&q, 2).unwrap();
    let after = acc.end.div_ceil(0x1000) * 0x1000;
    let stage = (after + 4 * q.n_params as u64).div_ceil(0x1000) * 0x1000;
    let rv = RamV::new(&q, after, RAM, stage, SYNC).unwrap();
    let mut e = ev
        .iter()
        .skip_while(|x| !matches!(x, Event::SetObject { subch: 4, .. }));
    assert!(matches!(e.next(), Some(Event::SetObject { subch: 4, .. })));
    for (k, ch) in rv.chunks.iter().enumerate() {
        let (off, bytes) = (4 * ch.off as u64, 4 * ch.n as u64);
        assert_eq!(
            e.next(),
            Some(&Event::CeCopy {
                src: rv.v + off,
                dst: rv.stage_v,
                bytes,
                pipelined: false
            }),
            "R3 bucata {k} sus"
        );
        let up = rv.record(k, false);
        assert!(matches!(e.next(), Some(Event::Release { addr, .. }) if *addr == up));
        assert!(matches!(e.next(), Some(Event::Acquire { addr, .. }) if *addr == up));
        assert!(matches!(e.next(), Some(Event::Launch { .. })));
        assert!(matches!(e.next(), Some(Event::Release { .. })));
        assert_eq!(
            e.next(),
            Some(&Event::CeCopy {
                src: rv.stage_v,
                dst: rv.v + off,
                bytes,
                pipelined: false
            }),
            "R3 bucata {k} jos"
        );
        let down = rv.record(k, true);
        assert!(matches!(e.next(), Some(Event::Release { addr, .. }) if *addr == down));
    }
    let last = rv.record(rv.chunks.len() - 1, true);
    assert!(matches!(e.next(), Some(Event::Acquire { addr, .. }) if *addr == last));
    assert!(e.next().is_none());
    // The planted mistakes change the numbers, in both forms.
    let today = run(Kind::Plain, 2, 2, Where::Board, Fault::None).0;
    for wh in [Where::V, Where::Mv] {
        for f in [Fault::PieceRepeated, Fault::NoCopyDown] {
            let bad = run(Kind::Plain, 2, 2, wh, f).0;
            assert_ne!(
                bad.weights, today.weights,
                "R3 {wh:?} {f:?}: greseala prinsa"
            );
        }
    }
}

/// R4: the memory at Kronos's shapes (CALCUL / DEDUS), at the MEASURED free 7 474 MiB.
#[test]
fn t498d_memory_of_the_state_in_ram() {
    let free = mm::VRAM_FREE_MEASURED_MIB;
    let b = |l: usize, batch: usize, n: usize, st: State| {
        mm::budget_state(mm::arch(l), batch, n, true, st).unwrap()
    };
    let m12 = [State::Board, State::V, State::Mv].map(|s| b(12, 6, 4, s).margin_mib(free));
    println!(
        "R4 12 x 768 6 x 4: pe placa {} V {} MV {} MiB",
        m12[0], m12[1], m12[2]
    );
    assert!((300..=350).contains(&(m12[1] - m12[0])), "R4 V la 12");
    assert!((620..=680).contains(&(m12[2] - m12[0])), "R4 MV la 12");
    // the old budget and the state budget agree on the board
    assert_eq!(
        b(12, 6, 4, State::Board).base,
        mm::budget(mm::arch(12), 6, 4, true).unwrap()
    );
    let a26 = mm::arch(26);
    assert!(
        mm::budget(a26, 3, 8, true).is_err(),
        "R4 pe placa 26 nu e primit"
    );
    let n26 = [State::V, State::Mv].map(|s| b(26, 3, 8, s));
    println!(
        "R4 26 x 768 3 x 8: n_params {} V {} MiB (RAM {} MiB) MV {} MiB (RAM {} MiB)",
        n26[0].base.n_params,
        n26[0].margin_mib(free),
        n26[0].ram >> 20,
        n26[1].margin_mib(free),
        n26[1].ram >> 20
    );
    assert!(n26[0].base.n_params >= 196_000_000);
    assert!((450..=600).contains(&n26[0].margin_mib(free)), "R4 V la 26");
    assert!(
        (1150..=1300).contains(&n26[1].margin_mib(free)),
        "R4 MV la 26"
    );
    // 26 layers with the state on the board, by the same arithmetic (the arena of new_tiles3 and today's zones):
    // the MV budget plus m, v minus its staging place.
    let board26 = n26[1].margin_mib(free)
        - ((8 * n26[1].base.n_params as u64 - n26[1].state_board) >> 20) as i64;
    println!("R4 26 x 768 3 x 8 pe placa (socotit): {board26} MiB");
    assert!((-250..=-100).contains(&board26), "R4 pe placa la 26");
    for l in [12usize, 16, 20, 24, 26, 28] {
        for (batch, n) in [(6, 4), (3, 8)] {
            for st in [State::Board, State::V, State::Mv] {
                if let Ok(x) = mm::budget_state(mm::arch(l), batch, n, true, st) {
                    println!(
                        "R4 tabel: L {l} {batch} x {n} {:<16} {:>6} MiB {:<9} pas ~{:.0} ms",
                        st.word(),
                        x.margin_mib(free),
                        mm::preflight(&x.as_budget(), free).word(),
                        mm::step_us_state(&x) / 1000.0
                    );
                }
            }
        }
    }
}

/// R5: the step at 12 × 768, 6 × 4 (DEDUS, no overlap).
#[test]
fn t498e_step_with_the_state_in_ram() {
    let b = |st: State| mm::budget_state(mm::arch(12), 6, 4, true, st).unwrap();
    let t = [State::Board, State::V, State::Mv].map(|s| mm::step_us_state(&b(s)));
    let (dv, dmv) = ((t[1] - t[0]) / 1000.0, (t[2] - t[0]) / 1000.0);
    let (rv, rmv) = (t[0] / t[1], t[0] / t[2]);
    println!(
        "R5: pas {:.1} ms; V +{dv:.1} ms ({rv:.3}); MV +{dmv:.1} ms ({rmv:.3})",
        t[0] / 1000.0
    );
    assert!(
        (115.0..=127.0).contains(&dmv) && (0.66..=0.72).contains(&rmv),
        "R5 MV"
    );
    assert!(
        (58.0..=64.0).contains(&dv) && (0.79..=0.85).contains(&rv),
        "R5 V"
    );
    for l in [24usize, 26, 28] {
        for st in [State::V, State::Mv] {
            let x = mm::budget_state(mm::arch(l), 3, 8, true, st).unwrap();
            println!(
                "R5: L {l} 3 x 8 {}: pas ~{:.0} ms (fara stare {:.0} ms)",
                st.word(),
                mm::step_us_state(&x) / 1000.0,
                mm::step_us(&x.base) / 1000.0
            );
        }
    }
}

/// R6: the gate and the choice.
#[test]
fn t498f_gate_and_choice() {
    let a = |layers| mm::arch(layers);
    assert!(mm::check_shape_state(&a(25), State::Board).is_err());
    assert!(mm::check_shape_state(&a(24), State::Board).is_ok());
    for st in [State::V, State::Mv] {
        assert!(mm::check_shape_state(&a(26), st).is_ok());
        assert!(mm::check_shape_state(&a(28), st).is_ok());
        assert!(mm::check_shape_state(&a(29), st).is_err());
        assert!(mm::check_shape_state(&a(0), st).is_err());
        assert!(
            mm::check_shape_state(
                &gpu_compute::train::Arch {
                    n_emb: 1024,
                    heads: 16,
                    ..a(12)
                },
                st
            )
            .is_err()
        );
        assert!(mm::budget_state(a(29), 3, 8, true, st).is_err());
    }
    let free = mm::VRAM_FREE_MEASURED_MIB;
    let c12 = mm::choose_state(12, free).unwrap().unwrap();
    println!(
        "R6: 12 -> {} {} x {}",
        c12.state.word(),
        c12.base.batch,
        c12.base.n
    );
    assert_eq!(
        (c12.state, c12.base.batch, c12.base.n),
        (State::Board, 6, 4),
        "R6 la 12"
    );
    let c26 = mm::choose_state(26, free).unwrap().unwrap();
    println!(
        "R6: 26 -> {} {} x {}, marja {} MiB",
        c26.state.word(),
        c26.base.batch,
        c26.base.n,
        c26.margin_mib(free)
    );
    assert!(matches!(
        mm::preflight(&c26.as_budget(), free),
        Fit::Fits { .. }
    ));
    // R6 predicted MV here; the rule written before the code (the shortest step among the shapes that fit, the
    // 512 MiB band of C-209) picks V at 3 x 8 (+523 MiB): the prediction missed, the rule stays.
    assert_eq!(
        (c26.state, c26.base.batch, c26.base.n),
        (State::V, 3, 8),
        "R6 la 26"
    );
    let mv = mm::budget_state(a(26), 3, 8, true, State::Mv).unwrap();
    assert!(matches!(
        mm::preflight(&mv.as_budget(), free),
        Fit::Fits { .. }
    ));
    assert!(mm::step_us_state(&mv) > mm::step_us_state(&c26));
}
