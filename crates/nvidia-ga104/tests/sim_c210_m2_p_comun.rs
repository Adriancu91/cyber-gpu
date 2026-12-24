//! C-210 nr. 22 / M-2 (`docs/C-210_M2_P_COMUN.md`), T504, **SIMULARE / CALCUL**: the "shared P" (one P of the
//! attention, rebuilt on the way back with `attn_p_tile`, `Plan::new_p_only_tiles3`) on Kronos's step — the mixed
//! step with the accumulation and the shared chain zones — against today's `Plan::new_tiles3`; with the state on the
//! board and with v in RAM. Then the gate of the M-1 probe (points (2), (3) of the centre's 18:40 note) and the rule
//! M2-a…M2-c. Predictions M2-S1…M2-C1 written before this code (§3 of the note). The harness is T498's
//! (`sim_c210_starea_in_ram.rs`), with the tiled plans. Nothing here runs on the RTX 3070 Ti.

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
    layers: 3,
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
    /// `Plan::new_tiles3` + `resident` (today: one P per layer).
    Today,
    /// `Plan::new_p_only_tiles3` + `resident` (M-2: one shared P, rebuilt).
    POnly,
    /// C-210 R-3 (T517): `Plan::new_tiles3` + `with_fused_gelu` + `resident` (the reference of R3-7).
    Gelu,
    /// C-210 R-3 (T517): `Kind::Gelu` + `with_dead_zones_out(GUARD3)` (`dlogits`, `dwide` out of the arena).
    R3,
}

/// C-210 R-3 (T517): the guard window of `Kind::R3`, far from everything else of this board.
const GUARD3: u64 = VA + 0x8000_0000;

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
    let p = match (kind, ram) {
        (Kind::Today, false) => Plan::new_tiles3(MINI, B, T, x, HEAP),
        (Kind::Today, true) => Plan::new_tiles3_mv_ram(MINI, B, T, x, HEAP),
        (Kind::POnly, false) => Plan::new_p_only_tiles3(MINI, B, T, x, HEAP),
        (Kind::POnly, true) => Plan::new_p_only_tiles3_mv_ram(MINI, B, T, x, HEAP),
        (Kind::Gelu | Kind::R3, false) => {
            Plan::new_tiles3(MINI, B, T, x, HEAP).map(|p| p.with_fused_gelu())
        }
        (Kind::Gelu | Kind::R3, true) => {
            Plan::new_tiles3_mv_ram(MINI, B, T, x, HEAP).map(|p| p.with_fused_gelu())
        }
    }
    .unwrap();
    let p = p.resident().unwrap();
    if kind == Kind::R3 {
        p.with_dead_zones_out(GUARD3).unwrap()
    } else {
        p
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

fn floats(b: &[u32]) -> Vec<f32> {
    b.iter().map(|x| f32::from_bits(*x)).collect()
}

/// M2-S1: the shared P = today, bit for bit (losses, norms, weights, acc, m, v), n = 4 and 8, 2 steps, state on the
/// board.
#[test]
fn t504a_p_only_same_bits_as_today() {
    for n in [4usize, 8] {
        let today = run(Kind::Today, n, 2, Where::Board, Fault::None).0;
        let p = run(Kind::POnly, n, 2, Where::Board, Fault::None).0;
        assert_same(&p, &today, &format!("M2-S1 n = {n}"));
        println!(
            "M2-S1 n = {n}: P comun = azi la bit, pierderi {:?}",
            floats(&today.losses)
        );
    }
}

/// M2-S2: the lists differ only by the L − 1 `attn_p_tile` launches of every micro-batch; nothing else moves.
#[test]
fn t504b_lists_differ_only_by_the_p_rebuilds() {
    let p = plan_of(Kind::Today, false);
    let q = plan_of(Kind::POnly, false);
    assert_eq!(p.n_params, q.n_params);
    assert_eq!(q.p_relaunches(), MINI.layers - 1);
    assert_eq!(p.p_relaunches(), 0);
    assert!(q.bytes() < p.bytes(), "P comun tine mai putin");
    // The gain = (L − 1) P buffers, plus the arena's 256-byte alignment of each (CALCUL).
    let p_bytes = (B * MINI.heads * T * T * 4) as u64;
    let gain = p.bytes() - q.bytes();
    assert!(
        gain >= (MINI.layers as u64 - 1) * p_bytes
            && gain <= (MINI.layers as u64 - 1) * (p_bytes + 256) * 2,
        "castigul = (L - 1) P-uri: {gain}"
    );
    let opt = AdamW::new(&initial(), LR, 0.9, 0.999, 1e-8, 0.1);
    for n in [4usize, 8] {
        let ap = Accum::new(&p, n).unwrap();
        let aq = Accum::new(&q, n).unwrap();
        for i in 0..n {
            let lp = ap
                .micro_mixed_shared(&p, i, Recipe::AdamW513, &opt, 1, S)
                .unwrap();
            let lq = aq
                .micro_mixed_shared(&q, i, Recipe::AdamW513, &opt, 1, S)
                .unwrap();
            let progs = |l: &[MixedLaunch]| -> Vec<String> {
                l.iter()
                    .map(|m| match m {
                        MixedLaunch::Std(x) => format!("{:?}", x.prog),
                        MixedLaunch::Tc { tag, .. } => format!("tc:{tag}"),
                        MixedLaunch::TcGelu { tag, .. } => format!("tcg:{tag}"),
                        #[allow(unreachable_patterns)]
                        other => format!("{:?}", core::mem::discriminant(other)),
                    })
                    .collect()
            };
            let (pp, pq) = (progs(&lp), progs(&lq));
            let rebuilt = pq.iter().filter(|s| s.as_str() == "AttnPTile").count();
            assert_eq!(rebuilt, MINI.layers - 1, "n {n} i {i}: P refacut");
            let rest: Vec<&String> = pq.iter().filter(|s| s.as_str() != "AttnPTile").collect();
            assert_eq!(
                rest,
                pp.iter().collect::<Vec<_>>(),
                "n {n} i {i}: restul = azi"
            );
        }
    }
    println!(
        "M2-S2: +{} lansari attn_p_tile pe micro-lot, arena -{} octeti",
        MINI.layers - 1,
        p.bytes() - q.bytes()
    );
}

/// M2-S3: the shared P with v in RAM (`RamV`) = today with the state on the board, bit for bit.
#[test]
fn t504c_p_only_with_v_in_ram_same_bits() {
    let today = run(Kind::Today, 4, 2, Where::Board, Fault::None).0;
    let pv = run(Kind::POnly, 4, 2, Where::V, Fault::None).0;
    assert_same(&pv, &today, "M2-S3 P comun + v in RAM");
    let pmv = run(Kind::POnly, 4, 2, Where::Mv, Fault::None).0;
    assert_same(&pmv, &today, "M2-S3 P comun + m, v in RAM");
    println!("M2-S3: P comun cu v in RAM si cu m, v in RAM = azi la bit");
}

/// M2-C1 (CALCUL): the gate at 26 × 768, 3 × 8 with the board's free VRAM of the 18:35 probe (7 372 MiB).
#[test]
fn t504d_gate_at_26_layers() {
    let f = |state, p_only| mm::Form {
        layers: 26,
        batch: 3,
        n: 8,
        shared: true,
        state,
        p_only,
    };
    let (b, fit) = mm::gate(&f(State::Board, true), 7_372).unwrap();
    println!(
        "M2-C1: {} -> {} {:?}, pe placa {} MiB",
        f(State::Board, true).words(),
        fit.word(),
        fit,
        b.total() >> 20
    );
    assert!(
        matches!(fit, Fit::Fits { margin_mib } if (617..=619).contains(&margin_mib)),
        "{fit:?}"
    );
    assert_eq!(b.ram, 0, "nimic in RAM");
    // Point (3): the state on the board at 26 layers is a fit verdict, not an invalid argument.
    let (_, fit) = mm::gate(&f(State::Board, false), 7_372).unwrap();
    println!(
        "M2-C1: {} -> {} {:?}",
        f(State::Board, false).words(),
        fit.word(),
        fit
    );
    assert!(
        matches!(fit, Fit::NoFit { missing_mib } if (281..=283).contains(&missing_mib)),
        "{fit:?}"
    );
    // The old functions are unchanged: still refused there.
    assert!(mm::budget_state(mm::arch(26), 3, 8, true, State::Board).is_err());
    // 7 474 MiB (the nights' reference): the scout's +720.
    let (_, fit) = mm::gate(&f(State::Board, true), 7_474).unwrap();
    assert!(
        matches!(fit, Fit::Fits { margin_mib } if (719..=721).contains(&margin_mib)),
        "{fit:?}"
    );
    // V with the shared P: less on the board still.
    let (bv, _) = mm::gate(&f(State::V, true), 7_372).unwrap();
    assert!(bv.total() < b.total() && bv.ram == 4 * 197_262_336);
    // The choice for 26 layers with the shared P allowed: it fits without RAM.
    let (cf, cb) = mm::choose_form(26, 7_372).unwrap().unwrap();
    println!(
        "M2-C1: alegerea pentru 26: {} ({} MiB pe placa, RAM {} MiB)",
        cf.words(),
        cb.total() >> 20,
        cb.ram >> 20
    );
    assert!(cf.p_only);
    // Beyond 28 layers / another width: still an error.
    assert!(
        mm::gate(
            &mm::Form {
                layers: 29,
                ..f(State::V, true)
            },
            7_372
        )
        .is_err()
    );
}

/// Point (2): each form asks only its own memory — the small forms run while the large one is skipped by name.
#[test]
fn t504e_each_form_its_own_memory() {
    let forms = [
        mm::Form {
            layers: 12,
            batch: 6,
            n: 4,
            shared: true,
            state: State::Board,
            p_only: false,
        },
        mm::Form {
            layers: 12,
            batch: 6,
            n: 4,
            shared: true,
            state: State::V,
            p_only: false,
        },
        mm::Form {
            layers: 26,
            batch: 3,
            n: 8,
            shared: true,
            state: State::V,
            p_only: false,
        },
        mm::Form {
            layers: 26,
            batch: 3,
            n: 8,
            shared: true,
            state: State::Board,
            p_only: false,
        },
        mm::Form {
            layers: 26,
            batch: 3,
            n: 8,
            shared: true,
            state: State::Board,
            p_only: true,
        },
    ];
    // RAM for the state as on 18:35: less than 26 x 768's v (752 MiB), more than 12 x 768's (374 MiB).
    let ram_free = 500u64 << 20;
    let a = mm::admit(&forms, 7_372, ram_free, true).unwrap();
    for x in &a {
        println!(
            "M2-C1 (2): {} -> {} {:?}",
            x.form.words(),
            x.fit.word(),
            x.skip
        );
    }
    assert_eq!(a[0].skip, None);
    assert_eq!(a[1].skip, None, "12 x 768 cu v in RAM: 374 MiB, ajunge");
    assert!(matches!(a[2].skip, Some(mm::Skip::Ram { need, .. }) if need == 4 * 197_262_336));
    assert!(matches!(
        a[3].skip,
        Some(mm::Skip::Board(Fit::NoFit { .. }))
    ));
    assert_eq!(a[4].skip, None, "P comun la 26: fara RAM");
    // Outside a probe "at the limit" does not start.
    let tight = mm::admit(&forms[4..], 6_900, 0, false).unwrap();
    assert!(
        matches!(tight[0].fit, Fit::AtLimit { .. }),
        "{:?}",
        tight[0].fit
    );
    assert!(matches!(tight[0].skip, Some(mm::Skip::Board(_))));
    assert_eq!(
        mm::admit(&forms[4..], 6_900, 0, true).unwrap()[0].skip,
        None
    );
}

/// The rule M2-a…M2-c, read mechanically (a missing line is NEDECIS, never DA).
#[test]
fn t504f_rule_m2() {
    use mm::{Answer, ProbeRun};
    let down: Vec<f32> = (0..200).map(|i| 9.0 - i as f32 * 0.01).collect();
    let mut other = down.clone();
    other[199] = f32::from_bits(other[199].to_bits() + 1);
    let r = ProbeRun {
        losses: &down,
        free_mib: Some(2_400),
        step_ms: Some(300.0),
    };
    let p = ProbeRun {
        losses: &down,
        free_mib: Some(3_000),
        step_ms: Some(320.0),
    };
    let big = ProbeRun {
        losses: &down,
        free_mib: Some(600),
        step_ms: Some(900.0),
    };
    let v = mm::judge_p_only_probe(&r, &p, &big);
    assert_eq!(
        (v.m2a, v.m2b, v.m2c, v.passes),
        (Answer::Yes, Answer::Yes, Answer::Yes, Answer::Yes)
    );
    // One bit off at step 200 = a mistake.
    let p1 = ProbeRun {
        losses: &other,
        ..p
    };
    assert_eq!(mm::judge_p_only_probe(&r, &p1, &big).m2a, Answer::No);
    // Slower than 90 %.
    let slow = ProbeRun {
        step_ms: Some(334.0),
        ..p
    };
    assert_eq!(mm::judge_p_only_probe(&r, &slow, &big).m2b, Answer::No);
    // Too little free memory; the loss not going down; NaN.
    assert_eq!(
        mm::judge_p_only_probe(
            &r,
            &p,
            &ProbeRun {
                free_mib: Some(299),
                ..big
            }
        )
        .m2c,
        Answer::No
    );
    let flat = vec![5.0f32; 200];
    assert_eq!(
        mm::judge_p_only_probe(
            &r,
            &p,
            &ProbeRun {
                losses: &flat,
                ..big
            }
        )
        .m2c,
        Answer::No
    );
    let mut nan = down.clone();
    nan[7] = f32::NAN;
    assert_eq!(
        mm::judge_p_only_probe(
            &r,
            &p,
            &ProbeRun {
                losses: &nan,
                ..big
            }
        )
        .m2c,
        Answer::No
    );
    // Missing lines: NEDECIS.
    let short = ProbeRun {
        losses: &down[..120],
        ..p
    };
    let v = mm::judge_p_only_probe(
        &r,
        &short,
        &ProbeRun {
            free_mib: None,
            ..big
        },
    );
    assert_eq!(
        (v.m2a, v.m2c, v.passes),
        (Answer::Undecided, Answer::Undecided, Answer::Undecided)
    );
    assert_eq!(
        mm::judge_p_only_probe(&r, &ProbeRun { step_ms: None, ..p }, &big).m2b,
        Answer::Undecided
    );
}

/// C-210 R-3 (T517, `docs/C-210_R3_ZONE_MOARTE.md` §2), R3-7, SIMULARE: `dlogits` and `dwide` out of the arena =
/// the same arena with them, bit for bit (losses, norms, weights, acc, m, v), n = 4, 2 steps, the state on the board
/// and v in RAM; the R-3 arena smaller by exactly the two zones. R3-8: this harness's list has the old error `xent`
/// (it loads and writes `dlogits`), so `dead_zones::check` refuses it with no quiet program — the case Z-2 the
/// guard is for; in this model the guard window then holds pages (on the board it has none: the write faults).
#[test]
fn t517c_r3_same_bits_and_old_error_refused() {
    use nvidia_ga104::dead_zones::{self as dz, Violation};
    let (g, r) = (plan_of(Kind::Gelu, false), plan_of(Kind::R3, false));
    let d = r.dead_zones().unwrap();
    let r7_mem = g.bytes() - r.bytes() == d.saved()
        && r.dlogits == GUARD3
        && r.dwide == GUARD3 + d.dlogits_bytes;
    println!(
        "T517 R3-7 MINI: arena {} -> {} octeti (-{} = dlogits {} + dwide {})",
        g.bytes(),
        r.bytes(),
        g.bytes() - r.bytes(),
        d.dlogits_bytes,
        d.dwide_bytes
    );
    for wh in [Where::Board, Where::V] {
        let want = run(Kind::Gelu, 4, 2, wh, Fault::None).0;
        let got = run(Kind::R3, 4, 2, wh, Fault::None).0;
        assert_same(&got, &want, &format!("R3-7 {wh:?}"));
        println!(
            "T517 R3-7 {wh:?}: R-3 = fara R-3 la bit, pierderi {:?}",
            floats(&want.losses)
        );
    }
    // R3-8: one micro-batch's list of the R-3 plan, packed as `submit` packs it.
    let opt = AdamW::new(&initial(), LR, 0.9, 0.999, 1e-8, 0.1);
    let acc = Accum::new(&r, 4).unwrap();
    let list = acc
        .micro_mixed_shared(&r, 0, Recipe::AdamW513, &opt, 1, S)
        .unwrap();
    let (zone, qmds) = ts::pack_mixed_gelu(&list, prog_va, TC, TCG, ZONE).unwrap();
    let v = dz::check(&zone, ZONE, &qmds, &[], &d, &[]);
    println!("T517 R3-8 eroarea veche: {:?}", v.map_err(|x| x.line()));
    let r8 = matches!(v, Err(Violation::Qmd { prog, at: 0x38, word, .. }) if prog == prog_va(Prog::Xent) && word == GUARD3);
    println!(
        "T517 R3-7 memoria {} | R3-7 bitii DA | R3-8 {}",
        if r7_mem { "DA" } else { "NU" },
        if r8 { "DA" } else { "NU" }
    );
    assert!(r7_mem && r8);
}
