//! C-210, centre note 24 Dec 15:49 — T512, SIMULARE: the non-finite locator and the loss-scale guard
//! (`nvidia_ga104::nefinit`, `docs/C-210_NAN_A2.md`). On the shape of the OS's `antrenare mini` (vocabulary 16 384,
//! context 32, E 64, 4 heads, 2 layers, batch 2 x 32, 4 micro-batches, AdamW lr 1e-3, clipping 1.0), the mixed step
//! with accumulation (`grad_accum::Accum::micro_mixed`). Predictions N1-N5 written before the test (the doc, §3).
//! Nothing here runs on the RTX 3070 Ti.

use std::sync::OnceLock;

use gpu_compute::train::{AdamW, Arch, Recipe};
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
use nvidia_ga104::nefinit::{self, Micro, ScaleGuard, Verdict};
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::train_step::{
    self as ts, LOSS_SCALE, MixedLaunch, PROGRAMS_ALL_FUSED2, Plan, Prog,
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
const N: usize = 4;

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

/// The board with the plan, the accumulation and AdamW (as T415's `run`, one step at a time).
struct Rig {
    cp: CommandProcessor,
    one: Plan,
    acc: Accum,
    opt: AdamW,
    first: u32,
}

/// What one optimizer step left.
#[derive(Debug)]
struct Step {
    norm: f32,
    applied: bool,
    /// `g` and `acc` read back after the step's norm (before `opt_step`).
    g: Vec<f32>,
    acc: Vec<f32>,
}

impl Rig {
    fn new() -> Self {
        let mut cp = board();
        let params = initial();
        let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
        let one = Plan::new(MINI, B, T, &batches()[0].0, HEAP)
            .unwrap()
            .resident()
            .unwrap();
        let acc = Accum::new(&one, N).unwrap();
        let d0 = &batches()[0];
        put(
            &mut cp,
            one.rebatch(&d0.0)
                .unwrap()
                .uploads(&params, &d0.0, &d0.1)
                .unwrap(),
        );
        put(&mut cp, acc.uploads(&one));
        Rig {
            cp,
            one,
            acc,
            opt,
            first: 0x7000,
        }
    }

    /// w, m, v as bytes.
    fn state(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for a in [self.one.w, self.one.m, self.one.v] {
            let mut b = vec![0u8; 4 * self.one.n_params];
            self.cp.mem.read(a, &mut b).unwrap();
            out.extend(b);
        }
        out
    }

    /// One optimizer step on batches `4·k … 4·k+3` at AdamW step `t` and loss scale `scale`. `guard`: the list of the
    /// last micro-batch is cut at `opt_step` and `opt_step` goes only if the guard says so; `None`: today's whole list.
    fn step(&mut self, k: usize, t: u32, scale: f32, guard: Option<&mut ScaleGuard>) -> Step {
        self.step_planted(k, t, scale, guard, None)
    }

    /// [`Rig::step`] with one value planted: `(micro-batch, in acc?, flat index, value)` written after that
    /// micro-batch's backward pass (into `acc` for an earlier micro-batch, into `g` before the norm for the last one).
    fn step_planted(
        &mut self,
        k: usize,
        t: u32,
        scale: f32,
        guard: Option<&mut ScaleGuard>,
        plant: Option<(usize, bool, usize, f32)>,
    ) -> Step {
        put(
            &mut self.cp,
            self.acc.mixed_uploads(&self.one, scale).unwrap(),
        );
        let data = batches();
        let mut out = Step {
            norm: f32::NAN,
            applied: false,
            g: Vec::new(),
            acc: Vec::new(),
        };
        let mut guard = guard;
        for i in 0..N {
            let (x, y) = &data[(N * k + i) % NB];
            let plan = self.one.rebatch(x).unwrap();
            put(&mut self.cp, plan.batch_uploads(x, y).unwrap());
            let list = self
                .acc
                .micro_mixed(&plan, i, Recipe::AdamW513, &self.opt, t, scale)
                .unwrap();
            let nr = plan.step_reads()[1].0;
            let planted = plant.filter(|p| p.0 == i);
            if i + 1 < N {
                submit(&mut self.cp, &mut self.first, &list);
                if let Some((_, in_acc, at, v)) = planted {
                    let base = if in_acc { self.acc.acc } else { self.one.g };
                    self.cp.mem.write(base + 4 * at as u64, &v.to_le_bytes());
                }
                continue;
            }
            // the last micro-batch: the planted value goes into g after the backward pass and `g = acc + g`
            let list = match planted {
                None => list,
                Some((_, _, at, v)) => {
                    let o = ga::opt_start(&list).unwrap();
                    submit(&mut self.cp, &mut self.first, &list[..o]);
                    self.cp
                        .mem
                        .write(self.one.g + 4 * at as u64, &v.to_le_bytes());
                    list[o..].to_vec()
                }
            };
            match guard.as_deref_mut() {
                None => {
                    submit(&mut self.cp, &mut self.first, &list);
                    out.norm = self.cp.mem.read_f32s(nr, 1).unwrap()[0];
                    out.applied = true;
                }
                Some(gd) => {
                    let cut = nefinit::opt_split(&list).unwrap();
                    submit(&mut self.cp, &mut self.first, &list[..cut]);
                    out.norm = self.cp.mem.read_f32s(nr, 1).unwrap()[0];
                    out.g = self
                        .cp
                        .mem
                        .read_f32s(self.one.g, self.one.n_params)
                        .unwrap();
                    out.acc = self
                        .cp
                        .mem
                        .read_f32s(self.acc.acc, self.one.n_params)
                        .unwrap();
                    if let Verdict::Apply { .. } = gd.after_norm(out.norm) {
                        submit(&mut self.cp, &mut self.first, &list[cut..]);
                        out.applied = true;
                    }
                }
            }
        }
        out
    }
}

/// The flat index of element `e` of tensor `name`.
fn flat(name: &str, e: usize) -> usize {
    let specs = MINI.tensors();
    let i = specs.iter().position(|t| t.name == name).unwrap();
    specs[..i].iter().map(|t| t.elements()).sum::<usize>() + e
}

/// N1: cutting the list at `opt_step` (the CPU reads the norm in between) changes no bit: three steps, w, m, v and
/// the norms the same as today's whole list.
#[test]
fn t512a_split_list_is_todays_step_bit_for_bit() {
    let mut whole = Rig::new();
    let mut split = Rig::new();
    let mut guard = ScaleGuard::proposed(S).unwrap();
    for k in 0..3 {
        let a = whole.step(k, k as u32 + 1, S, None);
        let b = split.step(k, k as u32 + 1, S, Some(&mut guard));
        assert!(a.norm.is_finite() && b.applied, "N1: pasul {k} aplicat");
        assert_eq!(a.norm.to_bits(), b.norm.to_bits(), "N1: norma pasului {k}");
    }
    assert!(whole.state() == split.state(), "N1: w, m, v la bit");
    assert_eq!(guard.s, S, "N1: S neschimbat");
    assert_eq!(guard.skipped, 0);
    eprintln!(
        "T512a: 3 pasi taiati la opt_step = lista intreaga, la bit (SIMULARE); {}",
        guard.line()
    );
}

/// N2-N5: a value that is not finite in the gradient (PLANTED: the board model refuses f16 inputs that are not finite,
/// so the overflow itself cannot be made in SIMULARE) — the norm is not finite, as night A2's step 90 290; the
/// locator names the tensor and the micro-batch; the guard skips the step (w, m, v unchanged to the bit), halves S,
/// and the step after it is exactly a fresh run's first step at the lowered S (nothing of the skipped step stays).
#[test]
fn t512b_planted_inf_is_located_skipped_and_leaves_nothing() {
    let cases = [
        (
            "ultimul micro-lot, g",
            (
                N - 1,
                false,
                flat("straturi.1.mlp.0.weight", 17),
                f32::INFINITY,
            ),
            Micro::Last,
            "straturi.1.mlp.0.weight",
        ),
        (
            "micro-lotul 1, acc",
            (
                1,
                true,
                flat("straturi.0.atentie.out_proj.weight", 5),
                f32::NAN,
            ),
            Micro::Earlier,
            "straturi.0.atentie.out_proj.weight",
        ),
        (
            "ultimul micro-lot, tabelul simbolurilor",
            (
                N - 1,
                false,
                flat("emb_token.weight", 99),
                f32::NEG_INFINITY,
            ),
            Micro::Last,
            "",
        ),
    ];
    for (what, plant, micro, name) in cases {
        let mut r = Rig::new();
        let before = r.state();
        // the mini's S is 1 024 (the proposal's floor for #513), so here the floor is S / 8
        let mut guard =
            ScaleGuard::new(S, S / 8.0, nefinit::GROW_AFTER, nefinit::MAX_SKIPS_IN_A_ROW).unwrap();
        let st = r.step_planted(0, 1, S, Some(&mut guard), Some(plant));
        assert!(
            !st.norm.is_finite() && !st.applied,
            "{what}: N2 norma nefinita, pas sarit"
        );
        assert!(
            r.state() == before,
            "{what}: N3 pasul sarit nu atinge w, m, v"
        );
        let loc = nefinit::locate(&MINI, &st.g, Some(&st.acc)).unwrap();
        assert_eq!(loc.micro, micro, "{what}: N4 micro-lotul");
        assert_eq!(loc.bad_values, 1, "{what}: N4 o singura valoare");
        match loc.first {
            Some(k) => assert_eq!(loc.tensors[k].name, name, "{what}: N4 tensorul"),
            None => assert!(
                name.is_empty() && loc.token_table.bad() == 1,
                "{what}: N4 tabelul simbolurilor"
            ),
        }
        eprintln!(
            "T512b ({what}, PLANTAT): norma {}; {}",
            st.norm,
            loc.verdict(&MINI)
        );
        for l in loc.lines(4) {
            eprintln!("T512b:   {l}");
        }
        let s2 = guard.s;
        assert_eq!(s2, S / 2.0, "{what}: N5 S injumatatit");
        // N5: the next step (same batches, t = 1 again, S/2) = a fresh board's first step at S/2, to the bit
        let next = r.step(0, 1, s2, Some(&mut guard));
        assert!(next.applied, "{what}: N5 pasul urmator aplicat");
        let mut fresh = Rig::new();
        let f = fresh.step(0, 1, s2, None);
        assert_eq!(next.norm.to_bits(), f.norm.to_bits(), "{what}: N5 norma");
        assert!(
            r.state() == fresh.state(),
            "{what}: N5 nimic din pasul sarit nu ramane"
        );
        eprintln!(
            "T512b ({what}): pasul urmator la S = {s2} = pasul 1 al unei rulari noi, la bit (SIMULARE); {}",
            guard.line()
        );
    }
}
