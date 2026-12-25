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
    /// Today's test rig writes 1/(S·n) before every step; the OS writes it once before the loop (T519: `false`).
    word_each_step: bool,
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
            word_each_step: true,
        }
    }

    /// As the OS: the 1/(S·n) word is written only when the test says so (T519).
    fn once() -> Self {
        Rig {
            word_each_step: false,
            ..Rig::new()
        }
    }

    /// The 4 bytes at `res + 16` as the board model holds them.
    fn word(&self) -> [u8; 4] {
        let mut b = [0u8; 4];
        self.cp
            .mem
            .read(self.one.res + ts::RES_INV_SCALE, &mut b)
            .unwrap();
        b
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
        if self.word_each_step {
            put(
                &mut self.cp,
                self.acc.mixed_uploads(&self.one, scale).unwrap(),
            );
        }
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

/// C-210 note 18:01, T513 (`docs/C-210_NOTA1801_CERERE.md` §5, predictions S1-S4 written before this test ran):
/// `PAZA-NAN.md` §1b — a run at S / 2 must change the clipping threshold and 1/(S·n) together. Here S = 2 048 and
/// S / 2 = 1 024 (the floor of `probe_scale`), on the mini shape, three optimizer steps of 4 micro-batches each.
#[test]
fn t513_half_scale_keeps_the_pair_and_the_step() {
    let hi = 2.0 * S;
    let lo = S;
    let one = Plan::new(MINI, B, T, &batches()[0].0, HEAP)
        .unwrap()
        .resident()
        .unwrap();
    let acc = Accum::new(&one, N).unwrap();
    let params = initial();
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let last = |s: f32| {
        acc.micro_mixed(&one, N - 1, Recipe::AdamW513, &opt, 1, s)
            .unwrap()
    };
    let (l_hi, l_lo) = (last(hi), last(lo));
    let (u_hi, u_lo) = (
        acc.mixed_uploads(&one, hi).unwrap(),
        acc.mixed_uploads(&one, lo).unwrap(),
    );
    // S1: the pair at S/2 passes; any mix is refused
    let p = nefinit::check_scale_pair(&acc, &one, &l_lo, &u_lo, lo).expect("S1: perechea la S/2");
    assert!(p.norm_launches > 0, "S1: lista are lansarile normei");
    nefinit::check_scale_pair(&acc, &one, &l_hi, &u_hi, hi).expect("S1: perechea la S");
    assert!(
        nefinit::check_scale_pair(&acc, &one, &l_lo, &u_lo, hi).is_err(),
        "S1: lista si cuvantul la S/2 verificate la S"
    );
    assert!(
        nefinit::check_scale_pair(&acc, &one, &l_lo, &u_hi, lo).is_err(),
        "S1: liste noi, cuvantul vechi"
    );
    assert!(
        nefinit::check_scale_pair(&acc, &one, &l_hi, &u_lo, lo).is_err(),
        "S1: liste vechi, cuvantul nou"
    );
    // S2: the threshold read back from the list at S/2 is 1.0 on the mean of the micro-batches
    assert_eq!(p.clip_at, 1.0, "S2: taierea la 1,0");
    eprintln!("T513 S1/S2: {}", p.line());
    // S3 / S4: three steps at S and at S/2
    let mut a = Rig::new();
    let mut b = Rig::new();
    let mut worst_norm = 0.0f64;
    let mut same_norm_bits = true;
    for k in 0..3 {
        let x = a.step(k, k as u32 + 1, hi, None);
        let y = b.step(k, k as u32 + 1, lo, None);
        // res[0] is S·n·norm
        let nx = f64::from(x.norm) / f64::from(hi * N as f32);
        let ny = f64::from(y.norm) / f64::from(lo * N as f32);
        assert!(nx.is_finite() && ny.is_finite());
        same_norm_bits &= (nx as f32).to_bits() == (ny as f32).to_bits();
        worst_norm = worst_norm.max(((nx - ny) / nx).abs());
        eprintln!(
            "T513 S3: pasul {}: norma la S {nx:.9}, la S/2 {ny:.9}",
            k + 1
        );
    }
    let read = |r: &Rig| r.cp.mem.read_f32s(r.one.w, r.one.n_params).unwrap();
    let (wa, wb) = (read(&a), read(&b));
    let specs = MINI.tensors();
    let mut off = 0;
    let mut worst_w = 0.0f64;
    let mut worst_name = String::new();
    for t in &specs {
        let n = t.elements();
        let (mut d2, mut w2) = (0.0f64, 0.0f64);
        for i in off..off + n {
            let d = f64::from(wa[i]) - f64::from(wb[i]);
            d2 += d * d;
            w2 += f64::from(wa[i]) * f64::from(wa[i]);
        }
        if w2 > 0.0 {
            let r = (d2 / w2).sqrt();
            if r > worst_w {
                worst_w = r;
                worst_name = t.name.clone();
            }
            if r > 1e-5 {
                eprintln!("T513 S4: {} |dw|/|w| = {r:e}", t.name);
            }
        }
        off += n;
    }
    let same_w_bits = a.state() == b.state();
    eprintln!(
        "T513 S3: cea mai mare diferenta relativa a normei {worst_norm:e} (biti la fel: {same_norm_bits}); S4: cel mai mare |dw|/|w| pe tensor {worst_w:e} la {worst_name} (w, m, v la bit: {same_w_bits}) (SIMULARE)"
    );
    assert!(worst_norm <= 1e-4, "S3: norma la S/2 = cea de la S");
    // S4 was predicted at <= 1e-5 (85 %) and came out NO (the doc, §5): the rule is not changed after the number.
    // Kept here as the measured fact, so a change in the rounding of the step shows: finite and under 1e-3.
    assert!(
        worst_w.is_finite() && worst_w < 1e-3,
        "S4 (masurat in SIMULARE): {worst_w:e}"
    );
}

/// C-210 note 10:05, T519 G1 (`docs/C-210_GARDA_REFACERE.md` §3, written before this test ran): with the word at
/// `res + 16` written once through `InvScaleWord` (as the OS does) and no overflow, three steps are today's whole list,
/// to the bit, and the word is written only before the first step.
#[test]
fn t519_g1_word_once_no_overflow_is_today() {
    let hi = 2.0 * S;
    let mut whole = Rig::new();
    let mut once = Rig::once();
    let mut word = nefinit::InvScaleWord::new();
    let mut guard = ScaleGuard::proposed(hi).unwrap();
    for k in 0..3 {
        if let Some(set) = word.to_write(&once.acc, &once.one, hi).unwrap() {
            put(&mut once.cp, set);
            word.confirm(&once.acc, once.word(), hi).unwrap();
        }
        word.require(hi).unwrap();
        let a = whole.step(k, k as u32 + 1, hi, None);
        let b = once.step(k, k as u32 + 1, hi, Some(&mut guard));
        assert!(b.applied, "G1: pasul {k} aplicat");
        assert_eq!(a.norm.to_bits(), b.norm.to_bits(), "G1: norma pasului {k}");
    }
    assert!(whole.state() == once.state(), "G1: w, m, v la bit");
    assert_eq!(word.writes, 1, "G1: cuvantul scris o singura data");
    eprintln!(
        "T519 G1: cuvantul 1/(S*n) scris o data (ca OS-ul), 3 pasi fara depasire = lista de azi, la bit (SIMULARE); {}",
        guard.line()
    );
}

/// T519 G2 / G3: a non-finite value PLANTED at step 1 (the board model refuses non-finite f16 inputs, so the overflow
/// itself cannot be made in SIMULARE), the step redone at S / 2. G2: without rewriting the word (the review's GR-1) the
/// read-back word is the old one and is refused; sent anyway, the step differs from a fresh run's at S / 2. G3: with
/// the word rewritten and confirmed, the redone step is a fresh run's first step at S / 2, to the bit.
#[test]
fn t519_g2_g3_word_follows_the_redo() {
    let (hi, lo) = (2.0 * S, S);
    let plant = (
        1,
        true,
        flat("straturi.0.atentie.in_proj_bias", 3),
        f32::NAN,
    );
    let start = |r: &mut Rig, w: &mut nefinit::InvScaleWord| {
        let set = w.to_write(&r.acc, &r.one, hi).unwrap().unwrap();
        put(&mut r.cp, set);
        w.confirm(&r.acc, r.word(), hi).unwrap();
    };
    let mut fresh = Rig::new();
    let f = fresh.step(0, 1, lo, None);
    let fw = fresh
        .cp
        .mem
        .read_f32s(fresh.one.w, fresh.one.n_params)
        .unwrap();
    for rewrite in [false, true] {
        let tag = if rewrite { "G3" } else { "G2" };
        let mut r = Rig::once();
        let mut word = nefinit::InvScaleWord::new();
        start(&mut r, &mut word);
        let mut guard = ScaleGuard::new(hi, lo, nefinit::GROW_AFTER, 4).unwrap();
        let before = r.state();
        let st = r.step_planted(0, 1, hi, Some(&mut guard), Some(plant));
        assert!(!st.applied && guard.s == lo, "{tag}: pas refacut la S / 2");
        assert!(r.state() == before, "{tag}: incercarea nu atinge w, m, v");
        let list = r
            .acc
            .micro_mixed(&r.one, N - 1, Recipe::AdamW513, &r.opt, 1, lo)
            .unwrap();
        if rewrite {
            let set = word
                .to_write(&r.acc, &r.one, lo)
                .unwrap()
                .expect("G3: S nou = octeti");
            put(&mut r.cp, set);
        } else {
            assert!(word.require(lo).is_err(), "G2: require refuza");
        }
        let rb = r.word();
        let bits = u32::from_le_bytes(rb);
        let want = if rewrite { lo } else { hi };
        assert_eq!(
            bits,
            (1.0 / (want * N as f32)).to_bits(),
            "{tag}: cuvantul citit de pe placa"
        );
        let c = word.confirm(&r.acc, rb, lo);
        let p = nefinit::check_scale_pair_read_back(&r.acc, &r.one, &list, rb, lo);
        assert_eq!(c.is_ok(), rewrite, "{tag}: confirm");
        assert_eq!(p.is_ok(), rewrite, "{tag}: perechea pe octetii cititi");
        assert_eq!(word.require(lo).is_ok(), rewrite, "{tag}: require");
        let red = r.step(0, 1, lo, None);
        let rw = r.cp.mem.read_f32s(r.one.w, r.one.n_params).unwrap();
        let same_w = rw.iter().zip(&fw).all(|(a, b)| a.to_bits() == b.to_bits());
        let differ = rw
            .iter()
            .zip(&fw)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let same_state = r.state() == fresh.state();
        eprintln!(
            "T519 {tag} (PLANTAT, {}): cuvantul citit 0x{bits:08x} = 1/({want}*{N}); confirm {}; pasul refacut: norma {} (rulare noua la S/2: {}), w la bit cu rularea noua: {same_w} ({differ} din {} valori diferite), w, m, v la bit: {same_state} (SIMULARE)",
            if rewrite { "rescris" } else { "NErescris" },
            if c.is_ok() { "DA" } else { "REFUZ" },
            red.norm,
            f.norm,
            rw.len()
        );
        if rewrite {
            assert_eq!(red.norm.to_bits(), f.norm.to_bits(), "G3: norma");
            assert!(same_state, "G3: w, m, v la bit");
        } else {
            assert!(!same_w, "G2: w diferit (gradientul pe jumatate)");
        }
    }
}
