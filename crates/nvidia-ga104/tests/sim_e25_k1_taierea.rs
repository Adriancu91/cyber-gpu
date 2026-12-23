//! e25-revizie-motor K1 + K4 (`docs/C-210_K1_TAIEREA_LA_ADUNARE.md`, predictions K1-1…K4-2 written before this code),
//! T501, **SIMULARE**: (K1) the clipping of the mixed accumulation starts at a mean-gradient norm of 1.0 only when
//! the list is built with the real number of micro-batches; the OS's hand-written `step_mixed_accum(…, 2)` at 4
//! micro-batches clips at 0.5 — [`Accum::check_clip`] refuses such a list, [`ga::clip_threshold`] shows it. (K4)
//! [`Accum::micro_mixed_shared_all`] carries the copy `acc = g` with micro-batch 0; without the copy the loss of
//! step 1 is the same bit for bit (nothing sees it), the norm is not. Same shape as T415 / T495 (the OS's `antrenare
//! mini`). Nothing here runs on the RTX 3070 Ti.

use std::sync::OnceLock;

use gpu_compute::train::{self, AdamW, Arch, Batch, Recipe};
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

#[derive(Clone, Copy, PartialEq, Debug)]
enum Mode {
    /// Today's `Accum::micro_mixed` (n from the `Accum`).
    Ours,
    /// As the OS's `gpu_i14.rs:17856`: `micro_mixed`'s three roles, but every list from `step_mixed_accum(…, 2)`,
    /// while the `Accum` sums 4 micro-batches and 1/(S·4) is uploaded.
    OsTwo,
    /// `Accum::micro_mixed_shared_all`, every entry in order (the copy after micro-batch 0).
    SharedAll,
    /// The same lists, the copy forgotten (K4).
    SharedNoCopy,
}

#[derive(Clone, Debug, PartialEq)]
struct Run {
    losses: Vec<f32>,
    /// `res[0]` after each step: S·n·‖mean‖.
    norms: Vec<f32>,
    /// `res + 20` after each step: c/(S·n).
    coefs: Vec<f32>,
    weights: Vec<Vec<f32>>,
}

/// The lists of micro-batch `i` as the OS builds them today: `n_list` written by hand (2), the roles as `micro_mixed`.
fn os_list(
    acc: &Accum,
    plan: &Plan,
    i: usize,
    opt: &AdamW,
    step: u32,
    n_list: usize,
) -> Vec<MixedLaunch> {
    let mut target = plan.clone();
    if i == 0 {
        target.g = acc.acc;
    }
    let mut list = target
        .step_mixed_accum(Recipe::AdamW513, opt, step, S, n_list)
        .unwrap();
    let cut = ga::opt_start(&list).unwrap();
    let after = list.split_off(cut);
    if i == 0 {
        return list;
    }
    if i + 1 < acc.n {
        list.push(MixedLaunch::Std(
            Plan::vadd_launch((acc.acc, plan.g, acc.acc), plan.n_params, "adunare:acc").unwrap(),
        ));
    } else {
        list.push(MixedLaunch::Std(
            Plan::vadd_launch((acc.acc, plan.g, plan.g), plan.n_params, "adunare:final").unwrap(),
        ));
        list.extend(after);
    }
    list
}

const N: usize = 4;

fn pick(s: usize, i: usize) -> usize {
    (s * N + i) % NB
}

fn run(kind: Kind, steps: usize, mode: Mode) -> Run {
    let mut cp = board_with_copy();
    let params = initial();
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let data = batches();
    let one = base_plan(kind);
    let acc = Accum::new(&one, N).unwrap();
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
    let (mut losses, mut norms, mut coefs) = (Vec::new(), Vec::new(), Vec::new());
    for s in 0..steps {
        let st = s as u32 + 1;
        let mut sum = 0.0f64;
        for i in 0..N {
            let (x, y) = &data[pick(s, i)];
            let plan = one.rebatch(x).unwrap();
            put(&mut cp, plan.batch_uploads(x, y).unwrap());
            let (list, copy) = match mode {
                Mode::Ours => (
                    acc.micro_mixed(&plan, i, Recipe::AdamW513, &opt, st, S)
                        .unwrap(),
                    None,
                ),
                Mode::OsTwo => (os_list(&acc, &plan, i, &opt, st, 2), None),
                Mode::SharedAll | Mode::SharedNoCopy => {
                    let mut all = acc
                        .micro_mixed_shared_all(&plan, Recipe::AdamW513, &opt, st, S)
                        .unwrap();
                    assert_eq!(all.len(), N);
                    let (l, c) = all.swap_remove(i);
                    (l, if mode == Mode::SharedAll { c } else { None })
                }
            };
            submit(&mut cp, &mut first, &list);
            if let Some(c) = copy {
                submit_copy(&mut cp, &mut first, c);
            }
            let [(lr, ln), (nr, _)] = plan.step_reads();
            let rows = cp.mem.read_f32s(lr, (ln / 4) as usize).unwrap();
            sum += ts::Outcome::mean_loss(&rows) as f64;
            if i + 1 == N {
                norms.push(cp.mem.read_f32s(nr, 1).unwrap()[0]);
                coefs.push(cp.mem.read_f32s(plan.res + ts::RES_COEF_MIXED, 1).unwrap()[0]);
            }
        }
        losses.push((sum / N as f64) as f32);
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

/// The CPU oracle of PyTorch's accumulation (as T415's): loss/n, sum in order, clipping `clip`, one AdamW step.
fn oracle(steps: usize, clip: f32) -> Vec<Vec<f32>> {
    let mut p = initial();
    let mut adam = AdamW::new(&p, LR, 0.9, 0.999, 1e-8, 0.1);
    let data = batches();
    let inv = 1.0 / N as f32;
    for s in 0..steps {
        let mut acc: Option<Vec<Vec<f32>>> = None;
        for i in 0..N {
            let (x, y) = &data[pick(s, i)];
            let b = Batch {
                inputs: x,
                targets: y,
                batch: B,
                len: T,
            };
            let (_, g) = train::loss_and_grad(&MINI, &p, &b).unwrap();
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
        train::clip_grad_norm(&mut g, clip);
        adam.step(&mut p, &g).unwrap();
    }
    p
}

fn rel_dev(a: &[Vec<f32>], b: &[Vec<f32>]) -> f64 {
    let (mut d, mut n) = (0.0f64, 0.0f64);
    for (x, y) in a.iter().flatten().zip(b.iter().flatten()) {
        d += (*x as f64 - *y as f64).powi(2);
        n += (*y as f64).powi(2);
    }
    (d / n.max(1e-30)).sqrt()
}

/// (mean norm, true coefficient) of each step: ‖mean‖ = res[0]/(S·n), c = coef·S·n.
fn clips(r: &Run) -> Vec<(f64, f64)> {
    let sn = (S as f64) * N as f64;
    r.norms
        .iter()
        .zip(&r.coefs)
        .map(|(nm, c)| (*nm as f64 / sn, *c as f64 * sn))
        .collect()
}

/// K1-1 + K1-2 (+ K1-3 printed and judged): ours clips at 1.0, the OS's hand-written 2 at 0.5.
#[test]
fn t501a_clip_at_one_vs_hand_written_two() {
    let ours = run(Kind::Plain, 3, Mode::Ours);
    let os = run(Kind::Plain, 3, Mode::OsTwo);
    let (co, cs) = (clips(&ours), clips(&os));
    eprintln!("T501a: (norma mediei, coeficientul) noi {co:?}; ca in OS {cs:?}");
    for (k, (nm, c)) in co.iter().enumerate() {
        let want = (1.0 / nm).min(1.0);
        assert!(
            ((c - want) / want).abs() <= 1e-5,
            "K1-1 pasul {}: {c} / {want}",
            k + 1
        );
    }
    for (k, (nm, c)) in cs.iter().enumerate() {
        let want = (0.5 / nm).min(1.0);
        assert!(
            ((c - want) / want).abs() <= 1e-5,
            "K1-2 pasul {}: {c} / {want}",
            k + 1
        );
    }
    // step 1: the same weights and batches, so the same norm, bit for bit
    assert_eq!(
        ours.norms[0].to_bits(),
        os.norms[0].to_bits(),
        "aceeasi norma la pasul 1"
    );
    // K1-3: judged only if one step has a mean norm above 0.5 (else both lists clip the same)
    let ow = oracle(3, 1.0);
    let (dr, dw) = (rel_dev(&ours.weights, &ow), rel_dev(&os.weights, &ow));
    let any = co.iter().any(|(nm, _)| *nm > 0.5);
    eprintln!(
        "T501a K1-3: norma > 0,5 la vreun pas: {any}; abaterea de oracol: noi {dr:.3e}, ca in OS {dw:.3e}"
    );
    if any {
        assert!(dw > dr, "K1-3: lista ca in OS e mai departe de oracol");
    }
}

/// K1-4: the guard. Every list of ours passes at n = 1, 2, 4, 8 (`micro_mixed`, `micro_mixed_shared`,
/// `step_mixed_accum_until_opt`); the hand-written 2 is refused at n = 4 and n = 8; the threshold is printed.
#[test]
fn t501b_check_clip_guard() {
    let params = initial();
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    for kind in [Kind::Plain, Kind::Fused] {
        let one = base_plan(kind);
        for n in [1usize, 2, 4, 8] {
            let acc = Accum::new(&one, n).unwrap();
            let mut seen = 0;
            for i in 0..n {
                let a = acc
                    .micro_mixed(&one, i, Recipe::AdamW513, &opt, 3, S)
                    .unwrap();
                let b = acc
                    .micro_mixed_shared(&one, i, Recipe::AdamW513, &opt, 3, S)
                    .unwrap();
                let ka = acc.check_clip(&a, S).unwrap();
                let kb = acc.check_clip(&b, S).unwrap();
                assert_eq!(ka, kb, "{kind:?} n = {n}: aceleasi lansari de norma");
                seen += ka;
                if i + 1 == n {
                    assert_eq!(ka, 2, "{kind:?} n = {n}: norma-parti + norma-taiere");
                    assert_eq!(
                        ga::clip_threshold(&a, S, n),
                        Some(1.0),
                        "{kind:?} n = {n}: pragul 1,0"
                    );
                } else {
                    assert_eq!(
                        ka, 0,
                        "{kind:?} n = {n}: fara optimizator inainte de ultimul"
                    );
                }
            }
            assert_eq!(seen, 2, "{kind:?} n = {n}: o singura norma pe pas");
            let (u, _) = one.step_mixed_accum_until_opt(&opt, 3, S, n).unwrap();
            assert_eq!(
                acc.check_clip(&u, S).unwrap(),
                2,
                "{kind:?} n = {n}: M-1 until_opt"
            );
        }
        for (n, thr) in [(4usize, 0.5f32), (8, 0.25)] {
            let acc = Accum::new(&one, n).unwrap();
            let l = os_list(&acc, &one, n - 1, &opt, 3, 2);
            assert!(
                acc.check_clip(&l, S).is_err(),
                "{kind:?} n = {n}: lista cu 2 refuzata"
            );
            assert_eq!(
                ga::clip_threshold(&l, S, n),
                Some(thr),
                "{kind:?} n = {n}: pragul"
            );
            eprintln!("T501b {kind:?}: n = {n}, lista cu 2 -> pragul {thr} (refuzata)");
        }
        // a wrong S is refused too (S·n compared, not n alone)
        let acc = Accum::new(&one, 4).unwrap();
        let a = acc
            .micro_mixed(&one, 3, Recipe::AdamW513, &opt, 3, S)
            .unwrap();
        assert!(
            acc.check_clip(&a, 2.0 * S).is_err(),
            "{kind:?}: S gresit refuzat"
        );
    }
}

/// K4-1 + K4-2: `micro_mixed_shared_all` in order = T495's chain (shared lists + `first_copy` sent after micro-batch
/// 0) = `micro_mixed`, bit for bit; without the copy the loss of step 1 is the same, the norm of step 1 is not.
#[test]
fn t501c_shared_all_carries_the_copy() {
    for kind in [Kind::Plain, Kind::Fused] {
        let all = run(kind, 3, Mode::SharedAll);
        let ours = run(kind, 3, Mode::Ours);
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&all.losses),
            bits(&ours.losses),
            "{kind:?} K4-1 pierderile"
        );
        assert_eq!(bits(&all.norms), bits(&ours.norms), "{kind:?} K4-1 normele");
        assert_eq!(
            bits(&all.weights.concat()),
            bits(&ours.weights.concat()),
            "{kind:?} K4-1 greutatile"
        );
        let lost = run(kind, 3, Mode::SharedNoCopy);
        eprintln!(
            "T501c {kind:?}: pierderile cu copie {:?}, fara {:?}; normele {:?} / {:?}",
            all.losses, lost.losses, all.norms, lost.norms
        );
        assert_eq!(
            all.losses[0].to_bits(),
            lost.losses[0].to_bits(),
            "{kind:?} K4-2 pierderea pasului 1 la fel"
        );
        assert_ne!(
            all.norms[0].to_bits(),
            lost.norms[0].to_bits(),
            "{kind:?} K4-2 norma pasului 1 diferita"
        );
    }
}

/// The new functions refuse what they should: `micro_mixed_shared_all` at n = 1 is the plain step with no copy;
/// `clip_threshold` without a norm launch is `None`.
#[test]
fn t501d_edges() {
    let params = initial();
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let one = base_plan(Kind::Plain);
    let a1 = Accum::new(&one, 1).unwrap();
    let all = a1
        .micro_mixed_shared_all(&one, Recipe::AdamW513, &opt, 1, S)
        .unwrap();
    assert_eq!(all.len(), 1);
    assert!(all[0].1.is_none(), "n = 1: fara copie");
    assert_eq!(
        all[0].0,
        one.step_mixed(Recipe::AdamW513, &opt, 1, S).unwrap()
    );
    let a4 = Accum::new(&one, 4).unwrap();
    let all = a4
        .micro_mixed_shared_all(&one, Recipe::AdamW513, &opt, 1, S)
        .unwrap();
    assert_eq!(
        all.iter().filter(|(_, c)| c.is_some()).count(),
        1,
        "o singura copie"
    );
    assert_eq!(
        all[0].1,
        Some(a4.first_copy(&one).unwrap()),
        "copia dupa micro-lotul 0"
    );
    assert_eq!(
        ga::clip_threshold(&all[0].0, S, 4),
        None,
        "micro-lotul 0 fara norma"
    );
    assert!(
        a4.micro_mixed_shared_all(&one, Recipe::AdamW513, &opt, 0, S)
            .is_err(),
        "pasul 0"
    );
}
