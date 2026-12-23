//! C-210, the growth path on the board (`docs/C-210_DRUMUL_DE_MARIRE_PE_PLACA.md`), T500, **SIMULARE**: the four pieces
//! of arm B of Kronos's S222 put together for the first time — a trained model grown with `model_mare::grow`, trained
//! in Kronos's form (accumulation over micro-batches) on **one set of chain zones** (`Accum::micro_mixed_shared` +
//! `first_copy`), with the grouping that fits 16 × 768 on the board (3 × 8 instead of 6 × 4, the same 24 windows).
//! Predictions D1–D5 written before this code (§2 of the note); D5 = the board probe's rule DP-1…DP-4 in code. Same
//! small shape as T495 / T499. Nothing here runs on the RTX 3070 Ti.

use std::sync::OnceLock;

use gpu_compute::train::{self as tr, AdamW, Arch, Recipe};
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
use nvidia_ga104::grad_accum::Accum;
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
/// Batches generated: 0..4 train the "old" model (lot 2), their 24 rows after that feed the runs of D1–D3.
const NB: usize = 16;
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

use nvidia_ga104::model_mare::{self as mm, Answer, NewLayer, Placement, ProbeRun};

/// One row (`T` symbols in, `T` out) of the generated batches, in order: row `r` = half `r % 2` of batch `r / 2`.
fn row(r: usize) -> (&'static [u32], &'static [u32]) {
    let (x, y) = &batches()[r / B];
    let h = r % B;
    (&x[h * T..(h + 1) * T], &y[h * T..(h + 1) * T])
}

/// The rows `first..first + lot` as one micro-batch.
fn micro(first: usize, lot: usize) -> (Vec<u32>, Vec<u32>) {
    let (mut x, mut y) = (Vec::new(), Vec::new());
    for r in first..first + lot {
        let (a, b) = row(r);
        x.extend_from_slice(a);
        y.extend_from_slice(b);
    }
    (x, y)
}

fn base_plan(kind: Kind, a: Arch, lot: usize) -> Plan {
    let (x, _) = micro(0, lot);
    let p = Plan::new(a, lot, T, &x, HEAP).unwrap();
    match kind {
        Kind::Plain => p.resident().unwrap(),
        Kind::Fused => p.with_fused_back().with_fused_gelu().resident().unwrap(),
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[derive(Clone, Debug, PartialEq)]
struct Run {
    /// Per step, per micro-batch: the loss of every row (bits).
    rows: Vec<Vec<Vec<u32>>>,
    /// Per step: the mean of the micro-batch means, as T495.
    losses: Vec<u32>,
    norms: Vec<u32>,
    weights: Vec<u32>,
    acc: Vec<u32>,
    params: Vec<Vec<f32>>,
}

/// `steps` optimizer steps of `n` micro-batches of `lot` rows of `a` from `params`, rows from `first_row` on;
/// `shared` = `micro_mixed_shared` + the copy after micro-batch 0, else today's `micro_mixed` (n − 1 plan copies).
#[allow(clippy::too_many_arguments)]
fn run(
    kind: Kind,
    a: Arch,
    params: &[Vec<f32>],
    lot: usize,
    n: usize,
    steps: usize,
    shared: bool,
    first_row: usize,
) -> Run {
    let mut cp = board_with_copy();
    let opt = AdamW::new(params, LR, 0.9, 0.999, 1e-8, 0.1);
    let one = base_plan(kind, a, lot);
    let acc = Accum::new(&one, n).unwrap();
    let pick = |s: usize, i: usize| micro(first_row + (s * n + i) * lot, lot);
    let d0 = pick(0, 0);
    put(
        &mut cp,
        one.rebatch(&d0.0)
            .unwrap()
            .uploads(params, &d0.0, &d0.1)
            .unwrap(),
    );
    if n > 1 {
        put(&mut cp, acc.uploads(&one));
        put(&mut cp, acc.mixed_uploads(&one, S).unwrap());
    } else {
        put(&mut cp, one.mixed_uploads(S).unwrap());
    }
    let mut first = 0x7000u32;
    let (mut rows, mut losses, mut norms) = (Vec::new(), Vec::new(), Vec::new());
    for s in 0..steps {
        let mut sum = 0.0f64;
        let mut step_rows = Vec::new();
        for i in 0..n {
            let (x, y) = pick(s, i);
            let plan = one.rebatch(&x).unwrap();
            put(&mut cp, plan.batch_uploads(&x, &y).unwrap());
            let st = s as u32 + 1;
            let list = if n == 1 {
                plan.step_mixed(Recipe::AdamW513, &opt, st, S)
            } else if shared {
                acc.micro_mixed_shared(&plan, i, Recipe::AdamW513, &opt, st, S)
            } else {
                acc.micro_mixed(&plan, i, Recipe::AdamW513, &opt, st, S)
            }
            .unwrap();
            submit(&mut cp, &mut first, &list);
            if n > 1 && shared && i == 0 {
                submit_copy(&mut cp, &mut first, acc.first_copy(&plan).unwrap());
            }
            let [(lr, ln), (nr, _)] = plan.step_reads();
            let r = cp.mem.read_f32s(lr, (ln / 4) as usize).unwrap();
            sum += ts::Outcome::mean_loss(&r) as f64;
            step_rows.push(bits(&r));
            if i + 1 == n {
                norms.push(cp.mem.read_f32s(nr, 1).unwrap()[0].to_bits());
            }
        }
        rows.push(step_rows);
        losses.push(((sum / n as f64) as f32).to_bits());
    }
    let w = cp.mem.read_f32s(one.w, one.n_params).unwrap();
    Run {
        rows,
        losses,
        norms,
        weights: bits(&w),
        acc: if n > 1 {
            bits(&cp.mem.read_f32s(acc.acc, one.n_params).unwrap())
        } else {
            Vec::new()
        },
        params: one.unflat(&w).unwrap(),
    }
}

/// The "old" model: 2 steps of 2 micro-batches of 2 rows (rows 0..8), today's accumulation.
fn trained() -> &'static Vec<Vec<f32>> {
    static W: OnceLock<Vec<Vec<f32>>> = OnceLock::new();
    W.get_or_init(|| run(Kind::Plain, MINI, &initial(), B, 2, 2, false, 0).params)
}

const D_ROWS: usize = 4 * B;

fn grown(to: usize, p: Placement) -> (Arch, Vec<Vec<f32>>) {
    let a = Arch { layers: to, ..MINI };
    (
        a,
        mm::grow(&MINI, trained(), to, p, NewLayer::CopyBelow).unwrap(),
    )
}

/// D1: arm B starts where arm A ends — the grown model on the shared accumulated path (n = 4, lot 2): every row of
/// the 4 micro-batches of step 1, bit for bit the old model's on the same path.
#[test]
fn t500a_arm_b_starts_at_arm_a() {
    assert_ne!(
        bits(&trained()[4]),
        bits(&initial()[4]),
        "D1: modelul s-a antrenat"
    );
    for kind in [Kind::Plain, Kind::Fused] {
        let old = run(kind, MINI, trained(), B, 4, 1, true, D_ROWS);
        for (to, p) in [(4usize, Placement::Spread), (3, Placement::Top)] {
            let (a, w) = grown(to, p);
            let new = run(kind, a, &w, B, 4, 1, true, D_ROWS);
            assert_eq!(new.rows[0].len(), 4);
            for (i, (o, g)) in old.rows[0].iter().zip(&new.rows[0]).enumerate() {
                assert_eq!(o.len(), B * T);
                assert!(o.iter().all(|x| f32::from_bits(*x).is_finite()));
                assert_eq!(g, o, "D1 {kind:?} 2 -> {to} {p:?} micro-lotul {i}");
            }
            assert_eq!(new.losses[0], old.losses[0], "D1 media pasului 1");
            println!(
                "D1 {kind:?} 2 -> {to} {p:?}: 4 micro-loturi x {} randuri identice la bit (pierderea pasului 1 {:.6})",
                B * T,
                f32::from_bits(old.losses[0])
            );
        }
    }
}

/// D2: the grouping does not change a row's loss — grown model, step 1, lot 1 × 8 against lot 2 × 4 on the same 8
/// rows; the step's mean within 1e-6 (relative).
#[test]
fn t500b_grouping_keeps_every_row() {
    let (a, w) = grown(4, Placement::Spread);
    let g24 = run(Kind::Plain, a, &w, B, 4, 1, true, D_ROWS);
    let g18 = run(Kind::Plain, a, &w, 1, 8, 1, true, D_ROWS);
    let flat = |r: &Run| r.rows[0].concat();
    assert_eq!(flat(&g18).len(), 8 * T);
    assert_eq!(flat(&g18), flat(&g24), "D2 fiecare rand");
    let (x, y) = (
        f32::from_bits(g24.losses[0]) as f64,
        f32::from_bits(g18.losses[0]) as f64,
    );
    let rel = ((y - x) / x).abs();
    assert!(rel <= 1e-6, "D2 media: {x} fata de {y} ({rel:e})");
    println!(
        "D2: 8 x {T} randuri identice la bit la lot 1 x 8 si lot 2 x 4; media pasului {x:.7} / {y:.7} (relativ {rel:.1e})"
    );
}

/// D3: the grown model on the board's path (lot 1 × 8, shared zones) = today's accumulation, 3 steps, bit for bit.
#[test]
fn t500c_grown_shared_same_bits_as_today() {
    let (a, w) = grown(4, Placement::Spread);
    let today = run(Kind::Plain, a, &w, 1, 8, 3, false, D_ROWS);
    let shared = run(Kind::Plain, a, &w, 1, 8, 3, true, D_ROWS);
    assert_eq!(shared.losses, today.losses, "D3 pierderile");
    assert_eq!(shared.norms, today.norms, "D3 normele");
    assert_eq!(shared.weights, today.weights, "D3 greutatile");
    assert_eq!(shared.acc, today.acc, "D3 acc");
    assert!(today.losses.iter().all(|b| f32::from_bits(*b).is_finite()));
    // The new layers learn on this path too.
    let map = mm::grow_map(MINI.layers, 4, Placement::Spread).unwrap();
    for (l, m) in map.iter().enumerate() {
        if m.is_err() {
            for k in mm::ZERO_OUTPUTS {
                let t = &shared.params[2 + tr::PER_LAYER * l + k];
                assert!(
                    t.iter().any(|&x| x != 0.0),
                    "D3 stratul nou {l}, tensorul {k}"
                );
            }
        }
    }
    println!(
        "D3: 3 pasi lot 1 x 8, zone comune = adunarea de azi, la bit; pierderile {:?}",
        shared
            .losses
            .iter()
            .map(|b| format!("{:.5}", f32::from_bits(*b)))
            .collect::<Vec<_>>()
    );
}

/// D4: the shape chosen for 16 × 768 at the MEASURED free memory (CALCUL / DEDUS).
#[test]
fn t500d_shape_for_16x768() {
    let free = mm::VRAM_FREE_MEASURED_MIB;
    let b = mm::choose(16, free)
        .unwrap()
        .expect("D4: 16 x 768 trebuie sa incapa");
    assert_eq!((b.batch, b.n, b.shared), (3, 8, true), "D4 forma");
    let m = b.margin_mib(free);
    assert!((2_300..=2_550).contains(&m), "D4 marja {m}");
    let ms = mm::step_us(&b) / 1000.0;
    assert!((395.0..=425.0).contains(&ms), "D4 pasul {ms}");
    let b64 = mm::budget(mm::arch(16), 6, 4, true).unwrap();
    let f = mm::preflight(&b64, free);
    let m64 = b64.margin_mib(free);
    assert!(matches!(f, mm::Fit::AtLimit { .. }), "D4 6 x 4: {f:?}");
    assert!((250..=350).contains(&m64), "D4 marja 6 x 4 {m64}");
    assert!(mm::may_start(f, true) && !mm::may_start(f, false));
    let ms64 = mm::step_us(&b64) / 1000.0;
    println!(
        "D4: 16 x 768 -> 3 x 8 comune, INCAPE +{m} MiB, pasul ~{ms:.1} ms; 6 x 4 comune LA LIMITA +{m64} MiB, ~{ms64:.1} ms (DEDUS)"
    );
}

/// D5: the board probe's rule DP-1…DP-4 (`judge_grow_probe`), on made-up rows.
#[test]
fn t500e_the_board_rule() {
    let fall = |start: f32| -> Vec<f32> { (0..200).map(|k| start - 0.0005 * k as f32).collect() };
    let r = fall(1.74);
    let mut a = fall(1.74);
    a[0] = 1.74 + 4e-6;
    let b = fall(1.74);
    let run = |l: &'static [f32], free, ms| ProbeRun {
        losses: l,
        free_mib: free,
        step_ms: ms,
    };
    let leak = |v: Vec<f32>| -> &'static [f32] { Box::leak(v.into_boxed_slice()) };
    let (r, a, b) = (leak(r), leak(a), leak(b));
    let rr = run(&r[..20], None, Some(273.0));
    // All good.
    let v = mm::judge_grow_probe(
        &rr,
        &run(a, Some(2_600), Some(420.0)),
        Some(&run(b, Some(400), Some(360.0))),
    );
    assert_eq!(
        (
            v.dp1_a, v.dp1_b, v.dp2, v.dp3, v.dp4_a, v.dp4_b, v.path, v.b_usable
        ),
        (
            Answer::Yes,
            Answer::Yes,
            Answer::Yes,
            Answer::Yes,
            Answer::Yes,
            Answer::Yes,
            Answer::Yes,
            Answer::Yes
        )
    );
    // (b) under 300 MiB: the path still works, (b) does not carry arm B; no (b): not applicable.
    let v = mm::judge_grow_probe(
        &rr,
        &run(a, Some(2_600), Some(420.0)),
        Some(&run(b, Some(250), None)),
    );
    assert_eq!(
        (v.path, v.b_usable, v.dp4_b),
        (Answer::Yes, Answer::No, Answer::Undecided)
    );
    let v = mm::judge_grow_probe(&rr, &run(a, Some(2_600), Some(500.0)), None);
    assert_eq!(
        (v.path, v.b_usable, v.dp1_b, v.dp4_a),
        (
            Answer::Yes,
            Answer::NotApplicable,
            Answer::NotApplicable,
            Answer::No
        )
    );
    // DP-1: 2e-5 off at (a) = a mistake; (b) one bit off = a mistake.
    let mut a2 = a.to_vec();
    a2[0] = 1.74 + 2e-5;
    let mut b2 = b.to_vec();
    b2[0] = f32::from_bits(b2[0].to_bits() + 1);
    let (a2, b2) = (leak(a2), leak(b2));
    let v = mm::judge_grow_probe(
        &rr,
        &run(a2, Some(2_600), None),
        Some(&run(b2, Some(400), None)),
    );
    assert_eq!(
        (v.dp1_a, v.dp1_b, v.path, v.b_usable),
        (Answer::No, Answer::No, Answer::No, Answer::No)
    );
    // DP-2: 299 MiB; missing = NEDECIS, never DA.
    let v = mm::judge_grow_probe(&rr, &run(a, Some(299), None), None);
    assert_eq!((v.dp2, v.path), (Answer::No, Answer::No));
    let v = mm::judge_grow_probe(&rr, &run(a, None, None), None);
    assert_eq!((v.dp2, v.path), (Answer::Undecided, Answer::Undecided));
    // DP-3: a NaN, a rise of more than 0.05, a short run.
    let mut a3 = a.to_vec();
    a3[120] = f32::NAN;
    let mut a4 = a.to_vec();
    for x in &mut a4[150..] {
        *x = 1.80;
    }
    let (a3, a4) = (leak(a3), leak(a4));
    assert_eq!(
        mm::judge_grow_probe(&rr, &run(a3, Some(2_600), None), None).dp3,
        Answer::No
    );
    assert_eq!(
        mm::judge_grow_probe(&rr, &run(a4, Some(2_600), None), None).dp3,
        Answer::No
    );
    let v = mm::judge_grow_probe(&rr, &run(&a[..120], Some(2_600), None), None);
    assert_eq!((v.dp3, v.path), (Answer::Undecided, Answer::Undecided));
    // No reference line: DP-1 NEDECIS.
    let v = mm::judge_grow_probe(&run(&[], None, None), &run(a, Some(2_600), None), None);
    assert_eq!((v.dp1_a, v.path), (Answer::Undecided, Answer::Undecided));
    println!("D5: regula DP-1...DP-4 citita mecanic: 9 cazuri, lipsa = NEDECIS, niciodata DA");
}
