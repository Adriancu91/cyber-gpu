//! C-183 G2 step (d) — T426, SIMULARE: **gradient accumulation in the patch phase** — [`Accum`] (C-170 G3) on the
//! resident patch arena ([`Plan::new_patches_resident`]): every micro-batch = `rebatch_patches` + `batch_uploads_patches`,
//! the loss scaled by 1/n inside `xent_k`, the sum by `vadd`, then the norm, the clipping and AdamW once. Predictions
//! A1–A4: `docs/C-183_G2_FAZA_PE_BUCATI.md` §5.9, written before the test. Nothing here runs on the RTX 3070 Ti.

use std::path::{Path, PathBuf};

use gpu_compute::train::{self, AdamW, MIC, PatchBatch, Recipe};
use gpu_sim::cmdproc::{
    CommandProcessor, GNORM_NEEDS, LN_BACK_NEEDS, LN_FWD_NEEDS, MM_TRAIN_NEEDS, XENT_NEEDS,
    attn_back_on_cpu, attn_fwd_on_cpu, colsum_on_cpu, emb_back_k_on_cpu, emb_back_on_cpu,
    emb_fwd_k_on_cpu, emb_fwd_on_cpu, gelu_tr_on_cpu, gnorm_on_cpu, ln_back_on_cpu, ln_fwd_on_cpu,
    mm_train_on_cpu, opt_step_on_cpu, vadd_on_cpu, xent_k_on_cpu, xent_on_cpu,
};
use nvidia_ga104::grad_accum::Accum;
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::train_step::{self as ts, PROGRAMS, PROGRAMS_PATCH_EXTRA, Plan, Prog};
use nvidia_ga104::transfer;
use nvidia_rm570::regs::clc7c0 as c;

const A: train::Arch = MIC;
const B: usize = 2;
const K: usize = 4;
const N: usize = 8;

const VA: u64 = nvidia_ga104::mmu::VA_BASE;
const ZONE: u64 = VA + 0x20_0000;
const REC: u64 = VA + 0x30_0000;
const PUSH: u64 = VA + 0x32_0000;
const PROGS: u64 = VA + 0x40_0000;
const HEAP: u64 = VA + 0x100_0000;

fn prog_va(p: Prog) -> u64 {
    PROGS + 0x1_0000 * p.index() as u64
}

fn date(sub: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../gpu-compute/tests/date")
        .join(sub)
}

fn read_f32(p: &Path) -> Vec<f32> {
    let b = std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn read_i32(p: &Path) -> Vec<u32> {
    let b = std::fs::read(p).unwrap();
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::try_from(i32::from_le_bytes(*c)).unwrap())
        .collect()
}

fn tensors(dir: &Path) -> Vec<Vec<f32>> {
    A.tensors()
        .iter()
        .map(|t| {
            let v = read_f32(&dir.join(format!("{}.f32", t.name)));
            assert_eq!(v.len(), t.elements(), "{}", t.name);
            v
        })
        .collect()
}

fn initial() -> Vec<Vec<f32>> {
    tensors(&date("pas_de_aur_mic/initiale"))
}

fn windows() -> Vec<u32> {
    read_i32(&date("pas_bucati_mic/ferestre.i32"))
}

fn board() -> CommandProcessor {
    ts::check_programs().expect("SHA-256 programe");
    let mut cp = CommandProcessor::new();
    for &p in PROGRAMS.iter().chain(&PROGRAMS_PATCH_EXTRA) {
        let code = p.code();
        match p {
            Prog::MmTrain => cp.register_program_with_needs(code, mm_train_on_cpu, MM_TRAIN_NEEDS),
            Prog::Xent => cp.register_program_with_needs(code, xent_on_cpu, XENT_NEEDS),
            Prog::XentK => cp.register_program_with_needs(code, xent_k_on_cpu, XENT_NEEDS),
            Prog::LnFwd => cp.register_program_with_needs(code, ln_fwd_on_cpu, LN_FWD_NEEDS),
            Prog::LnBack => cp.register_program_with_needs(code, ln_back_on_cpu, LN_BACK_NEEDS),
            Prog::Colsum => cp.register_program(code, colsum_on_cpu),
            Prog::GeluTr => cp.register_program(code, gelu_tr_on_cpu),
            Prog::AttnFwd => cp.register_program(code, attn_fwd_on_cpu),
            Prog::AttnBack => cp.register_program(code, attn_back_on_cpu),
            Prog::EmbFwd => cp.register_program(code, emb_fwd_on_cpu),
            Prog::EmbFwdK => cp.register_program(code, emb_fwd_k_on_cpu),
            Prog::EmbBack => cp.register_program(code, emb_back_on_cpu),
            Prog::EmbBackK => cp.register_program(code, emb_back_k_on_cpu),
            Prog::Gnorm => cp.register_program_with_needs(code, gnorm_on_cpu, GNORM_NEEDS),
            Prog::OptStep => cp.register_program(code, opt_step_on_cpu),
            Prog::Vadd => cp.register_program(code, vadd_on_cpu),
            other => panic!("program neasteptat: {other:?}"),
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

/// Six batches of windows `[B, (N+1)·K]`: T420's, then pseudo-random ones — batch 3 with every input token distinct
/// (the room full), batch 5 with only three distinct tokens.
fn batches() -> Vec<Vec<u32>> {
    let len = B * (N + 1) * K;
    let mut out = vec![windows()];
    let mut x = 0x2545_f491u32;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        x
    };
    for i in 1..6 {
        let w: Vec<u32> = match i {
            3 => (0..len as u32)
                .map(|j| (j * 37 + 11) % A.vocab as u32)
                .collect(),
            5 => (0..len)
                .map(|_| [3u32, 77, 200][(next() % 3) as usize])
                .collect(),
            _ => (0..len).map(|_| next() % A.vocab as u32).collect(),
        };
        out.push(w);
    }
    out
}

fn read_bits(cp: &CommandProcessor, va: u64, n: usize) -> Vec<u32> {
    cp.mem
        .read_f32s(va, n)
        .unwrap()
        .iter()
        .map(|x| x.to_bits())
        .collect()
}

/// After every step: the losses' bits, then w, m, v (bits).
type State = (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>);

fn state(cp: &CommandProcessor, plan: &Plan) -> State {
    (
        read_bits(cp, plan.loss_rows, B * N),
        read_bits(cp, plan.w, plan.n_params),
        read_bits(cp, plan.m, plan.n_params),
        read_bits(cp, plan.v, plan.n_params),
    )
}

/// `steps` optimizer steps of `n` micro-batches each on one resident arena; micro-batch i of step s uses
/// `micro[(s·n + i) % micro.len()]`. Returns the state after every optimizer step (losses = the last micro-batch's rows)
/// and the mean loss of every step.
fn accum_run(micro: &[Vec<u32>], n: usize, steps: u32) -> (Vec<State>, Vec<f32>) {
    let plan0 = Plan::new_patches_resident(A, B, N, K, &micro[0], HEAP).unwrap();
    let acc = Accum::new(&plan0, n).unwrap();
    let mut cp = board();
    let params = initial();
    for (va, bytes) in plan0.uploads_patches(&params, &micro[0]).unwrap() {
        cp.mem.write(va, &bytes);
    }
    for (va, bytes) in acc.uploads(&plan0) {
        cp.mem.write(va, &bytes);
    }
    let opt = AdamW::recipe_513(&params);
    let mut first = 0x7000u32;
    let (mut states, mut means) = (Vec::new(), Vec::new());
    let mut j = 0usize;
    for s in 1..=steps {
        let mut sum = 0.0f64;
        let mut last = None;
        for i in 0..n {
            let w = &micro[j % micro.len()];
            j += 1;
            let plan = plan0.rebatch_patches(w).unwrap();
            for (va, bytes) in plan.batch_uploads_patches(w).unwrap() {
                cp.mem.write(va, &bytes);
            }
            let list = acc.micro(&plan, i, Recipe::AdamW513, &opt, s).unwrap();
            submit(&mut cp, &mut first, &list);
            let rows = cp.mem.read_f32s(plan.loss_rows, B * N).unwrap();
            sum += ts::Outcome::mean_loss(&rows) as f64;
            last = Some(plan);
        }
        means.push((sum / n as f64) as f32);
        states.push(state(&cp, &last.unwrap()));
    }
    (states, means)
}

/// The plain patch step (no accumulation) on the same windows every step.
fn plain_run(w: &[u32], steps: u32) -> Vec<State> {
    let plan = Plan::new_patches_resident(A, B, N, K, w, HEAP).unwrap();
    let mut cp = board();
    let params = initial();
    for (va, bytes) in plan.uploads_patches(&params, w).unwrap() {
        cp.mem.write(va, &bytes);
    }
    let opt = AdamW::recipe_513(&params);
    let mut first = 0x7000u32;
    (1..=steps)
        .map(|s| {
            let list = plan.step(Recipe::AdamW513, &opt, s).unwrap();
            submit(&mut cp, &mut first, &list);
            state(&cp, &plan)
        })
        .collect()
}

#[test]
fn t426a_the_lists() {
    // A1.
    let bs = batches();
    let plan = Plan::new_patches_resident(A, B, N, K, &bs[0], HEAP).unwrap();
    let opt = AdamW::recipe_513(&initial());
    let one = Accum::new(&plan, 1).unwrap();
    let a = one.micro(&plan, 0, Recipe::AdamW513, &opt, 1).unwrap();
    let b = plan.step(Recipe::AdamW513, &opt, 1).unwrap();
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(
            (x.prog, x.tag, x.cbuf, x.grid),
            (y.prog, y.tag, y.cbuf, y.grid)
        );
    }
    let two = Accum::new(&plan, 2).unwrap();
    assert!(two.acc >= plan.end);
    let m0 = two.micro(&plan, 0, Recipe::AdamW513, &opt, 1).unwrap();
    let m1 = two.micro(&plan, 1, Recipe::AdamW513, &opt, 1).unwrap();
    assert!(
        m0.iter()
            .all(|l| l.prog != Prog::OptStep && l.prog != Prog::Gnorm)
    );
    let tags: Vec<&str> = m1.iter().map(|l| l.tag).collect();
    let at = tags.iter().position(|t| *t == "adunare:final").unwrap();
    assert!(m1[at + 1..].iter().any(|l| l.prog == Prog::OptStep));
    for l in m0.iter().chain(&m1) {
        assert!(
            PROGRAMS.contains(&l.prog) || PROGRAMS_PATCH_EXTRA.contains(&l.prog),
            "{:?}",
            l.prog
        );
    }
    assert!(
        m0.iter().any(|l| l.prog == Prog::XentK) && m1.iter().any(|l| l.prog == Prog::EmbBackK)
    );
    println!(
        "kt t426a lansari n1={} micro0={} micro_ultim={}",
        a.len(),
        m0.len(),
        m1.len()
    );
}

#[test]
fn t426b_accumulation_on_the_simulated_board() {
    let bs = batches();
    // A2: n = 2 with the same windows twice = the plain step, bit for bit.
    let (acc2, _) = accum_run(&bs[..1], 2, 3);
    let plain = plain_run(&bs[0], 3);
    for (s, (a, b)) in acc2.iter().zip(&plain).enumerate() {
        assert_eq!(a.0, b.0, "A2 pasul {}: pierderile", s + 1);
        assert_eq!(a.1, b.1, "A2 pasul {}: greutatile", s + 1);
        assert_eq!(a.2, b.2, "A2 pasul {}: m", s + 1);
        assert_eq!(a.3, b.3, "A2 pasul {}: v", s + 1);
    }
    // A3: n = 4, four different batches per step, three steps, against the processor.
    let micro: Vec<Vec<u32>> = bs[..4].to_vec();
    let (acc4, means) = accum_run(&micro, 4, 3);
    let mut params = initial();
    let mut adam = AdamW::recipe_513(&params);
    let mut worst_loss = 0.0f64;
    let mut cpu_means = Vec::new();
    for board_mean in means.iter().take(3) {
        let mut sum: Option<Vec<Vec<f32>>> = None;
        let mut loss = 0.0f64;
        for w in &micro {
            let pb = PatchBatch::new(w, B, K).unwrap();
            let (l, g) = train::loss_and_grad_patches(&A, &params, &pb).unwrap();
            loss += l as f64;
            let g: Vec<Vec<f32>> = g
                .iter()
                .map(|t| t.iter().map(|x| x * 0.25).collect())
                .collect();
            sum = Some(match sum {
                None => g,
                Some(a) => a
                    .iter()
                    .zip(&g)
                    .map(|(x, y)| x.iter().zip(y).map(|(p, q)| p + q).collect())
                    .collect(),
            });
        }
        let mut g = sum.unwrap();
        train::clip_grad_norm(&mut g, 1.0);
        adam.step(&mut params, &g).unwrap();
        let m = loss / 4.0;
        cpu_means.push(m as f32);
        worst_loss = worst_loss.max((*board_mean as f64 - m).abs() / m.abs());
    }
    let w3: Vec<f32> = acc4[2].1.iter().map(|&x| f32::from_bits(x)).collect();
    let flat: Vec<f32> = params.iter().flatten().copied().collect();
    let ww = w3
        .iter()
        .zip(&flat)
        .map(|(a, b)| (*a as f64 - *b as f64).abs())
        .fold(0.0f64, f64::max);
    println!(
        "kt t426b n2=pas_obisnuit bit cu bit (3 pasi); n4 pierderi_placa={means:?} procesor={cpu_means:?} rel={worst_loss:.2e} w3_abs={ww:.2e}"
    );
    assert!(worst_loss <= 1e-5, "A3 pierderi: {worst_loss:e}");
    assert!(ww <= train::TOL_ADAMW_W_ABS as f64, "A3 greutati: {ww:e}");
}

#[test]
fn t426c_513_calc() {
    // A4 (CALCUL): #513, batch 6, n = 128, K = 4, 4 micro-batches.
    let a = train::M513;
    let (batch, n, k) = (6usize, 128usize, 4usize);
    let w: Vec<u32> = (0..batch * (n + 1) * k)
        .map(|i| (i * 7919 % a.vocab) as u32)
        .collect();
    let r = Plan::new_patches_resident(a, batch, n, k, &w, HEAP).unwrap();
    let acc = Accum::new(&r, 4).unwrap();
    let total = acc.end - r.base;
    println!(
        "kt t426c acc={:.1} MiB arena_cu_acc={:.1} MiB texte_pe_pas={}",
        acc.extra_bytes() as f64 / 1048576.0,
        total as f64 / 1048576.0,
        4 * batch
    );
    assert_eq!(acc.extra_bytes(), 4 * r.n_params as u64);
    assert!(total < 7 * 1_000_000_000);
}
