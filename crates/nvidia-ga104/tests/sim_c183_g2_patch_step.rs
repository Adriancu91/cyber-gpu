//! C-183 G2 step (b) — T424, SIMULARE: **the whole patch-phase step on the simulated board** (Kronos `model_trepte`,
//! K = 4 tokens per patch): [`Plan::new_patches`] — `emb_fwd_k` → the two layers with T = n → the tied head →
//! `xent_k` → back → `emb_back` (positions) + `emb_back_k` (tokens, scale 1/K) → `gnorm` → `opt_step` (AdamW 513,
//! clipping 1.0) — launched through our pushbuffer + QMD in the command processor model, every program on its CPU
//! stand-in. Judged against the processor oracle (`gpu_compute::train::loss_and_grad_patches` + clipping + AdamW) and
//! against PyTorch running Kronos's code unchanged (the T420 data). Predictions S1–S6: `docs/C-183_G2_FAZA_PE_BUCATI.md`
//! §5.5, written before the code. Nothing here runs on the RTX 3070 Ti.

use std::path::{Path, PathBuf};

use gpu_compute::train::{self, AdamW, MIC, PatchBatch, Recipe};
use gpu_sim::cmdproc::{
    CommandProcessor, GNORM_NEEDS, LN_BACK_NEEDS, LN_FWD_NEEDS, MM_TRAIN_NEEDS, XENT_NEEDS,
    attn_back_on_cpu, attn_fwd_on_cpu, colsum_on_cpu, emb_back_k_on_cpu, emb_back_on_cpu,
    emb_fwd_k_on_cpu, emb_fwd_on_cpu, gelu_tr_on_cpu, gnorm_on_cpu, ln_back_on_cpu, ln_fwd_on_cpu,
    mm_train_on_cpu, opt_step_on_cpu, vadd_on_cpu, xent_k_on_cpu, xent_on_cpu,
};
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

/// The first `count` numbers of the JSON list `key` in `reteta.json`.
fn json_list(s: &str, key: &str) -> Vec<f64> {
    let at = s.find(&format!("\"{key}\"")).unwrap();
    let open = at + s[at..].find('[').unwrap();
    let close = open + s[open..].find(']').unwrap();
    s[open + 1..close]
        .split(',')
        .map(|x| x.trim().parse().unwrap())
        .collect()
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

struct BoardRun {
    losses: Vec<f32>,
    grad_step1: Vec<Vec<f32>>,
    after_step1: Vec<Vec<f32>>,
    after_last: Vec<Vec<f32>>,
}

/// `steps` patch steps (AdamW 513, clipping 1.0) on the simulated board, the same windows every step.
fn board_run(steps: u32) -> BoardRun {
    board_run_with(Recipe::AdamW513, steps)
}

fn board_run_with(recipe: Recipe, steps: u32) -> BoardRun {
    let w = windows();
    let plan = Plan::new_patches(A, B, N, K, &w, HEAP).unwrap();
    let mut cp = board();
    let params = initial();
    for (va, bytes) in plan.uploads_patches(&params, &w).unwrap() {
        cp.mem.write(va, &bytes);
    }
    let opt = AdamW::recipe_513(&params);
    let mut first = 0x7000u32;
    let mut run = BoardRun {
        losses: Vec::new(),
        grad_step1: Vec::new(),
        after_step1: Vec::new(),
        after_last: Vec::new(),
    };
    for s in 1..=steps {
        let list = plan.step(recipe, &opt, s).unwrap();
        submit(&mut cp, &mut first, &list);
        let rows = cp.mem.read_f32s(plan.loss_rows, B * N).unwrap();
        run.losses.push(ts::Outcome::mean_loss(&rows));
        let weights = plan
            .unflat(&cp.mem.read_f32s(plan.w, plan.n_params).unwrap())
            .unwrap();
        if s == 1 {
            run.grad_step1 = plan
                .unflat(&cp.mem.read_f32s(plan.g, plan.n_params).unwrap())
                .unwrap();
            run.after_step1 = weights.clone();
        }
        run.after_last = weights;
    }
    run
}

/// The processor oracle: the same steps with `loss_and_grad_patches`, clipping 1.0, AdamW 513.
fn oracle(steps: u32) -> BoardRun {
    let w = windows();
    let p = PatchBatch::new(&w, B, K).unwrap();
    let mut params = initial();
    let mut adam = AdamW::recipe_513(&params);
    let mut run = BoardRun {
        losses: Vec::new(),
        grad_step1: Vec::new(),
        after_step1: Vec::new(),
        after_last: Vec::new(),
    };
    for s in 1..=steps {
        let (loss, mut g) = train::loss_and_grad_patches(&A, &params, &p).unwrap();
        run.losses.push(loss);
        if s == 1 {
            run.grad_step1 = g.clone();
        }
        train::clip_grad_norm(&mut g, 1.0);
        adam.step(&mut params, &g).unwrap();
        if s == 1 {
            run.after_step1 = params.clone();
        }
    }
    run.after_last = params;
    run
}

/// The largest absolute difference and where it is.
fn worst(ours: &[Vec<f32>], theirs: &[Vec<f32>]) -> (f64, String) {
    let names = A.tensors();
    let mut out = (0.0f64, String::new());
    for ((a, b), t) in ours.iter().zip(theirs).zip(&names) {
        assert_eq!(a.len(), b.len(), "{}", t.name);
        for (x, y) in a.iter().zip(b) {
            let d = (*x as f64 - *y as f64).abs();
            assert!(d.is_finite(), "{}: {x} {y}", t.name);
            if d > out.0 {
                out = (d, t.name.to_string());
            }
        }
    }
    out
}

fn rel(a: f32, b: f64) -> f64 {
    (a as f64 - b).abs() / b.abs()
}

#[test]
fn t424a_same_launches_as_the_token_plan() {
    // S1: the patch plan's step = the token plan's step with T = n, three launches on other programs.
    let w = windows();
    let plan = Plan::new_patches(A, B, N, K, &w, HEAP).unwrap();
    assert_eq!(plan.patch_k(), K);
    assert_eq!(plan.patch_programs(), &PROGRAMS_PATCH_EXTRA);
    let firsts: Vec<u32> = (0..B * N)
        .map(|r| w[((r / N) * (N + 1) + r % N) * K])
        .collect();
    let tok = Plan::new(A, B, N, &firsts, HEAP).unwrap();
    assert_eq!(tok.patch_k(), 0);
    assert!(tok.patch_programs().is_empty());
    let opt = AdamW::recipe_513(&initial());
    let lp = plan.step(Recipe::AdamW513, &opt, 1).unwrap();
    let lt = tok.step(Recipe::AdamW513, &opt, 1).unwrap();
    assert_eq!(lp.len(), lt.len());
    assert_eq!(lp.len(), plan.launches_per_step(Recipe::AdamW513));
    let mut changed = Vec::new();
    for (a, b) in lp.iter().zip(&lt) {
        assert_eq!(a.tag, b.tag);
        if a.prog != b.prog {
            changed.push((b.prog, a.prog, a.tag));
        }
    }
    assert_eq!(
        changed,
        vec![
            (Prog::EmbFwd, Prog::EmbFwdK, "inainte:incorporari"),
            (Prog::Xent, Prog::XentK, "eroarea"),
            (Prog::EmbBack, Prog::EmbBackK, "inapoi:simboluri"),
        ]
    );
    // The arena: the token plan's, plus the windows and the patch token lists after it.
    assert_eq!(plan.w, tok.w);
    assert_eq!(plan.logits, tok.logits);
    assert!(plan.tok >= tok.end && plan.end > tok.end);
    assert!(plan.end - tok.end < 64 * 1024);
    // The refusals: the token uploads and the options that rebuild the arena around a token batch.
    assert!(plan.uploads(&initial(), &firsts, &firsts).is_err());
    assert!(plan.clone().resident().is_err());
    assert!(plan.clone().with_recompute().is_err());
    assert!(plan.rebatch(&firsts).is_err());
    assert!(tok.uploads_patches(&initial(), &w).is_err());
    let mut other = w.clone();
    other.swap(0, 5);
    assert!(plan.uploads_patches(&initial(), &other).is_err());
    // Bad shapes.
    assert!(Plan::new_patches(A, B, N, 5, &w, HEAP).is_err());
    assert!(Plan::new_patches(A, B, N, 0, &w, HEAP).is_err());
    assert!(Plan::new_patches(A, B, N + 1, K, &w, HEAP).is_err());
    let long: Vec<u32> = (0..34 * 4).map(|i| i % 256).collect(); // n = 33 > context 32
    assert!(Plan::new_patches(A, 1, 33, K, &long, HEAP).is_err());
    let mut bad = w.clone();
    bad[71] = 256;
    assert!(Plan::new_patches(A, B, N, K, &bad, HEAP).is_err());
}

#[test]
fn t424b_one_step_against_the_oracle() {
    // S2: the loss, the gradient and the weights after one step.
    let b = board_run(1);
    let o = oracle(1);
    let (g, gw) = worst(&b.grad_step1, &o.grad_step1);
    let (w1, ww) = worst(&b.after_step1, &o.after_step1);
    let lr = rel(b.losses[0], o.losses[0] as f64);
    println!(
        "kt t424b pierdere placa={} procesor={} rel={lr:.2e} grad_abs={g:.2e} ({gw}) w1_abs={w1:.2e} ({ww})",
        b.losses[0], o.losses[0]
    );
    assert!(lr <= 1e-5, "S2 pierderea: {lr:e}");
    assert!(
        g <= train::TOL_GRAD_ABS as f64,
        "S2 gradientul: {g:e} ({gw})"
    );
    // S2 said 1e-6 for the weights "as the token step" — that is the token step's SGD bound; its AdamW bound is
    // TOL_ADAMW_W_ABS (1e-4): AdamW's first step moves every weight by ~lr·sign(g), so where |g| is near eps a
    // gradient difference of ~1e-7 moves the weight by a visible part of lr (here 1.7e-6 = 3 % of lr 5e-5).
    assert!(
        w1 <= train::TOL_ADAMW_W_ABS as f64,
        "S2 greutatile: {w1:e} ({ww})"
    );
    // The same step with `sgd` (lr 0.01, no clipping), where 1e-6 is the token step's bound.
    let b = board_run_with(Recipe::Sgd, 1);
    let w = windows();
    let p = PatchBatch::new(&w, B, K).unwrap();
    let mut params = initial();
    let (_, grads) = train::loss_and_grad_patches(&A, &params, &p).unwrap();
    train::sgd_step(&mut params, &grads, 0.01).unwrap();
    let (ws, wsw) = worst(&b.after_step1, &params);
    println!("kt t424b sgd w1_abs={ws:.2e} ({wsw})");
    assert!(
        ws <= train::TOL_SGD_W_ABS as f64,
        "S2 sgd greutatile: {ws:e} ({wsw})"
    );
}

#[test]
fn t424c_five_steps_against_the_oracle_and_pytorch() {
    // S3 / S4: five patch steps on the same windows, against the processor and against PyTorch (Kronos's code).
    let b = board_run(5);
    let o = oracle(5);
    let reteta = std::fs::read_to_string(date("pas_bucati_mic/reteta.json")).unwrap();
    let torch = json_list(&reteta, "pierderi");
    let (mut lo, mut lt) = (0.0f64, 0.0f64);
    for k in 0..5 {
        lo = lo.max(rel(b.losses[k], o.losses[k] as f64));
        lt = lt.max(rel(b.losses[k], torch[k]));
    }
    let (wo, wow) = worst(&b.after_last, &o.after_last);
    let (wt, wtw) = worst(&b.after_last, &tensors(&date("pas_bucati_mic/dupa_pas5")));
    let (gt, gtw) = worst(&b.grad_step1, &tensors(&date("pas_bucati_mic/grad_pas1")));
    println!(
        "kt t424c pierderi={:?} fata_de_procesor_rel={lo:.2e} fata_de_pytorch_rel={lt:.2e} w5_procesor_abs={wo:.2e} ({wow}) w5_pytorch_abs={wt:.2e} ({wtw}) grad1_pytorch_abs={gt:.2e} ({gtw})",
        b.losses
    );
    assert!(lo <= 1e-5, "S3 pierderi: {lo:e}");
    assert!(wo <= 1e-4, "S3 greutati: {wo:e} ({wow})");
    assert!(lt <= 1e-5, "S4 pierderi: {lt:e}");
    assert!(wt <= 1e-4, "S4 greutati: {wt:e} ({wtw})");
    assert!(gt <= 1e-5, "S4 gradientul pasului 1: {gt:e} ({gtw})");
    // The losses go down (the step learns).
    assert!(b.losses.windows(2).all(|p| p[1] < p[0]), "{:?}", b.losses);
}

#[test]
fn t424d_513_arena_calc() {
    // S6 (CALCUL): #513 (context 512, E 1024, 16 layers… as `train::M513`), batch 6, n = 128, K = 4, against the token
    // step with T = 512 — only the plans' addresses, nothing launched.
    let a = train::M513;
    let (batch, n, k) = (6usize, 128usize, 4usize);
    let w: Vec<u32> = (0..batch * (n + 1) * k)
        .map(|i| (i * 7919 % a.vocab) as u32)
        .collect();
    let patch = Plan::new_patches(a, batch, n, k, &w, HEAP).unwrap();
    let toks: Vec<u32> = (0..batch * a.ctx)
        .map(|i| (i * 7919 % a.vocab) as u32)
        .collect();
    let tok = Plan::new(a, batch, a.ctx, &toks, HEAP).unwrap();
    let (pb, tb) = (patch.end - patch.base, tok.end - tok.base);
    let windows_bytes = 4 * w.len();
    let params = 4 * 4 * patch.n_params as u64; // w, g, m, v
    println!(
        "kt t424d arena_bucati={:.1} MiB arena_simboluri_T512={:.1} MiB parametri_w_g_m_v={:.1} MiB activari_bucati={:.1} MiB activari_simboluri={:.1} MiB ferestre={windows_bytes} B",
        pb as f64 / 1048576.0,
        tb as f64 / 1048576.0,
        params as f64 / 1048576.0,
        (pb - params) as f64 / 1048576.0,
        (tb - params) as f64 / 1048576.0
    );
    assert_eq!(windows_bytes, 6 * 129 * 4 * 4);
    assert!(pb < tb);
    // The activations (all but the four parameter areas) shrink at least 4× (P by 16×).
    assert!((pb - params) * 4 <= tb - params);
}
