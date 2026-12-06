//! C-183 G2 step (c) — T425, SIMULARE: **the resident patch arena** ([`Plan::new_patches_resident`]): one arena for
//! the whole run, weights, gradient, m and v kept on the (simulated) board, between steps only the windows and the patch
//! token lists ([`Plan::batch_uploads_patches`] for [`Plan::rebatch_patches`]). Judged against the path "a new plan
//! every step" (bit for bit) and against the processor oracle. Predictions R1–R5: `docs/C-183_G2_FAZA_PE_BUCATI.md`
//! §5.7, written before the code. Nothing here runs on the RTX 3070 Ti.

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

/// The resident arena: uploaded once, then only the batch uploads.
fn resident_run(bs: &[Vec<u32>]) -> Vec<State> {
    let plan0 = Plan::new_patches_resident(A, B, N, K, &bs[0], HEAP).unwrap();
    let mut cp = board();
    let params = initial();
    for (va, bytes) in plan0.uploads_patches(&params, &bs[0]).unwrap() {
        cp.mem.write(va, &bytes);
    }
    let opt = AdamW::recipe_513(&params);
    let mut first = 0x7000u32;
    let mut out = Vec::new();
    for (s, w) in bs.iter().enumerate() {
        let plan = plan0.rebatch_patches(w).unwrap();
        if s > 0 {
            for (va, bytes) in plan.batch_uploads_patches(w).unwrap() {
                cp.mem.write(va, &bytes);
            }
        }
        let list = plan.step(Recipe::AdamW513, &opt, s as u32 + 1).unwrap();
        submit(&mut cp, &mut first, &list);
        out.push(state(&cp, &plan));
    }
    out
}

/// The path "a new plan every step": `new_patches` on the step's windows, everything uploaded, w, m, v carried by hand.
fn replanned_run(bs: &[Vec<u32>]) -> Vec<State> {
    let mut cp = board();
    let mut params = initial();
    let opt = AdamW::recipe_513(&params);
    let mut first = 0x7000u32;
    let mut out: Vec<State> = Vec::new();
    for (s, w) in bs.iter().enumerate() {
        let plan = Plan::new_patches(A, B, N, K, w, HEAP).unwrap();
        for (va, bytes) in plan.uploads_patches(&params, w).unwrap() {
            cp.mem.write(va, &bytes);
        }
        if let Some((_, _, m, v)) = out.last() {
            let b = |x: &[u32]| x.iter().flat_map(|y| y.to_le_bytes()).collect::<Vec<u8>>();
            cp.mem.write(plan.m, &b(m));
            cp.mem.write(plan.v, &b(v));
        }
        let list = plan.step(Recipe::AdamW513, &opt, s as u32 + 1).unwrap();
        submit(&mut cp, &mut first, &list);
        let st = state(&cp, &plan);
        params = plan
            .unflat(&st.1.iter().map(|&x| f32::from_bits(x)).collect::<Vec<_>>())
            .unwrap();
        out.push(st);
    }
    out
}

#[test]
fn t425a_same_launches_same_addresses_and_refusals() {
    let bs = batches();
    // R1: the resident plan launches what `new_patches` launches on the same windows (programs, tags, grids).
    let r = Plan::new_patches_resident(A, B, N, K, &bs[0], HEAP).unwrap();
    let p = Plan::new_patches(A, B, N, K, &bs[0], HEAP).unwrap();
    assert!(r.is_resident() && !p.is_resident());
    assert_eq!(r.patch_k(), K);
    let opt = AdamW::recipe_513(&initial());
    let lr = r.step(Recipe::AdamW513, &opt, 1).unwrap();
    let lp = p.step(Recipe::AdamW513, &opt, 1).unwrap();
    assert_eq!(lr.len(), lp.len());
    for (a, b) in lr.iter().zip(&lp) {
        assert_eq!(
            (a.prog, a.tag, a.grid, a.layer),
            (b.prog, b.tag, b.grid, b.layer)
        );
    }
    // R1: another batch keeps every address; only `emb_back_k`'s segment count (cbuf and grid) changes.
    let mut counts = Vec::new();
    for w in &bs {
        let q = r.rebatch_patches(w).unwrap();
        assert_eq!(
            (q.w, q.g, q.m, q.v, q.tok, q.end),
            (r.w, r.g, r.m, r.v, r.tok, r.end)
        );
        assert_eq!(
            (q.seg_tok.off, q.seg_tok.dst, q.seg_tok.rows),
            (r.seg_tok.off, r.seg_tok.dst, r.seg_tok.rows)
        );
        let lq = q.step(Recipe::AdamW513, &opt, 1).unwrap();
        assert_eq!(lq.len(), lr.len());
        for (a, b) in lq.iter().zip(&lr) {
            assert_eq!(a.prog, b.prog);
            if a.tag == "inapoi:simboluri" {
                assert_eq!(a.prog, Prog::EmbBackK);
            } else {
                assert_eq!((a.cbuf, a.grid), (b.cbuf, b.grid), "{}", a.tag);
            }
        }
        counts.push(q.seg_tok.count);
    }
    println!("kt t425a segmente_pe_lot={counts:?} loc={}", B * N * K);
    assert_eq!(counts[3], B * N * K, "lotul 3: loc plin");
    assert_eq!(counts[5], 3, "lotul 5: trei simboluri");
    // R4: refusals.
    let firsts: Vec<u32> = (0..B * N).map(|i| i as u32).collect();
    assert!(p.rebatch_patches(&bs[1]).is_err(), "plan nerezident");
    assert!(p.batch_uploads_patches(&bs[0]).is_err(), "plan nerezident");
    let tok = Plan::new(A, B, N, &firsts, HEAP)
        .unwrap()
        .resident()
        .unwrap();
    assert!(tok.rebatch_patches(&bs[0]).is_err(), "plan pe simboluri");
    assert!(
        tok.batch_uploads_patches(&bs[0]).is_err(),
        "plan pe simboluri"
    );
    assert!(r.rebatch_patches(&bs[0][1..]).is_err(), "forma");
    let mut bad = bs[1].clone();
    bad[7] = A.vocab as u32;
    assert!(r.rebatch_patches(&bad).is_err(), "simbol >= V");
    assert!(
        r.batch_uploads_patches(&bs[1]).is_err(),
        "alte ferestre decat ale planului"
    );
    assert!(
        r.rebatch_patches(&bs[1])
            .unwrap()
            .batch_uploads_patches(&bs[1])
            .is_ok()
    );
    assert!(r.clone().with_batch_slots().is_err());
    assert!(r.clone().resident().is_err());
    assert!(r.rebatch(&firsts).is_err());
    assert!(r.batch_uploads(&firsts, &firsts).is_err());
}

#[test]
fn t425b_six_batches_on_one_arena() {
    let bs = batches();
    // R2: the resident arena = a new plan every step, bit for bit.
    let res = resident_run(&bs);
    let rep = replanned_run(&bs);
    for (s, (a, b)) in res.iter().zip(&rep).enumerate() {
        assert_eq!(a.0, b.0, "pasul {}: pierderile", s + 1);
        assert_eq!(a.1, b.1, "pasul {}: greutatile", s + 1);
        assert_eq!(a.2, b.2, "pasul {}: m", s + 1);
        assert_eq!(a.3, b.3, "pasul {}: v", s + 1);
    }
    // R3: against the processor oracle on the same six batches.
    let mut params = initial();
    let mut adam = AdamW::recipe_513(&params);
    let mut worst_loss = 0.0f64;
    let mut losses = Vec::new();
    for (s, w) in bs.iter().enumerate() {
        let pb = PatchBatch::new(w, B, K).unwrap();
        let (loss, mut g) = train::loss_and_grad_patches(&A, &params, &pb).unwrap();
        train::clip_grad_norm(&mut g, 1.0);
        adam.step(&mut params, &g).unwrap();
        let rows: Vec<f32> = res[s].0.iter().map(|&x| f32::from_bits(x)).collect();
        let board = ts::Outcome::mean_loss(&rows);
        losses.push(board);
        worst_loss = worst_loss.max((board as f64 - loss as f64).abs() / (loss as f64).abs());
    }
    let w6: Vec<f32> = res[5].1.iter().map(|&x| f32::from_bits(x)).collect();
    let flat: Vec<f32> = params.iter().flatten().copied().collect();
    let ww = w6
        .iter()
        .zip(&flat)
        .map(|(a, b)| (*a as f64 - *b as f64).abs())
        .fold(0.0f64, f64::max);
    println!(
        "kt t425b pierderi={losses:?} fata_de_procesor_rel={worst_loss:.2e} w6_abs={ww:.2e} rezident=plan_nou bit cu bit (6 pasi)"
    );
    assert!(worst_loss <= 1e-5, "R3 pierderi: {worst_loss:e}");
    assert!(ww <= train::TOL_ADAMW_W_ABS as f64, "R3 greutati: {ww:e}");
}

#[test]
fn t425c_513_traffic_calc() {
    // R5 (CALCUL): #513, batch 6, n = 128, K = 4 — only addresses and byte counts, nothing launched.
    let a = train::M513;
    let (batch, n, k) = (6usize, 128usize, 4usize);
    let w: Vec<u32> = (0..batch * (n + 1) * k)
        .map(|i| (i * 7919 % a.vocab) as u32)
        .collect();
    let r = Plan::new_patches_resident(a, batch, n, k, &w, HEAP).unwrap();
    let p = Plan::new_patches(a, batch, n, k, &w, HEAP).unwrap();
    let t = r.traffic();
    let cap = (batch * n * k).min(a.vocab) as u64;
    println!(
        "kt t425c urcare_pe_pas={} B citire_pe_pas={} B arena_rezidenta={:.1} MiB arena_bucati={:.1} MiB diferenta={} B",
        t.step_up,
        t.step_down,
        (r.end - r.base) as f64 / 1048576.0,
        (p.end - p.base) as f64 / 1048576.0,
        (r.end - r.base) as i64 - (p.end - p.base) as i64
    );
    assert_eq!(
        t.step_up,
        4 * (batch * (n + 1) * k) as u64 + 4 * (2 * cap + 1 + (batch * n * k) as u64)
    );
    assert!(t.step_up < 50_000);
    assert_eq!(t.step_down, 4 * (batch * n) as u64 + 4);
    assert_eq!(r.step_reads()[0].1, 4 * (batch * n) as u64);
    assert!(r.end >= p.end && r.end - p.end < 64 * 1024);
}
