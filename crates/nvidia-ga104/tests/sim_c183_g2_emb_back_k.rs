//! C-183 G2 step (b) — T423, SIMULARE: the token-embedding gradient of the patch phase on the board,
//! `tools/nak/emb_back.comp` compiled with `-DSCALE` (`emb_back_k`: the segment's sum times 1/K, the lists holding a
//! row once per occurrence of the token in its input patch), compiled by Mesa NAK to
//! `tools/nak/out/emb_back_k.sm86.sass` and launched through our pushbuffer + QMD in the command processor model. The
//! "program" runs on the CPU (`emb_back_k_on_cpu`, the order of the code NAK made; `gpu_compute::layer::emb_back_k_gpu`
//! is the same arithmetic), and is judged against the patch step's oracle (`gpu_compute::train::embed_patch_back_rows`,
//! checked against PyTorch running Kronos's code in T420). Predictions K1–K5: `docs/C-183_G2_FAZA_PE_BUCATI.md` §5.5,
//! written before the program. Nothing here runs on the RTX 3070 Ti.

use std::path::{Path, PathBuf};

use gpu_compute::layer::{EmbSegments, emb_back_gpu, emb_back_k_gpu};
use gpu_compute::train::{self, MIC, PatchBatch};
use gpu_sim::cmdproc::{CommandProcessor, emb_back_k_on_cpu, emb_back_on_cpu};
use nvidia_ga104::emb_back::{self as eb, EMB_BACK};
use nvidia_ga104::emb_back_k::{self as ebk, EMB_BACK_K};
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::qmd::ComputeQmd;
use nvidia_rm570::regs::clc7c0 as c;

const PROG_K: u64 = 0x10_0000;
const PROG_B: u64 = 0x18_0000;
const CBUF: u64 = 0x20_0000;
const SEM: u64 = 0x30_0000;
const QMD: u64 = 0x31_0000;
const PUSH: u64 = 0x38_0000;
const OFF: u64 = 0x100_0000;
const DST: u64 = 0x110_0000;
const ROWS: u64 = 0x120_0000;
const DX: u64 = 0x200_0000;
const G: u64 = 0x400_0000;
const OFF_P: u64 = 0x600_0000;
const DST_P: u64 = 0x610_0000;
const ROWS_P: u64 = 0x620_0000;
const GP: u64 = 0x700_0000;

fn date(sub: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../gpu-compute/tests/date")
        .join(sub)
}

fn read_i32(p: &Path) -> Vec<u32> {
    let b = std::fs::read(p).unwrap();
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::try_from(i32::from_le_bytes(*c)).unwrap())
        .collect()
}

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

fn rng(seed: u64) -> impl FnMut() -> u64 {
    let mut s = seed;
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    }
}

/// Values in [−scale, scale).
fn vals(r: &mut dyn FnMut() -> u64, n: usize, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|_| ((r() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale)
        .collect()
}

fn submit(cp: &mut CommandProcessor, prog: u64, regs: u32, cb: &[u8], grid: [u32; 3], sem: u32) {
    let mut cbuf_bytes = vec![0u8; 0x100];
    cbuf_bytes[..cb.len()].copy_from_slice(cb);
    let cbuf = CBUF + 0x1000 * sem as u64;
    cp.mem.write(cbuf, &cbuf_bytes);
    let q = ComputeQmd {
        program_va: prog,
        registers: regs,
        cbuf0_va: cbuf,
        cbuf0_size: 0x100,
        grid,
        block: ebk::BLOCK,
        release: Some((SEM, sem)),
    };
    let qmd = QMD + 0x1000 * sem as u64;
    cp.mem.write(qmd, &q.to_bytes().unwrap());
    let mut w = [0u32; 16];
    let mut p = PushBuf::new(&mut w);
    p.inc(1, c::NVC7C0_SET_OBJECT, &[c::AMPERE_COMPUTE_B])
        .unwrap();
    p.inc(1, c::NVC7C0_SEND_PCAS_A, &[(qmd >> 8) as u32])
        .unwrap();
    let action = c::NVC7C0_SEND_SIGNALING_PCAS2_B_PCAS_ACTION_INVALIDATE_COPY_SCHEDULE;
    p.inc(1, c::NVC7C0_SEND_SIGNALING_PCAS2_B, &[action])
        .unwrap();
    let n = p.len();
    let bytes: Vec<u8> = w[..n].iter().flat_map(|x| x.to_le_bytes()).collect();
    let push_at = PUSH + 0x1000 * sem as u64;
    cp.mem.write(push_at, &bytes);
    let e = push::gpfifo_entry(push_at, n as u32, false).unwrap();
    cp.run_gpfifo(&[(e.entry0, e.entry1)]).unwrap();
    assert_eq!(cp.mem.read_u32(SEM).unwrap(), sem);
}

fn put_u32(cp: &mut CommandProcessor, at: u64, v: &[u32]) {
    for (i, &x) in v.iter().enumerate() {
        cp.mem.write_u32(at + 4 * i as u64, x);
    }
}

/// The two backward launches of the patch step's embeddings on the simulated board: `emb_back` (write, positions,
/// T = n) and `emb_back_k` (add onto the head's dW, the patch token lists, scale 1/K). Returns (d_tok, d_pos).
fn run(
    dx: &[f32],
    head: &[f32],
    windows: &[u32],
    batch: usize,
    k: usize,
    c: usize,
    ctx: usize,
) -> (Vec<f32>, Vec<f32>) {
    let vocab = head.len() / c;
    let n = windows.len() / (batch * k) - 1;
    let st = EmbSegments::patch_tokens(windows, batch, k, vocab).unwrap();
    let sp = EmbSegments::positions(batch, n).unwrap();
    let mut cp = CommandProcessor::new();
    cp.register_program(EMB_BACK_K, emb_back_k_on_cpu);
    cp.register_program(EMB_BACK, emb_back_on_cpu);
    cp.mem.write(PROG_K, EMB_BACK_K);
    cp.mem.write(PROG_B, EMB_BACK);
    cp.mem.write_u32(SEM, 0);
    put_u32(&mut cp, OFF, &st.off);
    put_u32(&mut cp, DST, &st.dst);
    put_u32(&mut cp, ROWS, &st.rows);
    put_u32(&mut cp, OFF_P, &sp.off);
    put_u32(&mut cp, DST_P, &sp.dst);
    put_u32(&mut cp, ROWS_P, &sp.rows);
    cp.mem.write_f32s(DX, dx);
    cp.mem.write_f32s(G, head);
    cp.mem.write_f32s(GP, &vec![0.0f32; ctx * c]);
    let a = eb::Args {
        dx: DX,
        off: OFF_P,
        dst: DST_P,
        rows: ROWS_P,
        g: GP,
        segments: sp.len() as u32,
        c: c as u32,
        mode: eb::Mode::Write,
    };
    submit(
        &mut cp,
        PROG_B,
        eb::REGISTERS,
        &a.cbuf().unwrap(),
        a.grid(),
        1,
    );
    let a = ebk::Args {
        dx: DX,
        off: OFF,
        dst: DST,
        rows: ROWS,
        g: G,
        segments: st.len() as u32,
        c: c as u32,
        mode: ebk::Mode::Add,
        scale: 1.0 / k as f32,
    };
    submit(
        &mut cp,
        PROG_K,
        ebk::REGISTERS,
        &a.cbuf().unwrap(),
        a.grid(),
        2,
    );
    (
        cp.mem.read_f32s(G, vocab * c).unwrap(),
        cp.mem.read_f32s(GP, ctx * c).unwrap(),
    )
}

#[test]
fn t423a_binary_is_the_recorded_build() {
    let hex = |b: &[u8]| -> String {
        nvidia_ga104::sha256::digest(b)
            .iter()
            .map(|x| format!("{x:02x}"))
            .collect()
    };
    assert_eq!(hex(EMB_BACK_K), ebk::EMB_BACK_K_SHA256);
    // K1: the shared source left emb_back's bytes as they were.
    assert_eq!(hex(EMB_BACK), eb::EMB_BACK_SHA256);
    assert_eq!(EMB_BACK_K.len() % 16, 0);
    let txt = include_str!("../../../tools/nak/out/emb_back_k.sm86.txt");
    assert!(txt.contains(&format!("Num GPRs: {}", ebk::REGISTERS)));
    assert!(txt.contains("SLM size: 0"));
    const { assert!(ebk::REGISTERS <= 20) };
    for bad in [
        "mufu", "bar.", "shfl", "atom", "ldl", "stl", "lds", "sts", "ffma",
    ] {
        assert!(!txt.contains(bad), "K1: {bad}");
    }
    // The order the CPU model follows: the chain, one fmul by c[0x58], then fadd(g, a) in add mode.
    assert!(txt.contains("fadd.ftz"));
    assert!(txt.contains("fmul.ftz r0 c[0x0][0x58]"));
    assert!(txt.contains("fadd.ftz r1 r0"));
}

#[test]
fn t423b_cpu_model_scale_one_and_k1_lists() {
    // K2: scale 1 is emb_back bit for bit; the patch lists with K = 1 are the token lists of the inputs.
    let mut r = rng(0x423b);
    let (vocab, c, batch, n) = (256usize, 64usize, 2usize, 32usize);
    let windows: Vec<u32> = (0..batch * (n + 1))
        .map(|_| (r() % vocab as u64) as u32)
        .collect();
    let inputs: Vec<u32> = (0..batch)
        .flat_map(|b| windows[b * (n + 1)..b * (n + 1) + n].to_vec())
        .collect();
    let st = EmbSegments::patch_tokens(&windows, batch, 1, vocab).unwrap();
    assert_eq!(Some(&st), EmbSegments::tokens(&inputs, vocab).as_ref());
    let dx = vals(&mut r, batch * n * c, 1e-2);
    let head = vals(&mut r, vocab * c, 1e-2);
    for add in [false, true] {
        let (mut a, mut b) = (head.clone(), head.clone());
        emb_back_k_gpu(&dx, c, &st, &mut a, add, 1.0).unwrap();
        emb_back_gpu(&dx, c, &st, &mut b, add).unwrap();
        assert_eq!(bits(&a), bits(&b), "add = {add}");
    }
    // A patch of K copies: the row comes K times, its sum × 1/K is the row (powers of two, normal values).
    let w4: Vec<u32> = windows.iter().flat_map(|&s| [s; 4]).collect();
    let s4 = EmbSegments::patch_tokens(&w4, batch, 4, vocab).unwrap();
    assert_eq!(s4.dst, st.dst);
    assert_eq!(s4.rows.len(), 4 * st.rows.len());
    assert!(s4.check(batch * n, vocab));
}

#[test]
fn t423c_board_is_the_model_and_near_the_oracle() {
    // K3 / K4 on the windows of the PyTorch patch step (T420), MIC: B = 2, n = 8, K = 4.
    let mut r = rng(0x423c);
    let windows = read_i32(&date("pas_bucati_mic/ferestre.i32"));
    let (batch, k, c) = (2usize, 4usize, MIC.n_emb);
    let p = PatchBatch::new(&windows, batch, k).unwrap();
    let dx = vals(&mut r, p.rows() * c, 1e-3);
    let head = vals(&mut r, MIC.vocab * c, 1e-3);
    let (d_tok, d_pos) = run(&dx, &head, &windows, batch, k, c, MIC.ctx);
    // The model: the same two launches on the CPU.
    let st = EmbSegments::patch_tokens(&windows, batch, k, MIC.vocab).unwrap();
    let sp = EmbSegments::positions(batch, p.n).unwrap();
    let mut m_tok = head.clone();
    emb_back_k_gpu(&dx, c, &st, &mut m_tok, true, 0.25).unwrap();
    let mut m_pos = vec![0.0f32; MIC.ctx * c];
    emb_back_gpu(&dx, c, &sp, &mut m_pos, false).unwrap();
    assert_eq!(bits(&d_tok), bits(&m_tok), "K3: d emb_token");
    assert_eq!(bits(&d_pos), bits(&m_pos), "K3: d emb_pozitie");
    // Rows in no segment: the head's dW untouched.
    let used: std::collections::BTreeSet<u32> = st.dst.iter().copied().collect();
    for s in 0..MIC.vocab as u32 {
        if !used.contains(&s) {
            let o = s as usize * c;
            assert_eq!(bits(&d_tok[o..o + c]), bits(&head[o..o + c]), "rand {s}");
        }
    }
    // K4: against the oracle (f64 sums).
    let (o_tok, o_pos) =
        train::embed_patch_back_rows(&dx, &p, c, MIC.vocab, MIC.ctx, Some(&head)).unwrap();
    let worst = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };
    let (wt, wp) = (worst(&d_tok, &o_tok), worst(&d_pos, &o_pos));
    let same = d_tok.iter().zip(&o_tok).filter(|(a, b)| a == b).count();
    println!(
        "kt t423c segmente={} randuri={} tok_abatere_max={wt:.2e} pos_abatere_max={wp:.2e} identice={same}/{}",
        st.len(),
        st.rows.len(),
        o_tok.len()
    );
    assert!(wt <= 1e-6, "K4 tok: {wt:e}");
    assert!(wp <= 1e-6, "K4 pos: {wp:e}");

    // A shape that is not MIC: C = 96, B = 3, n = 5, K = 4, vocab 300, a token twice in one patch and a patch of one
    // token four times.
    let (vocab, c, batch, n, k, ctx) = (300usize, 96usize, 3usize, 5usize, 4usize, 8usize);
    let mut windows: Vec<u32> = (0..batch * (n + 1) * k)
        .map(|_| (r() % vocab as u64) as u32)
        .collect();
    windows[1] = windows[0];
    for j in 0..k {
        windows[(n + 1) * k + j] = 7;
    }
    let p = PatchBatch::new(&windows, batch, k).unwrap();
    let dx = vals(&mut r, p.rows() * c, 1e-2);
    let head = vals(&mut r, vocab * c, 1e-2);
    let (d_tok, d_pos) = run(&dx, &head, &windows, batch, k, c, ctx);
    let st = EmbSegments::patch_tokens(&windows, batch, k, vocab).unwrap();
    let mut m_tok = head.clone();
    emb_back_k_gpu(&dx, c, &st, &mut m_tok, true, 0.25).unwrap();
    assert_eq!(bits(&d_tok), bits(&m_tok), "K3: C = 96");
    let (o_tok, o_pos) = train::embed_patch_back_rows(&dx, &p, c, vocab, ctx, Some(&head)).unwrap();
    let (wt, wp) = (worst(&d_tok, &o_tok), worst(&d_pos, &o_pos));
    println!("kt t423c c96 tok_abatere_max={wt:.2e} pos_abatere_max={wp:.2e}");
    assert!(wt <= 1e-6 && wp <= 1e-6, "K4 C = 96: {wt:e} {wp:e}");
}

#[test]
fn t423d_refusals() {
    // K5: the lists refuse misshapen windows and ids past the vocabulary.
    let w: Vec<u32> = (0..2 * 36).map(|i| i % 256).collect();
    assert!(EmbSegments::patch_tokens(&w, 2, 4, 256).is_some());
    assert!(EmbSegments::patch_tokens(&w, 2, 5, 256).is_none());
    assert!(EmbSegments::patch_tokens(&w[..8], 2, 4, 256).is_none());
    assert!(EmbSegments::patch_tokens(&w, 0, 4, 256).is_none());
    assert!(EmbSegments::patch_tokens(&w, 2, 0, 256).is_none());
    assert!(EmbSegments::patch_tokens(&[], 1, 4, 256).is_none());
    let mut bad = w.clone();
    bad[71] = 256; // a target past the vocabulary is refused too
    assert!(EmbSegments::patch_tokens(&bad, 2, 4, 256).is_none());
    // The model refuses lists that break the driver's rules.
    let st = EmbSegments::patch_tokens(&w, 2, 4, 256).unwrap();
    let dx = vec![0.0f32; 2 * 8 * 64];
    let mut g = vec![0.0f32; 50 * 64]; // fewer rows than the ids in the lists (up to 71)
    assert!(emb_back_k_gpu(&dx, 64, &st, &mut g, true, 0.25).is_none());
}
