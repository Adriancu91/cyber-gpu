//! C-183 G2 step (b) — T421, SIMULARE: the input of the patch phase on the board, `tools/nak/emb_fwd_k.comp`
//! (`x = (Σ_j emb[tok_j]) · 1/K + pos[i]`, the K ids read straight from the windows), compiled by Mesa NAK to
//! `tools/nak/out/emb_fwd_k.sm86.sass` and launched through our pushbuffer + QMD in the command processor model. The
//! "program" runs on the CPU (`emb_fwd_k_on_cpu`, the order of the code NAK made; `gpu_compute::layer::emb_fwd_k_gpu`
//! is the same arithmetic), and is judged against the patch step's oracle (`gpu_compute::train::embed_patch_rows`,
//! checked against PyTorch running Kronos's code in T420). Predictions E1–E6: `docs/C-183_G2_FAZA_PE_BUCATI.md` §5.1,
//! written before the program. Nothing here runs on the RTX 3070 Ti.

use std::path::{Path, PathBuf};

use gpu_compute::layer::{emb_fwd_gpu, emb_fwd_k_gpu};
use gpu_compute::math::{add_f32_ftz, fma_f32_ftz, ftz};
use gpu_compute::train::{self, MIC, PatchBatch};
use gpu_sim::cmdproc::{CommandProcessor, emb_fwd_k_on_cpu};
use nvidia_ga104::emb_fwd_k::{self as ek, EMB_FWD_K};
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::qmd::ComputeQmd;
use nvidia_rm570::regs::clc7c0 as c;

const PROG: u64 = 0x10_0000;
const CBUF: u64 = 0x20_0000;
const SEM: u64 = 0x30_0000;
const QMD: u64 = 0x31_0000;
const PUSH: u64 = 0x38_0000;
const TOK: u64 = 0x100_0000;
const EMB: u64 = 0x200_0000;
const POS: u64 = 0x400_0000;
const X: u64 = 0x500_0000;
const SENTINEL: f32 = -12345.0;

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

/// The two tables of the small golden step (start weights).
fn tables() -> (Vec<f32>, Vec<f32>) {
    let d = date("pas_de_aur_mic/initiale");
    (
        read_f32(&d.join("emb_token.weight.f32")),
        read_f32(&d.join("emb_pozitie.weight.f32")),
    )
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

fn launch(cp: &mut CommandProcessor, a: &ek::Args, sem: u32) {
    let mut cb = vec![0u8; 0x100];
    cb[..ek::CBUF_BYTES].copy_from_slice(&a.cbuf().unwrap());
    let cbuf = CBUF + 0x1000 * sem as u64;
    cp.mem.write(cbuf, &cb);
    let q = ComputeQmd {
        program_va: PROG,
        registers: ek::REGISTERS,
        cbuf0_va: cbuf,
        cbuf0_size: 0x100,
        grid: a.grid(),
        block: ek::BLOCK,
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

/// One launch on the simulated board; returns x [B·n, C] and checks nothing past it was written.
fn run(emb: &[f32], pos: &[f32], windows: &[u32], batch: usize, k: usize, c: usize) -> Vec<f32> {
    let mut cp = CommandProcessor::new();
    cp.register_program(EMB_FWD_K, emb_fwd_k_on_cpu);
    cp.mem.write(PROG, EMB_FWD_K);
    cp.mem.write_u32(SEM, 0);
    for (i, &id) in windows.iter().enumerate() {
        cp.mem.write_u32(TOK + 4 * i as u64, id);
    }
    cp.mem.write_f32s(EMB, emb);
    cp.mem.write_f32s(POS, pos);
    let n = windows.len() / (batch * k) - 1;
    let len = batch * n * c;
    cp.mem.write_f32s(X, &vec![SENTINEL; len + 64]);
    let a = ek::Args {
        tok: TOK,
        emb: EMB,
        pos: POS,
        x: X,
        batch: batch as u32,
        c: c as u32,
        n: n as u32,
        k: k as u32,
    };
    launch(&mut cp, &a, 1);
    let x = cp.mem.read_f32s(X, len + 64).unwrap();
    assert!(x[len..].iter().all(|&v| v == SENTINEL), "wrote after x");
    x[..len].to_vec()
}

#[test]
fn t421a_binary_is_the_recorded_build() {
    let hex: String = nvidia_ga104::sha256::digest(EMB_FWD_K)
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect();
    assert_eq!(hex, ek::EMB_FWD_K_SHA256);
    assert_eq!(EMB_FWD_K.len() % 16, 0);
    let txt = include_str!("../../../tools/nak/out/emb_fwd_k.sm86.txt");
    // E1: registers, no local / shared memory, the arithmetic the CPU model assumes.
    assert!(txt.contains(&format!("Num GPRs: {}", ek::REGISTERS)));
    const { assert!(ek::REGISTERS <= 24) };
    for bad in ["mufu", "bar.", "shfl", "atom", "ldl", "stl", "lds", "sts"] {
        assert!(!txt.contains(bad), "E1: {bad}");
    }
    assert!(txt.contains("fadd.ftz"), "the chain");
    assert!(
        txt.contains("ffma.ftz") || (txt.contains("fmul.ftz")),
        "the scale and the position"
    );
    for off in ["0x48", "0x4c", "0x50", "0x54"] {
        assert!(txt.contains(&format!("c[0x0][{off}]")), "cbuf {off}");
    }
}

#[test]
fn t421b_cpu_model_k1_and_power_of_two() {
    // E2: K = 1 is emb_fwd bit for bit (windows = the inputs + one last token per text).
    let (emb, pos) = tables();
    let mut r = rng(0x421b);
    let (batch, t) = (2usize, 32usize);
    let windows: Vec<u32> = (0..batch * (t + 1)).map(|_| (r() % 256) as u32).collect();
    let inputs: Vec<u32> = (0..batch)
        .flat_map(|b| windows[b * (t + 1)..b * (t + 1) + t].to_vec())
        .collect();
    let a = emb_fwd_k_gpu(&emb, &pos, &windows, batch, 1, 1.0, 64).unwrap();
    let b = emb_fwd_gpu(&emb, &pos, &inputs, t, 64).unwrap();
    assert_eq!(bits(&a), bits(&b));
    // E2: for K = 4, ffma(a, 1/4, p) = fadd(fmul(a, 1/4), p) whenever a/4 is a normal number (exponent ≥ 3 here;
    // below that the FTZ of the product makes them differ, a corner no table of the model reaches).
    let mut checked = 0u32;
    let normal = |r: &mut dyn FnMut() -> u64| {
        let e = 3 + (r() % 125) as u32; // biased exponent 3 ..= 127: |v| in [2^-124, 2)
        f32::from_bits(((r() as u32) & 0x807f_ffff) | (e << 23))
    };
    for _ in 0..200_000 {
        let s = normal(&mut r);
        let p = normal(&mut r);
        let fused = fma_f32_ftz(s, 0.25, p);
        let split = add_f32_ftz(ftz(ftz(s) * 0.25), p);
        assert_eq!(fused.to_bits(), split.to_bits(), "{s:e} {p:e}");
        checked += 1;
    }
    assert_eq!(checked, 200_000);
}

#[test]
fn t421c_board_is_the_model_and_near_the_oracle() {
    // E3 / E4 on the windows of the PyTorch patch step (T420) and the start tables.
    let (emb, pos) = tables();
    let windows = read_i32(&date("pas_bucati_mic/ferestre.i32"));
    let got = run(&emb, &pos, &windows, 2, 4, 64);
    let model = emb_fwd_k_gpu(&emb, &pos, &windows, 2, 4, 0.25, 64).unwrap();
    assert_eq!(bits(&got), bits(&model), "E3: placa simulata = modelul");
    let p = PatchBatch::new(&windows, 2, 4).unwrap();
    let want = train::embed_patch_rows(&emb, &pos, &p, MIC.n_emb).unwrap();
    let worst = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let same = got.iter().zip(&want).filter(|(a, b)| a == b).count();
    println!(
        "kt t421c abatere_max={worst:.2e} identice={same}/{}",
        want.len()
    );
    assert!(worst <= 1e-6, "E4: {worst:e}");

    // A shape that is not MIC: C = 96 (the second block half empty), B = 3, n = 5, K = 4, vocab 300, a repeated id.
    let mut r = rng(0x421c);
    let (vocab, c, batch, n, k) = (300usize, 96usize, 3usize, 5usize, 4usize);
    let val = |r: &mut dyn FnMut() -> u64| ((r() >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0;
    let emb: Vec<f32> = (0..vocab * c).map(|_| val(&mut r)).collect();
    let pos: Vec<f32> = (0..(n + 2) * c).map(|_| val(&mut r)).collect();
    let mut windows: Vec<u32> = (0..batch * (n + 1) * k)
        .map(|_| (r() % vocab as u64) as u32)
        .collect();
    windows[1] = windows[0];
    let got = run(&emb, &pos, &windows, batch, k, c);
    let model = emb_fwd_k_gpu(&emb, &pos, &windows, batch, k, 0.25, c).unwrap();
    assert_eq!(bits(&got), bits(&model), "E3: C = 96");
    let p = PatchBatch::new(&windows, batch, k).unwrap();
    let want = train::embed_patch_rows(&emb, &pos, &p, c).unwrap();
    let worst = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("kt t421c c96 abatere_max={worst:.2e}");
    assert!(worst <= 1e-6, "E4 C = 96: {worst:e}");
}

#[test]
fn t421d_model_refuses_what_the_driver_must_refuse() {
    let (emb, pos) = tables();
    let w: Vec<u32> = (0..2 * 36).map(|i| i % 256).collect();
    assert!(emb_fwd_k_gpu(&emb, &pos, &w, 2, 5, 0.2, 64).is_none());
    assert!(emb_fwd_k_gpu(&emb, &pos, &w[..8], 2, 4, 0.25, 64).is_none());
    let mut bad = w.clone();
    bad[3] = 256;
    assert!(emb_fwd_k_gpu(&emb, &pos, &bad, 2, 4, 0.25, 64).is_none());
    let long: Vec<u32> = (0..34 * 4).map(|i| i % 256).collect(); // n = 33 > 32 positions in the table
    assert!(emb_fwd_k_gpu(&emb, &pos, &long, 1, 4, 0.25, 64).is_none());
}
