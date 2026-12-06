//! C-183 G2, the `--pas-q8` chain on patches, part 1 — T427, SIMULARE: `tools/nak/xent_k.comp` with `-DH16 -DO16`
//! (program `xent_ko16`: the patch phase's loss writing ONLY the binary16 copy of its gradient, as `xent_o16` does for
//! one target), compiled by Mesa NAK to `tools/nak/out/xent_ko16.sm86.sass` and launched through our pushbuffer + QMD
//! in the command processor model. The "program" runs on the CPU (`xent_ko16_on_cpu` → `xent_k_gpu256` + the f16
//! rounding), judged against `xent_k`'s model and the patch step's oracle (`softmax_xent_k`). Predictions H1–H6:
//! `docs/C-183_G2_FAZA_PE_BUCATI.md` §5.11, written before the program. Nothing here runs on the RTX 3070 Ti.

use std::path::{Path, PathBuf};

use gpu_compute::layer::{xent_gpu256, xent_k_gpu256};
use gpu_compute::mma::{f16_to_f32, f32_to_f16};
use gpu_compute::train::{self, MIC, PatchBatch};
use gpu_sim::cmdproc::{CommandProcessor, XENT_NEEDS, xent_ko16_on_cpu};
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::qmd::ComputeQmd;
use nvidia_ga104::xent_k as xk;
use nvidia_ga104::xent_ko16::{self as xko, XENT_KO16};
use nvidia_rm570::regs::clc7c0 as c;

const PROG: u64 = 0x10_0000;
const CBUF: u64 = 0x20_0000;
const SEM: u64 = 0x30_0000;
const QMD: u64 = 0x31_0000;
const PUSH: u64 = 0x38_0000;
const Z: u64 = 0x100_0000;
const WIN: u64 = 0x200_0000;
const D: u64 = 0x300_0000;
const LOSS: u64 = 0x400_0000;
const H: u64 = 0x500_0000;
const SENTINEL: f32 = -12345.0;
const SENT16: u16 = 0x7e01;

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

/// The board's outputs: (f16 copy, row losses, f32 dlogits as left).
type Out = (Vec<u16>, Vec<f32>, Vec<f32>);

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

fn args(windows: &[u32], batch: usize, k: usize, v: usize, dl16: u64) -> xko::Args {
    let n = windows.len() / (batch * k) - 1;
    xko::Args {
        xent: xk::Args {
            logits: Z,
            windows: WIN,
            dlogits: D,
            loss: LOSS,
            batch: batch as u32,
            n: n as u32,
            v: v as u32,
            k: k as u32,
            scale: 1.0 / (batch * n) as f32,
        },
        dl16,
    }
}

/// The board with `cb` as constants: (f16 copy, row losses, f32 dlogits as left). Checks nothing was written after the
/// copy / losses. `Err` when the launch is refused.
fn run_cb(z: &[f32], windows: &[u32], a: &xko::Args, cb: &[u8]) -> Result<Out, String> {
    let x = &a.xent;
    let (rows, v) = ((x.batch * x.n) as usize, x.v as usize);
    let mut cp = CommandProcessor::new();
    cp.register_program_with_needs(XENT_KO16, xent_ko16_on_cpu, XENT_NEEDS);
    cp.mem.write(PROG, XENT_KO16);
    let mut c256 = vec![0u8; 0x100];
    c256[..cb.len()].copy_from_slice(cb);
    cp.mem.write(CBUF, &c256);
    cp.mem.write_f32s(Z, z);
    for (i, &t) in windows.iter().enumerate() {
        cp.mem.write_u32(WIN + 4 * i as u64, t);
    }
    cp.mem.write_f32s(D, &vec![SENTINEL; rows * v + 16]);
    cp.mem.write_f32s(LOSS, &vec![SENTINEL; rows + 16]);
    let h0: Vec<u8> = std::iter::repeat_n(SENT16.to_le_bytes(), rows * v + 16)
        .flatten()
        .collect();
    cp.mem.write(H, &h0);
    cp.mem.write_u32(SEM, 0);
    let q = ComputeQmd {
        program_va: PROG,
        registers: xko::REGISTERS,
        cbuf0_va: CBUF,
        cbuf0_size: 0x100,
        grid: a.grid(),
        block: xko::BLOCK,
        release: Some((SEM, 1)),
    };
    cp.mem
        .write(QMD, &q.to_bytes_with_shared(&xko::SHARED).unwrap());
    let mut w = [0u32; 16];
    let mut p = PushBuf::new(&mut w);
    p.inc(1, c::NVC7C0_SET_OBJECT, &[c::AMPERE_COMPUTE_B])
        .unwrap();
    p.inc(1, c::NVC7C0_SEND_PCAS_A, &[(QMD >> 8) as u32])
        .unwrap();
    let action = c::NVC7C0_SEND_SIGNALING_PCAS2_B_PCAS_ACTION_INVALIDATE_COPY_SCHEDULE;
    p.inc(1, c::NVC7C0_SEND_SIGNALING_PCAS2_B, &[action])
        .unwrap();
    let len = p.len();
    let bytes: Vec<u8> = w[..len].iter().flat_map(|x| x.to_le_bytes()).collect();
    cp.mem.write(PUSH, &bytes);
    let e = push::gpfifo_entry(PUSH, len as u32, false).unwrap();
    cp.run_gpfifo(&[(e.entry0, e.entry1)])
        .map_err(|e| format!("{e:?}"))?;
    assert_eq!(cp.mem.read_u32(SEM).unwrap(), 1);
    let mut hb = vec![0u8; 2 * (rows * v + 16)];
    cp.mem.read(H, &mut hb).unwrap();
    let h: Vec<u16> = hb
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect();
    let l = cp.mem.read_f32s(LOSS, rows + 16).unwrap();
    let d = cp.mem.read_f32s(D, rows * v).unwrap();
    assert!(
        h[rows * v..].iter().all(|&x| x == SENT16),
        "wrote after the copy"
    );
    assert!(l[rows..].iter().all(|&x| x == SENTINEL), "wrote after loss");
    Ok((h[..rows * v].to_vec(), l[..rows].to_vec(), d))
}

fn run(
    z: &[f32],
    windows: &[u32],
    batch: usize,
    k: usize,
    v: usize,
) -> (Vec<u16>, Vec<f32>, Vec<f32>) {
    let a = args(windows, batch, k, v, H);
    run_cb(z, windows, &a, &a.cbuf().unwrap()).unwrap()
}

/// `xent_k`'s CPU model over all rows (targets from the windows): (d f32, losses).
fn model_k(z: &[f32], windows: &[u32], batch: usize, k: usize, v: usize) -> (Vec<f32>, Vec<f32>) {
    let n = windows.len() / (batch * k) - 1;
    let scale = 1.0 / (batch * n) as f32;
    let (mut d, mut l) = (Vec::new(), Vec::new());
    for b in 0..batch {
        for i in 0..n {
            let tb = (b * (n + 1) + i + 1) * k;
            let r = b * n + i;
            let (dr, lr) = xent_k_gpu256(
                &z[r * v..(r + 1) * v],
                &windows[tb..tb + k],
                1.0 / k as f32,
                scale,
            )
            .unwrap();
            d.extend(dr);
            l.push(lr);
        }
    }
    (d, l)
}

#[test]
fn t427a_binary_is_the_recorded_build() {
    let hex: String = nvidia_ga104::sha256::digest(XENT_KO16)
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect();
    assert_eq!(hex, xko::XENT_KO16_SHA256);
    assert_eq!(XENT_KO16.len() % 16, 0);
    // H1: xent_k's bytes unchanged by the #ifdef (the recorded sum, checked by T422a too).
    let hk: String = nvidia_ga104::sha256::digest(xk::XENT_K)
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect();
    assert_eq!(hk, xk::XENT_K_SHA256);
    let txt = include_str!("../../../tools/nak/out/xent_ko16.sm86.txt");
    assert!(txt.contains(&format!("Num GPRs: {}", xko::REGISTERS)));
    const { assert!(xko::REGISTERS <= 24) };
    assert!(txt.contains("SLM size: 0"));
    for m in [
        "mufu.exp2",
        "mufu.log2",
        "mufu.rcp",
        "bar.sync",
        "f2f.f16.f32",
    ] {
        assert!(txt.contains(m), "H1: {m}");
    }
    assert!(txt.contains("c[0x0][0x60]"), "H1: dl16 at 0x60");
    assert!(!txt.contains("c[0x0][0x38]"), "H1: dlogits f32 never read");
}

#[test]
fn t427b_model_is_xent_k_rounded_to_f16() {
    // H2 on single rows: the copy = f16(xent_k's d) bit for bit; with K = 1 = f16(xent's d) (xent_o16's copy).
    let mut s = 0x427bu64;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    for v in [1usize, 255, 256, 300, 1000] {
        let z: Vec<f32> = (0..v)
            .map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32) * 16.0 - 8.0)
            .collect();
        let tgt = (next() % v as u64) as u32;
        let (d1, _) = xent_gpu256(&z, tgt, 1.0 / 7.0);
        let (dk, _) = xent_k_gpu256(&z, &[tgt], 1.0, 1.0 / 7.0).unwrap();
        let h1: Vec<u16> = d1.iter().map(|&x| f32_to_f16(x)).collect();
        let hk: Vec<u16> = dk.iter().map(|&x| f32_to_f16(x)).collect();
        assert_eq!(h1, hk, "v = {v}");
    }
}

#[test]
fn t427c_board_is_the_model_and_near_the_oracle() {
    // H2 / H3 / H4 on the patch logits of T420's windows and start weights (T422's rows).
    let dir = date("pas_de_aur_mic/initiale");
    let params: Vec<Vec<f32>> = MIC
        .tensors()
        .iter()
        .map(|t| read_f32(&dir.join(format!("{}.f32", t.name))))
        .collect();
    let mut windows = read_i32(&date("pas_bucati_mic/ferestre.i32"));
    windows[5] = windows[4];
    let at = (9 + 2) * 4;
    let t = windows[at];
    windows[at..at + 4].fill(t);
    let p = PatchBatch::new(&windows, 2, 4).unwrap();
    let z = train::logits_patches(&MIC, &params, &p).unwrap();
    let v = MIC.vocab;
    let (h, l, d) = run(&z, &windows, 2, 4, v);
    let (dm, lm) = model_k(&z, &windows, 2, 4, v);
    let hm: Vec<u16> = dm.iter().map(|&x| f32_to_f16(x)).collect();
    assert_eq!(h, hm, "H3: copia = f16(d-ul lui xent_k)");
    assert_eq!(bits(&l), bits(&lm), "H3: pierderile = ale lui xent_k");
    assert!(d.iter().all(|&x| x == SENTINEL), "H3: dlogits f32 neatins");
    // H4: against the oracle, within half an f16 ulp of the value + 1e-6.
    let (lo, dor) = train::softmax_xent_k(&z, &p.targets(), v, 4).unwrap();
    let mut worst = 0.0f64;
    for (&hv, &o) in h.iter().zip(&dor) {
        let got = f16_to_f32(hv) as f64;
        let e = (got - o as f64).abs();
        let half_ulp = {
            let a = (o.abs() as f64).max(f64::from(f32::from_bits(0x3880_0000))); // 2^-14, f16's smallest normal
            2f64.powi(a.log2().floor() as i32 - 11)
        };
        assert!(e <= half_ulp + 1e-6, "H4: {got} fata de {o}");
        worst = worst.max(e);
    }
    let wl = l
        .iter()
        .zip(&lo)
        .map(|(&a, &b)| (a as f64 - b).abs())
        .fold(0.0f64, f64::max);
    println!("kt t427c copia_abatere_max={worst:.2e} pierderi_abatere_max={wl:.2e}");
    assert!(wl <= 1e-5, "H4: pierderi {wl:e}");

    // A target outside the vocabulary: NaN loss for that row only (as xent_k).
    let mut bad = windows.clone();
    bad[4] = v as u32;
    let (_, l, _) = run(&z, &bad, 2, 4, v);
    assert!(l[0].is_nan());
    assert!(l[1..].iter().all(|x| x.is_finite()));
}

#[test]
fn t427d_refusals_before_any_write() {
    // H5: a copy over logits / windows / dlogits / loss, missing or odd → the model refuses, nothing written.
    let windows: Vec<u32> = (0..2 * 9 * 4).map(|i| (i * 7 % 256) as u32).collect();
    let v = 256;
    let z: Vec<f32> = (0..2 * 8 * v).map(|i| (i % 13) as f32 * 0.1).collect();
    for dl16 in [0, H + 1, Z + 2, WIN, D + 8, LOSS] {
        let a = args(&windows, 2, 4, v, dl16);
        assert!(a.cbuf().is_none(), "Args::cbuf {dl16:#x}");
        // Force the bytes past the driver's check: the model refuses on its own.
        let mut cb = [0u8; xko::CBUF_BYTES];
        cb[..xk::CBUF_BYTES].copy_from_slice(&a.xent.cbuf().unwrap());
        cb[xko::DL16_OFF..].copy_from_slice(&dl16.to_le_bytes());
        assert!(run_cb(&z, &windows, &a, &cb).is_err(), "model {dl16:#x}");
    }
}
