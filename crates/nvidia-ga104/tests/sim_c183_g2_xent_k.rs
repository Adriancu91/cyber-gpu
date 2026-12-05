//! C-183 G2 step (b) — T422, SIMULARE: the loss of the patch phase on the board, `tools/nak/xent_k.comp` (xent with
//! K ≤ 4 targets per row, read from the windows), compiled by Mesa NAK to `tools/nak/out/xent_k.sm86.sass` and launched
//! through our pushbuffer + QMD in the command processor model. The "program" runs on the CPU (`xent_k_on_cpu` →
//! `gpu_compute::layer::xent_k_gpu256`, the order of the code NAK made; `exp` / `ln` / `1/s` correctly rounded where the
//! board's `MUFU` is approximate), judged against the patch step's oracle (`gpu_compute::train::softmax_xent_k`,
//! checked against PyTorch running Kronos's code in T420). Predictions X1–X5: `docs/C-183_G2_FAZA_PE_BUCATI.md` §5.3,
//! written before the program. Nothing here runs on the RTX 3070 Ti.

use std::path::{Path, PathBuf};

use gpu_compute::layer::{xent_gpu256, xent_k_gpu256};
use gpu_compute::train::{self, MIC, PatchBatch};
use gpu_sim::cmdproc::{CommandProcessor, XENT_NEEDS, xent_k_on_cpu};
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::qmd::ComputeQmd;
use nvidia_ga104::xent_k::{self as xk, XENT_K};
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

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

/// The board: (dlogits, row losses); checks nothing was written after them.
fn run(z: &[f32], windows: &[u32], batch: usize, k: usize, v: usize) -> (Vec<f32>, Vec<f32>) {
    let n = windows.len() / (batch * k) - 1;
    let rows = batch * n;
    let a = xk::Args {
        logits: Z,
        windows: WIN,
        dlogits: D,
        loss: LOSS,
        batch: batch as u32,
        n: n as u32,
        v: v as u32,
        k: k as u32,
        scale: 1.0 / rows as f32,
    };
    let mut cp = CommandProcessor::new();
    cp.register_program_with_needs(XENT_K, xent_k_on_cpu, XENT_NEEDS);
    cp.mem.write(PROG, XENT_K);
    let mut cb = vec![0u8; 0x100];
    cb[..xk::CBUF_BYTES].copy_from_slice(&a.cbuf().unwrap());
    cp.mem.write(CBUF, &cb);
    cp.mem.write_f32s(Z, z);
    for (i, &t) in windows.iter().enumerate() {
        cp.mem.write_u32(WIN + 4 * i as u64, t);
    }
    cp.mem.write_f32s(D, &vec![SENTINEL; rows * v + 16]);
    cp.mem.write_f32s(LOSS, &vec![SENTINEL; rows + 16]);
    cp.mem.write_u32(SEM, 0);
    let q = ComputeQmd {
        program_va: PROG,
        registers: xk::REGISTERS,
        cbuf0_va: CBUF,
        cbuf0_size: 0x100,
        grid: a.grid(),
        block: xk::BLOCK,
        release: Some((SEM, 1)),
    };
    cp.mem
        .write(QMD, &q.to_bytes_with_shared(&xk::SHARED).unwrap());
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
    cp.run_gpfifo(&[(e.entry0, e.entry1)]).unwrap();
    assert_eq!(cp.mem.read_u32(SEM).unwrap(), 1);
    let d = cp.mem.read_f32s(D, rows * v + 16).unwrap();
    let l = cp.mem.read_f32s(LOSS, rows + 16).unwrap();
    assert!(
        d[rows * v..].iter().all(|&x| x == SENTINEL),
        "wrote after d"
    );
    assert!(l[rows..].iter().all(|&x| x == SENTINEL), "wrote after loss");
    (d[..rows * v].to_vec(), l[..rows].to_vec())
}

/// The CPU model over all rows (targets from the windows).
fn model(z: &[f32], windows: &[u32], batch: usize, k: usize, v: usize) -> (Vec<f32>, Vec<f32>) {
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
fn t422a_binary_is_the_recorded_build() {
    let hex: String = nvidia_ga104::sha256::digest(XENT_K)
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect();
    assert_eq!(hex, xk::XENT_K_SHA256);
    assert_eq!(XENT_K.len() % 16, 0);
    let txt = include_str!("../../../tools/nak/out/xent_k.sm86.txt");
    // X1.
    assert!(txt.contains(&format!("Num GPRs: {}", xk::REGISTERS)));
    const { assert!(xk::REGISTERS <= 32) };
    assert!(txt.contains("SLM size: 0"));
    for m in ["mufu.exp2", "mufu.log2", "mufu.rcp", "bar.sync"] {
        assert!(txt.contains(m), "X1: {m}");
    }
    // The arithmetic the model follows: the count turned to float, negated, one ffma with inv_k (c[0x58]), the scale.
    assert!(txt.contains("i2f.f32.u32"));
    assert!(txt.contains("ffma.ftz r13 c[0x0][0x58] r12"));
    assert!(txt.contains("fmul.ftz r12 c[0x0][0x4c]"));
    assert!(txt.contains("fmul.ftz r1 c[0x0][0x58]"), "loss · inv_k");
    for off in ["0x50", "0x54", "0x58"] {
        assert!(txt.contains(&format!("c[0x0][{off}]")), "cbuf {off}");
    }
}

#[test]
fn t422b_k1_is_xent_bit_for_bit() {
    // X2.
    let mut s = 0x422bu64;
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
        let (d1, l1) = xent_gpu256(&z, tgt, 1.0 / 7.0);
        let (dk, lk) = xent_k_gpu256(&z, &[tgt], 1.0, 1.0 / 7.0).unwrap();
        assert_eq!(bits(&d1), bits(&dk), "v = {v}");
        assert_eq!(l1.to_bits(), lk.to_bits(), "v = {v}");
    }
    assert!(xent_k_gpu256(&[0.0; 4], &[], 1.0, 1.0).is_none());
    assert!(xent_k_gpu256(&[0.0; 4], &[0; 5], 0.2, 1.0).is_none());
}

#[test]
fn t422c_board_is_the_model_and_near_the_oracle() {
    // X3 / X4 on the patch logits of T420's windows and start weights.
    let dir = date("pas_de_aur_mic/initiale");
    let params: Vec<Vec<f32>> = MIC
        .tensors()
        .iter()
        .map(|t| read_f32(&dir.join(format!("{}.f32", t.name))))
        .collect();
    let mut windows = read_i32(&date("pas_bucati_mic/ferestre.i32"));
    // Row 0 (patch 1 of text 0): the same target twice; row 9 (patch 2 of text 1): all four the same.
    windows[5] = windows[4];
    let at = (9 + 2) * 4;
    let t = windows[at];
    windows[at..at + 4].fill(t);
    let p = PatchBatch::new(&windows, 2, 4).unwrap();
    let z = train::logits_patches(&MIC, &params, &p).unwrap();
    let v = MIC.vocab;
    let (d, l) = run(&z, &windows, 2, 4, v);
    let (dm, lm) = model(&z, &windows, 2, 4, v);
    assert_eq!(bits(&d), bits(&dm), "X3: d");
    assert_eq!(bits(&l), bits(&lm), "X3: pierderi");
    let (lo, dor) = train::softmax_xent_k(&z, &p.targets(), v, 4).unwrap();
    let wd = d
        .iter()
        .zip(&dor)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let wl = l
        .iter()
        .zip(&lo)
        .map(|(&a, &b)| (a as f64 - b).abs())
        .fold(0.0f64, f64::max);
    let mean = l.iter().map(|&x| x as f64).sum::<f64>() / l.len() as f64;
    println!(
        "kt t422c d_abatere_max={wd:.2e} pierderi_abatere_max={wl:.2e} pierderea_medie={mean:.6}"
    );
    assert!(wd <= 1e-6, "X4: d {wd:e}");
    assert!(wl <= 1e-5, "X4: pierderi {wl:e}");

    // A target outside the vocabulary: NaN loss for that row only.
    let mut bad = windows.clone();
    bad[4] = v as u32;
    let (_, l) = run(&z, &bad, 2, 4, v);
    assert!(l[0].is_nan());
    assert!(l[1..].iter().all(|x| x.is_finite()));
}
