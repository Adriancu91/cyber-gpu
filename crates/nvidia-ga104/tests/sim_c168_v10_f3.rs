//! T329 / T330 (C-168 v10 phase F3a, `docs/C-168_V10_F16_PROPUNERE.md` §11, predictions H3 / H4), SIMULARE: the two
//! producers of the f16 copies the `_nt` products read on v10 — `ln_fwd_h16` (LayerNorm that also writes y as f16) and
//! `f16_copy` (the weights' pieces) — launched through our pushbuffer + QMD in the command-processor model; the programs
//! run on the CPU (`gpu_sim::cmdproc::*_on_cpu`). Verdicts **bit for bit**: `ln_fwd_h16` against today's `ln_fwd` +
//! `mm_tc_v10::to_f16(y)`, `f16_copy` against `to_f16`; and the end of the chain: `mm_tc_v10n_nt` on the copies the
//! producers wrote = `mm_tc` on the f32 originals. Nothing here runs on the RTX 3070 Ti.

use gpu_sim::cmdproc::{
    CommandProcessor, F16_COPY_NEEDS, LN_FWD_H16_NEEDS, LN_FWD_NEEDS, MM_TC_NEEDS,
    MM_TC_V10N_NEEDS, f16_copy_on_cpu, ln_fwd_h16_on_cpu, ln_fwd_on_cpu, mm_tc_on_cpu,
    mm_tc_v10n_nt_on_cpu,
};
use nvidia_ga104::f16_copy as fc;
use nvidia_ga104::ln_fwd as lf;
use nvidia_ga104::mm_tc as tc;
use nvidia_ga104::mm_tc_v10::{self as v10, V10N_NT};
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::qmd::{ComputeQmd, SM_CONFIG_STEP_100K, SharedMemory};
use nvidia_rm570::regs::clc7c0 as c;

const CBUF: u64 = 0x20_0000;
const SEM: u64 = 0x30_0000;
const QMD: u64 = 0x70_0000;
const PUSH: u64 = 0x71_0000;
const P_LN: u64 = 0x10_0000; // today's ln_fwd (Mesa 25.0.7)
const P_LN_H: u64 = 0x11_0000; // ln_fwd_h16 (Mesa 26.3.1)
const P_FC: u64 = 0x12_0000; // f16_copy
const P_TC: u64 = 0x13_0000; // mm_tc (the oracle program)
const P_V10N: u64 = 0x14_0000; // mm_tc_v10n_nt
// data, 16 MiB apart
const X: u64 = 0x100_0000;
const G: u64 = 0x200_0000;
const B: u64 = 0x210_0000;
const Y: u64 = 0x300_0000;
const MU: u64 = 0x400_0000;
const RS: u64 = 0x410_0000;
const Y2: u64 = 0x500_0000;
const MU2: u64 = 0x600_0000;
const RS2: u64 = 0x610_0000;
const YH: u64 = 0x700_0000;
const W: u64 = 0x800_0000;
const WH: u64 = 0x900_0000;
const OUT: u64 = 0xa00_0000;
const OUT2: u64 = 0xb00_0000;

struct Sim {
    cp: CommandProcessor,
    launches: u32,
}

impl Sim {
    fn new() -> Sim {
        let mut cp = CommandProcessor::new();
        cp.register_program_with_needs(lf::LN_FWD, ln_fwd_on_cpu, LN_FWD_NEEDS);
        cp.register_program_with_needs(lf::LN_FWD_H16, ln_fwd_h16_on_cpu, LN_FWD_H16_NEEDS);
        cp.register_program_with_needs(fc::F16_COPY, f16_copy_on_cpu, F16_COPY_NEEDS);
        cp.register_program_with_needs(tc::MM_TC, mm_tc_on_cpu, MM_TC_NEEDS);
        cp.register_program_with_needs(V10N_NT.code, mm_tc_v10n_nt_on_cpu, MM_TC_V10N_NEEDS);
        for (va, code) in [
            (P_LN, lf::LN_FWD),
            (P_LN_H, lf::LN_FWD_H16),
            (P_FC, fc::F16_COPY),
            (P_TC, tc::MM_TC),
            (P_V10N, V10N_NT.code),
        ] {
            cp.mem.write(va, code);
        }
        Sim { cp, launches: 0 }
    }

    fn put(&mut self, va: u64, v: &[f32]) {
        let raw: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.cp.mem.write(va, &raw);
    }

    fn get(&self, va: u64, n: usize) -> Vec<f32> {
        let mut raw = vec![0u8; 4 * n];
        self.cp.mem.read(va, &mut raw).unwrap();
        raw.chunks(4)
            .map(|w| f32::from_le_bytes(w.try_into().unwrap()))
            .collect()
    }

    fn bytes(&self, va: u64, n: usize) -> Vec<u8> {
        let mut raw = vec![0u8; n];
        self.cp.mem.read(va, &mut raw).unwrap();
        raw
    }

    fn launch(
        &mut self,
        prog: u64,
        registers: u32,
        shared: &SharedMemory,
        cb: &[u8],
        grid: [u32; 3],
        block: [u32; 3],
    ) -> Result<(), gpu_core::error::GpuError> {
        self.launches += 1;
        self.cp.mem.write(CBUF, cb);
        self.cp.mem.write_u32(SEM, 0);
        let q = ComputeQmd {
            program_va: prog,
            registers,
            cbuf0_va: CBUF,
            cbuf0_size: tc::CBUF_BYTES as u32,
            grid,
            block,
            release: Some((SEM, self.launches)),
        };
        self.cp.mem.write(
            QMD,
            &q.to_bytes_with_sm_config_ga10x(shared, SM_CONFIG_STEP_100K)
                .unwrap(),
        );
        let mut w = [0u32; 16];
        let mut pb = PushBuf::new(&mut w);
        pb.inc(1, c::NVC7C0_SET_OBJECT, &[c::AMPERE_COMPUTE_B])
            .unwrap();
        pb.inc(1, c::NVC7C0_SEND_PCAS_A, &[(QMD >> 8) as u32])
            .unwrap();
        let action = c::NVC7C0_SEND_SIGNALING_PCAS2_B_PCAS_ACTION_INVALIDATE_COPY_SCHEDULE;
        pb.inc(1, c::NVC7C0_SEND_SIGNALING_PCAS2_B, &[action])
            .unwrap();
        let n = pb.len();
        let raw: Vec<u8> = w[..n].iter().flat_map(|x| x.to_le_bytes()).collect();
        self.cp.mem.write(PUSH, &raw);
        let e = push::gpfifo_entry(PUSH, n as u32, false).unwrap();
        self.cp.run_gpfifo(&[(e.entry0, e.entry1)])?;
        assert_eq!(self.cp.mem.read_u32(SEM).unwrap(), self.launches);
        Ok(())
    }

    fn ln(&mut self, a: &lf::Args) {
        self.launch(
            P_LN,
            lf::REGISTERS,
            &lf::SHARED,
            &a.cbuf().unwrap(),
            a.grid(),
            lf::BLOCK,
        )
        .unwrap();
    }

    fn ln_h16(&mut self, cb: &[u8], rows: u32) -> Result<(), gpu_core::error::GpuError> {
        self.launch(
            P_LN_H,
            lf::H16_REGISTERS,
            &lf::H16_SHARED,
            cb,
            [rows, 1, 1],
            lf::BLOCK,
        )
    }

    fn copy(&mut self, cb: &[u8], grid: [u32; 3]) -> Result<(), gpu_core::error::GpuError> {
        self.launch(P_FC, fc::REGISTERS, &fc::SHARED, cb, grid, fc::BLOCK)
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn ln_args(y: u64, mean: u64, rstd: u64, rows: u32, c: u32) -> lf::Args {
    lf::Args {
        x: X,
        gamma: G,
        beta: B,
        y,
        mean,
        rstd,
        rows,
        c,
        eps: 1e-5,
    }
}

fn rng(seed: u64) -> impl FnMut() -> f32 {
    let mut st = seed;
    move || {
        st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((st >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn ln_case(rows: usize, c: usize, seed: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut r = rng(seed);
    let mut x: Vec<f32> = (0..rows * c)
        .map(|i| {
            let row = i / c;
            r() * (0.01 * (1 + row % 7) as f32).powi(1 + (row % 3) as i32) * 1e3
                + 0.5 * (row % 5) as f32
        })
        .collect();
    // row 1 constant (y = β exactly), row 2 one big value; γ large enough that some y pass f16's range edges
    x[c..2 * c].iter_mut().for_each(|v| *v = 3.25);
    x[2 * c + 7] = 4.0e4;
    let g = (0..c)
        .map(|k| if k == 5 { 9.0e4 } else { 1.0 + 0.3 * r() })
        .collect();
    let b = (0..c)
        .map(|k| if k == 9 { 3.0e-6 } else { 0.05 * r() })
        .collect();
    (x, g, b)
}

/// H3: `ln_fwd_h16` = today's `ln_fwd` (y, μ, rstd) and yh = `to_f16(y)`, bit for bit.
fn ln_h16_case(rows: usize, c: usize, seed: u64) {
    let (x, g, b) = ln_case(rows, c, seed);
    let mut sim = Sim::new();
    sim.put(X, &x);
    sim.put(G, &g);
    sim.put(B, &b);
    sim.ln(&ln_args(Y, MU, RS, rows as u32, c as u32));
    let a = lf::H16Args {
        ln: ln_args(Y2, MU2, RS2, rows as u32, c as u32),
        yh: YH,
    };
    let before = sim.launches;
    sim.ln_h16(&a.cbuf().unwrap(), rows as u32).unwrap();
    assert_eq!(sim.launches - before, 1);
    let n = rows * c;
    let y = sim.get(Y, n);
    assert_eq!(bits(&sim.get(Y2, n)), bits(&y), "y");
    assert_eq!(bits(&sim.get(MU2, rows)), bits(&sim.get(MU, rows)), "mu");
    assert_eq!(bits(&sim.get(RS2, rows)), bits(&sim.get(RS, rows)), "rstd");
    let yh = sim.bytes(YH, 2 * n);
    assert_eq!(yh, v10::to_f16(&y), "yh");
    // the edges are really there: some ±∞ (|y| ≥ 65 520), some f16 subnormals
    let h: Vec<u16> = yh
        .chunks(2)
        .map(|p| u16::from_le_bytes([p[0], p[1]]))
        .collect();
    assert!(h.iter().any(|v| v & 0x7fff == 0x7c00), "no infinity");
    assert!(
        h.iter().any(|v| v & 0x7c00 == 0 && v & 0x3ff != 0),
        "no subnormal"
    );
    eprintln!("T329 {rows}x{c}: ln_fwd_h16 = ln_fwd + to_f16(y), bit for bit (SIMULARE)");
}

#[test]
fn t329a_ln_fwd_h16_model_width() {
    ln_h16_case(64, 768, 0x5eed_0329);
}

#[test]
fn t329b_ln_fwd_h16_narrow_and_wide() {
    ln_h16_case(32, 256, 0x5eed_032b);
    ln_h16_case(8, 1024, 0x5eed_032c);
    ln_h16_case(4, 1536, 0x5eed_032d); // any c, as ln_fwd (two passes in memory)
}

/// H3: refused launches write nothing (the model checks before writing; `H16Args` refuses the same before any cbuf).
#[test]
fn t329c_ln_fwd_h16_refusals_write_nothing() {
    let (rows, c) = (8usize, 768usize);
    let (x, g, b) = ln_case(rows, c, 7);
    let mut sim = Sim::new();
    sim.put(X, &x);
    sim.put(G, &g);
    sim.put(B, &b);
    sim.put(Y2, &vec![0.5; rows * c]);
    sim.cp.mem.write(YH, &vec![0xa5u8; 2 * rows * c]);
    let good = lf::H16Args {
        ln: ln_args(Y2, MU2, RS2, rows as u32, c as u32),
        yh: YH,
    };
    let mut cb = good.cbuf().unwrap();
    for (bad_yh, why) in [
        (0u64, "missing"),
        (YH + 1, "odd"),
        (Y2 + 64, "over y"),
        (X, "over x"),
    ] {
        assert_eq!(lf::H16Args { yh: bad_yh, ..good }.cbuf(), None, "{why}");
        cb[0x730..0x738].copy_from_slice(&bad_yh.to_le_bytes());
        assert!(sim.ln_h16(&cb, rows as u32).is_err(), "{why}");
        assert_eq!(
            sim.get(Y2, rows * c),
            vec![0.5; rows * c],
            "{why}: y written"
        );
        assert_eq!(
            sim.bytes(YH, 2 * rows * c),
            vec![0xa5u8; 2 * rows * c],
            "{why}: yh written"
        );
    }
}

/// H4: `f16_copy` = `to_f16`, bit for bit, on values chosen for the edges: ties to even at several exponents, the
/// largest finite half and the first value that becomes ∞ (65 520), f16 subnormals and what rounds to 0, −0, f32
/// subnormals, plus a random bulk; the grid covers n / 8 exactly and with a partial last block.
fn copy_case(n: usize, seed: u64) {
    let mut r = rng(seed);
    let mut v: Vec<f32> = (0..n)
        .map(|i| r() * 4.0f32.powi((i % 9) as i32 - 4))
        .collect();
    let edges = [
        1.0 + 1.0 / 2048.0,
        1.0 + 3.0 / 2048.0,
        -(1.0 + 1.0 / 2048.0),
        1024.0 + 0.5,
        1024.0 + 1.5,
        65504.0,
        65519.99,
        65520.0,
        -7.0e4,
        6.0e-8,
        2.9e-8,
        3.0e-8,
        -6.1e-5,
        -0.0,
        f32::from_bits(1),
        f32::MIN_POSITIVE,
    ];
    v[..edges.len()].copy_from_slice(&edges);
    let mut sim = Sim::new();
    sim.put(W, &v);
    let a = fc::Args {
        src: W,
        dst: WH,
        n: n as u32,
    };
    sim.copy(&a.cbuf().unwrap(), a.grid()).unwrap();
    let got = sim.bytes(WH, 2 * n);
    assert_eq!(got, v10::to_f16(&v));
    let h = |i: usize| u16::from_le_bytes([got[2 * i], got[2 * i + 1]]);
    assert_eq!(
        [h(0), h(1), h(5), h(6), h(7), h(13)],
        [0x3c00, 0x3c02, 0x7bff, 0x7bff, 0x7c00, 0x8000]
    );
    eprintln!("T330 n = {n}: f16_copy = to_f16, bit for bit (SIMULARE)");
}

#[test]
fn t330a_f16_copy_exact_and_partial_grid() {
    copy_case(256 * 8 * 3, 0x5eed_0330); // whole blocks
    copy_case(2056, 0x5eed_0331); // 257 threads → 2 blocks, the second almost empty
    copy_case(16, 0x5eed_0332);
}

/// H4: refused launches write nothing.
#[test]
fn t330b_f16_copy_refusals_write_nothing() {
    let n = 4096usize;
    let mut sim = Sim::new();
    sim.put(W, &vec![1.5; n]);
    sim.cp.mem.write(WH, &vec![0x5au8; 2 * n]);
    let good = fc::Args {
        src: W,
        dst: WH,
        n: n as u32,
    };
    let base = good.cbuf().unwrap();
    for (src, dst, why) in [
        (W + 8, WH, "src at 8"),
        (W, WH + 4, "dst at 4"),
        (W, 0, "dst missing"),
        (WH - 4 * 16, WH, "src over dst"),
    ] {
        assert_eq!(
            fc::Args {
                src,
                dst,
                n: n as u32
            }
            .cbuf(),
            None,
            "{why}"
        );
        let mut cb = base;
        cb[0x700..0x708].copy_from_slice(&src.to_le_bytes());
        cb[0x708..0x710].copy_from_slice(&dst.to_le_bytes());
        assert!(sim.copy(&cb, good.grid()).is_err(), "{why}");
        assert_eq!(sim.bytes(WH, 2 * n), vec![0x5au8; 2 * n], "{why}: written");
    }
    // a grid shorter than n / 8 converts only the threads it launches (as on the board)
    let mut cb = base;
    cb[0x710..0x714].copy_from_slice(&((n / 8) as u32).to_le_bytes());
    sim.copy(&cb, [1, 1, 1]).unwrap();
    let got = sim.bytes(WH, 2 * n);
    assert_eq!(&got[..2 * 2048], &v10::to_f16(&vec![1.5; 2048])[..]);
    assert_eq!(&got[2 * 2048..], &vec![0x5au8; 2 * (n - 2048)][..]);
}

/// The chain the step will run (F3b): the producers write the copies, `mm_tc_v10n_nt` reads them, and the product is
/// `mm_tc` on the f32 originals, bit for bit — qkv's shape at a small number of rows (C = 768, 3C = 2304).
#[test]
fn t330c_producers_then_v10n_equal_mm_tc() {
    let (rows, cdim, n3) = (128usize, 768usize, 2304usize);
    let (x, g, b) = ln_case(rows, cdim, 0x5eed_0333);
    let g: Vec<f32> = g.iter().map(|v| if *v > 10.0 { 1.0 } else { *v }).collect();
    let mut r = rng(0x5eed_0334);
    let w: Vec<f32> = (0..n3 * cdim).map(|_| 0.02 * r()).collect();
    let mut sim = Sim::new();
    sim.put(X, &x);
    sim.put(G, &g);
    sim.put(B, &b);
    sim.put(W, &w);
    let ha = lf::H16Args {
        ln: ln_args(Y, MU, RS, rows as u32, cdim as u32),
        yh: YH,
    };
    sim.ln_h16(&ha.cbuf().unwrap(), rows as u32).unwrap();
    let ca = fc::Args {
        src: W,
        dst: WH,
        n: (n3 * cdim) as u32,
    };
    sim.copy(&ca.cbuf().unwrap(), ca.grid()).unwrap();
    // the oracle: mm_tc on the f32 originals (y, W), op(B) = Bᵀ
    let oracle = tc::Args {
        a: Y,
        b: W,
        c: OUT,
        bias: 0,
        m: rows as u32,
        n: n3 as u32,
        k: cdim as u32,
        flags: tc::TB,
    };
    sim.launch(
        P_TC,
        tc::REGISTERS,
        &tc::SHARED,
        &oracle.cbuf().unwrap(),
        oracle.grid(),
        tc::BLOCK,
    )
    .unwrap();
    let fast = tc::Args {
        a: YH,
        b: WH,
        c: OUT2,
        ..oracle
    };
    let p = v10::pick(&fast, true).expect("v10n fits qkv");
    assert_eq!(p, V10N_NT);
    sim.launch(
        P_V10N,
        p.registers,
        &p.shared(),
        &fast.cbuf().unwrap(),
        p.grid(&fast),
        p.block(),
    )
    .unwrap();
    let m = rows * n3;
    assert_eq!(bits(&sim.get(OUT2, m)), bits(&sim.get(OUT, m)));
    eprintln!(
        "T330c: ln_fwd_h16 + f16_copy -> mm_tc_v10n_nt = mm_tc on f32, bit for bit (SIMULARE)"
    );
}

/// H1 / H2 (CALCUL on the NAK listings, second tool): the conversion is the one v9 uses (to nearest, even), the
/// LayerNorm arithmetic is today's (y = fadd, fmul, ffma; one rsq per row), no local memory, registers as predicted.
#[test]
fn t330d_listings_h1_h2() {
    let ln = include_str!("../../../tools/nak/out2/ln_fwd_h16.sm86.txt");
    let ln0 = include_str!("../../../tools/nak/out/ln_fwd.sm86.txt");
    let fcl = include_str!("../../../tools/nak/out2/f16_copy.sm86.txt");
    let count = |s: &str, pat: &str| s.lines().filter(|l| l.contains(pat)).count();
    // H1
    assert_eq!(count(ln, "f2f.f16.f32.re"), 1);
    assert_eq!(count(ln, "st.global.a64.strong.gpu.u16"), 1);
    assert_eq!(count(ln, "mufu.rsq"), 1);
    assert_eq!(count(ln, " fmul"), count(ln0, " fmul"));
    assert_eq!(count(ln, " ffma"), count(ln0, " ffma"));
    // today −μ is made once (−0 + −μ, exact) and each loop adds x + (−μ); NAK 26.3.1 writes x − μ in each loop —
    // the same IEEE operation, the same bits (μ flushed to 0 the same way under FTZ)
    assert_eq!(count(ln, " fadd") + 1, count(ln0, " fadd"));
    assert_eq!(count(ln0, "fadd.ftz -rZ"), 1);
    assert_eq!(count(ln, "fadd.ftz -rZ"), 0);
    assert_eq!(count(ln, "ld.local") + count(ln, "st.local"), 0);
    assert!(ln.contains("Num GPRs: 24") && lf::H16_REGISTERS == 24);
    // H2
    assert_eq!(count(fcl, "ld.global.a64.constant.b128"), 2);
    assert_eq!(count(fcl, "f2fp.pack_ab"), 4);
    assert_eq!(count(fcl, "st.global.a64.strong.gpu.b128"), 1);
    assert_eq!(count(fcl, "ld.local") + count(fcl, "st.local"), 0);
    assert!(fcl.contains("Num GPRs: 24") && fc::REGISTERS == 24);
    assert!(fcl.contains("Shared size: 0"));
}
