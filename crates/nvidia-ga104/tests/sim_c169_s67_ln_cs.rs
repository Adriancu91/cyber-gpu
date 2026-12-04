//! T386e–f — C-169 §67 (`docs/C-169_PAS_8BITI_PLAN.md`, predictions N1–N6 written before the code, commit `4f1682a`):
//! `ln_back_res_cs` = `ln_back_res` walking a chunk of rows per block with the LayerNorm column sums made on the way.
//! (e) N3 SIMULARE on the program alone, through our QMDs + pushbuffer in the command processor model: dx =
//! `ln_back_res` bit for bit and p0 / p1 = `colsum_part` (LayerNorm, the same chunk) bit for bit, on shapes with a
//! shorter last chunk, c not a multiple of 256, and values at the edges of f32; (f) the refusals write nothing.
//! Honest note: the CPU model of the new program is the composition of the two models it is compared with, so this
//! shows the launch, the arguments and the chunking are right; that the compiled program adds the same way is shown by
//! the NAK listing (N2). Nothing here runs on the RTX 3070 Ti.

use gpu_sim::cmdproc::{
    CommandProcessor, LN_BACK_RES_CS_NEEDS, LN_BACK_RES_NEEDS, colsum_part_on_cpu,
    ln_back_res_cs_on_cpu, ln_back_res_on_cpu,
};
use nvidia_ga104::colsum::Mode;
use nvidia_ga104::colsum_part as csp;
use nvidia_ga104::ln_back_res as lbr;
use nvidia_ga104::ln_back_res_cs as lcs;
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::qmd::{ComputeQmd, SharedMemory};
use nvidia_rm570::regs::clc7c0 as c;

const P_RES: u64 = 0x10_0000;
const P_CSP: u64 = 0x11_0000;
const P_CS: u64 = 0x12_0000;
const CBUF: u64 = 0x20_0000;
const SEM: u64 = 0x30_0000;
const QMD: u64 = 0x31_0000;
const PUSH: u64 = 0x32_0000;
const X: u64 = 0x100_0000;
const DY: u64 = 0x140_0000;
const DRES: u64 = 0x180_0000;
const GAMMA: u64 = 0x1c0_0000;
const MEAN: u64 = 0x1d0_0000;
const RSTD: u64 = 0x1e0_0000;
const DX_A: u64 = 0x200_0000;
const DX_B: u64 = 0x240_0000;
const P0_A: u64 = 0x300_0000;
const P1_A: u64 = 0x320_0000;
const P0_B: u64 = 0x340_0000;
const P1_B: u64 = 0x360_0000;
const FILL: u8 = 0xa5;

fn rng(seed: u64) -> impl FnMut() -> f32 {
    let mut s = seed;
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

/// Values with, in some columns, the edges of f32: ±0, subnormals (flushed by the `.ftz` operations), large values
/// that cancel in the sums.
fn data(seed: u64, rows: usize, cols: usize, scale: f32) -> Vec<f32> {
    let mut r = rng(seed);
    let mut v: Vec<f32> = (0..rows * cols).map(|_| r() * scale).collect();
    for row in 0..rows {
        let at = |k: usize| row * cols + k;
        v[at(0)] = if row % 2 == 0 { 0.0 } else { -0.0 };
        v[at(1)] = f32::from_bits(1 + row as u32);
        v[at(2)] = if row % 2 == 0 { 3.0e20 } else { -3.0e20 };
        v[at(cols - 1)] = -f32::from_bits(0x0070_0000 + row as u32);
    }
    v
}

struct Prog {
    va: u64,
    regs: u32,
    shared: Option<SharedMemory>,
    cbuf: Vec<u8>,
    grid: [u32; 3],
}

/// One launch through a QMD and a pushbuffer; true when the semaphore was released (the work ran, nothing refused).
fn submit(cp: &mut CommandProcessor, p: &Prog, n: u32) -> bool {
    // constant buffer 0 as the step packs it: 0x100 bytes, zero after the arguments
    let mut cbuf = p.cbuf.clone();
    cbuf.resize(0x100, 0);
    cp.mem.write(CBUF, &cbuf);
    let q = ComputeQmd {
        program_va: p.va,
        registers: p.regs,
        cbuf0_va: CBUF,
        cbuf0_size: 0x100,
        grid: p.grid,
        block: [256, 1, 1],
        release: Some((SEM, n)),
    };
    let qb = match &p.shared {
        Some(s) => q.to_bytes_with_shared(s).unwrap(),
        None => q.to_bytes().unwrap(),
    };
    cp.mem.write(QMD, &qb);
    let mut w = [0u32; 16];
    let mut pb = PushBuf::new(&mut w);
    pb.inc(1, c::NVC7C0_SET_OBJECT, &[c::AMPERE_COMPUTE_B])
        .unwrap();
    pb.inc(1, c::NVC7C0_SEND_PCAS_A, &[(QMD >> 8) as u32])
        .unwrap();
    let action = c::NVC7C0_SEND_SIGNALING_PCAS2_B_PCAS_ACTION_INVALIDATE_COPY_SCHEDULE;
    pb.inc(1, c::NVC7C0_SEND_SIGNALING_PCAS2_B, &[action])
        .unwrap();
    let len = pb.len();
    let bytes: Vec<u8> = w[..len].iter().flat_map(|x| x.to_le_bytes()).collect();
    cp.mem.write(PUSH, &bytes);
    let e = push::gpfifo_entry(PUSH, len as u32, false).unwrap();
    cp.run_gpfifo(&[(e.entry0, e.entry1)]).is_ok() && cp.mem.read_u32(SEM).unwrap() == n
}

fn board() -> CommandProcessor {
    let mut cp = CommandProcessor::new();
    cp.register_program_with_needs(lbr::LN_BACK_RES, ln_back_res_on_cpu, LN_BACK_RES_NEEDS);
    cp.register_program(csp::COLSUM_PART, colsum_part_on_cpu);
    cp.register_program_with_needs(
        lcs::LN_BACK_RES_CS,
        ln_back_res_cs_on_cpu,
        LN_BACK_RES_CS_NEEDS,
    );
    for (va, code) in [
        (P_RES, lbr::LN_BACK_RES),
        (P_CSP, csp::COLSUM_PART),
        (P_CS, lcs::LN_BACK_RES_CS),
    ] {
        cp.mem.write(va, code);
    }
    cp.mem.write_u32(SEM, 0);
    cp
}

fn res_args(rows: u32, c: u32, dx: u64) -> lbr::Args {
    lbr::Args {
        x: X,
        dy: DY,
        gamma: GAMMA,
        mean: MEAN,
        rstd: RSTD,
        dx,
        dres: DRES,
        rows,
        c,
    }
}

fn fill(cp: &mut CommandProcessor, at: u64, bytes: usize) {
    cp.mem.write(at, &vec![FILL; bytes]);
}

fn bits(cp: &CommandProcessor, at: u64, n: usize) -> Vec<u32> {
    cp.mem
        .read_f32s(at, n)
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

/// Writes the inputs of one shape; returns nothing (the buffers sit at fixed addresses).
fn inputs(cp: &mut CommandProcessor, seed: u64, rows: usize, c: usize) {
    cp.mem.write_f32s(X, &data(seed, rows, c, 2.0));
    cp.mem.write_f32s(DY, &data(seed + 1, rows, c, 0.05));
    cp.mem.write_f32s(DRES, &data(seed + 2, rows, c, 0.01));
    let mut r = rng(seed + 3);
    let gamma: Vec<f32> = (0..c).map(|_| 1.0 + 0.2 * r()).collect();
    cp.mem.write_f32s(GAMMA, &gamma);
    let mean: Vec<f32> = (0..rows).map(|_| 0.1 * r()).collect();
    let rstd: Vec<f32> = (0..rows).map(|_| 1.0 + 0.5 * r().abs()).collect();
    cp.mem.write_f32s(MEAN, &mean);
    cp.mem.write_f32s(RSTD, &rstd);
}

/// T386e (N3, SIMULARE): the new program = `ln_back_res` + `colsum_part` (LayerNorm) bit for bit.
#[test]
fn t386e_same_bits_as_ln_back_res_and_colsum_part() {
    // (rows, c, chunk): lot 6's chunk with a shorter last chunk, lot 2's, c not a multiple of 256, one chunk only,
    // chunk 1.
    for (i, &(rows, c, chunk)) in [
        (200u32, 768u32, 56u32),
        (96, 768, 32),
        (77, 640, 24),
        (40, 300, 64),
        (9, 768, 1),
    ]
    .iter()
    .enumerate()
    {
        let mut cp = board();
        inputs(&mut cp, 11 + i as u64 * 7, rows as usize, c as usize);
        let (rb, n) = (4 * (rows * c) as usize, (rows * c) as usize);
        let g = rows.div_ceil(chunk);
        let pn = (g * c) as usize;
        for (at, b) in [
            (DX_A, rb),
            (DX_B, rb),
            (P0_A, 4 * pn),
            (P1_A, 4 * pn),
            (P0_B, 4 * pn),
            (P1_B, 4 * pn),
        ] {
            fill(&mut cp, at, b);
        }
        // A: today — ln_back_res, then colsum_part (LayerNorm) on the same dy / x / μ / rstd
        let ra = res_args(rows, c, DX_A);
        let a1 = Prog {
            va: P_RES,
            regs: lbr::REGISTERS,
            shared: Some(lbr::SHARED),
            cbuf: ra.cbuf().unwrap().to_vec(),
            grid: ra.grid(),
        };
        assert!(submit(&mut cp, &a1, 1));
        let pa = csp::Args {
            dy: DY,
            x: X,
            mean: MEAN,
            rstd: RSTD,
            p0: P0_A,
            p1: P1_A,
            rows,
            c,
            mode: Mode::LayerNorm,
            chunk,
        };
        let a2 = Prog {
            va: P_CSP,
            regs: csp::REGISTERS,
            shared: None,
            cbuf: pa.cbuf().unwrap().to_vec(),
            grid: pa.grid(),
        };
        assert_eq!(pa.groups(), g);
        assert!(submit(&mut cp, &a2, 2));
        // B: the new program
        let rb_args = lcs::Args {
            res: res_args(rows, c, DX_B),
            p0: P0_B,
            p1: P1_B,
            chunk,
        };
        assert_eq!(rb_args.grid(), [g, 1, 1]);
        let b = Prog {
            va: P_CS,
            regs: lcs::REGISTERS,
            shared: Some(lcs::SHARED),
            cbuf: rb_args.cbuf().unwrap().to_vec(),
            grid: rb_args.grid(),
        };
        assert!(submit(&mut cp, &b, 3));
        let (dxa, dxb) = (bits(&cp, DX_A, n), bits(&cp, DX_B, n));
        assert!(
            dxa.iter().all(|&v| v != u32::from_le_bytes([FILL; 4])),
            "A a scris tot dx"
        );
        assert_eq!(dxa, dxb, "forma {i}: dx");
        assert_eq!(
            bits(&cp, P0_A, pn),
            bits(&cp, P0_B, pn),
            "forma {i}: p0 (dγ)"
        );
        assert_eq!(
            bits(&cp, P1_A, pn),
            bits(&cp, P1_B, pn),
            "forma {i}: p1 (dβ)"
        );
        // the sums are not trivially zero
        assert!(
            bits(&cp, P1_B, pn)
                .iter()
                .any(|&v| v != 0 && v != 0x8000_0000)
        );
    }
}

/// T386f (SIMULARE): the refusals — the launcher gives no cbuf, and a launch the model refuses writes nothing.
#[test]
fn t386f_refusals_write_nothing() {
    let (rows, c, chunk) = (64u32, 768u32, 16u32);
    let good = lcs::Args {
        res: res_args(rows, c, DX_B),
        p0: P0_B,
        p1: P1_B,
        chunk,
    };
    assert!(good.cbuf().is_some());
    let mut over = good;
    over.p0 = DX_B + 4; // p0 inside dx
    assert!(over.cbuf().is_none());
    let mut wide = good;
    wide.res.c = 1_024;
    assert!(wide.cbuf().is_none());
    // a launch that slips past the launcher (cbuf built by hand) with p1 = p0 is refused by the model, nothing written
    let mut cp = board();
    inputs(&mut cp, 5, rows as usize, c as usize);
    let rb = 4 * (rows * c) as usize;
    fill(&mut cp, DX_B, rb);
    fill(&mut cp, P0_B, 4 * 4 * c as usize);
    let mut cb = good.cbuf().unwrap();
    cb[0x70..0x78].copy_from_slice(&P0_B.to_le_bytes());
    let p = Prog {
        va: P_CS,
        regs: lcs::REGISTERS,
        shared: Some(lcs::SHARED),
        cbuf: cb.to_vec(),
        grid: good.grid(),
    };
    assert!(!submit(&mut cp, &p, 1));
    let untouched = |cp: &CommandProcessor, at: u64, n: usize| {
        let mut v = vec![0u8; n];
        cp.mem.read(at, &mut v).unwrap();
        v.iter().all(|&b| b == FILL)
    };
    assert!(untouched(&cp, DX_B, rb));
    assert!(untouched(&cp, P0_B, 4 * 4 * c as usize));
}

/// N2 (part checked here): the binary is the one the note names (Mesa NAK 25.0.7, `sh tools/nak/build.sh
/// ln_back_res_cs`), whole instructions, the registers / shared memory of the dump.
#[test]
fn t386e0_binary() {
    let hex: String = nvidia_ga104::sha256::digest(lcs::LN_BACK_RES_CS)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(hex, lcs::LN_BACK_RES_CS_SHA256);
    assert_eq!(lcs::LN_BACK_RES_CS.len(), 5_520);
    assert_eq!(lcs::REGISTERS, 53);
    assert_eq!(lcs::SHARED.bytes, 64);
    assert_eq!(lcs::CBUF_BYTES, 0x80);
}
