//! T391 (C-169 §70, predicțiile R1–R2, `docs/C-169_PAS_8BITI_PLAN.md` §70–§71), SIMULARE: the persistent program
//! `mm_s8_v9n_nt_rs_pp` (`-DPERSIST`) launched through our pushbuffer + QMD in the command-processor model, the programs
//! on the CPU (`gpu_sim::cmdproc::*_on_cpu`):
//! - its C = `mm_s8_v9n_nt_rs`'s C bit for bit, on products with fewer tiles than the 144 blocks, exactly 144, 216
//!   (1,5 rounds) and 864 (6 rounds), with and without bias;
//! - the constant buffer is `cbuf_rs` plus `tiles_x` / `tiles` at 0x740 / 0x744, the grid `[min(tiles, 144), 1, 1]`;
//! - a wrong grid, wrong tile words or anything `_rs` refuses are refused with nothing written.
//!
//! The model writes tile by tile in the persistent order; that the compiled program does the same is shown by its
//! listing (R1, `docs/C-169_PAS_8BITI_PLAN.md` §71). Nothing here runs on the RTX 3070 Ti.

use gpu_sim::cmdproc::{
    CommandProcessor, MM_S8_V9N_RS_NEEDS, MM_S8_V9N_RS_PP_NEEDS, mm_s8_v9n_nt_rs_on_cpu,
    mm_s8_v9n_nt_rs_pp_on_cpu,
};
use nvidia_ga104::mm_s8_v9::{self as s9, Program, RsArgs, V9N_NT_RS, V9N_NT_RS_PP};
use nvidia_ga104::mm_tc as tc;
use nvidia_ga104::occupancy::{Kernel, Reserve, SM86, blocks_per_sm, blocks_without_shared};
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::qmd::{ComputeQmd, SM_CONFIG_STEP_100K};
use nvidia_rm570::regs::clc7c0 as c;

const CBUF: u64 = 0x20_0000;
const SEM: u64 = 0x30_0000;
const QMD: u64 = 0x70_0000;
const PUSH: u64 = 0x71_0000;
const P_RS: u64 = 0x100_0000;
const P_PP: u64 = 0x140_0000;
const A: u64 = 0x200_0000;
const B: u64 = 0x300_0000;
const BIAS: u64 = 0x400_0000;
const SA: u64 = 0x500_0000;
const SB: u64 = 0x580_0000;
const C: u64 = 0x600_0000;
/// What C holds before every launch (not a value any product here can give).
const FILL: u32 = 0xa5a5_a5a5;

struct Sim {
    cp: CommandProcessor,
    launches: u32,
}

impl Sim {
    fn new() -> Sim {
        let mut cp = CommandProcessor::new();
        cp.register_program_with_needs(V9N_NT_RS.code, mm_s8_v9n_nt_rs_on_cpu, MM_S8_V9N_RS_NEEDS);
        cp.register_program_with_needs(
            V9N_NT_RS_PP.code,
            mm_s8_v9n_nt_rs_pp_on_cpu,
            MM_S8_V9N_RS_PP_NEEDS,
        );
        cp.mem.write(P_RS, V9N_NT_RS.code);
        cp.mem.write(P_PP, V9N_NT_RS_PP.code);
        Sim { cp, launches: 0 }
    }

    fn fill_c(&mut self, words: usize) {
        let raw: Vec<u8> = (0..words).flat_map(|_| FILL.to_le_bytes()).collect();
        self.cp.mem.write(C, &raw);
    }

    fn c_bits(&self, words: usize) -> Vec<u32> {
        let mut raw = vec![0u8; 4 * words];
        self.cp.mem.read(C, &mut raw).unwrap();
        raw.chunks(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
            .collect()
    }

    fn launch(
        &mut self,
        p: &Program,
        cb: &[u8],
        grid: [u32; 3],
        block: [u32; 3],
    ) -> Result<(), gpu_core::error::GpuError> {
        let va = if p.code == V9N_NT_RS_PP.code {
            P_PP
        } else {
            P_RS
        };
        self.launches += 1;
        self.cp.mem.write(CBUF, cb);
        self.cp.mem.write_u32(SEM, 0);
        let q = ComputeQmd {
            program_va: va,
            registers: p.registers,
            cbuf0_va: CBUF,
            cbuf0_size: s9::CBUF_BYTES as u32,
            grid,
            block,
            release: Some((SEM, self.launches)),
        };
        self.cp.mem.write(
            QMD,
            &q.to_bytes_with_sm_config_ga10x(&p.shared(), SM_CONFIG_STEP_100K)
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
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 8) as f32 / (1u32 << 24) as f32
    }
}

/// Random int8 operands (row 3 of A all zero, so a whole row of C without bias is `0 · sa · sb = 0`), positive scales,
/// an f32 bias; loads them and returns the product's arguments.
fn setup(sim: &mut Sim, m: u32, n: u32, k: u32, bias: bool, seed: u64) -> RsArgs {
    let mut r = Rng(seed);
    let mut a: Vec<u8> = (0..m * k).map(|_| r.next() as u8).collect();
    for v in &mut a[(3 * k) as usize..(4 * k) as usize] {
        *v = 0;
    }
    let b: Vec<u8> = (0..n * k).map(|_| r.next() as u8).collect();
    sim.cp.mem.write(A, &a);
    sim.cp.mem.write(B, &b);
    let sa: Vec<f32> = (0..m).map(|_| (0.5 + r.unit()) / 127.0).collect();
    let sb: Vec<f32> = (0..n).map(|_| (0.5 + r.unit()) / 127.0).collect();
    let bv: Vec<f32> = (0..n).map(|_| r.unit() - 0.5).collect();
    sim.cp.mem.write_f32s(SA, &sa);
    sim.cp.mem.write_f32s(SB, &sb);
    sim.cp.mem.write_f32s(BIAS, &bv);
    RsArgs {
        mm: tc::Args {
            a: A,
            b: B,
            c: C,
            bias: if bias { BIAS } else { 0 },
            m,
            n,
            k,
            flags: if bias { tc::TB | tc::BIAS } else { tc::TB },
        },
        sa: SA,
        sb: SB,
    }
}

/// R2 on one shape: C from `_rs` (exact grid), then from `_pp` (persistent grid), over a fill: the same bits.
fn r2(m: u32, n: u32, k: u32, bias: bool, seed: u64) -> u32 {
    let mut sim = Sim::new();
    let args = setup(&mut sim, m, n, k, bias, seed);
    let words = (m * n) as usize;
    let p = V9N_NT_RS;
    let q = V9N_NT_RS_PP;
    sim.fill_c(words);
    sim.launch(
        &p,
        &s9::cbuf_rs(&p, &args).unwrap(),
        p.grid(&args.mm),
        p.block(),
    )
    .unwrap();
    let want = sim.c_bits(words);
    assert!(want.iter().all(|&w| w != FILL));
    let tiles = s9::tiles_pp(&args).unwrap();
    assert_eq!(tiles, (m / 128) * (n / 64));
    let g = s9::grid_pp(&args).unwrap();
    assert_eq!(g, [tiles.min(144), 1, 1]);
    sim.fill_c(words);
    sim.launch(&q, &s9::cbuf_rs_pp(&args).unwrap(), g, q.block())
        .unwrap();
    let got = sim.c_bits(words);
    for i in 0..words {
        assert_eq!(got[i], want[i], "{m}x{n}x{k} bias {bias}: element {i}");
    }
    tiles
}

/// R2: fewer tiles than blocks (each block one tile), exactly 144, 1,5 rounds (216) and 6 rounds (864 = the
/// `inainte qkv` shape's count at lot 6), with and without bias, one and several K slices.
#[test]
fn t391a_same_bits_as_rs() {
    assert_eq!(r2(128, 64, 64, false, 1), 1);
    assert_eq!(r2(256, 192, 128, true, 2), 6);
    assert_eq!(r2(1536, 768, 64, false, 3), 144);
    assert_eq!(r2(1536, 768, 128, true, 4), 144);
    assert_eq!(r2(2304, 768, 64, true, 5), 216);
    assert_eq!(r2(2304, 768, 192, false, 6), 216);
    assert_eq!(r2(2304, 3072, 64, true, 7), 864);
}

/// The constant buffer: exactly `cbuf_rs`'s, plus `tiles_x` (u32) at 0x740 and `tiles` (u32) at 0x744.
#[test]
fn t391b_cbuf_is_rs_plus_tiles() {
    let mut sim = Sim::new();
    let args = setup(&mut sim, 2304, 768, 128, true, 8);
    let rs = s9::cbuf_rs(&V9N_NT_RS, &args).unwrap();
    let pp = s9::cbuf_rs_pp(&args).unwrap();
    assert_eq!(pp[..s9::TILES_X_AT], rs[..s9::TILES_X_AT]);
    assert_eq!(pp[s9::TILES_X_AT..s9::TILES_X_AT + 4], 12u32.to_le_bytes());
    assert_eq!(pp[s9::TILES_AT..s9::TILES_AT + 4], 216u32.to_le_bytes());
    assert_eq!(pp[s9::TILES_AT + 4..], rs[s9::TILES_AT + 4..]);
    assert!(rs[s9::TILES_X_AT..s9::TILES_AT + 4].iter().all(|b| *b == 0));
    assert_eq!(s9::TILES_X_AT, tc::PUSH_BASE + 0x40);
    assert_eq!(s9::TILES_AT, tc::PUSH_BASE + 0x44);
    assert_eq!(s9::PP_GRID, 144);
    assert_eq!(s9::PP_GRID, gpu_sim::cmdproc::MM_S8_PP_GRID);
    // at most 6 rounds: 864 tiles fit, 882 stay on _rs
    assert_eq!(s9::PP_ROUNDS * s9::PP_GRID, 864);
    let mut big = args;
    (big.mm.m, big.mm.n) = (2304, 3072);
    assert_eq!(s9::tiles_pp(&big), Some(864));
    big.mm.n = 64 * 49;
    assert!(s9::cbuf_rs(&V9N_NT_RS, &big).is_some());
    assert!(s9::tiles_pp(&big).is_none());
    assert!(s9::cbuf_rs_pp(&big).is_none());
    assert!(s9::grid_pp(&big).is_none());
}

#[test]
fn t391c_refusals_write_nothing() {
    let mut sim = Sim::new();
    let args = setup(&mut sim, 2304, 768, 64, true, 9);
    let q = V9N_NT_RS_PP;
    let words = 2304 * 768;
    // the driver side: whatever fits_rs refuses, cbuf_rs_pp / grid_pp refuse
    for f in [
        |a: &mut RsArgs| a.mm.m = 100,
        |a: &mut RsArgs| a.mm.n = 96,
        |a: &mut RsArgs| a.sa = 0,
        |a: &mut RsArgs| a.sb = SB + 4,
        |a: &mut RsArgs| a.mm.flags = tc::BIAS,
    ] {
        let mut bad = args;
        f(&mut bad);
        assert!(s9::cbuf_rs_pp(&bad).is_none());
        assert!(s9::grid_pp(&bad).is_none());
    }
    // the program side: today's exact grid, a grid of 143 or 145, wrong tile words, scales missing, a wrong block
    let good = s9::cbuf_rs_pp(&args).unwrap();
    let g = s9::grid_pp(&args).unwrap();
    let mut tiles_x = good;
    tiles_x[s9::TILES_X_AT..s9::TILES_X_AT + 4].copy_from_slice(&6u32.to_le_bytes());
    let mut tiles = good;
    tiles[s9::TILES_AT..s9::TILES_AT + 4].copy_from_slice(&215u32.to_le_bytes());
    let mut no_sa = good;
    no_sa[s9::SA_AT..s9::SA_AT + 8].copy_from_slice(&0u64.to_le_bytes());
    let cases: [(&[u8], [u32; 3], [u32; 3]); 7] = [
        (&good, V9N_NT_RS.grid(&args.mm), q.block()),
        (&good, [143, 1, 1], q.block()),
        (&good, [145, 1, 1], q.block()),
        (&tiles_x, g, q.block()),
        (&tiles, g, q.block()),
        (&no_sa, g, q.block()),
        (&good, g, [256, 1, 1]),
    ];
    for (i, (cb, grid, block)) in cases.iter().enumerate() {
        sim.fill_c(words);
        assert!(sim.launch(&q, cb, *grid, *block).is_err(), "case {i}");
        assert!(sim.c_bits(words).iter().all(|&w| w == FILL), "case {i}");
    }
    // a product with fewer tiles than 144 must run on exactly its tiles, not on 144 blocks
    let small = setup(&mut sim, 256, 192, 64, false, 10);
    sim.fill_c(256 * 192);
    assert!(
        sim.launch(&q, &s9::cbuf_rs_pp(&small).unwrap(), [144, 1, 1], q.block())
            .is_err()
    );
    assert!(sim.c_bits(256 * 192).iter().all(|&w| w == FILL));
}

/// R1 (binary side): the program is the compiled one, differs from every other `mm_s8_v9*` program, and keeps
/// `_rs`'s block and shared memory; the register count is the NAK listing's and 3 blocks per SM still fit (the 144).
#[test]
fn t391d_program_is_the_compiled_one() {
    let hex: String = nvidia_ga104::sha256::digest(V9N_NT_RS_PP.code)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(hex, V9N_NT_RS_PP.sha256);
    assert_eq!(V9N_NT_RS_PP.code.len() % 16, 0);
    for p in [
        s9::V9N_NT_RS,
        s9::V9N_NT_RS_RES,
        s9::V9N_NT_RS_GELUF,
        s9::V9N_NT_RS_GELU,
        s9::V9N_NT_RS_NS,
    ] {
        assert_ne!(p.code, V9N_NT_RS_PP.code, "{}", p.name);
    }
    for p in s9::PF_PROGRAMS {
        assert_ne!(p.code, V9N_NT_RS_PP.code, "{}", p.name);
    }
    // R1 predicted at most 128 registers: NAK gives 160 (RATAT). What the 144 blocks need still holds: 3 blocks per SM,
    // as `_rs` (shared memory sets it at the 100 KiB step: 3 × 30 KiB; registers allow 3 × 20 480 of 65 536).
    assert_eq!(V9N_NT_RS_PP.registers, 160);
    let kr = |x: &Program| Kernel {
        name: x.name,
        threads: x.block()[0],
        registers: x.registers,
        shared_bytes: x.shared().bytes,
    };
    let fit = |x: &Program| {
        blocks_per_sm(&SM86, &kr(x), SM_CONFIG_STEP_100K, Reserve::OneKib)
            .unwrap()
            .blocks
    };
    assert_eq!(fit(&V9N_NT_RS_PP), 3);
    assert_eq!(fit(&V9N_NT_RS_PP), fit(&V9N_NT_RS));
    assert_eq!(
        blocks_without_shared(&SM86, &kr(&V9N_NT_RS_PP))
            .unwrap()
            .blocks,
        3
    );
    assert_eq!(s9::PP_GRID, 48 * 3);
    assert_eq!(V9N_NT_RS_PP.shared(), V9N_NT_RS.shared());
    assert_eq!(V9N_NT_RS_PP.block(), V9N_NT_RS.block());
    const { assert!(V9N_NT_RS_PP.narrow) };
    assert!(s9::pf_of(&V9N_NT_RS_PP).is_none());
}
