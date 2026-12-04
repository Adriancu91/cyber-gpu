//! T384 (C-169 §63, predicția M1, `docs/C-169_PAS_8BITI_PLAN.md` §63–§64), SIMULARE: the measuring program
//! `mm_s8_v9n_nt_rs_ns` (`-DNOSTORE`, D2 of the split probe `--mm-s8-desparte`) launched through our pushbuffer + QMD
//! in the command-processor model, the programs on the CPU (`gpu_sim::cmdproc::*_on_cpu`):
//! - with [`PROBE_SENTINEL`] it writes NOTHING in C (every word keeps the fill);
//! - with the sentinel = the bits of one value of `mm_s8_v9n_nt_rs`'s C it writes exactly the elements holding those
//!   bits, with `mm_s8_v9n_nt_rs`'s bits, and nothing else;
//! - everything `mm_s8_v9n_nt_rs` refuses is refused, with nothing written.
//!
//! Nothing here runs on the RTX 3070 Ti.

use gpu_sim::cmdproc::{
    CommandProcessor, MM_S8_V9N_RS_NEEDS, MM_S8_V9N_RS_NS_NEEDS, mm_s8_v9n_nt_rs_ns_on_cpu,
    mm_s8_v9n_nt_rs_on_cpu,
};
use nvidia_ga104::mm_s8_v9::{
    self as s9, PROBE_SENTINEL, Program, RsArgs, V9N_NT_RS, V9N_NT_RS_NS,
};
use nvidia_ga104::mm_tc as tc;
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::qmd::{ComputeQmd, SM_CONFIG_STEP_100K};
use nvidia_rm570::regs::clc7c0 as c;

const CBUF: u64 = 0x20_0000;
const SEM: u64 = 0x30_0000;
const QMD: u64 = 0x70_0000;
const PUSH: u64 = 0x71_0000;
const P_RS: u64 = 0x100_0000;
const P_NS: u64 = 0x140_0000;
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
            V9N_NT_RS_NS.code,
            mm_s8_v9n_nt_rs_ns_on_cpu,
            MM_S8_V9N_RS_NS_NEEDS,
        );
        cp.mem.write(P_RS, V9N_NT_RS.code);
        cp.mem.write(P_NS, V9N_NT_RS_NS.code);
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
        let va = if p.code == V9N_NT_RS_NS.code {
            P_NS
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

/// M1 on one shape: the reference C from `mm_s8_v9n_nt_rs`, then `_ns` with the probe sentinel (nothing written) and
/// with the bits of one value of C (exactly the elements holding them).
fn m1(m: u32, n: u32, k: u32, bias: bool, seed: u64) {
    let mut sim = Sim::new();
    let args = setup(&mut sim, m, n, k, bias, seed);
    let words = (m * n) as usize;
    let p = V9N_NT_RS;
    let q = V9N_NT_RS_NS;
    assert_eq!(p.grid(&args.mm), q.grid(&args.mm));

    sim.fill_c(words);
    sim.launch(
        &p,
        &s9::cbuf_rs(&p, &args).unwrap(),
        p.grid(&args.mm),
        p.block(),
    )
    .unwrap();
    let want = sim.c_bits(words);
    assert!(want.iter().all(|&w| w != FILL && w != PROBE_SENTINEL));

    // (1) the probe sentinel: C keeps the fill, word for word
    sim.fill_c(words);
    let cb = s9::cbuf_rs_ns(&args, PROBE_SENTINEL).unwrap();
    sim.launch(&q, &cb, q.grid(&args.mm), q.block()).unwrap();
    assert!(sim.c_bits(words).iter().all(|&w| w == FILL), "{m}x{n}x{k}");

    // (2) the sentinel = one value of C (without bias: 0.0, the zero row; with bias: an arbitrary element)
    let pick = if bias { want[words / 2 + 5] } else { 0 };
    let hits: Vec<usize> = (0..words).filter(|&i| want[i] == pick).collect();
    assert!(!hits.is_empty());
    if !bias {
        assert!(hits.len() >= n as usize, "the zero row");
    }
    sim.fill_c(words);
    let cb = s9::cbuf_rs_ns(&args, pick).unwrap();
    sim.launch(&q, &cb, q.grid(&args.mm), q.block()).unwrap();
    let got = sim.c_bits(words);
    for i in 0..words {
        let exp = if want[i] == pick { want[i] } else { FILL };
        assert_eq!(got[i], exp, "{m}x{n}x{k} element {i}");
    }
}

#[test]
fn t384a_no_store_small() {
    m1(128, 64, 64, false, 1);
    m1(128, 64, 64, true, 2);
}

#[test]
fn t384b_no_store_several_blocks_and_slices() {
    m1(256, 192, 192, false, 3);
    m1(256, 192, 192, true, 4);
}

#[test]
fn t384c_refusals_write_nothing() {
    let mut sim = Sim::new();
    let args = setup(&mut sim, 128, 64, 64, true, 5);
    let q = V9N_NT_RS_NS;
    let words = 128 * 64;
    // the driver side: whatever fits_rs refuses, cbuf_rs_ns refuses
    let mut bad = args;
    bad.mm.m = 100;
    assert!(s9::cbuf_rs_ns(&bad, PROBE_SENTINEL).is_none());
    let mut bad = args;
    bad.sa = 0;
    assert!(s9::cbuf_rs_ns(&bad, PROBE_SENTINEL).is_none());
    let mut bad = args;
    bad.sb = SB + 4;
    assert!(s9::cbuf_rs_ns(&bad, PROBE_SENTINEL).is_none());
    // the program side (a hand-made cbuf): scales missing, a wrong block → refused, C untouched even for a sentinel
    // that would match everything written
    let good = s9::cbuf_rs_ns(&args, 0).unwrap();
    let mut cb = good;
    cb[s9::SA_AT..s9::SA_AT + 8].copy_from_slice(&0u64.to_le_bytes());
    sim.fill_c(words);
    assert!(sim.launch(&q, &cb, q.grid(&args.mm), q.block()).is_err());
    assert!(sim.c_bits(words).iter().all(|&w| w == FILL));
    sim.fill_c(words);
    assert!(
        sim.launch(&q, &good, q.grid(&args.mm), [256, 1, 1])
            .is_err()
    );
    assert!(sim.c_bits(words).iter().all(|&w| w == FILL));
}

/// The constant buffer: exactly `cbuf_rs`'s, plus the sentinel (u32) at 0x740 and zero at 0x744.
#[test]
fn t384d_cbuf_is_rs_plus_sentinel() {
    let mut sim = Sim::new();
    let args = setup(&mut sim, 256, 128, 128, true, 6);
    let rs = s9::cbuf_rs(&V9N_NT_RS, &args).unwrap();
    let ns = s9::cbuf_rs_ns(&args, 0x1234_5678).unwrap();
    assert_eq!(ns[..s9::SENTINEL_AT], rs[..s9::SENTINEL_AT]);
    assert_eq!(
        ns[s9::SENTINEL_AT..s9::SENTINEL_AT + 4],
        0x1234_5678u32.to_le_bytes()
    );
    assert_eq!(ns[s9::SENTINEL_AT + 4..], rs[s9::SENTINEL_AT + 4..]);
    assert_eq!(s9::SENTINEL_AT, tc::PUSH_BASE + 0x40);
}

/// The measuring program is the compiled one, differs from every step program and keeps their QMD fields.
#[test]
fn t384e_program_is_the_compiled_one() {
    let hex: String = nvidia_ga104::sha256::digest(V9N_NT_RS_NS.code)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(hex, V9N_NT_RS_NS.sha256);
    assert_eq!(V9N_NT_RS_NS.code.len() % 16, 0);
    for p in [
        s9::V9N_NT_RS,
        s9::V9N_NT_RS_RES,
        s9::V9N_NT_RS_GELUF,
        s9::V9N_NT_RS_GELU,
    ] {
        assert_ne!(p.code, V9N_NT_RS_NS.code, "{}", p.name);
    }
    for p in s9::PF_PROGRAMS {
        assert_ne!(p.code, V9N_NT_RS_NS.code, "{}", p.name);
    }
    assert_eq!(V9N_NT_RS_NS.registers, V9N_NT_RS.registers);
    assert_eq!(V9N_NT_RS_NS.shared(), V9N_NT_RS.shared());
    assert_eq!(V9N_NT_RS_NS.block(), V9N_NT_RS.block());
    assert!(s9::pf_of(&V9N_NT_RS_NS).is_none());
}
