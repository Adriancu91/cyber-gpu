//! T356 (C-168 v10 phase F3e, `docs/C-168_V10_F16_PROPUNERE.md` §32, predictions Z3 / Z4), SIMULARE:
//! `opt_step_h16_v2` — `opt_step_h16` with the table read once per warp (a vote) instead of walked entry by entry —
//! launched through our pushbuffer + QMD in the command-processor model; the programs run on the CPU
//! (`gpu_sim::cmdproc::*_on_cpu`). Verdicts **bit for bit** against `opt_step_h16` (v1, F3c, itself = `opt_step` +
//! `f16_copy`): w, m, v, the copies and every byte of the copies' area. Nothing here runs on the RTX 3070 Ti.

use gpu_sim::cmdproc::{
    CommandProcessor, F16_COPY_NEEDS, f16_copy_on_cpu, opt_step_h16_on_cpu, opt_step_h16_v2_on_cpu,
    opt_step_on_cpu,
};
use nvidia_ga104::f16_copy as fc;
use nvidia_ga104::mm_tc_v10 as v10;
use nvidia_ga104::opt_step as os;
use nvidia_ga104::opt_step_h16::{self as oh, Entry};
use nvidia_ga104::opt_step_h16_v2 as oh2;
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::qmd::{ComputeQmd, SM_CONFIG_STEP_100K, SharedMemory};
use nvidia_rm570::regs::clc7c0 as c;

const CBUF: u64 = 0x20_0000;
const CBUF_SIZE: usize = 0x800; // f16_copy reads its constants at 0x700
const SEM: u64 = 0x30_0000;
const QMD: u64 = 0x70_0000;
const PUSH: u64 = 0x71_0000;
const P_OPT: u64 = 0x10_0000;
const P_OPTH: u64 = 0x11_0000;
const P_FC: u64 = 0x12_0000;
const P_OPTH2: u64 = 0x15_0000;
const TAB: u64 = 0x13_0000;
const COEF: u64 = 0x14_0000;
// two sets of g, w, m, v (the reference and the one under test), 16 MiB apart; the copies
const G: u64 = 0x100_0000;
const W: u64 = 0x200_0000;
const M: u64 = 0x300_0000;
const V: u64 = 0x400_0000;
const W2: u64 = 0x500_0000;
const M2: u64 = 0x600_0000;
const V2: u64 = 0x700_0000;
const H: u64 = 0x800_0000; // opt_step_h16's copies (v1)
const HREF: u64 = 0x900_0000; // opt_step_h16_v2's copies, at the same offsets
const FILL: u8 = 0xab;

const NO_SHARED: SharedMemory = SharedMemory {
    bytes: 0,
    max_bytes: nvidia_ga104::qmd::MAX_SHARED_BYTES,
    barriers: 0,
};

struct Sim {
    cp: CommandProcessor,
    launches: u32,
}

impl Sim {
    fn new() -> Sim {
        let mut cp = CommandProcessor::new();
        cp.register_program(os::OPT_STEP, opt_step_on_cpu);
        cp.register_program(oh::OPT_STEP_H16, opt_step_h16_on_cpu);
        cp.register_program(oh2::OPT_STEP_H16_V2, opt_step_h16_v2_on_cpu);
        cp.register_program_with_needs(fc::F16_COPY, f16_copy_on_cpu, F16_COPY_NEEDS);
        for (va, code) in [
            (P_OPT, os::OPT_STEP),
            (P_OPTH, oh::OPT_STEP_H16),
            (P_OPTH2, oh2::OPT_STEP_H16_V2),
            (P_FC, fc::F16_COPY),
        ] {
            cp.mem.write(va, code);
        }
        Sim { cp, launches: 0 }
    }

    fn put(&mut self, va: u64, v: &[f32]) {
        let raw: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.cp.mem.write(va, &raw);
    }

    fn get(&self, va: u64, n: usize) -> Vec<u32> {
        let mut raw = vec![0u8; 4 * n];
        self.cp.mem.read(va, &mut raw).unwrap();
        raw.chunks(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
            .collect()
    }

    #[allow(dead_code)]
    fn getf(&self, va: u64, n: usize) -> Vec<f32> {
        self.get(va, n).into_iter().map(f32::from_bits).collect()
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
    ) -> Result<(), gpu_core::error::GpuError> {
        self.launches += 1;
        let mut full = vec![0u8; CBUF_SIZE];
        full[..cb.len()].copy_from_slice(cb);
        self.cp.mem.write(CBUF, &full);
        self.cp.mem.write_u32(SEM, 0);
        let q = ComputeQmd {
            program_va: prog,
            registers,
            cbuf0_va: CBUF,
            cbuf0_size: CBUF_SIZE as u32,
            grid,
            block: [256, 1, 1],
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

    #[allow(dead_code)]
    fn opt(&mut self, a: &os::Args) {
        self.launch(
            P_OPT,
            os::REGISTERS,
            &NO_SHARED,
            &a.cbuf().unwrap(),
            a.grid(),
        )
        .unwrap();
    }

    /// `opt_step_h16` with the table written at [`TAB`] and a raw cbuf (so the refusals can bypass `Args::fits`).
    fn opt_h16_raw(
        &mut self,
        cb: &[u8],
        entries: &[Entry],
        grid: [u32; 3],
    ) -> Result<(), gpu_core::error::GpuError> {
        self.cp.mem.write(TAB, &oh::table_bytes(entries));
        self.launch(P_OPTH, oh::REGISTERS, &NO_SHARED, cb, grid)
    }

    /// `opt_step_h16_v2`, raw cbuf, the table at [`TAB`].
    fn opt_h16_v2_raw(
        &mut self,
        cb: &[u8],
        entries: &[Entry],
        grid: [u32; 3],
    ) -> Result<(), gpu_core::error::GpuError> {
        self.cp.mem.write(TAB, &oh::table_bytes(entries));
        self.launch(P_OPTH2, oh2::REGISTERS, &NO_SHARED, cb, grid)
    }

    #[allow(dead_code)]
    fn opt_h16(&mut self, a: &oh::Args) {
        assert_eq!(a.tab, TAB);
        let cb = a.cbuf().unwrap();
        self.opt_h16_raw(&cb, &a.entries, a.grid()).unwrap();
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

fn scalars(adam: bool, t: i32) -> [f32; 8] {
    if !adam {
        return [-0.05, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    }
    let (lr, wd, b1, b2, eps) = (3e-4f64, 0.1f64, 0.9f64, 0.95f64, 1e-8f64);
    [
        0.0,
        (1.0 - lr * wd) as f32,
        (1.0 - b1) as f32,
        b2 as f32,
        (1.0 - b2) as f32,
        (1.0 - b2.powi(t)).sqrt() as f32,
        (-lr / (1.0 - b1.powi(t))) as f32,
        eps as f32,
    ]
}

fn step(w: u64, m: u64, v: u64, n: u32, adam: bool) -> os::Args {
    os::Args {
        g: G,
        coef: COEF,
        w,
        m,
        v,
        n,
        mode: if adam { os::Mode::AdamW } else { os::Mode::Sgd },
        scalars: scalars(adam, 3),
    }
}

/// Fills both sets with the same numbers: weights on very different scales (some near f16's edges: ≥ 65 520,
/// subnormal f16, f32 subnormals, −0), gradients, moments; the clipping factor 0.75; the copies' area with [`FILL`].
fn setup(n: usize, seed: u64) -> Sim {
    let mut r = rng(seed);
    let mut sim = Sim::new();
    let mut w: Vec<f32> = (0..n)
        .map(|i| r() * [0.02f32, 1.0, 3e-5, 300.0][i % 4])
        .collect();
    w[3] = 65_519.0;
    w[7] = 70_000.0;
    w[11] = -0.0;
    w[13] = 1e-40;
    w[17] = 3.0e-7;
    w[19] = 65_504.0;
    let g: Vec<f32> = (0..n).map(|i| r() * [1e-3f32, 0.5, 2.0][i % 3]).collect();
    let m: Vec<f32> = (0..n).map(|_| r() * 1e-3).collect();
    let v: Vec<f32> = (0..n).map(|_| (r() * 1e-3).abs()).collect();
    sim.put(G, &g);
    sim.put(COEF, &[0.75]);
    for (a, x) in [(W, &w), (W2, &w), (M, &m), (M2, &m), (V, &v), (V2, &v)] {
        sim.put(a, x);
    }
    sim.cp.mem.write(H, &vec![FILL; 4 * n + 4096]);
    sim.cp.mem.write(HREF, &vec![FILL; 4 * n + 4096]);
    sim
}

/// The pieces of a run: (lo, hi) → copies laid out from `H` at 256 bytes, as `v10_step::plan` lays them.
fn entries(pieces: &[(u32, u32)], base: u64) -> Vec<Entry> {
    let mut at = base;
    pieces
        .iter()
        .map(|&(lo, hi)| {
            let e = Entry { lo, hi, dst: at };
            at = (at + e.bytes()).div_ceil(256) * 256;
            e
        })
        .collect()
}

/// Z3: v1 on (W, M, V) with copies from `H`, v2 on (W2, M2, V2) with the same copies from `HREF`; grid `grid`
/// (default: the step's). w, m, v equal bit for bit; the two copies' areas equal byte for byte (pieces and gaps).
fn same_as_v1(
    n: u32,
    pieces: &[(u32, u32)],
    adam: bool,
    seed: u64,
    grid: Option<[u32; 3]>,
) -> usize {
    let nu = n as usize;
    let mut sim = setup(nu, seed);
    let e1 = entries(pieces, H);
    let e2 = entries(pieces, HREF);
    let a1 = oh::Args {
        step: step(W, M, V, n, adam),
        tab: TAB,
        entries: e1.clone(),
    };
    let a2 = oh::Args {
        step: step(W2, M2, V2, n, adam),
        tab: TAB,
        entries: e2.clone(),
    };
    assert!(oh2::fits(&a2), "Z3: tabelul trebuie sa treaca v2");
    let g = grid.unwrap_or(a1.grid());
    sim.opt_h16_raw(&a1.cbuf().unwrap(), &e1, g).unwrap();
    sim.opt_h16_v2_raw(&oh2::cbuf(&a2).unwrap(), &e2, g)
        .unwrap();
    assert_eq!(sim.get(W2, nu), sim.get(W, nu), "w");
    assert_eq!(sim.get(M2, nu), sim.get(M, nu), "m");
    assert_eq!(sim.get(V2, nu), sim.get(V, nu), "v");
    let len = 4 * nu + 4096;
    let (x, y) = (sim.bytes(H, len), sim.bytes(HREF, len));
    assert_eq!(x, y, "Z3: copiile v2 = v1, octet cu octet (si golurile)");
    let written = x.iter().filter(|b| **b != FILL).count();
    assert!(pieces.is_empty() || written > 0, "nimic copiat");
    written
}

#[test]
fn t356a_adamw_pieces_like_513() {
    // T335a's pieces (all edges on 32), + one ending at n
    let k = same_as_v1(
        65_536,
        &[
            (0, 16_384),
            (17_920, 17_920 + 9_216),
            (40_000, 40_000 + 9_216),
        ],
        true,
        0x5eed_0356,
        None,
    );
    let k2 = same_as_v1(
        10_016,
        &[(32, 4_096), (9_984, 10_016)],
        true,
        0x5eed_356a,
        None,
    );
    eprintln!("T356a: v2 = v1 bit cu bit, AdamW, {k} + {k2} octeti de copii (SIMULARE)");
}

#[test]
fn t356b_sgd_hi_at_n_short_grid_32_entries() {
    // SGD, the last piece ends at n = 1 000 (not on 32)
    same_as_v1(
        1_000,
        &[(0, 64), (96, 128), (512, 1_000)],
        false,
        0x5eed_356b,
        None,
    );
    // a grid of 3 blocks over n = 1 000: only i < 768 run (the piece 512..1 000 is cut at 768)
    same_as_v1(
        1_000,
        &[(0, 64), (512, 1_000)],
        true,
        0x5eed_356c,
        Some([3, 1, 1]),
    );
    // 32 entries (every lane of a warp holds one), pieces of 32 and 64 with gaps
    let p: Vec<(u32, u32)> = (0..32u32)
        .map(|k| (96 * k, 96 * k + 32 + 32 * (k % 2)))
        .collect();
    same_as_v1(4_096, &p, true, 0x5eed_356d, None);
    // empty table = opt_step
    same_as_v1(2_048, &[], true, 0x5eed_356e, None);
    eprintln!(
        "T356b: SGD, hi = n, grila scurta, 32 de intrari, tabel gol: v2 = v1 bit cu bit (SIMULARE)"
    );
}

/// Z4: what v2 refuses on top of v1 (33 entries, an edge off 32 with hi ≠ n): `fits` says no, and the model writes
/// nothing (w, m, v, the copies).
#[test]
fn t356c_refusals_write_nothing() {
    let n = 4_096u32;
    let base = oh::Args {
        step: step(W2, M2, V2, n, true),
        tab: TAB,
        entries: entries(&[(0, 512), (1_024, 1_536)], HREF),
    };
    assert!(oh2::fits(&base));
    let many: Vec<(u32, u32)> = (0..33u32).map(|k| (96 * k, 96 * k + 32)).collect();
    let cases: Vec<(&str, Vec<Entry>)> = vec![
        ("33 de intrari", entries(&many, HREF)),
        ("lo pe 16", entries(&[(16, 512)], HREF)),
        ("hi pe 8, nu n", entries(&[(0, 520)], HREF)),
        (
            "a doua bucata in acelasi warp",
            entries(&[(0, 40), (48, 96)], HREF),
        ),
    ];
    for (why, es) in &cases {
        let a = oh::Args {
            entries: es.clone(),
            ..base.clone()
        };
        assert!(!oh2::fits(&a), "{why}: v2 a trecut");
        assert_eq!(oh2::cbuf(&a), None);
        let mut cb = base.cbuf().unwrap().to_vec();
        cb[oh::NR_OFF..oh::NR_OFF + 4].copy_from_slice(&(es.len() as u32).to_le_bytes());
        let mut sim = setup(n as usize, 0x5eed_356f);
        let before = (sim.get(W2, 4096), sim.get(M2, 4096), sim.get(V2, 4096));
        assert!(
            sim.opt_h16_v2_raw(&cb, es, base.grid()).is_err(),
            "{why}: modelul a rulat"
        );
        assert_eq!(
            (sim.get(W2, 4096), sim.get(M2, 4096), sim.get(V2, 4096)),
            before,
            "{why}"
        );
        assert!(
            sim.bytes(HREF, 16_384).iter().all(|b| *b == FILL),
            "{why}: copie scrisa"
        );
    }
    // and v1's own refusals stay (one example: unsorted)
    let mut e = base.entries.clone();
    e.swap(0, 1);
    let a = oh::Args {
        entries: e.clone(),
        ..base.clone()
    };
    assert!(!oh2::fits(&a));
    let mut sim = setup(n as usize, 0x5eed_3570);
    let cb = base.cbuf().unwrap();
    assert!(sim.opt_h16_v2_raw(&cb, &e, base.grid()).is_err());
    assert!(sim.bytes(HREF, 16_384).iter().all(|b| *b == FILL));
    eprintln!(
        "T356c: {} refuzuri noi + cele ale lui v1, nimic scris (SIMULARE)",
        cases.len()
    );
}

/// The vote really picks per warp: a model that took entry 0 for every warp (a lane mix-up) would write elsewhere —
/// checked here by hand on a table whose second piece starts in the 2nd warp of a block.
#[test]
fn t356d_vote_per_warp() {
    let n = 512u32;
    let mut sim = setup(n as usize, 0x5eed_3571);
    let es = entries(&[(0, 32), (32, 64), (480, 512)], HREF);
    let a = oh::Args {
        step: step(W2, M2, V2, n, true),
        tab: TAB,
        entries: es.clone(),
    };
    sim.opt_h16_v2_raw(&oh2::cbuf(&a).unwrap(), &es, a.grid())
        .unwrap();
    let w = sim.getf(W2, 512);
    for e in &es {
        let got = sim.bytes(e.dst, 2 * (e.hi - e.lo) as usize);
        assert_eq!(got, v10::to_f16(&w[e.lo as usize..e.hi as usize]));
    }
    eprintln!("T356d: fiecare warp isi alege bucata lui (SIMULARE)");
}
