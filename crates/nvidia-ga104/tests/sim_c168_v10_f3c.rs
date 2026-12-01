//! T335 (C-168 v10 phase F3c, `docs/C-168_V10_F16_PROPUNERE.md` §18, predictions L3 / L4), SIMULARE: `opt_step_h16`
//! — the optimizer step that also writes the f16 copies of the weights' pieces a table names — launched through our
//! pushbuffer + QMD in the command-processor model; the programs run on the CPU (`gpu_sim::cmdproc::*_on_cpu`).
//! Verdicts **bit for bit**: w, m, v against today's `opt_step`; the copies against `mm_tc_v10::to_f16(w_new)` and
//! against F3b's road (`opt_step` + `f16_copy`); outside the pieces nothing is written. Nothing here runs on the
//! RTX 3070 Ti.

use gpu_sim::cmdproc::{
    CommandProcessor, F16_COPY_NEEDS, f16_copy_on_cpu, opt_step_h16_on_cpu, opt_step_on_cpu,
};
use nvidia_ga104::f16_copy as fc;
use nvidia_ga104::mm_tc_v10 as v10;
use nvidia_ga104::opt_step as os;
use nvidia_ga104::opt_step_h16::{self as oh, Entry};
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
const H: u64 = 0x800_0000; // opt_step_h16's copies
const HREF: u64 = 0x900_0000; // f16_copy's copies (F3b's road)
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
        cp.register_program_with_needs(fc::F16_COPY, f16_copy_on_cpu, F16_COPY_NEEDS);
        for (va, code) in [
            (P_OPT, os::OPT_STEP),
            (P_OPTH, oh::OPT_STEP_H16),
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

/// L3: w, m, v = `opt_step` bit for bit; each copy = `to_f16(w_new[lo..hi])` = `f16_copy` after `opt_step` (F3b);
/// the bytes of the copies' area outside the pieces still [`FILL`].
fn same_bits_case(n: u32, pieces: &[(u32, u32)], adam: bool, seed: u64) {
    let nu = n as usize;
    let mut sim = setup(nu, seed);
    sim.opt(&step(W, M, V, n, adam));
    let es = entries(pieces, H);
    let a = oh::Args {
        step: step(W2, M2, V2, n, adam),
        tab: TAB,
        entries: es.clone(),
    };
    sim.opt_h16(&a);
    assert_eq!(sim.get(W2, nu), sim.get(W, nu), "w");
    assert_eq!(sim.get(M2, nu), sim.get(M, nu), "m");
    assert_eq!(sim.get(V2, nu), sim.get(V, nu), "v");
    let w = sim.getf(W, nu);
    // F3b's road: f16_copy on the reference weights (pieces f16_copy takes: n % 8, src at 16 bytes)
    for e in &es {
        let lo = e.lo as usize;
        let hi = e.hi as usize;
        let got = sim.bytes(e.dst, 2 * (hi - lo));
        assert_eq!(got, v10::to_f16(&w[lo..hi]), "copia {lo}..{hi}");
        if (hi - lo).is_multiple_of(8) && lo.is_multiple_of(4) {
            let f = fc::Args {
                src: W + 4 * lo as u64,
                dst: HREF + (e.dst - H),
                n: (hi - lo) as u32,
            };
            sim.launch(
                P_FC,
                fc::REGISTERS,
                &fc::SHARED,
                &f.cbuf().unwrap(),
                f.grid(),
            )
            .unwrap();
            assert_eq!(sim.bytes(f.dst, 2 * (hi - lo)), got, "f16_copy {lo}..{hi}");
        }
    }
    // the gaps between the copies (the 256-byte alignment) and after the last one were not written
    let end = es.last().map_or(H, |e| e.dst + e.bytes());
    let area = sim.bytes(H, (end - H) as usize + 512);
    let mut covered = vec![false; area.len()];
    for e in &es {
        let o = (e.dst - H) as usize;
        covered[o..o + e.bytes() as usize].fill(true);
    }
    for (i, b) in area.iter().enumerate() {
        if !covered[i] {
            assert_eq!(*b, FILL, "scris in afara bucatilor la +{i}");
        }
    }
    // the edges really went through
    let h = sim.bytes(es[0].dst, 2 * 24);
    let h: Vec<u16> = h
        .chunks(2)
        .map(|p| u16::from_le_bytes([p[0], p[1]]))
        .collect();
    if es[0].lo == 0 && adam {
        assert!(h.iter().any(|v| v & 0x7fff == 0x7c00), "fara infinit");
    }
    eprintln!(
        "T335 n {n}, {} bucati, {}: opt_step_h16 = opt_step + to_f16(w) = opt_step + f16_copy, bit cu bit (SIMULARE)",
        es.len(),
        if adam { "AdamW" } else { "SGD" }
    );
}

#[test]
fn t335a_adamw_pieces_like_513() {
    // the token table first, then a layer's W_qkv after its two LayerNorm vectors, as #513's flat buffer (scaled)
    same_bits_case(
        65_536,
        &[
            (0, 16_384),
            (17_920, 17_920 + 9_216),
            (40_000, 40_000 + 9_216),
        ],
        true,
        0x5eed_0335,
    );
}

#[test]
fn t335b_sgd_and_odd_pieces() {
    same_bits_case(
        10_000,
        &[(0, 24), (25, 1_001), (1_001, 1_003), (9_000, 10_000)],
        false,
        0x5eed_335b,
    );
    same_bits_case(10_000, &[(4_999, 5_000)], true, 0x5eed_335c);
}

/// L3: no entries = `opt_step` exactly, nothing copied; a short grid converts only the launched threads.
#[test]
fn t335c_empty_table_and_short_grid() {
    let n = 4_096u32;
    let mut sim = setup(n as usize, 0x5eed_335d);
    sim.opt(&step(W, M, V, n, true));
    let a = oh::Args {
        step: step(W2, M2, V2, n, true),
        tab: 0,
        entries: Vec::new(),
    };
    let cb = a.cbuf().unwrap();
    sim.opt_h16_raw(&cb, &[], a.grid()).unwrap();
    assert_eq!(sim.get(W2, 4096), sim.get(W, 4096));
    assert_eq!(sim.get(M2, 4096), sim.get(M, 4096));
    assert!(sim.bytes(H, 8192).iter().all(|b| *b == FILL));

    // a grid of 3 blocks over n = 1 000 (as the board: threads ≥ 768 never run) — only i < 768 copied
    let mut sim = setup(1_000, 0x5eed_335e);
    let es = vec![Entry {
        lo: 700,
        hi: 900,
        dst: H,
    }];
    let a = oh::Args {
        step: step(W2, M2, V2, 1_000, true),
        tab: TAB,
        entries: es.clone(),
    };
    let mut ref_ = setup(1_000, 0x5eed_335e);
    ref_.opt(&step(W, M, V, 768, true));
    sim.opt_h16_raw(&a.cbuf().unwrap(), &es, [3, 1, 1]).unwrap();
    assert_eq!(sim.get(W2, 1_000)[..768], ref_.get(W, 768)[..]);
    let w = ref_.getf(W, 768);
    assert_eq!(sim.bytes(H, 2 * 68), v10::to_f16(&w[700..768]));
    assert!(sim.bytes(H + 2 * 68, 2 * 132).iter().all(|b| *b == FILL));
    eprintln!("T335c: tabel gol = opt_step; grila scurta = doar firele lansate (SIMULARE)");
}

/// L4: refused launches write nothing (w, m, v, the copies), and `Args` refuses the same before any cbuf.
#[test]
fn t335d_refusals_write_nothing() {
    let n = 2_048u32;
    let good = entries(&[(0, 512), (1_024, 1_536)], H);
    let base = oh::Args {
        step: step(W2, M2, V2, n, true),
        tab: TAB,
        entries: good.clone(),
    };
    assert!(base.fits());
    let mut cases: Vec<(&str, Vec<Entry>)> = Vec::new();
    let mut e = good.clone();
    e.swap(0, 1);
    cases.push(("nesortat", e));
    let mut e = good.clone();
    e[1].lo = 400;
    cases.push(("suprapus", e));
    let mut e = good.clone();
    e[0].dst += 1;
    cases.push(("dst impar", e));
    let mut e = good.clone();
    e[1].dst = W2 + 64;
    cases.push(("peste w", e));
    let mut e = good.clone();
    e[0].dst = M2;
    cases.push(("peste m", e));
    let mut e = good.clone();
    e[0].dst = TAB - 64;
    cases.push(("peste tabel", e));
    let mut e = good.clone();
    e[1].dst = e[0].dst + 2;
    cases.push(("peste alta copie", e));
    let e: Vec<Entry> = (0..65)
        .map(|k| Entry {
            lo: 16 * k,
            hi: 16 * k + 8,
            dst: H + 64 * u64::from(k),
        })
        .collect();
    cases.push(("65 de intrari", e));
    for (why, es) in cases {
        let a = oh::Args {
            entries: es.clone(),
            ..base.clone()
        };
        assert!(!a.fits(), "{why}: Args a trecut");
        // the raw cbuf: the good one with this table's length
        let mut cb = base.cbuf().unwrap().to_vec();
        cb[oh::NR_OFF..oh::NR_OFF + 4].copy_from_slice(&(es.len() as u32).to_le_bytes());
        let mut sim = setup(n as usize, 0x5eed_335f);
        let before = (sim.get(W2, 2048), sim.get(M2, 2048), sim.get(V2, 2048));
        assert!(
            sim.opt_h16_raw(&cb, &es, base.grid()).is_err(),
            "{why}: modelul a rulat"
        );
        assert_eq!(
            (sim.get(W2, 2048), sim.get(M2, 2048), sim.get(V2, 2048)),
            before,
            "{why}"
        );
        assert!(
            sim.bytes(H, 8192).iter().all(|b| *b == FILL),
            "{why}: copie scrisa"
        );
    }
    // a table at 8 bytes
    let mut cb = base.cbuf().unwrap().to_vec();
    cb[oh::TAB_OFF..oh::TAB_OFF + 8].copy_from_slice(&(TAB + 8).to_le_bytes());
    let mut sim = setup(n as usize, 0x5eed_3360);
    sim.cp.mem.write(TAB + 8, &oh::table_bytes(&good));
    assert!(
        sim.launch(P_OPTH, oh::REGISTERS, &NO_SHARED, &cb, base.grid())
            .is_err()
    );
    assert!(sim.bytes(H, 4096).iter().all(|b| *b == FILL));
    eprintln!("T335d: 9 refuzuri, nimic scris (SIMULARE)");
}
