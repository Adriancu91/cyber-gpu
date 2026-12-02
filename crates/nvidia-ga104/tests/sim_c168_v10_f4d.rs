//! T345 (C-168 v10 phase F4d, `docs/C-168_V10_F16_PROPUNERE.md` §24, predictions X3 / X4), SIMULARE: `xent_h16` —
//! the cross-entropy launch that also writes the f16 copy of `dlogits` — launched through our pushbuffer + QMD in the
//! command-processor model; the programs run on the CPU (`gpu_sim::cmdproc::*_on_cpu`). Verdicts **bit for bit**:
//! the loss and `dlogits` against today's `xent`; the copy against `mm_tc_v10::to_f16(dlogits)` and against F4c-a's
//! road (`xent` + `f16_copy`); outside the `rows · v` numbers nothing is written. Nothing here runs on the RTX 3070 Ti.

use gpu_sim::cmdproc::{
    CommandProcessor, F16_COPY_NEEDS, XENT_NEEDS, f16_copy_on_cpu, xent_h16_on_cpu, xent_on_cpu,
};
use nvidia_ga104::f16_copy as fc;
use nvidia_ga104::mm_tc_v10 as v10;
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::qmd::{ComputeQmd, SM_CONFIG_STEP_100K, SharedMemory};
use nvidia_ga104::xent as xe;
use nvidia_ga104::xent_h16 as xh;
use nvidia_rm570::regs::clc7c0 as c;

const CBUF: u64 = 0x20_0000;
const CBUF_SIZE: usize = 0x800; // f16_copy reads its constants at 0x700
const SEM: u64 = 0x30_0000;
const QMD: u64 = 0x70_0000;
const PUSH: u64 = 0x71_0000;
const P_X: u64 = 0x10_0000;
const P_XH: u64 = 0x11_0000;
const P_FC: u64 = 0x12_0000;
const Z: u64 = 0x100_0000; // logits
const TG: u64 = 0x180_0000; // targets
const D: u64 = 0x200_0000; // xent's dlogits (the reference)
const L: u64 = 0x280_0000; // xent's loss
const D2: u64 = 0x300_0000; // xent_h16's dlogits
const L2: u64 = 0x380_0000; // xent_h16's loss
const H: u64 = 0x400_0000; // xent_h16's copy
const HREF: u64 = 0x500_0000; // f16_copy's copy (F4c-a's road)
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
        cp.register_program_with_needs(xe::XENT, xent_on_cpu, XENT_NEEDS);
        cp.register_program_with_needs(xh::XENT_H16, xent_h16_on_cpu, XENT_NEEDS);
        cp.register_program_with_needs(fc::F16_COPY, f16_copy_on_cpu, F16_COPY_NEEDS);
        for (va, code) in [(P_X, xe::XENT), (P_XH, xh::XENT_H16), (P_FC, fc::F16_COPY)] {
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

    fn xent(&mut self, a: &xe::Args) {
        self.launch(
            P_X,
            xe::REGISTERS,
            &xe::SHARED,
            &a.cbuf().unwrap(),
            a.grid(),
        )
        .unwrap();
    }

    fn xent_h16_raw(&mut self, cb: &[u8], grid: [u32; 3]) -> Result<(), gpu_core::error::GpuError> {
        self.launch(P_XH, xh::REGISTERS, &xh::SHARED, cb, grid)
    }

    fn copy(&mut self, a: &fc::Args) {
        self.launch(
            P_FC,
            fc::REGISTERS,
            &NO_SHARED,
            &a.cbuf().unwrap(),
            a.grid(),
        )
        .unwrap();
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

fn xargs(rows: u32, v: u32, scale: f32, d: u64, l: u64) -> xe::Args {
    xe::Args {
        logits: Z,
        targets: TG,
        dlogits: d,
        loss: l,
        rows,
        v,
        scale,
    }
}

/// Logits on very different scales per row (a sharp row, a flat one, a large one), targets in range except
/// `bad_row` (if any), whose target is `v` (the program's NaN loss, no one-hot). Fills the copies' areas.
fn setup(rows: u32, v: u32, seed: u64, bad_row: Option<u32>) -> Sim {
    let mut r = rng(seed);
    let mut sim = Sim::new();
    let n = (rows * v) as usize;
    let z: Vec<f32> = (0..n)
        .map(|i| r() * [0.5f32, 8.0, 30.0, 1e-3][(i / v as usize) % 4])
        .collect();
    let tg: Vec<u32> = (0..rows)
        .map(|row| {
            if Some(row) == bad_row {
                v
            } else {
                (row * 7919 + 13) % v
            }
        })
        .collect();
    sim.put(Z, &z);
    let raw: Vec<u8> = tg.iter().flat_map(|x| x.to_le_bytes()).collect();
    sim.cp.mem.write(TG, &raw);
    sim.cp.mem.write(H, &vec![FILL; 2 * n + 4096]);
    sim.cp.mem.write(HREF, &vec![FILL; 2 * n + 4096]);
    sim
}

/// X3: loss and dlogits = `xent` bit for bit; the copy = `to_f16(dlogits)`; when `n % 8 == 0`, also = `f16_copy`
/// after `xent` (F4c-a); the bytes after the copy still [`FILL`]. Returns how many copy numbers are f16 subnormals.
fn same_bits_case(rows: u32, v: u32, scale: f32, seed: u64, bad_row: Option<u32>) -> usize {
    let n = (rows * v) as usize;
    let mut sim = setup(rows, v, seed, bad_row);
    sim.xent(&xargs(rows, v, scale, D, L));
    let a = xh::Args {
        xent: xargs(rows, v, scale, D2, L2),
        dl16: H,
    };
    let cb = a.cbuf().unwrap();
    sim.xent_h16_raw(&cb, a.grid()).unwrap();
    assert_eq!(sim.get(D2, n), sim.get(D, n), "dlogits");
    assert_eq!(
        sim.get(L2, rows as usize),
        sim.get(L, rows as usize),
        "loss"
    );
    if let Some(b) = bad_row {
        assert!(sim.getf(L2, rows as usize)[b as usize].is_nan());
    }
    let d = sim.getf(D, n);
    let want = v10::to_f16(&d);
    assert_eq!(sim.bytes(H, 2 * n), want, "copy = to_f16(dlogits)");
    assert!(
        sim.bytes(H + 2 * n as u64, 4096).iter().all(|b| *b == FILL),
        "nothing written after the copy"
    );
    if n.is_multiple_of(8) {
        let ca = fc::Args {
            src: D,
            dst: HREF,
            n: n as u32,
        };
        sim.copy(&ca);
        assert_eq!(
            sim.bytes(H, 2 * n),
            sim.bytes(HREF, 2 * n),
            "= xent + f16_copy"
        );
    }
    want.chunks(2)
        .map(|p| u16::from_le_bytes([p[0], p[1]]))
        .filter(|h| h & 0x7c00 == 0 && h & 0x03ff != 0)
        .count()
}

#[test]
fn t345_x3_same_bits_as_xent_plus_copy() {
    // a small step's shape (v multiple of 256 and 8), the #513-like scale 1/rows (many f16 subnormals in dY)
    let sub = same_bits_case(16, 512, 1.0 / 16.0, 1, None);
    assert!(sub > 0, "the case should reach f16 subnormals");
    // the mean-loss scale of a big lot: most of dY under 2^-14
    let sub = same_bits_case(8, 1000, 1.0 / 16_384.0, 2, None);
    assert!(sub > 100, "subnormals {sub}");
    // v not a multiple of 256 nor of 8 (f16_copy could not take it), a row with the target outside
    same_bits_case(5, 301, 0.2, 3, Some(2));
    // one row, v < 256 (threads without a k)
    same_bits_case(1, 37, 1.0, 4, None);
}

#[test]
fn t345_x4_refusals_write_nothing() {
    let (rows, v) = (4u32, 300u32);
    let n = (rows * v) as usize;
    let good = xh::Args {
        xent: xargs(rows, v, 0.25, D2, L2),
        dl16: H,
    };
    let base = good.cbuf().unwrap();
    // dl16 over each input / output, missing, odd: Args says no, and the model refuses the raw cbuf
    for (at, why) in [
        (0u64, "lipsa"),
        (H + 1, "impara"),
        (Z + 8, "peste logits"),
        (TG, "peste tinte"),
        (D2 + 4 * n as u64 - 2, "peste dY"),
        (L2, "peste pierdere"),
    ] {
        let a = xh::Args { dl16: at, ..good };
        assert!(a.cbuf().is_none(), "{why}");
        let mut sim = setup(rows, v, 9, None);
        sim.cp.mem.write(D2, &vec![FILL; 4 * n]);
        sim.cp.mem.write(L2, &vec![FILL; 4 * rows as usize]);
        let mut cb = base;
        cb[xh::DL16_OFF..xh::DL16_OFF + 8].copy_from_slice(&at.to_le_bytes());
        assert!(sim.xent_h16_raw(&cb, good.grid()).is_err(), "{why}");
        assert!(sim.bytes(D2, 4 * n).iter().all(|b| *b == FILL), "{why}: dY");
        assert!(
            sim.bytes(L2, 4 * rows as usize).iter().all(|b| *b == FILL),
            "{why}: loss"
        );
        assert!(
            sim.bytes(H, 2 * n).iter().all(|b| *b == FILL),
            "{why}: copy"
        );
    }
}

#[test]
fn t345_x3_grid_short_only_launched_rows() {
    // grid x = 2 of 4 rows: only rows 0..2 written, in f32 and in f16 (as the program: one block per row)
    let (rows, v) = (4u32, 256u32);
    let n = (rows * v) as usize;
    let mut sim = setup(rows, v, 5, None);
    sim.cp.mem.write(D2, &vec![FILL; 4 * n]);
    let a = xh::Args {
        xent: xargs(rows, v, 0.25, D2, L2),
        dl16: H,
    };
    sim.xent_h16_raw(&a.cbuf().unwrap(), [2, 1, 1]).unwrap();
    let half = n / 2;
    assert_eq!(sim.bytes(H, 2 * half), v10::to_f16(&sim.getf(D2, half)));
    assert!(
        sim.bytes(H + 2 * half as u64, 2 * half)
            .iter()
            .all(|b| *b == FILL)
    );
    assert!(
        sim.bytes(D2 + 4 * half as u64, 4 * half)
            .iter()
            .all(|b| *b == FILL)
    );
}
