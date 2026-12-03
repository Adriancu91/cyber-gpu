//! T363 (C-168 v10 phase F4h, `docs/C-168_V10_F16_PROPUNERE.md` §38, prediction H3), SIMULARE: `xent_r3` — `xent_r`
//! without per-value conditions for rows of exactly 16 384 values, the `xent_o16` loop for shorter rows — launched
//! through our pushbuffer + QMD in the command-processor model; the programs run on the CPU
//! (`gpu_sim::cmdproc::*_on_cpu`). Verdicts **bit for bit** against `xent_o16` (F4e) and `xent_r` (F4f): the loss and
//! the f16 copy; the `dlogits` f32 area left untouched; outside the copy nothing written; a row longer than 16 384
//! values refused with nothing written. The model follows the result, not the registers (which path the program takes
//! is seen in its listing). Nothing here runs on the RTX 3070 Ti.

use gpu_sim::cmdproc::{
    CommandProcessor, F16_COPY_NEEDS, XENT_NEEDS, XENT_R3_NEEDS, f16_copy_on_cpu, xent_h16_on_cpu,
    xent_o16_on_cpu, xent_on_cpu, xent_r_on_cpu, xent_r3_on_cpu,
};
use nvidia_ga104::f16_copy as fc;
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::qmd::{ComputeQmd, SM_CONFIG_STEP_100K, SharedMemory};
use nvidia_ga104::xent as xe;
use nvidia_ga104::xent_h16 as xh;
use nvidia_ga104::xent_o16 as xo;
use nvidia_ga104::xent_r as xr;
use nvidia_ga104::xent_r3 as x3;
use nvidia_rm570::regs::clc7c0 as c;

const CBUF: u64 = 0x20_0000;
const CBUF_SIZE: usize = 0x800; // f16_copy reads its constants at 0x700
const SEM: u64 = 0x30_0000;
const QMD: u64 = 0x70_0000;
const PUSH: u64 = 0x71_0000;
const P_X: u64 = 0x10_0000;
const P_XH: u64 = 0x11_0000;
const P_FC: u64 = 0x12_0000;
const P_XO: u64 = 0x13_0000;
const P_XR: u64 = 0x14_0000;
const P_X3: u64 = 0x15_0000;
const Z: u64 = 0x100_0000; // logits
const TG: u64 = 0x180_0000; // targets
const D2: u64 = 0x300_0000; // xent_h16's dlogits
const L2: u64 = 0x380_0000; // xent_h16's loss
const H: u64 = 0x400_0000; // xent_h16's copy
const HREF: u64 = 0x500_0000; // f16_copy's copy (F4c-a's road)
const D3: u64 = 0x600_0000; // the dlogits field of xent_o16's cbuf (must stay untouched)
const L3: u64 = 0x680_0000; // xent_o16's loss
const H3: u64 = 0x700_0000; // xent_o16's copy
const D4: u64 = 0x780_0000; // the dlogits field of xent_r3's cbuf (must stay untouched)
const L4: u64 = 0x800_0000; // xent_r3's loss
const H4: u64 = 0x880_0000; // xent_r3's copy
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
        cp.register_program_with_needs(xo::XENT_O16, xent_o16_on_cpu, XENT_NEEDS);
        cp.register_program_with_needs(xr::XENT_R, xent_r_on_cpu, XENT_NEEDS);
        cp.register_program_with_needs(x3::XENT_R3, xent_r3_on_cpu, XENT_R3_NEEDS);
        for (va, code) in [
            (P_X, xe::XENT),
            (P_XH, xh::XENT_H16),
            (P_FC, fc::F16_COPY),
            (P_XO, xo::XENT_O16),
            (P_XR, xr::XENT_R),
            (P_X3, x3::XENT_R3),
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

    #[allow(dead_code)]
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

    #[allow(dead_code)]
    fn xent_h16_raw(&mut self, cb: &[u8], grid: [u32; 3]) -> Result<(), gpu_core::error::GpuError> {
        self.launch(P_XH, xh::REGISTERS, &xh::SHARED, cb, grid)
    }

    fn xent_o16_raw(&mut self, cb: &[u8], grid: [u32; 3]) -> Result<(), gpu_core::error::GpuError> {
        self.launch(P_XO, xo::REGISTERS, &xo::SHARED, cb, grid)
    }

    fn xent_r_raw(&mut self, cb: &[u8], grid: [u32; 3]) -> Result<(), gpu_core::error::GpuError> {
        self.launch(P_XR, xr::REGISTERS, &xr::SHARED, cb, grid)
    }

    fn xent_r3_raw(&mut self, cb: &[u8], grid: [u32; 3]) -> Result<(), gpu_core::error::GpuError> {
        self.launch(P_X3, x3::REGISTERS, &x3::SHARED, cb, grid)
    }

    #[allow(dead_code)]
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
    sim.cp.mem.write(H3, &vec![FILL; 2 * n + 4096]);
    sim.cp.mem.write(D3, &vec![FILL; 4 * n + 4096]);
    sim.cp.mem.write(H4, &vec![FILL; 2 * n + 4096]);
    sim.cp.mem.write(D4, &vec![FILL; 4 * n + 4096]);
    sim
}

/// H3: `xent_r3` against `xent_o16` and `xent_r` on the same logits: the loss and the copy **bit for bit**; the f32
/// `dlogits` area named in `xent_r3`'s cbuf still [`FILL`]; after the copy nothing written. Returns how many copy
/// numbers are f16 subnormals.
fn same_bits_case(rows: u32, v: u32, scale: f32, seed: u64, bad_row: Option<u32>) -> usize {
    let n = (rows * v) as usize;
    let mut sim = setup(rows, v, seed, bad_row);
    let a = xh::Args {
        xent: xargs(rows, v, scale, D2, L2),
        dl16: H,
    };
    sim.xent_o16_raw(&a.cbuf().unwrap(), a.grid()).unwrap();
    let r: xr::Args = xh::Args {
        xent: xargs(rows, v, scale, D3, L3),
        dl16: H3,
    };
    sim.xent_r_raw(&xr::cbuf(&r).unwrap(), r.grid()).unwrap();
    let r3: x3::Args = xh::Args {
        xent: xargs(rows, v, scale, D4, L4),
        dl16: H4,
    };
    sim.xent_r3_raw(&x3::cbuf(&r3).unwrap(), r3.grid()).unwrap();
    let lo = sim.get(L2, rows as usize);
    assert_eq!(sim.get(L4, rows as usize), lo, "loss = xent_o16's");
    assert_eq!(sim.get(L3, rows as usize), lo, "loss = xent_r's");
    if let Some(b) = bad_row {
        assert!(sim.getf(L4, rows as usize)[b as usize].is_nan());
    }
    let h = sim.bytes(H, 2 * n);
    assert_eq!(sim.bytes(H4, 2 * n), h, "copy = xent_o16's");
    assert_eq!(sim.bytes(H3, 2 * n), h, "copy = xent_r's");
    assert!(
        sim.bytes(D4, 4 * n + 4096).iter().all(|b| *b == FILL),
        "dlogits f32 never written"
    );
    assert!(
        sim.bytes(H4 + 2 * n as u64, 4096)
            .iter()
            .all(|b| *b == FILL),
        "nothing written after the copy"
    );
    sim.bytes(H4, 2 * n)
        .chunks(2)
        .map(|p| u16::from_le_bytes([p[0], p[1]]))
        .filter(|h| h & 0x7c00 == 0 && h & 0x03ff != 0)
        .count()
}

#[test]
fn t363_h3_same_bits_as_xent_o16_and_xent_r() {
    let mut lines = Vec::new();
    for (rows, v, scale, seed, bad) in [
        (6u32, 16_384u32, 1.0f32 / 3072.0, 1u64, None),
        (3, 16_384, 1.0 / 16_384.0, 7, Some(1u32)),
        (8, 1000, 1.0 / 16_384.0, 2, None),
        (5, 301, 0.2, 3, Some(2u32)),
        (4, 300, 0.25, 6, None),
        (1, 37, 1.0, 4, None),
        (2, 16_383, 0.5, 9, None),
    ] {
        let sub = same_bits_case(rows, v, scale, seed, bad);
        if seed == 2 {
            assert!(sub > 100, "subnormals {sub}");
        }
        let path = if v == x3::MAX_V { "plin" } else { "bucla" };
        lines.push(format!("{rows}x{v} {path} ({sub} subnormale)"));
    }
    println!(
        "kt c363 H3 SIMULARE: xent_r3 = xent_r = xent_o16 bit cu bit (pierderea, copia f16), dY f32 neatins: {}",
        lines.join(", ")
    );
}

#[test]
fn t363_h3_longer_row_refused_nothing_written() {
    let (rows, v) = (1u32, x3::MAX_V + 1);
    let n = (rows * v) as usize;
    let a = xh::Args {
        xent: xargs(rows, v, 0.25, D4, L4),
        dl16: H4,
    };
    assert!(x3::cbuf(&a).is_err(), "lansatorul refuza");
    let ok = xh::Args {
        xent: xargs(rows, x3::MAX_V, 0.25, D4, L4),
        dl16: H4,
    };
    assert!(x3::cbuf(&ok).is_ok(), "16 384 incape");
    let mut sim = setup(rows, v, 8, None);
    sim.cp.mem.write(L4, &vec![FILL; 4 * rows as usize]);
    assert!(
        sim.xent_r3_raw(&a.cbuf().unwrap(), a.grid()).is_err(),
        "modelul refuza"
    );
    assert!(sim.bytes(H4, 2 * n).iter().all(|b| *b == FILL), "copia");
    assert!(sim.bytes(L4, 4).iter().all(|b| *b == FILL), "pierderea");
    println!("kt c363 H3: randul de 16 385 refuzat (lansator + model), nimic scris");
}

#[test]
fn t363_h3_grid_short_only_launched_rows() {
    let (rows, v) = (4u32, 16_384u32);
    let n = (rows * v) as usize;
    let mut sim = setup(rows, v, 5, None);
    let a = xh::Args {
        xent: xargs(rows, v, 0.25, D2, L2),
        dl16: H,
    };
    sim.xent_o16_raw(&a.cbuf().unwrap(), a.grid()).unwrap();
    let r = xh::Args {
        xent: xargs(rows, v, 0.25, D4, L4),
        dl16: H4,
    };
    sim.xent_r3_raw(&x3::cbuf(&r).unwrap(), [2, 1, 1]).unwrap();
    let half = n / 2;
    assert_eq!(sim.bytes(H4, 2 * half), sim.bytes(H, 2 * half));
    assert!(
        sim.bytes(H4 + 2 * half as u64, 2 * half)
            .iter()
            .all(|b| *b == FILL)
    );
}
