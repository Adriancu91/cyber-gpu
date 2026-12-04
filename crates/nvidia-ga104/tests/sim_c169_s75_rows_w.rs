//! T397a–b (C-169 §75, `docs/C-169_PAS_8BITI_PLAN.md` §76), SIMULARE: the two row programs with ONE WARP PER ROW —
//! `ln_fwd_q8_w` (`tools/nak/ln_fwd_q8_w.comp`) and `q8_rows_w` (`tools/nak/q8_rows_w.comp`) — launched through our
//! pushbuffer + QMD in the command-processor model (blocks of 32 threads, grid = rows), next to today's `ln_fwd_q8` and
//! `q8_rows` (blocks of 256). The new programs run on the CPU LANE BY LANE (`gpu_sim::cmdproc::ln_fwd_q8_w_row`: the 8
//! chains of every lane, the butterflies, the sum of the 8 warp results in order, the packing of q through shuffles
//! with the source lane (4l + b) % 32 and register 4r + l / 8), the old ones as the old program sums. The verdict is
//! **bit for bit** (y, μ, rstd, q, s). Nothing here runs on the RTX 3070 Ti; the listings (V1) are judged in the note.

use gpu_sim::cmdproc::{
    CommandProcessor, LN_FWD_Q8_NEEDS, Q8_ROWS_NEEDS, ROWS_W_NEEDS, ln_fwd_q8_on_cpu,
    ln_fwd_q8_w_on_cpu, q8_rows_on_cpu, q8_rows_w_on_cpu,
};
use nvidia_ga104::ln_fwd as lf;
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::q8_step::{self as p8, ROWS, ROWS_W, RowsArgs};
use nvidia_ga104::qmd::{ComputeQmd, SM_CONFIG_STEP_100K, SharedMemory};
use nvidia_rm570::regs::clc7c0 as c;

const CBUF: u64 = 0x20_0000;
const SEM: u64 = 0x30_0000;
const QMD: u64 = 0x70_0000;
const PUSH: u64 = 0x71_0000;
const P_LN: u64 = 0x10_0000;
const P_LNW: u64 = 0x11_0000;
const P_ROWS: u64 = 0x12_0000;
const P_ROWSW: u64 = 0x13_0000;
const X: u64 = 0x100_0000;
const G: u64 = 0x200_0000;
const BT: u64 = 0x210_0000;
// outputs of the old program (…1) and of the new one (…2), each region 16 MiB apart
const Y1: u64 = 0x300_0000;
const MU1: u64 = 0x400_0000;
const RS1: u64 = 0x410_0000;
const Q1: u64 = 0x500_0000;
const S1: u64 = 0x600_0000;
const Y2: u64 = 0x700_0000;
const MU2: u64 = 0x800_0000;
const RS2: u64 = 0x810_0000;
const Q2: u64 = 0x900_0000;
const S2: u64 = 0xa00_0000;

struct Sim {
    cp: CommandProcessor,
    launches: u32,
}

impl Sim {
    fn new() -> Sim {
        let mut cp = CommandProcessor::new();
        cp.register_program_with_needs(lf::LN_FWD_Q8, ln_fwd_q8_on_cpu, LN_FWD_Q8_NEEDS);
        cp.register_program_with_needs(lf::LN_FWD_Q8_W, ln_fwd_q8_w_on_cpu, ROWS_W_NEEDS);
        cp.register_program_with_needs(ROWS.code, q8_rows_on_cpu, Q8_ROWS_NEEDS);
        cp.register_program_with_needs(ROWS_W.code, q8_rows_w_on_cpu, ROWS_W_NEEDS);
        for (va, code) in [
            (P_LN, lf::LN_FWD_Q8),
            (P_LNW, lf::LN_FWD_Q8_W),
            (P_ROWS, ROWS.code),
            (P_ROWSW, ROWS_W.code),
        ] {
            cp.mem.write(va, code);
        }
        Sim { cp, launches: 0 }
    }

    fn put(&mut self, va: u64, v: &[f32]) {
        let raw: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.cp.mem.write(va, &raw);
    }

    fn bytes(&self, va: u64, n: usize) -> Vec<u8> {
        let mut raw = vec![0u8; n];
        self.cp.mem.read(va, &mut raw).unwrap();
        raw
    }

    #[allow(clippy::too_many_arguments)]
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
            cbuf0_size: p8::CBUF_BYTES as u32,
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
}

fn q8_args(rows: u32, c: u32, new: bool) -> lf::Q8Args {
    let (y, mean, rstd, q, s) = if new {
        (Y2, MU2, RS2, Q2, S2)
    } else {
        (Y1, MU1, RS1, Q1, S1)
    };
    lf::Q8Args {
        ln: lf::Args {
            x: X,
            gamma: G,
            beta: BT,
            y,
            mean,
            rstd,
            rows,
            c,
            eps: 1e-5,
        },
        q,
        s,
    }
}

fn rnd(seed: u64) -> impl FnMut() -> f32 {
    let mut st = seed;
    move || {
        st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((st >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

/// Rows on very different scales, plus: row 1 constant (var = 0), row 2 one big value, row 3 subnormals and ±0,
/// row 4 one value per lane only in the last register.
fn case(rows: usize, c: usize, seed: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut r = rnd(seed);
    let mut x: Vec<f32> = (0..rows * c)
        .map(|i| {
            let row = i / c;
            r() * (0.01 * (1 + row % 7) as f32).powi(1 + (row % 3) as i32) * 1e3
                + 0.5 * (row % 5) as f32
        })
        .collect();
    if rows > 4 {
        x[c..2 * c].iter_mut().for_each(|v| *v = 3.25);
        x[2 * c + 7] = 4.0e4;
        for (k, v) in x[3 * c..4 * c].iter_mut().enumerate() {
            *v = match k % 4 {
                0 => f32::from_bits(1 + k as u32),
                1 => -0.0,
                2 => 0.0,
                _ => -f32::from_bits(0x0040_0000 + k as u32),
            };
        }
        for (k, v) in x[4 * c..5 * c].iter_mut().enumerate() {
            *v = if k >= c - 32 {
                (k % 32) as f32 - 15.5
            } else {
                0.0
            };
        }
    }
    let g = (0..c).map(|_| 1.0 + 0.3 * r()).collect();
    let b = (0..c).map(|_| 0.05 * r()).collect();
    (x, g, b)
}

/// V2 for `ln_fwd_q8_w`: = `ln_fwd_q8`, bit for bit, on rows × c.
fn ln_same(rows: usize, c: usize, seed: u64) {
    let (x, g, b) = case(rows, c, seed);
    let mut sim = Sim::new();
    sim.put(X, &x);
    sim.put(G, &g);
    sim.put(BT, &b);
    let old = q8_args(rows as u32, c as u32, false);
    let new = q8_args(rows as u32, c as u32, true);
    assert!(old.fits_w() && new.fits_w());
    assert_eq!(new.cbuf().unwrap()[..0x700], old.cbuf().unwrap()[..0x700]);
    sim.launch(
        P_LN,
        lf::Q8_REGISTERS,
        &lf::Q8_SHARED,
        &old.cbuf().unwrap(),
        old.grid(),
        lf::BLOCK,
    )
    .unwrap();
    sim.launch(
        P_LNW,
        lf::Q8W_REGISTERS,
        &lf::Q8W_SHARED,
        &new.cbuf().unwrap(),
        new.grid(),
        lf::Q8W_BLOCK,
    )
    .unwrap();
    let n = rows * c;
    for (what, a, b, len) in [
        ("y", Y1, Y2, 4 * n),
        ("mu", MU1, MU2, 4 * rows),
        ("rstd", RS1, RS2, 4 * rows),
        ("q", Q1, Q2, n),
        ("s", S1, S2, 4 * rows),
    ] {
        assert_eq!(sim.bytes(a, len), sim.bytes(b, len), "{rows}x{c}: {what}");
    }
    let q = sim.bytes(Q2, n);
    for row in 0..rows {
        let r = &q[row * c..(row + 1) * c];
        let zero = x[row * c..(row + 1) * c].iter().all(|v| *v == 3.25);
        assert!(
            zero || r.iter().any(|v| *v == 127 || *v == 0x81),
            "row {row}"
        );
    }
    eprintln!("T397a {rows}x{c}: ln_fwd_q8_w = ln_fwd_q8, bit for bit (SIMULARE)");
}

/// T397a (V2): the model width (64 × 768), the narrowest and the widest rows it takes (128, 1 024), a row count that
/// is not a multiple of 8 (the old plan's 8 rows per block; here one block per row) and 1 row.
#[test]
fn t397a_ln_fwd_q8_w_same_bits() {
    ln_same(64, 768, 0x5eed_0397);
    ln_same(32, 256, 0x5eed_0398);
    ln_same(16, 1024, 0x5eed_0399);
    ln_same(13, 128, 0x5eed_039a);
    ln_same(1, 768, 0x5eed_039b);
}

/// The lane model alone, against the old order, on many random rows (no launch): the argument T396c over 2 000 rows.
#[test]
fn t397a_lane_model_many_rows() {
    let mut r = rnd(0x0397_0397);
    for i in 0..2000usize {
        let c = 128 * (1 + i % 8);
        let scale = 10f32.powi((i % 9) as i32 - 4);
        let x: Vec<f32> = (0..c).map(|_| r() * scale + 0.1 * (i % 3) as f32).collect();
        let g: Vec<f32> = (0..c).map(|_| 1.0 + 0.5 * r()).collect();
        let b: Vec<f32> = (0..c).map(|_| 0.1 * r()).collect();
        let inv_c = 1.0 / c as f32;
        let (y0, m0, s0) = gpu_compute::layer::ln_fwd_gpu256(&x, &g, &b, inv_c, 1e-5);
        let o = gpu_compute::q8_step::quantize_rows_gpu_order(&y0, 1, c, 0).unwrap();
        let (y1, m1, s1, q1, sc1) = gpu_sim::cmdproc::ln_fwd_q8_w_row(&x, &g, &b, inv_c, 1e-5);
        let yb = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(yb(&y0), yb(&y1), "row {i} c {c}");
        assert_eq!(
            (m0.to_bits(), s0.to_bits()),
            (m1.to_bits(), s1.to_bits()),
            "row {i}"
        );
        assert_eq!(
            o.q.iter().map(|v| *v as u8).collect::<Vec<_>>(),
            q1,
            "row {i}"
        );
        assert_eq!(o.s[0].to_bits(), sc1.to_bits());
    }
}

/// V2 for `q8_rows_w`: = `q8_rows`, bit for bit, on rows × cols.
fn rows_same(rows: usize, cols: usize, seed: u64) {
    let mut r = rnd(seed);
    let mut x: Vec<f32> = (0..rows * cols)
        .map(|i| r() * 10f32.powi((i / cols % 7) as i32 - 3))
        .collect();
    if rows > 2 {
        x[cols..2 * cols].iter_mut().for_each(|v| *v = 0.0); // a zero row: s = 1
        x[2 * cols + cols - 1] = -9.5e3; // the maximum in the last vec4 of the last lane
    }
    let mut sim = Sim::new();
    sim.put(X, &x);
    let a = |q, s| RowsArgs {
        x: X,
        q,
        s,
        rows: rows as u32,
        cols: cols as u32,
    };
    let (old, new) = (a(Q1, S1), a(Q2, S2));
    assert!(new.fits_w());
    sim.launch(
        P_ROWS,
        ROWS.registers,
        &ROWS.shared,
        &old.cbuf().unwrap(),
        old.grid(),
        p8::BLOCK,
    )
    .unwrap();
    sim.launch(
        P_ROWSW,
        ROWS_W.registers,
        &ROWS_W.shared,
        &new.cbuf().unwrap(),
        new.grid(),
        p8::BLOCK_W,
    )
    .unwrap();
    let n = rows * cols;
    assert_eq!(sim.bytes(Q1, n), sim.bytes(Q2, n), "{rows}x{cols}: q");
    assert_eq!(
        sim.bytes(S1, 4 * rows),
        sim.bytes(S2, 4 * rows),
        "{rows}x{cols}: s"
    );
    if rows > 2 {
        assert_eq!(sim.bytes(S2 + 4, 4), 1.0f32.to_le_bytes());
    }
    eprintln!("T397b {rows}x{cols}: q8_rows_w = q8_rows, bit for bit (SIMULARE)");
}

/// T397b (V2): the two shapes of the step (out: 768, proj: 3 072), the narrowest (128), a width that is not a
/// multiple of 128 (764: the last lane's last vec4 missing), a zero row.
#[test]
fn t397b_q8_rows_w_same_bits() {
    rows_same(64, 768, 0x0397_b001);
    rows_same(16, 3072, 0x0397_b002);
    rows_same(5, 128, 0x0397_b003);
    rows_same(7, 764, 0x0397_b004);
}

/// T397b: what the new programs refuse (nothing written): blocks of 256, c % 128 ≠ 0 / c > 1 024 (`ln_fwd_q8_w`),
/// cols > 3 072 (`q8_rows_w`); the driver's `fits_w` says no first.
#[test]
fn t397b_refusals_write_nothing() {
    let (x, g, b) = case(8, 768, 3);
    let mut sim = Sim::new();
    sim.put(X, &x);
    sim.put(G, &g);
    sim.put(BT, &b);
    let sentinel = vec![0xa5u8; 4 * 8 * 3200];
    let fresh = |sim: &mut Sim| {
        for va in [Y2, MU2, RS2, Q2, S2] {
            sim.cp.mem.write(va, &sentinel);
        }
    };
    let good = q8_args(8, 768, true);
    let cb = good.cbuf().unwrap();
    fresh(&mut sim);
    assert!(
        sim.launch(
            P_LNW,
            lf::Q8W_REGISTERS,
            &lf::Q8W_SHARED,
            &cb,
            good.grid(),
            lf::BLOCK
        )
        .is_err(),
        "blocuri de 256"
    );
    for c in [640u32 + 64, 1152] {
        let a = q8_args(8, c, true);
        assert!(!a.fits_w(), "c = {c}");
        let mut cb = cb;
        cb[0x740..0x744].copy_from_slice(&c.to_le_bytes());
        assert!(
            sim.launch(
                P_LNW,
                lf::Q8W_REGISTERS,
                &lf::Q8W_SHARED,
                &cb,
                good.grid(),
                lf::Q8W_BLOCK
            )
            .is_err(),
            "c = {c}"
        );
    }
    for va in [Y2, MU2, RS2, Q2, S2] {
        assert_eq!(
            sim.bytes(va, 4 * 8 * 768),
            sentinel[..4 * 8 * 768],
            "nimic scris"
        );
    }
    let r = RowsArgs {
        x: X,
        q: Q2,
        s: S2,
        rows: 2,
        cols: 3200,
    };
    assert!(r.fits() && !r.fits_w());
    assert!(
        sim.launch(
            P_ROWSW,
            ROWS_W.registers,
            &ROWS_W.shared,
            &r.cbuf().unwrap(),
            r.grid(),
            p8::BLOCK_W
        )
        .is_err()
    );
    assert_eq!(sim.bytes(Q2, 6400), sentinel[..6400]);
}
