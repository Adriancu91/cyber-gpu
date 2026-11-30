//! T323 (C-169 leg I, "8 bits in the step", `docs/C-169_PAS_8BITI_PLAN.md`), SIMULARE: the three int8 products of a
//! Linear — forward, dX, dW — as the board would run them: `q8_rows` / `q8_colmax` / `q8_cols_t` (the rounding, with the
//! transposed copies dX and dW need), `mm_s8_v9n_nt` (the product, both operands K-major) and `q8_rescale` (the scale
//! back, in place), each launched through our pushbuffer + QMD in the command-processor model; the programs run on
//! the CPU (`gpu_sim::cmdproc::*_on_cpu`). The verdict is **bit for bit** against `gpu_compute::q8_step` (Kronos A in
//! F32), whose own tests compare it with the specification written a second time. Nothing here runs on the RTX 3070 Ti.

use gpu_compute::q8_step::{self as q8, Order};
use gpu_sim::cmdproc::{
    CommandProcessor, MM_S8_V9N_NEEDS, Needs, Q8_COLS_T_NEEDS, Q8_ROWS_NEEDS, mm_s8_v9n_nt_on_cpu,
    q8_colmax_on_cpu, q8_cols_t_on_cpu, q8_rescale_on_cpu, q8_rows_on_cpu,
};
use nvidia_ga104::mm_s8_v9::{self as s9, V9N_NT};
use nvidia_ga104::mm_tc as tc;
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::q8_step::{
    self as p8, COLMAX, COLS_T, ColmaxArgs, ColsTArgs, RESCALE, ROWS, RescaleArgs, RowsArgs,
};
use nvidia_ga104::qmd::{ComputeQmd, SM_CONFIG_STEP_100K, SharedMemory};
use nvidia_rm570::regs::clc7c0 as c;

const CBUF: u64 = 0x20_0000;
const SEM: u64 = 0x30_0000;
const QMD: u64 = 0x70_0000;
const PUSH: u64 = 0x71_0000;
// program code
const P_ROWS: u64 = 0x10_0000;
const P_COLMAX: u64 = 0x11_0000;
const P_COLS_T: u64 = 0x12_0000;
const P_RESCALE: u64 = 0x13_0000;
const P_MM: u64 = 0x14_0000;
// data (each region 16 MiB apart)
const X: u64 = 0x100_0000;
const W: u64 = 0x200_0000;
const DY: u64 = 0x300_0000;
const BIAS: u64 = 0x400_0000;
const QA: u64 = 0x500_0000;
const QB: u64 = 0x600_0000;
const SA: u64 = 0x700_0000;
const SB: u64 = 0x780_0000;
const PART: u64 = 0x800_0000;
const OUT: u64 = 0x900_0000;

struct Sim {
    cp: CommandProcessor,
    launches: u32,
}

impl Sim {
    fn new() -> Sim {
        let mut cp = CommandProcessor::new();
        cp.register_program_with_needs(ROWS.code, q8_rows_on_cpu, Q8_ROWS_NEEDS);
        cp.register_program_with_needs(COLMAX.code, q8_colmax_on_cpu, Needs::default());
        cp.register_program_with_needs(COLS_T.code, q8_cols_t_on_cpu, Q8_COLS_T_NEEDS);
        cp.register_program_with_needs(RESCALE.code, q8_rescale_on_cpu, Needs::default());
        cp.register_program_with_needs(V9N_NT.code, mm_s8_v9n_nt_on_cpu, MM_S8_V9N_NEEDS);
        for (va, code) in [
            (P_ROWS, ROWS.code),
            (P_COLMAX, COLMAX.code),
            (P_COLS_T, COLS_T.code),
            (P_RESCALE, RESCALE.code),
            (P_MM, V9N_NT.code),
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

    fn rows(&mut self, x: u64, q: u64, s: u64, rows: u32, cols: u32) {
        let a = RowsArgs {
            x,
            q,
            s,
            rows,
            cols,
        };
        self.launch(
            P_ROWS,
            ROWS.registers,
            &ROWS.shared,
            &a.cbuf().unwrap(),
            a.grid(),
            p8::BLOCK,
        )
        .unwrap();
    }

    /// `q8_colmax` then `q8_cols_t`: x [rows, cols] → q [cols, rows], s [cols].
    fn cols_t(&mut self, x: u64, q: u64, s: u64, rows: u32, cols: u32) {
        let m = ColmaxArgs {
            x,
            part: PART,
            rows,
            cols,
        };
        self.launch(
            P_COLMAX,
            COLMAX.registers,
            &COLMAX.shared,
            &m.cbuf().unwrap(),
            m.grid(),
            p8::BLOCK,
        )
        .unwrap();
        let t = ColsTArgs {
            x,
            part: PART,
            q,
            s,
            rows,
            cols,
        };
        self.launch(
            P_COLS_T,
            COLS_T.registers,
            &COLS_T.shared,
            &t.cbuf().unwrap(),
            t.grid(),
            p8::BLOCK,
        )
        .unwrap();
    }

    /// `mm_s8_v9n_nt` (QA [m, k] · QB [n, k]ᵀ → OUT) then `q8_rescale` in place with SA / SB (+ bias).
    fn product(&mut self, m: u32, n: u32, k: u32, bias: u64) -> Vec<f32> {
        let a = tc::Args {
            a: QA,
            b: QB,
            c: OUT,
            bias: 0,
            m,
            n,
            k,
            flags: tc::TB,
        };
        let cb = s9::cbuf(&V9N_NT, &a).unwrap();
        self.launch(
            P_MM,
            V9N_NT.registers,
            &V9N_NT.shared(),
            &cb,
            V9N_NT.grid(&a),
            V9N_NT.block(),
        )
        .unwrap();
        let r = RescaleArgs {
            p: OUT,
            sa: SA,
            sb: SB,
            bias,
            m,
            n,
        };
        self.launch(
            P_RESCALE,
            RESCALE.registers,
            &RESCALE.shared,
            &r.cbuf().unwrap(),
            r.grid(),
            p8::BLOCK,
        )
        .unwrap();
        self.get(OUT, (m * n) as usize)
    }
}

struct Rng(u64);
impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / ((1u64 << 23) as f32) - 1.0
    }
    /// Rows whose magnitudes differ by up to 2^±12, one zero row.
    fn mat(&mut self, rows: usize, cols: usize, scale: f32) -> Vec<f32> {
        let mut v = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            let sc = scale * 2f32.powi((r as i32 % 25) - 12);
            for _ in 0..cols {
                v.push(if r == 5 { 0.0 } else { self.unit() * sc });
            }
        }
        v
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// H3 on the board's programs: forward, dX and dW of one Linear (t tokens, k inputs, n outputs).
fn linear(t: usize, k: usize, n: usize, seed: u64) {
    let mut rng = Rng(seed);
    let x = rng.mat(t, k, 2.0);
    let w = rng.mat(n, k, 0.05);
    let dy = rng.mat(t, n, 1.0e-3);
    let b: Vec<f32> = (0..n).map(|_| rng.unit() * 0.1).collect();
    let mut sim = Sim::new();
    sim.put(X, &x);
    sim.put(W, &w);
    sim.put(DY, &dy);
    sim.put(BIAS, &b);
    let (t32, k32, n32) = (t as u32, k as u32, n as u32);

    // forward: X per row, W per row
    sim.rows(X, QA, SA, t32, k32);
    sim.rows(W, QB, SB, n32, k32);
    let y = sim.product(t32, n32, k32, BIAS);
    let want = q8::linear_fwd(Order::Oracle, &x, &w, Some(&b), t, k, n).unwrap();
    assert_eq!(bits(&y), bits(&want), "fwd {t}x{k}x{n}");

    // dX: dY per row, W per column (transposed to [k, n])
    sim.rows(DY, QA, SA, t32, n32);
    sim.cols_t(W, QB, SB, n32, k32);
    let gx = sim.product(t32, k32, n32, 0);
    let want = q8::linear_dx(Order::Oracle, &dy, &w, t, k, n).unwrap();
    assert_eq!(bits(&gx), bits(&want), "dX {t}x{k}x{n}");

    // dW: dY and X per column, both transposed ([n, t] and [k, t]: the tokens are summed)
    sim.cols_t(DY, QA, SA, t32, n32);
    sim.cols_t(X, QB, SB, t32, k32);
    let gw = sim.product(n32, k32, t32, 0);
    let want = q8::linear_dw(Order::Oracle, &dy, &x, t, k, n).unwrap();
    assert_eq!(bits(&gw), bits(&want), "dW {t}x{k}x{n}");
    // forward 2 + 2, dX 1 + 2 + 2, dW 4 + 2
    assert_eq!(sim.launches, 15);
}

#[test]
fn t323a_small_linear_bit_for_bit() {
    linear(128, 128, 256, 1);
}

#[test]
fn t323b_qkv_like_slice_bit_for_bit() {
    // k = 768 (the model width), n and t cut so the test stays fast
    linear(256, 768, 128, 2);
}

#[test]
fn t323c_refusals_write_nothing() {
    let mut sim = Sim::new();
    sim.put(X, &[1.0; 64 * 64]);
    sim.put(OUT, &[7.0; 64 * 64]);
    // q8_rescale with p != y: the program is written in place only
    let mut cb = RescaleArgs {
        p: OUT,
        sa: SA,
        sb: SB,
        bias: 0,
        m: 64,
        n: 64,
    }
    .cbuf()
    .unwrap();
    cb[0x708..0x710].copy_from_slice(&(OUT + 0x10_0000).to_le_bytes());
    assert!(
        sim.launch(P_RESCALE, 24, &RESCALE.shared, &cb, [16, 1, 1], p8::BLOCK)
            .is_err()
    );
    assert!(sim.get(OUT, 64 * 64).iter().all(|v| *v == 7.0));
    // q8_rows with the wrong grid or block
    let a = RowsArgs {
        x: X,
        q: QA,
        s: SA,
        rows: 64,
        cols: 64,
    };
    let cb = a.cbuf().unwrap();
    sim.cp.mem.write(QA, &[0x5a; 64 * 64]);
    assert!(
        sim.launch(P_ROWS, 24, &ROWS.shared, &cb, [64, 1, 1], [128, 1, 1])
            .is_err()
    );
    let mut raw = vec![0u8; 64 * 64];
    sim.cp.mem.read(QA, &mut raw).unwrap();
    assert!(raw.iter().all(|v| *v == 0x5a));
    // q8_cols_t without the shared memory it needs (the QMD gives 0 bytes)
    let t = ColsTArgs {
        x: X,
        part: PART,
        q: QA,
        s: SA,
        rows: 64,
        cols: 64,
    };
    let none = SharedMemory {
        bytes: 0,
        ..COLS_T.shared
    };
    assert!(
        sim.launch(P_COLS_T, 24, &none, &t.cbuf().unwrap(), t.grid(), p8::BLOCK)
            .is_err()
    );
    sim.cp.mem.read(QA, &mut raw).unwrap();
    assert!(raw.iter().all(|v| *v == 0x5a));
}
