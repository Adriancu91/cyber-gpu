//! T323 (C-169 leg I, "8 bits in the step", `docs/C-169_PAS_8BITI_PLAN.md`), SIMULARE: the three int8 products of a
//! Linear — forward, dX, dW — as the board would run them: `q8_rows` / `q8_colmax` / `q8_cols_t` (the rounding, with the
//! transposed copies dX and dW need), `mm_s8_v9n_nt` (the product, both operands K-major) and `q8_rescale` (the scale
//! back, in place), each launched through our pushbuffer + QMD in the command-processor model; the programs run on
//! the CPU (`gpu_sim::cmdproc::*_on_cpu`). The verdict is **bit for bit** against `gpu_compute::q8_step` (Kronos A in
//! F32), whose own tests compare it with the specification written a second time. Nothing here runs on the RTX 3070 Ti.

use gpu_compute::q8_step::{self as q8, Order};
use gpu_sim::cmdproc::{
    CommandProcessor, MM_S8_V9_RS_NEEDS, MM_S8_V9N_NEEDS, MM_S8_V9N_RS_NEEDS, Needs,
    Q8_COLS_T_NEEDS, Q8_ROWS_NEEDS, mm_s8_v9_nt_rs_on_cpu, mm_s8_v9n_nt_on_cpu,
    mm_s8_v9n_nt_rs_on_cpu, q8_colmax_on_cpu, q8_cols_t_on_cpu, q8_rescale_on_cpu, q8_rows_on_cpu,
};
use nvidia_ga104::mm_s8_v9::{self as s9, Program, RsArgs, V9_NT_RS, V9N_NT, V9N_NT_RS};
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
const P_RS: u64 = 0x15_0000; // T326: mm_s8_v9n_nt_rs
const P_RS_W: u64 = 0x16_0000; // T326: mm_s8_v9_nt_rs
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
        cp.register_program_with_needs(V9N_NT_RS.code, mm_s8_v9n_nt_rs_on_cpu, MM_S8_V9N_RS_NEEDS);
        cp.register_program_with_needs(V9_NT_RS.code, mm_s8_v9_nt_rs_on_cpu, MM_S8_V9_RS_NEEDS);
        for (va, code) in [
            (P_ROWS, ROWS.code),
            (P_COLMAX, COLMAX.code),
            (P_COLS_T, COLS_T.code),
            (P_RESCALE, RESCALE.code),
            (P_MM, V9N_NT.code),
            (P_RS, V9N_NT_RS.code),
            (P_RS_W, V9_NT_RS.code),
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

    /// T326 (C-169 S3a): one launch of `mm_s8_v9*_nt_rs` — QA [m, k] · QB [n, k]ᵀ, scaled by SA / SB (+ f32 bias),
    /// written as f32 at `out`.
    #[allow(clippy::too_many_arguments)]
    fn product_rs(&mut self, p: &Program, m: u32, n: u32, k: u32, bias: u64, out: u64) -> Vec<f32> {
        let r = RsArgs {
            mm: tc::Args {
                a: QA,
                b: QB,
                c: out,
                bias,
                m,
                n,
                k,
                flags: if bias != 0 { tc::TB | tc::BIAS } else { tc::TB },
            },
            sa: SA,
            sb: SB,
        };
        let va = if p.narrow { P_RS } else { P_RS_W };
        self.launch(
            va,
            p.registers,
            &p.shared(),
            &s9::cbuf_rs(p, &r).unwrap(),
            p.grid(&r.mm),
            p.block(),
        )
        .unwrap();
        self.get(out, (m * n) as usize)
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

// ---- T326 (C-169 S3a, `docs/C-169_PAS_8BITI_PLAN.md` §11, K2 / K5), SIMULARE ---------------------------------------

const OUT2: u64 = 0xa00_0000;

/// K2: for forward, dX and dW of one Linear, the scale-back programs (narrow and wide) give the bits of today's chain
/// `mm_s8_v9n_nt` → `q8_rescale`, and of the oracle; one launch instead of two per product.
fn linear_rs(t: usize, k: usize, n: usize, seed: u64) {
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
    let both = |sim: &mut Sim, m: u32, nn: u32, kk: u32, bias: u64| {
        let narrow = sim.product_rs(&V9N_NT_RS, m, nn, kk, bias, OUT2);
        let wide = if nn.is_multiple_of(128) {
            Some(sim.product_rs(&V9_NT_RS, m, nn, kk, bias, OUT2))
        } else {
            None
        };
        let before = sim.launches;
        let chain = sim.product(m, nn, kk, bias);
        assert_eq!(sim.launches, before + 2);
        assert_eq!(bits(&narrow), bits(&chain), "narrow {m}x{nn}x{kk}");
        if let Some(wv) = wide {
            assert_eq!(bits(&wv), bits(&chain), "wide {m}x{nn}x{kk}");
        }
        narrow
    };

    sim.rows(X, QA, SA, t32, k32);
    sim.rows(W, QB, SB, n32, k32);
    let y = both(&mut sim, t32, n32, k32, BIAS);
    let want = q8::linear_fwd(Order::Oracle, &x, &w, Some(&b), t, k, n).unwrap();
    assert_eq!(bits(&y), bits(&want), "fwd {t}x{k}x{n}");

    sim.rows(DY, QA, SA, t32, n32);
    sim.cols_t(W, QB, SB, n32, k32);
    let gx = both(&mut sim, t32, k32, n32, 0);
    let want = q8::linear_dx(Order::Oracle, &dy, &w, t, k, n).unwrap();
    assert_eq!(bits(&gx), bits(&want), "dX {t}x{k}x{n}");

    sim.cols_t(DY, QA, SA, t32, n32);
    sim.cols_t(X, QB, SB, t32, k32);
    let gw = both(&mut sim, n32, k32, t32, 0);
    let want = q8::linear_dw(Order::Oracle, &dy, &x, t, k, n).unwrap();
    assert_eq!(bits(&gw), bits(&want), "dW {t}x{k}x{n}");
}

#[test]
fn t326a_rescale_in_the_ending_small_linear() {
    linear_rs(128, 128, 256, 11);
}

#[test]
fn t326b_rescale_in_the_ending_qkv_like_slice() {
    linear_rs(256, 768, 128, 12);
}

#[test]
fn t326c_rescale_in_the_ending_narrow_width() {
    // k = 192: dX and dW have 192 columns of C, which only the narrow program (64-wide blocks) takes
    linear_rs(128, 192, 128, 13);
}

/// K5: the scale-back program refuses (no write) scales that are missing or misaligned, and other layouts.
#[test]
fn t326d_refusals_write_nothing() {
    let mut sim = Sim::new();
    sim.cp.mem.write(QA, &[1u8; 128 * 64]);
    sim.cp.mem.write(QB, &[1u8; 64 * 64]);
    sim.put(SA, &[1.0; 128]);
    sim.put(SB, &[1.0; 64]);
    sim.put(OUT2, &[7.0; 128 * 64]);
    let good = RsArgs {
        mm: tc::Args {
            a: QA,
            b: QB,
            c: OUT2,
            bias: 0,
            m: 128,
            n: 64,
            k: 64,
            flags: tc::TB,
        },
        sa: SA,
        sb: SB,
    };
    let cb = s9::cbuf_rs(&V9N_NT_RS, &good).unwrap();
    let p = V9N_NT_RS;
    let mut tries: Vec<Vec<u8>> = Vec::new();
    for (at, v) in [
        (s9::SA_AT, 0u64),
        (s9::SB_AT, 0),
        (s9::SA_AT, SA + 2),
        (s9::SB_AT, SB + 4),
    ] {
        let mut c = cb.to_vec();
        c[at..at + 8].copy_from_slice(&v.to_le_bytes());
        tries.push(c);
    }
    // TA | TB: another layout
    let mut c = cb.to_vec();
    c[0x72c..0x730].copy_from_slice(&(tc::TA | tc::TB).to_le_bytes());
    tries.push(c);
    // BIAS set with no bias address
    let mut c = cb.to_vec();
    c[0x72c..0x730].copy_from_slice(&(tc::TB | tc::BIAS).to_le_bytes());
    tries.push(c);
    for c in &tries {
        assert!(
            sim.launch(
                P_RS,
                p.registers,
                &p.shared(),
                c,
                p.grid(&good.mm),
                p.block()
            )
            .is_err()
        );
        assert!(sim.get(OUT2, 128 * 64).iter().all(|v| *v == 7.0));
    }
    // and the good one writes: 64 · 1 · 1 · 1 · 1 = 64.0 everywhere
    let y = sim.product_rs(&V9N_NT_RS, 128, 64, 64, 0, OUT2);
    assert!(y.iter().all(|v| *v == 64.0));
}

// ---- T327 (C-169 S3b, `docs/C-169_PAS_8BITI_PLAN.md` §13, L5 / L6), SIMULARE -----------------------------------------

const P_TAIL_RES: u64 = 0x17_0000;
const P_TAIL_GELUF: u64 = 0x18_0000;
const P_TAIL_GELU: u64 = 0x19_0000;
const P_VADD: u64 = 0x1a_0000;
const P_GELU_TR: u64 = 0x1b_0000;
const RES: u64 = 0xb00_0000; // the tail's matrix: res / act / u
const OUT3: u64 = 0xc00_0000;

fn sim_with_tails() -> Sim {
    use gpu_sim::cmdproc::{
        MM_S8_V9N_TAIL_NEEDS, gelu_tr_on_cpu, mm_s8_v9n_nt_rs_gelu_on_cpu,
        mm_s8_v9n_nt_rs_geluf_on_cpu, mm_s8_v9n_nt_rs_res_on_cpu, vadd_on_cpu,
    };
    use nvidia_ga104::{gelu_tr, kronos_layer};
    let mut sim = Sim::new();
    let cp = &mut sim.cp;
    cp.register_program_with_needs(
        s9::V9N_NT_RS_RES.code,
        mm_s8_v9n_nt_rs_res_on_cpu,
        MM_S8_V9N_TAIL_NEEDS,
    );
    cp.register_program_with_needs(
        s9::V9N_NT_RS_GELUF.code,
        mm_s8_v9n_nt_rs_geluf_on_cpu,
        MM_S8_V9N_TAIL_NEEDS,
    );
    cp.register_program_with_needs(
        s9::V9N_NT_RS_GELU.code,
        mm_s8_v9n_nt_rs_gelu_on_cpu,
        MM_S8_V9N_TAIL_NEEDS,
    );
    cp.register_program_with_needs(kronos_layer::VADD, vadd_on_cpu, Needs::default());
    cp.register_program_with_needs(gelu_tr::GELU_TR, gelu_tr_on_cpu, Needs::default());
    for (va, code) in [
        (P_TAIL_RES, s9::V9N_NT_RS_RES.code),
        (P_TAIL_GELUF, s9::V9N_NT_RS_GELUF.code),
        (P_TAIL_GELU, s9::V9N_NT_RS_GELU.code),
        (P_VADD, kronos_layer::VADD),
        (P_GELU_TR, gelu_tr::GELU_TR),
    ] {
        cp.mem.write(va, code);
    }
    sim
}

impl Sim {
    /// One launch of a tail program: QA [m, k] · QB [n, k]ᵀ, scaled by SA / SB (+ bias), tail matrix at RES, C at `out`.
    #[allow(clippy::too_many_arguments)]
    fn product_tail(
        &mut self,
        tail: s9::Tail,
        m: u32,
        n: u32,
        k: u32,
        bias: u64,
        out: u64,
    ) -> Result<(), gpu_core::error::GpuError> {
        let a = s9::TailArgs {
            rs: RsArgs {
                mm: tc::Args {
                    a: QA,
                    b: QB,
                    c: out,
                    bias,
                    m,
                    n,
                    k,
                    flags: if bias != 0 { tc::TB | tc::BIAS } else { tc::TB },
                },
                sa: SA,
                sb: SB,
            },
            tail,
            mat: RES,
        };
        let p = tail.program();
        let va = match tail {
            s9::Tail::Res => P_TAIL_RES,
            s9::Tail::GeluFwd => P_TAIL_GELUF,
            s9::Tail::GeluBack => P_TAIL_GELU,
        };
        let cb = s9::cbuf_tail(&a).unwrap();
        self.launch(
            va,
            p.registers,
            &p.shared(),
            &cb,
            p.grid(&a.rs.mm),
            p.block(),
        )
    }

    /// Today's `vadd.comp`: c = a + b on n elements.
    fn vadd(&mut self, a: u64, b: u64, c: u64, n: u32) {
        let mut cb = [0u8; 0x48];
        for (i, va) in [a, b, c].iter().enumerate() {
            cb[0x28 + 8 * i..0x30 + 8 * i].copy_from_slice(&va.to_le_bytes());
        }
        cb[0x40..0x44].copy_from_slice(&n.to_le_bytes());
        self.launch(
            P_VADD,
            19,
            &RESCALE.shared,
            &cb,
            [n.div_ceil(256), 1, 1],
            [256, 1, 1],
        )
        .unwrap();
    }

    /// Today's `gelu_tr.comp`, forward (y = gelu(u)) or backward (y = g · gelu'(u)).
    fn gelu_tr(&mut self, u: u64, g: u64, y: u64, n: u32, back: bool) {
        use nvidia_ga104::gelu_tr;
        let a = gelu_tr::Args {
            u,
            g,
            y,
            n,
            mode: if back {
                gelu_tr::Mode::Backward
            } else {
                gelu_tr::Mode::Forward
            },
        };
        self.launch(
            P_GELU_TR,
            gelu_tr::REGISTERS,
            &RESCALE.shared,
            &a.cbuf().unwrap(),
            a.grid(),
            gelu_tr::BLOCK,
        )
        .unwrap();
    }
}

/// L5: for one product shape (m × n × k), each tail program = today's chain `mm_s8_v9n_nt_rs` → (`vadd` / `gelu_tr`),
/// bit for bit, through pushbuffer + QMD, and = the oracle (`q8_step`) followed by today's tail arithmetic.
fn tails(m: usize, n: usize, k: usize, seed: u64) {
    use gpu_compute::{layer, math};
    let mut rng = Rng(seed);
    let a = rng.mat(m, k, 2.0);
    let w = rng.mat(n, k, 0.05);
    let b: Vec<f32> = (0..n).map(|_| rng.unit() * 0.1).collect();
    // the tail matrix: a residual / a GELU input around 0 (both signs, a few large)
    let r: Vec<f32> = (0..m * n)
        .map(|i| rng.unit() * if i % 97 == 0 { 6.0 } else { 2.0 })
        .collect();
    let mut sim = sim_with_tails();
    sim.put(X, &a);
    sim.put(W, &w);
    sim.put(BIAS, &b);
    let (m32, n32, k32) = (m as u32, n as u32, k as u32);
    let mn = (m * n) as u32;
    sim.rows(X, QA, SA, m32, k32);
    sim.rows(W, QB, SB, n32, k32);
    let y_b = q8::linear_fwd(Order::Oracle, &a, &w, Some(&b), m, k, n).unwrap();
    let y_nb = q8::linear_fwd(Order::Oracle, &a, &w, None, m, k, n).unwrap();

    // RES: C = (y + bias) + res
    sim.put(RES, &r);
    let l0 = sim.launches;
    sim.product_tail(s9::Tail::Res, m32, n32, k32, BIAS, OUT2)
        .unwrap();
    assert_eq!(sim.launches, l0 + 1);
    let fused = sim.get(OUT2, m * n);
    sim.product_rs(&V9N_NT_RS, m32, n32, k32, BIAS, OUT3);
    sim.vadd(OUT3, RES, OUT, mn);
    let chain = sim.get(OUT, m * n);
    assert_eq!(bits(&fused), bits(&chain), "res {m}x{n}x{k}");
    let want: Vec<f32> = y_b
        .iter()
        .zip(&r)
        .map(|(&y, &x)| math::add_f32_ftz(y, x))
        .collect();
    assert_eq!(bits(&fused), bits(&want), "res oracle {m}x{n}x{k}");

    // GELU_FWD: C = u = y + bias, act = gelu(u)
    sim.put(RES, &vec![9.0; m * n]);
    sim.product_tail(s9::Tail::GeluFwd, m32, n32, k32, BIAS, OUT2)
        .unwrap();
    let u = sim.get(OUT2, m * n);
    let act = sim.get(RES, m * n);
    assert_eq!(bits(&u), bits(&y_b), "geluf u {m}x{n}x{k}");
    sim.gelu_tr(OUT2, 0, OUT, mn, false);
    assert_eq!(
        bits(&act),
        bits(&sim.get(OUT, m * n)),
        "geluf act {m}x{n}x{k}"
    );
    let want: Vec<f32> = y_b.iter().map(|&u| layer::gelu_tr_gpu(u, None)).collect();
    assert_eq!(bits(&act), bits(&want), "geluf oracle {m}x{n}x{k}");
    assert!(
        act.iter().zip(&u).any(|(a, u)| a != u),
        "GELU did something"
    );

    // GELU': C = v · GELU'(u), v without bias, u at the bias slot
    sim.put(RES, &r);
    let fused = {
        let ta = s9::TailArgs {
            rs: RsArgs {
                mm: tc::Args {
                    a: QA,
                    b: QB,
                    c: OUT2,
                    bias: 0,
                    m: m32,
                    n: n32,
                    k: k32,
                    flags: tc::TB,
                },
                sa: SA,
                sb: SB,
            },
            tail: s9::Tail::GeluBack,
            mat: RES,
        };
        let p = s9::V9N_NT_RS_GELU;
        sim.launch(
            P_TAIL_GELU,
            p.registers,
            &p.shared(),
            &s9::cbuf_tail(&ta).unwrap(),
            p.grid(&ta.rs.mm),
            p.block(),
        )
        .unwrap();
        sim.get(OUT2, m * n)
    };
    sim.product_rs(&V9N_NT_RS, m32, n32, k32, 0, OUT3);
    sim.gelu_tr(RES, OUT3, OUT, mn, true);
    let chain = sim.get(OUT, m * n);
    assert_eq!(bits(&fused), bits(&chain), "gelu {m}x{n}x{k}");
    let want: Vec<f32> = y_nb
        .iter()
        .zip(&r)
        .map(|(&v, &u)| layer::gelu_tr_gpu_back(u, v))
        .collect();
    assert_eq!(bits(&fused), bits(&want), "gelu oracle {m}x{n}x{k}");
}

#[test]
fn t327a_tails_small() {
    tails(128, 128, 128, 21);
}

#[test]
fn t327b_tails_model_width() {
    // the `out` / `fc` forward shape: k = 768, n cut
    tails(256, 192, 768, 22);
}

#[test]
fn t327c_tails_proj_like() {
    // `proj` dX: n = 768 cut to 256, k = 3 072 cut to 512
    tails(128, 256, 512, 23);
}

/// L6: the tail programs refuse (no write) a missing, misaligned or overlapping tail matrix, and BIAS with GELU'.
#[test]
fn t327d_tail_refusals_write_nothing() {
    let mut sim = sim_with_tails();
    sim.cp.mem.write(QA, &[1u8; 128 * 64]);
    sim.cp.mem.write(QB, &[1u8; 64 * 64]);
    sim.put(SA, &[1.0; 128]);
    sim.put(SB, &[1.0; 64]);
    sim.put(RES, &[0.5; 128 * 64]);
    let rs = RsArgs {
        mm: tc::Args {
            a: QA,
            b: QB,
            c: OUT2,
            bias: 0,
            m: 128,
            n: 64,
            k: 64,
            flags: tc::TB,
        },
        sa: SA,
        sb: SB,
    };
    for (tail, va) in [
        (s9::Tail::Res, P_TAIL_RES),
        (s9::Tail::GeluFwd, P_TAIL_GELUF),
        (s9::Tail::GeluBack, P_TAIL_GELU),
    ] {
        let good = s9::TailArgs { rs, tail, mat: RES };
        let cb = s9::cbuf_tail(&good).unwrap();
        let at = if tail == s9::Tail::GeluBack {
            0x718
        } else {
            s9::TAIL_AT
        };
        let mut tries: Vec<Vec<u8>> = Vec::new();
        for v in [0u64, RES + 4, OUT2, QA, SB] {
            let mut c = cb.to_vec();
            c[at..at + 8].copy_from_slice(&v.to_le_bytes());
            tries.push(c);
        }
        if tail == s9::Tail::GeluBack {
            let mut c = cb.to_vec();
            c[0x72c..0x730].copy_from_slice(&(tc::TB | tc::BIAS).to_le_bytes());
            tries.push(c);
        }
        let p = tail.program();
        for c in &tries {
            sim.put(OUT2, &[7.0; 128 * 64]);
            assert!(
                sim.launch(va, p.registers, &p.shared(), c, p.grid(&rs.mm), p.block())
                    .is_err(),
                "{tail:?}"
            );
            assert!(
                sim.get(OUT2, 128 * 64).iter().all(|v| *v == 7.0),
                "{tail:?}"
            );
            assert!(sim.get(RES, 128 * 64).iter().all(|v| *v == 0.5), "{tail:?}");
        }
        // and the good one writes: y = 64 (+ 0.5 for RES)
        sim.launch(va, p.registers, &p.shared(), &cb, p.grid(&rs.mm), p.block())
            .unwrap();
        let y = sim.get(OUT2, 128 * 64);
        let want = match tail {
            s9::Tail::Res => 64.5,
            s9::Tail::GeluFwd => 64.0,
            s9::Tail::GeluBack => gpu_compute::layer::gelu_tr_gpu_back(0.5, 64.0),
        };
        assert!(y.iter().all(|v| *v == want), "{tail:?}");
        sim.put(RES, &[0.5; 128 * 64]);
    }
}

// ---- T328 (C-169 S3c, `docs/C-169_PAS_8BITI_PLAN.md` §15, M5 / M6), SIMULARE -----------------------------------------

const P_LN: u64 = 0x1c_0000; // today's ln_fwd (Mesa 25.0.7)
const P_LN_Q8: u64 = 0x1d_0000; // ln_fwd_q8 (Mesa 26.3.1)
const LN_G: u64 = 0xd00_0000;
const LN_B: u64 = 0xd10_0000;
const LN_Y: u64 = 0xd20_0000;
const LN_MU: u64 = 0xd30_0000;
const LN_RS: u64 = 0xd40_0000;
const LN_Y2: u64 = 0xe00_0000;
const LN_MU2: u64 = 0xe10_0000;
const LN_RS2: u64 = 0xe20_0000;
const LN_Q2: u64 = 0xe30_0000;
const LN_S2: u64 = 0xe40_0000;

fn sim_with_ln() -> Sim {
    use gpu_sim::cmdproc::{LN_FWD_NEEDS, LN_FWD_Q8_NEEDS, ln_fwd_on_cpu, ln_fwd_q8_on_cpu};
    use nvidia_ga104::ln_fwd as lf;
    let mut sim = Sim::new();
    sim.cp
        .register_program_with_needs(lf::LN_FWD, ln_fwd_on_cpu, LN_FWD_NEEDS);
    sim.cp
        .register_program_with_needs(lf::LN_FWD_Q8, ln_fwd_q8_on_cpu, LN_FWD_Q8_NEEDS);
    sim.cp.mem.write(P_LN, lf::LN_FWD);
    sim.cp.mem.write(P_LN_Q8, lf::LN_FWD_Q8);
    sim
}

fn ln_args(x: u64, y: u64, mean: u64, rstd: u64, rows: u32, c: u32) -> nvidia_ga104::ln_fwd::Args {
    nvidia_ga104::ln_fwd::Args {
        x,
        gamma: LN_G,
        beta: LN_B,
        y,
        mean,
        rstd,
        rows,
        c,
        eps: 1e-5,
    }
}

impl Sim {
    fn bytes(&self, va: u64, n: usize) -> Vec<u8> {
        let mut raw = vec![0u8; n];
        self.cp.mem.read(va, &mut raw).unwrap();
        raw
    }

    /// Today's chain: `ln_fwd` (y, μ, rstd) then `q8_rows` on y (q → QA, s → SA).
    fn ln_then_rows(&mut self, rows: u32, c: u32) {
        use nvidia_ga104::ln_fwd as lf;
        let a = ln_args(X, LN_Y, LN_MU, LN_RS, rows, c);
        self.launch(
            P_LN,
            lf::REGISTERS,
            &lf::SHARED,
            &a.cbuf().unwrap(),
            a.grid(),
            lf::BLOCK,
        )
        .unwrap();
        self.rows(LN_Y, QA, SA, rows, c);
    }

    fn ln_q8(&mut self, cb: &[u8], rows: u32) -> Result<(), gpu_core::error::GpuError> {
        use nvidia_ga104::ln_fwd as lf;
        self.launch(
            P_LN_Q8,
            lf::Q8_REGISTERS,
            &lf::Q8_SHARED,
            cb,
            [rows, 1, 1],
            lf::BLOCK,
        )
    }
}

fn ln_case(rows: usize, c: usize, seed: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut st = seed;
    let mut r = move || {
        st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((st >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    let mut x: Vec<f32> = (0..rows * c)
        .map(|i| {
            let row = i / c;
            // rows on very different scales (as residual streams grow), plus offsets
            r() * (0.01 * (1 + row % 7) as f32).powi(1 + (row % 3) as i32) * 1e3
                + 0.5 * (row % 5) as f32
        })
        .collect();
    // row 1: a constant row (var = 0 → y = β exactly); row 2: one big value
    x[c..2 * c].iter_mut().for_each(|v| *v = 3.25);
    x[2 * c + 7] = 4.0e4;
    let g = (0..c).map(|_| 1.0 + 0.3 * r()).collect();
    let b = (0..c).map(|_| 0.05 * r()).collect();
    (x, g, b)
}

/// M5: `ln_fwd_q8` = today's chain `ln_fwd` → `q8_rows`, bit for bit (y, μ, rstd, q, s), and q / s = the rounding of
/// `q8_step` applied to y.
fn ln_fused(rows: usize, c: usize, seed: u64) {
    use nvidia_ga104::ln_fwd as lf;
    let (x, g, b) = ln_case(rows, c, seed);
    let mut sim = sim_with_ln();
    sim.put(X, &x);
    sim.put(LN_G, &g);
    sim.put(LN_B, &b);
    sim.ln_then_rows(rows as u32, c as u32);
    let launches = sim.launches;
    let a = lf::Q8Args {
        ln: ln_args(X, LN_Y2, LN_MU2, LN_RS2, rows as u32, c as u32),
        q: LN_Q2,
        s: LN_S2,
    };
    sim.ln_q8(&a.cbuf().unwrap(), rows as u32).unwrap();
    assert_eq!(sim.launches - launches, 1, "one launch instead of two");
    let n = rows * c;
    let y = sim.get(LN_Y, n);
    assert_eq!(bits(&sim.get(LN_Y2, n)), bits(&y), "y");
    assert_eq!(
        bits(&sim.get(LN_MU2, rows)),
        bits(&sim.get(LN_MU, rows)),
        "mu"
    );
    assert_eq!(
        bits(&sim.get(LN_RS2, rows)),
        bits(&sim.get(LN_RS, rows)),
        "rstd"
    );
    let q = sim.bytes(LN_Q2, n);
    assert_eq!(q, sim.bytes(QA, n), "q");
    let s = sim.get(LN_S2, rows);
    assert_eq!(bits(&s), bits(&sim.get(SA, rows)), "s");
    let o = q8::quantize_rows_gpu_order(&y, rows, c, 0).unwrap();
    assert_eq!(q, o.q.iter().map(|v| *v as u8).collect::<Vec<u8>>());
    assert_eq!(bits(&s), bits(&o.s));
    // the constant row: y = β, and ±127 is reached on every row that is not all zero
    assert_eq!(bits(&y[c..2 * c]), bits(&b_of(&sim, c)));
    for row in 0..rows {
        let r = &q[row * c..(row + 1) * c];
        assert!(
            r.iter().any(|v| *v == 127 || *v == 0x81),
            "row {row} never reaches ±127"
        );
    }
    eprintln!("T328 {rows}x{c}: ln_fwd_q8 = ln_fwd -> q8_rows, bit for bit (SIMULARE)");
}

fn b_of(sim: &Sim, c: usize) -> Vec<f32> {
    sim.get(LN_B, c)
}

#[test]
fn t328a_ln_fwd_q8_model_width() {
    ln_fused(64, 768, 0x5eed_0328);
}

#[test]
fn t328b_ln_fwd_q8_narrow_and_widest() {
    ln_fused(32, 256, 0x5eed_0329);
    ln_fused(16, 1024, 0x5eed_032a);
}

/// M6: `ln_fwd_q8` refuses (nothing written) c > 1024 or not a multiple of 4, a missing or misaligned q / s, and
/// q / s over another buffer; `Q8Args` refuses the same before any cbuf is made.
#[test]
fn t328c_ln_fwd_q8_refusals_write_nothing() {
    use nvidia_ga104::ln_fwd as lf;
    let (rows, c) = (8usize, 768usize);
    let (x, g, b) = ln_case(rows, c, 7);
    let mut sim = sim_with_ln();
    sim.put(X, &x);
    sim.put(LN_G, &g);
    sim.put(LN_B, &b);
    let good = lf::Q8Args {
        ln: ln_args(X, LN_Y2, LN_MU2, LN_RS2, rows as u32, c as u32),
        q: LN_Q2,
        s: LN_S2,
    };
    let base = good.cbuf().unwrap();
    let put64 = |cb: &mut [u8], at: usize, v: u64| cb[at..at + 8].copy_from_slice(&v.to_le_bytes());
    let put32 = |cb: &mut [u8], at: usize, v: u32| cb[at..at + 4].copy_from_slice(&v.to_le_bytes());
    let mut cases: Vec<(&str, Vec<u8>)> = Vec::new();
    let mut cb = base.to_vec();
    put32(&mut cb, 0x740, 1028);
    cases.push(("c > 1024", cb));
    let mut cb = base.to_vec();
    put32(&mut cb, 0x740, 766);
    cases.push(("c % 4", cb));
    let mut cb = base.to_vec();
    put64(&mut cb, 0x730, 0);
    cases.push(("q missing", cb));
    let mut cb = base.to_vec();
    put64(&mut cb, 0x738, LN_S2 + 2);
    cases.push(("s misaligned", cb));
    let mut cb = base.to_vec();
    put64(&mut cb, 0x730, LN_Y2 + 256);
    cases.push(("q over y", cb));
    let mut cb = base.to_vec();
    put64(&mut cb, 0x738, LN_MU2);
    cases.push(("s over mu", cb));
    let mut cb = base.to_vec();
    put64(&mut cb, 0x730, X);
    cases.push(("q over x", cb));
    let n = rows * c;
    let sentinel = vec![0xa5u8; 4 * n];
    for (what, cb) in cases {
        for va in [LN_Y2, LN_MU2, LN_RS2, LN_Q2, LN_S2] {
            sim.cp.mem.write(va, &sentinel);
        }
        let xs = sim.bytes(X, 4 * n);
        assert!(sim.ln_q8(&cb, rows as u32).is_err(), "{what}: accepted");
        for va in [LN_Y2, LN_MU2, LN_RS2, LN_Q2, LN_S2] {
            assert_eq!(sim.bytes(va, 4 * n), sentinel, "{what}: wrote at {va:#x}");
        }
        assert_eq!(sim.bytes(X, 4 * n), xs, "{what}: x changed");
    }
    for bad in [
        lf::Q8Args {
            ln: ln_args(X, LN_Y2, LN_MU2, LN_RS2, 8, 1028),
            ..good
        },
        lf::Q8Args {
            q: LN_Y2 + 256,
            ..good
        },
        lf::Q8Args { s: LN_MU2, ..good },
    ] {
        assert_eq!(bad.cbuf(), None, "{bad:?}");
    }
}

/// M2 / M3 / M4 on the listing (CALCUL): the LayerNorm part has today's operations (one RSQ, y = FMUL then FFMA), the
/// rounding is q8_rows' (one RCP per thread: the scale's reciprocal is shared by the row, 4 FRND + 4 F2I), no local
/// memory, 24 registers and 4 128 bytes of shared memory.
#[test]
fn t328d_ln_fwd_q8_listing() {
    use nvidia_ga104::ln_fwd as lf;
    let txt = include_str!("../../../tools/nak/out2/ln_fwd_q8.sm86.txt");
    let today = include_str!("../../../tools/nak/out/ln_fwd.sm86.txt");
    let count = |t: &str, op: &str| t.lines().filter(|l| l.contains(op)).count();
    assert_eq!(count(txt, "mufu.rsq"), 1);
    assert_eq!(count(txt, "mufu.rcp"), 1);
    assert_eq!(count(txt, "frnd.f32.f32.re.ftz"), 4);
    assert_eq!(count(txt, "f2i.i32.f32.rz.ftz"), 4);
    assert_eq!(count(txt, "ldl") + count(txt, "stl"), 0);
    assert!(txt.contains("Num GPRs: 24") && txt.contains("Shared size: 4128"));
    assert_eq!(lf::Q8_REGISTERS, 24);
    assert_eq!(lf::Q8_SHARED.bytes, 4128);
    // y: the same `fadd.ftz` (x − μ), `fmul.ftz` (· rstd), `ffma.ftz` (· γ + β) as today, once per value (4 unrolled)
    let ops = |t: &str| -> Vec<String> {
        // NAK 25.0.7 makes −μ once as `fadd.ftz -rZ -rμ` (= −μ exactly) and then adds it; NAK 26.3.1 puts the minus
        // on the operand (`fadd.ftz x -rμ`): the same x + (−μ), so that one negation is left out of the comparison
        t.lines()
            .filter(|l| !l.contains("fadd.ftz -rZ"))
            .filter_map(|l| l.split(" = ").nth(1))
            .filter_map(|r| r.split_whitespace().next())
            .filter(|o| {
                o.starts_with("fadd")
                    || o.starts_with("fmul")
                    || o.starts_with("ffma")
                    || o.starts_with("mufu")
            })
            .map(str::to_string)
            .collect()
    };
    let (q, t) = (ops(txt), ops(today));
    let rsq = |v: &[String]| v.iter().position(|o| o.starts_with("mufu.rsq")).unwrap();
    // before RSQ: the two sums and μ, operation for operation
    assert_eq!(&q[..rsq(&q)], &t[..rsq(&t)]);
    assert_eq!(&t[rsq(&t) + 1..], ["fadd.ftz", "fmul.ftz", "ffma.ftz"]);
    let y: Vec<&String> = q[rsq(&q) + 1..].iter().take(12).collect();
    assert_eq!(
        y.iter().map(|s| s.as_str()).collect::<Vec<_>>(),
        ["fadd.ftz", "fmul.ftz", "ffma.ftz"].repeat(4)
    );
}
