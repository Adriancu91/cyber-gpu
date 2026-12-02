//! T336 (C-169 S2, `docs/C-169_PAS_8BITI_PLAN.md` §17), SIMULARE: the launch lists of `nvidia_ga104::q8_linear` —
//! the ones the OS will bind for the S2 board row — run as given (program, constants, grid, block, shared-memory
//! step) through our pushbuffer + QMD in the command-processor model, the programs on the CPU
//! (`gpu_sim::cmdproc::*_on_cpu`). Verdict: **bit for bit** against `gpu_compute::q8_step::linear_*` (Kronos A in
//! F32) for both endings, and the two endings equal to each other. Nothing here runs on the RTX 3070 Ti.

use gpu_compute::q8_step::{self as q8, Order};
use gpu_sim::cmdproc::{
    CommandProcessor, MM_S8_V9N_NEEDS, MM_S8_V9N_RS_NEEDS, Needs, Q8_COLS_T_NEEDS,
    Q8_COLS_T_V2_NEEDS, Q8_COLS_T_V3_NEEDS, Q8_ROWS_NEEDS, mm_s8_v9n_nt_on_cpu,
    mm_s8_v9n_nt_rs_on_cpu, q8_colmax_on_cpu, q8_colmax_v3_order, q8_cols_t_on_cpu,
    q8_cols_t_v3_on_cpu, q8_rescale_on_cpu, q8_rows_on_cpu,
};
use nvidia_ga104::mm_s8_v9::{V9N_NT, V9N_NT_RS};
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::q8_linear::{self as ql, Bufs, Ending, Launch, Product, Shape, Sizes};
use nvidia_ga104::q8_step::{COLMAX, COLS_T, COLS_T_V2, COLS_T_V3, RESCALE, ROWS};
use nvidia_ga104::qmd::{ComputeQmd, SM_CONFIG_STEP_100K};
use nvidia_rm570::regs::clc7c0 as c;

const CBUF: u64 = 0x20_0000;
const SEM: u64 = 0x30_0000;
const QMD: u64 = 0x70_0000;
const PUSH: u64 = 0x71_0000;
const CODE: u64 = 0x100_0000; // programs, 1 MiB apart
const DATA: u64 = 0x1000_0000; // data, 64 MiB apart

struct Sim {
    cp: CommandProcessor,
    code_va: Vec<(&'static [u8], u64)>,
    launches: u32,
    names: Vec<&'static str>,
}

impl Sim {
    fn new() -> Sim {
        let mut cp = CommandProcessor::new();
        cp.register_program_with_needs(ROWS.code, q8_rows_on_cpu, Q8_ROWS_NEEDS);
        cp.register_program_with_needs(COLMAX.code, q8_colmax_on_cpu, Needs::default());
        cp.register_program_with_needs(COLS_T.code, q8_cols_t_on_cpu, Q8_COLS_T_NEEDS);
        cp.register_program_with_needs(COLS_T_V2.code, q8_cols_t_on_cpu, Q8_COLS_T_V2_NEEDS);
        cp.register_program_with_needs(COLS_T_V3.code, q8_cols_t_v3_on_cpu, Q8_COLS_T_V3_NEEDS);
        cp.register_program_with_needs(RESCALE.code, q8_rescale_on_cpu, Needs::default());
        cp.register_program_with_needs(V9N_NT.code, mm_s8_v9n_nt_on_cpu, MM_S8_V9N_NEEDS);
        cp.register_program_with_needs(V9N_NT_RS.code, mm_s8_v9n_nt_rs_on_cpu, MM_S8_V9N_RS_NEEDS);
        let mut code_va = Vec::new();
        for (i, code) in [
            ROWS.code,
            COLMAX.code,
            COLS_T.code,
            RESCALE.code,
            V9N_NT.code,
            V9N_NT_RS.code,
            COLS_T_V2.code,
            COLS_T_V3.code,
        ]
        .into_iter()
        .enumerate()
        {
            let va = CODE + ((i as u64) << 20);
            cp.mem.write(va, code);
            code_va.push((code, va));
        }
        Sim {
            cp,
            code_va,
            launches: 0,
            names: Vec::new(),
        }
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

    /// One launch exactly as `q8_linear` describes it.
    fn run(&mut self, l: &Launch) {
        let prog = self
            .code_va
            .iter()
            .find(|(c, _)| *c == l.code)
            .map(|&(_, va)| va)
            .expect("program loaded");
        self.launches += 1;
        self.names.push(l.name);
        self.cp.mem.write(CBUF, &l.cbuf);
        self.cp.mem.write_u32(SEM, 0);
        let q = ComputeQmd {
            program_va: prog,
            registers: l.registers,
            cbuf0_va: CBUF,
            cbuf0_size: l.cbuf.len() as u32,
            grid: l.grid,
            block: l.block,
            release: Some((SEM, self.launches)),
        };
        let bytes = if l.step_100k {
            q.to_bytes_with_sm_config_ga10x(&l.shared, SM_CONFIG_STEP_100K)
        } else {
            q.to_bytes_with_shared(&l.shared)
        }
        .unwrap();
        self.cp.mem.write(QMD, &bytes);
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
        self.cp.run_gpfifo(&[(e.entry0, e.entry1)]).unwrap();
        assert_eq!(self.cp.mem.read_u32(SEM).unwrap(), self.launches);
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

fn bufs() -> Bufs {
    let at = |i: u64| DATA + (i << 26);
    Bufs {
        x: at(0),
        w: at(1),
        dy: at(2),
        bias: at(3),
        qa: at(4),
        qb: at(5),
        sa: at(6),
        sb: at(7),
        part: at(8),
        out: at(9),
    }
}

/// All three products of one Linear, both endings, against the oracle.
fn linear(s: Shape, seed: u64) {
    linear_with(s, seed, 1);
}

/// [`linear`], with `q8_cols_t` on v1, v2 (C-169 S2b) or v3 (C-169 S2c) as `ver` says.
fn linear_with(s: Shape, seed: u64, ver: u8) {
    let (t, k, n) = (s.t as usize, s.k as usize, s.n as usize);
    let mut rng = Rng(seed);
    let x = rng.mat(t, k, 2.0);
    let w = rng.mat(n, k, 0.05);
    let dy = rng.mat(t, n, 1.0e-3);
    let b: Vec<f32> = (0..n).map(|_| rng.unit() * 0.1).collect();
    let bf = bufs();
    let z = Sizes::of(s);
    assert!(z.out <= 1 << 26 && z.part <= 1 << 26);
    let mut sim = Sim::new();
    sim.put(bf.x, &x);
    sim.put(bf.w, &w);
    sim.put(bf.dy, &dy);
    sim.put(bf.bias, &b);
    let want = [
        (
            Product::Fwd,
            q8::linear_fwd(Order::Oracle, &x, &w, Some(&b), t, k, n).unwrap(),
        ),
        (
            Product::Dx,
            q8::linear_dx(Order::Oracle, &dy, &w, t, k, n).unwrap(),
        ),
        (
            Product::Dw,
            q8::linear_dw(Order::Oracle, &dy, &x, t, k, n).unwrap(),
        ),
    ];
    for e in [Ending::Chain, Ending::Fused] {
        let before = sim.launches;
        for (p, want) in &want {
            // the result buffer is filled with a pattern first: every value must be written
            sim.put(bf.out, &vec![f32::from_bits(0x7fff_fff7); want.len()]);
            let l = match ver {
                2 => ql::launches_cols_t_v2(*p, e, s, &bf).unwrap(),
                3 => ql::launches_cols_t_v3(*p, e, s, &bf).unwrap(),
                _ => ql::launches(*p, e, s, &bf).unwrap(),
            };
            if ver >= 2 {
                assert!(
                    l.iter().all(|x| x.code != COLS_T.code),
                    "v2 / v3: niciun q8_cols_t vechi"
                );
            }
            if ver == 3 {
                assert!(
                    l.iter().all(|x| x.code != COLS_T_V2.code),
                    "v3: niciun q8_cols_t v2"
                );
            }
            for one in l.iter() {
                sim.run(one);
            }
            let got = sim.get(bf.out, want.len());
            let wb: Vec<u32> = want.iter().map(|v| v.to_bits()).collect();
            assert_eq!(got, wb, "{e:?} {p:?} {t}x{k}x{n}");
        }
        let per_linear = sim.launches - before;
        assert_eq!(per_linear, if e == Ending::Chain { 15 } else { 12 });
    }
}

#[test]
fn t336a_small_linear_both_endings() {
    linear(
        Shape {
            t: 128,
            k: 128,
            n: 256,
        },
        11,
    );
}

#[test]
fn t336b_model_width_both_endings() {
    // k = 768 (the width of #513); t and n cut so the test stays fast
    linear(
        Shape {
            t: 256,
            k: 768,
            n: 128,
        },
        12,
    );
}

#[test]
fn t336c_proj_like_both_endings() {
    // proj: k = 4 · n (MLP down), narrow output
    linear(
        Shape {
            t: 128,
            k: 512,
            n: 128,
        },
        13,
    );
}

#[test]
fn t336e_qkv_slice_both_endings() {
    // qkv of #513 with only the tokens cut: k = 768, n = 2 304
    linear(
        Shape {
            t: 256,
            k: 768,
            n: 2304,
        },
        14,
    );
}

#[test]
fn t336d_order_is_the_documented_one() {
    let mut sim = Sim::new();
    let s = Shape {
        t: 128,
        k: 128,
        n: 128,
    };
    let bf = bufs();
    let mut rng = Rng(15);
    for (va, rows, cols) in [(bf.x, 128, 128), (bf.w, 128, 128), (bf.dy, 128, 128)] {
        let m = rng.mat(rows, cols, 1.0);
        sim.put(va, &m);
    }
    sim.put(bf.bias, &[0.5; 128]);
    let z = Sizes::of(s);
    for (va, len) in [
        (bf.qa, z.qa),
        (bf.qb, z.qb),
        (bf.sa, z.sa),
        (bf.sb, z.sb),
        (bf.part, z.part),
        (bf.out, z.out),
    ] {
        sim.cp.mem.write(va, &vec![0u8; len as usize]);
    }
    for p in [Product::Fwd, Product::Dx, Product::Dw] {
        for one in ql::launches(p, Ending::Fused, s, &bufs()).unwrap().iter() {
            sim.run(one);
        }
    }
    assert_eq!(
        sim.names,
        [
            "q8_rows",
            "q8_rows",
            "mm_s8_v9n_nt_rs",
            "q8_rows",
            "q8_colmax",
            "q8_cols_t",
            "mm_s8_v9n_nt_rs",
            "q8_colmax",
            "q8_cols_t",
            "q8_colmax",
            "q8_cols_t",
            "mm_s8_v9n_nt_rs",
        ]
    );
}

// T341a — C-169 S2b (`docs/C-169_PAS_8BITI_PLAN.md` §28, session 328), SIMULARE: the same four sets with every
// `q8_cols_t` on `q8_cols_t_v2` (its QMD with 4 608 B of shared memory, refused below that by the board model):
// still bit for bit against the oracle. The CPU stand-in is the v1 one (same arithmetic), so this checks the wiring,
// not the program's speed or its shared-memory staging; that is for the board (E3–E6).
#[test]
fn t341a_cols_t_v2_the_four_sets() {
    for (i, s) in [
        (128, 128, 256),
        (256, 768, 128),
        (128, 512, 128),
        (256, 768, 2304),
    ]
    .into_iter()
    .enumerate()
    {
        linear_with(
            Shape {
                t: s.0,
                k: s.1,
                n: s.2,
            },
            11 + i as u64,
            2,
        );
    }
    let v2 = ql::with_cols_t_v2(
        ql::launches(
            Product::Dw,
            Ending::Fused,
            Shape {
                t: 128,
                k: 128,
                n: 256,
            },
            &bufs(),
        )
        .unwrap()
        .iter()
        .copied()
        .find(|l| l.code == COLS_T.code)
        .unwrap(),
    );
    assert_eq!(
        (v2.code, v2.shared.bytes, v2.registers),
        (COLS_T_V2.code, 4608, 24)
    );
    println!(
        "kt c341a SIMULARE: q8_cols_t_v2 pe cele 4 seturi T336 (fwd / dX / dW, ambele capete) = oracolul bit cu bit"
    );
}

// T355a — C-169 S2c (`docs/C-169_PAS_8BITI_PLAN.md` §40, session 342), SIMULARE: the four T336 sets plus one with
// t = 1 024 (16 partials per column: v3's four-loads-per-turn path runs) with every `q8_cols_t` on `q8_cols_t_v3`,
// whose CPU stand-in takes the column maximum in v3's order: still bit for bit against the oracle (Y3, first half).
#[test]
fn t355a_cols_t_v3_the_sets() {
    for (i, s) in [
        (128, 128, 256),
        (256, 768, 128),
        (128, 512, 128),
        (256, 768, 2304),
        (1024, 128, 256),
    ]
    .into_iter()
    .enumerate()
    {
        linear_with(
            Shape {
                t: s.0,
                k: s.1,
                n: s.2,
            },
            31 + i as u64,
            3,
        );
    }
    for from in [COLS_T, COLS_T_V2] {
        let l = ql::launches(
            Product::Dw,
            Ending::Fused,
            Shape {
                t: 128,
                k: 128,
                n: 256,
            },
            &bufs(),
        )
        .unwrap()
        .iter()
        .copied()
        .find(|l| l.code == COLS_T.code)
        .unwrap();
        let l = if from.code == COLS_T_V2.code {
            ql::with_cols_t_v2(l)
        } else {
            l
        };
        let v3 = ql::with_cols_t_v3(l);
        assert_eq!(
            (v3.code, v3.shared.bytes, v3.registers, v3.name),
            (COLS_T_V3.code, 4608, COLS_T_V3.registers, "q8_cols_t")
        );
    }
    println!(
        "kt c355a SIMULARE: q8_cols_t_v3 (maximul in ordinea v3) pe cele 4 seturi T336 + t = 1 024 (fwd / dX / dW, ambele capete) = oracolul bit cu bit"
    );
}

// T355b — Y3, second half (CALCUL): the column maximum in v3's order (4 groups with step 4, four loads per turn, then
// the tree) = the running maximum of v1 / v2, bit for bit, on 10^5 random columns of partials >= +0 (with +0,
// subnormals, normals across 2^±100 and +inf), rows/64 in {1, 2, 3, 5, 12, 13, 16, 17, 48}.
#[test]
fn t355b_v3_order_is_the_v1_maximum() {
    let mut rng = Rng(0x5eed_355b);
    let mut n = 0;
    for ng in [1usize, 2, 3, 5, 12, 13, 16, 17, 48] {
        let cols = 64;
        for _ in 0..(100_000 / 9 / cols + 1) {
            let pv: Vec<f32> = (0..ng * cols)
                .map(|_| {
                    let u = rng.unit().abs();
                    match (u * 16.0) as u32 {
                        0 => 0.0,
                        1 => f32::from_bits(1 + (u * 8_000_000.0) as u32), // subnormal
                        2 if u < 0.13 => f32::INFINITY,
                        _ => u * 2f32.powi(((u * 1e6) as i32 % 200) - 100),
                    }
                })
                .collect();
            for c in 0..cols {
                let v1 = (0..ng).fold(0f32, |m, g| m.max(pv[g * cols + c]));
                let v3 = q8_colmax_v3_order(&pv, cols, ng, c);
                assert_eq!(v1.to_bits(), v3.to_bits(), "ng {ng} coloana {c}");
                n += 1;
            }
        }
    }
    assert!(n >= 100_000);
    println!(
        "kt c355b CALCUL: maximul in ordinea v3 = maximul lui v1 bit cu bit pe {n} coloane (ng 1..48, +0, subnormale, +inf)"
    );
}
