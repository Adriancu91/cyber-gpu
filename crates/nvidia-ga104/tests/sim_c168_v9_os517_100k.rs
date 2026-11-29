//! T315 (C-168 p.3, session 299): two things after the board probe os-517 (`--mm-tc-v9`).
//! - CALCUL on the board's numbers (`docs/C-168_OS517_V9.md`): X4 (same bits on the 6 programs) and the speed verdict
//!   X5 (27–31 TFLOP/s predicted) computed from the medians in the board's log; the occupancy that the 64 KiB step
//!   gave each program (the suspect).
//! - The first steps of `docs/C-168_P3_V9_TREAPTA_100K.md`: Z2 on every program of the step, and Z3 at the program
//!   level in SIMULARE — the six v9 programs through our pushbuffer with their QMD at 100 KiB
//!   (`encode_with_sm_config_ga10x`, `MIN = TARGET = MAX = 26`) give the same bits as at 64 KiB and as `mm_tc`, the model
//!   records the step, and refuses a step unit no QMD of ours can name.
//!
//! Honesty: the os-517 numbers are MEASURED on the board (copied from its log); everything else here runs on the
//! simulated board (`gpu_sim`). The 100 KiB step has never been sent to the RTX 3070 Ti (Z4, Z5 are predictions).

use gpu_compute::mm_tc::Product;
use gpu_sim::cmdproc::{
    CommandProcessor, MM_TC_NEEDS, MM_TC_V9_NEEDS, MM_TC_V9N_NEEDS, Needs, ProgramFn,
    SM_CONFIG_UNITS_KNOWN, mm_tc_on_cpu, mm_tc_v9_nn_on_cpu, mm_tc_v9_nt_on_cpu,
    mm_tc_v9_tn_on_cpu, mm_tc_v9n_nn_on_cpu, mm_tc_v9n_nt_on_cpu, mm_tc_v9n_tn_on_cpu,
};
use nvidia_ga104::mm_tc::{self as tc, MM_TC};
use nvidia_ga104::mm_tc_v8 as t8;
use nvidia_ga104::mm_tc_v9::{PROGRAMS, Program};
use nvidia_ga104::occupancy::{Kernel, Reserve, SM86, blocks_per_sm};
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::qmd::{ComputeQmd, SM_CONFIG_STEP_100K, SharedMemory};
use nvidia_ga104::train_step::PROGRAMS_ALL_TILE_GELU;
use nvidia_rm570::regs::clc7c0 as c;
use nvidia_rm570::regs::qmd_v03_00 as q;

// ------------------------------------------------------------------ os-517, MEASURED (gpu-jurnal-226, 29 nov 01:21)

/// qkv-513: 6 144 × 2 304 × 768 (the forward qkv of one #513 chunk).
const QKV_FLOP: f64 = 2.0 * 6144.0 * 2304.0 * 768.0;
/// The qkv-513 medians (ns) of the log, `valoare kt <prog>@64k qkv median ns`.
const OS517_QKV_NS: [(&str, u32); 5] = [
    ("mm_tc_v8@64k", 0x0010_4360),
    ("mm_tc_v8n@64k", 0x000f_5b00),
    ("mm_tc_v8r@64k", 0x000e_f820),
    ("mm_tc_v9_nt@64k", 0x0011_9880),
    ("mm_tc_v9n_nt@64k", 0x0011_5380),
];
/// dX (qkv-513-dx, same FLOP), µs, from the centre's report of os-517 (the table of the stick's report).
const OS517_DX_US: [(&str, f64); 3] = [
    ("mm_tc_v8r", 934.0),
    ("mm_tc_v8n", 948.0),
    ("mm_tc_v9_nn", 1166.0),
];
/// `seturi cu aceiasi biti ca mm_tc` / `seturi rulate` of the six v9 programs (log lines 11256–11271).
const OS517_V9_SAME_BITS: [(&str, u32, u32); 6] = [
    ("mm_tc_v9_nn", 1, 1),
    ("mm_tc_v9_nt", 1, 1),
    ("mm_tc_v9_tn", 1, 1),
    ("mm_tc_v9n_nn", 1, 1),
    ("mm_tc_v9n_nt", 1, 1),
    ("mm_tc_v9n_tn", 1, 1),
];

fn tflops(ns: f64) -> f64 {
    QKV_FLOP / ns / 1e3
}

fn kernel_of(p: &Program) -> Kernel {
    Kernel {
        name: p.name,
        threads: p.block()[0],
        registers: p.registers,
        shared_bytes: p.shared().bytes,
    }
}

#[test]
fn t315a_os517_x4_x5_and_the_occupancy() {
    // X4: every v9 program gave the same bits as mm_tc on the set it ran.
    for (name, same, ran) in OS517_V9_SAME_BITS {
        assert!(PROGRAMS.iter().any(|p| p.name == name), "{name}");
        assert_eq!((same, ran), (1, 1), "{name}");
    }
    let qkv: Vec<(&str, f64)> = OS517_QKV_NS
        .iter()
        .map(|&(n, ns)| (n, tflops(f64::from(ns))))
        .collect();
    for (n, t) in &qkv {
        println!("os-517 qkv-513 {n}: {t:.1} TFLOP/s");
    }
    let t = |name: &str| qkv.iter().find(|(n, _)| *n == name).unwrap().1;
    // X5 (27–31 TFLOP/s; "under 25 = the model of §2 is wrong"): MISSED on every v9 time we have.
    assert!(t("mm_tc_v9_nt@64k") < 25.0 && t("mm_tc_v9n_nt@64k") < 25.0);
    let dx = |name: &str| OS517_DX_US.iter().find(|(n, _)| *n == name).unwrap().1;
    let dx_v9 = QKV_FLOP / (dx("mm_tc_v9_nn") * 1e3) / 1e3;
    assert!(dx_v9 < 25.0);
    // Slower than what they replace: v9n_nt vs v8n ×0,89, v9_nt vs v8r ×0,85, v9_nn vs v8r (dX) ×0,80.
    let r_n = t("mm_tc_v9n_nt@64k") / t("mm_tc_v8n@64k");
    let r_w = t("mm_tc_v9_nt@64k") / t("mm_tc_v8r@64k");
    let r_dx = dx("mm_tc_v8r") / dx("mm_tc_v9_nn");
    println!("v9n_nt/v8n {r_n:.3}  v9_nt/v8r {r_w:.3}  v9_nn/v8r (dX) {r_dx:.3}");
    assert!((0.87..0.91).contains(&r_n), "{r_n}");
    assert!((0.83..0.87).contains(&r_w), "{r_w}");
    assert!((0.78..0.82).contains(&r_dx), "{r_dx}");
    // The suspect: at 64 KiB every v9 program had 8 warps per SM; v8n 12, v8r 16.
    for p in PROGRAMS {
        let b = blocks_per_sm(&SM86, &kernel_of(&p), 64 << 10, Reserve::None)
            .unwrap()
            .blocks;
        assert_eq!(b * p.block()[0] / 32, 8, "{}", p.name);
    }
    assert_eq!(t8::BLOCKS_PER_SM_N * t8::BLOCK_N[0] / 32, 12);
    assert_eq!(t8::BLOCKS_PER_SM * t8::BLOCK[0] / 32, 16);
    // Waves: qkv-513 fills every wave on all of them (no tail to blame): 864 blocks of 128×128, 1 728 of 128×64.
    assert_eq!((6144 / 128) * (2304 / 128) % 48, 0);
    assert_eq!((6144 / 128) * (2304 / 64) % (2 * 48), 0);
}

/// Z2 (CALCUL): no program of the step (the 30 of `PROGRAMS_ALL_TILE_GELU`, the six v9) loses blocks per SM at 100 KiB.
#[test]
fn t315b_z2_no_program_loses_blocks_at_100k() {
    let mut ks: Vec<Kernel> = PROGRAMS_ALL_TILE_GELU.iter().map(|p| p.kernel()).collect();
    ks.extend(PROGRAMS.iter().map(kernel_of));
    let mut gained = 0;
    for k in &ks {
        for r in [Reserve::None, Reserve::OneKib] {
            let (Some(a), Some(b)) = (
                blocks_per_sm(&SM86, k, 64 << 10, r),
                blocks_per_sm(&SM86, k, SM_CONFIG_STEP_100K, r),
            ) else {
                continue;
            };
            assert!(b.blocks >= a.blocks, "{} {r:?}", k.name);
            if b.blocks > a.blocks && r == Reserve::None {
                gained += 1;
            }
        }
    }
    println!(
        "programs with more blocks per SM at 100 KiB: {gained} of {}",
        ks.len()
    );
    assert!(gained >= 5, "v9n x3 + v9 _nt / _tn");
}

// ------------------------------------------------------------------ Z3 at the program level, SIMULARE

const PROG: u64 = 0x10_0000;
const CBUF: u64 = 0x20_0000;
const SEM: u64 = 0x30_0000;
const A: u64 = 0x100_0000;
const B: u64 = 0x200_0000;
const BIAS: u64 = 0x2f0_0000;
const C: u64 = 0x300_0000;
const QMD: u64 = 0x70_0000;
const PUSH: u64 = 0x71_0000;
const SENTINEL: f32 = -12345.0;

fn stand_in(p: &Program) -> (ProgramFn, Needs) {
    let f: ProgramFn = match (p.narrow, p.trans) {
        (false, 0) => mm_tc_v9_nn_on_cpu,
        (false, tc::TB) => mm_tc_v9_nt_on_cpu,
        (false, _) => mm_tc_v9_tn_on_cpu,
        (true, 0) => mm_tc_v9n_nn_on_cpu,
        (true, tc::TB) => mm_tc_v9n_nt_on_cpu,
        (true, _) => mm_tc_v9n_tn_on_cpu,
    };
    (
        f,
        if p.narrow {
            MM_TC_V9N_NEEDS
        } else {
            MM_TC_V9_NEEDS
        },
    )
}

fn rng(seed: u64) -> impl FnMut() -> f32 {
    let mut s = seed;
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0
    }
}

fn args(p: &Product<'_>) -> tc::Args {
    tc::Args {
        a: A,
        b: B,
        c: C,
        bias: if p.flags & tc::BIAS != 0 { BIAS } else { 0 },
        m: p.m as u32,
        n: p.n as u32,
        k: p.k as u32,
        flags: p.flags,
    }
}

struct Run<'a> {
    code: &'a [u8],
    run: ProgramFn,
    needs: Needs,
    registers: u32,
    shared: SharedMemory,
}

/// How the QMD of one run is made.
#[derive(Clone, Copy)]
enum Step {
    /// `encode_with_shared` (the step of one block, as T313 and the OS today for `mm_tc`).
    Own,
    /// `encode_with_sm_config_ga10x` at this step.
    Ga10x(u32),
    /// The 100 KiB QMD with MIN = TARGET = MAX forced to this unit (a step no QMD of ours names).
    Forced(u32),
}

fn run_at(
    prog: &Run<'_>,
    p: &Product<'_>,
    grid: [u32; 3],
    block: [u32; 3],
    step: Step,
) -> Result<(Vec<u32>, Vec<[u32; 3]>), gpu_core::error::GpuError> {
    let mut cp = CommandProcessor::new();
    cp.register_program_with_needs(prog.code, prog.run, prog.needs);
    cp.mem.write(PROG, prog.code);
    let ar = args(p);
    cp.mem.write(CBUF, &ar.cbuf().unwrap());
    cp.mem.write_f32s(A, &p.a[..p.m * p.k]);
    cp.mem.write_f32s(B, &p.b[..p.k * p.n]);
    if let Some(bias) = p.bias {
        cp.mem.write_f32s(BIAS, bias);
    }
    cp.mem.write_f32s(C, &vec![SENTINEL; p.m * p.n + 16]);
    cp.mem.write_u32(SEM, 0);
    let qm = ComputeQmd {
        program_va: PROG,
        registers: prog.registers,
        cbuf0_va: CBUF,
        cbuf0_size: tc::CBUF_BYTES as u32,
        grid,
        block,
        release: Some((SEM, 1)),
    };
    let bytes = match step {
        Step::Own => qm.to_bytes_with_shared(&prog.shared).unwrap(),
        Step::Ga10x(s) => qm.to_bytes_with_sm_config_ga10x(&prog.shared, s).unwrap(),
        Step::Forced(u) => {
            let mut w = qm
                .encode_with_sm_config_ga10x(&prog.shared, SM_CONFIG_STEP_100K)
                .unwrap();
            for f in [
                q::NVC6C0_QMDV03_00_MIN_SM_CONFIG_SHARED_MEM_SIZE,
                q::NVC6C0_QMDV03_00_TARGET_SM_CONFIG_SHARED_MEM_SIZE,
                q::NVC6C0_QMDV03_00_MAX_SM_CONFIG_SHARED_MEM_SIZE,
            ] {
                f.set(&mut w, u).unwrap();
            }
            w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()[..]
                .try_into()
                .unwrap()
        }
    };
    cp.mem.write(QMD, &bytes);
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
    let pbytes: Vec<u8> = w[..n].iter().flat_map(|x| x.to_le_bytes()).collect();
    cp.mem.write(PUSH, &pbytes);
    let e = push::gpfifo_entry(PUSH, n as u32, false).unwrap();
    cp.run_gpfifo(&[(e.entry0, e.entry1)])?;
    assert_eq!(cp.mem.read_u32(SEM).unwrap(), 1);
    let got = cp.mem.read_f32s(C, p.m * p.n + 16).unwrap();
    assert!(
        got[p.m * p.n..].iter().all(|&x| x == SENTINEL),
        "wrote after C"
    );
    Ok((
        got[..p.m * p.n].iter().map(|x| x.to_bits()).collect(),
        cp.sm_configs.clone(),
    ))
}

#[test]
fn t315c_z3_v9_at_100k_same_bits_in_simulare() {
    let base = Run {
        code: MM_TC,
        run: mm_tc_on_cpu,
        needs: MM_TC_NEEDS,
        registers: tc::REGISTERS,
        shared: tc::SHARED,
    };
    assert!(SM_CONFIG_UNITS_KNOWN.contains(&26));
    let mut r = rng(0x168_0315);
    let mut sets = 0;
    for p9 in PROGRAMS {
        let (run, needs) = stand_in(&p9);
        let prog = Run {
            code: p9.code,
            run,
            needs,
            registers: p9.registers,
            shared: p9.shared(),
        };
        let w = p9.block_ncols() as usize;
        for &(m, k, n) in &[(128usize, 64usize, w), (256, 96, 2 * w)] {
            for bias_on in [false, true] {
                let flags = p9.trans | if bias_on { tc::BIAS } else { 0 };
                let a: Vec<f32> = (0..m * k).map(|_| r()).collect();
                let b: Vec<f32> = (0..k * n).map(|_| r()).collect();
                let bias: Vec<f32> = (0..n).map(|_| r()).collect();
                let p = Product {
                    a: &a,
                    b: &b,
                    bias: bias_on.then_some(&bias[..]),
                    m,
                    n,
                    k,
                    flags,
                };
                let ar = args(&p);
                let (g, bl) = (p9.grid(&ar), p9.block());
                let (want, _) = run_at(&base, &p, ar.grid(), tc::BLOCK, Step::Own).unwrap();
                let (at64, sm64) = run_at(&prog, &p, g, bl, Step::Ga10x(64 << 10)).unwrap();
                let (at100, sm100) =
                    run_at(&prog, &p, g, bl, Step::Ga10x(SM_CONFIG_STEP_100K)).unwrap();
                assert_eq!(at64, want, "{} 64k", p9.name);
                assert_eq!(at100, want, "{} 100k", p9.name);
                assert_eq!(sm64, vec![[17, 17, 17]]);
                assert_eq!(sm100, vec![[26, 26, 26]]);
                // a unit between the known steps (e.g. 80 KiB = 21) is refused, nothing written
                assert!(run_at(&prog, &p, g, bl, Step::Forced(21)).is_err());
                sets += 1;
            }
        }
    }
    assert_eq!(sets, 24);
}
