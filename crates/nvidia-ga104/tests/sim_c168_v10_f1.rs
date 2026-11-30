//! T325 (C-168 p.3, v10 phase F1, session 313; plan and predictions R1–R9 in `docs/C-168_V10_F16_PROPUNERE.md`,
//! written before the code): `mm_tc_v10_nt` / `mm_tc_v10n_nt` = `tools/nak/mm_tc_v9.comp` with `-DOPB_T -DOPF16`
//! (Mesa NAK 26.3.1), A and B read as f16. Two kinds of checks:
//! - CALCUL on the NAK listings (R2, R3): 6 / 4 `ld.global…b128` per K slice (v10n / v10; v9: 12 / 8), no `f2fp` in
//!   the loop, the same 32 `hmma` / 1 barrier / ldsm as v9, registers ≤ v9's (the same blocks per SM);
//! - SIMULARE (R4): through our pushbuffer + QMD in the command-processor model, v10 on the f16 copies (rounded to
//!   nearest-even, `mm_tc_v10::to_f16`) gives the same bits as `mm_tc` and as `mm_tc_v9*_nt` on the f32 operands, with
//!   the QMD at the 64 KiB step and at 100 KiB, with and without BIAS; everything not its own is refused.
//!
//! Nothing here runs on the RTX 3070 Ti: the bits on the board and the speed (R5, R6) are predictions, not results.

use gpu_compute::mm_tc::Product;
use gpu_sim::cmdproc::{
    CommandProcessor, MM_TC_NEEDS, MM_TC_V9_NEEDS, MM_TC_V9N_NEEDS, MM_TC_V10_NEEDS,
    MM_TC_V10N_NEEDS, Needs, ProgramFn, mm_tc_on_cpu, mm_tc_v9_nt_on_cpu, mm_tc_v9n_nt_on_cpu,
    mm_tc_v10_nt_on_cpu, mm_tc_v10n_nt_on_cpu,
};
use nvidia_ga104::mm_tc::{self as tc, MM_TC};
use nvidia_ga104::mm_tc_v9::{self as v9, V9_NT, V9N_NT};
use nvidia_ga104::mm_tc_v10::{self as v10, PROGRAMS, V10_NT, V10N_NT, to_f16};
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::qmd::{ComputeQmd, SM_CONFIG_STEP_100K, SharedMemory};
use nvidia_rm570::regs::clc7c0 as c;

const LISTINGS: [&str; 2] = [
    include_str!("../../../tools/nak/out2/mm_tc_v10_nt.sm86.txt"),
    include_str!("../../../tools/nak/out2/mm_tc_v10n_nt.sm86.txt"),
];
const LISTINGS_V9: [&str; 2] = [
    include_str!("../../../tools/nak/out2/mm_tc_v9_nt.sm86.txt"),
    include_str!("../../../tools/nak/out2/mm_tc_v9n_nt.sm86.txt"),
];

/// The lines of the K loop (T313's rule): from the block holding the first `ldsm` to the back edge after the barrier.
fn k_loop(listing: &str) -> Vec<&str> {
    let lines: Vec<&str> = listing.lines().collect();
    let first = lines.iter().position(|l| l.contains("ldsm")).unwrap();
    let start = (0..first)
        .rev()
        .find(|&i| lines[i].starts_with("block"))
        .unwrap();
    let bar = (first..lines.len())
        .find(|&i| lines[i].contains("bar.sync"))
        .unwrap();
    let end = (bar..lines.len())
        .find(|&i| lines[i].contains("bra pT L1"))
        .unwrap();
    lines[start + 1..=end].to_vec()
}

fn op(l: &str) -> &str {
    let s = l.split("//").next().unwrap().trim();
    let w: Vec<&str> = s.split_whitespace().collect();
    if w.len() >= 3 && w[1] == "=" {
        w[2]
    } else {
        w.first().copied().unwrap_or("")
    }
}

fn is_mem_or_ctl(o: &str) -> bool {
    [
        "ldsm", "ld.", "st.", "f2fp", "bar", "membar", "cctl", "nop", "bra", "ldc",
    ]
    .iter()
    .any(|p| o.starts_with(p))
}

/// (b128 global loads, f2fp, shared stores, shared stores of 128 bits, integer + mov, hmma, bar, ldsm) in the loop.
fn counts(t: &str) -> [usize; 8] {
    let body = k_loop(t);
    let n = |w: &str| body.iter().filter(|l| l.contains(w)).count();
    let int_mov = body
        .iter()
        .map(|l| op(l))
        .filter(|o| !o.is_empty() && !o.starts_with("hmma") && !is_mem_or_ctl(o))
        .count();
    let sts = body
        .iter()
        .filter(|l| op(l).starts_with("st.shared"))
        .count();
    let sts128 = body
        .iter()
        .filter(|l| op(l).starts_with("st.shared") && l.contains("b128"))
        .count();
    [
        n("ld.global.a64.constant.b128"),
        body.iter().filter(|l| op(l).starts_with("f2fp")).count(),
        sts,
        sts128,
        int_mov,
        n("hmma.m16n8k16.f32"),
        n("bar.sync"),
        n("ldsm"),
    ]
}

#[test]
fn t325a_listings_r2_r3() {
    for (i, p) in PROGRAMS.iter().enumerate() {
        let t = LISTINGS[i];
        assert!(
            t.contains("Spills to mem: 0") && t.contains("SLM size: 0"),
            "{}",
            p.name
        );
        assert!(
            t.contains(&format!("Num GPRs: {}", p.registers)),
            "{}",
            p.name
        );
        assert!(
            t.contains(&format!("Shared size: {}", p.shared().bytes)),
            "{}",
            p.name
        );
        assert!(t.contains("c[0x0][+0x700]"), "push constants {}", p.name);
        let q = if p.narrow { V9N_NT } else { V9_NT };
        let [ldg, f2fp, sts, sts128, int_mov, hmma, bar, ldsm] = counts(t);
        let [ldg9, f2fp9, sts9, _, int_mov9, hmma9, bar9, ldsm9] = counts(LISTINGS_V9[i]);
        println!(
            "kt c325 R2 CALCUL {}: ld.b128 {ldg} (v9 {ldg9}), f2fp {f2fp} (v9 {f2fp9}), st.shared {sts} din care b128 {sts128} (v9 {sts9}), intregi+mov {int_mov} (v9 {int_mov9}), hmma {hmma}, bar {bar}, ldsm {ldsm}; registre {} (v9 {})",
            p.name, p.registers, q.registers
        );
        // R2: half the loads, no conversion; the tensor part unchanged
        assert_eq!(ldg, if p.narrow { 6 } else { 4 }, "{}", p.name);
        assert_eq!(ldg * 2, ldg9, "{}", p.name);
        assert_eq!(f2fp, 0, "{}", p.name);
        // one 128-bit shared store per load unit (the 8 halves unchanged), nothing narrower
        assert_eq!((sts, sts128), (ldg, ldg), "{}", p.name);
        assert_eq!(sts9, 4 * ldg, "{}", p.name);
        assert!(f2fp9 > 0);
        assert_eq!((hmma, bar, ldsm), (hmma9, bar9, ldsm9), "{}", p.name);
        assert_eq!(hmma, 32);
        // R3
        assert!(p.registers <= q.registers, "{}", p.name);
    }
}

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
    /// The operands written as f16 copies (v10) instead of f32.
    f16: bool,
}

#[derive(Clone, Copy)]
enum Step {
    Own,
    At100k,
}

fn run_at(
    prog: &Run<'_>,
    p: &Product<'_>,
    grid: [u32; 3],
    block: [u32; 3],
    da: u64,
    step: Step,
) -> Result<Vec<u32>, gpu_core::error::GpuError> {
    let mut cp = CommandProcessor::new();
    cp.register_program_with_needs(prog.code, prog.run, prog.needs);
    cp.mem.write(PROG, prog.code);
    let mut ar = args(p);
    ar.a += da;
    cp.mem.write(CBUF, &ar.cbuf().unwrap());
    if prog.f16 {
        cp.mem.write(A + da, &to_f16(&p.a[..p.m * p.k]));
        cp.mem.write(B, &to_f16(&p.b[..p.k * p.n]));
    } else {
        cp.mem.write_f32s(A + da, &p.a[..p.m * p.k]);
        cp.mem.write_f32s(B, &p.b[..p.k * p.n]);
    }
    if let Some(bias) = p.bias {
        cp.mem.write_f32s(BIAS, bias);
    }
    cp.mem.write_f32s(C, &vec![SENTINEL; p.m * p.n + 16]);
    cp.mem.write_u32(SEM, 0);
    let q = ComputeQmd {
        program_va: PROG,
        registers: prog.registers,
        cbuf0_va: CBUF,
        cbuf0_size: tc::CBUF_BYTES as u32,
        grid,
        block,
        release: Some((SEM, 1)),
    };
    let qb = match step {
        Step::Own => q.to_bytes_with_shared(&prog.shared).unwrap(),
        Step::At100k => q
            .to_bytes_with_sm_config_ga10x(&prog.shared, SM_CONFIG_STEP_100K)
            .unwrap(),
    };
    cp.mem.write(QMD, &qb);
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
    let bytes: Vec<u8> = w[..n].iter().flat_map(|x| x.to_le_bytes()).collect();
    cp.mem.write(PUSH, &bytes);
    let e = push::gpfifo_entry(PUSH, n as u32, false).unwrap();
    cp.run_gpfifo(&[(e.entry0, e.entry1)])?;
    assert_eq!(cp.mem.read_u32(SEM).unwrap(), 1);
    let got = cp.mem.read_f32s(C, p.m * p.n + 16).unwrap();
    assert!(
        got[p.m * p.n..].iter().all(|&x| x == SENTINEL),
        "wrote after C"
    );
    Ok(got[..p.m * p.n].iter().map(|x| x.to_bits()).collect())
}

#[test]
fn t325b_r4_same_bits_as_mm_tc_and_v9_and_the_refusals() {
    let base = Run {
        code: MM_TC,
        run: mm_tc_on_cpu,
        needs: MM_TC_NEEDS,
        registers: tc::REGISTERS,
        shared: tc::SHARED,
        f16: false,
    };
    let mut r = rng(0x168_0325);
    let mut sets = 0;
    for p10 in PROGRAMS {
        let (run, needs, run9, needs9, p9) = if p10.narrow {
            (
                mm_tc_v10n_nt_on_cpu as ProgramFn,
                MM_TC_V10N_NEEDS,
                mm_tc_v9n_nt_on_cpu as ProgramFn,
                MM_TC_V9N_NEEDS,
                V9N_NT,
            )
        } else {
            (
                mm_tc_v10_nt_on_cpu as ProgramFn,
                MM_TC_V10_NEEDS,
                mm_tc_v9_nt_on_cpu as ProgramFn,
                MM_TC_V9_NEEDS,
                V9_NT,
            )
        };
        let prog = Run {
            code: p10.code,
            run,
            needs,
            registers: p10.registers,
            shared: p10.shared(),
            f16: true,
        };
        let prog9 = Run {
            code: p9.code,
            run: run9,
            needs: needs9,
            registers: p9.registers,
            shared: p9.shared(),
            f16: false,
        };
        let w = p10.block_ncols() as usize;
        for &(m, k, n) in &[(128usize, 32usize, w), (256, 64, 2 * w), (128, 160, 3 * w)] {
            for bias_on in [false, true] {
                let flags = tc::TB | if bias_on { tc::BIAS } else { 0 };
                // A (m × k) and B (n × k), both K-major; a few values at the edges of f16 (ties, subnormals, ±65 504)
                let mut a: Vec<f32> = (0..m * k).map(|_| r()).collect();
                let mut b: Vec<f32> = (0..k * n).map(|_| r()).collect();
                a[1] = 1.0 + 1.0 / 2048.0;
                a[2] = 3.0e-6;
                a[3] = -65504.0 / 1024.0;
                b[1] = 1.0 + 3.0 / 2048.0;
                b[2] = 1.0e-8;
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
                assert_eq!(
                    v10::pick(&ar, p10.narrow),
                    Some(p10),
                    "{} {m}x{k}x{n}",
                    p10.name
                );
                assert_eq!(v9::pick(&ar, p10.narrow), Some(p9));
                let want = run_at(&base, &p, ar.grid(), tc::BLOCK, 0, Step::Own).unwrap();
                let want9 = run_at(&prog9, &p, p9.grid(&ar), p9.block(), 0, Step::Own).unwrap();
                assert_eq!(want9, want);
                for step in [Step::Own, Step::At100k] {
                    let got = run_at(&prog, &p, p10.grid(&ar), p10.block(), 0, step).unwrap();
                    assert_eq!(got, want, "{} {m}x{k}x{n} bias {bias_on}", p10.name);
                }
                // refusals: A not 16-byte aligned, a block not its own, a grid one block short, other forms
                assert!(run_at(&prog, &p, p10.grid(&ar), p10.block(), 8, Step::Own).is_err());
                let other = if p10.narrow { [256, 1, 1] } else { [128, 1, 1] };
                assert!(run_at(&prog, &p, p10.grid(&ar), other, 0, Step::Own).is_err());
                let mut g = p10.grid(&ar);
                g[0] -= 1;
                assert!(run_at(&prog, &p, g, p10.block(), 0, Step::Own).is_err());
                for t in [0, tc::TA, tc::TA | tc::TB] {
                    let q = Product {
                        flags: t | (flags & tc::BIAS),
                        ..p
                    };
                    assert!(!v10::fits(&p10, &args(&q)));
                    assert!(run_at(&prog, &q, p10.grid(&ar), p10.block(), 0, Step::Own).is_err());
                }
                sets += 1;
            }
        }
        // k % 32 and n % block width refused
        let m = 128usize;
        let a = vec![0.5f32; m * 48];
        let b = vec![0.25f32; 48 * (w + 32)];
        for (kk, nn) in [(48usize, w), (32, w + 32)] {
            let p = Product {
                a: &a,
                b: &b,
                bias: None,
                m,
                n: nn,
                k: kk,
                flags: tc::TB,
            };
            assert!(!v10::fits(&p10, &args(&p)));
            let g = [nn.div_ceil(w) as u32, 1, 1];
            assert!(
                run_at(&prog, &p, g, p10.block(), 0, Step::Own).is_err(),
                "{} {kk} {nn}",
                p10.name
            );
        }
    }
    assert_eq!(sets, 12);
    println!(
        "kt c325 R4 SIMULARE: v10 / v10n _nt pe copiile f16 = mm_tc = v9 _nt pe f32, bit cu bit, {sets} seturi x (64 + 100 KiB); refuzurile nu scriu nimic"
    );
}

/// An ∞ in a copy (an f32 above 65 504 rounded by the producer) is refused, as `mm_tc` refuses the f32 itself: the
/// model does not guess what the board does with it.
#[test]
fn t325c_infinity_in_a_copy_is_refused() {
    let p10 = V10N_NT;
    let (m, k, n) = (128usize, 32usize, 64usize);
    let mut a = vec![0.5f32; m * k];
    a[5] = 70_000.0;
    let b = vec![0.25f32; k * n];
    let p = Product {
        a: &a,
        b: &b,
        bias: None,
        m,
        n,
        k,
        flags: tc::TB,
    };
    let prog = Run {
        code: p10.code,
        run: mm_tc_v10n_nt_on_cpu,
        needs: MM_TC_V10N_NEEDS,
        registers: p10.registers,
        shared: p10.shared(),
        f16: true,
    };
    let ar = args(&p);
    assert!(run_at(&prog, &p, p10.grid(&ar), p10.block(), 0, Step::Own).is_err());
    let _ = V10_NT;
}
