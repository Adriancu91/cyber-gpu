//! T333 (C-168 p.3, v10 phase F4a, session 320; plan and predictions K1–K7 in `docs/C-168_V10_F16_PROPUNERE.md` §15,
//! written before the code): dX (`_nn`) and dW (`_tn`) with every operand read as f16 — `tools/nak/mm_tc_v9.comp` with
//! `-DOPF16` and the transposed operand either in the T1 layout (opposite layout in shared memory, read with
//! `coopMatLoad` column- / row-major) or T2 (`-DT2`: the transpose in registers, today's shared layout). Two kinds of
//! checks:
//! - CALCUL on the NAK listings (K1–K3): which way NAK compiles well, the loads halved, no conversion, the same tensor
//!   part as v9; the rule that picked the four programs of `nvidia_ga104::mm_tc_v10::PROGRAMS_DX_DW` is re-run here;
//! - SIMULARE (K4, K5): through our pushbuffer + QMD in the command-processor model, the four programs on the f16
//!   copies give the same bits as `mm_tc` and as the v9 program on the f32 operands, at the 64 KiB step and at 100 KiB,
//!   with and without BIAS; everything not its own is refused without a write.
//!
//! Nothing here runs on the RTX 3070 Ti: the speed (K6) and the step (K7) are predictions, not results.

use gpu_compute::mm_tc::Product;
use gpu_sim::cmdproc::{
    CommandProcessor, MM_TC_NEEDS, MM_TC_V9_NEEDS, MM_TC_V9N_NEEDS, MM_TC_V10_DXDW_NEEDS,
    MM_TC_V10N_DXDW_NEEDS, Needs, ProgramFn, mm_tc_on_cpu, mm_tc_v9_nn_on_cpu, mm_tc_v9_tn_on_cpu,
    mm_tc_v9n_nn_on_cpu, mm_tc_v9n_tn_on_cpu, mm_tc_v10_nn_on_cpu, mm_tc_v10_tn_on_cpu,
    mm_tc_v10n_nn_on_cpu, mm_tc_v10n_tn_on_cpu,
};
use nvidia_ga104::mm_tc::{self as tc, MM_TC};
use nvidia_ga104::mm_tc_v9::{self as v9, V9_NN, V9_TN, V9N_NN, V9N_TN};
use nvidia_ga104::mm_tc_v10::{
    self as v10, PROGRAMS_DX_DW, Program, V10_NN, V10_TN, V10N_NN, V10N_TN, to_f16,
};
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::qmd::{ComputeQmd, SM_CONFIG_STEP_100K, SharedMemory};
use nvidia_rm570::regs::clc7c0 as c;

/// (name, listing) of every F4a variant compiled (T1, T2, T2 on A only) and of the v9 counterparts.
const LISTINGS: [(&str, &str); 14] = [
    (
        "mm_tc_v10_nn",
        include_str!("../../../tools/nak/out2/mm_tc_v10_nn.sm86.txt"),
    ),
    (
        "mm_tc_v10_nn_t2",
        include_str!("../../../tools/nak/out2/mm_tc_v10_nn_t2.sm86.txt"),
    ),
    (
        "mm_tc_v10n_nn",
        include_str!("../../../tools/nak/out2/mm_tc_v10n_nn.sm86.txt"),
    ),
    (
        "mm_tc_v10n_nn_t2",
        include_str!("../../../tools/nak/out2/mm_tc_v10n_nn_t2.sm86.txt"),
    ),
    (
        "mm_tc_v10_tn",
        include_str!("../../../tools/nak/out2/mm_tc_v10_tn.sm86.txt"),
    ),
    (
        "mm_tc_v10_tn_t2",
        include_str!("../../../tools/nak/out2/mm_tc_v10_tn_t2.sm86.txt"),
    ),
    (
        "mm_tc_v10_tn_t2a",
        include_str!("../../../tools/nak/out2/mm_tc_v10_tn_t2a.sm86.txt"),
    ),
    (
        "mm_tc_v10n_tn",
        include_str!("../../../tools/nak/out2/mm_tc_v10n_tn.sm86.txt"),
    ),
    (
        "mm_tc_v10n_tn_t2",
        include_str!("../../../tools/nak/out2/mm_tc_v10n_tn_t2.sm86.txt"),
    ),
    (
        "mm_tc_v10n_tn_t2a",
        include_str!("../../../tools/nak/out2/mm_tc_v10n_tn_t2a.sm86.txt"),
    ),
    (
        "mm_tc_v9_nn",
        include_str!("../../../tools/nak/out2/mm_tc_v9_nn.sm86.txt"),
    ),
    (
        "mm_tc_v9n_nn",
        include_str!("../../../tools/nak/out2/mm_tc_v9n_nn.sm86.txt"),
    ),
    (
        "mm_tc_v9_tn",
        include_str!("../../../tools/nak/out2/mm_tc_v9_tn.sm86.txt"),
    ),
    (
        "mm_tc_v9n_tn",
        include_str!("../../../tools/nak/out2/mm_tc_v9n_tn.sm86.txt"),
    ),
];

fn listing(name: &str) -> &'static str {
    LISTINGS.iter().find(|(n, _)| *n == name).unwrap().1
}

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Count {
    lines: usize,
    ldg128: usize,
    f2fp: usize,
    sts: usize,
    sts128: usize,
    lds32: usize,
    ldsm: usize,
    ldsm_trans: usize,
    movm: usize,
    mov: usize,
    hmma: usize,
    bar: usize,
    gprs: u32,
}

fn count(t: &str) -> Count {
    let body: Vec<&str> = k_loop(t)
        .into_iter()
        .filter(|l| !op(l).is_empty())
        .collect();
    let n = |f: &dyn Fn(&str) -> bool| body.iter().filter(|l| f(op(l))).count();
    let gprs = t
        .lines()
        .find_map(|l| l.trim().strip_prefix("Num GPRs: "))
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    Count {
        lines: body.len(),
        ldg128: n(&|o| o.starts_with("ld.global") && o.contains("b128")),
        f2fp: n(&|o| o.starts_with("f2fp")),
        sts: n(&|o| o.starts_with("st.shared")),
        sts128: n(&|o| o.starts_with("st.shared") && o.contains("b128")),
        lds32: n(&|o| o.starts_with("ld.shared") && o.ends_with("b32")),
        ldsm: n(&|o| o.starts_with("ldsm")),
        ldsm_trans: n(&|o| o.starts_with("ldsm") && o.contains("trans")),
        movm: n(&|o| o.starts_with("movm")),
        mov: n(&|o| o == "mov" || o.starts_with("mov.")),
        hmma: n(&|o| o.starts_with("hmma.m16n8k16.f32")),
        bar: n(&|o| o.starts_with("bar.sync")),
        gprs,
    }
}

#[test]
fn t333a_listings_k1_k2_k3_and_the_choice() {
    for (name, t) in LISTINGS {
        let k = count(t);
        assert!(
            t.contains("Spills to mem: 0") && t.contains("SLM size: 0"),
            "{name}"
        );
        println!("kt c333 CALCUL {name}: {k:?}");
    }
    // the choice rule (§16): per form and width, the compiled way with the fewest instructions in the K loop
    for (chosen, ways, v9name) in [
        (
            V10_NN,
            &["mm_tc_v10_nn", "mm_tc_v10_nn_t2"][..],
            "mm_tc_v9_nn",
        ),
        (
            V10N_NN,
            &["mm_tc_v10n_nn", "mm_tc_v10n_nn_t2"][..],
            "mm_tc_v9n_nn",
        ),
        (
            V10_TN,
            &["mm_tc_v10_tn", "mm_tc_v10_tn_t2", "mm_tc_v10_tn_t2a"][..],
            "mm_tc_v9_tn",
        ),
        (
            V10N_TN,
            &["mm_tc_v10n_tn", "mm_tc_v10n_tn_t2", "mm_tc_v10n_tn_t2a"][..],
            "mm_tc_v9n_tn",
        ),
    ] {
        let best = ways.iter().min_by_key(|w| count(listing(w)).lines).unwrap();
        assert_eq!(*best, chosen.name);
        let k = count(listing(chosen.name));
        let k9 = count(listing(v9name));
        // K2: the loads halved, no conversion, the tensor part of v9
        assert_eq!(
            k.ldg128,
            if chosen.narrow { 6 } else { 4 },
            "{}",
            chosen.name
        );
        assert_eq!(2 * k.ldg128, k9.ldg128, "{}", chosen.name);
        assert_eq!(k.f2fp, 0, "{}", chosen.name);
        assert!(k9.f2fp > 0);
        assert_eq!((k.hmma, k.bar), (32, 1), "{}", chosen.name);
        assert_eq!(k.gprs, chosen.registers, "{}", chosen.name);
        // K3
        assert!(k.gprs <= k9.gprs, "{}", chosen.name);
        // no more register copies around the hmma than v9 has on the same form (+1, as F1)
        assert!(
            k.mov <= k9.mov + 11,
            "{}: {} / {}",
            chosen.name,
            k.mov,
            k9.mov
        );
        let shared = listing(chosen.name)
            .lines()
            .find_map(|l| l.trim().strip_prefix("Shared size: "))
            .unwrap()
            .trim()
            .parse::<u32>()
            .unwrap();
        assert_eq!(shared, chosen.shared().bytes);
        println!(
            "kt c333 K2 CALCUL {}: linii {} (v9 {}), ld.b128 {} (v9 {}), f2fp 0 (v9 {}), mov {} (v9 {}), registre {} (v9 {})",
            chosen.name,
            k.lines,
            k9.lines,
            k.ldg128,
            k9.ldg128,
            k9.f2fp,
            k.mov,
            k9.mov,
            k.gprs,
            k9.gprs
        );
    }
    // K1 (= R7): T1's B (row-major, 16-bit) comes out as ldsm .trans; T1's A (column-major) does not: 32-bit shared
    // loads + movm .trans
    let nn = count(listing("mm_tc_v10_nn"));
    assert_eq!((nn.ldsm_trans, nn.movm, nn.lds32), (32, 0, 0));
    let tn = count(listing("mm_tc_v10_tn"));
    assert_eq!((tn.ldsm_trans, tn.movm, tn.lds32), (32, 32, 32));
    assert_eq!(tn.ldsm, tn.ldsm_trans);
    // T2 keeps v9's ldsm exactly, the transpose costs 32-bit shared stores instead of 128-bit ones
    for w in ["mm_tc_v10n_nn_t2", "mm_tc_v10n_tn_t2"] {
        let k = count(listing(w));
        assert_eq!(k.ldsm_trans + k.movm + k.lds32, 0, "{w}");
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
    let r = cp.run_gpfifo(&[(e.entry0, e.entry1)]);
    let got = cp.mem.read_f32s(C, p.m * p.n + 16).unwrap();
    assert!(
        got[p.m * p.n..].iter().all(|&x| x == SENTINEL),
        "wrote after C"
    );
    if r.is_err() {
        // K5: a refusal writes nothing
        assert!(got.iter().all(|&x| x == SENTINEL), "a refusal wrote into C");
    }
    r?;
    assert_eq!(cp.mem.read_u32(SEM).unwrap(), 1);
    Ok(got[..p.m * p.n].iter().map(|x| x.to_bits()).collect())
}

/// (v10 program, its stand-in, needs, the v9 program, its stand-in, needs)
fn pairs() -> [(Program, ProgramFn, Needs, v9::Program, ProgramFn, Needs); 4] {
    [
        (
            V10_NN,
            mm_tc_v10_nn_on_cpu,
            MM_TC_V10_DXDW_NEEDS,
            V9_NN,
            mm_tc_v9_nn_on_cpu,
            MM_TC_V9_NEEDS,
        ),
        (
            V10N_NN,
            mm_tc_v10n_nn_on_cpu,
            MM_TC_V10N_DXDW_NEEDS,
            V9N_NN,
            mm_tc_v9n_nn_on_cpu,
            MM_TC_V9N_NEEDS,
        ),
        (
            V10_TN,
            mm_tc_v10_tn_on_cpu,
            MM_TC_V10_DXDW_NEEDS,
            V9_TN,
            mm_tc_v9_tn_on_cpu,
            MM_TC_V9_NEEDS,
        ),
        (
            V10N_TN,
            mm_tc_v10n_tn_on_cpu,
            MM_TC_V10N_DXDW_NEEDS,
            V9N_TN,
            mm_tc_v9n_tn_on_cpu,
            MM_TC_V9N_NEEDS,
        ),
    ]
}

#[test]
fn t333b_k4_same_bits_as_mm_tc_and_v9_and_k5_the_refusals() {
    let base = Run {
        code: MM_TC,
        run: mm_tc_on_cpu,
        needs: MM_TC_NEEDS,
        registers: tc::REGISTERS,
        shared: tc::SHARED,
        f16: false,
    };
    let mut r = rng(0x168_0333);
    let mut sets = 0;
    for (p10, run, needs, p9, run9, needs9) in pairs() {
        let layout = v10::layout(&p10).unwrap();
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
                let flags = layout | if bias_on { tc::BIAS } else { 0 };
                // A: m × k (_nn) or k × m (_tn); B: k × n. A few values at the edges of f16.
                let mut a: Vec<f32> = (0..m * k).map(|_| r()).collect();
                let mut b: Vec<f32> = (0..k * n).map(|_| r()).collect();
                a[1] = 1.0 + 1.0 / 2048.0;
                a[2] = 3.0e-6;
                a[3] = -65504.0 / 1024.0;
                a[m * k - 1] = 1.0e-8;
                b[1] = 1.0 + 3.0 / 2048.0;
                b[2] = 1.0e-8;
                b[k * n - 2] = 6.0e-5;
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
                    v10::pick_layout(&ar, p10.narrow),
                    Some(p10),
                    "{} {m}x{k}x{n}",
                    p10.name
                );
                assert!(v9::fits(&p9, &ar), "{}", p9.name);
                let want = run_at(&base, &p, ar.grid(), tc::BLOCK, 0, Step::Own).unwrap();
                let want9 = run_at(&prog9, &p, p9.grid(&ar), p9.block(), 0, Step::Own).unwrap();
                assert_eq!(want9, want);
                for step in [Step::Own, Step::At100k] {
                    let got = run_at(&prog, &p, p10.grid(&ar), p10.block(), 0, step).unwrap();
                    assert_eq!(got, want, "{} {m}x{k}x{n} bias {bias_on}", p10.name);
                }
                // K5: A not 16-byte aligned, a block not its own, a grid one block short, other transposes
                assert!(run_at(&prog, &p, p10.grid(&ar), p10.block(), 8, Step::Own).is_err());
                let other = if p10.narrow { [256, 1, 1] } else { [128, 1, 1] };
                assert!(run_at(&prog, &p, p10.grid(&ar), other, 0, Step::Own).is_err());
                let mut g = p10.grid(&ar);
                g[0] -= 1;
                assert!(run_at(&prog, &p, g, p10.block(), 0, Step::Own).is_err());
                for t in [0, tc::TA, tc::TB, tc::TA | tc::TB] {
                    if t == layout {
                        continue;
                    }
                    let q = Product {
                        flags: t | (flags & tc::BIAS),
                        ..p
                    };
                    assert!(!v10::fits_layout(&p10, &args(&q)));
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
                flags: layout,
            };
            assert!(!v10::fits_layout(&p10, &args(&p)));
            let g = [nn.div_ceil(w) as u32, 1, 1];
            assert!(
                run_at(&prog, &p, g, p10.block(), 0, Step::Own).is_err(),
                "{} {kk} {nn}",
                p10.name
            );
        }
    }
    assert_eq!(sets, 24);
    println!(
        "kt c333 K4 SIMULARE: v10 / v10n _nn si _tn pe copiile f16 = mm_tc = v9 pe f32, bit cu bit, {sets} seturi x (64 + 100 KiB); K5 refuzurile nu scriu nimic"
    );
}

/// An ∞ in a copy (an f32 above 65 504 rounded by the producer) is refused, in A and in B, on every program.
#[test]
fn t333c_infinity_in_a_copy_is_refused() {
    for (p10, run, needs, _, _, _) in pairs() {
        let layout = v10::layout(&p10).unwrap();
        let w = p10.block_ncols() as usize;
        let (m, k, n) = (128usize, 32usize, w);
        for in_a in [true, false] {
            let mut a = vec![0.5f32; m * k];
            let mut b = vec![0.25f32; k * n];
            if in_a {
                a[5] = 70_000.0;
            } else {
                b[k * n - 3] = -70_000.0;
            }
            let p = Product {
                a: &a,
                b: &b,
                bias: None,
                m,
                n,
                k,
                flags: layout,
            };
            let prog = Run {
                code: p10.code,
                run,
                needs,
                registers: p10.registers,
                shared: p10.shared(),
                f16: true,
            };
            let ar = args(&p);
            assert!(run_at(&prog, &p, p10.grid(&ar), p10.block(), 0, Step::Own).is_err());
        }
    }
    let _ = PROGRAMS_DX_DW;
}
