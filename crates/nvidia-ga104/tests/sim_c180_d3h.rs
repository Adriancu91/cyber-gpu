//! T407 (C-180 step 1, `docs/C-180_D3H_PLAN.md`, session 378): the rate probe with f16 sums — `mm_tc_d3h` (f16
//! accumulators for the whole K loop) and `mm_tc_d3p` (f16 sums per K slice of 32, promoted into f32), both
//! `tools/nak/mm_tc_v9.comp` with `-DV9N -DOPB_T -DDIAG_NOLDG` + `-DACC16` / `-DACC16P` (NAK 26.3.1).
//! - T407a, CALCUL on the NAK listings (H0): no spill, the same shared memory as `d3`; the K loop runs 32
//!   `hmma.m16n8k16.f16` (zero `.f32`), the same 16 `ldsm` and one barrier, no global load; d3p adds 64 `f2f` + 64 `fadd`
//!   per slice; `d3`'s own listing is unchanged (32 `hmma…f32`);
//! - T407b, SIMULARE: through our pushbuffer + QMD (64 KiB and 100 KiB) in the command-processor model (a HYPOTHESIS
//!   for the f16 sums, `gpu_compute::f16sum`), the result passes the bound `mm_tc_diag::loop_ran`, half of it does not,
//!   and the refusals are `d3`'s.
//!
//! Nothing here runs on the RTX 3070 Ti. The times are the probe's job (H1–H3), not this test's.

use gpu_compute::mm_tc::Product;
use gpu_sim::cmdproc::{
    CommandProcessor, MM_TC_D3H_NEEDS, Needs, ProgramFn, mm_tc_d3h_on_cpu, mm_tc_d3p_on_cpu,
};
use nvidia_ga104::mm_tc as tc;
use nvidia_ga104::mm_tc_diag::{self as d, C180_BASELINE, C180_PROGRAMS, SumF16};
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::qmd::{ComputeQmd, SM_CONFIG_STEP_100K, SharedMemory};
use nvidia_rm570::regs::clc7c0 as c;

const D3: &str = include_str!("../../../tools/nak/out2/mm_tc_d3_noldg.sm86.txt");
const LISTINGS: [&str; 2] = [
    include_str!("../../../tools/nak/out2/mm_tc_d3h.sm86.txt"),
    include_str!("../../../tools/nak/out2/mm_tc_d3p.sm86.txt"),
];

/// One block of a listing: its label and its operations (without comments).
struct Block {
    label: String,
    ops: Vec<String>,
}

fn blocks(listing: &str) -> Vec<Block> {
    let mut out: Vec<Block> = Vec::new();
    let mut open = false;
    for l in listing.lines() {
        if let Some(rest) = l.strip_prefix("block.u ") {
            // "block.u 132 L198 [1] -> {"
            let w: Vec<&str> = rest.split_whitespace().collect();
            out.push(Block {
                label: w[1].to_string(),
                ops: Vec::new(),
            });
            open = true;
            continue;
        }
        let s = l.split("//").next().unwrap().trim();
        if s.starts_with('}') {
            open = false;
            continue;
        }
        if s.is_empty() || !open {
            continue;
        }
        out.last_mut().unwrap().ops.push(s.to_string());
    }
    out
}

/// The operation name of one line (`rX = op ...` or `op ...`).
fn op(s: &str) -> &str {
    let w: Vec<&str> = s.split_whitespace().collect();
    if w.len() >= 3 && w[1] == "=" {
        w[2]
    } else {
        w[0]
    }
}

/// The K loop: from the block that follows the loop header (`bra !up0 L198` in all four listings) to the block with
/// the back edge `bra pT L1`, in listing order.
fn loop_blocks(listing: &str) -> Vec<Block> {
    let all = blocks(listing);
    let start = all.iter().position(|b| b.label == "L198").unwrap();
    let end = (start..all.len())
        .find(|&i| all[i].ops.iter().any(|o| o.contains("bra pT L1")))
        .unwrap();
    all.into_iter().skip(start).take(end - start + 1).collect()
}

/// The ops that run per slice when the diagnostic test is false: a block whose only entry is a `bra !up0 <next>` that
/// skips it (its single predecessor ends with a branch to the block after it) is skipped.
fn run_ops(listing: &str) -> Vec<String> {
    let bl = loop_blocks(listing);
    let mut out = Vec::new();
    for (i, b) in bl.iter().enumerate() {
        let skipped = i > 0
            && i + 1 < bl.len()
            && bl[i - 1]
                .ops
                .last()
                .is_some_and(|o| o.starts_with("bra !up0 ") && o.ends_with(&bl[i + 1].label));
        if !skipped {
            out.extend(b.ops.iter().cloned());
        }
    }
    out
}

fn count(ops: &[String], w: &str) -> usize {
    ops.iter().filter(|o| op(o).starts_with(w)).count()
}

#[test]
fn t407a_h0_listings() {
    let d3 = run_ops(D3);
    assert_eq!(d3.len(), 97, "d3 runs 97 ops per slice (session 301)");
    assert_eq!(count(&d3, "hmma.m16n8k16.f32"), 32);
    let want_extra = [(0usize, 0usize), (64, 64)];
    for (i, (p, kind)) in C180_PROGRAMS.iter().enumerate() {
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
        assert!(p.registers <= C180_BASELINE.registers, "{}", p.name);
        assert!(
            t.contains(&format!("Shared size: {}", p.shared().bytes)),
            "{}",
            p.name
        );
        let run = run_ops(t);
        println!("{} ({kind:?}): {} ops run per slice", p.name, run.len());
        // 118 = d3's 97 + 20 mov (NAK copies some f16 accumulators) + 1 nop; 268 = + 64 f2f + 64 fadd + movs / nops
        assert_eq!(run.len(), [118, 268][i], "{}", p.name);
        if i == 0 {
            assert_eq!(count(&run, "mov"), 38, "{}", p.name);
        }
        assert_eq!(count(&run, "hmma.m16n8k16.f16"), 32, "{}", p.name);
        assert_eq!(count(&run, "hmma.m16n8k16.f32"), 0, "{}", p.name);
        assert_eq!(count(&run, "hmma"), 32, "{}", p.name);
        assert_eq!(count(&run, "ldsm"), 16, "{}", p.name);
        assert_eq!(count(&run, "bar.sync"), 1, "{}", p.name);
        assert_eq!(count(&run, "ld.global"), 0, "{}", p.name);
        assert_eq!(count(&run, "st.shared"), 0, "{}", p.name);
        assert_eq!(count(&run, "f2f"), want_extra[i].0, "{}", p.name);
        assert_eq!(count(&run, "fadd"), want_extra[i].1, "{}", p.name);
        // nowhere in the program an f32-sum hmma
        assert!(!t.contains("hmma.m16n8k16.f32"), "{}", p.name);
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

fn run_at(
    prog: &Run<'_>,
    p: &Product<'_>,
    grid: [u32; 3],
    block: [u32; 3],
    step: Option<u32>,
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
        None => qm.to_bytes_with_shared(&prog.shared).unwrap(),
        Some(s) => qm.to_bytes_with_sm_config_ga10x(&prog.shared, s).unwrap(),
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

fn f16_run(p: &nvidia_ga104::mm_tc_v9::Program, kind: SumF16) -> Run<'_> {
    Run {
        code: p.code,
        run: match kind {
            SumF16::Whole => mm_tc_d3h_on_cpu,
            SumF16::PerSlice32 => mm_tc_d3p_on_cpu,
            SumF16::Promoted(_) => unreachable!("T407 runs d3h / d3p only (d3q: T413)"),
        },
        needs: MM_TC_D3H_NEEDS,
        registers: p.registers,
        shared: p.shared(),
    }
}

/// Operands in [0, 1] (what the probe asks for: no cancellation, so half a loop is far outside the bound).
fn unit(seed: u64) -> impl FnMut() -> f32 {
    let mut s = seed;
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 40) as f32 / (1u64 << 24) as f32
    }
}

#[test]
fn t407b_simulare_bound_and_refusals() {
    let mut r = unit(0x180_0407);
    let mut sets = 0;
    for &(m, k, n) in &[(128usize, 32usize, 64usize), (256, 96, 128), (128, 768, 64)] {
        for bias_on in [false, true] {
            let flags = tc::TB | if bias_on { tc::BIAS } else { 0 };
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
            assert!(d::fits(&ar));
            let (ta, tb) = d::tiled_operands(&a, &b, m, n, k).unwrap();
            for step in [64u32 << 10, SM_CONFIG_STEP_100K] {
                let want_unit = if step == SM_CONFIG_STEP_100K { 26 } else { 17 };
                for (dp, kind) in C180_PROGRAMS {
                    let (got, sm) = run_at(
                        &f16_run(&dp, kind),
                        &p,
                        C180_BASELINE.grid(&ar),
                        dp.block(),
                        Some(step),
                    )
                    .unwrap();
                    assert_eq!(sm, vec![[want_unit; 3]], "{}", dp.name);
                    let got: Vec<f32> = got.iter().map(|&x| f32::from_bits(x)).collect();
                    let bs = p.bias;
                    assert_eq!(
                        d::loop_ran(&got, &ta, &tb, bs, m, n, k, kind),
                        Ok(()),
                        "{} {m}x{k}x{n}",
                        dp.name
                    );
                    if k >= 64 {
                        // half the loop is caught
                        let half: Vec<f32> = got
                            .iter()
                            .enumerate()
                            .map(|(i, x)| {
                                (x - bs.map_or(0.0, |v| v[i % n])) / 2.0
                                    + bs.map_or(0.0, |v| v[i % n])
                            })
                            .collect();
                        assert!(
                            d::loop_ran(&half, &ta, &tb, bs, m, n, k, kind).is_err(),
                            "{}",
                            dp.name
                        );
                    }
                    sets += 1;
                }
            }
            // refusals as d3: another TA / TB pattern, a block or grid not its own
            for (dp, kind) in C180_PROGRAMS {
                let run = f16_run(&dp, kind);
                for t in [0, tc::TA, tc::TA | tc::TB] {
                    let q = Product {
                        flags: t | (flags & tc::BIAS),
                        ..p
                    };
                    assert!(!d::fits(&args(&q)));
                    assert!(
                        run_at(
                            &run,
                            &q,
                            C180_BASELINE.grid(&ar),
                            dp.block(),
                            Some(64 << 10)
                        )
                        .is_err()
                    );
                }
                assert!(
                    run_at(
                        &run,
                        &p,
                        C180_BASELINE.grid(&ar),
                        [256, 1, 1],
                        Some(64 << 10)
                    )
                    .is_err()
                );
                let mut g = C180_BASELINE.grid(&ar);
                g[0] -= 1;
                assert!(run_at(&run, &p, g, dp.block(), Some(64 << 10)).is_err());
            }
        }
    }
    assert_eq!(sets, 24);
}

/// The probe's form (qkv-513 at lot 6, as os-523's d3): both fit where d3 fits, the same grid.
#[test]
fn t407c_the_probe_form() {
    let fwd = tc::Args {
        a: 0x1000,
        b: 0x2000,
        c: 0x3000,
        bias: 0,
        m: 6144,
        n: 2304,
        k: 768,
        flags: tc::TB,
    };
    assert!(d::fits(&fwd));
    for (p, _) in C180_PROGRAMS {
        assert_eq!(p.grid(&fwd), C180_BASELINE.grid(&fwd));
        assert_eq!(p.grid(&fwd), [36, 48, 1]);
    }
    // FLOP of the form: 2 · 6144 · 2304 · 768 = 21.74 GFLOP; d3 0.539 ms = 40.3 TFLOP/s (os-523)
    let flop = 2.0 * 6144.0 * 2304.0 * 768.0;
    assert!((flop / 0.539e-3 / 1e12 - 40.3f64).abs() < 0.1);
    // H2's line: 0.34 ms = 64 TFLOP/s
    assert!((flop / 0.34e-3 / 1e12 - 64.0f64).abs() < 0.1);
}
