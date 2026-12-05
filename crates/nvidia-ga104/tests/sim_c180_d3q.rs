//! T413 (C-180 step 1b, `docs/C-180_OS601.md` §3–§5, session 387): `mm_tc_d3q128` / `mm_tc_d3q256` — `d3` with f16
//! sums promoted into f32 once every 128 / 256 of K (`tools/nak/mm_tc_v9.comp`, `-DV9N -DOPB_T -DDIAG_NOLDG
//! -DACC16Q=L`, NAK 26.3.1).
//! - T413a, CALCUL on the NAK listings (Q0a–Q0e, written before the compile): no spill, `d3`'s shared memory; per
//!   slice the same 32 `hmma.m16n8k16.f16` (zero `.f32`), 16 `ldsm`, one barrier as `d3h`; the promotion (64 `f2f` +
//!   64 `fadd`) sits in one block entered only once every L / 32 slices; **192 registers** (Q0e happened);
//! - T413b, CALCUL: occupancy — 2 blocks per SM at 64 KiB **and** at 100 KiB (d3: 2 / 3);
//! - T413c, SIMULARE: through our pushbuffer + QMD (64 / 100 KiB) in the command-processor model (a HYPOTHESIS for the
//!   f16 sums), the result passes `mm_tc_diag::loop_ran`, half of it does not, the refusals are `d3`'s;
//! - T413d, CALCUL on os-601's MEASURED numbers: what the rule written before (§3) says without a board run.
//!
//! Nothing here runs on the RTX 3070 Ti.

use gpu_compute::mm_tc::Product;
use gpu_sim::cmdproc::{
    CommandProcessor, MM_TC_D3H_NEEDS, Needs, ProgramFn, mm_tc_d3q128_on_cpu, mm_tc_d3q256_on_cpu,
};
use nvidia_ga104::mm_tc as tc;
use nvidia_ga104::mm_tc_diag::{self as d, C180_BASELINE, C180B_PROGRAMS, D3H, SumF16};
use nvidia_ga104::occupancy::{Kernel, Reserve, SM86, blocks_per_sm};
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::qmd::{ComputeQmd, SM_CONFIG_STEP_100K, SharedMemory};
use nvidia_rm570::regs::clc7c0 as c;

const D3: &str = include_str!("../../../tools/nak/out2/mm_tc_d3_noldg.sm86.txt");
const D3H_TXT: &str = include_str!("../../../tools/nak/out2/mm_tc_d3h.sm86.txt");
const LISTINGS: [&str; 2] = [
    include_str!("../../../tools/nak/out2/mm_tc_d3q128.sm86.txt"),
    include_str!("../../../tools/nak/out2/mm_tc_d3q256.sm86.txt"),
];

struct Block {
    label: String,
    ops: Vec<String>,
}

fn blocks(listing: &str) -> Vec<Block> {
    let mut out: Vec<Block> = Vec::new();
    let mut open = false;
    for l in listing.lines() {
        if let Some(rest) = l.strip_prefix("block.u ") {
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

fn op(s: &str) -> &str {
    let w: Vec<&str> = s.split_whitespace().collect();
    if w.len() >= 3 && w[1] == "=" {
        w[2]
    } else {
        w[0]
    }
}

/// The K loop: the loop header `L1` ends with `bra !up0 <body>`; from `<body>` to the block with the back edge.
fn loop_blocks(listing: &str) -> Vec<Block> {
    let all = blocks(listing);
    let head = all.iter().find(|b| b.label == "L1").unwrap();
    let body = head
        .ops
        .last()
        .unwrap()
        .strip_prefix("bra !up0 ")
        .unwrap()
        .to_string();
    let start = all.iter().position(|b| b.label == body).unwrap();
    let end = (start..all.len())
        .find(|&i| all[i].ops.iter().any(|o| o.contains("bra pT L1")))
        .unwrap();
    all.into_iter().skip(start).take(end - start + 1).collect()
}

/// (ops run per slice without a promotion, the ops of the promotion block if any). A block whose predecessor ends
/// with `bra !up0 <the block after it>` is the diagnostic's skipped load; one whose predecessor ends with
/// `bra !up1 <the block after it>` is the promotion.
fn run_ops(listing: &str) -> (Vec<String>, Vec<String>) {
    let bl = loop_blocks(listing);
    let (mut run, mut prom) = (Vec::new(), Vec::new());
    for (i, b) in bl.iter().enumerate() {
        let skipped_by = |p: &str| {
            i > 0
                && i + 1 < bl.len()
                && bl[i - 1]
                    .ops
                    .last()
                    .is_some_and(|o| o.starts_with(p) && o.ends_with(&bl[i + 1].label))
        };
        if skipped_by("bra !up0 ") {
            continue;
        }
        if skipped_by("bra !up1 ") {
            prom.extend(b.ops.iter().cloned());
            continue;
        }
        run.extend(b.ops.iter().cloned());
    }
    (run, prom)
}

fn count(ops: &[String], w: &str) -> usize {
    ops.iter().filter(|o| op(o).starts_with(w)).count()
}

#[test]
fn t413a_q0_listings() {
    // the method reads d3 / d3h as T407 does (97 / 118 ops per slice, no promotion block)
    let (d3, p) = run_ops(D3);
    assert_eq!((d3.len(), p.len()), (97, 0));
    let (h, p) = run_ops(D3H_TXT);
    assert_eq!((h.len(), p.len()), (118, 0));
    for (i, (p, kind)) in C180B_PROGRAMS.iter().enumerate() {
        let t = LISTINGS[i];
        // Q0a
        assert!(
            t.contains("Spills to mem: 0")
                && t.contains("Spills to reg: 0")
                && t.contains("SLM size: 0")
        );
        assert!(t.contains(&format!("Shared size: {}", p.shared().bytes)));
        assert_eq!(p.shared(), C180_BASELINE.shared());
        assert_eq!(p.block(), C180_BASELINE.block());
        // Q0d / Q0e: 192 registers = d3's 160 + 32 (the 16 f16 sums) -> over 168
        assert!(
            t.contains(&format!("Num GPRs: {}", p.registers)),
            "{}",
            p.name
        );
        assert_eq!(p.registers, 192);
        assert!(p.registers > 168);
        // Q0b: per slice d3h's work
        let (run, prom) = run_ops(t);
        println!(
            "{} ({kind:?}): {} ops per slice, promotion block {} ops",
            p.name,
            run.len(),
            prom.len()
        );
        assert_eq!(count(&run, "hmma.m16n8k16.f16"), 32, "{}", p.name);
        assert_eq!(count(&run, "hmma"), 32, "{}", p.name);
        assert_eq!(count(&run, "ldsm"), 16, "{}", p.name);
        assert_eq!(count(&run, "bar.sync"), 1, "{}", p.name);
        assert_eq!(count(&run, "ld.global"), 0, "{}", p.name);
        assert_eq!(count(&run, "st.shared"), 0, "{}", p.name);
        assert_eq!(count(&run, "f2f"), 0, "{}", p.name);
        assert!(!t.contains("hmma.m16n8k16.f32"), "{}", p.name);
        // Q0c: the promotion, once every L / 32 slices
        assert_eq!(count(&prom, "f2f.f32.f16"), 64, "{}", p.name);
        assert_eq!(count(&prom, "fadd"), 64, "{}", p.name);
        assert_eq!(count(&prom, "hmma"), 0, "{}", p.name);
        assert_eq!(run.len(), 121, "{}", p.name);
        assert_eq!(prom.len(), 161, "{}", p.name);
    }
    // the two differ only in the constant L / 32
    assert_ne!(C180B_PROGRAMS[0].0.code, C180B_PROGRAMS[1].0.code);
    assert_eq!(LISTINGS[0].lines().count(), LISTINGS[1].lines().count());
}

#[test]
fn t413b_occupancy() {
    let k = |p: &nvidia_ga104::mm_tc_v9::Program| Kernel {
        name: p.name,
        threads: p.block()[0],
        registers: p.registers,
        shared_bytes: p.shared().bytes,
    };
    for r in [Reserve::None, Reserve::OneKib] {
        let at = |p, step| blocks_per_sm(&SM86, &k(p), step, r).unwrap().blocks;
        // d3 / d3h: 2 at 64 KiB, 3 at 100 KiB (os-601's 2 -> 3, T412d)
        for p in [&C180_BASELINE, &D3H] {
            assert_eq!(at(p, 64 << 10), 2, "{}", p.name);
            assert_eq!(at(p, SM_CONFIG_STEP_100K), 3, "{}", p.name);
        }
        for (p, _) in &C180B_PROGRAMS {
            assert_eq!(at(p, 64 << 10), 2, "{}", p.name);
            // the registers decide: 65 536 / (192 · 128) = 2.67
            assert_eq!(at(p, SM_CONFIG_STEP_100K), 2, "{}", p.name);
        }
    }
    // the most that keeps 3 blocks of 128 threads: 168 registers
    assert_eq!(65_536 / (168 * 128), 3);
    assert_eq!(65_536 / (176 * 128), 2);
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
    step: u32,
) -> Result<(Vec<f32>, Vec<[u32; 3]>), gpu_core::error::GpuError> {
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
    let bytes = qm
        .to_bytes_with_sm_config_ga10x(&prog.shared, step)
        .unwrap();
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
    Ok((got[..p.m * p.n].to_vec(), cp.sm_configs.clone()))
}

fn q_run(p: &nvidia_ga104::mm_tc_v9::Program, kind: SumF16) -> Run<'_> {
    Run {
        code: p.code,
        run: match kind {
            SumF16::Promoted(128) => mm_tc_d3q128_on_cpu,
            SumF16::Promoted(256) => mm_tc_d3q256_on_cpu,
            _ => unreachable!("T413 runs d3q128 / d3q256 only"),
        },
        needs: MM_TC_D3H_NEEDS,
        registers: p.registers,
        shared: p.shared(),
    }
}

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
fn t413c_simulare_bound_and_refusals() {
    let mut r = unit(0x180_0413);
    let mut sets = 0;
    // k = 768 (the probe's: 6 / 3 promotions), 96 (a run of 128 / 256 not filled: the promotion after the loop)
    for &(m, k, n) in &[(128usize, 96usize, 64usize), (128, 768, 64)] {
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
                for (dp, kind) in C180B_PROGRAMS {
                    let (got, sm) = run_at(
                        &q_run(&dp, kind),
                        &p,
                        C180_BASELINE.grid(&ar),
                        dp.block(),
                        step,
                    )
                    .unwrap();
                    assert_eq!(sm, vec![[want_unit; 3]], "{}", dp.name);
                    let bs = p.bias;
                    assert_eq!(
                        d::loop_ran(&got, &ta, &tb, bs, m, n, k, kind),
                        Ok(()),
                        "{} k {k}",
                        dp.name
                    );
                    let half: Vec<f32> = got
                        .iter()
                        .enumerate()
                        .map(|(i, x)| {
                            let b0 = bs.map_or(0.0, |v| v[i % n]);
                            (x - b0) / 2.0 + b0
                        })
                        .collect();
                    assert!(
                        d::loop_ran(&half, &ta, &tb, bs, m, n, k, kind).is_err(),
                        "{}",
                        dp.name
                    );
                    sets += 1;
                }
            }
            for (dp, kind) in C180B_PROGRAMS {
                let run = q_run(&dp, kind);
                for t in [0, tc::TA, tc::TA | tc::TB] {
                    let q = Product {
                        flags: t | (flags & tc::BIAS),
                        ..p
                    };
                    assert!(
                        run_at(&run, &q, C180_BASELINE.grid(&ar), dp.block(), 64 << 10).is_err()
                    );
                }
                assert!(run_at(&run, &p, C180_BASELINE.grid(&ar), [256, 1, 1], 64 << 10).is_err());
                let mut g = C180_BASELINE.grid(&ar);
                g[0] -= 1;
                assert!(run_at(&run, &p, g, dp.block(), 64 << 10).is_err());
            }
        }
    }
    assert_eq!(sets, 16);
}

/// os-601 (MEASURED, journal 485; T412): median ns [64 KiB, 100 KiB].
const D3_NS: [u32; 2] = [0x0009_1800, 0x0008_3620];
const D3H_NS: [u32; 2] = [0x0006_c5a0, 0x0005_7200];
const D3P_NS: [u32; 2] = [0x000c_62a0, 0x0009_3480];

#[test]
fn t413d_the_rule_without_a_board_run() {
    // d3q does all of d3h's per-slice work (T413a) at d3h's 64 KiB occupancy (2 blocks, T413b) wherever it runs, so
    // its time is at least d3h's at 2 blocks (DEDUS): 0.444 ms (MEASURED). Against the step's tier (d3 at 100 KiB):
    let floor_pm = 1000 * D3H_NS[0] / D3_NS[1];
    assert_eq!(floor_pm, 824);
    // the rule (§3): d3q256 <= 750 per mille at 100 KiB -> step 2 with the backward head; it cannot happen even with
    // a free promotion, and not within the board's noise either (±5 %: 783 ... 865)
    assert!(floor_pm > 750);
    assert!(floor_pm * 95 / 100 > 750);
    // with T412e's cost per promotion at 2 blocks (64 KiB, MEASURED: (d3p - d3h) / 24)
    let per = (D3P_NS[0] - D3H_NS[0]) / 24;
    assert_eq!(per, 15_328);
    let est = |promotions: u32| 1000 * (D3H_NS[0] + promotions * per) / D3_NS[1];
    assert_eq!(est(3), 910); // d3q256 (DEDUS)
    assert_eq!(est(6), 995); // d3q128 (DEDUS)
    // at 64 KiB against d3 at 64 KiB (Q4's comparison, same occupancy): 822 / 899 predicted, the model now says
    let est64 = |promotions: u32| 1000 * (D3H_NS[0] + promotions * per) / D3_NS[0];
    assert_eq!((est64(3), est64(6)), (821, 899));
}
