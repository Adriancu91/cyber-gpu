//! T317 (C-168 p.3, `docs/C-168_P3_DIAG_TIMP.md`, session 301): the three time-only diagnostic programs
//! `mm_tc_d1_l1`, `mm_tc_d2_nosts`, `mm_tc_d3_noldg` (`tools/nak/mm_tc_v9.comp` with `-DV9N -DOPB_T -DDIAG_*`, NAK 26.3.1).
//! - T317a, CALCUL on the NAK listings (E0): the same registers / shared memory / no spill as `mm_tc_v9n_nt`; the K
//!   loop is the baseline's instruction for instruction, and the instructions that RUN per slice are 205 (d1, = the
//!   baseline), 156 (d2: no f2fp / st.shared on the path), 97 (d3: no ld.global either) — always 32 hmma, 16 ldsm,
//!   one barrier;
//! - T317b, SIMULARE: through our pushbuffer + QMD (64 KiB and 100 KiB steps) in the command-processor model, the three
//!   give the same bits, = `mm_tc` on the tiled operands (`mm_tc_diag::tiled_operands`), ≠ `mm_tc` on the real ones
//!   (k > 32); refusals as `mm_tc_v9n_nt`.
//!
//! Nothing here runs on the RTX 3070 Ti. The times are the probe's job (E1–E4), not this test's.

use gpu_compute::mm_tc::Product;
use gpu_sim::cmdproc::{
    CommandProcessor, MM_TC_DIAG_NEEDS, MM_TC_NEEDS, Needs, ProgramFn, mm_tc_diag_on_cpu,
    mm_tc_on_cpu,
};
use nvidia_ga104::mm_tc::{self as tc, MM_TC};
use nvidia_ga104::mm_tc_diag::{self as d, BASELINE, PROGRAMS};
use nvidia_ga104::mm_tc_v9::Program;
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::qmd::{ComputeQmd, SM_CONFIG_STEP_100K, SharedMemory};
use nvidia_rm570::regs::clc7c0 as c;

const BASE_LISTING: &str = include_str!("../../../tools/nak/out2/mm_tc_v9n_nt.sm86.txt");
const LISTINGS: [&str; 3] = [
    include_str!("../../../tools/nak/out2/mm_tc_d1_l1.sm86.txt"),
    include_str!("../../../tools/nak/out2/mm_tc_d2_nosts.sm86.txt"),
    include_str!("../../../tools/nak/out2/mm_tc_d3_noldg.sm86.txt"),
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
fn t317a_e0_listings() {
    let base_ops: Vec<String> = loop_blocks(BASE_LISTING)
        .into_iter()
        .flat_map(|b| b.ops)
        .collect();
    assert_eq!(base_ops.len(), 205);
    // ops that run per slice: 205 / 156 / 97 (session 301)
    let want_run = [205usize, 156, 97];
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
        assert!(BASE_LISTING.contains(&format!("Num GPRs: {}", BASELINE.registers)));
        assert_eq!(p.registers, BASELINE.registers, "{}", p.name);
        assert!(
            t.contains(&format!("Shared size: {}", p.shared().bytes)),
            "{}",
            p.name
        );
        assert!(t.contains("c[0x0][+0x700]"), "push constants {}", p.name);
        // every operation of the baseline's loop is still in the loop (as a multiset of operation names)
        let all: Vec<String> = loop_blocks(t).into_iter().flat_map(|b| b.ops).collect();
        for name in [
            "hmma",
            "ldsm",
            "ld.global",
            "f2fp",
            "st.shared",
            "bar.sync",
            "prmt",
        ] {
            assert_eq!(
                count(&all, name),
                count(&base_ops, name),
                "{} {name}",
                p.name
            );
        }
        let run = run_ops(t);
        println!("{}: {} ops run per slice", p.name, run.len());
        assert_eq!(run.len(), want_run[i], "{}", p.name);
        assert_eq!(count(&run, "hmma"), 32, "{}", p.name);
        assert_eq!(count(&run, "ldsm"), 16, "{}", p.name);
        assert_eq!(count(&run, "bar.sync"), 1, "{}", p.name);
        let (ldg, sts) = (count(&run, "ld.global"), count(&run, "st.shared"));
        assert_eq!(
            count(&run, "f2fp"),
            if i == 0 { 24 } else { 0 },
            "{}",
            p.name
        );
        assert_eq!(sts, if i == 0 { 24 } else { 0 }, "{}", p.name);
        assert_eq!(ldg, if i < 2 { 12 } else { 0 }, "{}", p.name);
        // no register shuffling around the hmma: as many movs as the baseline (18) on the path that runs
        assert_eq!(count(&run, "mov"), 18, "{}", p.name);
    }
    // d1: the loop is the baseline's operation for operation (only register numbers may differ)
    let strip = |s: &str| -> String { op(s).to_string() };
    let d1: Vec<String> = loop_blocks(LISTINGS[0])
        .into_iter()
        .flat_map(|b| b.ops)
        .map(|o| strip(&o))
        .collect();
    let b0: Vec<String> = base_ops.iter().map(|o| strip(o)).collect();
    assert_eq!(d1, b0);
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

fn diag_run(p: &Program) -> Run<'_> {
    Run {
        code: p.code,
        run: mm_tc_diag_on_cpu,
        needs: MM_TC_DIAG_NEEDS,
        registers: p.registers,
        shared: p.shared(),
    }
}

#[test]
fn t317b_simulare_tiled_product_and_refusals() {
    let base = Run {
        code: MM_TC,
        run: mm_tc_on_cpu,
        needs: MM_TC_NEEDS,
        registers: tc::REGISTERS,
        shared: tc::SHARED,
    };
    let mut r = rng(0x168_0317);
    let mut sets = 0;
    for &(m, k, n) in &[
        (128usize, 32usize, 64usize),
        (256, 96, 128),
        (128, 160, 192),
    ] {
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
            let pt = Product {
                a: &ta,
                b: &tb,
                ..p
            };
            let (want_tiled, _) = run_at(&base, &pt, ar.grid(), tc::BLOCK, None).unwrap();
            let (real, _) = run_at(&base, &p, ar.grid(), tc::BLOCK, None).unwrap();
            for step in [64u32 << 10, SM_CONFIG_STEP_100K] {
                let want_unit = if step == SM_CONFIG_STEP_100K { 26 } else { 17 };
                for dp in PROGRAMS {
                    let (got, sm) = run_at(
                        &diag_run(&dp),
                        &p,
                        BASELINE.grid(&ar),
                        dp.block(),
                        Some(step),
                    )
                    .unwrap();
                    assert_eq!(got, want_tiled, "{} {m}x{k}x{n} {step}", dp.name);
                    assert_eq!(sm, vec![[want_unit; 3]], "{}", dp.name);
                    if k > 32 {
                        assert_ne!(got, real, "{} {m}x{k}x{n}", dp.name);
                    } else {
                        assert_eq!(got, real, "{} k = 32: the real product", dp.name);
                    }
                    sets += 1;
                }
            }
            // refusals as v9n_nt: another TA / TB pattern, a block or grid not its own
            for dp in PROGRAMS {
                let run = diag_run(&dp);
                for t in [0, tc::TA, tc::TA | tc::TB] {
                    let q = Product {
                        flags: t | (flags & tc::BIAS),
                        ..p
                    };
                    assert!(!d::fits(&args(&q)));
                    assert!(
                        run_at(&run, &q, BASELINE.grid(&ar), dp.block(), Some(64 << 10)).is_err()
                    );
                }
                assert!(run_at(&run, &p, BASELINE.grid(&ar), [256, 1, 1], Some(64 << 10)).is_err());
                let mut g = BASELINE.grid(&ar);
                g[0] -= 1;
                assert!(run_at(&run, &p, g, dp.block(), Some(64 << 10)).is_err());
            }
        }
    }
    assert_eq!(sets, 36);
    // k % 32 refused
    let (m, k, n) = (128usize, 48usize, 64usize);
    let a = vec![0.5f32; m * k];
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
    assert!(!d::fits(&args(&p)));
    assert!(
        run_at(
            &diag_run(&PROGRAMS[0]),
            &p,
            [1, 1, 1],
            [128, 1, 1],
            Some(64 << 10)
        )
        .is_err()
    );
}

/// The #513 form of the probe (qkv-513 at lot 6, as os-517): the three fit where `mm_tc_v9n_nt` fits, same grid.
#[test]
fn t317c_the_probe_form() {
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
    for p in PROGRAMS {
        assert_eq!(p.grid(&fwd), [36, 48, 1]);
        assert_eq!(p.grid(&fwd), BASELINE.grid(&fwd));
    }
    // dX / dW forms are not theirs
    assert!(!d::fits(&tc::Args { flags: 0, ..fwd }));
    assert!(!d::fits(&tc::Args {
        flags: tc::TA,
        ..fwd
    }));
}
