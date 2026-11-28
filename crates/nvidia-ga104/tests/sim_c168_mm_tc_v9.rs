//! T313 (C-168 p.3, `docs/C-168_P3_V9_LISTARE.md`, session 296): the six `mm_tc_v9*` programs
//! (`tools/nak/mm_tc_v9.comp`, Mesa NAK 26.3.1). Two kinds of checks:
//! - CALCUL on the NAK listings (X1, X2 of `docs/C-168_P3_V9_PROPUNERE.md`): the module's numbers are the listing's
//!   (registers, shared bytes, no spill, push constants at 0x700); the K loop holds 32 `hmma`, one barrier, and at most
//!   8 integer instructions + register copies per `hmma` (v8r: 19,3 counted the same way, over both ways of its branches);
//! - SIMULARE (X3): through our pushbuffer + QMD in the command-processor model, every v9 program gives the same bits as
//!   `mm_tc` on aligned products of its own form (with and without BIAS), and refuses everything else (other TA / TB,
//!   k % 32, n % block width, unaligned A, a block or grid not its own) — nothing half computed.
//!
//! Nothing here runs on the RTX 3070 Ti: the bits on the board and the speed are predictions (X4–X6), not results.

use gpu_compute::mm_tc::Product;
use gpu_sim::cmdproc::{
    CommandProcessor, MM_TC_NEEDS, MM_TC_V9_NEEDS, MM_TC_V9N_NEEDS, Needs, ProgramFn, mm_tc_on_cpu,
    mm_tc_v9_nn_on_cpu, mm_tc_v9_nt_on_cpu, mm_tc_v9_tn_on_cpu, mm_tc_v9n_nn_on_cpu,
    mm_tc_v9n_nt_on_cpu, mm_tc_v9n_tn_on_cpu,
};
use nvidia_ga104::mm_tc::{self as tc, MM_TC};
use nvidia_ga104::mm_tc_v9::{self as v9, PROGRAMS, Program};
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::qmd::{ComputeQmd, SharedMemory};
use nvidia_rm570::regs::clc7c0 as c;

const LISTINGS: [&str; 6] = [
    include_str!("../../../tools/nak/out2/mm_tc_v9_nn.sm86.txt"),
    include_str!("../../../tools/nak/out2/mm_tc_v9_nt.sm86.txt"),
    include_str!("../../../tools/nak/out2/mm_tc_v9_tn.sm86.txt"),
    include_str!("../../../tools/nak/out2/mm_tc_v9n_nn.sm86.txt"),
    include_str!("../../../tools/nak/out2/mm_tc_v9n_nt.sm86.txt"),
    include_str!("../../../tools/nak/out2/mm_tc_v9n_tn.sm86.txt"),
];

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

/// The lines of the K loop body: from the block holding the first `ldsm` to the back edge `bra pT L1` after the block
/// barrier (in these six listings: that block and the back-edge block; the 3-line header is counted apart).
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
    // the copies NAK puts after the barrier belong to the loop too: up to the back edge (`bra pT L1`)
    let end = (bar..lines.len())
        .find(|&i| lines[i].contains("bra pT L1"))
        .unwrap();
    lines[start + 1..=end].to_vec()
}

/// The operation of one listing line (`rX = op ...` or `op ...`), without the comment.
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

#[test]
fn t313a_listings_x1_x2() {
    // integer instructions + register copies per hmma in the loop body, recorded (session 296)
    let want_int_mov = [188, 66, 66, 206, 92, 84];
    for (i, p) in PROGRAMS.iter().enumerate() {
        let t = LISTINGS[i];
        let hex: String = nvidia_ga104::sha256::digest(p.code)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(hex, p.sha256, "{}", p.name);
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
        let body = k_loop(t);
        let n = |w: &str| body.iter().filter(|l| l.contains(w)).count();
        assert_eq!(n("hmma.m16n8k16.f32"), 32, "{}", p.name);
        assert_eq!(n("bar.sync"), 1, "{}", p.name);
        assert_eq!(n("ld.shared"), 0, "{}", p.name);
        assert_eq!(
            n("ld.global.a64.constant.b128"),
            if p.narrow { 12 } else { 8 },
            "{}",
            p.name
        );
        assert_eq!(n("ldsm.16.m8n8.x4"), 8, "{}", p.name);
        assert_eq!(
            n("ldsm.16.m8n8.x2"),
            if p.narrow { 8 } else { 32 },
            "{}",
            p.name
        );
        let int_mov = body
            .iter()
            .map(|l| op(l))
            .filter(|o| !o.is_empty() && !o.starts_with("hmma") && !is_mem_or_ctl(o))
            .count();
        // + the loop header (3 lines: sel, isetp, bra) outside `body`: 2 integer instructions
        let int_mov = int_mov + 2;
        println!(
            "{}: {} integer + mov in the loop, {:.2} per hmma",
            p.name,
            int_mov,
            int_mov as f64 / 32.0
        );
        assert_eq!(int_mov, want_int_mov[i], "{}", p.name);
        assert!(int_mov <= 8 * 32, "X1 {}", p.name);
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
}

fn run_at(
    prog: &Run<'_>,
    p: &Product<'_>,
    grid: [u32; 3],
    block: [u32; 3],
    da: u64,
) -> Result<Vec<u32>, gpu_core::error::GpuError> {
    let mut cp = CommandProcessor::new();
    cp.register_program_with_needs(prog.code, prog.run, prog.needs);
    cp.mem.write(PROG, prog.code);
    let mut ar = args(p);
    ar.a += da;
    cp.mem.write(CBUF, &ar.cbuf().unwrap());
    cp.mem.write_f32s(A + da, &p.a[..p.m * p.k]);
    cp.mem.write_f32s(B, &p.b[..p.k * p.n]);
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
    cp.mem
        .write(QMD, &q.to_bytes_with_shared(&prog.shared).unwrap());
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
fn t313b_x3_same_bits_as_mm_tc_and_the_refusals() {
    let base = Run {
        code: MM_TC,
        run: mm_tc_on_cpu,
        needs: MM_TC_NEEDS,
        registers: tc::REGISTERS,
        shared: tc::SHARED,
    };
    let mut r = rng(0x168_0313);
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
        for &(m, k, n) in &[(128usize, 32usize, w), (256, 64, 2 * w), (128, 160, 3 * w)] {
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
                assert_eq!(
                    v9::pick(&ar, p9.narrow),
                    Some(p9),
                    "{} {m}x{k}x{n}",
                    p9.name
                );
                let want = run_at(&base, &p, ar.grid(), tc::BLOCK, 0).unwrap();
                let got = run_at(&prog, &p, p9.grid(&ar), p9.block(), 0).unwrap();
                assert_eq!(got, want, "{} {m}x{k}x{n} bias {bias_on}", p9.name);
                // refusals: A not 16-byte aligned, a block not its own, a grid one block short
                assert!(run_at(&prog, &p, p9.grid(&ar), p9.block(), 4).is_err());
                let other = if p9.narrow { [256, 1, 1] } else { [128, 1, 1] };
                assert!(run_at(&prog, &p, p9.grid(&ar), other, 0).is_err());
                let mut g = p9.grid(&ar);
                g[0] -= 1;
                assert!(run_at(&prog, &p, g, p9.block(), 0).is_err());
                // the other TA / TB patterns: another product, refused (the program would compute its own form)
                for t in [0, tc::TA, tc::TB, tc::TA | tc::TB] {
                    if t == p9.trans {
                        continue;
                    }
                    let q = Product {
                        flags: t | (flags & tc::BIAS),
                        ..p
                    };
                    assert!(!v9::fits(&p9, &args(&q)));
                    assert!(run_at(&prog, &q, p9.grid(&ar), p9.block(), 0).is_err());
                }
                sets += 1;
            }
        }
        // k % 32 and n % block width refused
        let (m, k, n) = (128usize, 48usize, w + 32);
        let a = vec![0.5f32; m * k];
        let b = vec![0.25f32; k * n];
        for (kk, nn) in [(48usize, w), (32, w + 32)] {
            let p = Product {
                a: &a,
                b: &b,
                bias: None,
                m,
                n: nn,
                k: kk,
                flags: p9.trans,
            };
            assert!(!v9::fits(&p9, &args(&p)));
            let g = [nn.div_ceil(w) as u32, 1, 1];
            assert!(
                run_at(&prog, &p, g, p9.block(), 0).is_err(),
                "{} {kk} {nn}",
                p9.name
            );
        }
    }
    assert_eq!(sets, 36);
}
