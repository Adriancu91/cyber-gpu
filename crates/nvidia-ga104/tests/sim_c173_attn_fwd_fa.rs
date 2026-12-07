//! T442a–e — C-173 F step F-b (`docs/C-173_ATENTIA_PROPRIE_PLAN.md` §13, predictions F-1…F-7 written before any code,
//! `2ffebeb`; §15 for this step): `attn_fwd_fa` / `attn_fwd_fa_pm` (`tools/nak/attn_fwd_fa.comp [-DPMAX]`), the
//! FlashAttention forward in one pass, P never stored, lse kept. **SIMULARE** (F-3 for this program):
//! (a) the threads, from the GLSL index formulas: thread q of row r sums the columns 4 q + 16 m + i (k = 4 m + i in
//!     order) = the oracle's quarter (j >> 2) & 3 in ascending j; the 4 threads of a row cover its 64 columns once; the
//!     factor table gives every row's 8 words exactly one writer pair (q) and the coopMatLoad of a warp (rows
//!     wr .. wr + 15, stride 8) reads only its own rows;
//! (b) through our QMD + pushbuffer: the stand-in = the oracle `gpu_compute::attn_flash::fwd` bit for bit on att and
//!     lse, shapes T = 64, 128, 192 (odd number of row tiles), 256, B = 1–2, H = 1–2, also with keys growing along the
//!     rows (the running maximum grows and O is rescaled); nothing written outside att and lse (sentinels around
//!     lse, a NaN-filled "p" buffer untouched); `_pm` = the same plus the partials of att (q8_pm_partials);
//! (c) the planted mistakes are caught: the oracle without the rescale of O differs (> 1e-2) on growing keys, so the
//!     comparison in (b) is not blind;
//! (d) a misaligned lse, lse over att or a d ≠ 64 is refused, nothing written;
//! (e) the source: no P store to memory, the rescale is the table product, lse written once per row (q = 0).
//! What the CPU model cannot show: that the board's tensor cores and MUFU give these bits (MUFU is approximate). The
//! proof is the board row (F-6, F-7). Nothing here runs on the RTX 3070 Ti.

use gpu_compute::attn_flash::{self, FlashVariant};
use gpu_compute::layer::AttnShape;
use gpu_core::error::GpuResult;
use gpu_sim::cmdproc::{
    ATTN_FWD_FA_NEEDS, ATTN_FWD_FA_PM_NEEDS, CommandProcessor, Launch, Needs, attn_fwd_fa_on_cpu,
    attn_fwd_fa_pm_on_cpu, q8_pm_partials,
};
use nvidia_ga104::attn_back::Args as BArgs;
use nvidia_ga104::attn_fwd::Args as FArgs;
use nvidia_ga104::attn_fwd_fa as fa;
use nvidia_ga104::attn_fwd_tc as ftc;
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::qmd::{ComputeQmd, SharedMemory};
use nvidia_rm570::regs::clc7c0 as c;

const PROG: u64 = 0x10_0000;
const CBUF: u64 = 0x20_0000;
const SEM: u64 = 0x30_0000;
const QMD: u64 = 0x31_0000;
const PUSH: u64 = 0x32_0000;
const QKV: u64 = 0x100_0000;
/// Where `attn_fwd_tc` would keep P: filled with NaN, must stay untouched.
const P_OLD: u64 = 0x200_0000;
/// lse, with 16 sentinel floats before and after.
const LSE: u64 = 0x400_0000;
const OUT: u64 = 0x500_0000;
const PM: u64 = 0x600_0000;
const SENTINEL: f32 = -12345.0;

// ------------------------------------------------------------------ (a) the threads

#[test]
fn t442a_quarters_and_the_factor_table() {
    // quarter sums: thread q of a row, word m, element i -> column 4 q + 16 m + i, k = 4 m + i
    let mut seen = [usize::MAX; 64];
    for q in 0..4 {
        let mut last = None;
        for k in 0..16 {
            let (m, i) = (k >> 2, k & 3);
            let j = 4 * q + 16 * m + i;
            assert_eq!((j >> 2) & 3, q, "the oracle's quarter of column {j}");
            assert!(last.is_none_or(|l| j > l), "ascending j within a quarter");
            last = Some(j);
            assert_eq!(seen[j], usize::MAX, "column {j} twice");
            seen[j] = q;
        }
    }
    assert!(seen.iter().all(|&q| q < 4));
    // the factor table: FW + r * 8 + 2 q (+1) for thread lid = 4 r + q; a warp w reads rows wr .. wr + 15, stride 8
    let mut owner = [usize::MAX; 64 * 8];
    for lid in 0..256 {
        let (r, q) = (lid >> 2, lid & 3);
        for o in [r * 8 + 2 * q, r * 8 + 2 * q + 1] {
            assert_eq!(owner[o], usize::MAX);
            owner[o] = lid;
            assert_eq!(o / 8, r, "a thread writes only its own row");
        }
    }
    assert!(owner.iter().all(|&o| o != usize::MAX));
    for w in 0..8 {
        let wr = (w >> 1) * 16;
        let (first, last) = (wr * 8, wr * 8 + 15 * 8 + 7);
        assert_eq!(first / 8, wr);
        assert_eq!(last / 8, wr + 15);
        assert!(last < 64 * 8);
    }
}

// ------------------------------------------------------------------ (b)–(d) through the command processor

struct Prog {
    code: &'static [u8],
    run: fn(&mut Launch<'_>) -> GpuResult<()>,
    needs: Needs,
    registers: u32,
    shared: SharedMemory,
}

const FA: Prog = Prog {
    code: fa::ATTN_FWD_FA,
    run: attn_fwd_fa_on_cpu,
    needs: ATTN_FWD_FA_NEEDS,
    registers: fa::REGISTERS,
    shared: fa::SHARED,
};
const FA_PM: Prog = Prog {
    code: fa::ATTN_FWD_FA_PM,
    run: attn_fwd_fa_pm_on_cpu,
    needs: ATTN_FWD_FA_PM_NEEDS,
    registers: fa::PM_REGISTERS,
    shared: fa::PM_SHARED,
};

fn launch(
    prog: &Prog,
    cb: &[u8],
    grid: [u32; 3],
    fill: impl FnOnce(&mut CommandProcessor),
) -> (bool, CommandProcessor) {
    let mut cp = CommandProcessor::new();
    cp.register_program_with_needs(prog.code, prog.run, prog.needs);
    cp.mem.write(PROG, prog.code);
    cp.mem.write(CBUF, cb);
    fill(&mut cp);
    cp.mem.write_u32(SEM, 0);
    let q = ComputeQmd {
        program_va: PROG,
        registers: prog.registers,
        cbuf0_va: CBUF,
        cbuf0_size: cb.len() as u32,
        grid,
        block: [256, 1, 1],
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
    let ok = cp.run_gpfifo(&[(e.entry0, e.entry1)]).is_ok() && cp.mem.read_u32(SEM).unwrap() == 1;
    (ok, cp)
}

fn rng(seed: u64) -> impl FnMut() -> f32 {
    let mut s = seed | 1;
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn shape(batch: usize, t: usize, heads: usize) -> AttnShape {
    AttnShape {
        batch,
        t,
        c: 64 * heads,
        heads,
    }
}

fn fargs(s: &AttnShape) -> FArgs {
    FArgs {
        qkv: QKV,
        p: LSE,
        att: OUT,
        batch: s.batch as u32,
        t: s.t as u32,
        c: s.c as u32,
        heads: s.heads as u32,
        scale: BArgs::scale_for(64),
    }
}

/// qkv random (`grow`: the keys of each head scaled up along the rows, so a row's maximum keeps growing); the old P
/// buffer with NaN; lse (with 16 floats on each side), att and the partials with SENTINEL.
fn data(s: &AttnShape, seed: u64, grow: bool) -> Vec<f32> {
    let (nq, _, _) = s.sizes().unwrap();
    let mut r = rng(seed);
    let mut qkv: Vec<f32> = (0..nq).map(|_| 2.0 * r()).collect();
    if grow {
        for row in 0..s.batch * s.t {
            let f = 1.0 + 3.0 * (row % s.t) as f32 / s.t as f32;
            for e in s.c..2 * s.c {
                qkv[row * 3 * s.c + e] *= f;
            }
        }
    }
    qkv
}

fn fill(s: &AttnShape, qkv: Vec<f32>) -> impl FnOnce(&mut CommandProcessor) {
    let (_, no, np) = s.sizes().unwrap();
    let nl = s.batch * s.heads * s.t;
    let m = s.batch * s.t;
    let pl = m * (s.c / 64) + m / 64 * s.c;
    move |cp| {
        cp.mem.write_f32s(QKV, &qkv);
        cp.mem.write_f32s(P_OLD, &vec![f32::NAN; np]);
        cp.mem.write_f32s(LSE - 64, &vec![SENTINEL; nl + 32]);
        cp.mem.write_f32s(OUT, &vec![SENTINEL; no]);
        cp.mem.write_f32s(PM, &vec![SENTINEL; pl + 16]);
    }
}

const SHAPES: [(usize, usize, usize, bool); 5] = [
    (1, 64, 1, false),
    (2, 128, 2, false),
    (2, 192, 1, true),
    (1, 256, 2, true),
    (1, 256, 1, false),
];

#[test]
fn t442b_stand_in_equals_the_oracle_bit_for_bit() {
    for (i, &(batch, t, heads, grow)) in SHAPES.iter().enumerate() {
        let s = shape(batch, t, heads);
        let a = fargs(&s);
        let (_, no, np) = s.sizes().unwrap();
        let nl = batch * heads * t;
        let qkv = data(&s, 300 + i as u64, grow);
        let want = attn_flash::fwd(&s, &qkv, a.scale).unwrap();
        let (ok, cp) = launch(&FA, &fa::cbuf(&a).unwrap(), fa::grid(&a), fill(&s, qkv));
        assert!(ok, "T {t}: launch");
        let att = cp.mem.read_f32s(OUT, no).unwrap();
        let lse = cp.mem.read_f32s(LSE, nl).unwrap();
        assert_eq!(bits(&att), bits(&want.att), "T {t}: att");
        assert_eq!(bits(&lse), bits(&want.lse), "T {t}: lse");
        assert!(
            att.iter()
                .chain(&lse)
                .all(|x| x.is_finite() && *x != SENTINEL)
        );
        let around: Vec<f32> = cp
            .mem
            .read_f32s(LSE - 64, 16)
            .unwrap()
            .into_iter()
            .chain(cp.mem.read_f32s(LSE + 4 * nl as u64, 16).unwrap())
            .collect();
        assert!(
            around.iter().all(|&x| x == SENTINEL),
            "T {t}: wrote around lse"
        );
        assert!(
            cp.mem
                .read_f32s(P_OLD, np)
                .unwrap()
                .iter()
                .all(|x| x.is_nan()),
            "T {t}: P must not be written anywhere"
        );
    }
}

#[test]
fn t442b_pm_adds_the_partials() {
    for (i, &(batch, t, heads, grow)) in SHAPES.iter().enumerate() {
        let s = shape(batch, t, heads);
        let a = fargs(&s);
        let (_, no, _) = s.sizes().unwrap();
        let m = batch * t;
        let pl = m * (s.c / 64) + m / 64 * s.c;
        let qkv = data(&s, 400 + i as u64, grow);
        let want = attn_flash::fwd(&s, &qkv, a.scale).unwrap();
        let (ok, cp) = launch(
            &FA_PM,
            &fa::cbuf_pm(&a, PM).unwrap(),
            fa::grid(&a),
            fill(&s, qkv),
        );
        assert!(ok, "T {t}: launch");
        assert_eq!(
            bits(&cp.mem.read_f32s(OUT, no).unwrap()),
            bits(&want.att),
            "T {t}: att"
        );
        let parts = cp.mem.read_f32s(PM, pl + 16).unwrap();
        assert_eq!(
            bits(&parts[..pl]),
            bits(&q8_pm_partials(&want.att, m, s.c)),
            "T {t}: partials"
        );
        assert!(
            parts[pl..].iter().all(|&x| x == SENTINEL),
            "T {t}: past the partials"
        );
    }
}

#[test]
fn t442c_planted_mistakes_are_caught() {
    let s = shape(1, 256, 1);
    let a = fargs(&s);
    let qkv = data(&s, 7, true);
    let good = attn_flash::fwd(&s, &qkv, a.scale).unwrap();
    let bad = attn_flash::fwd_with(
        &s,
        &qkv,
        a.scale,
        FlashVariant {
            no_rescale: true,
            ..FlashVariant::PROGRAM
        },
    )
    .unwrap();
    let rel = |x: &[f32], y: &[f32]| {
        let (mut d, mut n) = (0.0f64, 0.0f64);
        for (a, b) in x.iter().zip(y) {
            d += (f64::from(*a) - f64::from(*b)).powi(2);
            n += f64::from(*b).powi(2);
        }
        (d / n).sqrt()
    };
    assert!(rel(&bad.att, &good.att) > 1e-2, "no rescale not caught");
    // the stand-in follows the program, not the mistake
    let (ok, cp) = launch(&FA, &fa::cbuf(&a).unwrap(), fa::grid(&a), fill(&s, qkv));
    assert!(ok);
    let att = cp.mem.read_f32s(OUT, 256 * 64).unwrap();
    assert_eq!(bits(&att), bits(&good.att));
    assert_ne!(bits(&att), bits(&bad.att));
}

#[test]
fn t442d_refusals_write_nothing() {
    let s = shape(2, 128, 2);
    let a = fargs(&s);
    let (_, no, _) = s.sizes().unwrap();
    let nl = 2 * 2 * 128;
    let mut b = a;
    b.p += 4;
    assert!(
        fa::cbuf(&b).is_none(),
        "the driver refuses a misaligned lse"
    );
    let mut b = a;
    b.p = OUT + 64;
    assert!(fa::cbuf(&b).is_none(), "the driver refuses lse over att");
    let mut cb = fa::cbuf(&a).unwrap().to_vec();
    let at = ftc::PUSH_BASE + 8; // lse after qkv
    cb[at..at + 8].copy_from_slice(&(LSE + 4).to_le_bytes());
    let (ok, cp) = launch(&FA, &cb, fa::grid(&a), fill(&s, data(&s, 5, false)));
    assert!(!ok, "misaligned lse accepted");
    assert!(
        cp.mem
            .read_f32s(OUT, no)
            .unwrap()
            .iter()
            .all(|&x| x == SENTINEL)
    );
    assert!(
        cp.mem
            .read_f32s(LSE - 64, nl + 32)
            .unwrap()
            .iter()
            .all(|&x| x == SENTINEL)
    );
    let s2 = AttnShape {
        batch: 1,
        t: 64,
        c: 96,
        heads: 1,
    };
    assert!(fa::cbuf(&fargs(&s2)).is_none());
}

#[test]
fn t442e_the_source() {
    let src = include_str!("../../../tools/nak/attn_fwd_fa.comp");
    assert!(!src.contains("args.p."), "P is never stored");
    assert_eq!(src.matches("args.lse.v[").count(), 1, "lse: one store");
    assert!(src.contains("if (q == 0u) {"));
    assert_eq!(
        src.matches("scale_rows(wr, acco);").count(),
        2,
        "rescale per tile + 1/L at the end"
    );
    assert_eq!(src.matches("acco[jj] = acco[jj] * f;").count(), 1);
    assert_eq!(
        src.matches("coopMatMulAdd(").count(),
        2,
        "two products: S and P V"
    );
    // the shared memory the listing reports = the source's array
    assert!(src.contains("shared uint sm[7424];"));
    assert_eq!(7424 * 4, fa::SHARED.bytes as usize);
}
