//! T437a–d — C-173 point 3, step F1 (`docs/C-173_ATENTIA_PROPRIE_PLAN.md` §10, predictions F1-1…F1-3 written before
//! the code, commit `a2479cc`): `attn_fwd_tc_f1` / `attn_fwd_tc_f1_pm` (`attn_fwd_tc.comp -DF1 [-DPMAX]`) keep S from
//! pass 1 in `p` and read it back in pass 2 instead of computing it again. F1-1, SIMULARE:
//! (a) the threads, from the GLSL index formulas of both passes (lid → row r = lid / 4, quarter q = lid % 4, columns
//!     4 q + 16 m … +3): the vec4 words a thread stores S to in pass 1 = the words it loads in pass 2 = the words it
//!     writes P to (today's pass 2 formula); no two threads share a word; together they cover every word of the tile
//!     once — so every load of pass 2 reads a word its own thread wrote (program order, no barrier needed) and every
//!     word pass 1 wrote is overwritten by P;
//! (b) through our QMD + pushbuffer: `_f1` = `attn_fwd_tc` bit for bit on p (NaN planted above the diagonal tile stays
//!     NaN) and att, `_f1_pm` = `attn_fwd_tc_pm` bit for bit on p, att and the partials; shapes T = 64, 128, 192 (odd
//!     number of row tiles), 256, B = 1–2, H = 1–2;
//! (c) a misaligned p or a d ≠ 64 is refused, nothing written (the same checks as today);
//! (d) the QMD of today's program (its registers) is valid for F1: registers ≤, the same shared memory.
//! What the CPU model cannot show: the f32 S stored by pass 1 is the S pass 2 of today recomputes (the model keeps
//! pass 1's S already — `gpu_compute::attn_fwd_tc::fwd_tile_with`); that the board's tensor cores give the same bits
//! twice is today's assumption too (the plan, §2). The proof is the row on the board (the same 10 losses and norms).
//! Nothing here runs on the RTX 3070 Ti.

use gpu_compute::layer::AttnShape;
use gpu_core::error::GpuResult;
use gpu_sim::cmdproc::{
    ATTN_FWD_TC_NEEDS, ATTN_FWD_TC_PM_NEEDS, CommandProcessor, Launch, Needs, attn_fwd_tc_on_cpu,
    attn_fwd_tc_pm_on_cpu,
};
use nvidia_ga104::attn_back::Args as BArgs;
use nvidia_ga104::attn_fwd::Args as FArgs;
use nvidia_ga104::attn_fwd_tc as ftc;
use nvidia_ga104::attn_fwd_tc_f1 as f1;
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::qmd::{ComputeQmd, SharedMemory};
use nvidia_rm570::regs::clc7c0 as c;

const PROG: u64 = 0x10_0000;
const CBUF: u64 = 0x20_0000;
const SEM: u64 = 0x30_0000;
const QMD: u64 = 0x31_0000;
const PUSH: u64 = 0x32_0000;
const QKV: u64 = 0x100_0000;
const P: u64 = 0x200_0000;
const OUT: u64 = 0x500_0000;
const PM: u64 = 0x600_0000;
const SENTINEL: f32 = -12345.0;

// ------------------------------------------------------------------ (a) the threads

/// The vec4 index (in p, relative to the tile's first row and column) of thread `lid`'s word `m` — the formula of the
/// F1 store in pass 1 (`(prow + i0 + r) * T + kt * 64 + 4 q + 16 m`, >> 2), with T = 64 (one tile row stride).
fn pass1_store(lid: usize, m: usize) -> usize {
    let (r, q) = (lid >> 2, lid & 3);
    (r * 64 + 4 * q + 16 * m) >> 2
}
/// The F1 load in pass 2 (`svk[m]`).
fn pass2_load(lid: usize, m: usize) -> usize {
    let (r, q) = (lid >> 2, lid & 3);
    (r * 64 + 4 * q + 16 * m) >> 2
}
/// The P store of pass 2 — today's formula (`col = 4 q + 16 m`), unchanged under F1.
fn p_store(lid: usize, m: usize) -> usize {
    let (r, q) = (lid >> 2, lid & 3);
    let col = 4 * q + 16 * m;
    (r * 64 + col) >> 2
}
/// Today's pass 1: the shared word thread lid reads S from (`o = r * SW + 4 q + 16 m`, SW = 68) → (row, column).
fn pass1_s_element(lid: usize, m: usize) -> (usize, usize) {
    let (r, q) = (lid >> 2, lid & 3);
    let o = r * 68 + 4 * q + 16 * m;
    (o / 68, o % 68)
}

#[test]
fn t437a_every_thread_reads_back_only_its_own_words() {
    let mut owner = [usize::MAX; 64 * 16];
    for lid in 0..256 {
        for m in 0..4 {
            let w = pass1_store(lid, m);
            assert_eq!(pass2_load(lid, m), w, "lid {lid} m {m}: load != store");
            assert_eq!(p_store(lid, m), w, "lid {lid} m {m}: P != S word");
            // the S value stored is the one the thread read from shared memory: (row, column) of word w
            let (row, col) = pass1_s_element(lid, m);
            assert_eq!((row * 64 + col) >> 2, w);
            assert_eq!(col % 4, 0);
            assert_eq!(owner[w], usize::MAX, "word {w} has two writers");
            owner[w] = lid;
        }
    }
    assert!(
        owner.iter().all(|&o| o != usize::MAX),
        "a word of the tile has no writer"
    );
    // a planted mistake is caught: q and m swapped in the load
    let bad = |lid: usize, m: usize| {
        let (r, q) = (lid >> 2, lid & 3);
        (r * 64 + 4 * m + 16 * q) >> 2
    };
    assert!((0..256).any(|lid| (0..4).any(|m| bad(lid, m) != pass1_store(lid, m))));
}

/// The source: under F1 the store in pass 1 and the load in pass 2 use the same expression as the P store.
#[test]
fn t437a_the_source_uses_one_index_expression() {
    let src = include_str!("../../../tools/nak/attn_fwd_tc.comp");
    let idx = "((prow + i0 + r) * T + kt * 64u + 4u * q + 16u * m) >> 2u";
    assert_eq!(
        src.matches(idx).count(),
        2,
        "S store (pass 1) and S load (pass 2)"
    );
    assert_eq!(
        src.matches("((prow + i0 + r) * T + kt * 64u + col) >> 2u")
            .count(),
        2,
        "P store: today's and F1's"
    );
    // under F1 pass 2 has no product with Q: the K product is only in the #else branch and pass 1
    let f1 = src
        .split("#ifdef F1\n        // ---- pass 2")
        .nth(1)
        .unwrap();
    let f1 = f1.split("#else").next().unwrap();
    assert!(!f1.contains("coopMatMulAdd(qa"));
    assert!(!f1.contains("load_rows("));
}

// ------------------------------------------------------------------ (b)–(d) through the command processor

struct Prog {
    code: &'static [u8],
    run: fn(&mut Launch<'_>) -> GpuResult<()>,
    needs: Needs,
    registers: u32,
    shared: SharedMemory,
}

const OLD: Prog = Prog {
    code: ftc::ATTN_FWD_TC,
    run: attn_fwd_tc_on_cpu,
    needs: ATTN_FWD_TC_NEEDS,
    registers: ftc::REGISTERS,
    shared: ftc::SHARED,
};
const OLD_PM: Prog = Prog {
    code: ftc::ATTN_FWD_TC_PM,
    run: attn_fwd_tc_pm_on_cpu,
    needs: ATTN_FWD_TC_PM_NEEDS,
    registers: ftc::PM_REGISTERS,
    shared: ftc::PM_SHARED,
};
// F1 launched with TODAY's QMD numbers (registers 120): the binding the OS does (d).
const F1: Prog = Prog {
    code: f1::ATTN_FWD_TC_F1,
    run: attn_fwd_tc_on_cpu,
    needs: ATTN_FWD_TC_NEEDS,
    registers: ftc::REGISTERS,
    shared: ftc::SHARED,
};
const F1_PM: Prog = Prog {
    code: f1::ATTN_FWD_TC_F1_PM,
    run: attn_fwd_tc_pm_on_cpu,
    needs: ATTN_FWD_TC_PM_NEEDS,
    registers: ftc::PM_REGISTERS,
    shared: ftc::PM_SHARED,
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
        p: P,
        att: OUT,
        batch: s.batch as u32,
        t: s.t as u32,
        c: s.c as u32,
        heads: s.heads as u32,
        scale: BArgs::scale_for(64),
    }
}

/// qkv random; p filled with NaN (nobody may write above the diagonal tile), att and the partials with SENTINEL.
fn fill(s: &AttnShape, seed: u64) -> impl FnOnce(&mut CommandProcessor) {
    let (nq, no, np) = s.sizes().unwrap();
    let mut r = rng(seed);
    let qkv: Vec<f32> = (0..nq).map(|_| 2.0 * r()).collect();
    let m = s.batch * s.t;
    let pl = m * (s.c / 64) + m / 64 * s.c;
    move |cp| {
        cp.mem.write_f32s(QKV, &qkv);
        cp.mem.write_f32s(P, &vec![f32::NAN; np]);
        cp.mem.write_f32s(OUT, &vec![SENTINEL; no]);
        cp.mem.write_f32s(PM, &vec![SENTINEL; pl + 16]);
    }
}

const SHAPES: [(usize, usize, usize); 4] = [(1, 64, 1), (2, 128, 2), (2, 192, 1), (1, 256, 2)];

#[test]
fn t437b_f1_same_bits_as_today() {
    for (i, &(batch, t, heads)) in SHAPES.iter().enumerate() {
        let s = shape(batch, t, heads);
        let a = fargs(&s);
        let (_, no, np) = s.sizes().unwrap();
        let (ok0, cp0) = launch(
            &OLD,
            &ftc::cbuf(&a).unwrap(),
            ftc::grid(&a),
            fill(&s, 70 + i as u64),
        );
        let (ok1, cp1) = launch(
            &F1,
            &f1::cbuf(&a).unwrap(),
            f1::grid(&a),
            fill(&s, 70 + i as u64),
        );
        assert!(ok0 && ok1, "T {t}: launches");
        let p0 = cp0.mem.read_f32s(P, np).unwrap();
        let p1 = cp1.mem.read_f32s(P, np).unwrap();
        assert_eq!(bits(&p0), bits(&p1), "T {t}: P");
        let att1 = cp1.mem.read_f32s(OUT, no).unwrap();
        assert_eq!(
            bits(&cp0.mem.read_f32s(OUT, no).unwrap()),
            bits(&att1),
            "T {t}: att"
        );
        assert!(
            att1.iter().all(|&x| x != SENTINEL && x.is_finite()),
            "T {t}: att whole"
        );
        // above the diagonal tile: still the planted NaN; at or below: finite
        for bh in 0..batch * heads {
            for i_row in 0..t {
                for j in 0..t {
                    let v = p1[(bh * t + i_row) * t + j];
                    if j / 64 > i_row / 64 {
                        assert!(v.is_nan(), "T {t}: wrote above the diagonal tile");
                    } else {
                        assert!(v.is_finite(), "T {t}: P not written at ({i_row}, {j})");
                    }
                }
            }
        }
    }
}

#[test]
fn t437b_f1_pm_same_bits_as_today_pm() {
    for (i, &(batch, t, heads)) in SHAPES.iter().enumerate() {
        let s = shape(batch, t, heads);
        let a = fargs(&s);
        let (_, no, np) = s.sizes().unwrap();
        let m = batch * t;
        let pl = m * (s.c / 64) + m / 64 * s.c;
        let cb = ftc::cbuf_pm(&a, PM).unwrap();
        let (ok0, cp0) = launch(&OLD_PM, &cb, ftc::grid(&a), fill(&s, 90 + i as u64));
        let (ok1, cp1) = launch(&F1_PM, &cb, f1::grid(&a), fill(&s, 90 + i as u64));
        assert!(ok0 && ok1, "T {t}: launches");
        assert_eq!(
            bits(&cp0.mem.read_f32s(P, np).unwrap()),
            bits(&cp1.mem.read_f32s(P, np).unwrap()),
            "T {t}: P"
        );
        assert_eq!(
            bits(&cp0.mem.read_f32s(OUT, no).unwrap()),
            bits(&cp1.mem.read_f32s(OUT, no).unwrap()),
            "T {t}: att"
        );
        assert_eq!(
            bits(&cp0.mem.read_f32s(PM, pl + 16).unwrap()),
            bits(&cp1.mem.read_f32s(PM, pl + 16).unwrap()),
            "T {t}: partials"
        );
    }
}

#[test]
fn t437c_refusals_write_nothing() {
    let s = shape(2, 128, 2);
    let a = fargs(&s);
    let (_, no, np) = s.sizes().unwrap();
    let mut b = a;
    b.p += 4;
    assert!(f1::cbuf(&b).is_none(), "the driver refuses a misaligned p");
    // the model refuses it too (cbuf built by hand from the good one)
    let mut cb = f1::cbuf(&a).unwrap().to_vec();
    let at = ftc::PUSH_BASE + 8; // p after qkv
    cb[at..at + 8].copy_from_slice(&(P + 4).to_le_bytes());
    let (ok, cp) = launch(&F1, &cb, f1::grid(&a), fill(&s, 5));
    assert!(!ok, "misaligned p accepted");
    assert!(
        cp.mem
            .read_f32s(OUT, no)
            .unwrap()
            .iter()
            .all(|&x| x == SENTINEL)
    );
    assert!(cp.mem.read_f32s(P, np).unwrap().iter().all(|x| x.is_nan()));
    // d != 64: C = 96 with 1 head
    let s2 = AttnShape {
        batch: 1,
        t: 64,
        c: 96,
        heads: 1,
    };
    assert!(f1::cbuf(&fargs(&s2)).is_none());
}

#[test]
fn t437d_todays_qmd_is_valid_for_f1() {
    const { assert!(f1::REGISTERS <= ftc::REGISTERS) };
    const { assert!(f1::PM_REGISTERS <= ftc::PM_REGISTERS) };
    assert_eq!(f1::SHARED, ftc::SHARED);
    assert_eq!(f1::BLOCK, ftc::BLOCK);
    assert_eq!(f1::CBUF_BYTES, ftc::CBUF_BYTES);
}
