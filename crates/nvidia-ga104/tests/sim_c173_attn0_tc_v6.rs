//! T374 (C-173 (2) step A2, `docs/C-173_ATENTIA_PROPRIE_PLAN.md`, session 354), SIMULARE: `attn_back_tile0_tc_v6` =
//! v5 with dP never written — pass 1 keeps only the dot chain, pass 2 computes every dP tile again (`-DV6`). Prediction
//! A2-1 (written before the code, `6ace9c3`): the recomputed dP tile = the one written today bit for bit; the final dS
//! = v5 bit for bit.
//! Checked here: (1) the GLSL written out in Rust thread by thread — the shared-memory words each pass-2 product reads
//! (dO loaded once, V per tile) are EXACTLY the words pass 1's product read for the same tile (so the same product on
//! the same inputs in the same order); v6's global stores are exactly v5's final words, each word written once by one
//! thread (v5 writes the dP words twice); v6 never reads dS; (2) the CPU model written in the program's order
//! (`back0_model_recompute`: every tile computed twice, nothing kept) = today's model (`back0_model`) bit for bit, and
//! through our pushbuffer + QMD v6 = v5 bit for bit on the whole buffer (right of the diagonal tile the planted NaN
//! stays); (3) `attn_back_tile_tc16_v4` gives the same dQ / dK / dV bits from v6's dS; (4) unaligned shapes refused,
//! no write. That the board's tensor cores give the same bits twice for the same f16 words and order is an
//! ASSUMPTION (deterministic hardware), not proved here. Nothing here runs on the RTX 3070 Ti.

use std::collections::{HashMap, HashSet};

use gpu_sim::cmdproc::{
    ATTN_BACK_TILE_TC16_V4_NEEDS, ATTN_BACK_TILE0_TC_V4_NEEDS, ATTN_BACK_TILE0_TC_V5_NEEDS,
    ATTN_BACK_TILE0_TC_V6_NEEDS, CommandProcessor, Needs, ProgramFn, attn_back_tile_tc16_v4_on_cpu,
    attn_back_tile0_tc_v4_on_cpu, attn_back_tile0_tc_v5_on_cpu, attn_back_tile0_tc_v6_on_cpu,
};
use nvidia_ga104::attn_back::{Args, Mode};
use nvidia_ga104::attn_back_tile_tc16_v4::{self as c16, ATTN_BACK_TILE_TC16_V4};
use nvidia_ga104::attn_back_tile0_tc_v4::{self as v4, ATTN_BACK_TILE0_TC_V4};
use nvidia_ga104::attn_back_tile0_tc_v5::ATTN_BACK_TILE0_TC_V5;
use nvidia_ga104::attn_back_tile0_tc_v6::{self as v6, ATTN_BACK_TILE0_TC_V6};
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::qmd::{ComputeQmd, SharedMemory};
use nvidia_rm570::regs::clc7c0 as c;

#[derive(Clone, Copy, Debug)]
struct Shape {
    b: usize,
    t: usize,
    c: usize,
    h: usize,
}

impl Shape {
    fn d(&self) -> usize {
        self.c / self.h
    }
    fn nq(&self) -> usize {
        self.b * self.t * 3 * self.c
    }
    fn no(&self) -> usize {
        self.b * self.t * self.c
    }
    fn np(&self) -> usize {
        self.b * self.h * self.t * self.t
    }
}

/// Aligned shapes (T, d multiples of 4) with 1–4 row tiles, partial tiles (T = 100, 132, 200), several heads / samples.
const SHAPES: [Shape; 6] = [
    Shape {
        b: 2,
        t: 16,
        c: 32,
        h: 2,
    },
    Shape {
        b: 1,
        t: 64,
        c: 64,
        h: 1,
    },
    Shape {
        b: 2,
        t: 100,
        c: 96,
        h: 2,
    },
    Shape {
        b: 1,
        t: 132,
        c: 40,
        h: 1,
    },
    Shape {
        b: 1,
        t: 200,
        c: 192,
        h: 3,
    },
    Shape {
        b: 2,
        t: 256,
        c: 128,
        h: 2,
    },
];

/// The column bound of row i for v5 / v6: the end of the diagonal tile (or T).
fn lim(i: usize, t: usize) -> usize {
    (64 * (i / 64 + 1)).min(t)
}

// ---- (1) the GLSL, thread by thread ----

/// What one block's threads put in `sm` before a product, as the source writes it: word → (what, row, element pair).
/// `what` 0 = dO (row = the global row i, or `usize::MAX` for a zero), 1 = V (row = the global row jr, or MAX).
type Words = HashMap<usize, (u8, usize, usize)>;

/// Pass 1 at tile jt (both dO and V written by every thread).
fn sm_pass1(t: usize, d: usize, bx: usize, jt: usize) -> Words {
    let mut m = Words::new();
    for lid in 0..256usize {
        let (tx, ty) = (lid & 15, lid >> 4);
        let x4 = tx * 4;
        for s in 0..4 {
            let r = ty + 16 * s;
            let i = bx * 64 + r;
            let jr = jt * 64 + r;
            let q = r * 32 + (x4 >> 1);
            let ko = i < t && x4 < d;
            let kv = jr < t && x4 < d;
            for k in 0..2 {
                m.insert(q + k, (0, if ko { i } else { usize::MAX }, x4 + 2 * k));
                m.insert(
                    2048 + q + k,
                    (1, if kv { jr } else { usize::MAX }, x4 + 2 * k),
                );
            }
        }
    }
    m
}

/// Pass 2 of v6: dO written once (before the loop), V at tile jt — the sm image the product of tile jt reads.
/// `v_row_from_block` is the planted mistake: V's rows taken from the row block instead of the column tile.
fn sm_pass2(t: usize, d: usize, bx: usize, jt: usize, v_row_from_block: bool) -> Words {
    let mut m = Words::new();
    for lid in 0..256usize {
        let (tx, ty) = (lid & 15, lid >> 4);
        let x4 = tx * 4;
        for s in 0..4 {
            let r = ty + 16 * s;
            let i = bx * 64 + r;
            let q = r * 32 + (x4 >> 1);
            let ko = i < t && x4 < d;
            for k in 0..2 {
                m.insert(q + k, (0, if ko { i } else { usize::MAX }, x4 + 2 * k));
            }
        }
    }
    for lid in 0..256usize {
        let (tx, ty) = (lid & 15, lid >> 4);
        let x4 = tx * 4;
        for s in 0..4 {
            let r = ty + 16 * s;
            let jr = if v_row_from_block { bx } else { jt } * 64 + r;
            let q = r * 32 + (x4 >> 1);
            let kv = jr < t && x4 < d;
            for k in 0..2 {
                m.insert(
                    2048 + q + k,
                    (1, if kv { jr } else { usize::MAX }, x4 + 2 * k),
                );
            }
        }
    }
    m
}

/// A2-1 (the product's inputs): for every block and tile jt ≤ bx, the 4 096 words of `sm` the pass-2 product reads are
/// the words pass 1's product read (dO loaded once stays valid: pass 2 writes only the V half). Planted: V's rows from
/// the row block → differs on every tile left of the diagonal.
#[test]
fn t374_a_pass2_product_reads_pass1_words() {
    let mut tiles = 0usize;
    for s in SHAPES {
        let (t, d) = (s.t, s.d());
        for bx in 0..t.div_ceil(64) {
            for jt in 0..=bx {
                let w1 = sm_pass1(t, d, bx, jt);
                let w2 = sm_pass2(t, d, bx, jt, false);
                assert_eq!(w1.len(), 4096, "{s:?}");
                assert_eq!(w1, w2, "{s:?} bx {bx} jt {jt}");
                if jt < bx {
                    assert_ne!(w1, sm_pass2(t, d, bx, jt, true), "planted");
                }
                tiles += 1;
            }
        }
    }
    println!(
        "kt c173 A2-1 SIMULARE: {tiles} placi dP: trecerea 2 citeste exact cuvintele trecerii 1 (dO o data, V pe placa)"
    );
}

/// v6's global stores, thread by thread: (row i, first column j, thread). Only pass 2 (pass 1 stores nothing).
fn stores_v6(t: usize, bx: usize) -> Vec<(usize, usize, usize)> {
    let mut out = Vec::new();
    for lid in 0..256usize {
        let (tx, ty) = (lid & 15, lid >> 4);
        let x4 = tx * 4;
        for jt in 0..=bx {
            let j = jt * 64 + x4;
            for a in 0..4 {
                let i = bx * 64 + ty + 16 * a;
                if i < t && j < t {
                    out.push((i, j, lid));
                }
            }
        }
    }
    out
}

/// v5's (= v4's without the zero loop): pass 1's dP store, then pass 2 left of the diagonal and the diagonal tile.
fn stores_v5(t: usize, bx: usize) -> Vec<(usize, usize, usize)> {
    let mut out = Vec::new();
    for lid in 0..256usize {
        let (tx, ty) = (lid & 15, lid >> 4);
        let x4 = tx * 4;
        for jt in 0..=bx {
            for s in 0..4 {
                let i = bx * 64 + ty + 16 * s;
                let j = jt * 64 + x4;
                if i < t && j < t {
                    out.push((i, j, lid));
                }
            }
        }
        for jt in 0..bx {
            for a in 0..4 {
                let i = bx * 64 + ty + 16 * a;
                if i < t {
                    out.push((i, jt * 64 + x4, lid));
                }
            }
        }
        let j = bx * 64 + x4;
        for a in 0..4 {
            let i = bx * 64 + ty + 16 * a;
            if i < t && j < t {
                out.push((i, j, lid));
            }
        }
    }
    out
}

/// A2-1 (addresses): v6 writes every word of v5's final set exactly once, by the thread that writes it last in v5;
/// v5 writes the same words twice (dP, then dS). v6 reads dO, V and P only (its global loads in the source name no dS).
#[test]
fn t374_b_v6_stores_once_v5_twice() {
    let (mut w6, mut w5) = (0usize, 0usize);
    for s in SHAPES {
        let t = s.t;
        for bx in 0..t.div_ceil(64) {
            let mut once: HashMap<(usize, usize), usize> = HashMap::new();
            for (i, j, lid) in stores_v6(t, bx) {
                for k in 0..4 {
                    assert!(
                        once.insert((i, j + k), lid).is_none(),
                        "{s:?}: word twice in v6"
                    );
                }
            }
            let mut last5: HashMap<(usize, usize), usize> = HashMap::new();
            let mut n5 = 0usize;
            for (i, j, lid) in stores_v5(t, bx) {
                for k in 0..4 {
                    last5.insert((i, j + k), lid);
                    n5 += 1;
                }
            }
            assert_eq!(once, last5, "{s:?} bx {bx}");
            let rows = bx * 64..(bx * 64 + 64).min(t);
            let want: usize = rows.clone().map(|i| lim(i, t)).sum();
            assert_eq!(once.len(), want);
            assert_eq!(n5, 2 * want, "{s:?}: v5 writes dP then dS");
            w6 += once.len() * s.b * s.h;
            w5 += n5 * s.b * s.h;
        }
    }
    // the source: under V6 the only global loads are dout / qkv / p (dS is written only)
    let src = include_str!("../../../tools/nak/attn_back_tile0_tc_v4.comp");
    let v6_part = src.split("#ifdef V6\n    // Pass 2 of v6").nth(1).unwrap();
    let v6_part = v6_part.split("#else").next().unwrap();
    assert!(!v6_part.contains("= args.ds.v["), "v6 reads dS");
    assert!(v6_part.contains("args.ds.v[(base + i * T + j) >> 2u] ="));
    let pass1 = src.split("    float dot = 0.0;").nth(1).unwrap();
    let pass1 = pass1.split("#ifdef V6\n    // Pass 2").next().unwrap();
    let guarded: HashSet<&str> = pass1
        .split("#ifndef V6")
        .skip(1)
        .map(|p| p.split("#endif").next().unwrap())
        .collect();
    assert_eq!(guarded.len(), 1);
    assert!(
        guarded.iter().all(|g| g.contains("args.ds.v[")),
        "pass 1's dP store under #ifndef V6"
    );
    assert_eq!(
        pass1.matches("args.ds.v[").count(),
        1,
        "pass 1 touches dS only in the guarded store"
    );
    println!(
        "kt c173 A2-1 SIMULARE: firele v6 scriu {w6} cuvinte o singura data (v5: {w5} scrieri), dS necitit"
    );
}

// ---- (2)–(4) through the command-processor model ----

const CBUF: u64 = 0x20_0000;
const SEM: u64 = 0x30_0000;
const QMD: u64 = 0x70_0000;
const PUSH: u64 = 0x71_0000;
const P_V4: u64 = 0x80_0000;
const P_V5: u64 = 0x90_0000;
const P_C16: u64 = 0xa0_0000;
const P_V6: u64 = 0xb0_0000;
const QKV: u64 = 0x100_0000;
const P: u64 = 0x200_0000;
const DOUT: u64 = 0x300_0000;
const DS: u64 = 0x400_0000;
const DQKV: u64 = 0x500_0000;
/// A quiet NaN with a payload: what is "left as it was" must come back with these very bits.
const PLANTED: u32 = 0x7fc0_1234;
const SENTINEL: f32 = -12345.0;

struct Prog {
    va: u64,
    code: &'static [u8],
    run: ProgramFn,
    needs: Needs,
    registers: u32,
    shared: SharedMemory,
}

const V4: Prog = Prog {
    va: P_V4,
    code: ATTN_BACK_TILE0_TC_V4,
    run: attn_back_tile0_tc_v4_on_cpu,
    needs: ATTN_BACK_TILE0_TC_V4_NEEDS,
    registers: v4::REGISTERS,
    shared: v4::SHARED,
};
/// v5 launched with v4's QMD fields (registers and shared memory), as the OS will: only the address differs.
const V5: Prog = Prog {
    va: P_V5,
    code: ATTN_BACK_TILE0_TC_V5,
    run: attn_back_tile0_tc_v5_on_cpu,
    needs: ATTN_BACK_TILE0_TC_V5_NEEDS,
    registers: v4::REGISTERS,
    shared: v4::SHARED,
};
/// v6 launched with v4's QMD fields (registers ≤ v4's and the same shared memory; checked in the module), as the OS
/// will: only the address differs.
const V6: Prog = Prog {
    va: P_V6,
    code: ATTN_BACK_TILE0_TC_V6,
    run: attn_back_tile0_tc_v6_on_cpu,
    needs: ATTN_BACK_TILE0_TC_V6_NEEDS,
    registers: v4::REGISTERS,
    shared: v4::SHARED,
};
const C16: Prog = Prog {
    va: P_C16,
    code: ATTN_BACK_TILE_TC16_V4,
    run: attn_back_tile_tc16_v4_on_cpu,
    needs: ATTN_BACK_TILE_TC16_V4_NEEDS,
    registers: c16::REGISTERS,
    shared: c16::SHARED,
};

fn args(s: &Shape, mode: Mode, shift_ds: u64) -> Args {
    Args {
        qkv: QKV,
        p: P,
        dout: DOUT,
        ds: DS + shift_ds,
        dqkv: DQKV,
        batch: s.b as u32,
        t: s.t as u32,
        c: s.c as u32,
        heads: s.h as u32,
        scale: Args::scale_for(s.d() as u32),
        mode,
    }
}

fn rng(seed: u64) -> impl FnMut() -> f32 {
    let mut s = seed | 1;
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0
    }
}

/// qkv / dO in f16 range, P a real softmax (0 above the diagonal).
fn inputs(s: &Shape, seed: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut r = rng(seed);
    let qkv: Vec<f32> = (0..s.nq()).map(|_| r() / 2.0).collect();
    let dout = (0..s.no()).map(|_| r() / 16.0).collect();
    let shp = gpu_compute::layer::AttnShape {
        batch: s.b,
        t: s.t,
        c: s.c,
        heads: s.h,
    };
    let (p, _) =
        gpu_compute::layer::attn_fwd_gpu(&shp, &qkv, Args::scale_for(s.d() as u32)).unwrap();
    (qkv, p, dout)
}

fn board(s: &Shape, x: &(Vec<f32>, Vec<f32>, Vec<f32>), shift_ds: u64) -> CommandProcessor {
    let mut cp = CommandProcessor::new();
    for p in [&V4, &V5, &V6, &C16] {
        cp.register_program_with_needs(p.code, p.run, p.needs);
        cp.mem.write(p.va, p.code);
    }
    cp.mem.write_f32s(QKV, &x.0);
    cp.mem.write_f32s(P, &x.1);
    cp.mem.write_f32s(DOUT, &x.2);
    let fill = vec![f32::from_bits(PLANTED); s.np() + 16];
    cp.mem.write_f32s(DS + shift_ds, &fill);
    cp.mem.write_f32s(DQKV, &vec![SENTINEL; s.nq() + 16]);
    cp
}

/// One launch through a pushbuffer and a QMD, as the OS does.
fn launch(
    cp: &mut CommandProcessor,
    p: &Prog,
    cbuf: &[u8],
    grid: [u32; 3],
    block: [u32; 3],
) -> Result<(), gpu_core::error::GpuError> {
    cp.mem.write(CBUF, cbuf);
    cp.mem.write_u32(SEM, 0);
    let q = ComputeQmd {
        program_va: p.va,
        registers: p.registers,
        cbuf0_va: CBUF,
        cbuf0_size: cbuf.len() as u32,
        grid,
        block,
        release: Some((SEM, 1)),
    };
    cp.mem
        .write(QMD, &q.to_bytes_with_shared(&p.shared).unwrap());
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
    Ok(())
}

fn ds_launch(
    cp: &mut CommandProcessor,
    p: &Prog,
    s: &Shape,
    shift: u64,
) -> Result<(), gpu_core::error::GpuError> {
    let a = args(s, Mode::Rows, shift);
    // the bytes of v4's cbuf even for an unaligned shape (attn_back_tile0_tc's layout), so the model sees it
    let cb = nvidia_ga104::attn_back_tile0_tc::cbuf(&a).unwrap();
    launch(cp, p, &cb, v4::grid(&a), v4::BLOCK)
}

fn bits(cp: &CommandProcessor, va: u64, n: usize) -> Vec<u32> {
    cp.mem
        .read_f32s(va, n)
        .unwrap()
        .iter()
        .map(|x| x.to_bits())
        .collect()
}

/// A2-1 (values): the model in the program's order (each dP tile computed twice, nothing kept) = today's model bit
/// for bit at j < min(T, 64·(i/64 + 1)); through the command processor v6 = v5 on the WHOLE buffer (right of the
/// diagonal tile both leave the planted NaN) and = v4 where v5 writes.
#[test]
fn t374_c_v6_same_bits_as_v5() {
    let mut same = 0usize;
    for (n, s) in SHAPES.iter().enumerate() {
        let x = inputs(s, 700 + n as u64);
        let shp = gpu_compute::layer::AttnShape {
            batch: s.b,
            t: s.t,
            c: s.c,
            heads: s.h,
        };
        let sc = Args::scale_for(s.d() as u32);
        let m0 = gpu_compute::attn_tc::back0_model(&shp, &x.0, &x.1, &x.2, sc).unwrap();
        let m6 = gpu_compute::attn_tc::back0_model_recompute(
            &shp,
            &x.0,
            &x.1,
            &x.2,
            sc,
            gpu_compute::mma::GA104_OS335,
        )
        .unwrap();
        assert!(v6::fits(&args(s, Mode::Rows, 0)), "{s:?}");
        let run = |p: &Prog| {
            let mut cp = board(s, &x, 0);
            ds_launch(&mut cp, p, s, 0).unwrap();
            bits(&cp, DS, s.np() + 16)
        };
        let (d4, d5, d6) = (run(&V4), run(&V5), run(&V6));
        assert_eq!(d6, d5, "{s:?}");
        for bh in 0..s.b * s.h {
            for i in 0..s.t {
                for j in 0..lim(i, s.t) {
                    let k = (bh * s.t + i) * s.t + j;
                    assert_eq!(m6[k].to_bits(), m0[k].to_bits(), "{s:?} model ({i}, {j})");
                    assert_eq!(d6[k], d4[k], "{s:?} ({bh}, {i}, {j})");
                    assert_eq!(d6[k], m0[k].to_bits());
                    same += 1;
                }
                for j in lim(i, s.t)..s.t {
                    assert_eq!(d6[(bh * s.t + i) * s.t + j], PLANTED);
                }
            }
        }
    }
    println!(
        "kt c173 A2-1 SIMULARE: {same} cuvinte dS = v5 = v4 bit cu bit (modelul in ordinea lui v6, fiecare placa dP calculata de doua ori)"
    );
}

/// The consumer: `attn_back_tile_tc16_v4` (mode 1) gives the same dQ / dK / dV bits from v6's dS as from v4's.
#[test]
fn t374_d_tc16_v4_same_dqkv_from_v6() {
    for (n, s) in SHAPES.iter().enumerate() {
        let x = inputs(s, 900 + n as u64);
        let ac = args(s, Mode::Columns, 0);
        let cb = c16::cbuf(&ac).unwrap();
        let run = |p: &Prog| {
            let mut cp = board(s, &x, 0);
            ds_launch(&mut cp, p, s, 0).unwrap();
            launch(&mut cp, &C16, &cb, c16::grid(&ac), c16::BLOCK).unwrap();
            bits(&cp, DQKV, s.nq() + 16)
        };
        let (g4, g6) = (run(&V4), run(&V6));
        assert!(g4[..s.nq()].iter().all(|&w| f32::from_bits(w).is_finite()));
        assert_eq!(g4, g6, "{s:?}");
    }
    println!("kt c173 A2-1 SIMULARE: tc16_v4 da aceiasi biti dQ/dK/dV din dS-ul lui v6 (6 forme)");
}

/// Unaligned shapes: refused by `fits` / `cbuf` and by v6's model, which writes nothing.
#[test]
fn t374_e_unaligned_refused_no_write() {
    for (s, shift) in [
        (
            Shape {
                b: 1,
                t: 130,
                c: 64,
                h: 1,
            },
            0u64,
        ),
        (
            Shape {
                b: 1,
                t: 16,
                c: 12,
                h: 2,
            },
            0,
        ),
        (
            Shape {
                b: 1,
                t: 16,
                c: 32,
                h: 2,
            },
            4,
        ),
    ] {
        let a = args(&s, Mode::Rows, shift);
        assert!(!v6::fits(&a), "{s:?} +{shift}");
        assert!(v6::cbuf(&a).is_none());
        let x = inputs(&s, 11);
        let mut cp = board(&s, &x, shift);
        assert!(ds_launch(&mut cp, &V6, &s, shift).is_err(), "{s:?}");
        assert!(
            bits(&cp, DS + shift, s.np() + 16)
                .iter()
                .all(|&w| w == PLANTED)
        );
    }
}

/// The OS's attention probe sets: v6 fits exactly where v4 fits.
#[test]
fn t374_f_probe_sets_as_v4() {
    use nvidia_ga104::attn_tile_probe::SETS;
    for s in SETS {
        let a = s.back_args(0x10_0000, Mode::Rows);
        assert_eq!(v6::fits(&a), v4::fits(&a), "{}", s.name);
    }
}
