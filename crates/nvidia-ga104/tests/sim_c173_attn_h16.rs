//! T438a–d — C-173 point 3, step D1 (`docs/C-173_ATENTIA_PROPRIE_PLAN.md` §10 and §12, predictions D1-1…D1-3 written
//! before the code, commit `a2479cc`): the pair `attn_back_tile0_tc_h16` (dS rounded to f16, stored as half rows) +
//! `attn_back_tile_tc16_h16` / `_h16_pm` (dQ, dK, dV reading them). D1-1, SIMULARE:
//! (a) the threads of the dS program's pass 2, from the GLSL index formulas: every half of a tile row written exactly
//!     once, inside the first 128 bytes of that row's f32 span of the SAME tile, and most of them over f32 words another
//!     thread loaded — which is why the program has a block barrier (ordering buffer memory) between the loads and the
//!     stores; the dqkv loader reads exactly those halves (the same index, 4 per 64-bit load);
//! (b) through our QMD + pushbuffer, two launches each: today (v5, then `tc16_v4` on f32 dS) and the pair (h16, then
//!     `tc16_h16` on the half rows) give the SAME dqkv bits (and `_pm` the same partials); the halves = f16 of today's
//!     dS where j ≤ i; the tiles right of the diagonal tile untouched (planted NaN); shapes T = 64, 128, 192, 256;
//! (c) `tc16_h16` does not read the second half of a tile row (pass 1's dP): NaN planted there → the same dqkv;
//! (d) refusals (nothing written): T not a multiple of 64, a misaligned dS, for both programs.
//! What the model cannot show: that the board's `F2FP.PACK_AB` in the dS program rounds like the one in `tc16_v4`
//! (the same instruction in both listings, T438 / `attn_back_h16` tests) and that the barrier orders the buffer
//! accesses (the listing has `membar` with every `bar.sync`). The proof is the row on the board.
//! Nothing here runs on the RTX 3070 Ti.

#![allow(clippy::needless_range_loop)]

use gpu_compute::layer::AttnShape;
use gpu_core::error::GpuResult;
use gpu_sim::cmdproc::{
    ATTN_BACK_TILE_TC16_H16_NEEDS, ATTN_BACK_TILE_TC16_H16_PM_NEEDS, ATTN_BACK_TILE_TC16_V4_NEEDS,
    ATTN_BACK_TILE_TC16_V4_PM_NEEDS, ATTN_BACK_TILE0_TC_H16_NEEDS, ATTN_BACK_TILE0_TC_V5_NEEDS,
    CommandProcessor, Launch, Needs, attn_back_tile_tc16_h16_on_cpu,
    attn_back_tile_tc16_h16_pm_on_cpu, attn_back_tile_tc16_v4_on_cpu,
    attn_back_tile_tc16_v4_pm_on_cpu, attn_back_tile0_tc_h16_on_cpu, attn_back_tile0_tc_v5_on_cpu,
};
use nvidia_ga104::attn_back::{Args, Mode};
use nvidia_ga104::attn_back_h16 as h16;
use nvidia_ga104::attn_back_tile_tc16_v4 as q4;
use nvidia_ga104::attn_back_tile0_tc_v4 as d4;
use nvidia_ga104::attn_back_tile0_tc_v5 as d5;
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::qmd::{ComputeQmd, SharedMemory};
use nvidia_rm570::regs::clc7c0 as c;

const CBUF: u64 = 0x20_0000;
const SEM: u64 = 0x30_0000;
const QMD: u64 = 0x31_0000;
const PUSH: u64 = 0x32_0000;
const QKV: u64 = 0x100_0000;
const P: u64 = 0x200_0000;
const DOUT: u64 = 0x300_0000;
const DS: u64 = 0x400_0000;
const OUT: u64 = 0x500_0000;
const PM: u64 = 0x600_0000;
const SENTINEL: f32 = -12345.0;

// ------------------------------------------------------------------ (a) the threads

/// Pass 2 of the dS program: thread lid (tx = lid % 16, ty = lid / 16) loads, for a = 0..3, the f32 vec4 at row
/// ty + 16 a, columns 4 tx .. +3 of the tile; it stores its 4 halves at half index 2 (row·64) + 4 tx (tile-relative,
/// row stride 64 floats = 128 halves) — the formula `((base + i T + jt 64) >> 1) + (x4 >> 2)` in 64-bit units.
fn ds_load_floats(lid: usize, a: usize) -> (usize, usize) {
    let (tx, ty) = (lid & 15, lid >> 4);
    let row = ty + 16 * a;
    (row * 64 + 4 * tx, 4)
}
fn ds_store_halves(lid: usize, a: usize) -> (usize, usize) {
    let (tx, ty) = (lid & 15, lid >> 4);
    let row = ty + 16 * a;
    // 64-bit unit index (row·64 floats = row·32 units) + x4 / 4, times 4 halves
    (4 * (row * 32 + tx), 4)
}
/// The dqkv loader (passes 0, 1): e = lid + 256 s, row e / 16, column (e % 16)·4; 64-bit unit `row·32 + (e % 16)`.
fn q_load_halves(lid: usize, s: usize) -> (usize, usize) {
    let e = lid + 256 * s;
    (4 * ((e >> 4) * 32 + (e & 15)), 4)
}

#[test]
fn t438a_the_threads_of_the_half_rows() {
    // f32 word w is loaded by `float_owner[w]`; half k (of the tile, in half units) is written by `half_writer[k]`
    let mut float_owner = vec![usize::MAX; 64 * 64];
    let mut half_writer = vec![usize::MAX; 2 * 64 * 64];
    for lid in 0..256 {
        for a in 0..4 {
            let (f, n) = ds_load_floats(lid, a);
            for w in f..f + n {
                assert_eq!(float_owner[w], usize::MAX);
                float_owner[w] = lid;
            }
            let (h, n) = ds_store_halves(lid, a);
            for k in h..h + n {
                assert_eq!(half_writer[k], usize::MAX, "half {k} written twice");
                half_writer[k] = lid;
            }
            // the halves hold the thread's own 4 columns of its own row
            let row = (lid >> 4) + 16 * a;
            assert_eq!(h, 2 * (row * 64) + 4 * (lid & 15));
        }
    }
    assert!(float_owner.iter().all(|&o| o != usize::MAX));
    let mut over_other = 0;
    for row in 0..64 {
        for k in 0..64 {
            let half = 2 * row * 64 + k;
            // every half of row `row` written once, only in the first 128 bytes (first 32 floats) of that row
            assert_ne!(
                half_writer[half],
                usize::MAX,
                "row {row} half {k} unwritten"
            );
            assert_eq!(
                half_writer[2 * row * 64 + 64 + k],
                usize::MAX,
                "second half written"
            );
            let float_word = row * 64 + k / 2;
            if float_owner[float_word] != half_writer[half] {
                over_other += 1;
            }
        }
    }
    // most halves land on f32 words another thread loaded: the barrier is needed
    assert!(over_other > 3 * 64 * 64 / 4, "{over_other}");
    // the dqkv loader reads exactly the written halves
    let mut read = vec![false; 2 * 64 * 64];
    for lid in 0..256 {
        for s in 0..4 {
            let (h, n) = q_load_halves(lid, s);
            for k in h..h + n {
                assert!(!read[k]);
                read[k] = true;
            }
        }
    }
    for k in 0..2 * 64 * 64 {
        assert_eq!(read[k], half_writer[k] != usize::MAX, "half {k}");
    }
}

#[test]
fn t438a_the_sources() {
    let ds = include_str!("../../../tools/nak/attn_back_tile0_tc_v4.comp");
    assert!(ds.contains("ds16.v[((base + i * T + jt * 64u) >> 1u) + (x4 >> 2u)] = hv[a];"));
    let h16 = ds
        .split("#ifdef H16\n    // Pass 2 (H16)")
        .nth(1)
        .unwrap()
        .split("#else  // H16")
        .next()
        .unwrap();
    let barrier = h16.find("controlBarrier(").unwrap();
    assert!(h16.find("lds_[a] = args.ds.v[o];").unwrap() < barrier);
    assert!(h16.find("ds16.v[").unwrap() > barrier);
    assert!(h16.contains("gl_StorageSemanticsBuffer"));
    let q = include_str!("../../../tools/nak/attn_back_tile_tc16_v4.comp");
    assert!(q.contains("ds16.v[(((base + row * T + col0) >> 1u) + ((e & 15u) * 4u >> 2u)) * ina]"));
}

// ------------------------------------------------------------------ (b)–(d) through the command processor

struct Prog {
    code: &'static [u8],
    at: u64,
    run: fn(&mut Launch<'_>) -> GpuResult<()>,
    needs: Needs,
    registers: u32,
    shared: SharedMemory,
}

const DS_OLD: Prog = Prog {
    code: d5::ATTN_BACK_TILE0_TC_V5,
    at: 0x10_0000,
    run: attn_back_tile0_tc_v5_on_cpu,
    needs: ATTN_BACK_TILE0_TC_V5_NEEDS,
    registers: d4::REGISTERS,
    shared: d4::SHARED,
};
const Q_OLD: Prog = Prog {
    code: q4::ATTN_BACK_TILE_TC16_V4,
    at: 0x14_0000,
    run: attn_back_tile_tc16_v4_on_cpu,
    needs: ATTN_BACK_TILE_TC16_V4_NEEDS,
    registers: q4::REGISTERS,
    shared: q4::SHARED,
};
const QPM_OLD: Prog = Prog {
    code: q4::ATTN_BACK_TILE_TC16_V4_PM,
    at: 0x14_0000,
    run: attn_back_tile_tc16_v4_pm_on_cpu,
    needs: ATTN_BACK_TILE_TC16_V4_PM_NEEDS,
    registers: q4::PM_REGISTERS,
    shared: q4::PM_SHARED,
};
// the pair launched with TODAY's QMD numbers (registers): the binding the OS does
const DS_NEW: Prog = Prog {
    code: h16::ATTN_BACK_TILE0_TC_H16,
    at: 0x10_0000,
    run: attn_back_tile0_tc_h16_on_cpu,
    needs: ATTN_BACK_TILE0_TC_H16_NEEDS,
    registers: d4::REGISTERS,
    shared: d4::SHARED,
};
const Q_NEW: Prog = Prog {
    code: h16::ATTN_BACK_TILE_TC16_H16,
    at: 0x14_0000,
    run: attn_back_tile_tc16_h16_on_cpu,
    needs: ATTN_BACK_TILE_TC16_H16_NEEDS,
    registers: q4::REGISTERS,
    shared: q4::SHARED,
};
const QPM_NEW: Prog = Prog {
    code: h16::ATTN_BACK_TILE_TC16_H16_PM,
    at: 0x14_0000,
    run: attn_back_tile_tc16_h16_pm_on_cpu,
    needs: ATTN_BACK_TILE_TC16_H16_PM_NEEDS,
    registers: q4::PM_REGISTERS,
    shared: q4::PM_SHARED,
};

/// One launch on an existing command processor.
fn run(cp: &mut CommandProcessor, prog: &Prog, cb: &[u8], grid: [u32; 3]) -> bool {
    cp.register_program_with_needs(prog.code, prog.run, prog.needs);
    cp.mem.write(prog.at, prog.code);
    cp.mem.write(CBUF, cb);
    cp.mem.write_u32(SEM, 0);
    let q = ComputeQmd {
        program_va: prog.at,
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
    cp.run_gpfifo(&[(e.entry0, e.entry1)]).is_ok() && cp.mem.read_u32(SEM).unwrap() == 1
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

fn args(batch: usize, t: usize, heads: usize, mode: Mode) -> Args {
    Args {
        qkv: QKV,
        p: P,
        dout: DOUT,
        ds: DS,
        dqkv: OUT,
        batch: batch as u32,
        t: t as u32,
        c: 64 * heads as u32,
        heads: heads as u32,
        scale: Args::scale_for(64),
        mode,
    }
}

/// A fresh processor with qkv, a causal softmax-like P (rows sum to ~1 on j ≤ i), dO; dS = NaN everywhere, dqkv and
/// the partials SENTINEL.
fn fresh(batch: usize, t: usize, heads: usize, seed: u64) -> CommandProcessor {
    let s = AttnShape {
        batch,
        t,
        c: 64 * heads,
        heads,
    };
    let (nq, no, np) = s.sizes().unwrap();
    let mut r = rng(seed);
    let qkv: Vec<f32> = (0..nq).map(|_| r()).collect();
    let dout: Vec<f32> = (0..no).map(|_| r()).collect();
    let mut p = vec![0.0f32; np];
    for bh in 0..batch * heads {
        for i in 0..t {
            for j in 0..=i {
                p[(bh * t + i) * t + j] = (0.5 * r() + 0.6) / (i + 1) as f32;
            }
        }
    }
    let m = batch * t;
    let pl = m * (3 * 64 * heads / 64) + m / 64 * 3 * 64 * heads;
    let mut cp = CommandProcessor::new();
    cp.mem.write_f32s(QKV, &qkv);
    cp.mem.write_f32s(P, &p);
    cp.mem.write_f32s(DOUT, &dout);
    cp.mem.write_f32s(DS, &vec![f32::NAN; np]);
    cp.mem.write_f32s(OUT, &vec![SENTINEL; nq]);
    cp.mem.write_f32s(PM, &vec![SENTINEL; pl + 16]);
    cp
}

const SHAPES: [(usize, usize, usize); 4] = [(1, 64, 1), (2, 128, 2), (2, 192, 1), (1, 256, 2)];

#[test]
fn t438b_the_pair_gives_todays_dqkv_bits() {
    for (n, &(batch, t, heads)) in SHAPES.iter().enumerate() {
        let a0 = args(batch, t, heads, Mode::Rows);
        let a1 = args(batch, t, heads, Mode::Columns);
        let nq = batch * t * 3 * 64 * heads;
        let np = batch * heads * t * t;
        // today
        let mut cp0 = fresh(batch, t, heads, 300 + n as u64);
        assert!(run(
            &mut cp0,
            &DS_OLD,
            &d5::cbuf(&a0).unwrap(),
            d5::grid(&a0)
        ));
        let ds_f32 = cp0.mem.read_f32s(DS, np).unwrap();
        assert!(run(
            &mut cp0,
            &Q_OLD,
            &q4::cbuf(&a1).unwrap(),
            q4::grid(&a1)
        ));
        let want = cp0.mem.read_f32s(OUT, nq).unwrap();
        // the pair
        let mut cp1 = fresh(batch, t, heads, 300 + n as u64);
        assert!(run(
            &mut cp1,
            &DS_NEW,
            &d4::cbuf(&a0).unwrap(),
            d4::grid(&a0)
        ));
        let half_rows = cp1.mem.read_f32s(DS, np).unwrap();
        assert!(run(
            &mut cp1,
            &Q_NEW,
            &q4::cbuf(&a1).unwrap(),
            q4::grid(&a1)
        ));
        let got = cp1.mem.read_f32s(OUT, nq).unwrap();
        assert_eq!(bits(&want), bits(&got), "T {t}: dqkv");
        assert!(got.iter().all(|&x| x != SENTINEL && x.is_finite()));
        // the halves = f16 of today's dS (j <= i); right of the diagonal tile: the planted NaN
        for bh in 0..batch * heads {
            for i in 0..t {
                for jt in 0..t / 64 {
                    let at = (bh * t + i) * t + 64 * jt;
                    if jt > i / 64 {
                        assert!(
                            half_rows[at..at + 64].iter().all(|x| x.is_nan()),
                            "T {t}: tile right written"
                        );
                        continue;
                    }
                    for k in 0..32 {
                        let u = half_rows[at + k].to_bits();
                        for (q, hv) in [(0, u & 0xffff), (1, u >> 16)] {
                            let j = 64 * jt + 2 * k + q;
                            let want = if j <= i {
                                gpu_compute::mma::f32_to_f16(ds_f32[at + 2 * k + q])
                            } else {
                                0
                            };
                            assert_eq!(hv as u16, want, "T {t}: half ({i}, {j})");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn t438b_the_pm_pair_gives_todays_partials() {
    for (n, &(batch, t, heads)) in SHAPES.iter().enumerate() {
        let a0 = args(batch, t, heads, Mode::Rows);
        let a1 = args(batch, t, heads, Mode::Columns);
        let nq = batch * t * 3 * 64 * heads;
        let m = batch * t;
        let pl = m * 3 * heads + m / 64 * 3 * 64 * heads;
        let cbq = q4::cbuf_pm(&a1, PM).unwrap();
        let mut cp0 = fresh(batch, t, heads, 400 + n as u64);
        assert!(run(
            &mut cp0,
            &DS_OLD,
            &d5::cbuf(&a0).unwrap(),
            d5::grid(&a0)
        ));
        assert!(run(&mut cp0, &QPM_OLD, &cbq, q4::grid(&a1)));
        let mut cp1 = fresh(batch, t, heads, 400 + n as u64);
        assert!(run(
            &mut cp1,
            &DS_NEW,
            &d4::cbuf(&a0).unwrap(),
            d4::grid(&a0)
        ));
        assert!(run(&mut cp1, &QPM_NEW, &cbq, q4::grid(&a1)));
        assert_eq!(
            bits(&cp0.mem.read_f32s(OUT, nq).unwrap()),
            bits(&cp1.mem.read_f32s(OUT, nq).unwrap()),
            "T {t}: dqkv"
        );
        let pm1 = cp1.mem.read_f32s(PM, pl + 16).unwrap();
        assert_eq!(
            bits(&cp0.mem.read_f32s(PM, pl + 16).unwrap()),
            bits(&pm1),
            "T {t}: partials"
        );
        assert!(pm1[..pl].iter().all(|&x| x != SENTINEL));
    }
}

#[test]
fn t438c_the_second_half_of_a_tile_row_is_not_read() {
    let (batch, t, heads) = (2, 128, 2);
    let a0 = args(batch, t, heads, Mode::Rows);
    let a1 = args(batch, t, heads, Mode::Columns);
    let nq = batch * t * 3 * 64 * heads;
    let np = batch * heads * t * t;
    let mut cp = fresh(batch, t, heads, 77);
    assert!(run(
        &mut cp,
        &DS_NEW,
        &d4::cbuf(&a0).unwrap(),
        d4::grid(&a0)
    ));
    assert!(run(&mut cp, &Q_NEW, &q4::cbuf(&a1).unwrap(), q4::grid(&a1)));
    let want = cp.mem.read_f32s(OUT, nq).unwrap();
    let mut v = cp.mem.read_f32s(DS, np).unwrap();
    for (w, x) in v.iter_mut().enumerate() {
        if w % 64 >= 32 {
            *x = f32::NAN;
        }
    }
    cp.mem.write_f32s(DS, &v);
    cp.mem.write_f32s(OUT, &vec![SENTINEL; nq]);
    assert!(run(&mut cp, &Q_NEW, &q4::cbuf(&a1).unwrap(), q4::grid(&a1)));
    assert_eq!(bits(&want), bits(&cp.mem.read_f32s(OUT, nq).unwrap()));
}

#[test]
fn t438d_refusals_write_nothing() {
    // T = 68: today's programs take it (a multiple of 4), the pair refuses it
    let (batch, t, heads) = (1, 68, 1);
    let a0 = args(batch, t, heads, Mode::Rows);
    let a1 = args(batch, t, heads, Mode::Columns);
    assert!(d4::fits(&a0) && !h16::fits_ds(&a0));
    assert!(q4::fits(&a1) && !h16::fits_dqkv(&a1));
    let np = batch * heads * t * t;
    let nq = batch * t * 3 * 64 * heads;
    let mut cp = fresh(batch, t, heads, 5);
    assert!(!run(
        &mut cp,
        &DS_NEW,
        &d4::cbuf(&a0).unwrap(),
        d4::grid(&a0)
    ));
    assert!(cp.mem.read_f32s(DS, np).unwrap().iter().all(|x| x.is_nan()));
    assert!(!run(
        &mut cp,
        &Q_NEW,
        &q4::cbuf(&a1).unwrap(),
        q4::grid(&a1)
    ));
    assert!(
        cp.mem
            .read_f32s(OUT, nq)
            .unwrap()
            .iter()
            .all(|&x| x == SENTINEL)
    );
    // a misaligned dS (8 mod 16) at T = 128
    let (batch, t, heads) = (1, 128, 1);
    let mut b0 = args(batch, t, heads, Mode::Rows);
    b0.ds += 8;
    assert!(!h16::fits_ds(&b0));
    let mut cb = d4::cbuf(&args(batch, t, heads, Mode::Rows))
        .unwrap()
        .to_vec();
    let at = 0x700 + 0x18;
    cb[at..at + 8].copy_from_slice(&(DS + 8).to_le_bytes());
    let mut cp = fresh(batch, t, heads, 6);
    assert!(!run(&mut cp, &DS_NEW, &cb, d4::grid(&b0)));
    let np = batch * heads * t * t;
    assert!(cp.mem.read_f32s(DS, np).unwrap().iter().all(|x| x.is_nan()));
}
