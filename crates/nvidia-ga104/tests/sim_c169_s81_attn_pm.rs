//! T405a–e — C-169 §81 step 2a (`docs/C-169_PAS_8BITI_PLAN.md` §81, predictions Q1–Q6 written before the code, commit
//! `16f0dbb`): the partial maxima of `q8_wmax` made by the two attention programs that write the matrices of the
//! pairs — `attn_fwd_tc_pm` (`attn_fwd_tc.comp -DPMAX`: att = X of the out pair) and `attn_back_tile_tc16_v4_pm`
//! (`attn_back_tile_tc16_v4.comp -DPMAX`: dqkv = dY of the qkv pair). Q2, SIMULARE:
//! (a) the endings of both programs modelled lane by lane (the same indices, the same `max` order, the shuffles and the
//!     shared hand-over, the scratch words checked written once before they are read): every partial of the whole
//!     matrix written exactly once, = `q8_pm_partials` bit for bit (so, joined two by two, = `q8_wmax`'s);
//! (b) through our QMD + pushbuffer: `_pm` writes the same att / P (forward) and dqkv (backward) as today's program,
//!     bit for bit, plus those partials, nothing after them; shapes T = 64 (one tile), 128, 192 (an odd number of
//!     row tiles: the middle block does one), B = 2, H = 1 and 2;
//! (c) a mode other than 1 (backward): nothing written, as the program;
//! (d) the refusals (no write at all): `pm` at 0, misaligned, overlapping an input or the output, `pm_rows` ≠ B·T, a
//!     partial grid, d ≠ 64 (backward);
//! (e) the driver side: `fits_pm` / `cbuf_pm` refuse what the model refuses and lay out `pm` / `pm_rows` where the
//!     programs read them (0x730 / 0x738, 0x740 / 0x748), today's bytes unchanged.
//! Edges in the values (a): ±0, subnormals (flushed by the maxima), NaN rows, a null column, huge values.
//! Nothing here runs on the RTX 3070 Ti.

// The lane models keep the GLSL's index loops on purpose (the same lid, s, e as the program).
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use gpu_compute::layer::AttnShape;
use gpu_compute::math::ftz;
use gpu_core::error::GpuResult;
use gpu_sim::cmdproc::{
    ATTN_BACK_TILE_TC16_V4_NEEDS, ATTN_BACK_TILE_TC16_V4_PM_NEEDS, ATTN_FWD_TC_NEEDS,
    ATTN_FWD_TC_PM_NEEDS, CommandProcessor, Launch, Needs, attn_back_tile_tc16_v4_on_cpu,
    attn_back_tile_tc16_v4_pm_on_cpu, attn_fwd_tc_on_cpu, attn_fwd_tc_pm_on_cpu, q8_pm_partials,
};
use nvidia_ga104::attn_back::{Args as BArgs, Mode};
use nvidia_ga104::attn_back_tile_tc16_v4 as bv4;
use nvidia_ga104::attn_fwd::Args as FArgs;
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
const P: u64 = 0x200_0000;
const DOUT: u64 = 0x300_0000;
const DS: u64 = 0x400_0000;
const OUT: u64 = 0x500_0000; // att (forward) or dqkv (backward)
const PM: u64 = 0x600_0000;
const SENTINEL: f32 = -12345.0;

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

/// |v| as the programs take it (`abs` on an FTZ machine) and their `max` (FMNMX: a NaN operand is ignored).
fn ab(v: f32) -> f32 {
    ftz(v).abs()
}
fn mx(a: f32, b: f32) -> f32 {
    a.max(b)
}

/// The partial writes of a lane model: value and count per float of the partials area.
struct Writes {
    v: Vec<f32>,
    n: Vec<u32>,
}

impl Writes {
    fn new(len: usize) -> Writes {
        Writes {
            v: vec![f32::NAN; len],
            n: vec![0; len],
        }
    }
    fn put(&mut self, i: usize, x: f32) {
        self.v[i] = x;
        self.n[i] += 1;
    }
    /// Every partial written exactly once and = `q8_pm_partials` bit for bit.
    fn check(&self, want: &[f32], what: &str) {
        assert_eq!(self.v.len(), want.len(), "{what}: length");
        for i in 0..want.len() {
            assert_eq!(
                self.n[i], 1,
                "{what}: partial {i} written {} times",
                self.n[i]
            );
            assert_eq!(
                self.v[i].to_bits(),
                want[i].to_bits(),
                "{what}: partial {i}"
            );
        }
    }
}

/// Values with the edges: ±0, subnormals, NaN rows, one null column, huge values; the rest uniform in ±amp.
fn matrix(seed: u64, m: usize, n: usize, amp: f32) -> Vec<f32> {
    let mut r = rng(seed);
    let mut v: Vec<f32> = (0..m * n).map(|_| r() * amp).collect();
    for i in 0..m * n {
        match i % 97 {
            3 => v[i] = -0.0,
            5 => v[i] = 0.0,
            7 => v[i] = f32::from_bits(0x0000_1234), // subnormal
            11 => v[i] = -f32::from_bits(0x0040_0000), // subnormal
            13 => v[i] = 3.0e38,
            _ => {}
        }
    }
    for c0 in 0..n {
        if c0 % 37 == 9 {
            for r0 in 0..m {
                v[r0 * n + c0] = 0.0; // a null column
            }
        }
    }
    for r0 in (0..m).step_by(29) {
        for c0 in 0..n {
            v[r0 * n + c0] = f32::NAN; // a NaN row
        }
    }
    v
}

// ------------------------------------------------------------------ (a) the endings, lane by lane

/// The ending of `attn_fwd_tc.comp -DPMAX` for row tile `rt` of batch `b`, head `h` (att [B·T, C], C = 64·heads).
fn fwd_ending(
    att: &[f32],
    rows: usize,
    heads: usize,
    t: usize,
    b: usize,
    rt: usize,
    h: usize,
    w: &mut Writes,
) {
    let c = 64 * heads;
    let (brow, i0) = (b * t, rt * 64);
    let mut pmr = [[0f32; 4]; 256];
    let mut pmc = [[0f32; 4]; 256];
    for lid in 0..256 {
        for s in 0..4 {
            let e = lid + 256 * s;
            let rr = e >> 4;
            let x = (e & 15) << 2;
            let ov: Vec<f32> = (0..4)
                .map(|k| att[(brow + i0 + rr) * c + h * 64 + x + k])
                .collect();
            let av: Vec<f32> = ov.iter().map(|&v| ab(v)).collect();
            for k in 0..4 {
                pmc[lid][k] = mx(pmc[lid][k], av[k]);
            }
            pmr[lid][s] = mx(0.0, mx(mx(av[0], av[1]), mx(av[2], av[3])));
        }
    }
    for s in 0..4 {
        let mut x = 1;
        while x < 16 {
            let old = pmr;
            for lid in 0..256 {
                pmr[lid][s] = mx(old[lid][s], old[lid ^ x][s]);
            }
            x *= 2;
        }
    }
    let old = pmc;
    for lid in 0..256 {
        for k in 0..4 {
            pmc[lid][k] = mx(old[lid][k], old[lid ^ 16][k]);
        }
    }
    let mut scratch: Vec<Option<f32>> = vec![None; 512];
    for lid in 0..256 {
        let (rr0, x0) = (lid >> 4, (lid & 15) << 2);
        if x0 == 0 {
            for s in 0..4 {
                w.put((brow + i0 + rr0 + 16 * s) * heads + h, pmr[lid][s]);
            }
        }
        if rr0 & 1 == 0 {
            let so = (rr0 >> 1) * 64 + x0;
            for k in 0..4 {
                assert!(
                    scratch[so + k].is_none(),
                    "fwd: scratch word {} written twice",
                    so + k
                );
                scratch[so + k] = Some(pmc[lid][k]);
            }
        }
    }
    // barrier
    for lid in 0..64 {
        let mut cm = 0.0f32;
        for k in 0..8 {
            cm = mx(
                cm,
                scratch[64 * k + lid].expect("fwd: scratch word read before written"),
            );
        }
        w.put(rows * heads + ((brow + i0) >> 6) * c + h * 64 + lid, cm);
    }
}

/// The ending of `attn_back_tile_tc16_v4.comp -DPMAX` for pass `pass`, row tile `bx` of batch `b`, head `h` (dqkv
/// [B·T, 3C]).
fn back_ending(
    g: &[f32],
    rows: usize,
    heads: usize,
    t: usize,
    b: usize,
    bx: usize,
    pass: usize,
    h: usize,
    w: &mut Writes,
) {
    let c = 64 * heads;
    let row3 = 3 * c;
    let t0 = bx * 64;
    let mut pmr = [[0f32; 16]; 256];
    let mut pmc = [0f32; 256];
    for lid in 0..256 {
        for s in 0..16 {
            let e = lid + 256 * s;
            let (r, x) = (e >> 6, e & 63);
            let av = ab(g[(b * t + t0 + r) * row3 + pass * c + h * 64 + x]);
            pmc[lid] = mx(pmc[lid], av);
            pmr[lid][s] = mx(0.0, av);
        }
    }
    for s in 0..16 {
        let mut x = 1;
        while x < 32 {
            let old = pmr;
            for lid in 0..256 {
                pmr[lid][s] = mx(old[lid][s], old[lid ^ x][s]);
            }
            x *= 2;
        }
    }
    let mut pms: Vec<Option<f32>> = vec![None; 384];
    for lid in 0..256 {
        assert!(pms[lid].is_none());
        pms[lid] = Some(pmc[lid]);
        if lid & 31 == 0 {
            for s in 0..16 {
                let i = 256 + ((lid >> 5) & 1) * 64 + (lid >> 6) + 4 * s;
                assert!(pms[i].is_none(), "back: pms[{i}] written twice");
                pms[i] = Some(pmr[lid][s]);
            }
        }
    }
    assert!(
        pms.iter().all(|x| x.is_some()),
        "back: a pms word never written"
    );
    let q = |i: usize| pms[i].unwrap();
    let n64 = row3 >> 6;
    for lid in 0..128 {
        if lid < 64 {
            w.put(
                (b * t + t0 + lid) * n64 + ((pass * c) >> 6) + h,
                mx(q(256 + lid), q(320 + lid)),
            );
        } else {
            let x = lid - 64;
            let cm = mx(mx(q(x), q(64 + x)), mx(q(128 + x), q(192 + x)));
            w.put(
                rows * n64 + ((b * t + t0) >> 6) * row3 + pass * c + h * 64 + x,
                cm,
            );
        }
    }
}

#[test]
fn t405a_endings_lane_by_lane_equal_q8_pm_partials() {
    for (seed, batch, t, heads) in [
        (1, 1, 64, 1),
        (2, 2, 128, 2),
        (3, 2, 192, 3),
        (4, 1, 512, 2),
    ] {
        let rows = batch * t;
        let c = 64 * heads;
        let nt = t / 64;
        // forward: the blocks of the pair grid, each row tile once
        let att = matrix(seed, rows, c, 4.0);
        let mut w = Writes::new(rows * heads + rows / 64 * c);
        for b in 0..batch {
            for h in 0..heads {
                for bx in 0..nt.div_ceil(2) {
                    let (rts, k) = ftc::row_tiles(bx as u32, nt as u32);
                    for &rt in &rts[..k] {
                        fwd_ending(&att, rows, heads, t, b, rt as usize, h, &mut w);
                    }
                }
            }
        }
        w.check(&q8_pm_partials(&att, rows, c), &alloc_name("fwd", t, heads));
        // backward: every (b, h, bx), three passes
        let g = matrix(seed + 10, rows, 3 * c, 0.5);
        let mut w = Writes::new(rows * 3 * heads + rows / 64 * 3 * c);
        for b in 0..batch {
            for h in 0..heads {
                for bx in 0..nt {
                    for pass in 0..3 {
                        back_ending(&g, rows, heads, t, b, bx, pass, h, &mut w);
                    }
                }
            }
        }
        let want = q8_pm_partials(&g, rows, 3 * c);
        w.check(&want, &alloc_name("back", t, heads));
        // joined two by two, the row partials are q8_wmax's 128-column ones (3C = 192·heads: even column count)
        let n64 = 3 * c / 64;
        for r in 0..rows {
            for j in 0..n64 / 2 {
                let want128 = (0..128).fold(0f32, |a, k| a.max(ab(g[r * 3 * c + 128 * j + k])));
                let got = mx(w.v[r * n64 + 2 * j], w.v[r * n64 + 2 * j + 1]);
                assert_eq!(
                    got.to_bits(),
                    want128.to_bits(),
                    "back: 128-column partial r {r} j {j}"
                );
            }
        }
    }
}

fn alloc_name(what: &str, t: usize, heads: usize) -> String {
    format!("{what} T {t} H {heads}")
}

// ------------------------------------------------------------------ (b)–(d) through the command processor

struct Prog {
    code: &'static [u8],
    run: fn(&mut Launch<'_>) -> GpuResult<()>,
    needs: Needs,
    registers: u32,
    shared: SharedMemory,
}

/// One launch through our QMD + pushbuffer; returns (result, cp).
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

const F_OLD: Prog = Prog {
    code: ftc::ATTN_FWD_TC,
    run: attn_fwd_tc_on_cpu,
    needs: ATTN_FWD_TC_NEEDS,
    registers: ftc::REGISTERS,
    shared: ftc::SHARED,
};
const F_PM: Prog = Prog {
    code: ftc::ATTN_FWD_TC_PM,
    run: attn_fwd_tc_pm_on_cpu,
    needs: ATTN_FWD_TC_PM_NEEDS,
    registers: ftc::PM_REGISTERS,
    shared: ftc::PM_SHARED,
};
const B_OLD: Prog = Prog {
    code: bv4::ATTN_BACK_TILE_TC16_V4,
    run: attn_back_tile_tc16_v4_on_cpu,
    needs: ATTN_BACK_TILE_TC16_V4_NEEDS,
    registers: bv4::REGISTERS,
    shared: bv4::SHARED,
};
const B_PM: Prog = Prog {
    code: bv4::ATTN_BACK_TILE_TC16_V4_PM,
    run: attn_back_tile_tc16_v4_pm_on_cpu,
    needs: ATTN_BACK_TILE_TC16_V4_PM_NEEDS,
    registers: bv4::PM_REGISTERS,
    shared: bv4::PM_SHARED,
};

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

fn bargs(s: &AttnShape) -> BArgs {
    BArgs {
        qkv: QKV,
        p: P,
        dout: DOUT,
        ds: DS,
        dqkv: OUT,
        batch: s.batch as u32,
        t: s.t as u32,
        c: s.c as u32,
        heads: s.heads as u32,
        scale: BArgs::scale_for(64),
        mode: Mode::Columns,
    }
}

fn pm_len(s: &AttnShape, n: usize) -> usize {
    let m = s.batch * s.t;
    m * (n / 64) + m / 64 * n
}

/// Inputs of a forward launch; P and att filled with SENTINEL, the partials area too (+16 after it).
fn fill_fwd(s: &AttnShape, seed: u64) -> impl FnOnce(&mut CommandProcessor) {
    let (nq, no, np) = s.sizes().unwrap();
    let mut r = rng(seed);
    let qkv: Vec<f32> = (0..nq).map(|_| r()).collect();
    let pl = pm_len(s, s.c);
    move |cp| {
        cp.mem.write_f32s(QKV, &qkv);
        cp.mem.write_f32s(P, &vec![SENTINEL; np]);
        cp.mem.write_f32s(OUT, &vec![SENTINEL; no]);
        cp.mem.write_f32s(PM, &vec![SENTINEL; pl + 16]);
    }
}

fn fill_back(s: &AttnShape, seed: u64) -> impl FnOnce(&mut CommandProcessor) {
    let (nq, no, np) = s.sizes().unwrap();
    let mut r = rng(seed);
    let qkv: Vec<f32> = (0..nq).map(|_| r()).collect();
    let p: Vec<f32> = (0..np).map(|_| 0.5 * r() + 0.5).collect();
    let dout: Vec<f32> = (0..no).map(|_| r()).collect();
    let ds: Vec<f32> = (0..np).map(|_| 0.25 * r()).collect();
    let pl = pm_len(s, 3 * s.c);
    move |cp| {
        cp.mem.write_f32s(QKV, &qkv);
        cp.mem.write_f32s(P, &p);
        cp.mem.write_f32s(DOUT, &dout);
        cp.mem.write_f32s(DS, &ds);
        cp.mem.write_f32s(OUT, &vec![SENTINEL; nq]);
        cp.mem.write_f32s(PM, &vec![SENTINEL; pl + 16]);
    }
}

const SHAPES: [(usize, usize, usize); 4] = [(1, 64, 1), (2, 128, 2), (2, 192, 1), (1, 256, 2)];

#[test]
fn t405b_fwd_pm_same_bits_plus_partials() {
    for (i, &(batch, t, heads)) in SHAPES.iter().enumerate() {
        let s = shape(batch, t, heads);
        let a = fargs(&s);
        let (_, no, np) = s.sizes().unwrap();
        let pl = pm_len(&s, s.c);
        let (ok0, cp0) = launch(
            &F_OLD,
            &ftc::cbuf(&a).unwrap(),
            ftc::grid(&a),
            fill_fwd(&s, 40 + i as u64),
        );
        let (ok1, cp1) = launch(
            &F_PM,
            &ftc::cbuf_pm(&a, PM).unwrap(),
            ftc::grid(&a),
            fill_fwd(&s, 40 + i as u64),
        );
        assert!(ok0 && ok1, "T {t}: launches");
        let att0 = cp0.mem.read_f32s(OUT, no).unwrap();
        let att1 = cp1.mem.read_f32s(OUT, no).unwrap();
        assert_eq!(bits(&att0), bits(&att1), "T {t}: att");
        assert_eq!(
            bits(&cp0.mem.read_f32s(P, np).unwrap()),
            bits(&cp1.mem.read_f32s(P, np).unwrap()),
            "T {t}: P"
        );
        assert!(att1.iter().all(|&x| x != SENTINEL), "T {t}: att whole");
        let pm = cp1.mem.read_f32s(PM, pl + 16).unwrap();
        assert_eq!(
            bits(&pm[..pl]),
            bits(&q8_pm_partials(&att1, batch * t, s.c)),
            "T {t}: partials"
        );
        assert!(
            pm[pl..].iter().all(|&x| x == SENTINEL),
            "T {t}: wrote after the partials"
        );
        // today's program does not touch the area
        let pm0 = cp0.mem.read_f32s(PM, pl + 16).unwrap();
        assert!(pm0.iter().all(|&x| x == SENTINEL));
    }
}

#[test]
fn t405b_back_pm_same_bits_plus_partials() {
    for (i, &(batch, t, heads)) in SHAPES.iter().enumerate() {
        let s = shape(batch, t, heads);
        let a = bargs(&s);
        let (nq, _, _) = s.sizes().unwrap();
        let pl = pm_len(&s, 3 * s.c);
        let (ok0, cp0) = launch(
            &B_OLD,
            &bv4::cbuf(&a).unwrap(),
            bv4::grid(&a),
            fill_back(&s, 50 + i as u64),
        );
        let (ok1, cp1) = launch(
            &B_PM,
            &bv4::cbuf_pm(&a, PM).unwrap(),
            bv4::grid(&a),
            fill_back(&s, 50 + i as u64),
        );
        assert!(ok0 && ok1, "T {t}: launches");
        let g0 = cp0.mem.read_f32s(OUT, nq).unwrap();
        let g1 = cp1.mem.read_f32s(OUT, nq).unwrap();
        assert_eq!(bits(&g0), bits(&g1), "T {t}: dqkv");
        assert!(g1.iter().all(|&x| x != SENTINEL), "T {t}: dqkv whole");
        let pm = cp1.mem.read_f32s(PM, pl + 16).unwrap();
        assert_eq!(
            bits(&pm[..pl]),
            bits(&q8_pm_partials(&g1, batch * t, 3 * s.c)),
            "T {t}: partials"
        );
        assert!(
            pm[pl..].iter().all(|&x| x == SENTINEL),
            "T {t}: wrote after the partials"
        );
    }
}

/// (c) mode 0: the program returns at once — nothing written, the partials neither.
#[test]
fn t405c_back_pm_mode_0_writes_nothing() {
    let s = shape(1, 128, 2);
    let a = bargs(&s);
    let mut cb = bv4::cbuf_pm(&a, PM).unwrap();
    cb[0x738..0x73c].copy_from_slice(&0u32.to_le_bytes());
    let (ok, cp) = launch(&B_PM, &cb, bv4::grid(&a), fill_back(&s, 7));
    assert!(ok);
    let (nq, _, _) = s.sizes().unwrap();
    assert!(
        cp.mem
            .read_f32s(OUT, nq)
            .unwrap()
            .iter()
            .all(|&x| x == SENTINEL)
    );
    let pl = pm_len(&s, 3 * s.c);
    assert!(
        cp.mem
            .read_f32s(PM, pl)
            .unwrap()
            .iter()
            .all(|&x| x == SENTINEL)
    );
}

fn set_u64(cb: &mut [u8], at: usize, v: u64) {
    cb[at..at + 8].copy_from_slice(&v.to_le_bytes());
}
fn set_u32(cb: &mut [u8], at: usize, v: u32) {
    cb[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

/// (d) the refusals: the launch fails, NOTHING is written (att / dqkv / P and the partials stay SENTINEL).
#[test]
fn t405d_refusals_write_nothing() {
    let s = shape(2, 128, 2);
    let rows = (s.batch * s.t) as u32;
    // forward
    let a = fargs(&s);
    let good = ftc::cbuf_pm(&a, PM).unwrap();
    let (_, no, np) = s.sizes().unwrap();
    let mut cases: Vec<(&str, Vec<u8>, [u32; 3])> = Vec::new();
    let g = ftc::grid(&a);
    let mut cb = good.to_vec();
    set_u64(&mut cb, 0x730, 0);
    cases.push(("pm 0", cb, g));
    let mut cb = good.to_vec();
    set_u64(&mut cb, 0x730, PM + 8);
    cases.push(("pm 8 mod 16", cb, g));
    let mut cb = good.to_vec();
    set_u64(&mut cb, 0x730, OUT + 0x100);
    cases.push(("pm over att", cb, g));
    let mut cb = good.to_vec();
    set_u64(&mut cb, 0x730, QKV);
    cases.push(("pm over qkv", cb, g));
    let mut cb = good.to_vec();
    set_u32(&mut cb, 0x738, rows - 64);
    cases.push(("pm_rows", cb, g));
    cases.push(("partial grid x", good.to_vec(), [g[0] - 1, g[1], g[2]]));
    cases.push(("partial grid y", good.to_vec(), [g[0], g[1] - 1, g[2]]));
    for (name, cb, grid) in cases {
        let (ok, cp) = launch(&F_PM, &cb, grid, fill_fwd(&s, 9));
        assert!(!ok, "fwd {name}: accepted");
        assert!(
            cp.mem
                .read_f32s(OUT, no)
                .unwrap()
                .iter()
                .all(|&x| x == SENTINEL),
            "fwd {name}: att written"
        );
        assert!(
            cp.mem
                .read_f32s(P, np)
                .unwrap()
                .iter()
                .all(|&x| x == SENTINEL),
            "fwd {name}: P written"
        );
        let pl = pm_len(&s, s.c);
        assert!(
            cp.mem
                .read_f32s(PM, pl)
                .unwrap()
                .iter()
                .all(|&x| x == SENTINEL),
            "fwd {name}: pm written"
        );
    }
    // backward
    let a = bargs(&s);
    let good = bv4::cbuf_pm(&a, PM).unwrap();
    let (nq, _, _) = s.sizes().unwrap();
    let g = bv4::grid(&a);
    let mut cases: Vec<(&str, Vec<u8>, [u32; 3])> = Vec::new();
    let mut cb = good.to_vec();
    set_u64(&mut cb, 0x740, 0);
    cases.push(("pm 0", cb, g));
    let mut cb = good.to_vec();
    set_u64(&mut cb, 0x740, PM + 4);
    cases.push(("pm 4 mod 16", cb, g));
    let mut cb = good.to_vec();
    set_u64(&mut cb, 0x740, OUT + 0x40);
    cases.push(("pm over dqkv", cb, g));
    let mut cb = good.to_vec();
    set_u64(&mut cb, 0x740, DS);
    cases.push(("pm over dS", cb, g));
    let mut cb = good.to_vec();
    set_u32(&mut cb, 0x748, rows + 64);
    cases.push(("pm_rows", cb, g));
    cases.push(("partial grid x", good.to_vec(), [g[0] - 1, g[1], g[2]]));
    cases.push(("partial grid z", good.to_vec(), [g[0], g[1], g[2] - 1]));
    let mut cb = good.to_vec();
    // d = 32: C 128 with 4 heads (the shape tc16_v4 itself takes)
    set_u32(&mut cb, 0x730, 4);
    set_u32(&mut cb, 0x734, 32);
    cases.push(("d 32", cb, [g[0], 4, g[2]]));
    for (name, cb, grid) in cases {
        let (ok, cp) = launch(&B_PM, &cb, grid, fill_back(&s, 11));
        assert!(!ok, "back {name}: accepted");
        assert!(
            cp.mem
                .read_f32s(OUT, nq)
                .unwrap()
                .iter()
                .all(|&x| x == SENTINEL),
            "back {name}: dqkv written"
        );
        let pl = pm_len(&s, 3 * s.c);
        assert!(
            cp.mem
                .read_f32s(PM, pl)
                .unwrap()
                .iter()
                .all(|&x| x == SENTINEL),
            "back {name}: pm written"
        );
    }
}

/// (e) the driver side: `cbuf_pm` = today's cbuf + pm / pm_rows where the programs read them; `fits_pm` refuses what
/// the model refuses (and what today's `fits` refuses).
#[test]
fn t405e_driver_side() {
    let s = shape(2, 128, 2);
    let rows = (s.batch * s.t) as u32;
    let a = fargs(&s);
    let cb = ftc::cbuf_pm(&a, PM).unwrap();
    let old = ftc::cbuf(&a).unwrap();
    assert_eq!(&cb[..0x730], &old[..0x730]);
    assert_eq!(u64::from_le_bytes(cb[0x730..0x738].try_into().unwrap()), PM);
    assert_eq!(
        u32::from_le_bytes(cb[0x738..0x73c].try_into().unwrap()),
        rows
    );
    assert!(cb[0x73c..].iter().all(|&b| b == 0));
    assert_eq!(ftc::pm_floats(&a), pm_len(&s, s.c) as u64);
    for pm in [
        0,
        PM + 8,
        OUT,
        OUT + 4 * (rows as u64 * 128) - 16,
        QKV + 0x10,
        P + 0x20,
    ] {
        assert!(!ftc::fits_pm(&a, pm), "fwd pm {pm:#x}");
        assert!(ftc::cbuf_pm(&a, pm).is_none());
    }
    // just before att: the area ends where att begins — accepted
    let len = 4 * ftc::pm_floats(&a);
    assert!(ftc::fits_pm(&a, OUT - len));
    assert!(!ftc::fits_pm(&a, OUT - len + 16));
    let mut odd = a;
    odd.t = 96;
    assert!(!ftc::fits_pm(&odd, PM));

    let a = bargs(&s);
    let cb = bv4::cbuf_pm(&a, PM).unwrap();
    let old = bv4::cbuf(&a).unwrap();
    assert_eq!(&cb[..0x740], &old[..0x740]);
    assert_eq!(u64::from_le_bytes(cb[0x740..0x748].try_into().unwrap()), PM);
    assert_eq!(
        u32::from_le_bytes(cb[0x748..0x74c].try_into().unwrap()),
        rows
    );
    assert!(cb[0x74c..].iter().all(|&b| b == 0));
    assert_eq!(bv4::pm_floats(&a), pm_len(&s, 3 * s.c) as u64);
    for pm in [0, PM + 4, OUT + 0x10, DOUT, DS + 0x100, P] {
        assert!(!bv4::fits_pm(&a, pm), "back pm {pm:#x}");
        assert!(bv4::cbuf_pm(&a, pm).is_none());
    }
    let mut m0 = a;
    m0.mode = Mode::Rows;
    assert!(!bv4::fits_pm(&m0, PM));
    let mut d32 = a;
    d32.heads = 4;
    assert!(
        bv4::fits(&d32) && !bv4::fits_pm(&d32, PM),
        "d 32: tc16_v4 yes, _pm no"
    );
    let mut t96 = a;
    t96.t = 96;
    assert!(!bv4::fits_pm(&t96, PM));
}
