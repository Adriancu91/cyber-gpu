//! T373 (C-173 (2) step A1, `docs/C-173_ATENTIA_PROPRIE_PLAN.md`, session 353), SIMULARE: `attn_back_tile0_tc_v5` =
//! `attn_back_tile0_tc_v4` without the zeros of the tiles right of the diagonal tile (`-DV5`). Prediction A1-1 (written
//! before the code, `6ace9c3`): dS at `j ≤ i` = v4 bit for bit; right of the diagonal tile the buffer is left as it was
//! (a NaN put there before stays NaN); `tc16_v4` gives the same dQ / dK / dV bits.
//! Checked here: (1) the stores of both GLSL programs written out in Rust thread by thread — v5 writes exactly the
//! rows of its block at `j < min(T, 64·(bx + 1))`, each word by one thread, v4 the same plus the rest of the row;
//! (2) through our pushbuffer + QMD in the command-processor model, v5 = v4 bit for bit on every word v5 writes, the
//! words right of the diagonal tile keep a planted NaN, unaligned shapes are refused (no write); (3) the consumer
//! `attn_back_tile_tc16_v4` (mode 1) gives the same dQ / dK / dV bits from v5's dS as from v4's, and a NaN planted at
//! a word it does read (j ≤ i) is caught. Nothing here runs on the RTX 3070 Ti.

use std::collections::HashMap;

use gpu_sim::cmdproc::{
    ATTN_BACK_TILE_TC16_V4_NEEDS, ATTN_BACK_TILE0_TC_V4_NEEDS, ATTN_BACK_TILE0_TC_V5_NEEDS,
    CommandProcessor, Needs, ProgramFn, attn_back_tile_tc16_v4_on_cpu,
    attn_back_tile0_tc_v4_on_cpu, attn_back_tile0_tc_v5_on_cpu,
};
use nvidia_ga104::attn_back::{Args, Mode};
use nvidia_ga104::attn_back_tile_tc16_v4::{self as c16, ATTN_BACK_TILE_TC16_V4};
use nvidia_ga104::attn_back_tile0_tc_v4::{self as v4, ATTN_BACK_TILE0_TC_V4};
use nvidia_ga104::attn_back_tile0_tc_v5::{self as v5, ATTN_BACK_TILE0_TC_V5};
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

/// The column bound of row i for v5: the end of the diagonal tile (or T).
fn lim(i: usize, t: usize) -> usize {
    (64 * (i / 64 + 1)).min(t)
}

// ---- (1) the stores of the GLSL, thread by thread ----

/// Every 128-bit store of one block (b, h, bx) of `attn_back_tile0_tc_v4.comp`, as the source writes them (pass 1's
/// dP store for jt ≤ bx, pass 2 left of the diagonal, the diagonal tile, and — without V5 — the zero loop):
/// (row i, first column j, thread).
fn stores(t: usize, bx: usize, with_zero_loop: bool) -> Vec<(usize, usize, usize)> {
    let ntiles = t.div_ceil(64);
    let i0 = bx * 64;
    let mut out = Vec::new();
    for lid in 0..256usize {
        let tx = lid & 15;
        let ty = lid >> 4;
        let x4 = tx * 4;
        for jt in 0..=bx {
            for s in 0..4 {
                let i = i0 + ty + 16 * s;
                let j = jt * 64 + x4;
                if i < t && j < t {
                    out.push((i, j, lid));
                }
            }
        }
        for jt in 0..bx {
            for a in 0..4 {
                let i = i0 + ty + 16 * a;
                if i < t {
                    out.push((i, jt * 64 + x4, lid));
                }
            }
        }
        let j = bx * 64 + x4;
        for a in 0..4 {
            let i = i0 + ty + 16 * a;
            if i < t && j < t {
                out.push((i, j, lid));
            }
        }
        if with_zero_loop {
            for jt in bx + 1..ntiles {
                let j = jt * 64 + x4;
                for a in 0..4 {
                    let i = i0 + ty + 16 * a;
                    if i < t && j < t {
                        out.push((i, j, lid));
                    }
                }
            }
        }
    }
    out
}

/// The words one block writes, each with the single thread that writes it (`None` if two threads write one word).
fn written(t: usize, bx: usize, with_zero_loop: bool) -> Option<HashMap<(usize, usize), usize>> {
    let mut m: HashMap<(usize, usize), usize> = HashMap::new();
    for (i, j, lid) in stores(t, bx, with_zero_loop) {
        assert!(j + 3 < t, "a vector past the row");
        assert_eq!(j % 4, 0);
        for k in 0..4 {
            if m.get(&(i, j + k)).is_some_and(|&o| o != lid) {
                return None;
            }
            m.insert((i, j + k), lid);
        }
    }
    Some(m)
}

/// A1-1 (addresses): v5 writes exactly rows 64·bx .. of its block at j < min(T, 64·(bx + 1)); v4 the whole row j < T;
/// every word by one thread. The planted mistake (v5 still with the zero loop) fails the v5 rule.
#[test]
fn t373_a_v5_stores_end_at_the_diagonal_tile() {
    let mut v4_words = 0usize;
    let mut v5_words = 0usize;
    for s in SHAPES {
        let t = s.t;
        for bx in 0..t.div_ceil(64) {
            let w5 = written(t, bx, false).expect("two threads on one word (v5)");
            let w4 = written(t, bx, true).expect("two threads on one word (v4)");
            let rows = bx * 64..(bx * 64 + 64).min(t);
            let want5: usize = rows.clone().map(|i| lim(i, t)).sum();
            let want4: usize = rows.clone().map(|_| t).sum();
            assert_eq!(w5.len(), want5, "{s:?} bx {bx}");
            assert_eq!(w4.len(), want4, "{s:?} bx {bx}");
            for &(i, j) in w5.keys() {
                assert!(rows.contains(&i) && j < lim(i, t), "{s:?} ({i}, {j})");
                assert_eq!(w4.get(&(i, j)), w5.get(&(i, j)), "same thread as v4");
            }
            v4_words += w4.len() * s.b * s.h;
            v5_words += w5.len() * s.b * s.h;
        }
    }
    // planted: the zero loop kept -> more words than the v5 rule allows
    let s = SHAPES[5];
    let planted = written(s.t, 0, true).unwrap();
    assert!(planted.keys().any(|&(i, j)| j >= lim(i, s.t)));
    println!(
        "kt c173 A1-1 SIMULARE: firele v5 scriu {v5_words} cuvinte, v4 {v4_words} (6 forme, fiecare cuvant un singur fir)"
    );
}

// ---- (2), (3) through the command-processor model ----

const CBUF: u64 = 0x20_0000;
const SEM: u64 = 0x30_0000;
const QMD: u64 = 0x70_0000;
const PUSH: u64 = 0x71_0000;
const P_V4: u64 = 0x80_0000;
const P_V5: u64 = 0x90_0000;
const P_C16: u64 = 0xa0_0000;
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
    for p in [&V4, &V5, &C16] {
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

/// A1-1 (values): through the command processor v5 = v4 bit for bit on every word at j < min(T, 64·(i/64 + 1)); right
/// of the diagonal tile v4 wrote +0.0 and v5 left the planted NaN (its exact bits); nothing after dS.
#[test]
fn t373_b_v5_same_bits_up_to_the_diagonal_tile_rest_untouched() {
    let (mut same, mut kept) = (0usize, 0usize);
    for (n, s) in SHAPES.iter().enumerate() {
        let x = inputs(s, 300 + n as u64);
        assert!(v5::fits(&args(s, Mode::Rows, 0)), "{s:?}");
        let mut c4 = board(s, &x, 0);
        ds_launch(&mut c4, &V4, s, 0).unwrap();
        let mut c5 = board(s, &x, 0);
        ds_launch(&mut c5, &V5, s, 0).unwrap();
        let d4 = bits(&c4, DS, s.np() + 16);
        let d5 = bits(&c5, DS, s.np() + 16);
        assert!(d4[s.np()..].iter().all(|&w| w == PLANTED), "v4 past dS");
        assert!(d5[s.np()..].iter().all(|&w| w == PLANTED), "v5 past dS");
        for bh in 0..s.b * s.h {
            for i in 0..s.t {
                for j in 0..s.t {
                    let k = (bh * s.t + i) * s.t + j;
                    if j < lim(i, s.t) {
                        assert_eq!(d5[k], d4[k], "{s:?} ({bh}, {i}, {j})");
                        assert_ne!(d4[k], PLANTED, "{s:?}: v4 did not write ({i}, {j})");
                        same += 1;
                    } else {
                        assert_eq!(d4[k], 0, "{s:?}: v4 writes +0.0 there");
                        assert_eq!(d5[k], PLANTED, "{s:?}: v5 touched ({i}, {j})");
                        kept += 1;
                    }
                }
            }
        }
    }
    assert!(kept > 0);
    println!(
        "kt c173 A1-1 SIMULARE: {same} cuvinte dS = v4 bit cu bit, {kept} cuvinte la dreapta placii diagonale neatinse (NaN-ul pus ramane)"
    );
}

/// A1-1 (the consumer): `attn_back_tile_tc16_v4` (mode 1) from v5's dS (NaN right of the diagonal tile) gives the
/// same dQ / dK / dV bits as from v4's dS (zeros there). Planted: a NaN at one word the consumer does read (j ≤ i) is
/// caught (the model refuses it: on the board it would become NaN) — the comparison can fail.
#[test]
fn t373_c_tc16_v4_same_dqkv_from_v5() {
    for (n, s) in SHAPES.iter().enumerate() {
        let x = inputs(s, 500 + n as u64);
        let ac = args(s, Mode::Columns, 0);
        assert!(c16::fits(&ac), "{s:?}");
        let cb = c16::cbuf(&ac).unwrap();
        let run = |p: &Prog, plant: bool| {
            let mut cp = board(s, &x, 0);
            ds_launch(&mut cp, p, s, 0).unwrap();
            if plant {
                // row T - 1, column 0: read by dQ's pass of the last block
                let k = (s.t - 1) * s.t;
                cp.mem.write_u32(DS + 4 * k as u64, PLANTED);
            }
            launch(&mut cp, &C16, &cb, c16::grid(&ac), c16::BLOCK)
                .map(|()| bits(&cp, DQKV, s.nq() + 16))
        };
        let g4 = run(&V4, false).unwrap();
        let g5 = run(&V5, false).expect("the consumer read a word right of the diagonal tile");
        assert!(g4[s.nq()..].iter().all(|&w| w == SENTINEL.to_bits()));
        assert!(
            g4[..s.nq()].iter().all(|&w| w != SENTINEL.to_bits()),
            "{s:?}: dqkv not written"
        );
        assert!(
            g4[..s.nq()].iter().all(|&w| f32::from_bits(w).is_finite()),
            "{s:?}"
        );
        assert_eq!(g4, g5, "{s:?}");
        // the model refuses a non-finite value the program reads (it would be NaN on the board): either way caught
        match run(&V5, true) {
            Err(_) => {}
            Ok(gp) => assert_ne!(gp, g5, "{s:?}: a NaN the consumer reads went unnoticed"),
        }
    }
    println!(
        "kt c173 A1-1 SIMULARE: tc16_v4 da aceiasi biti dQ/dK/dV din dS-ul lui v5 (6 forme); NaN pus la j <= i prins"
    );
}

/// Unaligned shapes: refused by `fits` / `cbuf` and by v5's model, which writes nothing (the planted NaN everywhere).
#[test]
fn t373_d_unaligned_refused_no_write() {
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
        assert!(!v5::fits(&a), "{s:?} +{shift}");
        assert!(v5::cbuf(&a).is_none());
        let x = inputs(&s, 9);
        let mut cp = board(&s, &x, shift);
        assert!(
            ds_launch(&mut cp, &V5, &s, shift).is_err(),
            "{s:?}: the model guessed"
        );
        assert!(
            bits(&cp, DS + shift, s.np() + 16)
                .iter()
                .all(|&w| w == PLANTED)
        );
    }
}

/// The OS's attention probe: v5 fits exactly the sets v4 fits.
#[test]
fn t373_e_probe_sets_as_v4() {
    use nvidia_ga104::attn_tile_probe::SETS;
    for s in SETS {
        let a = s.back_args(0x10_0000, Mode::Rows);
        assert_eq!(v5::fits(&a), v4::fits(&a), "{}", s.name);
    }
}
