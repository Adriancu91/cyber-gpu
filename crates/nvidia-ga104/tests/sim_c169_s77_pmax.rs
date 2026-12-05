//! T401a–e — C-169 §77 (`docs/C-169_PAS_8BITI_PLAN.md`, predictions P1–P6 written before the code, commit `307393d`):
//! the partial maxima of `q8_wmax` made by the products that write the matrices (`mm_s8_v9n_nt_rs_gelu_pm` = proj
//! dX + GELU' → dY of the fc pair, `mm_s8_v9n_nt_rs_geluf_pm` = fc + GELU forward → X of the proj pair) and
//! `q8_wscale_g`, which reads them. P2, SIMULARE (through our QMDs + pushbuffer in the command processor model where a
//! launch is involved):
//! (a) the ending of `mm_s8_v9_tile.glsl -DPMAX` modelled lane by lane (the same indices, the same `max` order, the
//!     shuffles and the shared hand-over): every partial written exactly once, = `q8_pm_partials` bit for bit, and the
//!     max of each two 64-column row partials = `q8_wmax`'s 128-column one, the column partials = `q8_wmax`'s;
//! (b) the `_pm` producers write the same C (and act) as today's programs, bit for bit, plus those partials;
//! (c) `q8_wmax` (moved entries skipped) + `q8_wscale_g` + `q8_wq` on the `_pm` partials = `q8_wmax` + `q8_wscale` +
//!     `q8_wq` today: the same scales and int8 copies, for both pair forms (dY moved / X moved);
//! (d) the refusals: `pm` at 0, misaligned or overlapping; a moved table given to today's `q8_wscale`; nothing written;
//! (e) the driver side: `fits_tail_pm` / `cbuf_tail_pm` and `WTable::encode_pm` refuse what the model refuses.
//! Edges in the values: ±0, subnormals (flushed by the maxima), NaN rows, a null column, huge values.
//! Nothing here runs on the RTX 3070 Ti.

// The lane model in (a) keeps the GLSL's index loops on purpose (the same i, j, e, lane as the program).
#![allow(clippy::needless_range_loop, clippy::manual_memcpy)]

use gpu_sim::cmdproc::{
    CommandProcessor, MM_S8_V9N_TAIL_NEEDS, Needs, Q8_WMAX_NEEDS, Q8_WQ_NEEDS,
    mm_s8_v9n_nt_rs_gelu_on_cpu, mm_s8_v9n_nt_rs_gelu_pm_on_cpu, mm_s8_v9n_nt_rs_geluf_on_cpu,
    mm_s8_v9n_nt_rs_geluf_pm_on_cpu, q8_pm_partials, q8_wmax_on_cpu, q8_wq_on_cpu,
    q8_wscale_g_on_cpu, q8_wscale_on_cpu,
};
use nvidia_ga104::mm_s8_v9::{self as s9, RsArgs};
use nvidia_ga104::mm_tc as tc;
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::q8_step::{PM_BIT, WArgs, WEntry, WMAX, WQ, WSCALE, WSCALE_G, WTable};
use nvidia_ga104::qmd::{ComputeQmd, SM_CONFIG_STEP_100K, SharedMemory};
use nvidia_rm570::regs::clc7c0 as c;

const P_GELU: u64 = 0x10_0000;
const P_GELUF: u64 = 0x11_0000;
const P_GELU_PM: u64 = 0x12_0000;
const P_GELUF_PM: u64 = 0x13_0000;
const P_WMAX: u64 = 0x14_0000;
const P_WSCALE: u64 = 0x15_0000;
const P_WSCALE_G: u64 = 0x16_0000;
const P_WQ: u64 = 0x17_0000;
const CBUF: u64 = 0x20_0000;
const SEM: u64 = 0x30_0000;
const QMD: u64 = 0x31_0000;
const PUSH: u64 = 0x32_0000;
const TAB: u64 = 0x34_0000;
const QA: u64 = 0x100_0000;
const QB: u64 = 0x140_0000;
const SA: u64 = 0x180_0000;
const SB: u64 = 0x190_0000;
const U: u64 = 0x200_0000; // u (GELU back) or act (GELU forward)
const C1: u64 = 0x300_0000;
const C2: u64 = 0x400_0000;
const ACT2: u64 = 0x500_0000;
const PART: u64 = 0x800_0000; // q8_wmax's partials; the producer's at PART + PM_OFF
const PM_OFF: u64 = 0x80_0000; // bytes
const OUT: u64 = 0x1000_0000;
const MB: u64 = 1 << 20;
const FILL: u8 = 0xa5;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn unit(&mut self) -> f32 {
        (self.next() as f32) / ((1u64 << 30) as f32) - 1.0
    }
    fn i8(&mut self) -> u8 {
        (self.next() % 255) as u8 ^ 0x80
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn board() -> CommandProcessor {
    let mut cp = CommandProcessor::new();
    let t = MM_S8_V9N_TAIL_NEEDS;
    cp.register_program_with_needs(s9::V9N_NT_RS_GELU.code, mm_s8_v9n_nt_rs_gelu_on_cpu, t);
    cp.register_program_with_needs(s9::V9N_NT_RS_GELUF.code, mm_s8_v9n_nt_rs_geluf_on_cpu, t);
    cp.register_program_with_needs(
        s9::V9N_NT_RS_GELU_PM.code,
        mm_s8_v9n_nt_rs_gelu_pm_on_cpu,
        t,
    );
    cp.register_program_with_needs(
        s9::V9N_NT_RS_GELUF_PM.code,
        mm_s8_v9n_nt_rs_geluf_pm_on_cpu,
        t,
    );
    cp.register_program_with_needs(WMAX.code, q8_wmax_on_cpu, Q8_WMAX_NEEDS);
    cp.register_program_with_needs(WSCALE.code, q8_wscale_on_cpu, Needs::default());
    cp.register_program_with_needs(WSCALE_G.code, q8_wscale_g_on_cpu, Needs::default());
    cp.register_program_with_needs(WQ.code, q8_wq_on_cpu, Q8_WQ_NEEDS);
    for (va, code) in [
        (P_GELU, s9::V9N_NT_RS_GELU.code),
        (P_GELUF, s9::V9N_NT_RS_GELUF.code),
        (P_GELU_PM, s9::V9N_NT_RS_GELU_PM.code),
        (P_GELUF_PM, s9::V9N_NT_RS_GELUF_PM.code),
        (P_WMAX, WMAX.code),
        (P_WSCALE, WSCALE.code),
        (P_WSCALE_G, WSCALE_G.code),
        (P_WQ, WQ.code),
    ] {
        cp.mem.write(va, code);
    }
    cp.mem.write_u32(SEM, 0);
    cp
}

/// One launch through a QMD and a pushbuffer; true when the semaphore was released (nothing refused).
fn submit(
    cp: &mut CommandProcessor,
    va: u64,
    regs: u32,
    shared: &SharedMemory,
    cb: &[u8],
    grid: [u32; 3],
    block: [u32; 3],
) -> bool {
    let n = cp.mem.read_u32(SEM).unwrap() + 1;
    cp.mem.write(CBUF, cb);
    let q = ComputeQmd {
        program_va: va,
        registers: regs,
        cbuf0_va: CBUF,
        cbuf0_size: cb.len() as u32,
        grid,
        block,
        release: Some((SEM, n)),
    };
    cp.mem.write(
        QMD,
        &q.to_bytes_with_sm_config_ga10x(shared, SM_CONFIG_STEP_100K)
            .unwrap(),
    );
    let mut w = [0u32; 16];
    let mut pb = PushBuf::new(&mut w);
    pb.inc(1, c::NVC7C0_SET_OBJECT, &[c::AMPERE_COMPUTE_B])
        .unwrap();
    pb.inc(1, c::NVC7C0_SEND_PCAS_A, &[(QMD >> 8) as u32])
        .unwrap();
    let action = c::NVC7C0_SEND_SIGNALING_PCAS2_B_PCAS_ACTION_INVALIDATE_COPY_SCHEDULE;
    pb.inc(1, c::NVC7C0_SEND_SIGNALING_PCAS2_B, &[action])
        .unwrap();
    let len = pb.len();
    let raw: Vec<u8> = w[..len].iter().flat_map(|x| x.to_le_bytes()).collect();
    cp.mem.write(PUSH, &raw);
    let e = push::gpfifo_entry(PUSH, len as u32, false).unwrap();
    let ok = cp.run_gpfifo(&[(e.entry0, e.entry1)]).is_ok() && cp.mem.read_u32(SEM).unwrap() == n;
    if !ok {
        // keep the semaphore count in step with the launches
        cp.mem.write_u32(SEM, n);
    }
    ok
}

fn get(cp: &CommandProcessor, va: u64, n: usize) -> Vec<f32> {
    let mut raw = vec![0u8; 4 * n];
    cp.mem.read(va, &mut raw).unwrap();
    raw.chunks(4)
        .map(|w| f32::from_le_bytes(w.try_into().unwrap()))
        .collect()
}

fn get_bytes(cp: &CommandProcessor, va: u64, n: usize) -> Vec<u8> {
    let mut raw = vec![0u8; n];
    cp.mem.read(va, &mut raw).unwrap();
    raw
}

/// The inputs of one product [m, n] = QA [m, k] · QB [n, k]ᵀ with the edges: a NaN row scale (a NaN row of C), a
/// null QB row (a ±0 column: its scale is negative), tiny column scales (subnormal C), one huge row scale.
fn inputs(cp: &mut CommandProcessor, m: usize, n: usize, k: usize, seed: u64) {
    let mut r = Rng(seed);
    let qa: Vec<u8> = (0..m * k).map(|_| r.i8()).collect();
    let mut qb: Vec<u8> = (0..n * k).map(|_| r.i8()).collect();
    qb[3 * k..4 * k].fill(0);
    let mut sa: Vec<f32> = (0..m).map(|_| (r.unit().abs() + 0.01) * 1e-3).collect();
    sa[7] = f32::NAN;
    sa[m - 2] = 1.0e20;
    let mut sb: Vec<f32> = (0..n).map(|_| (r.unit().abs() + 0.01) * 1e-3).collect();
    sb[3] = -1e-3;
    sb[5] = 1e-38;
    sb[n - 1] = 3e-39;
    let u: Vec<f32> = (0..m * n)
        .map(|i| r.unit() * if i % 89 == 0 { 7.0 } else { 2.0 })
        .collect();
    cp.mem.write(QA, &qa);
    cp.mem.write(QB, &qb);
    cp.mem.write_f32s(SA, &sa);
    cp.mem.write_f32s(SB, &sb);
    cp.mem.write_f32s(U, &u);
}

fn tail_args(tail: s9::Tail, m: u32, n: u32, k: u32, out: u64, mat: u64) -> s9::TailArgs {
    s9::TailArgs {
        rs: RsArgs {
            mm: tc::Args {
                a: QA,
                b: QB,
                c: out,
                bias: 0,
                m,
                n,
                k,
                flags: tc::TB,
            },
            sa: SA,
            sb: SB,
        },
        tail,
        mat,
    }
}

/// One producer launch: today's program (`pm` = None) or its `_pm` twin with the partials at `pm`.
fn produce(cp: &mut CommandProcessor, a: &s9::TailArgs, pm: Option<u64>) -> bool {
    let (p, va) = match (a.tail, pm) {
        (s9::Tail::GeluBack, None) => (s9::V9N_NT_RS_GELU, P_GELU),
        (s9::Tail::GeluFwd, None) => (s9::V9N_NT_RS_GELUF, P_GELUF),
        (s9::Tail::GeluBack, Some(_)) => (s9::V9N_NT_RS_GELU_PM, P_GELU_PM),
        (s9::Tail::GeluFwd, Some(_)) => (s9::V9N_NT_RS_GELUF_PM, P_GELUF_PM),
        _ => unreachable!(),
    };
    let cb = match pm {
        None => s9::cbuf_tail(a).unwrap(),
        Some(pm) => s9::cbuf_tail_pm(a, pm).unwrap(),
    };
    submit(
        cp,
        va,
        p.registers,
        &p.shared(),
        &cb,
        p.grid(&a.rs.mm),
        p.block(),
    )
}

// ---- (a) the GLSL ending, lane by lane -------------------------------------------------------------------------------

/// `|v|` flushed below the smallest normal (`FMNMX.FTZ`'s view of its inputs, as `q8_wmax`).
fn af(v: f32) -> f32 {
    let a = v.abs();
    if a.is_finite() && a != 0.0 && a < f32::MIN_POSITIVE {
        0.0
    } else {
        a
    }
}

/// `mm_s8_v9_tile.glsl -DPMAX`'s ending for C [m, n] (V9N: 128 × 64 blocks, 4 warps 2 × 2): the partials it writes and
/// how many times each one is written.
fn glsl_ending(v: &[f32], m: usize, n: usize) -> (Vec<f32>, Vec<u32>) {
    let mt = n / 64;
    let total = m * mt + m / 64 * n;
    let mut out = vec![f32::from_bits(0x7fc0_dead); total];
    let mut writes = vec![0u32; total];
    let mx = |a: f32, b: f32| a.max(b);
    for by in 0..m / 128 {
        for bx in 0..n / 64 {
            let (row0, col0) = (128 * by, 64 * bx);
            // [warp][lane]
            let mut pr = [[[0f32; 4]; 32]; 4];
            let mut pc = [[[[0f32; 4]; 4]; 32]; 4];
            for w in 0..4 {
                let (wr, wc) = ((w / 2) * 64, (w % 2) * 32);
                for l in 0..32 {
                    for i in 0..4 {
                        for j in 0..4 {
                            let gr = row0 + wr + 16 * i + l / 2;
                            let gc = col0 + wc + 8 * j + 4 * (l % 2);
                            let av: Vec<f32> = (0..4).map(|e| af(v[gr * n + gc + e])).collect();
                            for e in 0..4 {
                                pc[w][l][j][e] = mx(pc[w][l][j][e], av[e]);
                            }
                            pr[w][l][i] = mx(pr[w][l][i], mx(mx(av[0], av[1]), mx(av[2], av[3])));
                        }
                    }
                }
                // rows: lane ^ 1 (all lanes at once)
                let old = pr[w];
                for l in 0..32 {
                    for i in 0..4 {
                        pr[w][l][i] = mx(old[l][i], old[l ^ 1][i]);
                    }
                }
                for x in [2, 4, 8, 16] {
                    let old = pc[w];
                    for l in 0..32 {
                        for j in 0..4 {
                            for e in 0..4 {
                                pc[w][l][j][e] = mx(old[l][j][e], old[l ^ x][j][e]);
                            }
                        }
                    }
                }
                for l in 0..8 {
                    let cv = pc[w][l][l / 2];
                    let at = m * mt + ((row0 + wr) / 64) * n + col0 + wc + 4 * l;
                    for e in 0..4 {
                        out[at + e] = cv[e];
                        writes[at + e] += 1;
                    }
                }
            }
            // the shared hand-over: sh[(wr / 64) * 16 + l / 2] from the right warps, read by the left ones
            let mut sh = [[f32::NAN; 4]; 32];
            for w in [1, 3] {
                let wr = (w / 2) * 64;
                for l in (0..32).step_by(2) {
                    sh[(wr / 64) * 16 + l / 2] = pr[w][l];
                }
            }
            for w in [0, 2] {
                let wr = (w / 2) * 64;
                for l in (0..32).step_by(2) {
                    let o4 = sh[(wr / 64) * 16 + l / 2];
                    for i in 0..4 {
                        let r = row0 + wr + 16 * i + l / 2;
                        let at = r * mt + col0 / 64;
                        out[at] = mx(pr[w][l][i], o4[i]);
                        writes[at] += 1;
                    }
                }
            }
        }
    }
    (out, writes)
}

/// `q8_wmax`'s partials of V [m, n] (as `q8_wmax_on_cpu` writes them for an entry n = m, k = n).
fn wmax_partials(v: &[f32], m: usize, n: usize) -> Vec<f32> {
    let kt = n / 128;
    let mut p = vec![0f32; m * kt + m / 64 * n];
    for r in 0..m {
        for j in 0..kt {
            p[r * kt + j] = (0..128).fold(0f32, |a, x| a.max(af(v[r * n + 128 * j + x])));
        }
    }
    for g in 0..m / 64 {
        for cc in 0..n {
            p[m * kt + g * n + cc] = (0..64).fold(0f32, |a, r| a.max(af(v[(64 * g + r) * n + cc])));
        }
    }
    p
}

/// The 64-column row partials merged two by two (= `q8_wmax`'s 128-column ones), the column partials as they are.
fn merged(pm: &[f32], m: usize, n: usize) -> Vec<f32> {
    let mt = n / 64;
    let mut p: Vec<f32> = (0..m)
        .flat_map(|r| (0..n / 128).map(move |j| (r, j)))
        .map(|(r, j)| pm[r * mt + 2 * j].max(pm[r * mt + 2 * j + 1]))
        .collect();
    p.extend_from_slice(&pm[m * mt..]);
    p
}

fn edge_matrix(m: usize, n: usize, seed: u64) -> Vec<f32> {
    let mut r = Rng(seed);
    let mut v: Vec<f32> = (0..m * n).map(|_| r.unit() * 0.5).collect();
    for row in 0..m {
        v[row * n] = if row % 2 == 0 { 0.0 } else { -0.0 };
        v[row * n + 1] = f32::from_bits(1 + row as u32);
        v[row * n + 2] = if row % 3 == 0 { 3.0e30 } else { -1.5 };
        v[row * n + n - 1] = -f32::from_bits(0x0070_0000 + row as u32);
        if row % 37 == 5 {
            v[row * n + 17] = f32::NAN;
        }
    }
    for cc in 0..n {
        v[9 * n + cc] = f32::NAN;
        v[(m - 1) * n + cc] = if cc % 2 == 0 { 0.0 } else { -f32::from_bits(5) };
    }
    for row in 0..m {
        v[row * n + 40] = if row % 2 == 0 { 0.0 } else { -0.0 };
    }
    v
}

#[test]
fn t401a_the_glsl_ending_lane_by_lane() {
    for &(m, n, seed) in &[
        (128, 64, 1u64),
        (256, 192, 2),
        (384, 256, 3),
        (128, 3072, 4),
    ] {
        let v = edge_matrix(m, n, seed);
        let (g, writes) = glsl_ending(&v, m, n);
        assert!(
            writes.iter().all(|w| *w == 1),
            "{m}x{n}: every partial exactly once"
        );
        let sim = q8_pm_partials(&v, m, n);
        assert_eq!(bits(&g), bits(&sim), "{m}x{n}: GLSL model = q8_pm_partials");
        assert!(
            g.iter().all(|x| !x.is_nan() && x.to_bits() >> 31 == 0),
            "≥ +0, never NaN"
        );
        if n.is_multiple_of(128) {
            assert_eq!(
                bits(&merged(&g, m, n)),
                bits(&wmax_partials(&v, m, n)),
                "{m}x{n}: = q8_wmax's partials"
            );
        }
        // the null column 40 and the ±0 / subnormal-only last row give +0 partials
        let mt = n / 64;
        assert_eq!(g[(m - 1) * mt].to_bits(), 0);
        assert_eq!(g[m * mt + 40].to_bits(), 0);
    }
    println!(
        "kt c401a: capatul GLSL modelat fir cu fir = q8_pm_partials = q8_wmax (dupa unirea perechilor), 4 forme"
    );
}

// ---- (b) the producers ------------------------------------------------------------------------------------------------

fn producers_same(tail: s9::Tail, m: u32, n: u32, k: u32, seed: u64) {
    let (mu, nu) = (m as usize, n as usize);
    let mut cp = board();
    inputs(&mut cp, mu, nu, k as usize, seed);
    let mat_old = if tail == s9::Tail::GeluBack { U } else { ACT2 };
    let mat_new = if tail == s9::Tail::GeluBack {
        U
    } else {
        ACT2 + 64 * MB
    };
    let pm = PART + PM_OFF;
    let pm_len = s9::pm_floats(m, n) as usize;
    cp.mem.write(pm, &vec![FILL; 4 * pm_len + 64]);
    assert!(produce(
        &mut cp,
        &tail_args(tail, m, n, k, C1, mat_old),
        None
    ));
    assert!(produce(
        &mut cp,
        &tail_args(tail, m, n, k, C2, mat_new),
        Some(pm)
    ));
    let (c1, c2) = (get(&cp, C1, mu * nu), get(&cp, C2, mu * nu));
    assert_eq!(bits(&c1), bits(&c2), "{tail:?}: the same C");
    let v = if tail == s9::Tail::GeluFwd {
        let (a1, a2) = (get(&cp, mat_old, mu * nu), get(&cp, mat_new, mu * nu));
        assert_eq!(bits(&a1), bits(&a2), "the same act");
        a2
    } else {
        c2
    };
    assert!(v.iter().any(|x| x.is_nan()), "a NaN row in the values");
    let p = get(&cp, pm, pm_len);
    assert_eq!(
        bits(&p),
        bits(&glsl_ending(&v, mu, nu).0),
        "{tail:?}: partials = the GLSL ending"
    );
    if n.is_multiple_of(128) {
        assert_eq!(bits(&merged(&p, mu, nu)), bits(&wmax_partials(&v, mu, nu)));
    }
    // nothing past the partials
    assert_eq!(get_bytes(&cp, pm + 4 * pm_len as u64, 64), vec![FILL; 64]);
}

#[test]
fn t401b_the_producers_write_the_same_c_and_the_partials() {
    for (tail, seed) in [(s9::Tail::GeluBack, 11u64), (s9::Tail::GeluFwd, 12)] {
        producers_same(tail, 256, 256, 128, seed);
        producers_same(tail, 128, 192, 64, seed + 100);
        producers_same(tail, 384, 768, 192, seed + 200);
    }
    println!(
        "kt c401b: producatorii _pm = cei de azi bit cu bit (C, act) + partialele capatului GLSL (SIMULARE)"
    );
}

// ---- (c) the scales and the int8 copies -------------------------------------------------------------------------------

/// A pair table: entry 0 = dY [t, n] (rows → qa/sa, cols → qc/sc), entry 1 = X [t, k] (rows → dump, cols → qb/sb).
fn pair_table(t: u32, n: u32, k: u32, dy: u64, x: u64) -> WTable {
    let o = |i: u64| OUT + 16 * MB * i;
    WTable {
        entries: vec![
            WEntry {
                w: dy,
                q_rows: o(0),
                s_rows: o(0) + 8 * MB,
                q_cols: o(1),
                s_cols: o(1) + 8 * MB,
                n: t,
                k: n,
            },
            WEntry {
                w: x,
                q_rows: o(2),
                s_rows: o(2) + 8 * MB,
                q_cols: o(3),
                s_cols: o(3) + 8 * MB,
                n: t,
                k,
            },
        ],
    }
}

fn outputs(cp: &CommandProcessor, tab: &WTable) -> Vec<u8> {
    let mut v = Vec::new();
    for e in &tab.entries {
        let (r, cc) = (e.n as usize, e.k as usize);
        v.extend(get_bytes(cp, e.q_rows, r * cc));
        v.extend(get_bytes(cp, e.s_rows, 4 * r));
        v.extend(get_bytes(cp, e.q_cols, r * cc));
        v.extend(get_bytes(cp, e.s_cols, 4 * cc));
    }
    v
}

fn w_launch(cp: &mut CommandProcessor, prog: usize, g: bool, blocks: u32, count: u32) -> bool {
    let (p, va) = match (prog, g) {
        (0, _) => (WMAX, P_WMAX),
        (1, false) => (WSCALE, P_WSCALE),
        (1, true) => (WSCALE_G, P_WSCALE_G),
        _ => (WQ, P_WQ),
    };
    let a = WArgs {
        tab: TAB,
        part: PART,
        count,
        blocks,
    };
    submit(
        cp,
        va,
        p.registers,
        &p.shared,
        &a.cbuf().unwrap(),
        a.grid(),
        [256, 1, 1],
    )
}

/// Both pair forms: the fc pair (dY made by proj dX + GELU', entry 0 moved) and the proj pair (X made by fc + GELU
/// forward, entry 1 moved). Today: q8_wmax + q8_wscale + q8_wq on both entries. With §77: the producer's partials,
/// q8_wmax on the other entry only, q8_wscale_g, q8_wq.
fn pair_same(moved: usize, t: u32, n: u32, k: u32, seed: u64) {
    let tail = if moved == 0 {
        s9::Tail::GeluBack
    } else {
        s9::Tail::GeluFwd
    };
    // the moved matrix [t, cols] is made by a producer; the other one is plain data
    let cols = if moved == 0 { n } else { k };
    let other_cols = if moved == 0 { k } else { n };
    let mut cp = board();
    inputs(&mut cp, t as usize, cols as usize, 128, seed);
    let pm = PART + PM_OFF;
    let made = if tail == s9::Tail::GeluBack { C2 } else { ACT2 };
    let mat = if tail == s9::Tail::GeluBack { U } else { ACT2 };
    assert!(produce(
        &mut cp,
        &tail_args(tail, t, cols, 128, C2, mat),
        Some(pm)
    ));
    let other = C1;
    cp.mem.write_f32s(
        other,
        &edge_matrix(t as usize, other_cols as usize, seed + 7),
    );
    let (dy, x) = if moved == 0 {
        (made, other)
    } else {
        (other, made)
    };
    let tab = pair_table(t, n, k, dy, x);
    let fill = |cp: &mut CommandProcessor| {
        for i in 0..4 {
            cp.mem
                .write(OUT + 16 * MB * i, &vec![FILL; 12 * MB as usize]);
        }
    };
    // today
    fill(&mut cp);
    cp.mem.write(TAB, &tab.encode().unwrap());
    let b = tab.blocks().unwrap();
    assert!(w_launch(&mut cp, 0, false, b[0], 2));
    assert!(w_launch(&mut cp, 1, false, b[1], 2));
    assert!(w_launch(&mut cp, 2, false, b[2], 2));
    let today = outputs(&cp, &tab);
    // §77
    fill(&mut cp);
    let mut mv = [None, None];
    mv[moved] = Some((PM_OFF / 4) as u32);
    let bp = tab.blocks_pm(&mv).unwrap();
    assert_eq!(bp[1..], b[1..]);
    assert_eq!(
        bp[0],
        b[0] - tab.entries[moved].blocks()[0],
        "the moved entry has no q8_wmax block"
    );
    let enc = tab.encode_pm(&mv).unwrap();
    assert_eq!(
        u32::from_le_bytes(enc[64 * moved + 60..64 * moved + 64].try_into().unwrap()),
        (PM_OFF / 4) as u32 | PM_BIT
    );
    cp.mem.write(TAB, &enc);
    // today's q8_wscale refuses the moved table, writing nothing
    assert!(!w_launch(&mut cp, 1, false, bp[1], 2));
    assert!(get_bytes(&cp, OUT + 8 * MB, 64).iter().all(|b| *b == FILL));
    assert!(w_launch(&mut cp, 0, false, bp[0], 2));
    assert!(w_launch(&mut cp, 1, true, bp[1], 2));
    assert!(w_launch(&mut cp, 2, false, bp[2], 2));
    let new = outputs(&cp, &tab);
    assert!(
        today == new,
        "moved entry {moved}: the same scales and int8 copies"
    );
    // q8_wscale_g on today's table = q8_wscale (no moved entry: the same program arithmetic)
    fill(&mut cp);
    cp.mem.write(TAB, &tab.encode().unwrap());
    assert!(w_launch(&mut cp, 0, false, b[0], 2));
    assert!(w_launch(&mut cp, 1, true, b[1], 2));
    assert!(w_launch(&mut cp, 2, false, b[2], 2));
    assert!(today == outputs(&cp, &tab));
}

#[test]
fn t401c_scales_and_copies_from_the_producers_partials() {
    // the fc pair: dY [t, 3072-like], X [t, 768-like]; the proj pair: dY [t, 768-like], X [t, 3072-like]
    pair_same(0, 256, 384, 128, 21);
    pair_same(1, 256, 128, 384, 22);
    pair_same(0, 128, 256, 256, 23);
    pair_same(1, 384, 256, 128, 24);
    println!(
        "kt c401c: q8_wmax (fara intrarea mutata) + q8_wscale_g + q8_wq = azi bit cu bit, ambele perechi (SIMULARE)"
    );
}

// ---- (d) refusals -----------------------------------------------------------------------------------------------------

#[test]
fn t401d_refusals_write_nothing() {
    let (m, n, k) = (128u32, 128u32, 64u32);
    for tail in [s9::Tail::GeluBack, s9::Tail::GeluFwd] {
        let mat = if tail == s9::Tail::GeluBack { U } else { ACT2 };
        let a = tail_args(tail, m, n, k, C2, mat);
        let good = s9::cbuf_tail_pm(&a, PART + PM_OFF).unwrap();
        for bad_pm in [0u64, PART + PM_OFF + 4, C2 + 256, mat + 512, SA] {
            let mut cp = board();
            inputs(&mut cp, m as usize, n as usize, k as usize, 31);
            cp.mem.write(C2, &vec![FILL; 4 * (m * n) as usize]);
            let mut cb = good;
            cb[s9::PM_AT..s9::PM_AT + 8].copy_from_slice(&bad_pm.to_le_bytes());
            let p = tail.program_pm().unwrap();
            let va = if tail == s9::Tail::GeluBack {
                P_GELU_PM
            } else {
                P_GELUF_PM
            };
            assert!(
                !submit(
                    &mut cp,
                    va,
                    p.registers,
                    &p.shared(),
                    &cb,
                    p.grid(&a.rs.mm),
                    p.block()
                ),
                "{tail:?} pm {bad_pm:#x} refused"
            );
            assert!(
                get_bytes(&cp, C2, 4 * (m * n) as usize)
                    .iter()
                    .all(|b| *b == FILL)
            );
            // the driver refuses the same
            assert!(s9::cbuf_tail_pm(&a, bad_pm).is_none());
        }
    }
    println!(
        "kt c401d: pm la 0 / nealiniat / suprapus refuzat, nimic scris; tabelul mutat refuzat de q8_wscale de azi"
    );
}

// ---- (e) the driver side ----------------------------------------------------------------------------------------------

#[test]
fn t401e_driver_refusals() {
    let a = tail_args(s9::Tail::Res, 128, 128, 64, C2, ACT2);
    assert!(
        s9::cbuf_tail_pm(&a, PART).is_none(),
        "Res has no _pm program"
    );
    assert_eq!(s9::Tail::Res.program_pm(), None);
    let tab = pair_table(128, 256, 128, C1, C2);
    // wrong length, overlaps, past bit 31
    assert!(tab.blocks_pm(&[None]).is_none());
    assert!(
        tab.blocks_pm(&[Some(0), None]).is_none(),
        "over the other entry's partials"
    );
    let after = (tab.entries[1].part_floats()) as u32;
    assert!(tab.blocks_pm(&[Some(after), None]).is_some());
    assert!(
        tab.blocks_pm(&[Some(after), Some(after + 8)]).is_none(),
        "two moved areas overlap"
    );
    assert!(
        tab.blocks_pm(&[Some(PM_BIT - 64), None]).is_none(),
        "past bit 31"
    );
    assert!(
        tab.blocks_pm(&[Some(after), Some(1 << 24)]).is_none(),
        "no q8_wmax block left"
    );
    assert_eq!(
        tab.part_bytes_pm(&[Some(after), None]),
        4 * u64::from(after)
    );
    // the moved form of #513's two pairs: 1 179 648 B per producer launch at lot 6 (T400d)
    assert_eq!(4 * s9::pm_floats(3072, 3072), 1_179_648);
    println!(
        "kt c401e: refuzurile driverului = ale modelului; 1 179 648 B de partiale pe lansare la lot 6"
    );
}
