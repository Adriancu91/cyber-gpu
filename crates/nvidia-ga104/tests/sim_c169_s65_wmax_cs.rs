//! T385b–d — C-169 §65 (`docs/C-169_PAS_8BITI_PLAN.md`, predictions K1–K6 written before the code, commit `1350a84`):
//! the `-wqa` pairs' `q8_wmax` on H-row tiles with the bias column sum of dY folded in (`q8_wmax_cs`) and its
//! `q8_wscale` (`q8_wscale_h`). (b) K3 SIMULARE on the programs alone, through our QMDs + pushbuffer in the command
//! processor model: `q8_wmax_cs` + `q8_wscale_h` + `q8_wq` = `q8_wmax` + `q8_wscale` + `q8_wq` (scales and int8 copies bit
//! for bit) and `p0` = `colsum_part` (bias, chunk H) bit for bit; (c) the refusals; (d) the table and argument layout.
//! Nothing here runs on the RTX 3070 Ti.

use gpu_sim::cmdproc::{
    CommandProcessor, Needs, Q8_WMAX_CS_NEEDS, Q8_WMAX_NEEDS, Q8_WQ_NEEDS, colsum_part_on_cpu,
    q8_wmax_cs_on_cpu, q8_wmax_on_cpu, q8_wq_on_cpu, q8_wscale_h_on_cpu, q8_wscale_on_cpu,
};
use nvidia_ga104::colsum::Mode;
use nvidia_ga104::colsum_part as csp;
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::q8_step::{
    self as qs, WArgs, WCsArgs, WEntry, WMAX, WMAX_CS, WQ, WSCALE, WSCALE_H, WScaleHArgs, WTable,
};
use nvidia_ga104::qmd::{ComputeQmd, SharedMemory};
use nvidia_rm570::regs::clc7c0 as c;

const P_WMAX: u64 = 0x10_0000;
const P_WSCALE: u64 = 0x11_0000;
const P_WQ: u64 = 0x12_0000;
const P_WMAX_CS: u64 = 0x13_0000;
const P_WSCALE_H: u64 = 0x14_0000;
const P_CSP: u64 = 0x15_0000;
const CBUF: u64 = 0x20_0000;
const SEM: u64 = 0x30_0000;
const QMD: u64 = 0x31_0000;
const PUSH: u64 = 0x32_0000;
const TAB64: u64 = 0x34_0000;
const TABH: u64 = 0x35_0000;
const DY: u64 = 0x100_0000;
const X: u64 = 0x140_0000;
/// Outputs of the path of today (A) and of the new one (B).
const OUT_A: u64 = 0x200_0000;
const OUT_B: u64 = 0x400_0000;
const PART_A: u64 = 0x600_0000;
const PART_B: u64 = 0x680_0000;
const P0_A: u64 = 0x700_0000;
const P0_B: u64 = 0x740_0000;
const FILL: u8 = 0xa5;

fn rng(seed: u64) -> impl FnMut() -> f32 {
    let mut s = seed;
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

/// Values with, in some columns, the edges of f32: ±0, subnormals (flushed by `fadd.ftz` and by the maxima), large
/// values that cancel in the sum, a huge one.
fn data(seed: u64, rows: usize, cols: usize) -> Vec<f32> {
    let mut r = rng(seed);
    let mut v: Vec<f32> = (0..rows * cols).map(|_| r() * 0.05).collect();
    for row in 0..rows {
        let at = |k: usize| row * cols + k;
        v[at(0)] = if row % 2 == 0 { 0.0 } else { -0.0 };
        v[at(1)] = f32::from_bits(1 + row as u32);
        v[at(2)] = if row % 2 == 0 { 3.0e30 } else { -3.0e30 };
        v[at(3)] = 1.0e7 * r();
        v[at(cols - 1)] = -f32::from_bits(0x0070_0000 + row as u32);
    }
    v
}

struct Prog {
    va: u64,
    regs: u32,
    shared: SharedMemory,
    cbuf: Vec<u8>,
    grid: [u32; 3],
}

/// One launch through a QMD and a pushbuffer; true when the semaphore was released (the work ran, nothing refused).
fn submit(cp: &mut CommandProcessor, p: &Prog, n: u32) -> bool {
    cp.mem.write(CBUF, &p.cbuf);
    let q = ComputeQmd {
        program_va: p.va,
        registers: p.regs,
        cbuf0_va: CBUF,
        cbuf0_size: p.cbuf.len() as u32,
        grid: p.grid,
        block: [256, 1, 1],
        release: Some((SEM, n)),
    };
    let qb = if p.shared.bytes == 0 {
        q.to_bytes().unwrap()
    } else {
        q.to_bytes_with_shared(&p.shared).unwrap()
    };
    cp.mem.write(QMD, &qb);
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
    let bytes: Vec<u8> = w[..len].iter().flat_map(|x| x.to_le_bytes()).collect();
    cp.mem.write(PUSH, &bytes);
    let e = push::gpfifo_entry(PUSH, len as u32, false).unwrap();
    cp.run_gpfifo(&[(e.entry0, e.entry1)]).is_ok() && cp.mem.read_u32(SEM).unwrap() == n
}

fn board() -> CommandProcessor {
    let mut cp = CommandProcessor::new();
    cp.register_program_with_needs(WMAX.code, q8_wmax_on_cpu, Q8_WMAX_NEEDS);
    cp.register_program_with_needs(WSCALE.code, q8_wscale_on_cpu, Needs::default());
    cp.register_program_with_needs(WQ.code, q8_wq_on_cpu, Q8_WQ_NEEDS);
    cp.register_program_with_needs(WMAX_CS.code, q8_wmax_cs_on_cpu, Q8_WMAX_CS_NEEDS);
    cp.register_program_with_needs(WSCALE_H.code, q8_wscale_h_on_cpu, Needs::default());
    cp.register_program(csp::COLSUM_PART, colsum_part_on_cpu);
    for (va, code) in [
        (P_WMAX, WMAX.code),
        (P_WSCALE, WSCALE.code),
        (P_WQ, WQ.code),
        (P_WMAX_CS, WMAX_CS.code),
        (P_WSCALE_H, WSCALE_H.code),
        (P_CSP, csp::COLSUM_PART),
    ] {
        cp.mem.write(va, code);
    }
    cp.mem.write_u32(SEM, 0);
    cp
}

/// The pair's two entries (dY [t, n], then X [t, k]) with their outputs from `out`.
fn entries(t: u32, n: u32, k: u32, out: u64) -> Vec<WEntry> {
    let mb = 1u64 << 20;
    let one = |w: u64, cols: u32, at: u64| WEntry {
        w,
        q_rows: at,
        s_rows: at + 2 * mb,
        q_cols: at + 3 * mb,
        s_cols: at + 5 * mb,
        n: t,
        k: cols,
    };
    vec![one(DY, n, out), one(X, k, out + 6 * mb)]
}

/// Everything the three programs write (both entries), read back.
fn outputs(cp: &CommandProcessor, t: u32, n: u32, k: u32, out: u64) -> Vec<u8> {
    let mut v = Vec::new();
    for e in entries(t, n, k, out) {
        let (rows, cols) = (e.n as usize, e.k as usize);
        for (va, len) in [
            (e.q_rows, rows * cols),
            (e.s_rows, 4 * rows),
            (e.q_cols, rows * cols),
            (e.s_cols, 4 * cols),
        ] {
            let mut b = vec![0u8; len];
            cp.mem.read(va, &mut b).unwrap();
            v.extend_from_slice(&b);
        }
    }
    v
}

/// One case: t rows, dY with n columns, X with k columns, tiles of H rows. Runs today's path (A: `q8_wmax` +
/// `q8_wscale` + `q8_wq`, then `colsum_part` bias with chunk H) and the new one (B: `q8_wmax_cs` with p0 +
/// `q8_wscale_h` + `q8_wq`). Returns (A's outputs, B's, A's partial sums, B's).
fn run_case(t: u32, n: u32, k: u32, h: u32, seed: u64) -> (Vec<u8>, Vec<u8>, Vec<f32>, Vec<f32>) {
    let mut cp = board();
    cp.mem.write_f32s(DY, &data(seed, t as usize, n as usize));
    cp.mem
        .write_f32s(X, &data(seed ^ 0x77, t as usize, k as usize));
    let g = t.div_ceil(h);
    let fill = vec![FILL; 4 * (g * n) as usize];
    cp.mem.write(P0_A, &fill);
    cp.mem.write(P0_B, &fill);
    for out in [OUT_A, OUT_B] {
        cp.mem.write(out, &vec![FILL; 16 << 20]);
    }
    let ta = WTable {
        entries: entries(t, n, k, OUT_A),
    };
    let tb = WTable {
        entries: entries(t, n, k, OUT_B),
    };
    cp.mem.write(TAB64, &ta.encode().unwrap());
    cp.mem.write(TABH, &tb.encode_h(h).unwrap());
    let tbq = 0x36_0000u64; // B's table for q8_wq (today's layout)
    cp.mem.write(tbq, &tb.encode().unwrap());
    let ba = ta.blocks().unwrap();
    let bh = tb.blocks_h(h).unwrap();
    let mut sem = 0u32;
    let mut go = |cp: &mut CommandProcessor, p: Prog| {
        sem += 1;
        assert!(submit(cp, &p, sem), "lansarea {sem} refuzata");
    };
    // A
    let wa = |blocks: u32| WArgs {
        tab: TAB64,
        part: PART_A,
        count: 2,
        blocks,
    };
    go(
        &mut cp,
        Prog {
            va: P_WMAX,
            regs: WMAX.registers,
            shared: WMAX.shared,
            cbuf: wa(ba[0]).cbuf().unwrap().to_vec(),
            grid: wa(ba[0]).grid(),
        },
    );
    go(
        &mut cp,
        Prog {
            va: P_WSCALE,
            regs: WSCALE.registers,
            shared: WSCALE.shared,
            cbuf: wa(ba[1]).cbuf().unwrap().to_vec(),
            grid: wa(ba[1]).grid(),
        },
    );
    go(
        &mut cp,
        Prog {
            va: P_WQ,
            regs: WQ.registers,
            shared: WQ.shared,
            cbuf: wa(ba[2]).cbuf().unwrap().to_vec(),
            grid: wa(ba[2]).grid(),
        },
    );
    let cs = csp::Args {
        dy: DY,
        x: 0,
        mean: 0,
        rstd: 0,
        p0: P0_A,
        p1: 0,
        rows: t,
        c: n,
        mode: Mode::Bias,
        chunk: h,
    };
    go(
        &mut cp,
        Prog {
            va: P_CSP,
            regs: csp::REGISTERS,
            shared: SharedMemory {
                bytes: 0,
                max_bytes: 0,
                barriers: 0,
            },
            cbuf: {
                let mut v = cs.cbuf().unwrap().to_vec();
                v.resize(0x100, 0);
                v
            },
            grid: cs.grid(),
        },
    );
    // B
    let ca = WCsArgs {
        tab: TABH,
        part: PART_B,
        count: 2,
        blocks: bh[0],
        p0: P0_B,
        h,
    };
    go(
        &mut cp,
        Prog {
            va: P_WMAX_CS,
            regs: WMAX_CS.registers,
            shared: WMAX_CS.shared,
            cbuf: ca.cbuf().unwrap().to_vec(),
            grid: ca.grid(),
        },
    );
    let sa = WScaleHArgs {
        tab: TABH,
        part: PART_B,
        count: 2,
        blocks: bh[1],
        h,
    };
    go(
        &mut cp,
        Prog {
            va: P_WSCALE_H,
            regs: WSCALE_H.registers,
            shared: WSCALE_H.shared,
            cbuf: sa.cbuf().unwrap().to_vec(),
            grid: sa.grid(),
        },
    );
    let qb = WArgs {
        tab: tbq,
        part: PART_B,
        count: 2,
        blocks: ba[2],
    };
    go(
        &mut cp,
        Prog {
            va: P_WQ,
            regs: WQ.registers,
            shared: WQ.shared,
            cbuf: qb.cbuf().unwrap().to_vec(),
            grid: qb.grid(),
        },
    );
    let n_p0 = (g * n) as usize;
    (
        outputs(&cp, t, n, k, OUT_A),
        outputs(&cp, t, n, k, OUT_B),
        cp.mem.read_f32s(P0_A, n_p0).unwrap(),
        cp.mem.read_f32s(P0_B, n_p0).unwrap(),
    )
}

/// T385b (K3), SIMULARE: on shapes with t a multiple of H and not (the last tile shorter), H = 32 / 56 / 64 / 8 and
/// the #513 lot 6 chunk on a short t: the scales and both int8 copies of dY and X = today's three programs, bit for bit;
/// the partial sums = `colsum_part` (bias, chunk H), bit for bit.
#[test]
fn t385b_same_bits_as_today() {
    let cases: [(u32, u32, u32, u32); 6] = [
        (192, 128, 256, 56),
        (128, 256, 128, 32),
        (256, 128, 128, 64),
        (64, 128, 128, 8),
        (320, 384, 128, 56),
        (128, 128, 256, 48),
    ];
    for (i, &(t, n, k, h)) in cases.iter().enumerate() {
        let (a, b, pa, pb) = run_case(t, n, k, h, 0x5eed + i as u64);
        assert!(a.iter().any(|x| *x != FILL), "caz {i}: A a scris");
        assert_eq!(
            a, b,
            "caz {i} (t {t}, n {n}, k {k}, H {h}): scarile si copiile int8"
        );
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&pa),
            bits(&pb),
            "caz {i}: sumele partiale = colsum_part"
        );
        assert!(
            pa.iter()
                .all(|x| x.to_bits() != u32::from_ne_bytes([FILL; 4]))
        );
    }
    // the chunk colsum_part uses at #513 lot 6 / lot 2 is an H the programs take
    assert_eq!(csp::default_chunk(3072), 56);
    assert_eq!(csp::default_chunk(1024), 32);
    assert_eq!(csp::default_chunk(512), 24);
}

/// T385c (K3), SIMULARE: the refusals write nothing — H not a multiple of 8, a grid that is not the table's, today's
/// table given to `q8_wmax_cs` / `q8_wscale_h` with H ≠ 64, an unaligned p0; and p0 = 0 writes no sum.
#[test]
fn t385c_refusals() {
    let (t, n, k, h) = (192u32, 128u32, 256u32, 56u32);
    let mut cp = board();
    cp.mem.write_f32s(DY, &data(1, t as usize, n as usize));
    cp.mem.write_f32s(X, &data(2, t as usize, k as usize));
    let tb = WTable {
        entries: entries(t, n, k, OUT_B),
    };
    cp.mem.write(TABH, &tb.encode_h(h).unwrap());
    cp.mem.write(TAB64, &tb.encode().unwrap());
    let bh = tb.blocks_h(h).unwrap();
    cp.mem.write(PART_B, &vec![FILL; 1 << 20]);
    cp.mem.write(P0_B, &vec![FILL; 1 << 16]);
    let untouched = |cp: &CommandProcessor| {
        let mut a = vec![0u8; 1 << 20];
        cp.mem.read(PART_B, &mut a).unwrap();
        let mut b = vec![0u8; 1 << 16];
        cp.mem.read(P0_B, &mut b).unwrap();
        a.iter().all(|x| *x == FILL) && b.iter().all(|x| *x == FILL)
    };
    let wmax = |cbuf: [u8; qs::CBUF_BYTES], grid: [u32; 3]| Prog {
        va: P_WMAX_CS,
        regs: WMAX_CS.registers,
        shared: WMAX_CS.shared,
        cbuf: cbuf.to_vec(),
        grid,
    };
    let good = WCsArgs {
        tab: TABH,
        part: PART_B,
        count: 2,
        blocks: bh[0],
        p0: P0_B,
        h,
    };
    // the argument checks refuse H = 12 and an unaligned p0 before any launch
    assert!(WCsArgs { h: 12, ..good }.cbuf().is_none());
    assert!(
        WCsArgs {
            p0: P0_B + 2,
            ..good
        }
        .cbuf()
        .is_none()
    );
    assert!(
        WScaleHArgs {
            tab: TABH,
            part: PART_B,
            count: 2,
            blocks: bh[1],
            h: 4
        }
        .cbuf()
        .is_none()
    );
    assert!(tb.encode_h(12).is_none() && tb.blocks_h(0).is_none());
    // the programs (model) refuse: H forced to 12 in the cbuf, a wrong grid, today's table with H = 56
    let mut bad_h = good.cbuf().unwrap();
    bad_h[0x720..0x724].copy_from_slice(&12u32.to_le_bytes());
    let mut sem = 0;
    for p in [
        wmax(bad_h, good.grid()),
        wmax(good.cbuf().unwrap(), [bh[0] + 1, 1, 1]),
        wmax(WCsArgs { tab: TAB64, ..good }.cbuf().unwrap(), good.grid()),
    ] {
        sem += 1;
        assert!(!submit(&mut cp, &p, sem), "refuz {sem}");
        assert!(untouched(&cp), "refuz {sem}: nimic scris");
    }
    // p0 = 0: the maxima only, no sum written
    sem += 1;
    assert!(submit(
        &mut cp,
        &wmax(WCsArgs { p0: 0, ..good }.cbuf().unwrap(), good.grid()),
        sem
    ));
    let mut b = vec![0u8; 1 << 16];
    cp.mem.read(P0_B, &mut b).unwrap();
    assert!(b.iter().all(|x| *x == FILL), "p0 = 0: nicio suma");
}

/// T385d: the table of `encode_h` (first blocks of `q8_wmax_cs` / `q8_wscale_h`, partial offsets with H; `q8_wq`'s
/// first block as today) and the argument layout (p0 at 0x718, H at 0x720; `q8_wscale_h`'s H at 0x718); with H = 64 the
/// blocks and partials are today's. CALCUL for #513 lot 6: blocks and partials of a pair.
#[test]
fn t385d_layout() {
    let tb = WTable {
        entries: entries(3072, 2304, 768, OUT_B),
    };
    let today = tb.blocks().unwrap();
    let h64 = tb.blocks_h(64).unwrap();
    assert_eq!([today[0], today[1]], h64);
    assert_eq!(tb.part_bytes(), tb.part_bytes_h(64));
    let h = tb.blocks_h(56).unwrap();
    assert_eq!(h, [55 * 18 + 55 * 6, today[1]]);
    let e = tb.encode_h(56).unwrap();
    let w = |o: usize| u32::from_le_bytes(e[o..o + 4].try_into().unwrap());
    assert_eq!([w(48), w(52), w(56), w(60)], [0, 0, 0, 0]);
    assert_eq!(
        [w(64 + 48), w(64 + 52), w(64 + 56), w(64 + 60)],
        [
            55 * 18,
            (3072 + 2304u32).div_ceil(256),
            48 * 36,
            3072 * 18 + 55 * 2304
        ]
    );
    let a = WCsArgs {
        tab: 0x1000,
        part: 0x2000,
        count: 2,
        blocks: 7,
        p0: 0x1_2345_6780,
        h: 56,
    }
    .cbuf()
    .unwrap();
    assert_eq!(
        u64::from_le_bytes(a[0x718..0x720].try_into().unwrap()),
        0x1_2345_6780
    );
    assert_eq!(u32::from_le_bytes(a[0x720..0x724].try_into().unwrap()), 56);
    let s = WScaleHArgs {
        tab: 0x1000,
        part: 0x2000,
        count: 2,
        blocks: 7,
        h: 56,
    }
    .cbuf()
    .unwrap();
    assert_eq!(u32::from_le_bytes(s[0x718..0x71c].try_into().unwrap()), 56);
    println!(
        "kt c385d CALCUL: perechea qkv la lot 6: q8_wmax {} -> q8_wmax_cs {} blocuri; partiale {} -> {} B",
        today[0],
        h[0],
        tb.part_bytes(),
        tb.part_bytes_h(56)
    );
}
