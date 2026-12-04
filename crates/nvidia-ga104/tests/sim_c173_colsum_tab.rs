//! T378 — C-173 (1a) step 2 (`docs/C-169_PAS_8BITI_PLAN.md` §59, predictions C1–C5 written before the code, commit
//! `bf5d16c`): `colsum_tab`, the second pass of all the step's split column sums in one launch over a table.
//! (a) C2 on the NAK listing; (b) C3 SIMULARE on the program alone: one `colsum_tab` launch = one `colsum` (bias mode)
//! launch per entry, bit for bit, through our QMD + pushbuffer in the command processor model; (c) the refusals;
//! (d) C1 CALCUL on #513's sums. Nothing here runs on the RTX 3070 Ti.

use gpu_sim::cmdproc::{CommandProcessor, colsum_on_cpu, colsum_tab_on_cpu};
use nvidia_ga104::colsum::{self as cs, COLSUM, Mode};
use nvidia_ga104::colsum_part as csp;
use nvidia_ga104::colsum_tab::{self as ct, COLSUM_TAB, Entry, Table};
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::qmd::ComputeQmd;
use nvidia_rm570::regs::clc7c0 as c;

const PROG_SUM: u64 = 0x10_0000;
const PROG_TAB: u64 = 0x18_0000;
const CBUF: u64 = 0x20_0000;
const SEM: u64 = 0x30_0000;
const QMD: u64 = 0x31_0000;
const PUSH: u64 = 0x32_0000;
const TAB: u64 = 0x34_0000;
const SRC: u64 = 0x100_0000;
const DST_TAB: u64 = 0x800_0000;
const DST_ONE: u64 = 0xA00_0000;
const SENTINEL: f32 = -12345.0;

fn rng(seed: u64) -> impl FnMut() -> f32 {
    let mut s = seed;
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn submit(
    cp: &mut CommandProcessor,
    prog: u64,
    regs: u32,
    cbuf: u64,
    grid: [u32; 3],
    n: u32,
) -> bool {
    let q = ComputeQmd {
        program_va: prog,
        registers: regs,
        cbuf0_va: cbuf,
        cbuf0_size: ct::CBUF_BYTES as u32,
        grid,
        block: ct::BLOCK,
        release: Some((SEM, n)),
    };
    cp.mem.write(QMD, &q.to_bytes().unwrap());
    let mut w = [0u32; 16];
    let mut p = PushBuf::new(&mut w);
    p.inc(1, c::NVC7C0_SET_OBJECT, &[c::AMPERE_COMPUTE_B])
        .unwrap();
    p.inc(1, c::NVC7C0_SEND_PCAS_A, &[(QMD >> 8) as u32])
        .unwrap();
    let action = c::NVC7C0_SEND_SIGNALING_PCAS2_B_PCAS_ACTION_INVALIDATE_COPY_SCHEDULE;
    p.inc(1, c::NVC7C0_SEND_SIGNALING_PCAS2_B, &[action])
        .unwrap();
    let len = p.len();
    let bytes: Vec<u8> = w[..len].iter().flat_map(|x| x.to_le_bytes()).collect();
    cp.mem.write(PUSH, &bytes);
    let e = push::gpfifo_entry(PUSH, len as u32, false).unwrap();
    cp.run_gpfifo(&[(e.entry0, e.entry1)]).is_ok() && cp.mem.read_u32(SEM).unwrap() == n
}

/// The entries: (G, c) shapes of the step (#513 lot 6: G = 55; c = 768 / 2 304 / 3 072), plus the edges: G = 1,
/// c under one block, c not a multiple of 256, two blocks + 1 column.
const SHAPES: [(u32, u32); 8] = [
    (55, 768),
    (55, 2304),
    (55, 3072),
    (1, 300),
    (7, 5),
    (32, 513),
    (55, 768),
    (3, 257),
];

/// Partials with ordinary values and, in some columns, the edges of f32: ±0, subnormals (flushed by `fadd.ftz`), large
/// values that cancel, ±max.
fn partials(seed: u64, rows: usize, cc: usize) -> Vec<f32> {
    let mut r = rng(seed);
    let mut v: Vec<f32> = (0..rows * cc).map(|_| r() * 0.01).collect();
    for row in 0..rows {
        let at = |k: usize| row * cc + k;
        if cc > 4 {
            v[at(0)] = if row % 2 == 0 { 0.0 } else { -0.0 };
            v[at(1)] = f32::from_bits(1 + row as u32); // subnormal
            v[at(2)] = if row % 2 == 0 { 3.0e38 } else { -3.0e38 };
            v[at(3)] = 1.0e7 * r();
        }
    }
    v
}

struct Setup {
    cp: CommandProcessor,
    entries: Vec<Entry>,
    data: Vec<Vec<f32>>,
}

fn setup() -> Setup {
    let mut cp = CommandProcessor::new();
    cp.register_program(COLSUM, colsum_on_cpu);
    cp.register_program(COLSUM_TAB.code, colsum_tab_on_cpu);
    cp.mem.write(PROG_SUM, COLSUM);
    cp.mem.write(PROG_TAB, COLSUM_TAB.code);
    cp.mem.write_u32(SEM, 0);
    let (mut src, mut dst) = (SRC, 0u64);
    let (mut entries, mut data) = (Vec::new(), Vec::new());
    for (i, &(g, cc)) in SHAPES.iter().enumerate() {
        let p = partials(0x5eed + i as u64, g as usize, cc as usize);
        cp.mem.write_f32s(src, &p);
        cp.mem
            .write_f32s(DST_TAB + dst, &vec![SENTINEL; cc as usize + 8]);
        cp.mem
            .write_f32s(DST_ONE + dst, &vec![SENTINEL; cc as usize + 8]);
        entries.push(Entry {
            src,
            dst: DST_TAB + dst,
            rows: g,
            c: cc,
        });
        data.push(p);
        src += (4 * u64::from(g) * u64::from(cc)).div_ceil(256) * 256 + 256;
        dst += (4 * u64::from(cc) + 32).div_ceil(256) * 256;
    }
    Setup { cp, entries, data }
}

fn run_tab(s: &mut Setup, entries: &[Entry], n: u32) -> bool {
    let t = Table {
        entries: entries.to_vec(),
    };
    let Some(bytes) = t.encode() else {
        return false;
    };
    s.cp.mem.write(TAB, &bytes);
    let a = ct::Args::of(&t, TAB).unwrap();
    s.cp.mem.write(CBUF, &a.cbuf().unwrap());
    submit(&mut s.cp, PROG_TAB, COLSUM_TAB.registers, CBUF, a.grid(), n)
}

#[test]
fn t378a_c2_listing() {
    // Second NAK tool (Mesa 26.3.1): the checksum, the registers and no local / shared memory from the dump.
    let got: String = nvidia_ga104::sha256::digest(COLSUM_TAB.code)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(got, COLSUM_TAB.sha256);
    const { assert!(COLSUM_TAB.registers <= 24) };
    assert_eq!(COLSUM_TAB.shared.bytes, 0);
    let dump = include_str!("../../../tools/nak/out2/colsum_tab.sm86.txt");
    assert!(
        dump.contains("fadd.ftz"),
        "C2: the adds are colsum's fadd.ftz"
    );
    assert!(!dump.contains("ffma"), "C2: no FMA");
    assert!(
        !dump.contains("ldl") && !dump.contains("stl"),
        "C2: no local memory"
    );
    assert!(
        !dump.contains("lds") && !dump.contains("sts"),
        "C2: no shared memory"
    );
}

#[test]
fn t378b_c3_same_bits_as_colsum() {
    let mut s = setup();
    let entries = s.entries.clone();
    assert!(run_tab(&mut s, &entries, 1));
    // The same sums, one `colsum` launch each, into a second area.
    for (i, e) in entries.iter().enumerate() {
        let a = cs::Args {
            dy: e.src,
            x: 0,
            mean: 0,
            rstd: 0,
            s0: e.dst - DST_TAB + DST_ONE,
            s1: 0,
            rows: e.rows,
            c: e.c,
            mode: Mode::Bias,
        };
        let cb = CBUF + 0x1000 * (i as u64 + 1);
        s.cp.mem.write(cb, &a.cbuf().unwrap());
        assert!(submit(
            &mut s.cp,
            PROG_SUM,
            cs::REGISTERS,
            cb,
            a.grid(),
            i as u32 + 2
        ));
    }
    for (e, p) in entries.iter().zip(&s.data) {
        let n = e.c as usize;
        let tab = s.cp.mem.read_f32s(e.dst, n + 8).unwrap();
        let one =
            s.cp.mem
                .read_f32s(e.dst - DST_TAB + DST_ONE, n + 8)
                .unwrap();
        for k in 0..n {
            assert_eq!(tab[k].to_bits(), one[k].to_bits(), "C3: {e:?} column {k}");
        }
        assert!(
            tab[n..].iter().all(|v| *v == SENTINEL),
            "wrote past the sum"
        );
        // and against the CPU order itself (fadd.ftz from 0.0, rows in order)
        let (want, _) = gpu_compute::layer::colsum_gpu(p, e.rows as usize, n, None);
        assert!(
            want.iter()
                .zip(&tab)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
    // The edge columns really were edges: ±0 sums to +0 / -0 as fadd.ftz does, the subnormals flush.
    let e0 = &entries[0];
    let tab0 = s.cp.mem.read_f32s(e0.dst, 4).unwrap();
    assert_eq!(tab0[1], 0.0);
}

#[test]
fn t378c_refusals_write_nothing() {
    let mut s = setup();
    let e = s.entries.clone();
    // A sum on top of another entry's partials, a sum on top of another sum, an unaligned address, an empty entry.
    let mut over_src = e.clone();
    over_src[2].dst = e[0].src + 4;
    let mut over_dst = e.clone();
    over_dst[1].dst = e[0].dst + 4;
    let mut unaligned = e.clone();
    unaligned[3].src += 2;
    let mut empty = e.clone();
    empty[4].rows = 0;
    for bad in [over_src, over_dst, unaligned, empty] {
        assert!(Table { entries: bad }.encode().is_none());
    }
    // The program model refuses a table whose first blocks do not add up, or a grid that is not their sum.
    let t = Table { entries: e.clone() };
    let mut bytes = t.encode().unwrap();
    bytes[24] ^= 1; // entry 0's first block
    s.cp.mem.write(TAB, &bytes);
    let a = ct::Args::of(&t, TAB).unwrap();
    s.cp.mem.write(CBUF, &a.cbuf().unwrap());
    assert!(!submit(
        &mut s.cp,
        PROG_TAB,
        COLSUM_TAB.registers,
        CBUF,
        a.grid(),
        1
    ));
    let good = t.encode().unwrap();
    s.cp.mem.write(TAB, &good);
    let wrong = ct::Args {
        blocks: a.blocks + 1,
        ..a
    };
    s.cp.mem.write(CBUF, &wrong.cbuf().unwrap());
    assert!(!submit(
        &mut s.cp,
        PROG_TAB,
        COLSUM_TAB.registers,
        CBUF,
        wrong.grid(),
        1
    ));
    for x in &e {
        let v = s.cp.mem.read_f32s(x.dst, x.c as usize).unwrap();
        assert!(v.iter().all(|v| *v == SENTINEL), "a refused launch wrote");
    }
    assert!(ct::Args { tab: TAB + 8, ..a }.cbuf().is_none());
}

#[test]
fn t378d_c1_513_sums() {
    // #513: E 768, 12 layers; per layer the biases of qkv (2 304), proj (768), fc (3 072), fc2 (768) and two
    // LayerNorms (dγ, dβ: 2 × 768 each), plus the final LayerNorm. Lot 6 × 512 = 3 072 rows → chunk 56, G = 55.
    for (rows, g_want) in [(3072u32, 55u32), (1024, 32)] {
        let chunk = csp::default_chunk(rows);
        let g = rows.div_ceil(chunk);
        assert_eq!(g, g_want);
        let mut cols = Vec::new();
        for _ in 0..12 {
            cols.extend([2304u32, 768, 3072, 768]);
            cols.extend([768u32; 4]);
        }
        cols.extend([768u32; 2]);
        assert_eq!(cols.len(), 98, "C1: 98 second passes per step");
        let blocks: u32 = cols.iter().map(|c| c.div_ceil(256)).sum();
        assert_eq!(blocks, 474, "C1: one launch of 474 blocks");
        let bytes: u64 = cols.iter().map(|&c| 4 * u64::from(g) * u64::from(c)).sum();
        if rows == 3072 {
            // 26.7 MB of partials at lot 6 (C1: <= 28 MB with the 256-byte gaps)
            assert_eq!(bytes, 26_695_680);
            assert!(bytes + 98 * 512 <= 28_000_000);
        }
    }
    // Launches: 98 -> 1 (-97): 687 -> 590 with `-wq`, 591 -> 494 with `-wqa`.
    assert_eq!(687 - 97, 590);
    assert_eq!(591 - 97, 494);
}
