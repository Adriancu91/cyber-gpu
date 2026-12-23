//! T505 — C-210 VITEZA nr. 5 step (1) (`docs/C-210_V5_ADUNAREA_IN_COADA.md` §1, predictions V5-1…V5-5 written before
//! the code, commit `a96baaa`): `colsum_tab_add`, the second pass of the step's split column sums with a per-entry
//! mode (0 write, 1 add to `dst`). (a) V5-1 on the NAK listing; (b) V5-2 SIMULARE: all-write = `colsum_tab`, bit for bit;
//! (c) V5-3 SIMULARE: n = 4 micro-batches straight into the accumulator = today's `colsum_tab` → `g` + `vadd`, bit for
//! bit; (d) V5-4 the refusals; (e) V5-5 CALCUL on #513. Nothing here runs on the RTX 3070 Ti.

use gpu_sim::cmdproc::{CommandProcessor, colsum_tab_add_on_cpu, colsum_tab_on_cpu, vadd_on_cpu};
use nvidia_ga104::colsum_tab::{
    self as ct, AddTable, COLSUM_TAB, COLSUM_TAB_ADD, Entry, SumInto, Table, add_read_bytes,
};
use nvidia_ga104::kronos_layer::VADD;
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::qmd::ComputeQmd;
use nvidia_rm570::regs::clc7c0 as c;

const PROG_TAB: u64 = 0x10_0000;
const PROG_ADD: u64 = 0x14_0000;
const PROG_VADD: u64 = 0x18_0000;
const CBUF: u64 = 0x20_0000;
const SEM: u64 = 0x30_0000;
const QMD: u64 = 0x31_0000;
const PUSH: u64 = 0x32_0000;
const TAB: u64 = 0x34_0000;
const SRC: u64 = 0x100_0000;
/// Today's `g` area, today's `acc`, and the new path's accumulator.
const G: u64 = 0x800_0000;
const ACC: u64 = 0xA00_0000;
const ACC_NEW: u64 = 0xC00_0000;
const SENTINEL: f32 = -12345.0;
const VADD_REGISTERS: u32 = 19;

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

/// T378's shapes: #513 lot 6 (G = 55; c = 768 / 2 304 / 3 072) and the edges.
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

/// T378's partials: ordinary values and the f32 edges (±0, subnormals, ±3e38 that cancel or overflow, 1e7).
fn partials(seed: u64, rows: usize, cc: usize) -> Vec<f32> {
    let mut r = rng(seed);
    let mut v: Vec<f32> = (0..rows * cc).map(|_| r() * 0.01).collect();
    for row in 0..rows {
        let at = |k: usize| row * cc + k;
        if cc > 4 {
            v[at(0)] = if row % 2 == 0 { 0.0 } else { -0.0 };
            v[at(1)] = f32::from_bits(1 + row as u32);
            v[at(2)] = if row % 2 == 0 { 3.0e38 } else { -3.0e38 };
            v[at(3)] = 1.0e7 * r();
        }
    }
    v
}

struct Setup {
    cp: CommandProcessor,
    /// The partials' addresses and the sums' offsets (the same in `G`, `ACC`, `ACC_NEW`).
    src: Vec<u64>,
    off: Vec<u64>,
    n: u32,
}

impl Setup {
    fn new() -> Self {
        let mut cp = CommandProcessor::new();
        cp.register_program(COLSUM_TAB.code, colsum_tab_on_cpu);
        cp.register_program(COLSUM_TAB_ADD.code, colsum_tab_add_on_cpu);
        cp.register_program(VADD, vadd_on_cpu);
        cp.mem.write(PROG_TAB, COLSUM_TAB.code);
        cp.mem.write(PROG_ADD, COLSUM_TAB_ADD.code);
        cp.mem.write(PROG_VADD, VADD);
        cp.mem.write_u32(SEM, 0);
        let (mut s, mut d) = (SRC, 0u64);
        let (mut src, mut off) = (Vec::new(), Vec::new());
        for &(g, cc) in &SHAPES {
            src.push(s);
            off.push(d);
            for area in [G, ACC, ACC_NEW] {
                cp.mem
                    .write_f32s(area + d, &vec![SENTINEL; cc as usize + 8]);
            }
            s += (4 * u64::from(g) * u64::from(cc)).div_ceil(256) * 256 + 256;
            d += (4 * u64::from(cc) + 32).div_ceil(256) * 256;
        }
        Setup { cp, src, off, n: 0 }
    }
    fn table(&self, area: u64) -> Table {
        Table {
            entries: SHAPES
                .iter()
                .enumerate()
                .map(|(i, &(g, cc))| Entry {
                    src: self.src[i],
                    dst: area + self.off[i],
                    rows: g,
                    c: cc,
                })
                .collect(),
        }
    }
    /// Micro-batch `mb`'s partials into the source areas.
    fn load(&mut self, mb: u64) {
        for (i, &(g, cc)) in SHAPES.iter().enumerate() {
            let p = partials(0x5eed + 97 * mb + i as u64, g as usize, cc as usize);
            self.cp.mem.write_f32s(self.src[i], &p);
        }
    }
    fn next(&mut self) -> u32 {
        self.n += 1;
        self.n
    }
    fn run_old(&mut self, area: u64) -> bool {
        let t = self.table(area);
        self.cp.mem.write(TAB, &t.encode().unwrap());
        let a = ct::Args::of(&t, TAB).unwrap();
        self.cp.mem.write(CBUF, &a.cbuf().unwrap());
        let n = self.next();
        submit(
            &mut self.cp,
            PROG_TAB,
            COLSUM_TAB.registers,
            CBUF,
            a.grid(),
            n,
        )
    }
    fn run_add_bytes(&mut self, prog: u64, regs: u32, bytes: &[u8], a: ct::Args) -> bool {
        self.cp.mem.write(TAB, bytes);
        self.cp.mem.write(CBUF, &a.cbuf().unwrap());
        let n = self.next();
        submit(&mut self.cp, prog, regs, CBUF, a.grid(), n)
    }
    fn run_new(&mut self, area: u64, into: SumInto) -> bool {
        let t = AddTable::all(self.table(area), into);
        let (bytes, a) = (t.encode().unwrap(), t.args(TAB).unwrap());
        self.run_add_bytes(PROG_ADD, COLSUM_TAB_ADD.registers, &bytes, a)
    }
    /// `vadd` (the accumulation of today) on every sum: o = a + b.
    fn vadd(&mut self, a: u64, b: u64, o: u64) -> bool {
        for (i, &(_, cc)) in SHAPES.iter().enumerate() {
            let mut cb = vec![0u8; ct::CBUF_BYTES];
            cb[0x28..0x30].copy_from_slice(&(a + self.off[i]).to_le_bytes());
            cb[0x30..0x38].copy_from_slice(&(b + self.off[i]).to_le_bytes());
            cb[0x38..0x40].copy_from_slice(&(o + self.off[i]).to_le_bytes());
            cb[0x40..0x44].copy_from_slice(&cc.to_le_bytes());
            self.cp.mem.write(CBUF, &cb);
            let n = self.next();
            if !submit(
                &mut self.cp,
                PROG_VADD,
                VADD_REGISTERS,
                CBUF,
                [cc.div_ceil(256), 1, 1],
                n,
            ) {
                return false;
            }
        }
        true
    }
    /// `acc = g` (the copy after micro-batch 0 on the shared areas), byte for byte.
    fn copy(&mut self, from: u64, to: u64) {
        for (i, &(_, cc)) in SHAPES.iter().enumerate() {
            let mut v = vec![0u8; 4 * cc as usize];
            self.cp.mem.read(from + self.off[i], &mut v).unwrap();
            self.cp.mem.write(to + self.off[i], &v);
        }
    }
    fn sums(&self, area: u64) -> Vec<Vec<u32>> {
        SHAPES
            .iter()
            .enumerate()
            .map(|(i, &(_, cc))| {
                let v = self
                    .cp
                    .mem
                    .read_f32s(area + self.off[i], cc as usize + 8)
                    .unwrap();
                assert!(
                    v[cc as usize..].iter().all(|x| *x == SENTINEL),
                    "wrote past the sum"
                );
                v[..cc as usize].iter().map(|x| x.to_bits()).collect()
            })
            .collect()
    }
}

#[test]
fn t505a_v5_1_listing() {
    let got: String = nvidia_ga104::sha256::digest(COLSUM_TAB_ADD.code)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(got, COLSUM_TAB_ADD.sha256);
    assert_ne!(
        COLSUM_TAB_ADD.sha256, COLSUM_TAB.sha256,
        "a program of its own"
    );
    const { assert!(COLSUM_TAB_ADD.registers <= 32) };
    assert_eq!(COLSUM_TAB_ADD.shared.bytes, 0);
    let dump = include_str!("../../../tools/nak/out2/colsum_tab_add.sm86.txt");
    assert!(dump.contains("fadd.ftz"), "V5-1: the adds are fadd.ftz");
    assert!(!dump.contains("ffma"), "V5-1: no FMA");
    assert!(
        !dump.contains("ldl") && !dump.contains("stl"),
        "V5-1: no local memory"
    );
    assert!(
        !dump.contains("lds") && !dump.contains("sts"),
        "V5-1: no shared memory"
    );
}

#[test]
fn t505b_v5_2_write_mode_is_colsum_tab() {
    let mut s = Setup::new();
    s.load(0);
    assert!(s.run_old(G));
    assert!(s.run_new(ACC_NEW, SumInto::Write));
    assert_eq!(
        s.sums(G),
        s.sums(ACC_NEW),
        "V5-2: all-write = colsum_tab, bit for bit"
    );
    // An all-write table is the very bytes colsum_tab reads.
    let t = s.table(ACC_NEW);
    assert_eq!(
        AddTable::all(t.clone(), SumInto::Write).encode(),
        t.encode()
    );
    assert!(!AddTable::all(t, SumInto::Write).adds());
}

#[test]
fn t505c_v5_3_four_micro_batches_into_acc() {
    let mut s = Setup::new();
    for mb in 0..4u64 {
        s.load(mb);
        // Today (shared areas): colsum_tab → g; mb 0: acc = g; 1–2: acc = acc + g; 3: g = acc + g.
        assert!(s.run_old(G));
        match mb {
            0 => s.copy(G, ACC),
            1 | 2 => assert!(s.vadd(ACC, G, ACC)),
            _ => assert!(s.vadd(ACC, G, G)),
        }
        // New: colsum_tab_add straight into the accumulator; mb 0 writes, 1–3 add.
        let into = if mb == 0 {
            SumInto::Write
        } else {
            SumInto::Add
        };
        assert!(s.run_new(ACC_NEW, into));
    }
    let (old, new) = (s.sums(G), s.sums(ACC_NEW));
    for (i, (a, b)) in old.iter().zip(&new).enumerate() {
        for (k, (x, y)) in a.iter().zip(b).enumerate() {
            assert_eq!(x, y, "V5-3: sum {i} {:?} column {k}", SHAPES[i]);
        }
    }
    // The edges were edges: G = 1 at ±3e38 four times overflows to +inf on both paths; the subnormal column is 0.
    let e3 = &new[3];
    assert_eq!(f32::from_bits(e3[2]), f32::INFINITY);
    assert_eq!(f32::from_bits(new[0][1]), 0.0);
    // And the new path is not a copy of micro-batch 3 alone: acc really added.
    let mut one = Setup::new();
    one.load(3);
    assert!(one.run_old(G));
    assert_ne!(one.sums(G), new);
}

#[test]
fn t505d_v5_4_refusals_write_nothing() {
    let mut s = Setup::new();
    s.load(0);
    let t = s.table(ACC_NEW);
    // A mode list of another length; an `Add` sum on another entry's partials or on another sum.
    let short = AddTable {
        table: t.clone(),
        into: vec![SumInto::Add; t.entries.len() - 1],
    };
    assert!(short.encode().is_none() && short.args(TAB).is_none());
    let mut over_src = t.clone();
    over_src.entries[2].dst = t.entries[0].src + 4;
    let mut over_dst = t.clone();
    over_dst.entries[1].dst = t.entries[0].dst + 4;
    for bad in [over_src, over_dst] {
        assert!(AddTable::all(bad, SumInto::Add).encode().is_none());
    }
    let good = AddTable::all(t.clone(), SumInto::Add);
    let a = good.args(TAB).unwrap();
    // Word 7 = 2: refused by the add model.
    let mut bytes = good.encode().unwrap();
    bytes[ct::ENTRY_BYTES * 4 + 28] = 2;
    assert!(!s.run_add_bytes(PROG_ADD, COLSUM_TAB_ADD.registers, &bytes, a));
    // An add table sent to today's colsum_tab: refused (word 7 must be 0 there).
    let bytes = good.encode().unwrap();
    assert!(good.adds());
    assert!(!s.run_add_bytes(PROG_TAB, COLSUM_TAB.registers, &bytes, a));
    for v in s.sums(ACC_NEW) {
        assert!(
            v.iter().all(|x| f32::from_bits(*x) == SENTINEL),
            "a refused launch wrote"
        );
    }
    // The same table is accepted by colsum_tab_add.
    assert!(s.run_add_bytes(PROG_ADD, COLSUM_TAB_ADD.registers, &bytes, a));
}

#[test]
fn t505e_v5_5_513_extra_reads() {
    // #513: per layer the biases of qkv (2 304), proj (768), fc (3 072), fc2 (768) and two LayerNorms (dγ, dβ:
    // 2 × 768 each), plus the final LayerNorm: 98 sums, lot 6 → G = 55.
    let mut cols = Vec::new();
    for _ in 0..12 {
        cols.extend([2304u32, 768, 3072, 768]);
        cols.extend([768u32; 4]);
    }
    cols.extend([768u32; 2]);
    assert_eq!(cols.len(), 98);
    let (mut src, mut dst) = (0x1000_0000u64, 0x4000_0000u64);
    let mut entries = Vec::new();
    for &cc in &cols {
        entries.push(Entry {
            src,
            dst,
            rows: 55,
            c: cc,
        });
        src += 4 * 55 * u64::from(cc) + 256;
        dst += 4 * u64::from(cc) + 256;
    }
    let t = AddTable::all(Table { entries }, SumInto::Add);
    assert_eq!(
        t.blocks(),
        Some(474),
        "the same single launch of 474 blocks"
    );
    assert_eq!(cols.iter().map(|&c| u64::from(c)).sum::<u64>(), 121_344);
    assert_eq!(
        add_read_bytes(&t),
        485_376,
        "V5-5: 485 376 B read per micro-batch"
    );
    let g_bytes = 4u64 * 98_032_128;
    assert!(add_read_bytes(&t) * 700 < g_bytes, "against g's 374 MiB");
}
