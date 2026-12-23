//! T507 — C-210 VITEZA nr. 5 step (3) (`docs/C-210_V5_ADUNAREA_IN_COADA.md` §3, predictions V5-10…V5-16 written
//! before the code, commit `939b051`): the tied head's dW (`inapoi:cap-dW`) added straight into the accumulator with
//! the new `mm_tc_v10_tn_add` (= `mm_tc_v10_tn` with `-DADD`), then today's `emb_back` (mode `Add`) on top.
//! (a) V5-10 on the NAK listing; (b) V5-11…V5-14 SIMULARE: n = 4 micro-batches, the symbol table rule; (c) V5-15 the
//! refusals; (d) V5-16 CALCUL on #513. Nothing here runs on the RTX 3070 Ti.

use gpu_compute::layer::EmbSegments;
use gpu_sim::cmdproc::{
    CommandProcessor, MM_TC_V10_DXDW_NEEDS, MM_TC_V10_TN_ADD_NEEDS, Needs, emb_back_on_cpu,
    mm_tc_v10_tn_add_on_cpu, mm_tc_v10_tn_on_cpu, vadd_on_cpu,
};
use nvidia_ga104::emb_back::{self as eb, Mode};
use nvidia_ga104::kronos_layer::VADD;
use nvidia_ga104::mm_tc as tc;
use nvidia_ga104::mm_tc_v10::{
    self as v10, Program, V10_TN, V10_TN_ADD, cbuf_tn_add, fits_tn_add, tn_add_read_bytes, to_f16,
};
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::q8_step as p8;
use nvidia_ga104::qmd::{ComputeQmd, SM_CONFIG_STEP_100K, SharedMemory};
use nvidia_rm570::regs::clc7c0 as c;

const P_TN: u64 = 0x10_0000;
const P_ADD: u64 = 0x14_0000;
const P_VADD: u64 = 0x18_0000;
const P_EB: u64 = 0x1c_0000;
const CBUF: u64 = 0x20_0000;
const SEM: u64 = 0x30_0000;
const QMD: u64 = 0x31_0000;
const PUSH: u64 = 0x32_0000;
const SEG_OFF: u64 = 0x40_0000;
const SEG_DST: u64 = 0x41_0000;
const SEG_ROWS: u64 = 0x42_0000;
const DL16: u64 = 0x100_0000;
const HF16: u64 = 0x200_0000;
const DX: u64 = 0x300_0000;
/// Today's `g`, today's `acc`, the new path's accumulator, and two scratch tables (cap alone, s alone).
const G: u64 = 0x400_0000;
const ACC: u64 = 0x500_0000;
const ACC_NEW: u64 = 0x600_0000;
const CAP: u64 = 0x700_0000;
const SUMS: u64 = 0x800_0000;
/// The tied table at small scale: v symbols × c columns, t symbols per micro-batch (cap-dW's k).
const V: u32 = 1024;
const C: u32 = 128;
const T: u32 = 128;
const N_MB: usize = 4;
const U: f64 = 1.0 / 16_777_216.0; // 2^-24

struct Sim {
    cp: CommandProcessor,
    launches: u32,
}

impl Sim {
    fn new() -> Sim {
        let mut cp = CommandProcessor::new();
        cp.register_program_with_needs(V10_TN.code, mm_tc_v10_tn_on_cpu, MM_TC_V10_DXDW_NEEDS);
        cp.register_program_with_needs(
            V10_TN_ADD.code,
            mm_tc_v10_tn_add_on_cpu,
            MM_TC_V10_TN_ADD_NEEDS,
        );
        cp.register_program_with_needs(VADD, vadd_on_cpu, Needs::default());
        cp.register_program_with_needs(eb::EMB_BACK, emb_back_on_cpu, Needs::default());
        cp.mem.write(P_TN, V10_TN.code);
        cp.mem.write(P_ADD, V10_TN_ADD.code);
        cp.mem.write(P_VADD, VADD);
        cp.mem.write(P_EB, eb::EMB_BACK);
        Sim { cp, launches: 0 }
    }

    fn put(&mut self, va: u64, v: &[f32]) {
        self.cp.mem.write_f32s(va, v);
    }

    fn bits(&self, va: u64, n: usize) -> Vec<u32> {
        let mut raw = vec![0u8; 4 * n];
        self.cp.mem.read(va, &mut raw).unwrap();
        raw.chunks(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
            .collect()
    }

    fn floats(&self, va: u64, n: usize) -> Vec<f32> {
        self.bits(va, n).into_iter().map(f32::from_bits).collect()
    }

    fn launch(
        &mut self,
        prog: u64,
        registers: u32,
        shared: &SharedMemory,
        cb: &[u8],
        grid: [u32; 3],
        block: [u32; 3],
    ) -> bool {
        self.launches += 1;
        self.cp.mem.write(CBUF, cb);
        self.cp.mem.write_u32(SEM, 0);
        let q = ComputeQmd {
            program_va: prog,
            registers,
            cbuf0_va: CBUF,
            cbuf0_size: p8::CBUF_BYTES as u32,
            grid,
            block,
            release: Some((SEM, self.launches)),
        };
        self.cp.mem.write(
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
        let n = pb.len();
        let raw: Vec<u8> = w[..n].iter().flat_map(|x| x.to_le_bytes()).collect();
        self.cp.mem.write(PUSH, &raw);
        let e = push::gpfifo_entry(PUSH, n as u32, false).unwrap();
        self.cp.run_gpfifo(&[(e.entry0, e.entry1)]).is_ok()
            && self.cp.mem.read_u32(SEM).unwrap() == self.launches
    }

    /// cap-dW = dlogitsᵀ · hf into `dst`: today's `mm_tc_v10_tn` (write) or the new `mm_tc_v10_tn_add` (C = C + v).
    fn cap(&mut self, p: Program, a: &tc::Args) -> bool {
        let cb = if p == V10_TN_ADD {
            match cbuf_tn_add(a) {
                Ok(cb) => cb,
                Err(_) => return false,
            }
        } else {
            a.cbuf().unwrap()
        };
        let va = if p == V10_TN_ADD { P_ADD } else { P_TN };
        self.launch(va, p.registers, &p.shared(), &cb, p.grid(a), p.block())
    }

    /// Today's `emb_back` on the token table at `g` (mode Write or Add), the segments already loaded.
    fn emb(&mut self, g: u64, segments: u32, mode: Mode) -> bool {
        let a = eb::Args {
            dx: DX,
            off: SEG_OFF,
            dst: SEG_DST,
            rows: SEG_ROWS,
            g,
            segments,
            c: C,
            mode,
        };
        let cb = a.cbuf().unwrap();
        self.launch(
            P_EB,
            eb::REGISTERS,
            &p8::RESCALE.shared,
            &cb,
            a.grid(),
            eb::BLOCK,
        )
    }

    /// Today's `vadd.comp`: c = a + b on n elements.
    fn vadd(&mut self, a: u64, b: u64, cc: u64, n: u32) -> bool {
        let mut cb = [0u8; 0x48];
        for (i, va) in [a, b, cc].iter().enumerate() {
            cb[0x28 + 8 * i..0x30 + 8 * i].copy_from_slice(&va.to_le_bytes());
        }
        cb[0x40..0x44].copy_from_slice(&n.to_le_bytes());
        self.launch(
            P_VADD,
            19,
            &p8::RESCALE.shared,
            &cb,
            [n.div_ceil(256), 1, 1],
            [256, 1, 1],
        )
    }
}

fn args(dst: u64) -> tc::Args {
    tc::Args {
        a: DL16,
        b: HF16,
        c: dst,
        bias: 0,
        m: V,
        n: C,
        k: T,
        flags: tc::TA,
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn below(&mut self, n: u32) -> u32 {
        ((self.next() >> 33) % u64::from(n)) as u32
    }
}

/// The symbols of micro-batch `mb`: micro-batch 0 draws from 0..384 (0..128 appear only there), the others from
/// 128..640, so some rows get s in several micro-batches and rows ≥ 640 never do.
fn tokens(mb: usize) -> Vec<u32> {
    let mut r = Rng(0x5851_f42d_4c95_7f2d ^ ((mb as u64 + 1) * 0x9e37_79b9));
    (0..T)
        .map(|_| {
            if mb == 0 {
                r.below(384)
            } else {
                128 + r.below(512)
            }
        })
        .collect()
}

/// One micro-batch's operands: dlogits [t, v] and hf [t, c] as f16 copies (A stored k × m, B stored k × n), dX [t, c],
/// the segments of its symbols. Edge columns: hf column 0 all zero (cap = ±0 there), dX column 1 subnormal (s flushed
/// to 0), dX column 2 around 10⁷ (s ≫ cap), dX column 3 small, of the size of cap (cancellations). Returns S (the number of segments).
fn load(sim: &mut Sim, mb: usize) -> u32 {
    let mut r = Rng(0x2545_f491_4f6c_dd1d ^ ((mb as u64 + 7) * 0x1000_0001));
    let (v, cc, t) = (V as usize, C as usize, T as usize);
    let dl: Vec<f32> = (0..t * v).map(|_| 0.02 * r.unit()).collect();
    let mut hf: Vec<f32> = (0..t * cc).map(|_| r.unit()).collect();
    for p in 0..t {
        hf[p * cc] = 0.0;
    }
    let mut dx: Vec<f32> = (0..t * cc).map(|_| 0.05 * r.unit()).collect();
    for p in 0..t {
        dx[p * cc + 1] = f32::from_bits(3 + p as u32);
        dx[p * cc + 2] = 1e7 * (1.0 + 0.5 * r.unit());
        dx[p * cc + 3] = -0.03 * r.unit();
    }
    sim.cp.mem.write(DL16, &to_f16(&dl));
    sim.cp.mem.write(HF16, &to_f16(&hf));
    sim.put(DX, &dx);
    let seg = EmbSegments::tokens(&tokens(mb), v).unwrap();
    let w = |x: &[u32]| -> Vec<u8> { x.iter().flat_map(|y| y.to_le_bytes()).collect() };
    sim.cp.mem.write(SEG_OFF, &w(&seg.off));
    sim.cp.mem.write(SEG_DST, &w(&seg.dst));
    sim.cp.mem.write(SEG_ROWS, &w(&seg.rows));
    seg.dst.len() as u32
}

/// The spacing of f32 at x ≥ 0 (x from f64): 2^(⌊log2 x⌋ − 23), 0 at 0.
fn ulp(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    let e = x.log2().floor();
    2f64.powf(e - 23.0)
}

fn hex(code: &[u8]) -> String {
    nvidia_ga104::sha256::digest(code)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

#[test]
fn t507a_v5_10_listing() {
    // today's mm_tc_v10_tn, rebuilt in session 490 from the changed source: the same bytes
    assert_eq!(
        hex(V10_TN.code),
        "73e5d19420cddb5b899aa606d8a8ccc93a20911653d893fc02512d471ee7ac56"
    );
    assert_eq!(hex(V10_TN.code), V10_TN.sha256);
    assert_eq!(
        hex(V10_TN_ADD.code),
        V10_TN_ADD.sha256,
        "the new program's SHA-256"
    );
    let add = include_str!("../../../tools/nak/out2/mm_tc_v10_tn_add.sm86.txt");
    let old = include_str!("../../../tools/nak/out2/mm_tc_v10_tn.sm86.txt");
    let count = |d: &str, s: &str| d.lines().filter(|l| l.contains(s)).count();
    assert_eq!(
        count(add, "hmma"),
        count(old, "hmma"),
        "V5-10: the same hmma"
    );
    assert_eq!(count(add, "hmma"), 32);
    assert_eq!(count(add, "ffma"), 0, "V5-10: no ffma");
    assert_eq!(count(add, ".local"), 0, "V5-10: no local memory");
    assert!(add.contains(&format!("Num GPRs: {}", V10_TN_ADD.registers)));
    assert_eq!(count(add, "st.global"), count(old, "st.global"));
    // every global store has before it (no other global store in between) a global load from the same address, and
    // stores the fadd.ftz of the loaded value
    let addr = |l: &str| -> String {
        let i = l.find('[').unwrap();
        let j = l[i..].find(']').unwrap();
        l[i..i + j + 1].to_string()
    };
    let mut stores = 0;
    let mut since: Vec<&str> = Vec::new();
    for l in add.lines() {
        if l.contains("st.global") {
            stores += 1;
            let at = addr(l);
            let stored = l
                .split(']')
                .nth(1)
                .unwrap()
                .split("//")
                .next()
                .unwrap()
                .trim();
            let load = since
                .iter()
                .rev()
                .find(|x| x.contains("ld.global") && addr(x) == at)
                .unwrap_or_else(|| panic!("V5-10: store {stores} without a load of C before it"));
            assert!(
                !load.contains(".constant"),
                "store {stores}: C read on the coherent path"
            );
            let loaded = load.split('=').next().unwrap().trim();
            let ok = since.iter().any(|x| {
                let t: Vec<&str> = x.split_whitespace().collect();
                t.len() >= 5
                    && t[0] == stored
                    && t[2] == "fadd.ftz"
                    && (t[3] == loaded || t[4] == loaded)
            });
            assert!(
                ok,
                "V5-10: store {stores}: {stored} is not fadd.ftz(_, {loaded})"
            );
            since.clear();
        } else {
            since.push(l);
        }
    }
    assert_eq!(stores, 64, "V5-10: 64 stores of C per thread");
}

#[test]
fn t507b_v5_11_to_14_symbol_table() {
    let len = (V * C) as usize;
    let mut sim = Sim::new();
    // S_e = Σ (|cap| + |s|) per element, in f64; the rows that get s in micro-batches 1..3.
    let mut s_abs = vec![0f64; len];
    let mut later = vec![false; V as usize];
    for mb in 0..N_MB {
        let segs = load(&mut sim, mb);
        if mb > 0 {
            for t in tokens(mb) {
                later[t as usize] = true;
            }
        }
        // measured terms: cap alone, s alone
        assert!(sim.cap(V10_TN, &args(CAP)));
        sim.put(SUMS, &vec![0.0; len]);
        assert!(sim.emb(SUMS, segs, Mode::Write));
        for (e, (a, b)) in sim
            .floats(CAP, len)
            .iter()
            .zip(sim.floats(SUMS, len))
            .enumerate()
        {
            s_abs[e] += f64::from(*a).abs() + f64::from(b).abs();
        }
        // today: cap-dW → g, emb_back adds into g; 0: acc = g; 1–2: acc = acc + g; 3: g = acc + g
        assert!(sim.cap(V10_TN, &args(G)));
        assert!(sim.emb(G, segs, Mode::Add));
        match mb {
            0 => {
                let g = sim.bits(G, len);
                let raw: Vec<u8> = g.iter().flat_map(|x| x.to_le_bytes()).collect();
                sim.cp.mem.write(ACC, &raw);
            }
            1 | 2 => assert!(sim.vadd(ACC, G, ACC, V * C)),
            _ => assert!(sim.vadd(ACC, G, G, V * C)),
        }
        // new: 0: today's cap-dW into acc; 1–3: mm_tc_v10_tn_add into acc; then emb_back adds into acc
        let p = if mb == 0 { V10_TN } else { V10_TN_ADD };
        assert!(sim.cap(p, &args(ACC_NEW)), "micro-batch {mb}");
        assert!(sim.emb(ACC_NEW, segs, Mode::Add));
    }
    let today = sim.floats(G, len);
    let new = sim.floats(ACC_NEW, len);
    let c = C as usize;
    // V5-11: rows without a symbol in 1..3 → bit for bit
    let mut same_rows = 0;
    for (row, _) in later.iter().enumerate().filter(|(_, l)| !**l) {
        same_rows += 1;
        for k in 0..c {
            let e = row * c + k;
            assert_eq!(
                today[e].to_bits(),
                new[e].to_bits(),
                "V5-11: row {row} col {k}"
            );
        }
    }
    // the edges really were edges: column 0 (cap = 0) of a row never touched is zero, column 2 of a touched row ~1e7
    assert!(same_rows >= 384 && (0..V as usize).any(|r| later[r]));
    assert!(today[700 * c].abs() == 0.0, "column 0 untouched: cap = ±0");
    let r1 = (0..V as usize).find(|r| later[*r]).unwrap();
    assert!(today[r1 * c + 2].abs() > 1e6, "column 2: s around 1e7");
    // V5-12 … V5-14 on the touched rows
    let (mut n, mut over_safe, mut over_rule, mut nonzero, mut within_res) = (0, 0, 0, 0, 0);
    let mut worst_ulp_s = 0f64;
    let mut worst_at = (0, 0);
    for row in (0..V as usize).filter(|r| later[*r]) {
        for k in 0..c {
            let e = row * c + k;
            n += 1;
            let d = (f64::from(today[e]) - f64::from(new[e])).abs();
            if d != 0.0 {
                nonzero += 1;
            }
            let us = ulp(s_abs[e]);
            if us > 0.0 && d / us > worst_ulp_s {
                worst_ulp_s = d / us;
                worst_at = (row, k);
            }
            if d > 2.0 * us {
                over_rule += 1;
            }
            if d > 16.0 * U * s_abs[e] {
                over_safe += 1;
            }
            if d <= 2.0 * ulp(f64::from(today[e]).abs()) {
                within_res += 1;
            }
        }
    }
    eprintln!(
        "T507b: {n} elements on touched rows; Δ ≠ 0: {nonzero}; worst |Δ| / ulp(S) = {worst_ulp_s:.3} at {worst_at:?}; \
         over 2 ulp(S): {over_rule}; over 16u·S: {over_safe}; within 2 ulp(result): {within_res} ({:.4} %)",
        100.0 * within_res as f64 / n as f64
    );
    assert_eq!(over_rule, 0, "V5-12: |Δ| ≤ 2 ulp(S_e) on every element");
    assert_eq!(over_safe, 0, "V5-13: |Δ| ≤ 16·2^-24·S_e");
    assert!(nonzero > 0, "V5-13: the new order was reached");
    // V5-14 is for information only (it does not stop the step): the verdict is written in the note, not asserted.
    // Session 490: 96.12 % < 99 % → NU (the cancellations make the result smaller than the terms).
    assert!(within_res <= n);
}

#[test]
fn t507c_v5_15_refusals() {
    let len = (V * C) as usize;
    let mut sim = Sim::new();
    load(&mut sim, 1);
    // library: BIAS, C misaligned, C over A / B, another layout → refused
    let mut a = args(ACC_NEW);
    a.flags = tc::TA | tc::BIAS;
    a.bias = SUMS;
    assert!(!fits_tn_add(&a) && cbuf_tn_add(&a).is_err(), "BIAS");
    let mut a = args(ACC_NEW + 2);
    assert!(!fits_tn_add(&a), "C misaligned");
    a.c = DL16 + 64;
    assert!(!fits_tn_add(&a), "C over A");
    a.c = HF16 - 4;
    assert!(!fits_tn_add(&a), "C over B (last element)");
    a.c = HF16 - 4 * u64::from(V * C);
    assert!(fits_tn_add(&a), "C just below B: apart");
    let mut a = args(ACC_NEW);
    a.flags = tc::TB;
    assert!(!fits_tn_add(&a), "another layout");
    assert!(fits_tn_add(&args(ACC_NEW)));
    // the add program is not one of today's six (layout / pick_layout never return it), its code differs
    assert_eq!(v10::layout(&V10_TN_ADD), None);
    assert!(!v10::PROGRAMS_ALL.contains(&V10_TN_ADD));
    assert_ne!(V10_TN_ADD.code, V10_TN.code);
    assert_ne!(V10_TN_ADD.sha256, V10_TN.sha256);
    // the model: BIAS and C over A refused, nothing written (a cbuf built by hand, past the library's check)
    let sentinel = vec![-12345.0f32; len];
    // map the bytes past A that a C placed over A would cover (A itself is left as it is)
    let a_end = DL16 + 2 * u64::from(T * V);
    sim.put(
        a_end,
        &vec![0.0; (0x100 + 4 * len as u64 - 2 * u64::from(T * V)) as usize / 4 + 64],
    );
    for (what, c_va, flags) in [
        ("BIAS", ACC_NEW, tc::TA | tc::BIAS),
        ("C over A", DL16 + 0x100, tc::TA),
    ] {
        sim.put(ACC_NEW, &sentinel);
        let mut a = args(c_va);
        a.flags = flags;
        a.bias = if flags & tc::BIAS != 0 { SUMS } else { 0 };
        let before = sim.bits(c_va, len);
        let cb = a.cbuf().unwrap();
        let ok = sim.launch(
            P_ADD,
            V10_TN_ADD.registers,
            &V10_TN_ADD.shared(),
            &cb,
            V10_TN_ADD.grid(&a),
            V10_TN_ADD.block(),
        );
        assert!(!ok, "V5-15: model refuses {what}");
        assert_eq!(sim.bits(c_va, len), before, "{what}: nothing written");
    }
    // today's model of mm_tc_v10_tn is unchanged: with the add program's arguments it writes (does not add)
    sim.put(ACC_NEW, &vec![1.0; len]);
    assert!(sim.cap(V10_TN, &args(ACC_NEW)));
    let w = sim.floats(ACC_NEW, len);
    sim.put(CAP, &vec![0.0; len]);
    assert!(sim.cap(V10_TN_ADD, &args(CAP)));
    assert_eq!(
        sim.bits(CAP, len),
        w.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "0 + v = v: the add program on zeros = today's"
    );
}

#[test]
fn t507d_v5_16_calc_513() {
    // #513: 98 032 128 parameters; the tied table 16 384 × 768; 48 8-bit dW products = 84 934 656.
    let params: u64 = 98_032_128;
    let table: u64 = 16_384 * 768;
    assert_eq!(table, 12_582_912);
    let extra = tn_add_read_bytes(16_384, 768);
    assert_eq!(
        extra, 50_331_648,
        "V5-16: bytes read in addition per micro-batch"
    );
    let mib = |b: u64| b as f64 / (1024.0 * 1024.0);
    let g = 4 * params;
    let b_saving = mib(g);
    let a_saving = mib(g - 4 * table);
    eprintln!(
        "T507d: g = {b_saving:.2} MiB (variant B saves it all); variant A keeps the table: saves {a_saving:.2} MiB"
    );
    assert!((b_saving - 373.97).abs() < 0.01);
    assert!((a_saving - 325.97).abs() < 0.01);
    // cap-dW at #513 lot 6 fits the add program (t = 3 072 tokens; A, B, C apart)
    let a = tc::Args {
        a: 0x1_0000_0000,
        b: 0x2_0000_0000,
        c: 0x3_0000_0000,
        bias: 0,
        m: 16_384,
        n: 768,
        k: 3_072,
        flags: tc::TA,
    };
    assert!(fits_tn_add(&a));
    assert_eq!(
        V10_TN_ADD.grid(&a),
        V10_TN.grid(&a),
        "the same grid, no extra launch"
    );
}
