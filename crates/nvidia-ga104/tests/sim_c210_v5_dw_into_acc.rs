//! T506 — C-210 VITEZA nr. 5 step (2) (`docs/C-210_V5_ADUNAREA_IN_COADA.md` §2, predictions V5-6…V5-9 written before
//! the code, commit `9d254af`): the 8-bit dW products added straight into the accumulator with today's
//! `mm_s8_v9n_nt_rs_res` run with `res = C = acc` — no new program. (a) V5-6 on the NAK listing; (b) V5-7 SIMULARE:
//! n = 4 micro-batches into `acc` = today's `rs` → `g` + `vadd`, bit for bit; (c) V5-8 the refusals; (d) V5-9 CALCUL on
//! #513. Nothing here runs on the RTX 3070 Ti.

use gpu_sim::cmdproc::{
    CommandProcessor, MM_S8_V9N_RS_NEEDS, MM_S8_V9N_TAIL_NEEDS, Needs, mm_s8_v9n_nt_rs_on_cpu,
    mm_s8_v9n_nt_rs_res_acc_on_cpu, mm_s8_v9n_nt_rs_res_on_cpu, vadd_on_cpu,
};
use nvidia_ga104::colsum_tab::SumInto;
use nvidia_ga104::kronos_layer::VADD;
use nvidia_ga104::mm_s8_v9::{
    self as s9, Program, RsArgs, TAIL_AT, V9N_NT_RS, V9N_NT_RS_RES, cbuf_rs_add, dw_into,
    fits_rs_add,
};
use nvidia_ga104::mm_tc as tc;
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::q8_step as p8;
use nvidia_ga104::qmd::{ComputeQmd, SM_CONFIG_STEP_100K, SharedMemory};
use nvidia_rm570::regs::clc7c0 as c;

const P_RS: u64 = 0x10_0000;
const P_RES: u64 = 0x14_0000;
const P_VADD: u64 = 0x18_0000;
const CBUF: u64 = 0x20_0000;
const SEM: u64 = 0x30_0000;
const QMD: u64 = 0x31_0000;
const PUSH: u64 = 0x32_0000;
const QA: u64 = 0x100_0000;
const QB: u64 = 0x200_0000;
const SA: u64 = 0x300_0000;
const SB: u64 = 0x310_0000;
/// Today's `g`, today's `acc`, and the new path's accumulator.
const G: u64 = 0x400_0000;
const ACC: u64 = 0x500_0000;
const ACC_NEW: u64 = 0x600_0000;
const SENTINEL: f32 = -12345.0;
const K: u32 = 64;
/// The four dW products of one layer at 1/6 of #513 (m × n = n_out × k_in): qkv, out, fc, proj.
const SHAPES: [(u32, u32); 4] = [(384, 128), (128, 128), (512, 128), (128, 512)];

struct Sim {
    cp: CommandProcessor,
    launches: u32,
}

impl Sim {
    fn new() -> Sim {
        Sim::with_res_model(mm_s8_v9n_nt_rs_res_acc_on_cpu)
    }

    /// `res_model`: the model registered for `mm_s8_v9n_nt_rs_res` (the step's, or today's strict one).
    fn with_res_model(res_model: gpu_sim::cmdproc::ProgramFn) -> Sim {
        let mut cp = CommandProcessor::new();
        cp.register_program_with_needs(V9N_NT_RS.code, mm_s8_v9n_nt_rs_on_cpu, MM_S8_V9N_RS_NEEDS);
        cp.register_program_with_needs(V9N_NT_RS_RES.code, res_model, MM_S8_V9N_TAIL_NEEDS);
        cp.register_program_with_needs(VADD, vadd_on_cpu, Needs::default());
        cp.mem.write(P_RS, V9N_NT_RS.code);
        cp.mem.write(P_RES, V9N_NT_RS_RES.code);
        cp.mem.write(P_VADD, VADD);
        Sim { cp, launches: 0 }
    }

    fn put(&mut self, va: u64, v: &[f32]) {
        self.cp.mem.write_f32s(va, v);
    }

    fn get(&self, va: u64, n: usize) -> Vec<u32> {
        let mut raw = vec![0u8; 4 * n];
        self.cp.mem.read(va, &mut raw).unwrap();
        raw.chunks(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
            .collect()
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

    fn run(&mut self, p: Program, cb: &[u8; s9::CBUF_BYTES], a: &RsArgs) -> bool {
        let va = if p.code == V9N_NT_RS.code {
            P_RS
        } else {
            P_RES
        };
        self.launch(va, p.registers, &p.shared(), cb, p.grid(&a.mm), p.block())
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

fn args(m: u32, n: u32, k: u32, c: u64) -> RsArgs {
    RsArgs {
        mm: tc::Args {
            a: QA,
            b: QB,
            c,
            bias: 0,
            m,
            n,
            k,
            flags: tc::TB,
        },
        sa: SA,
        sb: SB,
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
    fn i8(&mut self) -> u8 {
        (self.next() >> 32) as u8
    }
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

/// One micro-batch's int8 operands and scales, with edge rows: row 0 → ±3·10³⁸ (four of them overflow to ±∞), row 1 →
/// a subnormal scale (flushed: ±0), row 2 → all zero (+0), row 3 → around 10⁷.
fn load(sim: &mut Sim, m: u32, n: u32, mb: u64) {
    let mut r = Rng(0x9e37_79b9_7f4a_7c15 ^ ((mb + 1) * 0x1000_0001) ^ u64::from(m * 7 + n));
    let (mu, nu, ku) = (m as usize, n as usize, K as usize);
    let mut qa: Vec<u8> = (0..mu * ku).map(|_| r.i8()).collect();
    for x in &mut qa[..ku] {
        *x = 127;
    }
    for x in &mut qa[2 * ku..3 * ku] {
        *x = 0;
    }
    let qb: Vec<u8> = (0..nu * ku)
        .map(|i| if i % ku == 0 { 127 } else { r.i8() })
        .collect();
    let mut sa: Vec<f32> = (0..mu).map(|_| 1e-4 * (1.5 + r.unit())).collect();
    sa[1] = f32::from_bits(5 + mb as u32);
    sa[3] = 10.0;
    let mut sb: Vec<f32> = (0..nu).map(|_| 1e-3 * (1.5 + r.unit())).collect();
    // row 0: p ≈ 127 · Σ qb ≈ up to 1e6; sa[0] · sb[0] chosen so that y[0, 0] ≈ 3e38 (QB row 0 starts at 127)
    let p00: i64 = (0..ku).map(|k| 127 * i64::from(qb[k] as i8)).sum();
    sa[0] = 3.0e38 / (p00.unsigned_abs().max(1) as f32);
    sb[0] = if p00 < 0 { -1.0 } else { 1.0 };
    sim.cp.mem.write(QA, &qa);
    sim.cp.mem.write(QB, &qb);
    sim.put(SA, &sa);
    sim.put(SB, &sb);
}

#[test]
fn t506a_v5_6_listing() {
    for (p, sha) in [
        (
            V9N_NT_RS_RES,
            "c55daace4a4daeaa4b24e34872c1f7b7b514bba0caed8c5fd8459218b3ada63f",
        ),
        (
            V9N_NT_RS,
            "4671a8ce5d2e25da49fb815c971cc1d41b55bcb03ef9e9555c55131c934fbb44",
        ),
    ] {
        let got: String = nvidia_ga104::sha256::digest(p.code)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(got, sha, "{}: the program of today, unchanged", p.name);
        assert_eq!(p.sha256, sha);
    }
    let dump = include_str!("../../../tools/nak/out2/mm_s8_v9n_nt_rs_res.sm86.txt");
    let rs = include_str!("../../../tools/nak/out2/mm_s8_v9n_nt_rs.sm86.txt");
    assert!(!dump.contains("ffma") && !dump.contains("ld.local") && !dump.contains("st.local"));
    let count = |d: &str, s: &str| d.lines().filter(|l| l.contains(s)).count();
    assert_eq!(
        count(dump, "fmul.ftz"),
        128,
        "V5-6: y = the same multiplies"
    );
    assert_eq!(count(rs, "fmul.ftz"), 128);
    assert_eq!(count(dump, "i2f.f32.i32.re"), count(rs, "i2f.f32.i32.re"));
    // res' base: the uniform register pair loaded from c[0x0][+0x740] / +0x744, not written again after that.
    let lines: Vec<&str> = dump.lines().collect();
    let at = lines
        .iter()
        .position(|l| l.contains("c[0x0][+0x740]"))
        .expect("res read from 0x740");
    let ur = lines[at].split_whitespace().next().unwrap().to_string(); // e.g. "ur8"
    let n: u32 = ur[2..].parse().unwrap();
    let hi = format!("ur{} ", n + 1);
    let lo = format!("{ur} ");
    for (i, l) in lines.iter().enumerate().skip(at + 1) {
        let t = l.trim_start();
        let defines = |r: &str| t.starts_with(r) && t.contains('=');
        assert!(!defines(&lo), "line {i}: {ur} written again");
        assert!(
            !defines(&hi) || l.contains("c[0x0][+0x744]"),
            "line {i}: ur{} written again",
            n + 1
        );
    }
    assert!(
        lines[..at].iter().all(|l| !l.contains("st.global")),
        "no store before res' base"
    );
    let res_base = format!("+{ur}..");
    // Walk the listing: every global store of C must follow, with no other global store in between, a 16-byte load from
    // res with the same offset registers, and store the fadd.ftz of that loaded value.
    let off = |l: &str| -> String {
        let i = l.find('[').unwrap();
        let j = l[i..].find('+').unwrap();
        l[i + 1..i + j].to_string()
    };
    let first_reg = |s: &str| -> String { s.split("..").next().unwrap().trim().to_string() };
    let mut stores = 0;
    let mut since_store: Vec<&str> = Vec::new();
    for l in &lines {
        if l.contains("st.global") {
            stores += 1;
            let o = off(l);
            let stored = first_reg(l.split(']').nth(1).unwrap().split("//").next().unwrap());
            let load = since_store
                .iter()
                .rev()
                .find(|x| x.contains("ld.global.a64.constant.b128") && x.contains(&res_base))
                .unwrap_or_else(|| panic!("V5-6: store {stores} without a res load before it"));
            assert_eq!(
                off(load),
                o,
                "V5-6: store {stores}: res read at another offset"
            );
            let loaded = first_reg(load.split('=').next().unwrap());
            let add = since_store
                .iter()
                .find(|x| {
                    let t: Vec<&str> = x.split_whitespace().collect();
                    t.len() >= 5 && t[0] == stored && t[2] == "fadd.ftz" && t[4] == loaded
                })
                .is_some();
            assert!(
                add,
                "V5-6: store {stores}: {stored} is not fadd.ftz(_, {loaded})"
            );
            since_store.clear();
        } else {
            since_store.push(l);
        }
    }
    assert_eq!(stores, 16, "V5-6: 16 global stores of C");
}

#[test]
fn t506b_v5_7_four_micro_batches_into_acc() {
    for &(m, n) in &SHAPES {
        let mn = (m * n) as usize;
        let mut sim = Sim::new();
        for area in [G, ACC, ACC_NEW] {
            sim.put(area, &vec![SENTINEL; mn + 16]);
        }
        for mb in 0..4u64 {
            load(&mut sim, m, n, mb);
            // Today: rs → g; mb 0: acc = g; 1–2: acc = acc + g; 3: g = acc + g.
            let a = args(m, n, K, G);
            let cb = s9::cbuf_rs(&V9N_NT_RS, &a).unwrap();
            assert!(sim.run(V9N_NT_RS, &cb, &a));
            match mb {
                0 => {
                    let g: Vec<f32> = sim.get(G, mn).into_iter().map(f32::from_bits).collect();
                    sim.put(ACC, &g);
                }
                1 | 2 => assert!(sim.vadd(ACC, G, ACC, mn as u32)),
                _ => assert!(sim.vadd(ACC, G, G, mn as u32)),
            }
            // New: straight into the accumulator; mb 0 writes, 1–3 add (res = C = acc).
            let into = if mb == 0 {
                SumInto::Write
            } else {
                SumInto::Add
            };
            let a = args(m, n, K, ACC_NEW);
            let (p, cb) = dw_into(&a, into).unwrap();
            assert_eq!(
                p.name,
                if mb == 0 {
                    "mm_s8_v9n_nt_rs"
                } else {
                    "mm_s8_v9n_nt_rs_res"
                }
            );
            assert!(sim.run(p, &cb, &a), "{m}x{n} mb {mb}");
        }
        let (old, new) = (sim.get(G, mn), sim.get(ACC_NEW, mn));
        for (i, (x, y)) in old.iter().zip(&new).enumerate() {
            assert_eq!(x, y, "V5-7: {m}x{n} element {i}");
        }
        // Nothing written past the matrix.
        assert!(
            sim.get(ACC_NEW + 4 * mn as u64, 16)
                .iter()
                .all(|&x| f32::from_bits(x) == SENTINEL)
        );
        // The edges were edges: four ±3e38 → ±inf; the subnormal scale row → ±0; the zero row → +0.
        assert!(
            f32::from_bits(new[0]).is_infinite(),
            "{m}x{n}: {}",
            f32::from_bits(new[0])
        );
        let nu = n as usize;
        assert!(new[nu..2 * nu].iter().all(|&x| f32::from_bits(x) == 0.0));
        assert!(
            new[2 * nu..3 * nu]
                .iter()
                .all(|&x| f32::from_bits(x) == 0.0)
        );
        assert!(
            new[3 * nu..4 * nu]
                .iter()
                .any(|&x| f32::from_bits(x).abs() > 1e5)
        );
        // And the new path really added: micro-batch 3 alone differs.
        let mut one = Sim::new();
        load(&mut one, m, n, 3);
        let a = args(m, n, K, G);
        assert!(one.run(V9N_NT_RS, &s9::cbuf_rs(&V9N_NT_RS, &a).unwrap(), &a));
        assert_ne!(one.get(G, mn), new, "{m}x{n}: not a copy of micro-batch 3");
    }
}

#[test]
fn t506c_v5_8_refusals_write_nothing() {
    let (m, n) = SHAPES[0];
    let mn = (m * n) as usize;
    let good = args(m, n, K, ACC_NEW);
    assert!(fits_rs_add(&good));
    // The library: acc misaligned, BIAS set, K too large, acc over A.
    let mut mis = good;
    mis.mm.c += 4;
    let mut bias = good;
    bias.mm.flags = tc::TB | tc::BIAS;
    bias.mm.bias = 0x380_0000;
    let mut big_k = good;
    big_k.mm.k = (gpu_compute::q8_step::MAX_K as u32).div_ceil(64) * 64 + 64;
    let mut over_a = good;
    over_a.mm.c = QA + 16;
    for bad in [mis, bias, big_k, over_a] {
        assert!(cbuf_rs_add(&bad).is_none(), "{bad:?}");
        assert!(dw_into(&bad, SumInto::Add).is_none());
        assert!(dw_into(&bad, SumInto::Write).is_none());
    }
    // Today's contract stays: cbuf_tail refuses res = C.
    let t = s9::TailArgs {
        rs: good,
        tail: s9::Tail::Res,
        mat: good.mm.c,
    };
    assert!(
        s9::cbuf_tail(&t).is_none(),
        "the old contract is not widened"
    );
    // The model: res = C + 16 (a partial overlap) and res over QA are refused, nothing written.
    let mut sim = Sim::new();
    sim.put(ACC_NEW, &vec![SENTINEL; mn + 16]);
    load(&mut sim, m, n, 0);
    let cb = cbuf_rs_add(&good).unwrap();
    for res in [ACC_NEW + 16, QA] {
        let mut bad = cb;
        bad[TAIL_AT..TAIL_AT + 8].copy_from_slice(&res.to_le_bytes());
        assert!(
            !sim.run(V9N_NT_RS_RES, &bad, &good),
            "res {res:#x} accepted"
        );
    }
    assert!(
        sim.get(ACC_NEW, mn + 16)
            .iter()
            .all(|&x| f32::from_bits(x) == SENTINEL),
        "a refused launch wrote"
    );
    // The same product with res exactly at C is accepted.
    assert!(sim.run(V9N_NT_RS_RES, &cb, &good));
    // Today's strict model (T327d, the contract of cbuf_tail) still refuses res = C, nothing written.
    let mut strict = Sim::with_res_model(mm_s8_v9n_nt_rs_res_on_cpu);
    strict.put(ACC_NEW, &vec![SENTINEL; mn + 16]);
    load(&mut strict, m, n, 0);
    assert!(!strict.run(V9N_NT_RS_RES, &cb, &good));
    assert!(
        strict
            .get(ACC_NEW, mn)
            .iter()
            .all(|&x| f32::from_bits(x) == SENTINEL)
    );
}

#[test]
fn t506d_v5_9_513_extra_reads() {
    // #513 lot 6: t = 3 072 tokens; per layer the dW of qkv (2 304 × 768), out (768 × 768), fc (3 072 × 768),
    // proj (768 × 3 072); 12 layers → 48 products.
    let t = 3072u32;
    let mut params = 0u64;
    let mut products = 0;
    let mut c = 0x1_0000_0000u64;
    for _ in 0..12 {
        for (m, n) in [(2304u32, 768u32), (768, 768), (3072, 768), (768, 3072)] {
            let a = RsArgs {
                mm: tc::Args {
                    a: 0x1000_0000,
                    b: 0x2000_0000,
                    c,
                    bias: 0,
                    m,
                    n,
                    k: t,
                    flags: tc::TB,
                },
                sa: 0x3000_0000,
                sb: 0x3100_0000,
            };
            assert!(fits_rs_add(&a), "{m} x {n} x {t}");
            let (p, _) = dw_into(&a, SumInto::Add).unwrap();
            assert_eq!(p.code, V9N_NT_RS_RES.code, "no new program");
            assert_eq!(
                p.grid(&a.mm),
                V9N_NT_RS.grid(&a.mm),
                "the same launch shape"
            );
            params += u64::from(m) * u64::from(n);
            products += 1;
            c += 4 * u64::from(m) * u64::from(n);
        }
    }
    assert_eq!(products, 48);
    assert_eq!(params, 84_934_656);
    assert_eq!(
        4 * params,
        339_738_624,
        "V5-9: B read in more per micro-batch 1 … n−1"
    );
    assert!(params < 98_032_128);
}
