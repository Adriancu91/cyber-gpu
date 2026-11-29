//! T322 (C-169 I3, `docs/C-169_I3_MM_S8_V9.md`), SIMULARE + CALCUL: the int8 matmul on the v9 skeleton
//! (`tools/nak/mm_s8_v9.comp` → `mm_s8_v9_nt` / `mm_s8_v9n_nt`, second NAK tool, Mesa 26.3.1) launched through our
//! pushbuffer + QMD in the command-processor model; the "program" runs on the CPU (`mm_s8_v9*_nt_on_cpu`). Integer sums
//! do not depend on the order, so C is judged **bit for bit** against `gpu_compute::mma_s8::mm_s8_ref`. The listing
//! checks (a) count the NAK dump. Nothing here runs on the RTX 3070 Ti.

use gpu_compute::mma_s8::{ProductS8, mm_s8_ref};
use gpu_sim::cmdproc::{
    CommandProcessor, MM_S8_V9_NEEDS, MM_S8_V9N_NEEDS, mm_s8_v9_nt_on_cpu, mm_s8_v9n_nt_on_cpu,
};
use nvidia_ga104::mm_s8_v9::{self as s9, Program, V9_NT, V9N_NT};
use nvidia_ga104::mm_tc as tc;
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::qmd::{ComputeQmd, SM_CONFIG_STEP_100K};
use nvidia_rm570::regs::clc7c0 as c;

const PROG: u64 = 0x10_0000;
const CBUF: u64 = 0x20_0000;
const SEM: u64 = 0x30_0000;
const A: u64 = 0x100_0000;
const B: u64 = 0x200_0000;
const BIAS: u64 = 0x2f0_0000;
const C: u64 = 0x300_0000;
const QMD: u64 = 0x70_0000;
const PUSH: u64 = 0x71_0000;
/// What C holds before a launch, so an element nobody wrote cannot pass.
const UNWRITTEN: i32 = 0x7fff_fff7;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    fn i8s(&mut self, n: usize) -> Vec<i8> {
        (0..n).map(|_| self.next() as u8 as i8).collect()
    }
    fn bias(&mut self, n: usize) -> Vec<i32> {
        (0..n)
            .map(|_| (self.next() % (1 << 21)) as i32 - (1 << 20))
            .collect()
    }
}

fn args(p: &ProductS8<'_>) -> tc::Args {
    tc::Args {
        a: A,
        b: B,
        c: C,
        bias: if p.flags & tc::BIAS != 0 { BIAS } else { 0 },
        m: p.m as u32,
        n: p.n as u32,
        k: p.k as u32,
        flags: p.flags,
    }
}

fn bytes_i8(v: &[i8]) -> Vec<u8> {
    v.iter().map(|x| *x as u8).collect()
}

fn bytes_i32(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// One launch of `prog` with these constants / grid / block, at the 100 KiB step; `Ok(C)` or the processor's refusal.
/// Checks the guard after C and that a refused launch wrote nothing.
fn run_with(
    prog: &Program,
    p: &ProductS8<'_>,
    cb: &[u8],
    grid: [u32; 3],
    block: [u32; 3],
) -> Result<Vec<i32>, gpu_core::error::GpuError> {
    let mut cp = CommandProcessor::new();
    if prog.narrow {
        cp.register_program_with_needs(prog.code, mm_s8_v9n_nt_on_cpu, MM_S8_V9N_NEEDS);
    } else {
        cp.register_program_with_needs(prog.code, mm_s8_v9_nt_on_cpu, MM_S8_V9_NEEDS);
    }
    cp.mem.write(PROG, prog.code);
    cp.mem.write(CBUF, cb);
    cp.mem.write(A, &bytes_i8(&p.a[..p.m * p.k]));
    cp.mem.write(B, &bytes_i8(&p.b[..p.k * p.n]));
    if let Some(bias) = p.bias {
        cp.mem.write(BIAS, &bytes_i32(bias));
    }
    cp.mem
        .write(C, &bytes_i32(&vec![UNWRITTEN; p.m * p.n + 16]));
    cp.mem.write_u32(SEM, 0);
    let q = ComputeQmd {
        program_va: PROG,
        registers: prog.registers,
        cbuf0_va: CBUF,
        cbuf0_size: s9::CBUF_BYTES as u32,
        grid,
        block,
        release: Some((SEM, 1)),
    };
    cp.mem.write(
        QMD,
        &q.to_bytes_with_sm_config_ga10x(&prog.shared(), SM_CONFIG_STEP_100K)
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
    cp.mem.write(PUSH, &raw);
    let e = push::gpfifo_entry(PUSH, n as u32, false).unwrap();
    let res = cp.run_gpfifo(&[(e.entry0, e.entry1)]);
    let mut out = vec![0u8; 4 * (p.m * p.n + 16)];
    cp.mem.read(C, &mut out).unwrap();
    let got: Vec<i32> = out
        .chunks(4)
        .map(|w| i32::from_le_bytes(w.try_into().unwrap()))
        .collect();
    assert!(
        got[p.m * p.n..].iter().all(|&x| x == UNWRITTEN),
        "wrote after C"
    );
    if res.is_err() {
        assert!(
            got.iter().all(|&x| x == UNWRITTEN),
            "a refused launch wrote C"
        );
    }
    res?;
    assert_eq!(cp.mem.read_u32(SEM).unwrap(), 1);
    Ok(got[..p.m * p.n].to_vec())
}

fn exact(what: &str, prog: &Program, p: &ProductS8<'_>) {
    let a = args(p);
    assert!(s9::fits(prog, &a), "{what}: does not fit {}", prog.name);
    let want = mm_s8_ref(p).unwrap_or_else(|| panic!("{what}: the oracle refuses (overflow?)"));
    let got = run_with(
        prog,
        p,
        &s9::cbuf(prog, &a).unwrap(),
        prog.grid(&a),
        prog.block(),
    )
    .unwrap();
    assert!(!got.contains(&UNWRITTEN), "{what}: C not written");
    assert_eq!(got, want, "{what}: {} != oracle", prog.name);
}

/// The K loop of a NAK dump: the block with the tensor instructions, the latch after it and the header that branches
/// into it. Returns (instructions, register moves, imma, ldsm, 128-bit global loads, 128-bit shared stores, conversions).
fn loop_counts(txt: &str) -> [usize; 7] {
    let mut blocks: Vec<(String, Vec<&str>)> = Vec::new();
    let mut open = false;
    for l in txt.lines() {
        if l.starts_with("block") {
            blocks.push((l.to_string(), Vec::new()));
            open = true;
        } else if l.starts_with('}') || !l.starts_with(' ') {
            // the end of a block, or the summary / encoded words after the last one
            open = false;
        } else if open && let Some(b) = blocks.last_mut() {
            b.1.push(l);
        }
    }
    let body = blocks
        .iter()
        .position(|b| b.1.iter().any(|x| x.contains("imma")))
        .expect("no imma");
    let latch_name = blocks[body + 1]
        .0
        .split_whitespace()
        .nth(1)
        .unwrap()
        .to_string();
    let mut lines: Vec<&str> = blocks[body].1.clone();
    lines.extend(blocks[body + 1].1.iter());
    for b in &blocks {
        if b.0.contains(&format!(", {latch_name}]")) {
            lines.extend(b.1.iter());
        }
    }
    let n = |pat: &str| lines.iter().filter(|x| x.contains(pat)).count();
    [
        lines.len(),
        n("= mov "),
        n("imma.m16n8k32"),
        n("ldsm"),
        n("ld.global.a64.constant.b128"),
        n("st.shared.strong.cta.b128"),
        n("f2fp") + n("i2f") + n("f2i"),
    ]
}

const TXT_W: &str = include_str!("../../../tools/nak/out2/mm_s8_v9_nt.sm86.txt");
const TXT_N: &str = include_str!("../../../tools/nak/out2/mm_s8_v9n_nt.sm86.txt");

/// J1–J4 (CALCUL, the listing).
#[test]
fn t322a_listing() {
    for (prog, txt) in [(&V9N_NT, TXT_N), (&V9_NT, TXT_W)] {
        assert!(
            txt.contains(&format!("Num GPRs: {}", prog.registers)),
            "{}",
            prog.name
        );
        assert!(
            txt.contains(&format!("Shared size: {}", prog.shared().bytes)),
            "{}",
            prog.name
        );
        assert!(!txt.contains("hmma"), "{}", prog.name);
        assert!(
            !txt.contains("ldl") && !txt.contains("stl"),
            "{}: spills",
            prog.name
        );
        assert!(
            txt.contains("c[0x0][+0x700]"),
            "{}: push constants",
            prog.name
        );
        assert!(txt.contains("Spills to reg: 0"), "{}", prog.name);
        let [ins, mov, imma, ldsm, ldg, sts, cvt] = loop_counts(txt);
        eprintln!(
            "T322a {}: loop {ins} instructions, {mov} moves, {imma} imma, {ldsm} ldsm, {ldg} ldg.128, {sts} sts.128, {cvt} cvt",
            prog.name
        );
        // J2 / J3: 32 imma, 16 ldsm (8 x2 for B + 8 x4 for A), loads and stores of 16 bytes, no conversion
        assert_eq!(imma, 32, "{}", prog.name);
        assert_eq!(ldsm, 16, "{}", prog.name);
        assert_eq!(
            (ldg, sts),
            if prog.narrow { (6, 6) } else { (4, 4) },
            "{}",
            prog.name
        );
        assert_eq!(cvt, 0, "{}", prog.name);
        if prog.narrow {
            // the clean loop (session 309): ~142 instructions per slice of 64
            assert!(ins <= 160 && mov <= 32, "{}: {ins} / {mov}", prog.name);
        } else {
            // the recorded flaw of the wide program on NAK 26.3.1: every accumulator cycled through one register group
            assert!(
                mov > 300,
                "{}: {mov} — the listing changed, re-read it",
                prog.name
            );
        }
    }
    let ldsm_w = TXT_N
        .lines()
        .filter(|l| l.contains("ldsm.16.m8n8.x4"))
        .count();
    assert_eq!(ldsm_w, 8, "A fragments: 8 ldsm.x4 per slice");
}

/// J5 (SIMULARE): bit for bit on small aligned shapes, with and without BIAS, both programs.
#[test]
fn t322b_small_shapes_bit_exact() {
    let mut g = Lcg(0x3220_c169_0309);
    for (m, n, k) in [
        (128usize, 128usize, 64usize),
        (128, 256, 128),
        (256, 128, 192),
        (384, 384, 64),
    ] {
        let a = g.i8s(m * k);
        let b = g.i8s(n * k);
        let bias = g.bias(n);
        for prog in [&V9N_NT, &V9_NT] {
            for flags in [tc::TB, tc::TB | tc::BIAS] {
                let p = ProductS8 {
                    a: &a,
                    b: &b,
                    bias: (flags & tc::BIAS != 0).then_some(&bias[..]),
                    m,
                    n,
                    k,
                    flags,
                };
                exact(&format!("{m}x{n}x{k} flags {flags}"), prog, &p);
            }
        }
    }
    // a narrow-only width (n % 128 = 64)
    let (m, n, k) = (128usize, 192usize, 128usize);
    let a = g.i8s(m * k);
    let b = g.i8s(n * k);
    let p = ProductS8 {
        a: &a,
        b: &b,
        bias: None,
        m,
        n,
        k,
        flags: tc::TB,
    };
    exact("128x192x128 narrow", &V9N_NT, &p);
    assert!(!s9::fits(&V9_NT, &args(&p)));
}

/// J5: the extremes on the largest K of the I2 forms (6 144): all −128 × −128 and −128 × 127, bias ±2²⁰ — fits in i32.
#[test]
fn t322c_extremes_on_k_6144() {
    let (m, n, k) = (128usize, 128usize, 6_144usize);
    let neg = vec![-128i8; m * k];
    let negb = vec![-128i8; n * k];
    let pos = vec![127i8; n * k];
    let bias: Vec<i32> = (0..n)
        .map(|i| if i % 2 == 0 { 1 << 20 } else { -(1 << 20) })
        .collect();
    for (b, each) in [(&negb, 6_144 * 16_384i64), (&pos, -6_144 * 16_256i64)] {
        let p = ProductS8 {
            a: &neg,
            b,
            bias: Some(&bias),
            m,
            n,
            k,
            flags: tc::TB | tc::BIAS,
        };
        let want = mm_s8_ref(&p).expect("fits in i32");
        assert_eq!(want[0] as i64, each + (1 << 20));
        for prog in [&V9N_NT, &V9_NT] {
            exact(&format!("extreme {each}"), prog, &p);
        }
    }
}

/// J5: the three forms of os-529 (qkv / dX / dW of #513), K whole, M and N cut to multiples of the blocks.
#[test]
fn t322d_the_i2_forms_cut_bit_exact() {
    let mut g = Lcg(0x0529_0322);
    for (what, m, n, k) in [
        ("qkv 6144x2304x768", 256usize, 256usize, 768usize),
        ("dX 6144x768x2304", 128, 256, 2_304),
        ("dW 2304x768x6144", 128, 128, 6_144),
    ] {
        let a = g.i8s(m * k);
        let b = g.i8s(n * k);
        let bias = g.bias(n);
        for prog in [&V9N_NT, &V9_NT] {
            let p = ProductS8 {
                a: &a,
                b: &b,
                bias: Some(&bias),
                m,
                n,
                k,
                flags: tc::TB | tc::BIAS,
            };
            exact(&format!("{what} cut to {m}x{n}x{k}"), prog, &p);
        }
    }
}

/// J5: refusals leave C untouched (the model refuses what the program would get wrong).
#[test]
fn t322e_refusals_leave_c_untouched() {
    let mut g = Lcg(322);
    let (m, n, k) = (256usize, 256usize, 128usize);
    let a = g.i8s(m * k);
    let b = g.i8s(n * k);
    let p = ProductS8 {
        a: &a,
        b: &b,
        bias: None,
        m,
        n,
        k,
        flags: tc::TB,
    };
    let base = args(&p);
    for prog in [&V9N_NT, &V9_NT] {
        let grid = prog.grid(&base);
        let ok_cb = base.cbuf().unwrap();
        let other_block = if prog.narrow {
            [256, 1, 1]
        } else {
            [128, 1, 1]
        };
        for (what, cb, gr, bl) in [
            ("other block", ok_cb, grid, other_block),
            ("short grid", ok_cb, [grid[0] - 1, grid[1], 1], prog.block()),
            ("long grid", ok_cb, [grid[0], grid[1] + 1, 1], prog.block()),
            ("grid z", ok_cb, [grid[0], grid[1], 2], prog.block()),
            (
                "flags 0",
                tc::Args { flags: 0, ..base }.cbuf().unwrap(),
                grid,
                prog.block(),
            ),
            (
                "flags TA",
                tc::Args {
                    flags: tc::TA,
                    ..base
                }
                .cbuf()
                .unwrap(),
                grid,
                prog.block(),
            ),
            (
                "k 96",
                tc::Args { k: 96, ..base }.cbuf().unwrap(),
                grid,
                prog.block(),
            ),
            (
                "c + 4",
                tc::Args { c: C + 4, ..base }.cbuf().unwrap(),
                grid,
                prog.block(),
            ),
            (
                "a + 8",
                tc::Args { a: A + 8, ..base }.cbuf().unwrap(),
                grid,
                prog.block(),
            ),
        ] {
            let e = run_with(prog, &p, &cb, gr, bl);
            assert!(e.is_err(), "{} {what}", prog.name);
        }
        // the Rust side refuses the same products before anything is sent
        assert!(s9::cbuf(prog, &tc::Args { flags: 0, ..base }).is_none());
        assert!(s9::cbuf(prog, &tc::Args { k: 96, ..base }).is_none());
        assert!(s9::cbuf(prog, &tc::Args { c: C + 4, ..base }).is_none());
    }
}
