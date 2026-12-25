//! T523a–e — C-210 R-8 "the folded triangle", COADA nr. 39 (`docs/C-210_R8_TRIUNGHI.md`, predictions R8T-1…R8T-8
//! pushed before the code, `0424037`; session 511). The three programs of the default chain with P folded on 64 × 64
//! tiles (256 × 576 per head at #513): `attn_fwd_tc_pm_fold`, `attn_back_tile0_tc_v5_fold`,
//! `attn_back_tile_tc16_v4_pm_fold`.
//! (a) R8T-2 / R8T-3: the listings against today's (products, loads, stores, barriers, shared memory, registers);
//! (b) R8T-5: SIMULARE, forward — att and the partials at bit, folded P = today's P on every tile kt ≤ rt, nothing
//!     written outside the folded zone;
//! (c) R8T-6: SIMULARE, the chain forward → dS (tile0) → dqkv (tc16), folded against today's: dS, dqkv, partials at bit;
//! (d) R8T-7: the refusals write nothing; a mode other than the program's: nothing written;
//! (e) the #513 shape (B 1, T 512, C 768, H 12) through the whole chain.
//! Everything through our QMD + pushbuffer on `gpu-sim` — **SIMULARE**, the CPU model of the programs; nothing here
//! runs on the RTX 3070 Ti.

use gpu_compute::layer::AttnShape;
use gpu_compute::p_fold;
use gpu_core::error::GpuResult;
use gpu_sim::cmdproc::{
    ATTN_BACK_TILE_TC16_V4_PM_FOLD_NEEDS, ATTN_BACK_TILE_TC16_V4_PM_NEEDS,
    ATTN_BACK_TILE0_TC_V5_FOLD_NEEDS, ATTN_BACK_TILE0_TC_V5_NEEDS, ATTN_FWD_TC_PM_FOLD_NEEDS,
    ATTN_FWD_TC_PM_NEEDS, CommandProcessor, Launch, Needs, attn_back_tile_tc16_v4_pm_fold_on_cpu,
    attn_back_tile_tc16_v4_pm_on_cpu, attn_back_tile0_tc_v5_fold_on_cpu,
    attn_back_tile0_tc_v5_on_cpu, attn_fwd_tc_pm_fold_on_cpu, attn_fwd_tc_pm_on_cpu,
};
use nvidia_ga104::attn_back::{Args as BArgs, Mode};
use nvidia_ga104::attn_back_tile_tc16_v4 as bv4;
use nvidia_ga104::attn_back_tile0_tc_v5 as b0;
use nvidia_ga104::attn_fold as fold;
use nvidia_ga104::attn_fwd::Args as FArgs;
use nvidia_ga104::attn_fwd_tc as ftc;
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::qmd::{ComputeQmd, SharedMemory};
use nvidia_rm570::regs::clc7c0 as c;

const CBUF: u64 = 0x20_0000;
const SEM: u64 = 0x30_0000;
const QMD: u64 = 0x31_0000;
const PUSH: u64 = 0x32_0000;
const QKV: u64 = 0x1000_0000;
const P: u64 = 0x2000_0000;
const ATT: u64 = 0x3000_0000;
const PMF: u64 = 0x3800_0000;
const DOUT: u64 = 0x4000_0000;
const DS: u64 = 0x5000_0000;
const DQKV: u64 = 0x6000_0000;
const PMB: u64 = 0x6800_0000;
const SENTINEL: f32 = -12345.0;
const GUARD: usize = 64; // floats of sentinel after every output

struct Prog {
    va: u64,
    code: &'static [u8],
    run: fn(&mut Launch<'_>) -> GpuResult<()>,
    needs: Needs,
    registers: u32,
    shared: SharedMemory,
}

const F_OLD: Prog = Prog {
    va: 0x10_0000,
    code: ftc::ATTN_FWD_TC_PM,
    run: attn_fwd_tc_pm_on_cpu,
    needs: ATTN_FWD_TC_PM_NEEDS,
    registers: ftc::PM_REGISTERS,
    shared: ftc::PM_SHARED,
};
const F_FOLD: Prog = Prog {
    va: 0x11_0000,
    code: fold::ATTN_FWD_TC_PM_FOLD,
    run: attn_fwd_tc_pm_fold_on_cpu,
    needs: ATTN_FWD_TC_PM_FOLD_NEEDS,
    registers: fold::FWD_REGISTERS,
    shared: ftc::PM_SHARED,
};
const B0_OLD: Prog = Prog {
    va: 0x12_0000,
    code: b0::ATTN_BACK_TILE0_TC_V5,
    run: attn_back_tile0_tc_v5_on_cpu,
    needs: ATTN_BACK_TILE0_TC_V5_NEEDS,
    registers: b0::REGISTERS,
    shared: b0::SHARED,
};
const B0_FOLD: Prog = Prog {
    va: 0x13_0000,
    code: fold::ATTN_BACK_TILE0_TC_V5_FOLD,
    run: attn_back_tile0_tc_v5_fold_on_cpu,
    needs: ATTN_BACK_TILE0_TC_V5_FOLD_NEEDS,
    // today's QMD (v5's registers) is valid for the folded program
    registers: b0::REGISTERS,
    shared: b0::SHARED,
};
const B16_OLD: Prog = Prog {
    va: 0x14_0000,
    code: bv4::ATTN_BACK_TILE_TC16_V4_PM,
    run: attn_back_tile_tc16_v4_pm_on_cpu,
    needs: ATTN_BACK_TILE_TC16_V4_PM_NEEDS,
    registers: bv4::PM_REGISTERS,
    shared: bv4::PM_SHARED,
};
const B16_FOLD: Prog = Prog {
    va: 0x15_0000,
    code: fold::ATTN_BACK_TILE_TC16_V4_PM_FOLD,
    run: attn_back_tile_tc16_v4_pm_fold_on_cpu,
    needs: ATTN_BACK_TILE_TC16_V4_PM_FOLD_NEEDS,
    // today's QMD (`_v4_pm`'s 72 registers) is valid for the folded program (64)
    registers: bv4::PM_REGISTERS,
    shared: bv4::PM_SHARED,
};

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

fn new_cp() -> CommandProcessor {
    let mut cp = CommandProcessor::new();
    for p in [&F_OLD, &F_FOLD, &B0_OLD, &B0_FOLD, &B16_OLD, &B16_FOLD] {
        cp.register_program_with_needs(p.code, p.run, p.needs);
        cp.mem.write(p.va, p.code);
    }
    cp
}

/// One launch through our QMD + pushbuffer on `cp`; `true` if it ran and released its semaphore.
fn launch(cp: &mut CommandProcessor, prog: &Prog, cb: &[u8], grid: [u32; 3]) -> bool {
    cp.mem.write(CBUF, cb);
    cp.mem.write_u32(SEM, 0);
    let q = ComputeQmd {
        program_va: prog.va,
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
        att: ATT,
        batch: s.batch as u32,
        t: s.t as u32,
        c: s.c as u32,
        heads: s.heads as u32,
        scale: BArgs::scale_for(64),
    }
}

fn bargs(s: &AttnShape, mode: Mode) -> BArgs {
    BArgs {
        qkv: QKV,
        p: P,
        dout: DOUT,
        ds: DS,
        dqkv: DQKV,
        batch: s.batch as u32,
        t: s.t as u32,
        c: s.c as u32,
        heads: s.heads as u32,
        scale: BArgs::scale_for(64),
        mode,
    }
}

fn pm_len(s: &AttnShape, n: usize) -> usize {
    let m = s.batch * s.t;
    m * (n / 64) + m / 64 * n
}

/// Everything the chain reads (qkv, dout) and SENTINEL in everything it writes (+ GUARD floats after each). `p_floats`:
/// today's [B, H, T, T] or the folded zone.
fn fill(cp: &mut CommandProcessor, s: &AttnShape, seed: u64, p_floats: usize) {
    let (nq, no, np) = s.sizes().unwrap();
    let mut r = rng(seed);
    let qkv: Vec<f32> = (0..nq).map(|_| r()).collect();
    let dout: Vec<f32> = (0..no).map(|_| r()).collect();
    cp.mem.write_f32s(QKV, &qkv);
    cp.mem.write_f32s(DOUT, &dout);
    cp.mem.write_f32s(P, &vec![SENTINEL; p_floats + GUARD]);
    cp.mem.write_f32s(ATT, &vec![SENTINEL; no + GUARD]);
    cp.mem
        .write_f32s(PMF, &vec![SENTINEL; pm_len(s, s.c) + GUARD]);
    cp.mem.write_f32s(DS, &vec![SENTINEL; np + GUARD]);
    cp.mem.write_f32s(DQKV, &vec![SENTINEL; nq + GUARD]);
    cp.mem
        .write_f32s(PMB, &vec![SENTINEL; pm_len(s, 3 * s.c) + GUARD]);
}

struct Out {
    p: Vec<f32>,
    att: Vec<f32>,
    pmf: Vec<f32>,
    ds: Vec<f32>,
    dqkv: Vec<f32>,
    pmb: Vec<f32>,
}

fn read_out(cp: &CommandProcessor, s: &AttnShape, p_floats: usize) -> Out {
    let (nq, no, np) = s.sizes().unwrap();
    let r = |a: u64, n: usize| cp.mem.read_f32s(a, n + GUARD).unwrap();
    Out {
        p: r(P, p_floats),
        att: r(ATT, no),
        pmf: r(PMF, pm_len(s, s.c)),
        ds: r(DS, np),
        dqkv: r(DQKV, nq),
        pmb: r(PMB, pm_len(s, 3 * s.c)),
    }
}

/// The chain forward → dS (mode 0) → dqkv (mode 1), today's programs or the folded ones.
fn chain(s: &AttnShape, seed: u64, folded: bool) -> Out {
    let mut cp = new_cp();
    let (_, _, np) = s.sizes().unwrap();
    let zf = (p_fold::zone_bytes(s.batch, s.heads, s.t).unwrap() / 4) as usize;
    let pf = if folded { zf } else { np };
    fill(&mut cp, s, seed, pf);
    let f = fargs(s);
    let a0 = bargs(s, Mode::Rows);
    let a1 = bargs(s, Mode::Columns);
    if folded {
        assert!(launch(
            &mut cp,
            &F_FOLD,
            &fold::cbuf_fwd(&f, PMF).unwrap(),
            ftc::grid(&f)
        ));
        assert!(launch(
            &mut cp,
            &B0_FOLD,
            &fold::cbuf_back0(&a0).unwrap(),
            b0::grid(&a0)
        ));
        assert!(launch(
            &mut cp,
            &B16_FOLD,
            &fold::cbuf_back16(&a1, PMB).unwrap(),
            bv4::grid(&a1)
        ));
    } else {
        assert!(launch(
            &mut cp,
            &F_OLD,
            &ftc::cbuf_pm(&f, PMF).unwrap(),
            ftc::grid(&f)
        ));
        assert!(launch(
            &mut cp,
            &B0_OLD,
            &b0::cbuf(&a0).unwrap(),
            b0::grid(&a0)
        ));
        assert!(launch(
            &mut cp,
            &B16_OLD,
            &bv4::cbuf_pm(&a1, PMB).unwrap(),
            bv4::grid(&a1)
        ));
    }
    read_out(&cp, s, pf)
}

fn compare(s: &AttnShape, seed: u64) {
    let what = format!("B {} T {} H {}", s.batch, s.t, s.heads);
    let (_, _, np) = s.sizes().unwrap();
    let a = chain(s, seed, false);
    let b = chain(s, seed, true);
    // (b) forward: att and its partials at bit, written whole, nothing after
    assert_eq!(bits(&a.att), bits(&b.att), "{what}: att");
    assert_eq!(bits(&a.pmf), bits(&b.pmf), "{what}: pm fwd");
    let no = a.att.len() - GUARD;
    assert!(
        b.att[..no].iter().all(|&x| x != SENTINEL),
        "{what}: att whole"
    );
    assert!(
        b.att[no..].iter().all(|&x| x == SENTINEL),
        "{what}: att guard"
    );
    // folded P = today's P on every tile kt ≤ rt; the rest of the zone (gaps of odd nt) and the guard untouched
    let zf = b.p.len() - GUARD;
    let un = p_fold::unfold(&b.p[..zf], s.batch, s.heads, s.t, f32::NAN).unwrap();
    let mut seen = 0usize;
    for k in 0..np {
        let (i, j) = ((k / s.t) % s.t, k % s.t);
        if j / 64 <= i / 64 {
            assert_eq!(un[k].to_bits(), a.p[k].to_bits(), "{what}: P {k}");
            assert_ne!(a.p[k], SENTINEL, "{what}: today's P written at {k}");
            seen += 1;
        } else {
            assert_eq!(
                a.p[k], SENTINEL,
                "{what}: today's P above the diagonal tile at {k}"
            );
        }
    }
    let nt = s.t / 64;
    let gaps = if nt % 2 == 1 {
        s.batch * s.heads * nt.div_ceil(2) * 4096
    } else {
        0
    };
    assert_eq!(
        seen + gaps,
        zf,
        "{what}: the zone holds exactly the triangle"
    );
    assert_eq!(
        b.p[..zf].iter().filter(|&&x| x == SENTINEL).count(),
        gaps,
        "{what}: gaps untouched"
    );
    assert!(
        b.p[zf..].iter().all(|&x| x == SENTINEL),
        "{what}: wrote after the zone"
    );
    // (c) backward: dS (the whole buffer: v5 leaves the same words in both), dqkv and its partials at bit
    assert_eq!(bits(&a.ds), bits(&b.ds), "{what}: dS");
    assert_eq!(bits(&a.dqkv), bits(&b.dqkv), "{what}: dqkv");
    assert_eq!(bits(&a.pmb), bits(&b.pmb), "{what}: pm back");
    let nq = a.dqkv.len() - GUARD;
    assert!(
        b.dqkv[..nq].iter().all(|&x| x != SENTINEL),
        "{what}: dqkv whole"
    );
    assert!(
        b.dqkv[nq..].iter().all(|&x| x == SENTINEL),
        "{what}: dqkv guard"
    );
}

/// T523a (R8T-2, R8T-3): the listings. The same products, ldsm, fma, barriers, global loads and stores (128-bit where
/// today's are), 0 local memory, 0 spills, the same shared memory; the arguments read only at 0x700 …; registers.
#[test]
fn t523a_listings() {
    let pairs: [(&str, &str, u32); 3] = [
        (
            include_str!("../../../tools/nak/out2/attn_fwd_tc_pm.sm86.txt"),
            include_str!("../../../tools/nak/out2/attn_fwd_tc_pm_fold.sm86.txt"),
            fold::FWD_REGISTERS,
        ),
        (
            include_str!("../../../tools/nak/out2/attn_back_tile_tc16_v4_pm.sm86.txt"),
            include_str!("../../../tools/nak/out2/attn_back_tile_tc16_v4_pm_fold.sm86.txt"),
            fold::BACK16_REGISTERS,
        ),
        (
            include_str!("../../../tools/nak/out2/attn_back_tile0_tc_v5.sm86.txt"),
            include_str!("../../../tools/nak/out2/attn_back_tile0_tc_v5_fold.sm86.txt"),
            fold::BACK0_REGISTERS,
        ),
    ];
    for (old, new, regs) in pairs {
        for op in [
            "hmma.m16n8k16.f32",
            "ldsm",
            "= ffma",
            "bar.sync",
            "mufu",
            "= ld.global",
            "st.global",
            ".b128",
        ] {
            assert_eq!(old.matches(op).count(), new.matches(op).count(), "{op}");
        }
        assert!(new.contains("SLM size: 0\n"));
        assert!(new.contains("Spills to mem: 0\n"));
        let shared = |d: &str| {
            d.lines()
                .find(|l| l.starts_with("Shared size:"))
                .map(str::to_owned)
        };
        assert_eq!(shared(old), shared(new));
        assert!(new.contains(&format!("Num GPRs: {regs}\n")));
        for part in new.split("c[0x0][").skip(1) {
            let off = part.trim_start_matches('+').split(']').next().unwrap();
            let v = u32::from_str_radix(off.trim_start_matches("0x"), 16).unwrap();
            assert!(v <= 0x8 || (0x700..0x750).contains(&v), "citire la {v:#x}");
        }
    }
    // R8T-3: the forward program needs 128 registers (today 120): NU at the letter; the two backward ones ≤ today's
    const { assert!(fold::FWD_REGISTERS > ftc::PM_REGISTERS) };
    const { assert!(fold::BACK16_REGISTERS <= bv4::PM_REGISTERS) };
    const { assert!(fold::BACK0_REGISTERS <= b0::REGISTERS) };
}

/// T523b / c (R8T-5, R8T-6): small shapes — one tile, two, three (odd nt: the middle row tile alone, gaps), B 2, H 1–2.
#[test]
fn t523bc_chain_folded_same_bits_small() {
    for (i, &(batch, t, heads)) in [(1, 64, 1), (2, 128, 2), (2, 192, 1), (1, 256, 2)]
        .iter()
        .enumerate()
    {
        compare(&shape(batch, t, heads), 70 + i as u64);
    }
}

/// T523e (R8T-5, R8T-6 at #513): B 1, T 512, C 768, H 12 — 256 × 576 per head.
#[test]
fn t523e_chain_folded_same_bits_513() {
    compare(&shape(1, 512, 12), 513);
}

/// T523d (R8T-7): the refusals write nothing (every output still SENTINEL); a mode other than the program's: the
/// launch runs and writes nothing.
#[test]
fn t523d_refusals_and_modes() {
    let s = shape(1, 128, 2);
    let (nq, no, np) = s.sizes().unwrap();
    let zf = (p_fold::zone_bytes(1, 2, 128).unwrap() / 4) as usize;
    let untouched = |cp: &CommandProcessor, what: &str| {
        let o = read_out(cp, &s, np);
        for (name, v) in [
            ("p", &o.p),
            ("att", &o.att),
            ("pmf", &o.pmf),
            ("ds", &o.ds),
            ("dqkv", &o.dqkv),
            ("pmb", &o.pmb),
        ] {
            assert!(v.iter().all(|&x| x == SENTINEL), "{what}: {name} written");
        }
        let _ = (nq, no);
    };
    let f = fargs(&s);
    // forward: T not a multiple of 64 (cbuf patched: the driver refuses it already), the zone over att, p misaligned
    let mut bad_t = fold::cbuf_fwd(&f, PMF).unwrap();
    bad_t[0x718..0x71c].copy_from_slice(&100u32.to_le_bytes());
    let mut over_att = fold::cbuf_fwd(&f, PMF).unwrap();
    over_att[0x708..0x710].copy_from_slice(&(ATT - 4 * zf as u64 / 2).to_le_bytes());
    let mut mis = fold::cbuf_fwd(&f, PMF).unwrap();
    mis[0x708..0x710].copy_from_slice(&(P + 4).to_le_bytes());
    for (what, cb) in [
        ("T 100", bad_t),
        ("zona peste att", over_att),
        ("p nealiniat", mis),
    ] {
        let mut cp = new_cp();
        fill(&mut cp, &s, 1, np);
        assert!(
            !launch(&mut cp, &F_FOLD, &cb, ftc::grid(&f)),
            "{what}: launched"
        );
        untouched(&cp, what);
    }
    // the driver side refuses the same
    let mut g = f;
    g.p = ATT - 4 * zf as u64 / 2;
    assert!(fold::cbuf_fwd(&g, PMF).is_none());
    // backward: the zone over dS; mode swapped (nothing written, the launch ends)
    for (prog, mode) in [(&B0_FOLD, Mode::Rows), (&B16_FOLD, Mode::Columns)] {
        let a = bargs(&s, mode);
        let mut cb = if mode == Mode::Rows {
            fold::cbuf_back0(&a).unwrap().to_vec()
        } else {
            fold::cbuf_back16(&a, PMB).unwrap().to_vec()
        };
        let mut cp = new_cp();
        fill(&mut cp, &s, 2, np);
        let mut over = cb.clone();
        over[0x708..0x710].copy_from_slice(&(DS - 16).to_le_bytes());
        assert!(
            !launch(&mut cp, prog, &over, b0::grid(&a)),
            "zona peste dS: launched"
        );
        untouched(&cp, "zona peste dS");
        // the other mode: the program exits at once
        let other = if mode == Mode::Rows { 1u32 } else { 0 };
        cb[0x738..0x73c].copy_from_slice(&other.to_le_bytes());
        let mut cp = new_cp();
        fill(&mut cp, &s, 3, np);
        assert!(
            launch(&mut cp, prog, &cb, b0::grid(&a)),
            "the other mode: launch"
        );
        untouched(&cp, "the other mode");
    }
    // the scratch range of the model is empty again after a folded chain
    let mut cp = new_cp();
    fill(&mut cp, &s, 4, zf);
    assert!(launch(
        &mut cp,
        &F_FOLD,
        &fold::cbuf_fwd(&f, PMF).unwrap(),
        ftc::grid(&f)
    ));
    assert!(!cp.mem.any_page(0x7f00_0000_0000, 1 << 30));
}
