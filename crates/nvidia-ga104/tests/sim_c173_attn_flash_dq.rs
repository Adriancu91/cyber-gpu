//! T447a–e — C-173 F step F-d, part 1 (`docs/C-173_ATENTIA_PROPRIE_PLAN.md` §13, predictions F-1…F-7 written before
//! any code, `2ffebeb`; §17 for this step): the dQ pass of FlashAttention F7, `attn_back_tile_tc16_h16_dq`
//! (`tools/nak/attn_back_tile_tc16_v4.comp -DH16 -DDQ_ONLY`: pass 0 of D1's dqkv program alone). **SIMULARE** (F-3 for
//! this program, and the whole F7 attention through the four programs):
//! (a) the source and the listing: `-DDQ_ONLY` only with `-DH16`, one pass; the dump's registers / shared memory /
//!     products; the program is not D1's (different bytes) and D1's own programs compile to the same bytes as before;
//! (b) through our QMD + pushbuffer, two launches (`attn_back_kv_fa`, then the dQ pass): the WHOLE dqkv = the oracle
//!     `gpu_compute::attn_flash::back` bit for bit (dQ from the dQ pass, dK / dV from `attn_back_kv_fa`), shapes
//!     T = 64…256 (an odd number of tiles too), B = 1–2, H = 1–2, with and without keys growing along the rows; P and
//!     dO buffers planted with NaN where the dQ pass could look (it reads neither);
//! (c) the whole F7 attention, four launches (`attn_fwd_fa` → `attn_dsum` → `attn_back_kv_fa` → dQ): att, lse, D and
//!     dqkv = the oracle chain (`fwd`, `dsum`, `back`) bit for bit;
//! (d) the planted mistake is caught: a dQ launch whose grid stops one row tile short leaves that tile unwritten, and
//!     the oracle without the causal mask gives dQ > 1e-2 away;
//! (e) refusals (nothing written): T not a multiple of 64, a misaligned dS, a grid past T / 64 or H.
//! What the CPU model cannot show: that the board's tensor cores give these bits. Nothing here runs on the RTX 3070 Ti.

use gpu_compute::attn_flash::{self, FlashVariant};
use gpu_compute::layer::AttnShape;
use gpu_core::error::GpuResult;
use gpu_sim::cmdproc::{
    ATTN_BACK_KV_FA_NEEDS, ATTN_BACK_TILE_TC16_H16_DQ_NEEDS, ATTN_DSUM_NEEDS, ATTN_FWD_FA_NEEDS,
    CommandProcessor, Launch, Needs, attn_back_kv_fa_on_cpu, attn_back_tile_tc16_h16_dq_on_cpu,
    attn_dsum_on_cpu, attn_fwd_fa_on_cpu,
};
use nvidia_ga104::attn_back::{Args as BArgs, Mode};
use nvidia_ga104::attn_back_h16 as h16;
use nvidia_ga104::attn_back_kv_fa as kv;
use nvidia_ga104::attn_back_tile_tc16_v4 as q4;
use nvidia_ga104::attn_dsum as dsm;
use nvidia_ga104::attn_fwd::Args as FArgs;
use nvidia_ga104::attn_fwd_fa as fa;
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::qmd::{ComputeQmd, SharedMemory};
use nvidia_rm570::regs::clc7c0 as c;

const CBUF: u64 = 0x20_0000;
const SEM: u64 = 0x30_0000;
const QMD: u64 = 0x31_0000;
const PUSH: u64 = 0x32_0000;
const QKV: u64 = 0x100_0000;
const DOUT: u64 = 0x200_0000;
const LSE: u64 = 0x300_0000;
const DSUM: u64 = 0x310_0000;
const ATT: u64 = 0x380_0000;
const DS: u64 = 0x400_0000;
const P: u64 = 0x600_0000;
const DQKV: u64 = 0x800_0000;
const SENTINEL: f32 = -12345.0;

struct Prog {
    code: &'static [u8],
    at: u64,
    run: fn(&mut Launch<'_>) -> GpuResult<()>,
    needs: Needs,
    registers: u32,
    shared: SharedMemory,
    block: [u32; 3],
}

const FWD: Prog = Prog {
    code: fa::ATTN_FWD_FA,
    at: 0x10_0000,
    run: attn_fwd_fa_on_cpu,
    needs: ATTN_FWD_FA_NEEDS,
    registers: fa::REGISTERS,
    shared: fa::SHARED,
    block: fa::BLOCK,
};
const DSUMP: Prog = Prog {
    code: dsm::ATTN_DSUM,
    at: 0x11_0000,
    run: attn_dsum_on_cpu,
    needs: ATTN_DSUM_NEEDS,
    registers: dsm::REGISTERS,
    shared: dsm::SHARED,
    block: dsm::BLOCK,
};
const KV: Prog = Prog {
    code: kv::ATTN_BACK_KV_FA,
    at: 0x12_0000,
    run: attn_back_kv_fa_on_cpu,
    needs: ATTN_BACK_KV_FA_NEEDS,
    registers: kv::REGISTERS,
    shared: kv::SHARED,
    block: kv::BLOCK,
};
const DQ: Prog = Prog {
    code: h16::ATTN_BACK_TILE_TC16_H16_DQ,
    at: 0x14_0000,
    run: attn_back_tile_tc16_h16_dq_on_cpu,
    needs: ATTN_BACK_TILE_TC16_H16_DQ_NEEDS,
    registers: h16::DQ_REGISTERS,
    shared: h16::DQ_SHARED,
    block: q4::BLOCK,
};

/// One launch on an existing command processor.
fn run(cp: &mut CommandProcessor, prog: &Prog, cb: &[u8], grid: [u32; 3]) -> bool {
    cp.register_program_with_needs(prog.code, prog.run, prog.needs);
    cp.mem.write(prog.at, prog.code);
    cp.mem.write(CBUF, cb);
    cp.mem.write_u32(SEM, 0);
    let q = ComputeQmd {
        program_va: prog.at,
        registers: prog.registers,
        cbuf0_va: CBUF,
        cbuf0_size: cb.len() as u32,
        grid,
        block: prog.block,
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

fn scale() -> f32 {
    BArgs::scale_for(64)
}

/// qkv random (`grow`: keys scaled up along the rows), dO random.
fn inputs(s: &AttnShape, seed: u64, grow: bool) -> (Vec<f32>, Vec<f32>) {
    let (nq, no, _) = s.sizes().unwrap();
    let mut r = rng(seed);
    let mut qkv: Vec<f32> = (0..nq).map(|_| 2.0 * r()).collect();
    if grow {
        for row in 0..s.batch * s.t {
            let f = 1.0 + 3.0 * (row % s.t) as f32 / s.t as f32;
            for e in s.c..2 * s.c {
                qkv[row * 3 * s.c + e] *= f;
            }
        }
    }
    let dout: Vec<f32> = (0..no).map(|_| 0.05 * r()).collect();
    (qkv, dout)
}

fn kv_args(s: &AttnShape) -> kv::Args {
    kv::Args {
        qkv: QKV,
        dout: DOUT,
        lse: LSE,
        dsum: DSUM,
        ds: DS,
        dqkv: DQKV,
        batch: s.batch as u32,
        t: s.t as u32,
        c: s.c as u32,
        heads: s.heads as u32,
        scale: scale(),
    }
}

/// The dQ pass's arguments: D1's dqkv launch (mode 1); p and dout point at NaN-filled buffers it must not read.
fn dq_args(s: &AttnShape, ds: u64) -> BArgs {
    BArgs {
        qkv: QKV,
        p: P,
        dout: P,
        ds,
        dqkv: DQKV,
        batch: s.batch as u32,
        t: s.t as u32,
        c: s.c as u32,
        heads: s.heads as u32,
        scale: scale(),
        mode: Mode::Columns,
    }
}

/// A command processor with qkv, dO, lse, D written, P / dS / dqkv filled (P with NaN, the rest with SENTINEL).
fn setup(s: &AttnShape, qkv: &[f32], dout: &[f32], lse: &[f32], d: &[f32]) -> CommandProcessor {
    let (nq, _, np) = s.sizes().unwrap();
    let mut cp = CommandProcessor::new();
    cp.mem.write_f32s(QKV, qkv);
    cp.mem.write_f32s(DOUT, dout);
    cp.mem.write_f32s(LSE, lse);
    cp.mem.write_f32s(DSUM, d);
    cp.mem.write_f32s(DS, &vec![SENTINEL; np]);
    cp.mem.write_f32s(P, &vec![f32::NAN; np]);
    cp.mem.write_f32s(DQKV, &vec![SENTINEL; nq]);
    cp
}

const SHAPES: [(usize, usize, usize, bool); 5] = [
    (1, 64, 1, false),
    (1, 128, 2, true),
    (2, 192, 1, false),
    (1, 256, 2, true),
    (2, 128, 1, true),
];

// ------------------------------------------------------------------ (a) the source and the listing

#[test]
fn t447a_source_and_listing() {
    let src = include_str!("../../../tools/nak/attn_back_tile_tc16_v4.comp");
    assert!(src.contains("#if defined(DQ_ONLY) && !defined(H16)"));
    assert!(src.contains("#if defined(DQ_ONLY) && defined(PMAX)"));
    assert!(src.contains("const uint npass = 1u;"));
    assert!(src.contains("for (uint pass = 0u; pass < npass; pass++)"));
    let sh = include_str!("../../../tools/nak/build2.sh");
    assert!(sh.contains("GLSL_DEFS=\"-DH16 -DDQ_ONLY\"; KSRC=attn_back_tile_tc16_v4"));
    // not D1's program, not today's
    assert_ne!(
        h16::ATTN_BACK_TILE_TC16_H16_DQ,
        h16::ATTN_BACK_TILE_TC16_H16
    );
    assert_ne!(h16::ATTN_BACK_TILE_TC16_H16_DQ, q4::ATTN_BACK_TILE_TC16_V4);
    // its QMD is valid with tc16's shared memory and ≤ tc16_v4's registers
    const { assert!(h16::DQ_REGISTERS <= q4::REGISTERS) };
    assert_eq!(h16::DQ_SHARED, q4::SHARED);
    assert_eq!(
        ATTN_BACK_TILE_TC16_H16_DQ_NEEDS.shared_bytes,
        q4::SHARED.bytes
    );
}

// ------------------------------------------------------------------ (b) attn_back_kv_fa + the dQ pass = back

#[test]
fn t447b_kv_then_dq_is_the_oracle() {
    for (n, &(b, t, h, grow)) in SHAPES.iter().enumerate() {
        let s = shape(b, t, h);
        let (qkv, dout) = inputs(&s, 0x447 + n as u64, grow);
        let f = attn_flash::fwd(&s, &qkv, scale()).unwrap();
        let d = attn_flash::dsum(&s, &dout, &f.att).unwrap();
        let mut cp = setup(&s, &qkv, &dout, &f.lse, &d);
        let a = kv_args(&s);
        assert!(run(&mut cp, &KV, &kv::cbuf(&a).unwrap(), kv::grid(&a)));
        let qa = dq_args(&s, DS);
        assert!(q4::fits(&qa) && h16::fits_dqkv(&qa));
        assert!(run(&mut cp, &DQ, &q4::cbuf(&qa).unwrap(), q4::grid(&qa)));
        let want = attn_flash::back(&s, &qkv, &dout, &f.lse, &d, scale()).unwrap();
        let (nq, _, np) = s.sizes().unwrap();
        let got = cp.mem.read_f32s(DQKV, nq).unwrap();
        assert_eq!(bits(&got), bits(&want.dqkv), "{b} {t} {h}");
        // P / dO stand-in buffer still NaN (never written), qkv unchanged
        assert!(cp.mem.read_f32s(P, np).unwrap().iter().all(|v| v.is_nan()));
        assert_eq!(bits(&cp.mem.read_f32s(QKV, nq).unwrap()), bits(&qkv));
    }
}

// ------------------------------------------------------------------ (c) the whole F7 attention, four launches

#[test]
fn t447c_the_whole_f7_attention_is_the_oracle_chain() {
    for (n, &(b, t, h, grow)) in SHAPES.iter().enumerate() {
        let s = shape(b, t, h);
        let (qkv, dout) = inputs(&s, 0x4470 + n as u64, grow);
        let (nq, no, _) = s.sizes().unwrap();
        let nrow = b * h * t;
        let mut cp = setup(
            &s,
            &qkv,
            &dout,
            &vec![SENTINEL; nrow],
            &vec![SENTINEL; nrow],
        );
        cp.mem.write_f32s(ATT, &vec![SENTINEL; no]);
        let fwa = FArgs {
            qkv: QKV,
            p: LSE,
            att: ATT,
            batch: b as u32,
            t: t as u32,
            c: s.c as u32,
            heads: h as u32,
            scale: scale(),
        };
        assert!(run(&mut cp, &FWD, &fa::cbuf(&fwa).unwrap(), fa::grid(&fwa)));
        let da = dsm::Args {
            dout: DOUT,
            att: ATT,
            dsum: DSUM,
            batch: b as u32,
            t: t as u32,
            c: s.c as u32,
            heads: h as u32,
        };
        assert!(run(
            &mut cp,
            &DSUMP,
            &dsm::cbuf(&da).unwrap(),
            dsm::grid(&da)
        ));
        let a = kv_args(&s);
        assert!(run(&mut cp, &KV, &kv::cbuf(&a).unwrap(), kv::grid(&a)));
        let qa = dq_args(&s, DS);
        assert!(run(&mut cp, &DQ, &q4::cbuf(&qa).unwrap(), q4::grid(&qa)));

        let f = attn_flash::fwd(&s, &qkv, scale()).unwrap();
        let d = attn_flash::dsum(&s, &dout, &f.att).unwrap();
        let want = attn_flash::back(&s, &qkv, &dout, &f.lse, &d, scale()).unwrap();
        assert_eq!(bits(&cp.mem.read_f32s(ATT, no).unwrap()), bits(&f.att));
        assert_eq!(bits(&cp.mem.read_f32s(LSE, nrow).unwrap()), bits(&f.lse));
        assert_eq!(bits(&cp.mem.read_f32s(DSUM, nrow).unwrap()), bits(&d));
        assert_eq!(
            bits(&cp.mem.read_f32s(DQKV, nq).unwrap()),
            bits(&want.dqkv),
            "{b} {t} {h}"
        );
    }
}

// ------------------------------------------------------------------ (d) the planted mistakes

#[test]
fn t447d_planted_mistakes_are_caught() {
    let s = shape(1, 192, 2);
    let (qkv, dout) = inputs(&s, 0x44d, true);
    let f = attn_flash::fwd(&s, &qkv, scale()).unwrap();
    let d = attn_flash::dsum(&s, &dout, &f.att).unwrap();
    let want = attn_flash::back(&s, &qkv, &dout, &f.lse, &d, scale()).unwrap();
    // one row tile short: the last tile's dQ stays SENTINEL
    let mut cp = setup(&s, &qkv, &dout, &f.lse, &d);
    let a = kv_args(&s);
    assert!(run(&mut cp, &KV, &kv::cbuf(&a).unwrap(), kv::grid(&a)));
    let qa = dq_args(&s, DS);
    let mut g = q4::grid(&qa);
    g[0] -= 1;
    assert!(run(&mut cp, &DQ, &q4::cbuf(&qa).unwrap(), g));
    let (nq, _, _) = s.sizes().unwrap();
    let got = cp.mem.read_f32s(DQKV, nq).unwrap();
    let ld = 3 * s.c;
    assert!((128..192).all(|row| got[row * ld] == SENTINEL));
    assert_ne!(bits(&got), bits(&want.dqkv));
    // the oracle without the causal mask on the diagonal tile: dQ far away (or refused: a dS outside f16)
    if let Some(w) = attn_flash::back_with(
        &s,
        &qkv,
        &dout,
        &f.lse,
        &d,
        scale(),
        FlashVariant {
            no_diag_mask_back: true,
            ..FlashVariant::PROGRAM
        },
    ) {
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for row in 0..s.t {
            for col in 0..s.c {
                let (x, y) = (
                    want.dqkv[row * ld + col] as f64,
                    w.dqkv[row * ld + col] as f64,
                );
                num += (x - y) * (x - y);
                den += x * x;
            }
        }
        assert!((num / den).sqrt() > 1e-2, "{}", (num / den).sqrt());
    }
}

// ------------------------------------------------------------------ (e) refusals

#[test]
fn t447e_refusals_write_nothing() {
    let refuse = |s: &AttnShape, qa: &BArgs, grid: [u32; 3]| {
        let (qkv, dout) = inputs(s, 0x44e, false);
        let nrow = s.batch * s.heads * s.t;
        let mut cp = setup(s, &qkv, &dout, &vec![0.0; nrow], &vec![0.0; nrow]);
        let (nq, _, _) = s.sizes().unwrap();
        // q4::cbuf packs any shape tc16 takes; the stand-in is what refuses
        let cb = q4::cbuf(qa)
            .map(|x| x.to_vec())
            .or_else(|| nvidia_ga104::attn_back_tile_tc::cbuf(qa).map(|x| x.to_vec()));
        let ok = run(&mut cp, &DQ, &cb.unwrap(), grid);
        assert!(!ok);
        assert!(
            cp.mem
                .read_f32s(DQKV, nq)
                .unwrap()
                .iter()
                .all(|&v| v == SENTINEL)
        );
    };
    // T = 96: not a multiple of 64
    let s = shape(1, 96, 1);
    let qa = dq_args(&s, DS);
    refuse(&s, &qa, q4::grid(&qa));
    // a misaligned dS
    let s = shape(1, 128, 1);
    let qa = dq_args(&s, DS + 8);
    refuse(&s, &qa, q4::grid(&qa));
    // a grid past T / 64, a grid past H
    let qa = dq_args(&s, DS);
    let g = q4::grid(&qa);
    refuse(&s, &qa, [g[0] + 1, g[1], g[2]]);
    refuse(&s, &qa, [g[0], g[1] + 1, g[2]]);
}
