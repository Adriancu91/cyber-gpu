//! T446a–d — C-173 F step F-c, part 2 (`docs/C-173_ATENTIA_PROPRIE_PLAN.md` §13, predictions F-1…F-7 written before
//! any code, `2ffebeb`; §16 for this step): `attn_back_kv_fa` (`tools/nak/attn_back_kv_fa.comp`), the FlashAttention
//! backward per key tile — dK, dV, dS in f16 half rows, P rebuilt from lse. **SIMULARE** (F-3 for this program):
//! (a) the threads, from the GLSL index formulas: the row-element walk (thread 4 r + q, columns 4 q + 16 m + i) covers
//!     the 64 × 64 tile once; the half-row word of the global dS store is the one `attn_back_tile0_tc_h16` / the dQ
//!     pass use; the column-major A load of Pᵀ / dSᵀ (rows = keys) reads P[i][j] / dS[i][j] where the row walk wrote
//!     them; the shared areas do not overlap and fit 45 056 bytes;
//! (b) through our QMD + pushbuffer: the stand-in = the oracle `gpu_compute::attn_flash::back` bit for bit on the dK
//!     and dV columns and on dS (every tile kt ≤ qt), shapes T = 64…256 (an odd number of key tiles too), B = 1–2,
//!     H = 1–2, also with keys growing along the rows; the dQ columns, the second half of every 64-word segment of the
//!     dS buffer and the tiles above the diagonal untouched (sentinels); qkv, dO, lse, D unchanged;
//! (c) the planted mistake is caught: the oracle without the causal mask on the diagonal tile differs (> 1e-2);
//! (d) a misaligned dS, dqkv over qkv, a d ≠ 64 or a grid past the pairs is refused, nothing written.
//! What the CPU model cannot show: that the board's tensor cores and MUFU give these bits. Nothing here runs on the
//! RTX 3070 Ti.

use gpu_compute::attn_flash::{self, FlashVariant};
use gpu_compute::layer::AttnShape;
use gpu_sim::cmdproc::{ATTN_BACK_KV_FA_NEEDS, CommandProcessor, attn_back_kv_fa_on_cpu};
use nvidia_ga104::attn_back::Args as BArgs;
use nvidia_ga104::attn_back_kv_fa as kv;
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::qmd::ComputeQmd;
use nvidia_rm570::regs::clc7c0 as c;

const PROG: u64 = 0x10_0000;
const CBUF: u64 = 0x20_0000;
const SEM: u64 = 0x30_0000;
const QMD: u64 = 0x31_0000;
const PUSH: u64 = 0x32_0000;
const QKV: u64 = 0x100_0000;
const DOUT: u64 = 0x200_0000;
const LSE: u64 = 0x300_0000;
const DSUM: u64 = 0x310_0000;
const DS: u64 = 0x400_0000;
const DQKV: u64 = 0x800_0000;
const SENTINEL: f32 = -12345.0;

// ------------------------------------------------------------------ (a) the threads

#[test]
fn t446a_walk_half_rows_and_areas() {
    let (rw, sw) = (36usize, 68usize);
    let mut seen = [0u8; 64 * 64];
    for lid in 0..256 {
        let (r, q) = (lid >> 2, lid & 3);
        for m in 0..4 {
            for i in 0..4 {
                seen[r * 64 + 4 * q + 16 * m + i] += 1;
            }
            // the f16 store: word r * 36 + (4 q + 16 m) / 2 holds columns 4 q + 16 m, +1; the next word +2, +3
            let po = r * rw + ((4 * q + 16 * m) >> 1);
            assert_eq!(2 * (po - r * rw), 4 * q + 16 * m);
            // the global half-row word (uvec2 index) = (((bh T + i0 + r) T + k0) / 2) + q + 4 m: the word
            // (bh T + i0 + r) T + k0 + 2 q + 8 m of the f32-sized buffer = the halves 4 q + 16 m .. + 3 of that row
            for (t, k0) in [(64usize, 0usize), (512, 448)] {
                let w = (t * (3 * t + 64 + r) + k0) / 2 + q + 4 * m;
                assert_eq!(2 * w, t * (3 * t + 64 + r) + k0 + 2 * q + 8 * m);
            }
        }
    }
    assert!(seen.iter().all(|&n| n == 1));
    // the column-major A load of P^T for warp rows (keys) wr.., k-step ks: element (j', i') at half
    // 2 (16 ks * 36 + wr / 2) + i' * 72 + j' = P[16 ks + i'][wr + j'] as stored (half i * 72 + j)
    for wr in [0usize, 16, 32, 48] {
        for ks in 0..4 {
            for jp in 0..16 {
                for ip in 0..16 {
                    let half = 2 * (16 * ks * rw + wr / 2) + ip * 2 * rw + jp;
                    let (i, j) = (16 * ks + ip, wr + jp);
                    assert_eq!(half, i * 2 * rw + j);
                }
            }
        }
    }
    // the areas (words): Q 0, dO 2304, f32 area 4608 (64 x 68), dS 8960 (64 x 36) -> 11 264 words
    assert_eq!(2304, 64 * rw);
    assert_eq!(4608 + 64 * sw, 8960);
    assert_eq!(8960 + 64 * rw, 11_264);
    assert_eq!(kv::SHARED.bytes, 11_264 * 4);
    // under NVK's 48 KiB per block (the QMD encoder refuses more)
    assert!(
        ComputeQmd {
            program_va: PROG,
            registers: kv::REGISTERS,
            cbuf0_va: CBUF,
            cbuf0_size: 0x800,
            grid: [1, 1, 1],
            block: kv::BLOCK,
            release: None,
        }
        .to_bytes_with_shared(&kv::SHARED)
        .is_ok()
    );
}

// ------------------------------------------------------------------ (b)–(d) through the command processor

fn shape(batch: usize, t: usize, heads: usize) -> AttnShape {
    AttnShape {
        batch,
        t,
        c: 64 * heads,
        heads,
    }
}

fn args(s: &AttnShape) -> kv::Args {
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
        scale: BArgs::scale_for(64),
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

struct Inputs {
    qkv: Vec<f32>,
    dout: Vec<f32>,
    lse: Vec<f32>,
    d: Vec<f32>,
}

/// qkv random (`grow`: keys scaled up along the rows), lse from the oracle's forward pass, dO random, D = dsum.
fn inputs(s: &AttnShape, seed: u64, grow: bool) -> Inputs {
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
    let scale = BArgs::scale_for(64);
    let f = attn_flash::fwd(s, &qkv, scale).unwrap();
    let dout: Vec<f32> = (0..no).map(|_| 0.05 * r()).collect();
    let d = attn_flash::dsum(s, &dout, &f.att).unwrap();
    Inputs {
        qkv,
        dout,
        lse: f.lse,
        d,
    }
}

struct Out {
    ok: bool,
    dqkv: Vec<f32>,
    ds: Vec<f32>,
    cp: CommandProcessor,
}

fn run(s: &AttnShape, cb: &[u8], grid: [u32; 3], x: &Inputs) -> Out {
    let mut cp = CommandProcessor::new();
    cp.register_program_with_needs(
        kv::ATTN_BACK_KV_FA,
        attn_back_kv_fa_on_cpu,
        ATTN_BACK_KV_FA_NEEDS,
    );
    cp.mem.write(PROG, kv::ATTN_BACK_KV_FA);
    cp.mem.write(CBUF, cb);
    cp.mem.write_f32s(QKV, &x.qkv);
    cp.mem.write_f32s(DOUT, &x.dout);
    cp.mem.write_f32s(LSE, &x.lse);
    cp.mem.write_f32s(DSUM, &x.d);
    let (nq, _, np) = s.sizes().unwrap();
    cp.mem.write_f32s(DS, &vec![SENTINEL; np]);
    cp.mem.write_f32s(DQKV, &vec![SENTINEL; nq]);
    cp.mem.write_u32(SEM, 0);
    let q = ComputeQmd {
        program_va: PROG,
        registers: kv::REGISTERS,
        cbuf0_va: CBUF,
        cbuf0_size: cb.len() as u32,
        grid,
        block: kv::BLOCK,
        release: Some((SEM, 1)),
    };
    cp.mem
        .write(QMD, &q.to_bytes_with_shared(&kv::SHARED).unwrap());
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
    let ok = cp.run_gpfifo(&[(e.entry0, e.entry1)]).is_ok() && cp.mem.read_u32(SEM).unwrap() == 1;
    let dqkv = cp.mem.read_f32s(DQKV, nq).unwrap();
    let ds = cp.mem.read_f32s(DS, np).unwrap();
    Out { ok, dqkv, ds, cp }
}

#[test]
fn t446b_the_model_is_the_oracle() {
    let scale = BArgs::scale_for(64);
    for (n, &(b, t, h, grow)) in [
        (1, 64, 1, false),
        (1, 128, 2, true),
        (2, 192, 1, false),
        (1, 256, 2, true),
        (2, 128, 1, true),
    ]
    .iter()
    .enumerate()
    {
        let s = shape(b, t, h);
        let x = inputs(&s, 0x446 + n as u64, grow);
        let a = args(&s);
        let o = run(&s, &kv::cbuf(&a).unwrap(), kv::grid(&a), &x);
        assert!(o.ok, "{b} {t} {h}");
        let want = attn_flash::back(&s, &x.qkv, &x.dout, &x.lse, &x.d, scale).unwrap();
        let ld = 3 * s.c;
        for row in 0..b * t {
            for col in 0..ld {
                let got = o.dqkv[row * ld + col];
                if col < s.c {
                    assert_eq!(got, SENTINEL, "dQ column {row} {col} written");
                } else {
                    assert_eq!(
                        got.to_bits(),
                        want.dqkv[row * ld + col].to_bits(),
                        "{b} {t} {h}: {row} {col}"
                    );
                }
            }
        }
        // dS: half rows of tiles kt <= qt = the oracle's f16 bits; the second half of each segment and the tiles
        // above the diagonal untouched
        let nt = t / 64;
        for bh in 0..b * h {
            for i in 0..t {
                for kt in 0..nt {
                    let at = (bh * t + i) * t + 64 * kt;
                    let seg = &o.ds[at..at + 64];
                    if kt <= i / 64 {
                        for (k, v) in seg.iter().take(32).enumerate() {
                            let u = v.to_bits();
                            assert_eq!(u & 0xffff, u32::from(want.ds16[at + 2 * k]));
                            assert_eq!(u >> 16, u32::from(want.ds16[at + 2 * k + 1]));
                        }
                        assert!(seg[32..].iter().all(|&v| v == SENTINEL));
                    } else {
                        assert!(seg.iter().all(|&v| v == SENTINEL));
                    }
                }
            }
        }
        // the inputs unchanged
        assert_eq!(
            bits(&o.cp.mem.read_f32s(QKV, x.qkv.len()).unwrap()),
            bits(&x.qkv)
        );
        assert_eq!(
            bits(&o.cp.mem.read_f32s(LSE, x.lse.len()).unwrap()),
            bits(&x.lse)
        );
        assert_eq!(
            bits(&o.cp.mem.read_f32s(DSUM, x.d.len()).unwrap()),
            bits(&x.d)
        );
    }
}

#[test]
fn t446c_the_planted_mistake_is_caught() {
    let s = shape(1, 128, 2);
    let x = inputs(&s, 0x44c, true);
    let scale = BArgs::scale_for(64);
    let good = attn_flash::back(&s, &x.qkv, &x.dout, &x.lse, &x.d, scale).unwrap();
    let wrong = attn_flash::back_with(
        &s,
        &x.qkv,
        &x.dout,
        &x.lse,
        &x.d,
        scale,
        FlashVariant {
            no_diag_mask_back: true,
            ..FlashVariant::PROGRAM
        },
    );
    // without the mask the diagonal tile sees P > 1 above it: either a dS outside f16 (refused) or other gradients
    if let Some(w) = wrong {
        let ld = 3 * s.c;
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for row in 0..s.t {
            for col in s.c..ld {
                let (a, b) = (
                    good.dqkv[row * ld + col] as f64,
                    w.dqkv[row * ld + col] as f64,
                );
                num += (a - b) * (a - b);
                den += a * a;
            }
        }
        assert!((num / den).sqrt() > 1e-2, "{}", (num / den).sqrt());
    }
    let a = args(&s);
    let o = run(&s, &kv::cbuf(&a).unwrap(), kv::grid(&a), &x);
    assert!(o.ok);
    let ld = 3 * s.c;
    assert_eq!(o.dqkv[ld + s.c].to_bits(), good.dqkv[ld + s.c].to_bits());
}

#[test]
fn t446d_refusals_write_nothing() {
    let s = shape(1, 128, 2);
    let x = inputs(&s, 0x44d, false);
    let a = args(&s);
    let good = kv::cbuf(&a).unwrap();
    let put =
        |cb: &mut [u8], o: usize, v: &[u8]| cb[0x700 + o..0x700 + o + v.len()].copy_from_slice(v);
    let mut cases: Vec<(Vec<u8>, [u32; 3])> = Vec::new();
    let mut cb = good;
    put(&mut cb, 0x20, &(DS + 8).to_le_bytes());
    cases.push((cb.to_vec(), kv::grid(&a)));
    let mut cb = good;
    put(&mut cb, 0x34, &96u32.to_le_bytes());
    cases.push((cb.to_vec(), kv::grid(&a)));
    let mut cb = good;
    put(&mut cb, 0x10, &0u64.to_le_bytes());
    cases.push((cb.to_vec(), kv::grid(&a)));
    cases.push((good.to_vec(), [2, 2, 1]));
    cases.push((good.to_vec(), [1, 3, 1]));
    for (cb, grid) in cases {
        let o = run(&s, &cb, grid, &x);
        assert!(!o.ok, "{grid:?}");
        assert!(o.dqkv.iter().all(|&v| v == SENTINEL));
        assert!(o.ds.iter().all(|&v| v == SENTINEL));
    }
    // dqkv over qkv: refused by the host rule
    assert!(!kv::fits(&kv::Args {
        dqkv: QKV + 16,
        ..a
    }));
}
