//! T445a–d — C-173 F step F-c, part 1 (`docs/C-173_ATENTIA_PROPRIE_PLAN.md` §13, predictions F-1…F-7 written before
//! any code, `2ffebeb`; §16 for this step): `attn_dsum` (`tools/nak/attn_dsum.comp`), D = Σ_e f16(dO)·O per row of a
//! head. **SIMULARE** (F-3 for this program):
//! (a) the threads, from the GLSL index formulas: the 256 threads × 4 loads cover the 64 × 64 tile of dO and of O once;
//!     the padded rows (33 / 65 words) give the 32 threads of a warp 32 different banks at every step of the walk;
//! (b) through our QMD + pushbuffer: the stand-in = the oracle `gpu_compute::attn_flash::dsum` bit for bit, shapes
//!     T = 64…256, B = 1–2, H = 1–3; nothing written outside D (sentinels around it, dO and O unchanged);
//! (c) the planted mistake is caught: D with dO NOT rounded to f16 differs from the oracle (so (b) is not blind);
//! (d) d ≠ 64, a misaligned D, D over O or a grid past T / 64 is refused, nothing written.
//! What the CPU model cannot show: that the board gives these bits (an `ffma` chain: the same IEEE operation on the
//! board, but only the board row shows it). Nothing here runs on the RTX 3070 Ti.

use gpu_compute::attn_flash;
use gpu_compute::layer::AttnShape;
use gpu_compute::math::fma_f32_ftz;
use gpu_sim::cmdproc::{ATTN_DSUM_NEEDS, CommandProcessor, attn_dsum_on_cpu};
use nvidia_ga104::attn_dsum as ds;
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::qmd::ComputeQmd;
use nvidia_rm570::regs::clc7c0 as c;

const PROG: u64 = 0x10_0000;
const CBUF: u64 = 0x20_0000;
const SEM: u64 = 0x30_0000;
const QMD: u64 = 0x31_0000;
const PUSH: u64 = 0x32_0000;
const DOUT: u64 = 0x100_0000;
const ATT: u64 = 0x200_0000;
/// D, with 16 sentinel floats before and after.
const DSUM: u64 = 0x400_0000;
const SENTINEL: f32 = -12345.0;

#[test]
fn t445a_loads_and_banks() {
    // e = lid + 256 s -> row e / 16, columns 4 (e % 16) .. +3: every element of the 64 x 64 tile once
    let mut seen = [0u8; 64 * 64];
    for lid in 0..256 {
        for s in 0..4 {
            let e = lid + 256 * s;
            let (r, x) = (e >> 4, (e & 15) << 2);
            for i in 0..4 {
                seen[r * 64 + x + i] += 1;
            }
        }
    }
    assert!(seen.iter().all(|&n| n == 1));
    // the walk: thread lid reads dO word lid * 33 + k and O words lid * 65 + 2 k (+1): 32 banks per warp
    for w in 0..2 {
        for k in 0..32 {
            for off in [0usize, 1] {
                let mut b_do = [false; 32];
                let mut b_o = [false; 32];
                for l in 0..32 {
                    let lid = 32 * w + l;
                    let a = lid * 33 + k;
                    let o = 2112 + lid * 65 + 2 * k + off;
                    assert!(!b_do[a % 32] && !b_o[o % 32]);
                    b_do[a % 32] = true;
                    b_o[o % 32] = true;
                }
            }
        }
    }
    // the two areas do not overlap and fit the declared size
    let last = |rows: usize, stride: usize, cols: usize| (rows - 1) * stride + cols - 1;
    assert!(last(64, 33, 32) < 64 * 33);
    assert!(last(64, 65, 64) < 4160);
    assert_eq!(ds::SHARED.bytes, (2112 + 4160) * 4);
}

fn shape(batch: usize, t: usize, heads: usize) -> AttnShape {
    AttnShape {
        batch,
        t,
        c: 64 * heads,
        heads,
    }
}

fn args(s: &AttnShape) -> ds::Args {
    ds::Args {
        dout: DOUT,
        att: ATT,
        dsum: DSUM,
        batch: s.batch as u32,
        t: s.t as u32,
        c: s.c as u32,
        heads: s.heads as u32,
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

fn data(s: &AttnShape, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let n = s.batch * s.t * s.c;
    let mut r = rng(seed);
    // dO with values that are not f16 already (so the rounding matters), O like a softmax-weighted V
    let dout: Vec<f32> = (0..n).map(|_| 0.013 * r() + 1e-4 * r()).collect();
    let att: Vec<f32> = (0..n).map(|_| 0.7 * r()).collect();
    (dout, att)
}

/// One launch through the command processor; `false` if refused. Returns D with its sentinels (16 + B·H·T + 16).
fn run(
    s: &AttnShape,
    cb: &[u8],
    grid: [u32; 3],
    dout: &[f32],
    att: &[f32],
) -> (bool, Vec<f32>, CommandProcessor) {
    let mut cp = CommandProcessor::new();
    cp.register_program_with_needs(ds::ATTN_DSUM, attn_dsum_on_cpu, ATTN_DSUM_NEEDS);
    cp.mem.write(PROG, ds::ATTN_DSUM);
    cp.mem.write(CBUF, cb);
    cp.mem.write_f32s(DOUT, dout);
    cp.mem.write_f32s(ATT, att);
    let nd = s.batch * s.heads * s.t;
    cp.mem.write_f32s(DSUM - 64, &vec![SENTINEL; nd + 32]);
    cp.mem.write_u32(SEM, 0);
    let q = ComputeQmd {
        program_va: PROG,
        registers: ds::REGISTERS,
        cbuf0_va: CBUF,
        cbuf0_size: cb.len() as u32,
        grid,
        block: ds::BLOCK,
        release: Some((SEM, 1)),
    };
    cp.mem
        .write(QMD, &q.to_bytes_with_shared(&ds::SHARED).unwrap());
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
    let out = cp.mem.read_f32s(DSUM - 64, nd + 32).unwrap();
    (ok, out, cp)
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn t445b_the_model_is_the_oracle() {
    for (i, &(b, t, h)) in [
        (1, 64, 1),
        (1, 128, 2),
        (2, 192, 1),
        (2, 256, 3),
        (1, 512, 2),
    ]
    .iter()
    .enumerate()
    {
        let s = shape(b, t, h);
        let (dout, att) = data(&s, 0x445 + i as u64);
        let a = args(&s);
        let (ok, out, cp) = run(&s, &ds::cbuf(&a).unwrap(), ds::grid(&a), &dout, &att);
        assert!(ok, "{b} {t} {h}");
        let want = attn_flash::dsum(&s, &dout, &att).unwrap();
        let nd = want.len();
        assert_eq!(bits(&out[16..16 + nd]), bits(&want), "{b} {t} {h}");
        assert!(
            out[..16]
                .iter()
                .chain(&out[16 + nd..])
                .all(|&x| x == SENTINEL)
        );
        assert_eq!(
            bits(&cp.mem.read_f32s(DOUT, dout.len()).unwrap()),
            bits(&dout)
        );
        assert_eq!(bits(&cp.mem.read_f32s(ATT, att.len()).unwrap()), bits(&att));
    }
}

#[test]
fn t445c_the_planted_mistake_is_caught() {
    let s = shape(1, 128, 2);
    let (dout, att) = data(&s, 0x44c);
    let want = attn_flash::dsum(&s, &dout, &att).unwrap();
    // the same chain with dO in f32 (not rounded to f16 as the products see it)
    let mut wrong = vec![0.0f32; want.len()];
    for h in 0..s.heads {
        for i in 0..s.t {
            let row = i * s.c + 64 * h;
            let mut acc = 0.0f32;
            for e in 0..64 {
                acc = fma_f32_ftz(dout[row + e], att[row + e], acc);
            }
            wrong[h * s.t + i] = acc;
        }
    }
    let differ = want
        .iter()
        .zip(&wrong)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert!(differ > want.len() / 2, "{differ} of {}", want.len());
    let a = args(&s);
    let (ok, out, _) = run(&s, &ds::cbuf(&a).unwrap(), ds::grid(&a), &dout, &att);
    assert!(ok);
    assert_ne!(bits(&out[16..16 + want.len()]), bits(&wrong));
}

#[test]
fn t445d_refusals_write_nothing() {
    let s = shape(1, 128, 2);
    let (dout, att) = data(&s, 0x44d);
    let a = args(&s);
    let good = ds::cbuf(&a).unwrap();
    let put =
        |cb: &mut [u8], o: usize, v: &[u8]| cb[0x700 + o..0x700 + o + v.len()].copy_from_slice(v);
    let mut cases: Vec<(Vec<u8>, [u32; 3])> = Vec::new();
    let mut cb = good;
    put(&mut cb, 0x10, &(DSUM + 4).to_le_bytes());
    cases.push((cb.to_vec(), ds::grid(&a)));
    let mut cb = good;
    put(&mut cb, 0x1c, &96u32.to_le_bytes()); // C = 96 with H = 2: d = 48
    cases.push((cb.to_vec(), ds::grid(&a)));
    let mut cb = good;
    put(&mut cb, 0x10, &(ATT + 16).to_le_bytes());
    cases.push((cb.to_vec(), ds::grid(&a)));
    cases.push((good.to_vec(), [3, 2, 1]));
    for (cb, grid) in cases {
        let (ok, out, cp) = run(&s, &cb, grid, &dout, &att);
        assert!(!ok, "{grid:?}");
        assert!(out.iter().all(|&x| x == SENTINEL));
        assert_eq!(bits(&cp.mem.read_f32s(ATT, att.len()).unwrap()), bits(&att));
    }
}
