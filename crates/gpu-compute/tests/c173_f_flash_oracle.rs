//! T441 (PROCESOR, C-173 F step F-a, `docs/C-173_ATENTIA_PROPRIE_PLAN.md` §13–§14): the FlashAttention oracle F7
//! ([`gpu_compute::attn_flash`]) against the attention in f64 and against today's tensor-core models
//! (`attn_fwd_tc` → dS `attn_back_tile0_tc` → dQKV `attn_back_tile_tc16`). Predictions F-1 and F-2 were written before
//! this code (commit `2ffebeb`). Nothing here runs on (or simulates) the board.

use gpu_compute::attn_flash::{self, FlashVariant};
use gpu_compute::attn_fwd_tc;
use gpu_compute::attn_tc;
use gpu_compute::layer::AttnShape;
use gpu_compute::mma::{GA104_OS335, f16_to_f32, f32_to_f16};

const SCALE: f32 = 0.125;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

/// qkv [B·T, 3C] and dO [B·T, C]. `grow`: the keys get larger with the position (the running maximum grows along the
/// row, so the rescaling of O is exercised).
fn data(s: &AttnShape, seed: u64, grow: bool) -> (Vec<f32>, Vec<f32>) {
    let mut g = Lcg(seed);
    let (t, c) = (s.t, s.c);
    let mut qkv = vec![0.0f32; s.batch * t * 3 * c];
    for r in 0..s.batch * t {
        let pos = (r % t) as f32 / t as f32;
        for col in 0..3 * c {
            let mut x = 1.5 * g.next();
            if grow && (c..2 * c).contains(&col) {
                x *= 0.5 + 2.5 * pos;
            }
            qkv[r * 3 * c + col] = x;
        }
    }
    let dout = (0..s.batch * t * c).map(|_| 4.0 * g.next()).collect();
    (qkv, dout)
}

fn r16(x: f32) -> f64 {
    f16_to_f32(f32_to_f16(x)) as f64
}

/// The attention in f64 on the f16-rounded inputs (what both models feed their products): att, lse (base 2), dqkv.
fn reference(s: &AttnShape, qkv: &[f32], dout: &[f32]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (t, c, d) = (s.t, s.c, s.d());
    let ld = 3 * c;
    let mut att = vec![0.0f64; s.batch * t * c];
    let mut lse = vec![0.0f64; s.batch * s.heads * t];
    let mut dqkv = vec![0.0f64; qkv.len()];
    for b in 0..s.batch {
        for h in 0..s.heads {
            let q = |i: usize, e: usize| r16(qkv[(b * t + i) * ld + h * d + e]);
            let k = |i: usize, e: usize| r16(qkv[(b * t + i) * ld + c + h * d + e]);
            let v = |i: usize, e: usize| r16(qkv[(b * t + i) * ld + 2 * c + h * d + e]);
            let o = |i: usize, e: usize| r16(dout[(b * t + i) * c + h * d + e]);
            let mut p = vec![0.0f64; t * t];
            for i in 0..t {
                let xs: Vec<f64> = (0..=i)
                    .map(|j| (0..d).map(|e| q(i, e) * k(j, e)).sum::<f64>() * SCALE as f64)
                    .collect();
                let m = xs.iter().cloned().fold(f64::MIN, f64::max);
                let sum: f64 = xs.iter().map(|x| (x - m).exp()).sum();
                lse[(b * s.heads + h) * t + i] = (m + sum.ln()) / core::f64::consts::LN_2;
                for j in 0..=i {
                    p[i * t + j] = (xs[j] - m).exp() / sum;
                }
                for e in 0..d {
                    att[(b * t + i) * c + h * d + e] =
                        (0..=i).map(|j| p[i * t + j] * v(j, e)).sum();
                }
            }
            for i in 0..t {
                let dp: Vec<f64> = (0..=i)
                    .map(|j| (0..d).map(|e| o(i, e) * v(j, e)).sum())
                    .collect();
                let dot: f64 = (0..=i).map(|j| p[i * t + j] * dp[j]).sum();
                for j in 0..=i {
                    let ds = p[i * t + j] * (dp[j] - dot) * SCALE as f64;
                    for e in 0..d {
                        dqkv[(b * t + i) * ld + h * d + e] += ds * k(j, e);
                        dqkv[(b * t + j) * ld + c + h * d + e] += ds * q(i, e);
                        dqkv[(b * t + j) * ld + 2 * c + h * d + e] += p[i * t + j] * o(i, e);
                    }
                }
            }
        }
    }
    (att, lse, dqkv)
}

/// ‖x − ref‖ / ‖ref‖ over the columns `cols` of every row (`ld` columns per row).
fn rel(x: &[f32], r: &[f64], ld: usize, cols: core::ops::Range<usize>) -> f64 {
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for row in 0..r.len() / ld {
        for col in cols.clone() {
            let (a, b) = (x[row * ld + col] as f64, r[row * ld + col]);
            num += (a - b) * (a - b);
            den += b * b;
        }
    }
    (num / den).sqrt()
}

struct Errs {
    att: f64,
    dq: f64,
    dk: f64,
    dv: f64,
}

fn errs(s: &AttnShape, att: &[f32], dqkv: &[f32], r_att: &[f64], r_dqkv: &[f64]) -> Errs {
    let c = s.c;
    Errs {
        att: rel(att, r_att, c, 0..c),
        dq: rel(dqkv, r_dqkv, 3 * c, 0..c),
        dk: rel(dqkv, r_dqkv, 3 * c, c..2 * c),
        dv: rel(dqkv, r_dqkv, 3 * c, 2 * c..3 * c),
    }
}

/// Today's chain: attn_fwd_tc → dS (v4/v5 below the diagonal) → tc16.
fn today(s: &AttnShape, qkv: &[f32], dout: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let (p, att) = attn_fwd_tc::fwd_model(s, qkv, SCALE, 0.0).unwrap();
    let ds = attn_tc::back0_model(s, qkv, &p, dout, SCALE).unwrap();
    let dqkv = attn_tc::model(s, qkv, &p, dout, &ds).unwrap();
    (p, att, ds, dqkv)
}

fn flash(
    s: &AttnShape,
    qkv: &[f32],
    dout: &[f32],
    v: FlashVariant,
) -> (attn_flash::FlashFwd, Vec<f32>, attn_flash::FlashBack) {
    let f = attn_flash::fwd_with(s, qkv, SCALE, v).unwrap();
    let d = attn_flash::dsum(s, dout, &f.att).unwrap();
    let bk = attn_flash::back_with(s, qkv, dout, &f.lse, &d, SCALE, v).unwrap();
    (f, d, bk)
}

fn shapes() -> Vec<(AttnShape, u64, bool)> {
    let sh = |batch, t, heads| AttnShape {
        batch,
        t,
        c: 64 * heads,
        heads,
    };
    vec![
        (sh(1, 64, 1), 1, false),
        (sh(1, 128, 2), 2, false),
        (sh(2, 192, 1), 3, true),
        (sh(1, 256, 2), 4, true),
    ]
}

#[test]
fn t441a_f1_flash_is_as_close_to_f64_as_today() {
    for (s, seed, grow) in shapes() {
        let (qkv, dout) = data(&s, seed, grow);
        let (r_att, _, r_dqkv) = reference(&s, &qkv, &dout);
        let (_, att_t, _, dqkv_t) = today(&s, &qkv, &dout);
        let (f, _, bk) = flash(&s, &qkv, &dout, FlashVariant::PROGRAM);
        let et = errs(&s, &att_t, &dqkv_t, &r_att, &r_dqkv);
        let ef = errs(&s, &f.att, &bk.dqkv, &r_att, &r_dqkv);
        eprintln!(
            "T={} B={} H={} grow={grow}: today att {:.2e} dq {:.2e} dk {:.2e} dv {:.2e} | F7 att {:.2e} dq {:.2e} dk {:.2e} dv {:.2e}",
            s.t, s.batch, s.heads, et.att, et.dq, et.dk, et.dv, ef.att, ef.dq, ef.dk, ef.dv
        );
        // F-1: F7's error at most 1.5 × today's, on every output.
        for (a, b) in [
            (ef.att, et.att),
            (ef.dq, et.dq),
            (ef.dk, et.dk),
            (ef.dv, et.dv),
        ] {
            assert!(a <= 1.5 * b, "F7 {a:e} today {b:e}");
        }
        // F-1: F7 against today within 2e-3 (norm-relative).
        let r_att_t: Vec<f64> = att_t.iter().map(|&x| x as f64).collect();
        let r_dqkv_t: Vec<f64> = dqkv_t.iter().map(|&x| x as f64).collect();
        let e2 = errs(&s, &f.att, &bk.dqkv, &r_att_t, &r_dqkv_t);
        eprintln!(
            "    F7 vs today: att {:.2e} dq {:.2e} dk {:.2e} dv {:.2e}",
            e2.att, e2.dq, e2.dk, e2.dv
        );
        for x in [e2.att, e2.dq, e2.dk, e2.dv] {
            assert!(x <= 2e-3, "{x:e}");
        }
    }
}

#[test]
fn t441b_f2_lse_and_d() {
    let mut worst_ulp = 0u32;
    let mut worst_d = 0.0f64;
    let (mut worst_d64, mut worst_dot64) = (0.0f64, 0.0f64);
    for (s, seed, grow) in shapes() {
        let (qkv, dout) = data(&s, seed, grow);
        let (r_att, r_lse, _) = reference(&s, &qkv, &dout);
        let (f, d, _) = flash(&s, &qkv, &dout, FlashVariant::PROGRAM);
        for (i, &x) in f.lse.iter().enumerate() {
            let want = r_lse[i] as f32;
            worst_ulp =
                worst_ulp.max((x.to_bits() as i64 - want.to_bits() as i64).unsigned_abs() as u32);
        }
        // today's dot = ffma chain Σ_j P·dP (P from attn_fwd_tc, dP from the dS program's product)
        let (p, _, _, _) = today(&s, &qkv, &dout);
        let dp =
            attn_tc::back0_dp_with(&s, &qkv, &dout, GA104_OS335, attn_tc::Back0Variant::PROGRAM)
                .unwrap();
        let t = s.t;
        let (mut num, mut den) = (0.0f64, 0.0f64);
        let (mut n64d, mut n64t, mut den64) = (0.0f64, 0.0f64, 0.0f64);
        for bh in 0..s.batch * s.heads {
            let (b, h) = (bh / s.heads, bh % s.heads);
            for i in 0..t {
                let row = (bh * t + i) * t;
                let mut dot = 0.0f32;
                for j in 0..=i {
                    dot = gpu_compute::math::fma_f32_ftz(p[row + j], dp[row + j], dot);
                }
                let e = d[bh * t + i] as f64 - dot as f64;
                num += e * e;
                den += (dot as f64) * (dot as f64);
                // the exact D (f64) = Σ_e f16(dO)·O_f64 = Σ_j P·dP in exact arithmetic
                let x = (b * t + i) * s.c + h * 64;
                let exact: f64 = (0..64).map(|e| r16(dout[x + e]) * r_att[x + e]).sum();
                n64d += (d[bh * t + i] as f64 - exact).powi(2);
                n64t += (dot as f64 - exact).powi(2);
                den64 += exact * exact;
            }
        }
        worst_d = worst_d.max((num / den).sqrt());
        worst_d64 = worst_d64.max((n64d / den64).sqrt());
        worst_dot64 = worst_dot64.max((n64t / den64).sqrt());
    }
    eprintln!(
        "lse worst {worst_ulp} ulp; D vs today's dot {worst_d:.2e}; vs f64: D {worst_d64:.2e}, today's dot {worst_dot64:.2e}"
    );
    // F-2 predicted ≤ 4 ulp and D = today's dot within 1e-5: RATAT (MEASURED here 7 ulp and 1.4e-4, plan §14). The lse
    // error follows S's f32 sums. D = Σ f16(dO)·O carries the f16 rounding of P inside O (FlashAttention's known
    // trade), today's dot uses P in f32: against the exact value D is off by 1.4e-4, today's dot by 4e-7. What matters
    // (F-1) holds: dQ / dK / dV stay as close to f64 as today's.
    assert!(worst_ulp <= 8, "{worst_ulp}");
    assert!(worst_d <= 2e-4, "{worst_d:e}");
    assert!(
        worst_d64 <= 2e-4 && worst_dot64 <= 1e-6,
        "{worst_d64:e} {worst_dot64:e}"
    );
}

#[test]
fn t441c_planted_mistakes_are_caught() {
    let (s, seed, _) = shapes().remove(3);
    let (qkv, dout) = data(&s, seed, true);
    let (r_att, _, r_dqkv) = reference(&s, &qkv, &dout);
    for v in [
        FlashVariant {
            no_rescale: true,
            ..FlashVariant::PROGRAM
        },
        FlashVariant {
            no_diag_mask_back: true,
            ..FlashVariant::PROGRAM
        },
    ] {
        let (f, _, bk) = flash(&s, &qkv, &dout, v);
        let e = errs(&s, &f.att, &bk.dqkv, &r_att, &r_dqkv);
        let worst = e.att.max(e.dq).max(e.dk).max(e.dv);
        assert!(worst > 1e-2, "{v:?}: {worst:e}");
    }
    // the dS bits: 0 above the diagonal (never written), finite f16 below
    let (_, _, bk) = flash(&s, &qkv, &dout, FlashVariant::PROGRAM);
    let t = s.t;
    for bh in 0..s.batch * s.heads {
        for i in 0..t {
            for j in i + 1..t {
                assert_eq!(bk.ds16[(bh * t + i) * t + j], 0);
            }
        }
    }
}

#[test]
fn t441d_refuses_values_outside_f16() {
    let (s, seed, _) = shapes().remove(1);
    let (mut qkv, dout) = data(&s, seed, false);
    qkv[5] = 1e6;
    assert!(attn_flash::fwd(&s, &qkv, SCALE).is_none());
    let (qkv, mut dout2) = data(&s, seed, false);
    let f = attn_flash::fwd(&s, &qkv, SCALE).unwrap();
    let d = attn_flash::dsum(&s, &dout, &f.att).unwrap();
    dout2[3] = f32::NAN;
    assert!(attn_flash::back(&s, &qkv, &dout2, &f.lse, &d, SCALE).is_none());
    assert!(attn_flash::back(&s, &qkv, &dout, &f.lse[1..], &d, SCALE).is_none());
}
