//! T458 (PROCESOR, C-173 F, `docs/C-173_ATENTIA_PROPRIE_PLAN.md` §28; predictions P28-1 … P28-3 written before this
//! code, commit `d2a93ad`): is the FlashAttention oracle F7 much further from the f64 attention than today's
//! tensor-core chain on data shaped like the real batch (T = 512, very peaked softmax with a "sink" on key 0, tiny dO)?
//! The question comes from the board (os-630): at step 4 the gradient norm of the F7 row is 9.9 % above the witness.
//! This test only asks whether the attention ALONE, in the model, can explain that. Nothing here runs on (or simulates)
//! the board; the verdicts are printed and the hard asserts are only the ones that must hold whatever the outcome
//! (finite outputs, the reference itself sane). The predictions are judged in the plan, §28.5.

use gpu_compute::attn_flash::{self, FlashVariant};
use gpu_compute::attn_fwd_tc;
use gpu_compute::attn_tc;
use gpu_compute::layer::AttnShape;
use gpu_compute::mma::{f16_to_f32, f32_to_f16};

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

#[derive(Clone, Copy, Debug)]
enum Regime {
    /// As T441: uniform values.
    R0,
    /// Peaked softmax: Q, K four times larger (logits × 16) and a shared direction that makes key 0 a "sink".
    R1,
    /// Tiny dO (amplitude 2e-4, next to f16's smallest normal number 6.1e-5).
    R2,
    /// R1 and R2 together.
    R3,
}

fn data(s: &AttnShape, seed: u64, r: Regime) -> (Vec<f32>, Vec<f32>) {
    let mut g = Lcg(seed);
    let (t, c) = (s.t, s.c);
    let peaked = matches!(r, Regime::R1 | Regime::R3);
    let tiny = matches!(r, Regime::R2 | Regime::R3);
    let amp = if peaked { 6.0 } else { 1.5 };
    let mut qkv = vec![0.0f32; s.batch * t * 3 * c];
    for row in 0..s.batch * t {
        let pos = row % t;
        for col in 0..3 * c {
            let mut x = g.next();
            if col < 2 * c {
                x *= amp;
            } else {
                x *= 1.5;
            }
            if peaked {
                // shared direction: every query leans on it, key 0 sits on it → logit q·k0·scale ≈ 64·1·3·0.125 = 24
                if col < c {
                    x += 1.0;
                }
                if (c..2 * c).contains(&col) && pos == 0 {
                    x = 3.0 + 0.1 * x;
                }
            }
            qkv[row * 3 * c + col] = x;
        }
    }
    let damp = if tiny { 2e-4 } else { 4.0 };
    let dout = (0..s.batch * t * c).map(|_| damp * g.next()).collect();
    (qkv, dout)
}

fn r16(x: f32) -> f64 {
    f16_to_f32(f32_to_f16(x)) as f64
}

/// dqkv of the attention in f64 on the f16-rounded inputs (as T441's reference).
fn reference(s: &AttnShape, qkv: &[f32], dout: &[f32]) -> Vec<f64> {
    let (t, c, d) = (s.t, s.c, s.d());
    let ld = 3 * c;
    let mut dqkv = vec![0.0f64; qkv.len()];
    for b in 0..s.batch {
        for h in 0..s.heads {
            let at = |i: usize, off: usize, e: usize| r16(qkv[(b * t + i) * ld + off + h * d + e]);
            let q: Vec<f64> = (0..t * d).map(|k| at(k / d, 0, k % d)).collect();
            let kk: Vec<f64> = (0..t * d).map(|k| at(k / d, c, k % d)).collect();
            let v: Vec<f64> = (0..t * d).map(|k| at(k / d, 2 * c, k % d)).collect();
            let o: Vec<f64> = (0..t * d)
                .map(|k| r16(dout[(b * t + k / d) * c + h * d + k % d]))
                .collect();
            for i in 0..t {
                let xs: Vec<f64> = (0..=i)
                    .map(|j| {
                        (0..d).map(|e| q[i * d + e] * kk[j * d + e]).sum::<f64>() * SCALE as f64
                    })
                    .collect();
                let m = xs.iter().cloned().fold(f64::MIN, f64::max);
                let sum: f64 = xs.iter().map(|x| (x - m).exp()).sum();
                let p: Vec<f64> = xs.iter().map(|x| (x - m).exp() / sum).collect();
                let dp: Vec<f64> = (0..=i)
                    .map(|j| (0..d).map(|e| o[i * d + e] * v[j * d + e]).sum())
                    .collect();
                let dot: f64 = (0..=i).map(|j| p[j] * dp[j]).sum();
                for j in 0..=i {
                    let ds = p[j] * (dp[j] - dot) * SCALE as f64;
                    for e in 0..d {
                        dqkv[(b * t + i) * ld + h * d + e] += ds * kk[j * d + e];
                        dqkv[(b * t + j) * ld + c + h * d + e] += ds * q[i * d + e];
                        dqkv[(b * t + j) * ld + 2 * c + h * d + e] += p[j] * o[i * d + e];
                    }
                }
            }
        }
    }
    dqkv
}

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

fn three(dqkv: &[f32], r: &[f64], c: usize) -> [f64; 3] {
    [
        rel(dqkv, r, 3 * c, 0..c),
        rel(dqkv, r, 3 * c, c..2 * c),
        rel(dqkv, r, 3 * c, 2 * c..3 * c),
    ]
}

struct Row {
    regime: Regime,
    today: [f64; 3],
    f7: [f64; 3],
    f7_vs_today: [f64; 3],
}

fn probe(regime: Regime) -> Row {
    let s = AttnShape {
        batch: 1,
        t: 512,
        c: 64,
        heads: 1,
    };
    let (qkv, dout) = data(&s, 458, regime);
    let r = reference(&s, &qkv, &dout);
    let (p, _att) = attn_fwd_tc::fwd_model(&s, &qkv, SCALE, 0.0).expect("today fwd");
    let ds = attn_tc::back0_model(&s, &qkv, &p, &dout, SCALE).expect("today dS");
    let d_today = attn_tc::model(&s, &qkv, &p, &dout, &ds).expect("today dQKV");
    let f = attn_flash::fwd_with(&s, &qkv, SCALE, FlashVariant::PROGRAM).expect("F7 fwd");
    let d = attn_flash::dsum(&s, &dout, &f.att).expect("F7 D");
    let bk = attn_flash::back_with(&s, &qkv, &dout, &f.lse, &d, SCALE, FlashVariant::PROGRAM)
        .expect("F7 back");
    assert!(d_today.iter().chain(bk.dqkv.iter()).all(|x| x.is_finite()));
    assert!(r.iter().all(|x| x.is_finite()) && r.iter().any(|&x| x != 0.0));
    let rt: Vec<f64> = d_today.iter().map(|&x| x as f64).collect();
    Row {
        regime,
        today: three(&d_today, &r, s.c),
        f7: three(&bk.dqkv, &r, s.c),
        f7_vs_today: three(&bk.dqkv, &rt, s.c),
    }
}

#[test]
fn t458_attention_alone_against_f64_on_batch_like_data() {
    let rows: Vec<Row> = [Regime::R0, Regime::R1, Regime::R2, Regime::R3]
        .into_iter()
        .map(probe)
        .collect();
    let (mut p1, mut p2, mut p3) = (true, true, true);
    for row in &rows {
        eprintln!(
            "T458 {:?}: f64 vs today dq {:.2e} dk {:.2e} dv {:.2e} | vs F7 dq {:.2e} dk {:.2e} dv {:.2e} | F7 vs today dq {:.2e} dk {:.2e} dv {:.2e}",
            row.regime,
            row.today[0],
            row.today[1],
            row.today[2],
            row.f7[0],
            row.f7[1],
            row.f7[2],
            row.f7_vs_today[0],
            row.f7_vs_today[1],
            row.f7_vs_today[2]
        );
        for k in 0..3 {
            p1 &= row.f7[k] <= 1.5 * row.today[k];
            p2 &= row.f7_vs_today[k] <= 2e-3;
            p3 &= row.f7_vs_today[k] < 1e-2;
        }
    }
    eprintln!("T458 P28-1 {p1} | P28-2 {p2} | P28-3 {p3}");
    // P28-3 is the one the conclusion in §28 rests on: if it fails, the attention alone can move the gradient by
    // percent, and the plan says F7 stays off until a repair. Assert it, so a later change of the oracle that breaks it
    // is seen.
    assert!(
        p3,
        "P28-3 failed: F7 differs from today's chain by ≥ 1e-2 in some regime"
    );
}
