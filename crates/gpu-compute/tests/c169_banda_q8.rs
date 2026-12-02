//! C-169 §34 — T348: the search for the 8-bit noise band (step 1 of the search written after os-551, plan §33).
//! CPU against CPU: nothing here runs on a GPU and nothing here says what the board computes.
//!
//! The question: on the board, the 8-bit step sits 1.5·10⁻³ from Kronos' oracle Q3 at step 1 — about 15 % of the
//! "8-bit price" (Q3 − S141). The deduced explanation: the board's attention runs on the tensor cores (f16 inside) and
//! the 8-bit rounding of the next Linear redraws its noise from that small difference. Here: how much the f16 rounding
//! of the attention alone moves the 8-bit oracle (`train::loss_and_grad_q8_att`) on a small model that has really
//! learned something (a copy task only the attention can solve), and how that grows over 10 AdamW steps.
//!
//! Predictions R1–R8 in `docs/C-169_PAS_8BITI_PLAN.md` §34, written before this code; the result in §35.

use gpu_compute::train::{self, AdamW, Arch, AttF16, Batch};

const A: Arch = Arch {
    vocab: 512,
    ctx: 64,
    n_emb: 128,
    heads: 2,
    layers: 2,
};
const B: usize = 2;
const T: usize = 64;
/// Half of a row: the second half copies the first.
const HALF: usize = 32;
const TRAIN_STEPS: usize = 300;
const PROBE_STEPS: usize = 10;
const LR: f64 = 1e-3;
/// The pretraining's learning rate. Deviation from the plan (§35): with 1e-3 and random first halves the model did not
/// learn (R8 missed: 0.996 after 300 steps, 0.989 after 800 at 3e-3); the first half is now a deterministic chain
/// (s → 167·s + 13 mod V) and the rate 3e-3, so that there is something to learn before the attention copy.
const PRE_LR: f64 = 3e-3;
/// Extra probe batches for the spread of the step-1 ratio (an addition to the plan: one batch is one draw).
const SPREAD: usize = 8;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// The error scale of the board's rule (`nvidia_ga104::train_step::loss_scale_for`, the same formula).
fn scale() -> f32 {
    let need = ((A.vocab * B * T) as u64).div_ceil(1024);
    let e = need.max(1).next_power_of_two().trailing_zeros().min(24);
    (1u32 << e) as f32
}

fn initial() -> Vec<Vec<f32>> {
    let mut g = Rng(0x00c1_6934_2026_1202);
    A.tensors()
        .iter()
        .map(|t| {
            let n = t.elements();
            let leaf = t.name.rsplit('.').nth(1).unwrap_or("");
            if t.name.ends_with("bias") {
                vec![0.0f32; n]
            } else if leaf.starts_with("ln") {
                vec![1.0f32; n]
            } else {
                (0..n)
                    .map(|_| ((g.unit() * 2.0 - 1.0) * 0.034_641_016) as f32)
                    .collect()
            }
        })
        .collect()
}

/// One batch: every row is a chain of `HALF` symbols from a random start (s → 167·s + 13 mod V), then the chain again
/// (the copy only the attention can do across the half); inputs = row[..T], targets = row[1..].
fn batch(g: &mut Rng) -> (Vec<u32>, Vec<u32>) {
    let (mut inp, mut tgt) = (Vec::new(), Vec::new());
    for _ in 0..B {
        let mut first: Vec<u32> = vec![(g.next() % A.vocab as u64) as u32];
        while first.len() < HALF {
            let prev = *first.last().unwrap() as u64;
            first.push(((prev * 167 + 13) % A.vocab as u64) as u32);
        }
        let row: Vec<u32> = (0..=T).map(|i| first[i % HALF]).collect();
        inp.extend_from_slice(&row[..T]);
        tgt.extend_from_slice(&row[1..]);
    }
    (inp, tgt)
}

#[derive(Clone, Copy, PartialEq)]
enum V {
    /// The mixed step (M).
    Mixed,
    /// The 8-bit step (Q).
    Q8,
    /// 8 bits + the attention's output in f16 (QO).
    Q8Out,
    /// 8 bits + Q, K, V in f16 (QI).
    Q8In,
    /// Mixed + the attention's output in f16 (MO, the witness).
    MixedOut,
}

fn step(v: V, p: &[Vec<f32>], b: &Batch) -> (f32, Vec<Vec<f32>>) {
    let out = AttF16 {
        inputs: false,
        output: true,
    };
    let inp = AttF16 {
        inputs: true,
        output: false,
    };
    match v {
        V::Mixed => train::loss_and_grad_mixed(&A, p, b, scale()),
        V::Q8 => train::loss_and_grad_q8(&A, p, b, scale()),
        V::Q8Out => train::loss_and_grad_q8_att(&A, p, b, scale(), out),
        V::Q8In => train::loss_and_grad_q8_att(&A, p, b, scale(), inp),
        V::MixedOut => train::loss_and_grad_mixed_att(&A, p, b, scale(), out),
    }
    .unwrap()
}

/// Trains `TRAIN_STEPS` F32 steps on fresh copy-task batches; returns the weights and the losses.
fn pretrain() -> (Vec<Vec<f32>>, Vec<f32>) {
    let mut p = initial();
    let mut adam = AdamW::new(&p, PRE_LR, 0.9, 0.999, 1e-8, 0.1);
    let mut g = Rng(0x7a17_0000_2026_1202);
    let mut losses = Vec::with_capacity(TRAIN_STEPS);
    for _ in 0..TRAIN_STEPS {
        let (i, t) = batch(&mut g);
        let b = Batch {
            inputs: &i,
            targets: &t,
            batch: B,
            len: T,
        };
        let (l, mut gr) = train::loss_and_grad(&A, &p, &b).unwrap();
        losses.push(l);
        train::clip_grad_norm(&mut gr, 1.0);
        adam.step(&mut p, &gr).unwrap();
    }
    (p, losses)
}

struct Run {
    losses: Vec<f64>,
    grad1: Vec<Vec<f32>>,
}

/// `PROBE_STEPS` AdamW steps of variant `v` from `start`, on the same probe batches for every variant.
fn probe(v: V, start: &[Vec<f32>]) -> Run {
    let mut p = start.to_vec();
    let mut adam = AdamW::new(&p, LR, 0.9, 0.999, 1e-8, 0.1);
    let mut g = Rng(0x9b0b_e000_2026_1202);
    let mut run = Run {
        losses: Vec::new(),
        grad1: Vec::new(),
    };
    for k in 0..PROBE_STEPS {
        let (i, t) = batch(&mut g);
        let b = Batch {
            inputs: &i,
            targets: &t,
            batch: B,
            len: T,
        };
        let (l, mut gr) = step(v, &p, &b);
        run.losses.push(l as f64);
        if k == 0 {
            run.grad1 = gr.clone();
        }
        train::clip_grad_norm(&mut gr, 1.0);
        adam.step(&mut p, &gr).unwrap();
    }
    run
}

fn rel(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut n) = (0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        d += (f64::from(*x) - f64::from(*y)).powi(2);
        n += f64::from(*y).powi(2);
    }
    (d / n.max(1e-300)).sqrt()
}

/// The worst tensor (without `in_proj_bias`, as T339): ‖x − y‖ / ‖y‖.
fn worst(x: &[Vec<f32>], y: &[Vec<f32>]) -> (f64, String) {
    let mut w = (0.0f64, String::new());
    for (i, t) in A.tensors().iter().enumerate() {
        if t.name.ends_with("in_proj_bias") {
            continue;
        }
        let r = rel(&x[i], &y[i]);
        if r > w.0 {
            w = (r, t.name.clone());
        }
    }
    w
}

fn d(x: &Run, y: &Run, k: usize) -> f64 {
    ((x.losses[k] - y.losses[k]) / y.losses[k]).abs()
}

struct Probe {
    price1: f64,
    move1: f64,
    move_in1: f64,
    witness1: f64,
    g_price: (f64, String),
    g_move: (f64, String),
    move_later: f64,
    price_later: f64,
    losses_q: Vec<f64>,
}

fn measure(start: &[Vec<f32>]) -> Probe {
    let m = probe(V::Mixed, start);
    let q = probe(V::Q8, start);
    let qo = probe(V::Q8Out, start);
    let qi = probe(V::Q8In, start);
    let mo = probe(V::MixedOut, start);
    Probe {
        price1: d(&q, &m, 0),
        move1: d(&qo, &q, 0),
        move_in1: d(&qi, &q, 0),
        witness1: d(&mo, &m, 0),
        g_price: worst(&q.grad1, &m.grad1),
        g_move: worst(&qo.grad1, &q.grad1),
        move_later: (1..PROBE_STEPS).map(|k| d(&qo, &q, k)).fold(0.0, f64::max),
        price_later: (1..PROBE_STEPS).map(|k| d(&q, &m, k)).fold(0.0, f64::max),
        losses_q: q.losses,
    }
}

fn show(tag: &str, p: &Probe) {
    println!(
        "kt c348 {tag} CPU: pasul 1: pretul pe 8 biti |Q-M|/M {:.3e}; mutarea QO {:.3e} (raport {:.3}); QI {:.3e} (raport QI/QO {:.3}); martorul MO {:.3e} ({:.3} x pretul); gradientul: Q fata de M {:.3e} ({}), QO fata de Q {:.3e} ({}) = {:.3} x; pasii 2-{PROBE_STEPS}: mutarea maxima {:.3e} ({:.2} x pasul 1), pretul maxim {:.3e}; pierderile Q [{}]",
        p.price1,
        p.move1,
        p.move1 / p.price1,
        p.move_in1,
        p.move_in1 / p.move1.max(1e-300),
        p.witness1,
        p.witness1 / p.price1,
        p.g_price.0,
        p.g_price.1,
        p.g_move.0,
        p.g_move.1,
        p.g_move.0 / p.g_price.0,
        p.move_later,
        p.move_later / p.move1.max(1e-300),
        p.price_later,
        p.losses_q
            .iter()
            .map(|x| format!("{x:.5}"))
            .collect::<Vec<_>>()
            .join(" ")
    );
}

/// R7: `AttF16::NONE` is the old step, bit for bit (8 bits and mixed).
#[test]
fn t348_r7_none_is_the_old_step() {
    let mut g = Rng(0x0e70_0000_2026_1202);
    let (i, t) = batch(&mut g);
    let b = Batch {
        inputs: &i,
        targets: &t,
        batch: B,
        len: T,
    };
    let p = initial();
    let bits = |x: &(f32, Vec<Vec<f32>>)| -> Vec<u32> {
        core::iter::once(x.0.to_bits())
            .chain(x.1.iter().flatten().map(|v| v.to_bits()))
            .collect()
    };
    let q = train::loss_and_grad_q8(&A, &p, &b, scale()).unwrap();
    let qn = train::loss_and_grad_q8_att(&A, &p, &b, scale(), AttF16::NONE).unwrap();
    assert_eq!(bits(&q), bits(&qn), "R7: 8 biti");
    let m = train::loss_and_grad_mixed(&A, &p, &b, scale()).unwrap();
    let mn = train::loss_and_grad_mixed_att(&A, &p, &b, scale(), AttF16::NONE).unwrap();
    assert_eq!(bits(&m), bits(&mn), "R7: mixt");
    // And the rounding really happens (the output variant is not the old step).
    let qo = step(V::Q8Out, &p, &b);
    assert_ne!(bits(&q), bits(&qo), "R7: QO trebuie sa difere");
    println!("kt c348 R7 CPU: AttF16::NONE = pasul vechi bit cu bit (8 biti si mixt); QO difera");
}

/// R1–R6, R8: the probe on the untrained and on the trained model.
#[test]
fn t348_r1_r8_band() {
    let init = measure(&initial());
    show("neantrenat", &init);
    let (trained, losses) = pretrain();
    let first: f64 = losses[..20].iter().map(|&x| x as f64).sum::<f64>() / 20.0;
    let last: f64 = losses[TRAIN_STEPS - 20..]
        .iter()
        .map(|&x| x as f64)
        .sum::<f64>()
        / 20.0;
    println!(
        "kt c348 R8 CPU: antrenarea F32 {TRAIN_STEPS} pasi: media primilor 20 {first:.4}, a ultimilor 20 {last:.4} ({:.3})",
        last / first
    );
    let tr = measure(&trained);
    show("antrenat", &tr);
    let si = spread(&initial());
    let st = spread(&trained);
    println!(
        "kt c348 imprastierea CPU ({SPREAD} loturi, doar pasul 1): mutarea QO / pretul: neantrenat median {:.3} [{:.3} … {:.3}], antrenat median {:.3} [{:.3} … {:.3}]; QI / pretul: neantrenat median {:.3}, antrenat median {:.3}; pretul median: neantrenat {:.3e}, antrenat {:.3e}",
        si.0[SPREAD / 2],
        si.0[0],
        si.0[SPREAD - 1],
        st.0[SPREAD / 2],
        st.0[0],
        st.0[SPREAD - 1],
        si.1[SPREAD / 2],
        st.1[SPREAD / 2],
        si.2[SPREAD / 2],
        st.2[SPREAD / 2]
    ); // Regression bounds, set AFTER the measurement (plan §35), not predictions. The computation is deterministic.
    assert!(
        last / first < 0.6,
        "R8: modelul n-a invatat ({:.3})",
        last / first
    );
    assert!(
        tr.price1 > 0.0 && tr.move1 > 0.0,
        "pretul si mutarea nu sunt zero"
    );
    let r1 = tr.move1 / tr.price1;
    assert!((0.05..=0.5).contains(&r1), "R1: raportul {r1:.3}");
    // R2 holds trivially: the mixed step already rounds the inputs of `out` to f16, so MO = M bit for bit.
    assert_eq!(tr.witness1, 0.0, "R2: MO = M");
    assert!(tr.move_later >= 2.0 * tr.move1, "R4");
    assert!(tr.price1 > init.price1, "R6");
}

/// Step 1 only, on `SPREAD` other batches: sorted (QO move / price, QI move / price, price).
fn spread(p: &[Vec<f32>]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut g = Rng(0x5b4e_ad00_2026_1202);
    let (mut ro, mut ri, mut pr) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..SPREAD {
        let (i, t) = batch(&mut g);
        let b = Batch {
            inputs: &i,
            targets: &t,
            batch: B,
            len: T,
        };
        let m = step(V::Mixed, p, &b).0 as f64;
        let q = step(V::Q8, p, &b).0 as f64;
        let qo = step(V::Q8Out, p, &b).0 as f64;
        let qi = step(V::Q8In, p, &b).0 as f64;
        let price = ((q - m) / m).abs();
        ro.push(((qo - q) / q).abs() / price);
        ri.push(((qi - q) / q).abs() / price);
        pr.push(price);
    }
    for v in [&mut ro, &mut ri, &mut pr] {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    }
    (ro, ri, pr)
}
