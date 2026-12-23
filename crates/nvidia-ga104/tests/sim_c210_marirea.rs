//! C-210 G-1 (`docs/C-210_G1_MARIREA.md`), T499, **SIMULARE**: growing a trained Kronos (`model_mare::grow`) keeps
//! what it learned — the new layers copy the layer below with their four outputs at zero, so they add exactly 0 to the
//! residual stream, and every row's loss of the grown model is the old model's, bit for bit (on the simulated board's
//! mixed step and on the CPU's f32 oracle). Predictions G1–G5 written before this code (§3 of the note). Same small
//! shape as T495. Nothing here runs on the RTX 3070 Ti.

use std::sync::OnceLock;

use gpu_compute::train::{self as tr, Batch};
use gpu_compute::train::{AdamW, Arch, Recipe};
use gpu_sim::cmdproc::{
    CommandProcessor, GNORM_NEEDS, LN_BACK_NEEDS, LN_BACK_RES_NEEDS, LN_FWD_NEEDS,
    MM_TC_GELU_NEEDS, MM_TC_NEEDS, MM_TRAIN_GELU_NEEDS, MM_TRAIN_NEEDS, Needs, XENT_NEEDS,
    attn_back_on_cpu, attn_back_tile_on_cpu, attn_back_tile0_on_cpu, attn_fwd_on_cpu,
    attn_fwd_tile_on_cpu, attn_p_on_cpu, attn_p_tile_on_cpu, colsum_on_cpu, emb_back_on_cpu,
    emb_fwd_on_cpu, gelu_tr_on_cpu, gnorm_on_cpu, ln_back_on_cpu, ln_back_res_on_cpu,
    ln_fwd_on_cpu, mm_tc_gelu_on_cpu, mm_tc_on_cpu, mm_train_gelu_on_cpu, mm_train_on_cpu,
    opt_step_on_cpu, vadd_on_cpu, xent_on_cpu,
};
use nvidia_ga104::mm_tc::MM_TC;
use nvidia_ga104::mm_tc_gelu::MM_TC_GELU;
use nvidia_ga104::model_mare::{self as mm, NewLayer, Placement};
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::train_step::{
    self as ts, LOSS_SCALE, MixedLaunch, PROGRAMS_ALL_FUSED2, Plan, Prog,
};
use nvidia_ga104::transfer;
use nvidia_rm570::regs::clc7c0 as c;

const MINI: Arch = Arch {
    vocab: 16_384,
    ctx: 32,
    n_emb: 64,
    heads: 4,
    layers: 2,
};
const B: usize = 2;
const T: usize = 32;
/// Batches generated (3 optimizer steps × 4 micro-batches).
const NB: usize = 12;
/// Training batches 0..TRAIN, held-out batches TRAIN..TRAIN + HELD.
const TRAIN: usize = 4;
const HELD: usize = 3;
const LR: f64 = 1e-3;
const INIT_HALF_WIDTH: f64 = 0.034_641_016;
const S: f32 = LOSS_SCALE;

const VA: u64 = nvidia_ga104::mmu::VA_BASE;
const ZONE: u64 = VA + 0x20_0000;
const REC: u64 = VA + 0x30_0000;
const PUSH: u64 = VA + 0x32_0000;
const PROGS: u64 = VA + 0x40_0000;
/// `mm_tc` / `mm_tc_gelu` after the 23 programs of `PROGRAMS_ALL_FUSED2` (as T199 / T207).
const TC: u64 = PROGS + 0x1_0000 * 23;
const TCG: u64 = PROGS + 0x1_0000 * 24;
const HEAP: u64 = VA + 0x100_0000;

fn prog_va(p: Prog) -> u64 {
    PROGS + 0x1_0000 * p.index() as u64
}

fn needs(s: nvidia_ga104::qmd::SharedMemory) -> Needs {
    Needs {
        shared_bytes: s.bytes,
        barriers: u32::from(s.barriers),
    }
}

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

fn initial() -> Vec<Vec<f32>> {
    let mut g = Rng(0x00c1_9e10_2026_1124);
    MINI.tensors()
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
                    .map(|_| ((g.unit() * 2.0 - 1.0) * INIT_HALF_WIDTH) as f32)
                    .collect()
            }
        })
        .collect()
}

/// `NB` different batches (two rows of 33 symbols each). Batch 3 repeats symbols on purpose (only 8 distinct), so
/// the token segment count changes a lot between steps.
fn batches() -> &'static Vec<(Vec<u32>, Vec<u32>)> {
    static D: OnceLock<Vec<(Vec<u32>, Vec<u32>)>> = OnceLock::new();
    D.get_or_init(|| {
        let mut g = Rng(0x5eed_0000_0000_0204);
        (0..NB)
            .map(|k| {
                let (mut inp, mut tgt) = (Vec::new(), Vec::new());
                for _ in 0..B {
                    let row: Vec<u32> = (0..=T)
                        .map(|_| {
                            let r = g.next();
                            if k == 3 {
                                (r % 8) as u32 * 997
                            } else {
                                (r % MINI.vocab as u64) as u32
                            }
                        })
                        .collect();
                    inp.extend_from_slice(&row[..T]);
                    tgt.extend_from_slice(&row[1..]);
                }
                (inp, tgt)
            })
            .collect()
    })
}

fn board() -> CommandProcessor {
    ts::check_programs().expect("SHA-256 programe");
    let mut cp = CommandProcessor::new();
    for p in PROGRAMS_ALL_FUSED2 {
        let code = p.code();
        let sh = || needs(p.shared().unwrap());
        match p {
            Prog::MmTrain => cp.register_program_with_needs(code, mm_train_on_cpu, MM_TRAIN_NEEDS),
            Prog::Xent => cp.register_program_with_needs(code, xent_on_cpu, XENT_NEEDS),
            Prog::LnFwd => cp.register_program_with_needs(code, ln_fwd_on_cpu, LN_FWD_NEEDS),
            Prog::LnBack => cp.register_program_with_needs(code, ln_back_on_cpu, LN_BACK_NEEDS),
            Prog::Colsum => cp.register_program(code, colsum_on_cpu),
            Prog::GeluTr => cp.register_program(code, gelu_tr_on_cpu),
            Prog::AttnFwd => cp.register_program(code, attn_fwd_on_cpu),
            Prog::AttnBack => cp.register_program(code, attn_back_on_cpu),
            Prog::EmbFwd => cp.register_program(code, emb_fwd_on_cpu),
            Prog::EmbBack => cp.register_program(code, emb_back_on_cpu),
            Prog::Gnorm => cp.register_program_with_needs(code, gnorm_on_cpu, GNORM_NEEDS),
            Prog::OptStep => cp.register_program(code, opt_step_on_cpu),
            Prog::Vadd => cp.register_program(code, vadd_on_cpu),
            Prog::AttnP => cp.register_program(code, attn_p_on_cpu),
            Prog::AttnFwdTile2 | Prog::AttnFwdTile3 => {
                cp.register_program_with_needs(code, attn_fwd_tile_on_cpu, sh())
            }
            Prog::AttnBackTile0_2 | Prog::AttnBackTile0_3 => {
                cp.register_program_with_needs(code, attn_back_tile0_on_cpu, sh())
            }
            Prog::AttnBackTile2 | Prog::AttnBackTile3 => {
                cp.register_program_with_needs(code, attn_back_tile_on_cpu, sh())
            }
            Prog::AttnPTile => cp.register_program_with_needs(code, attn_p_tile_on_cpu, sh()),
            Prog::LnBackRes => {
                cp.register_program_with_needs(code, ln_back_res_on_cpu, LN_BACK_RES_NEEDS)
            }
            Prog::MmTrainGelu => {
                cp.register_program_with_needs(code, mm_train_gelu_on_cpu, MM_TRAIN_GELU_NEEDS)
            }
            other => unreachable!("nu e in PROGRAMS_ALL_FUSED2: {other:?}"),
        };
        cp.mem.write(prog_va(p), code);
    }
    cp.register_program_with_needs(MM_TC, mm_tc_on_cpu, MM_TC_NEEDS);
    cp.mem.write(TC, MM_TC);
    cp.register_program_with_needs(MM_TC_GELU, mm_tc_gelu_on_cpu, MM_TC_GELU_NEEDS);
    cp.mem.write(TCG, MM_TC_GELU);
    cp
}

fn submit(cp: &mut CommandProcessor, first: &mut u32, launches: &[MixedLaunch]) {
    let (zone, qmds) = ts::pack_mixed_gelu(launches, prog_va, TC, TCG, ZONE).unwrap();
    assert!(zone.len() as u64 <= REC - ZONE, "zona de control prea mare");
    cp.mem.write(ZONE, &zone);
    let n = launches.len();
    cp.mem.write(REC, &vec![0u8; 16 * (n + 1)]);
    let mut w = vec![0u32; 2 + transfer::sequence_words_fresh(n)];
    let mut pb = PushBuf::new(&mut w);
    pb.inc(1, c::NVC7C0_SET_OBJECT, &[c::AMPERE_COMPUTE_B])
        .unwrap();
    transfer::encode_sequence_fresh(&mut pb, &qmds, REC, *first).unwrap();
    let nw = pb.len();
    let bytes: Vec<u8> = w[..nw].iter().flat_map(|x| x.to_le_bytes()).collect();
    cp.mem.write(PUSH, &bytes);
    let e = push::gpfifo_entry(PUSH, nw as u32, false).unwrap();
    cp.run_gpfifo(&[(e.entry0, e.entry1)]).unwrap();
    *first = first.wrapping_add(n as u32 + 1);
}

fn put(cp: &mut CommandProcessor, set: Vec<(u64, Vec<u8>)>) {
    for (va, bytes) in set {
        cp.mem.write(va, &bytes);
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    /// `Plan::new` + `resident`.
    Plain,
    /// `Plan::new` + both fusions (`mm_tc_gelu` in the mixed list) + `resident`.
    Fused,
}

fn base_plan(kind: Kind, a: Arch) -> Plan {
    let x = &batches()[0].0;
    let p = Plan::new(a, B, T, x, HEAP).unwrap();
    match kind {
        Kind::Plain => p.resident().unwrap(),
        Kind::Fused => p.with_fused_back().with_fused_gelu().resident().unwrap(),
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// `steps` mixed steps (n = 1) of `params` on batches `first..first + steps`; returns the weights after them, the
/// loss rows of every step (bits) and the board.
fn train(
    kind: Kind,
    a: Arch,
    params: &[Vec<f32>],
    first_batch: usize,
    steps: usize,
) -> (Vec<Vec<f32>>, Vec<Vec<u32>>) {
    let mut cp = board();
    let opt = AdamW::new(params, LR, 0.9, 0.999, 1e-8, 0.1);
    let data = batches();
    let one = base_plan(kind, a);
    let d0 = &data[first_batch];
    put(
        &mut cp,
        one.rebatch(&d0.0)
            .unwrap()
            .uploads(params, &d0.0, &d0.1)
            .unwrap(),
    );
    put(&mut cp, one.mixed_uploads(S).unwrap());
    let mut first = 0x7000u32;
    let mut rows = Vec::new();
    for s in 0..steps {
        let (x, y) = &data[first_batch + s];
        let plan = one.rebatch(x).unwrap();
        put(&mut cp, plan.batch_uploads(x, y).unwrap());
        let list = plan
            .step_mixed(Recipe::AdamW513, &opt, s as u32 + 1, S)
            .unwrap();
        submit(&mut cp, &mut first, &list);
        let [(lr, ln), _] = plan.step_reads();
        rows.push(bits(&cp.mem.read_f32s(lr, (ln / 4) as usize).unwrap()));
    }
    let w = one
        .unflat(&cp.mem.read_f32s(one.w, one.n_params).unwrap())
        .unwrap();
    (w, rows)
}

/// The loss rows of `params` on one batch (the forward pass of one mixed step, before its update).
fn rows_of(kind: Kind, a: Arch, params: &[Vec<f32>], batch: usize) -> Vec<u32> {
    train(kind, a, params, batch, 1).1.remove(0)
}

fn trained() -> &'static Vec<Vec<f32>> {
    static W: OnceLock<Vec<Vec<f32>>> = OnceLock::new();
    W.get_or_init(|| train(Kind::Plain, MINI, &initial(), 0, TRAIN).0)
}

fn grown(to: usize, p: Placement) -> (Arch, Vec<Vec<f32>>) {
    let a = Arch { layers: to, ..MINI };
    (
        a,
        mm::grow(&MINI, trained(), to, p, NewLayer::CopyBelow).unwrap(),
    )
}

/// G1: every row's loss on the held-out batches, on the simulated board's mixed step, the same bits after growing.
#[test]
fn t499a_rows_same_bits_on_the_board() {
    assert_ne!(
        bits(&trained()[4]),
        bits(&initial()[4]),
        "G1: modelul s-a antrenat"
    );
    for kind in [Kind::Plain, Kind::Fused] {
        for (to, p) in [(3usize, Placement::Top), (4, Placement::Spread)] {
            let (a, w) = grown(to, p);
            for b in TRAIN..TRAIN + HELD {
                let old = rows_of(kind, MINI, trained(), b);
                let new = rows_of(kind, a, &w, b);
                assert_eq!(old.len(), B * T);
                assert!(old.iter().all(|x| f32::from_bits(*x).is_finite()));
                assert_eq!(new, old, "G1 {kind:?} 2 -> {to} {p:?} lotul {b}");
            }
            let mean = |r: &[u32]| {
                r.iter().map(|x| f32::from_bits(*x) as f64).sum::<f64>() / r.len() as f64
            };
            println!(
                "G1 {kind:?} 2 -> {to} {p:?}: {} randuri x {HELD} loturi identice la bit (pierderea medie {:.6})",
                B * T,
                mean(&rows_of(kind, MINI, trained(), TRAIN))
            );
        }
    }
}

/// G2: the CPU's f32 oracle, the same mean loss bit for bit.
#[test]
fn t499b_same_bits_on_the_cpu_oracle() {
    let data = batches();
    for (to, p) in [(3usize, Placement::Top), (4, Placement::Spread)] {
        let (a, w) = grown(to, p);
        for (b, (x, y)) in data.iter().enumerate().skip(TRAIN).take(HELD) {
            let batch = Batch {
                inputs: x,
                targets: y,
                batch: B,
                len: T,
            };
            let old = tr::loss_and_grad(&MINI, trained(), &batch).unwrap().0;
            let new = tr::loss_and_grad(&a, &w, &batch).unwrap().0;
            assert_eq!(new.to_bits(), old.to_bits(), "G2 2 -> {to} {p:?} lotul {b}");
            // The 8-bit step of today's chain (`--pas-q8`): a zero row gets the scale 1.0, its product stays 0.
            let old8 = tr::loss_and_grad_q8(&MINI, trained(), &batch, S).unwrap().0;
            let new8 = tr::loss_and_grad_q8(&a, &w, &batch, S).unwrap().0;
            assert_eq!(
                new8.to_bits(),
                old8.to_bits(),
                "G2 q8 2 -> {to} {p:?} lotul {b}"
            );
        }
        println!(
            "G2 2 -> {to} {p:?}: oracolul f32 si cel pe 8 biti identice la bit pe {HELD} loturi"
        );
    }
}

/// G3: the grown model learns — after one step the new layers' outputs are no longer zero, the next loss is finite.
#[test]
fn t499c_the_grown_model_learns() {
    for (to, p) in [(3usize, Placement::Top), (4, Placement::Spread)] {
        let (a, w) = grown(to, p);
        let (after, rows) = train(Kind::Plain, a, &w, TRAIN, 2);
        let map = mm::grow_map(MINI.layers, to, p).unwrap();
        for (l, m) in map.iter().enumerate() {
            if m.is_err() {
                for k in mm::ZERO_OUTPUTS {
                    let t = &after[2 + tr::PER_LAYER * l + k];
                    assert!(
                        t.iter().any(|&x| x != 0.0),
                        "G3 2 -> {to} {p:?}: stratul {l} tensorul {k} tot zero"
                    );
                }
            }
        }
        assert!(
            rows[1].iter().all(|x| f32::from_bits(*x).is_finite()),
            "G3 pierderea finita"
        );
        println!("G3 2 -> {to} {p:?}: iesirile straturilor noi invata dupa un pas");
    }
}

/// G4: Kronos's shape 12 -> 16 x 768 (tensors only, no run).
#[test]
fn t499d_kronos_shape_12_to_16() {
    let a12 = mm::arch(12);
    let mut s = 0x1234_5678_9abc_def0u64;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    };
    let p12: Vec<Vec<f32>> = a12
        .tensors()
        .iter()
        .map(|t| (0..t.elements()).map(|_| next()).collect())
        .collect();
    let per = tr::PER_LAYER;
    for p in [Placement::Top, Placement::Spread] {
        let w = mm::grow(&a12, &p12, 16, p, NewLayer::CopyBelow).unwrap();
        let mv = mm::grow(&a12, &p12, 16, p, NewLayer::Zeros).unwrap();
        let a16 = mm::arch(16);
        a16.check_params(&w).unwrap();
        let n: usize = w.iter().map(|t| t.len()).sum();
        assert_eq!(n, 126_383_616, "G4 greutatile");
        let map = mm::grow_map(12, 16, p).unwrap();
        let want: Vec<Result<usize, usize>> = match p {
            Placement::Top => (0..12).map(Ok).chain((0..4).map(|_| Err(11))).collect(),
            Placement::Spread => {
                let mut v = Vec::new();
                for l in 0..12 {
                    v.push(Ok(l));
                    if l % 3 == 2 {
                        v.push(Err(l));
                    }
                }
                v
            }
        };
        assert_eq!(map, want, "G4 harta {p:?}");
        assert_eq!(bits(&w[0]), bits(&p12[0]));
        assert_eq!(bits(&w[1]), bits(&p12[1]));
        assert_eq!(bits(&w[2 + per * 16]), bits(&p12[2 + per * 12]));
        for (l, m) in map.iter().enumerate() {
            for k in 0..per {
                let got = &w[2 + per * l + k];
                match *m {
                    Ok(old) => {
                        assert_eq!(bits(got), bits(&p12[2 + per * old + k]), "G4 vechi {old}")
                    }
                    Err(_) if mm::ZERO_OUTPUTS.contains(&k) => {
                        assert!(got.iter().all(|&x| x.to_bits() == 0), "G4 zero")
                    }
                    Err(below) => {
                        assert_eq!(bits(got), bits(&p12[2 + per * below + k]), "G4 copia")
                    }
                }
                let z = &mv[2 + per * l + k];
                match *m {
                    Ok(old) => assert_eq!(bits(z), bits(&p12[2 + per * old + k])),
                    Err(_) => assert!(z.iter().all(|&x| x.to_bits() == 0), "G4 m, v noi zero"),
                }
            }
        }
        println!(
            "G4 12 -> 16 x 768 {p:?}: {n} greutati, harta {:?}",
            map.iter()
                .map(|m| match m {
                    Ok(l) => format!("{l}"),
                    Err(b) => format!("nou<{b}"),
                })
                .collect::<Vec<_>>()
        );
    }
}

/// G5: the refusals.
#[test]
fn t499e_refusals() {
    let a12 = mm::arch(12);
    let p12: Vec<Vec<f32>> = a12
        .tensors()
        .iter()
        .map(|t| vec![0.5f32; t.elements()])
        .collect();
    assert!(mm::grow(&a12, &p12, 12, Placement::Top, NewLayer::CopyBelow).is_err());
    assert!(mm::grow(&a12, &p12, 10, Placement::Top, NewLayer::CopyBelow).is_err());
    assert!(mm::grow(&a12, &p12, 17, Placement::Spread, NewLayer::CopyBelow).is_err());
    assert!(mm::grow(&a12, &p12, 17, Placement::Top, NewLayer::CopyBelow).is_ok());
    assert!(
        mm::grow(
            &a12,
            &p12[..p12.len() - 1],
            16,
            Placement::Top,
            NewLayer::CopyBelow
        )
        .is_err()
    );
    let mut short = p12.clone();
    short[5].pop();
    assert!(mm::grow(&a12, &short, 16, Placement::Top, NewLayer::CopyBelow).is_err());
    // Another width or other heads: the tensors of a12 do not fit them.
    let wide = Arch {
        n_emb: 1024,
        heads: 16,
        ..a12
    };
    assert!(mm::grow(&wide, &p12, 16, Placement::Top, NewLayer::CopyBelow).is_err());
    assert!(mm::grow_map(0, 4, Placement::Top).is_err());
}
