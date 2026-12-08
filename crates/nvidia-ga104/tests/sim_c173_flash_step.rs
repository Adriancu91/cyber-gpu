//! T449a–e — C-173 F step F-d, part 2b (`docs/C-173_ATENTIA_PROPRIE_PLAN.md` §19, predictions G-1…G-5 pushed before
//! this code): the **FlashAttention F7 step** — `Plan::step_mixed_flash` packed by today's mixed packer, then
//! `flash_step::finish_flash` (the attention slots rewritten in place onto `attn_fwd_fa`, `attn_back_kv_fa` and the dQ
//! pass, one new `attn_dsum` per layer appended and sent before its `attn_back_kv_fa`).
//! (a) G-1 / G-2, CALCUL on #513 lot 6: per layer one of each F7 program, +12 launches, the zone grows by 12 × 0x900
//!     (+ ≤ 255 B), every byte outside the rewritten slots and the appended area = the packer's;
//! (b) G-3, SIMULARE: step 1 of an aligned mini model (d = 64, T = 128, 2 layers): every layer's att and lse = the oracle
//!     `attn_flash::fwd` on that layer's qkv bit for bit; D of the first layer (the last written) = `attn_flash::dsum`;
//! (c) G-4 = F-5, SIMULARE: 10 steps, the flash step against today's (`attn_fwd_tc` + dS + `tc16_v4`): predicted every
//!     step's mean loss ≤ 1e-3 relative (holds), the norm ≤ 2e-3 (holds on step 1 only) and the weights after 10 steps
//!     ≤ 1e-3 per tensor (missed) — G-4 MISSED, the numbers printed; asserted: the parts that hold;
//! (d) G-5: refusals leave the zone unchanged;
//! (e) the plan side: `step` / `step_mixed` still refuse a flash plan, `step_mixed_flash` refuses a plan without it;
//! (f) (ignored, diagnosis written after G-4 missed) the spread between two of today's steps (tensor-core / F32 attention).
//! What the CPU models cannot show: that the board gives these bits or this time. Nothing here runs on a board.

use gpu_compute::attn_flash;
use gpu_compute::layer::AttnShape;
use gpu_compute::train::{self, AdamW, Arch, Recipe};
use gpu_sim::cmdproc::{
    ATTN_BACK_KV_FA_NEEDS, ATTN_BACK_TILE_TC16_H16_DQ_NEEDS, ATTN_BACK_TILE_TC16_NEEDS,
    ATTN_BACK_TILE_TC16_V4_NEEDS, ATTN_BACK_TILE_TC16_V4PF_NEEDS, ATTN_BACK_TILE0_TC_NEEDS,
    ATTN_DSUM_NEEDS, ATTN_FWD_FA_NEEDS, ATTN_FWD_TC_NEEDS, CommandProcessor, GNORM_NEEDS,
    LN_BACK_NEEDS, LN_BACK_RES_NEEDS, LN_FWD_NEEDS, MM_TC_GELU_NEEDS, MM_TC_NEEDS, MM_TC_PF_NEEDS,
    MM_TC_V4_NEEDS, MM_TC_V5_NEEDS, MM_TC_V6_NEEDS, MM_TC_V7_NEEDS, MM_TC_V8_NEEDS,
    MM_TC_V8N_NEEDS, MM_TRAIN_GELU_NEEDS, MM_TRAIN_NEEDS, Needs, XENT_NEEDS,
    attn_back_kv_fa_on_cpu, attn_back_on_cpu, attn_back_tile_on_cpu,
    attn_back_tile_tc16_h16_dq_on_cpu, attn_back_tile_tc16_on_cpu, attn_back_tile_tc16_v4_on_cpu,
    attn_back_tile_tc16_v4pf_on_cpu, attn_back_tile0_on_cpu, attn_back_tile0_tc_on_cpu,
    attn_dsum_on_cpu, attn_fwd_fa_on_cpu, attn_fwd_on_cpu, attn_fwd_tc_on_cpu,
    attn_fwd_tile_on_cpu, attn_p_on_cpu, attn_p_tile_on_cpu, colsum_on_cpu, emb_back_on_cpu,
    emb_fwd_on_cpu, gelu_tr_on_cpu, gnorm_on_cpu, ln_back_on_cpu, ln_back_res_on_cpu,
    ln_fwd_on_cpu, mm_tc_gelu_on_cpu, mm_tc_on_cpu, mm_tc_pf_on_cpu, mm_tc_v4_on_cpu,
    mm_tc_v5_on_cpu, mm_tc_v6_on_cpu, mm_tc_v7_on_cpu, mm_tc_v8_on_cpu, mm_tc_v8n_on_cpu,
    mm_train_gelu_on_cpu, mm_train_on_cpu, opt_step_on_cpu, vadd_on_cpu, xent_on_cpu,
};
use nvidia_ga104::attn_back::Args as BArgs;
use nvidia_ga104::attn_back_h16 as h16;
use nvidia_ga104::attn_back_kv_fa as kv;
use nvidia_ga104::attn_back_tile_tc16::ATTN_BACK_TILE_TC16;
use nvidia_ga104::attn_back_tile_tc16_v4::ATTN_BACK_TILE_TC16_V4;
use nvidia_ga104::attn_back_tile_tc16_v4pf::ATTN_BACK_TILE_TC16_V4PF;
use nvidia_ga104::attn_back_tile0_tc::ATTN_BACK_TILE0_TC;
use nvidia_ga104::attn_dsum as dsm;
use nvidia_ga104::attn_fwd_fa as fa;
use nvidia_ga104::attn_fwd_tc::ATTN_FWD_TC;
use nvidia_ga104::flash_step::{FlashKind, FlashPrograms, finish_flash};
use nvidia_ga104::mm_tc::MM_TC;
use nvidia_ga104::mm_tc_gelu::MM_TC_GELU;
use nvidia_ga104::mm_tc_pf::MM_TC_PF;
use nvidia_ga104::mm_tc_v4::MM_TC_V4;
use nvidia_ga104::mm_tc_v5::MM_TC_V5;
use nvidia_ga104::mm_tc_v6::MM_TC_V6;
use nvidia_ga104::mm_tc_v7::MM_TC_V7;
use nvidia_ga104::mm_tc_v8::{self as t8, MM_TC_V8, MM_TC_V8N};
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::train_step::{
    self as ts, Attn0Programs, AttnTcFast, AttnTcProgram, LOSS_SCALE_513, MIX_TOL_LOSS_REL,
    MIX_TOL_NORM_REL, MixedLaunch, PROGRAMS_ALL_FUSED2, Plan, Prog, TcPick, TcPrograms, V8Programs,
};
use nvidia_ga104::transfer;
use nvidia_rm570::regs::clc7c0 as c;

/// An aligned mini model: d = 128 / 2 = 64, T = 128 (two row / key tiles: the off-diagonal tiles are exercised).
const MINI: Arch = Arch {
    vocab: 16_384,
    ctx: 128,
    n_emb: 128,
    heads: 2,
    layers: 2,
};
const B: usize = 2;
const T: usize = 128;
const STEPS: u32 = 10;
const LR: f64 = 1e-3;
const INIT_HALF_WIDTH: f64 = 0.034_641_016;
const KIB: u32 = 1024;

const VA: u64 = nvidia_ga104::mmu::VA_BASE;
const ZONE: u64 = VA + 0x20_0000;
const REC: u64 = VA + 0x30_0000;
const PUSH: u64 = VA + 0x32_0000;
const PROGS: u64 = VA + 0x40_0000;
const TC: u64 = PROGS + 0x1_0000 * 23;
const TCG: u64 = PROGS + 0x1_0000 * 24;
const PF: u64 = PROGS + 0x1_0000 * 25;
const V4: u64 = PROGS + 0x1_0000 * 26;
const ATC16: u64 = PROGS + 0x1_0000 * 28;
const ATC0: u64 = PROGS + 0x1_0000 * 29;
const ATC16V4: u64 = PROGS + 0x1_0000 * 31;
const ATC16V4PF: u64 = PROGS + 0x1_0000 * 32;
const V5: u64 = PROGS + 0x1_0000 * 33;
const V6: u64 = PROGS + 0x1_0000 * 34;
const V7: u64 = PROGS + 0x1_0000 * 35;
const V8: u64 = PROGS + 0x1_0000 * 36;
const V8N: u64 = PROGS + 0x1_0000 * 37;
const AFT: u64 = PROGS + 0x1_0000 * 38;
const F7: FlashPrograms = FlashPrograms {
    fwd: PROGS + 0x1_0000 * 50,
    dsum: PROGS + 0x1_0000 * 51,
    kv: PROGS + 0x1_0000 * 52,
    dq: PROGS + 0x1_0000 * 53,
};
const P8: V8Programs = V8Programs {
    v8: V8,
    v8n: V8N,
    sms: 48,
    rates: t8::RATES_OS500,
};
const HEAP: u64 = VA + 0x100_0000;

const FAST: TcPrograms = TcPrograms {
    tc: TC,
    pf: PF,
    v4: V4,
    gelu: TCG,
};
const AT: Option<AttnTcProgram> = Some(AttnTcProgram::Tc16(ATC16));
const A0: Attn0Programs = Attn0Programs { tc: ATC0, v4: 0 };
const FV4: Option<AttnTcFast> = Some(AttnTcFast::V4(ATC16V4));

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

/// The two seeds of T449g (§20): A = T449's, B = new.
#[derive(Clone, Copy, Debug)]
struct Seed {
    init: u64,
    batch: u64,
}
const SEED_A: Seed = Seed {
    init: 0x00c1_7300_2026_1207,
    batch: 0x5eed_0000_0000_0449,
};
const SEED_B: Seed = Seed {
    init: 0x0b0b_7300_2026_1207,
    batch: 0x5eed_0000_0000_0b0b,
};

fn initial(seed: Seed) -> Vec<Vec<f32>> {
    let mut g = Rng(seed.init);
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

fn batch(seed: Seed) -> (Vec<u32>, Vec<u32>) {
    let mut g = Rng(seed.batch);
    let (mut inp, mut tgt) = (Vec::new(), Vec::new());
    for _ in 0..B {
        let row: Vec<u32> = (0..=T)
            .map(|_| (g.next() % MINI.vocab as u64) as u32)
            .collect();
        inp.extend_from_slice(&row[..T]);
        tgt.extend_from_slice(&row[1..]);
    }
    (inp, tgt)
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
            Prog::MmTrainTile
            | Prog::ColsumPart
            | Prog::MmTv128x64
            | Prog::MmTv64x128
            | Prog::MmTv128x128
            | Prog::MmTv64x64K8
            | Prog::MmTrainTileGelu
            | Prog::EmbFwdK
            | Prog::XentK
            | Prog::EmbBackK => unreachable!("nu e in PROGRAMS_ALL_FUSED2"),
        };
        cp.mem.write(prog_va(p), code);
    }
    cp.register_program_with_needs(MM_TC, mm_tc_on_cpu, MM_TC_NEEDS);
    cp.mem.write(TC, MM_TC);
    cp.register_program_with_needs(MM_TC_GELU, mm_tc_gelu_on_cpu, MM_TC_GELU_NEEDS);
    cp.mem.write(TCG, MM_TC_GELU);
    cp.register_program_with_needs(MM_TC_PF, mm_tc_pf_on_cpu, MM_TC_PF_NEEDS);
    cp.mem.write(PF, MM_TC_PF);
    cp.register_program_with_needs(MM_TC_V4, mm_tc_v4_on_cpu, MM_TC_V4_NEEDS);
    cp.mem.write(V4, MM_TC_V4);
    cp.register_program_with_needs(MM_TC_V5, mm_tc_v5_on_cpu, MM_TC_V5_NEEDS);
    cp.mem.write(V5, MM_TC_V5);
    cp.register_program_with_needs(MM_TC_V6, mm_tc_v6_on_cpu, MM_TC_V6_NEEDS);
    cp.mem.write(V6, MM_TC_V6);
    cp.register_program_with_needs(MM_TC_V7, mm_tc_v7_on_cpu, MM_TC_V7_NEEDS);
    cp.mem.write(V7, MM_TC_V7);
    cp.register_program_with_needs(MM_TC_V8, mm_tc_v8_on_cpu, MM_TC_V8_NEEDS);
    cp.mem.write(V8, MM_TC_V8);
    cp.register_program_with_needs(MM_TC_V8N, mm_tc_v8n_on_cpu, MM_TC_V8N_NEEDS);
    cp.mem.write(V8N, MM_TC_V8N);
    cp.register_program_with_needs(
        ATTN_BACK_TILE_TC16,
        attn_back_tile_tc16_on_cpu,
        ATTN_BACK_TILE_TC16_NEEDS,
    );
    cp.mem.write(ATC16, ATTN_BACK_TILE_TC16);
    cp.register_program_with_needs(
        ATTN_BACK_TILE0_TC,
        attn_back_tile0_tc_on_cpu,
        ATTN_BACK_TILE0_TC_NEEDS,
    );
    cp.mem.write(ATC0, ATTN_BACK_TILE0_TC);
    cp.register_program_with_needs(
        ATTN_BACK_TILE_TC16_V4,
        attn_back_tile_tc16_v4_on_cpu,
        ATTN_BACK_TILE_TC16_V4_NEEDS,
    );
    cp.mem.write(ATC16V4, ATTN_BACK_TILE_TC16_V4);
    cp.register_program_with_needs(
        ATTN_BACK_TILE_TC16_V4PF,
        attn_back_tile_tc16_v4pf_on_cpu,
        ATTN_BACK_TILE_TC16_V4PF_NEEDS,
    );
    cp.mem.write(ATC16V4PF, ATTN_BACK_TILE_TC16_V4PF);
    cp.register_program_with_needs(ATTN_FWD_TC, attn_fwd_tc_on_cpu, ATTN_FWD_TC_NEEDS);
    cp.mem.write(AFT, ATTN_FWD_TC);
    // the four F7 programs (C-173 F)
    cp.register_program_with_needs(fa::ATTN_FWD_FA, attn_fwd_fa_on_cpu, ATTN_FWD_FA_NEEDS);
    cp.mem.write(F7.fwd, fa::ATTN_FWD_FA);
    cp.register_program_with_needs(dsm::ATTN_DSUM, attn_dsum_on_cpu, ATTN_DSUM_NEEDS);
    cp.mem.write(F7.dsum, dsm::ATTN_DSUM);
    cp.register_program_with_needs(
        kv::ATTN_BACK_KV_FA,
        attn_back_kv_fa_on_cpu,
        ATTN_BACK_KV_FA_NEEDS,
    );
    cp.mem.write(F7.kv, kv::ATTN_BACK_KV_FA);
    cp.register_program_with_needs(
        h16::ATTN_BACK_TILE_TC16_H16_DQ,
        attn_back_tile_tc16_h16_dq_on_cpu,
        ATTN_BACK_TILE_TC16_H16_DQ_NEEDS,
    );
    cp.mem.write(F7.dq, h16::ATTN_BACK_TILE_TC16_H16_DQ);
    cp
}

fn scale() -> f32 {
    ts::loss_scale_for(MINI.vocab, B * T)
}

fn plan_mini(flash: bool, seed: Seed) -> Plan {
    let (inputs, _) = batch(seed);
    let p = Plan::new_tiles3(MINI, B, T, &inputs, HEAP).unwrap();
    if flash { p.with_flash().unwrap() } else { p }
}

fn submit(
    cp: &mut CommandProcessor,
    first: &mut u32,
    zone: &[u8],
    qmds: &[u64],
) -> Result<(), String> {
    assert!(zone.len() as u64 <= REC - ZONE, "zona de control prea mare");
    cp.mem.write(ZONE, zone);
    let n = qmds.len();
    cp.mem.write(REC, &vec![0u8; 16 * (n + 1)]);
    let mut w = vec![0u32; 2 + transfer::sequence_words_fresh(n)];
    let mut pb = PushBuf::new(&mut w);
    pb.inc(1, c::NVC7C0_SET_OBJECT, &[c::AMPERE_COMPUTE_B])
        .unwrap();
    transfer::encode_sequence_fresh(&mut pb, qmds, REC, *first).unwrap();
    let nw = pb.len();
    let bytes: Vec<u8> = w[..nw].iter().flat_map(|x| x.to_le_bytes()).collect();
    cp.mem.write(PUSH, &bytes);
    let e = push::gpfifo_entry(PUSH, nw as u32, false).unwrap();
    cp.run_gpfifo(&[(e.entry0, e.entry1)])
        .map_err(|err| format!("{err:?}"))?;
    *first = first.wrapping_add(n as u32 + 1);
    Ok(())
}

#[allow(clippy::type_complexity)]
fn pack(list: &[MixedLaunch], zone_va: u64) -> (Vec<u8>, Vec<u64>, Vec<Option<TcPick>>) {
    ts::pack_mixed_fast_attn9(
        list,
        prog_va,
        &FAST,
        V5,
        V6,
        V7,
        Some(P8),
        t8::LONG_K_OS503,
        AFT,
        AT,
        FV4,
        A0,
        Some(64 * KIB),
        zone_va,
    )
    .unwrap()
}

/// Today's list of a plan (attention on the tensor cores, as T305).
fn today_list(plan: &Plan, opt: &AdamW, step: u32, s: f32) -> Vec<MixedLaunch> {
    let l = plan.step_mixed(Recipe::AdamW513, opt, step, s).unwrap();
    ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(l).unwrap()).unwrap()).unwrap()
}

fn shape() -> AttnShape {
    AttnShape {
        batch: B,
        t: T,
        c: MINI.n_emb,
        heads: MINI.heads,
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn mean(v: &[f32]) -> f64 {
    v.iter().map(|&x| x as f64).sum::<f64>() / v.len() as f64
}

fn rel_norm(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut n) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        d += (*x as f64 - *y as f64).powi(2);
        n += (*y as f64).powi(2);
    }
    (d / n.max(f64::MIN_POSITIVE)).sqrt()
}

struct Out {
    losses: Vec<f64>,
    norms: Vec<f64>,
    weights: Vec<f32>,
}

/// Which step [`run`] runs.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// Today's: the attention on `attn_fwd_tc` + dS + `tc16_v4` (as T305).
    Today,
    /// The attention on the F32 `_3` programs (everything else as `Today`): the spread of a second, legitimate step.
    F32Attn,
    /// The F7 step (with the G-3 checks on step 1).
    Flash,
}

/// `STEPS` steps on the simulated board.
fn run(mode: Mode) -> Out {
    run_seeded(mode, SEED_A)
}

/// [`run`] on a given seed (§20).
fn run_seeded(mode: Mode, seed: Seed) -> Out {
    let flash = mode == Mode::Flash;
    let (inputs, targets) = batch(seed);
    let params = initial(seed);
    let plan = plan_mini(flash, seed);
    let mut cp = board();
    for (va, b) in plan.uploads(&params, &inputs, &targets).unwrap() {
        cp.mem.write(va, &b);
    }
    for (va, b) in plan.mixed_uploads(scale()).unwrap() {
        cp.mem.write(va, &b);
    }
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let mut first = 0x7000u32;
    let mut out = Out {
        losses: Vec::new(),
        norms: Vec::new(),
        weights: Vec::new(),
    };
    let s = shape();
    let n = B * T;
    let cc = MINI.n_emb;
    for step in 1..=STEPS {
        if mode == Mode::F32Attn {
            let list = plan
                .step_mixed(Recipe::AdamW513, &opt, step, scale())
                .unwrap();
            let (zone, qmds, _) = pack(&list, ZONE);
            submit(&mut cp, &mut first, &zone, &qmds).unwrap();
        } else if !flash {
            let list = today_list(&plan, &opt, step, scale());
            let (zone, qmds, _) = pack(&list, ZONE);
            submit(&mut cp, &mut first, &zone, &qmds).unwrap();
        } else {
            let list = plan
                .step_mixed_flash(Recipe::AdamW513, &opt, step, scale())
                .unwrap();
            let (mut zone, qmds, _) = pack(&list, ZONE);
            let (send, kinds) = finish_flash(&mut zone, ZONE, &list, &qmds, 0, &plan, F7).unwrap();
            if step == 1 {
                // G-3: stop right after the last attn_dsum (layer 0's): D = dsum(dO, att₀) bit for bit
                let cut = kinds.iter().rposition(|k| *k == FlashKind::Dsum).unwrap() + 1;
                submit(&mut cp, &mut first, &zone, &send[..cut]).unwrap();
                let dout = cp.mem.read_f32s(plan.dtmp, n * cc).unwrap();
                let att0 = cp.mem.read_f32s(plan.layers[0].att, n * cc).unwrap();
                let d = cp.mem.read_f32s(plan.dsum, B * MINI.heads * T).unwrap();
                let want = attn_flash::dsum(&s, &dout, &att0).unwrap();
                assert_eq!(bits(&d), bits(&want), "G-3: D al stratului 0");
                submit(&mut cp, &mut first, &zone, &send[cut..]).unwrap();
                for (l, ly) in plan.layers.iter().enumerate() {
                    let qkv = cp.mem.read_f32s(ly.qkv, n * 3 * cc).unwrap();
                    let f = attn_flash::fwd(&s, &qkv, BArgs::scale_for(64)).unwrap();
                    let att = cp.mem.read_f32s(ly.att, n * cc).unwrap();
                    let lse = cp.mem.read_f32s(ly.p, B * MINI.heads * T).unwrap();
                    assert_eq!(bits(&att), bits(&f.att), "G-3: att al stratului {l}");
                    assert_eq!(bits(&lse), bits(&f.lse), "G-3: lse al stratului {l}");
                }
            } else {
                submit(&mut cp, &mut first, &zone, &send).unwrap();
            }
        }
        let loss = cp.mem.read_f32s(plan.loss_rows, n).unwrap();
        out.losses.push(mean(&loss));
        out.norms
            .push(f64::from(cp.mem.read_f32s(plan.res, 1).unwrap()[0]));
    }
    out.weights = cp.mem.read_f32s(plan.w, plan.n_params).unwrap();
    out
}

// ------------------------------------------------------------------ (a) G-1 / G-2 on #513 lot 6 (CALCUL)

fn plan_513(flash: bool) -> Plan {
    let inputs: Vec<u32> = (0..6u32 * 512).map(|i| (i * 7919) % 16_384).collect();
    let p = Plan::new_tiles3(train::M513, 6, 512, &inputs, VA + (1 << 30))
        .unwrap()
        .with_mm_tile()
        .with_colsum_split();
    if flash { p.with_flash().unwrap() } else { p }
}

#[test]
fn t449a_g1_g2_the_513_list() {
    let plan = plan_513(true);
    let opt = AdamW::new(&[], 1e-3, 0.9, 0.999, 1e-8, 0.1);
    let list = plan
        .step_mixed_flash(Recipe::AdamW513, &opt, 1, LOSS_SCALE_513)
        .unwrap();
    let (zone0, qmds, _) = pack(&list, ZONE);
    let mut zone = zone0.clone();
    let (send, kinds) = finish_flash(&mut zone, ZONE, &list, &qmds, 0, &plan, F7).unwrap();
    let count = |k: FlashKind| kinds.iter().filter(|x| **x == k).count();
    let l = train::M513.layers;
    // G-1
    assert_eq!(count(FlashKind::Fwd), l);
    assert_eq!(count(FlashKind::Dsum), l);
    assert_eq!(count(FlashKind::Kv), l);
    assert_eq!(count(FlashKind::Dq), l);
    assert_eq!(send.len(), qmds.len() + l);
    let grown = zone.len() - zone0.len();
    assert!(
        grown >= l * 0x900 && grown < l * 0x900 + 256,
        "zona +{grown}"
    );
    // every dsum right before a kv, of the same layer's slot order
    for (i, k) in kinds.iter().enumerate() {
        if *k == FlashKind::Dsum {
            assert_eq!(kinds[i + 1], FlashKind::Kv);
        }
    }
    // G-2: outside the rewritten slots, the packer's bytes
    let mut touched = vec![false; zone0.len()];
    for (k, q) in qmds.iter().enumerate() {
        let is_attn = matches!(
            list[k],
            MixedLaunch::AttnFwdTc(_) | MixedLaunch::Attn0Tc(_) | MixedLaunch::AttnTc(_)
        );
        if is_attn {
            let o = (q - ZONE) as usize;
            touched[o - 0x800..o + 0x100]
                .iter_mut()
                .for_each(|t| *t = true);
        }
    }
    assert_eq!(touched.iter().filter(|t| **t).count(), 3 * l * 0x900);
    for (i, t) in touched.iter().enumerate() {
        if !t {
            assert_eq!(zone[i], zone0[i], "octetul {i:#x} schimbat");
        }
    }
    // the rewritten QMDs name the F7 programs; the appended ones attn_dsum
    use nvidia_rm570::regs::qmd_v03_00 as q;
    let pva = |qva: u64| {
        let o = (qva - ZONE) as usize;
        let w: Vec<u32> = zone[o..o + 0x100]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        let w: [u32; 64] = w.try_into().unwrap();
        (u64::from(q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_UPPER.get(&w)) << 32)
            | u64::from(q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER.get(&w))
    };
    for (qva, k) in send.iter().zip(&kinds) {
        let want = match k {
            FlashKind::Fwd => F7.fwd,
            FlashKind::Dsum => F7.dsum,
            FlashKind::Kv => F7.kv,
            FlashKind::Dq => F7.dq,
            FlashKind::Same => continue,
        };
        assert_eq!(pva(*qva), want);
    }
    eprintln!(
        "T449a: {} lansari impachetate, {} trimise (+{l}); zona {} -> {} B (+{grown})",
        qmds.len(),
        send.len(),
        zone0.len(),
        zone.len()
    );
}

// ------------------------------------------------------------------ (b) + (c) G-3 and G-4 = F-5 (SIMULARE)

#[test]
fn t449bc_g3_g4_the_flash_step_against_today() {
    let today = run(Mode::Today);
    let flash = run(Mode::Flash); // G-3 asserted inside, on step 1
    let mut worst_l = 0f64;
    let mut worst_n = 0f64;
    for k in 0..STEPS as usize {
        let rl = (flash.losses[k] - today.losses[k]).abs() / today.losses[k].abs();
        let rn = (flash.norms[k] - today.norms[k]).abs() / today.norms[k].abs();
        eprintln!(
            "T449c pas {}: pierdere {:.7} / {:.7} (rel {rl:.2e}), norma*S {:.6} / {:.6} (rel {rn:.2e})",
            k + 1,
            flash.losses[k],
            today.losses[k],
            flash.norms[k],
            today.norms[k]
        );
        assert!(flash.losses[k].is_finite() && flash.norms[k].is_finite());
        worst_l = worst_l.max(rl);
        worst_n = worst_n.max(rn);
    }
    // weights per tensor; the K third of every in_proj_bias (exact gradient 0: rounding noise only, T305's rule) apart
    let mut at = 0usize;
    let mut worst_w = (0f64, String::new());
    for t in MINI.tensors() {
        let n = t.elements();
        let (x, y) = (&flash.weights[at..at + n], &today.weights[at..at + n]);
        let r = if t.name.ends_with("in_proj_bias") {
            let th = n / 3;
            let xa: Vec<f32> = x[..th].iter().chain(&x[2 * th..]).copied().collect();
            let ya: Vec<f32> = y[..th].iter().chain(&y[2 * th..]).copied().collect();
            eprintln!(
                "T449c greutati {} (fara K): {:.2e}; doar K: {:.2e}",
                t.name,
                rel_norm(&xa, &ya),
                rel_norm(&x[th..2 * th], &y[th..2 * th])
            );
            rel_norm(&xa, &ya)
        } else {
            let r = rel_norm(x, y);
            eprintln!("T449c greutati {}: {r:.2e}", t.name);
            r
        };
        if r > worst_w.0 {
            worst_w = (r, t.name.to_string());
        }
        at += n;
    }
    eprintln!(
        "T449c: cel mai rau: pierdere {worst_l:.2e}, norma {worst_n:.2e}, greutati (fara K) {:.2e} ({})",
        worst_w.0, worst_w.1
    );
    // G-4 as written: the loss band holds on every step (CONFIRMED); the norm band holds on step 1 only, and the
    // weight band does not hold after 10 steps — G-4 MISSED (§19.1): the same bands are missed by two of today's
    // legitimate steps too (T449f: norm 6.3e-3, biases 2.9e-3), so they are re-judged against that spread next session.
    // Asserted here: what was predicted and holds, and that nothing blew up.
    assert!(worst_l <= MIX_TOL_LOSS_REL, "G-4 pierdere {worst_l:e}");
    let n1 = (flash.norms[0] - today.norms[0]).abs() / today.norms[0].abs();
    assert!(n1 <= MIX_TOL_NORM_REL, "G-4 norma la pasul 1 {n1:e}");
    assert!(worst_w.0.is_finite() && flash.weights.iter().all(|w| w.is_finite()));
    // the losses fell (the step trains)
    assert!(flash.losses[STEPS as usize - 1] < flash.losses[0]);
}

// ------------------------------------------------------------------ (d) G-5 refusals leave the zone unchanged

#[test]
fn t449d_g5_refusals_leave_the_zone() {
    let plan = plan_mini(true, SEED_A);
    let params = initial(SEED_A);
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let list = plan
        .step_mixed_flash(Recipe::AdamW513, &opt, 1, scale())
        .unwrap();
    let (zone0, qmds, _) = pack(&list, ZONE);
    let refused = |z: &mut Vec<u8>, l: &[MixedLaunch], q: &[u64], p: &Plan, f: FlashPrograms| {
        assert!(finish_flash(z, ZONE, l, q, 0, p, f).is_err());
    };
    let mut z = zone0.clone();
    // a missing / misaligned program
    refused(&mut z, &list, &qmds, &plan, FlashPrograms { dq: 0, ..F7 });
    refused(
        &mut z,
        &list,
        &qmds,
        &plan,
        FlashPrograms {
            kv: F7.kv + 16,
            ..F7
        },
    );
    // a plan without with_flash
    refused(&mut z, &list, &qmds, &plan_mini(false, SEED_A), F7);
    // a list left on today's F32 attention
    let f32_list = plan_mini(false, SEED_A)
        .step_mixed(Recipe::AdamW513, &opt, 1, scale())
        .unwrap();
    let (zf, qf, _) = pack(&f32_list, ZONE);
    let mut zf2 = zf.clone();
    refused(&mut zf2, &f32_list, &qf, &plan, F7);
    assert_eq!(zf2, zf);
    // an attention slot on another program's cbuf (a planted _pm-like change of today's cbuf)
    let k = list
        .iter()
        .position(|l| matches!(l, MixedLaunch::AttnTc(_)))
        .unwrap();
    let o = (qmds[k] - ZONE) as usize - 0x800;
    z[o + 0x740] ^= 1;
    let planted = z.clone();
    refused(&mut z, &list, &qmds, &plan, F7);
    assert_eq!(z, planted);
    let mut z = zone0.clone();
    // a QMD outside the zone
    let mut bad_q = qmds.clone();
    bad_q[k] = ZONE + z.len() as u64 + 0x1000;
    refused(&mut z, &list, &bad_q, &plan, F7);
    // lists of other lengths
    refused(&mut z, &list, &qmds[..qmds.len() - 1], &plan, F7);
    assert_eq!(z, zone0);
}

// ------------------------------------------------------------------ (e) the plan side

#[test]
fn t449e_the_plan_refuses_mixing() {
    let params = initial(SEED_A);
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let fl = plan_mini(true, SEED_A);
    assert!(fl.step(Recipe::AdamW513, &opt, 1).is_err());
    assert!(fl.step_mixed(Recipe::AdamW513, &opt, 1, scale()).is_err());
    assert!(
        plan_mini(false, SEED_A)
            .step_mixed_flash(Recipe::AdamW513, &opt, 1, scale())
            .is_err()
    );
    // the flash list has every attention launch on the tensor cores, none on F32
    let list = fl
        .step_mixed_flash(Recipe::AdamW513, &opt, 1, scale())
        .unwrap();
    assert_eq!(
        list.iter()
            .filter(|l| matches!(l, MixedLaunch::AttnFwdTc(_)))
            .count(),
        MINI.layers
    );
    assert!(
        !list
            .iter()
            .any(|l| matches!(l, MixedLaunch::Std(x) if x.prog == Prog::AttnFwdTile3))
    );
    // the flash plan's list has today's length (the D launches come only from finish_flash)
    assert_eq!(
        list.len(),
        today_list(&plan_mini(false, SEED_A), &opt, 1, scale()).len()
    );
}

// ------------------------------------------------------------------ (f) after the G-4 miss: the spread of a second step

/// Written AFTER G-4 missed (norm 1.2e-2 at steps 7 / 9, weights 0.6 on `in_proj_bias`): how far apart are two steps
/// that are both legitimate today — the attention on the tensor cores (`Today`) and on the F32 `_3` programs
/// (`F32Attn`) — on the same mini model? Prints the same rows as (c); asserts nothing about the bands (diagnosis).
#[test]
#[ignore = "diagnostic after the G-4 miss, ~8 min, asserts nothing: cargo test --release --test sim_c173_flash_step -- --ignored"]
fn t449f_spread_today_against_f32_attention() {
    let today = run(Mode::Today);
    let f32a = run(Mode::F32Attn);
    for k in 0..STEPS as usize {
        let rl = (f32a.losses[k] - today.losses[k]).abs() / today.losses[k].abs();
        let rn = (f32a.norms[k] - today.norms[k]).abs() / today.norms[k].abs();
        eprintln!(
            "T449f pas {}: pierdere {:.7} / {:.7} (rel {rl:.2e}), norma*S {:.6} / {:.6} (rel {rn:.2e})",
            k + 1,
            f32a.losses[k],
            today.losses[k],
            f32a.norms[k],
            today.norms[k]
        );
    }
    let mut at = 0usize;
    for t in MINI.tensors() {
        let n = t.elements();
        let r = rel_norm(&f32a.weights[at..at + n], &today.weights[at..at + n]);
        eprintln!("T449f greutati {}: {r:.2e}", t.name);
        at += n;
    }
}

// ------------------------------------------------------------------ (g) F-5′: F7 judged against the legitimate pair

/// The worst per-tensor ‖Δ‖/‖w‖ of `x` against `y` (the K third of every `in_proj_bias` apart, as (c)).
fn worst_weights(x: &[f32], y: &[f32]) -> (f64, String) {
    let mut at = 0usize;
    let mut worst = (0f64, String::new());
    for t in MINI.tensors() {
        let n = t.elements();
        let (a, b) = (&x[at..at + n], &y[at..at + n]);
        let r = if t.name.ends_with("in_proj_bias") {
            let th = n / 3;
            let aa: Vec<f32> = a[..th].iter().chain(&a[2 * th..]).copied().collect();
            let bb: Vec<f32> = b[..th].iter().chain(&b[2 * th..]).copied().collect();
            rel_norm(&aa, &bb)
        } else {
            rel_norm(a, b)
        };
        if r > worst.0 {
            worst = (r, t.name.to_string());
        }
        at += n;
    }
    worst
}

/// The worst step of `x` against `y`: (loss, norm) relative.
fn worst_steps(x: &Out, y: &Out) -> (f64, f64) {
    let (mut l, mut n) = (0f64, 0f64);
    for k in 0..STEPS as usize {
        l = l.max((x.losses[k] - y.losses[k]).abs() / y.losses[k].abs());
        n = n.max((x.norms[k] - y.norms[k]).abs() / y.norms[k].abs());
    }
    (l, n)
}

/// T449g — §20, criterion and predictions H-1…H-5 pushed before this code (`438e058`): on seeds A (T449's) and B (new),
/// today's step, the F32-attention step and the F7 step, 10 steps each. F-5′ holds on a seed iff Lf ≤ 1e-3,
/// Nf ≤ 3 · max(Nl, 2e-3) and Wf ≤ 3 · max(Wl, 1e-3). SIMULARE; ~6 runs of ~4 min (one thread per seed).
#[test]
fn t449g_f5_prime_flash_against_the_legitimate_pair() {
    let go = |seed: Seed| {
        std::thread::spawn(move || {
            let today = run_seeded(Mode::Today, seed);
            let f32a = run_seeded(Mode::F32Attn, seed);
            let flash = run_seeded(Mode::Flash, seed);
            (seed, today, f32a, flash)
        })
    };
    let hs = [go(SEED_A), go(SEED_B)];
    for h in hs {
        let (seed, today, f32a, flash) = h.join().unwrap();
        let tag = if seed.init == SEED_A.init { "A" } else { "B" };
        for k in 0..STEPS as usize {
            eprintln!(
                "T449g {tag} pas {}: pierdere azi {:.7} / F32 {:.7} / F7 {:.7}; norma*S azi {:.6} / F32 {:.6} / F7 {:.6}",
                k + 1,
                today.losses[k],
                f32a.losses[k],
                flash.losses[k],
                today.norms[k],
                f32a.norms[k],
                flash.norms[k]
            );
        }
        let (lf, nf) = worst_steps(&flash, &today);
        let (ll, nl) = worst_steps(&f32a, &today);
        let (_, nff) = worst_steps(&flash, &f32a);
        let (wf, wft) = worst_weights(&flash.weights, &today.weights);
        let (wl, wlt) = worst_weights(&f32a.weights, &today.weights);
        let rn = nf / nl.max(MIX_TOL_NORM_REL);
        let rw = wf / wl.max(1e-3);
        eprintln!(
            "T449g {tag}: Lf {lf:.2e} Ll {ll:.2e} | Nf {nf:.2e} Nl {nl:.2e} (F7 fata de F32 {nff:.2e}) raport {rn:.2} | \
             Wf {wf:.2e} ({wft}) Wl {wl:.2e} ({wlt}) raport {rw:.2}"
        );
        // H-5: nothing infinite, the loss falls in all three
        for o in [&today, &f32a, &flash] {
            assert!(
                o.losses.iter().chain(&o.norms).all(|x| x.is_finite()),
                "H-5 {tag}"
            );
            assert!(o.weights.iter().all(|w| w.is_finite()), "H-5 {tag}");
            assert!(
                o.losses[STEPS as usize - 1] < o.losses[0],
                "H-5 {tag}: pierderea nu scade"
            );
        }
        // H-2: the loss band of the oracle, F7 and F32 against today
        assert!(
            lf <= MIX_TOL_LOSS_REL && ll <= MIX_TOL_LOSS_REL,
            "H-2 {tag}: Lf {lf:e} Ll {ll:e}"
        );
        // H-3 / H-4: F-5′, k = 3
        assert!(
            rn <= 3.0,
            "H-3 {tag}: Nf {nf:e} / max(Nl {nl:e}, 2e-3) = {rn}"
        );
        assert!(
            rw <= 3.0,
            "H-4 {tag}: Wf {wf:e} / max(Wl {wl:e}, 1e-3) = {rw}"
        );
    }
}

// ------------------------------------------------------------------ T455: the profile's names for F7 (CALCUL)

/// T455 — the OS's request of 8 Dec (P6-405: "the library has no names for F7 yet"): `StepProfile::with_flash` on the
/// #513 lot 6 F7 list. (a) the profile counts every QMD sent (no folding needed), one `attn_dsum` per layer with the
/// tag of the kv right after it, the three attention programs renamed, nothing of today's attention left, everything
/// else unchanged; (b) synthetic times: `by_prog` shows `attn_dsum` apart, `by_tag` keeps it with its layer's kv;
/// (c) refusals. CALCUL only: the times are made up and say nothing about the RTX 3070 Ti.
#[test]
fn t455_the_profile_names_f7() {
    use nvidia_ga104::train_profile::{
        FLASH_DQ_PROG, FLASH_DSUM_PROG, FLASH_FWD_PROG, FLASH_KV_PROG, StepProfile,
    };
    let plan = plan_513(true);
    let opt = AdamW::new(&[], 1e-3, 0.9, 0.999, 1e-8, 0.1);
    let list = plan
        .step_mixed_flash(Recipe::AdamW513, &opt, 1, LOSS_SCALE_513)
        .unwrap();
    let (zone0, qmds, picks) = pack(&list, ZONE);
    let mut zone = zone0.clone();
    let (send, kinds) = finish_flash(&mut zone, ZONE, &list, &qmds, 0, &plan, F7).unwrap();
    let l = train::M513.layers;
    let before = StepProfile::from_mixed(&list, &picks).unwrap();
    let old_progs: Vec<String> = before
        .by_prog()
        .iter()
        .map(|g| g.name.to_string())
        .collect();
    let pr = before.clone().with_flash(&kinds).unwrap();
    // (a)
    assert_eq!(pr.launches(), send.len());
    assert_eq!(pr.launches(), before.launches() + l);
    let progs = pr.by_prog();
    let n = |name: &str| {
        progs
            .iter()
            .find(|g| g.name == name)
            .map_or(0, |g| g.launches as usize)
    };
    for p in [
        FLASH_FWD_PROG,
        FLASH_DSUM_PROG,
        FLASH_KV_PROG,
        FLASH_DQ_PROG,
    ] {
        assert_eq!(n(p), l, "{p}");
    }
    for g in &progs {
        assert!(
            !g.name.starts_with("attn_fwd_tc")
                && !g.name.starts_with("attn_back_tile0_tc")
                && !g.name.starts_with("attn_back_tile_tc16_v4"),
            "a ramas {}",
            g.name
        );
    }
    // every other program: the same launches as before
    for g in before.by_prog() {
        if g.name.starts_with("attn_") {
            continue;
        }
        assert_eq!(n(g.name), g.launches as usize, "{}", g.name);
    }
    assert!(old_progs.iter().any(|p| p.starts_with("attn_back_tile0")));
    // (b) synthetic times: 1 µs a launch, 7 µs each attn_dsum
    let mut pr2 = pr.clone();
    let ns: Vec<u64> = kinds
        .iter()
        .map(|k| if *k == FlashKind::Dsum { 7_000 } else { 1_000 })
        .collect();
    pr2.add_step(&ns).unwrap();
    let dsum = pr2
        .by_prog()
        .into_iter()
        .find(|g| g.name == FLASH_DSUM_PROG)
        .unwrap();
    assert_eq!(dsum.median_ns, 7_000 * l as u64);
    let mut tags_before: Vec<&str> = before.by_tag().iter().map(|g| g.name).collect();
    let mut tags_after: Vec<&str> = pr2.by_tag().iter().map(|g| g.name).collect();
    tags_before.sort_unstable();
    tags_after.sort_unstable();
    assert_eq!(tags_before, tags_after, "attn_dsum nu aduce etichete noi");
    assert_eq!(
        pr2.total_ns(),
        1_000 * before.launches() as u64 + 7_000 * l as u64
    );
    // (c) refusals
    assert!(before.clone().with_flash(&kinds[1..]).is_err(), "alt numar");
    let no_dsum: Vec<FlashKind> = kinds
        .iter()
        .filter(|k| **k != FlashKind::Dsum)
        .copied()
        .collect();
    assert!(
        before.clone().with_flash(&no_dsum).is_err(),
        "fara attn_dsum"
    );
    let i = kinds.iter().position(|k| *k == FlashKind::Dsum).unwrap();
    let mut swapped = kinds.clone();
    swapped.swap(i, i + 1);
    assert!(before.clone().with_flash(&swapped).is_err(), "dsum dupa kv");
    let mut wrong = kinds.clone();
    let j = kinds.iter().position(|k| *k == FlashKind::Same).unwrap();
    wrong[j] = FlashKind::Fwd;
    let f = kinds.iter().position(|k| *k == FlashKind::Fwd).unwrap();
    wrong[f] = FlashKind::Same;
    assert!(before.clone().with_flash(&wrong).is_err(), "alt program");
    let mut stepped = before.clone();
    stepped.add_step(&vec![1; before.launches()]).unwrap();
    assert!(stepped.with_flash(&kinds).is_err(), "dupa pasi");
    eprintln!(
        "T455: profilul F7 {} -> {} lansari; programe noi {FLASH_FWD_PROG} / {FLASH_DSUM_PROG} / {FLASH_KV_PROG} / {FLASH_DQ_PROG} x {l}",
        before.launches(),
        pr.launches()
    );
}
