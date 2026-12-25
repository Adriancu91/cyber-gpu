//! T525b–d — C-210 R-8 step 2, COADA nr. 39 (`docs/C-210_R8_TRIUNGHI.md` §6, predictions R8T-15…R8T-20 pushed before
//! this code, `11f5e29`; session 513): **the whole step** with P folded. An aligned mini model (d = 64, T = 128: two row
//! tiles, so the fold is a real one — 64 × 192 per head instead of 128 × 128), its mixed list packed by today's mixed
//! packer with the night's attention (`attn_fwd_tc`, `attn_back_tile0_tc_v5` in the `v4` slot, `attn_back_tile_tc16_v4`),
//! against the same list on `Plan::with_folded_p` finished by `attn_fold::finish_folded` (the three folded programs in
//! place). (b) R8T-18: 5 steps, losses, norms and weights bit for bit; (c) the fold plan WITHOUT `finish_folded` does
//! not give those bits (the rewrite is what makes it right); (d) R8T-20, `finish_folded`'s refusals leave the zone.
//! This is the mixed list (F32 / tensor-core products), not the 8-bit chain: the 8-bit rewrites do not touch the
//! attention (T525a, CALCUL on the night's 487 QMDs). Everything on `gpu-sim` — **SIMULARE**, the CPU model of the
//! programs; nothing here runs on the RTX 3070 Ti.

use gpu_compute::train::{AdamW, Arch, Recipe};
use gpu_sim::cmdproc::{
    ATTN_BACK_TILE_TC16_NEEDS, ATTN_BACK_TILE_TC16_V4_FOLD_NEEDS, ATTN_BACK_TILE_TC16_V4_NEEDS,
    ATTN_BACK_TILE_TC16_V4PF_NEEDS, ATTN_BACK_TILE0_TC_NEEDS, ATTN_BACK_TILE0_TC_V5_FOLD_NEEDS,
    ATTN_BACK_TILE0_TC_V5_NEEDS, ATTN_FWD_TC_FOLD_NEEDS, ATTN_FWD_TC_NEEDS, CommandProcessor,
    GNORM_NEEDS, LN_BACK_NEEDS, LN_BACK_RES_NEEDS, LN_FWD_NEEDS, MM_TC_GELU_NEEDS, MM_TC_NEEDS,
    MM_TC_PF_NEEDS, MM_TC_V4_NEEDS, MM_TC_V5_NEEDS, MM_TC_V6_NEEDS, MM_TC_V7_NEEDS, MM_TC_V8_NEEDS,
    MM_TC_V8N_NEEDS, MM_TRAIN_GELU_NEEDS, MM_TRAIN_NEEDS, Needs, XENT_NEEDS, attn_back_on_cpu,
    attn_back_tile_on_cpu, attn_back_tile_tc16_on_cpu, attn_back_tile_tc16_v4_fold_on_cpu,
    attn_back_tile_tc16_v4_on_cpu, attn_back_tile_tc16_v4pf_on_cpu, attn_back_tile0_on_cpu,
    attn_back_tile0_tc_on_cpu, attn_back_tile0_tc_v5_fold_on_cpu, attn_back_tile0_tc_v5_on_cpu,
    attn_fwd_on_cpu, attn_fwd_tc_fold_on_cpu, attn_fwd_tc_on_cpu, attn_fwd_tile_on_cpu,
    attn_p_on_cpu, attn_p_tile_on_cpu, colsum_on_cpu, emb_back_on_cpu, emb_fwd_on_cpu,
    gelu_tr_on_cpu, gnorm_on_cpu, ln_back_on_cpu, ln_back_res_on_cpu, ln_fwd_on_cpu,
    mm_tc_gelu_on_cpu, mm_tc_on_cpu, mm_tc_pf_on_cpu, mm_tc_v4_on_cpu, mm_tc_v5_on_cpu,
    mm_tc_v6_on_cpu, mm_tc_v7_on_cpu, mm_tc_v8_on_cpu, mm_tc_v8n_on_cpu, mm_train_gelu_on_cpu,
    mm_train_on_cpu, opt_step_on_cpu, vadd_on_cpu, xent_on_cpu,
};
use nvidia_ga104::attn_back_tile_tc16::ATTN_BACK_TILE_TC16;
use nvidia_ga104::attn_back_tile_tc16_v4::ATTN_BACK_TILE_TC16_V4;
use nvidia_ga104::attn_back_tile_tc16_v4pf::ATTN_BACK_TILE_TC16_V4PF;
use nvidia_ga104::attn_back_tile0_tc::ATTN_BACK_TILE0_TC;
use nvidia_ga104::attn_back_tile0_tc_v5::ATTN_BACK_TILE0_TC_V5;
use nvidia_ga104::attn_fold::{self as fold, FoldPrograms};
use nvidia_ga104::attn_fwd_tc::ATTN_FWD_TC;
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
    self as ts, Attn0Programs, AttnTcFast, AttnTcProgram, MixedLaunch, PROGRAMS_ALL_FUSED2, Plan,
    Prog, TcPick, TcPrograms, V8Programs,
};
use nvidia_ga104::transfer;
use nvidia_rm570::regs::clc7c0 as c;

/// An aligned mini model: d = 128 / 2 = 64, T = 128 (two row / key tiles: the fold pairs row tile 0 with row tile 1).
const MINI: Arch = Arch {
    vocab: 16_384,
    ctx: 128,
    n_emb: 128,
    heads: 2,
    layers: 2,
};
const B: usize = 2;
const T: usize = 128;
const STEPS: u32 = 5;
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
/// `attn_back_tile0_tc_v5`, loaded in the packer's `v4` slot (as the night: v5 runs with v4's QMD).
const ATC0V5: u64 = PROGS + 0x1_0000 * 39;
/// The three folded programs.
const FOLD: FoldPrograms = FoldPrograms {
    fwd: PROGS + 0x1_0000 * 60,
    back0: PROGS + 0x1_0000 * 61,
    back16: PROGS + 0x1_0000 * 62,
};
/// Today's three attention programs, as the packer puts them in the QMDs.
const TODAY: FoldPrograms = FoldPrograms {
    fwd: AFT,
    back0: ATC0V5,
    back16: ATC16V4,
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
const A0: Attn0Programs = Attn0Programs {
    tc: ATC0,
    v4: ATC0V5,
};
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

fn initial() -> Vec<Vec<f32>> {
    let mut g = Rng(0x00c2_1008_2026_1226);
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

fn batch() -> (Vec<u32>, Vec<u32>) {
    let mut g = Rng(0x5eed_0000_0000_0525);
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
    cp.register_program_with_needs(
        ATTN_BACK_TILE0_TC_V5,
        attn_back_tile0_tc_v5_on_cpu,
        ATTN_BACK_TILE0_TC_V5_NEEDS,
    );
    cp.mem.write(ATC0V5, ATTN_BACK_TILE0_TC_V5);
    // the three folded programs (C-210 R-8)
    cp.register_program_with_needs(
        fold::ATTN_FWD_TC_FOLD,
        attn_fwd_tc_fold_on_cpu,
        ATTN_FWD_TC_FOLD_NEEDS,
    );
    cp.mem.write(FOLD.fwd, fold::ATTN_FWD_TC_FOLD);
    cp.register_program_with_needs(
        fold::ATTN_BACK_TILE0_TC_V5_FOLD,
        attn_back_tile0_tc_v5_fold_on_cpu,
        ATTN_BACK_TILE0_TC_V5_FOLD_NEEDS,
    );
    cp.mem.write(FOLD.back0, fold::ATTN_BACK_TILE0_TC_V5_FOLD);
    cp.register_program_with_needs(
        fold::ATTN_BACK_TILE_TC16_V4_FOLD,
        attn_back_tile_tc16_v4_fold_on_cpu,
        ATTN_BACK_TILE_TC16_V4_FOLD_NEEDS,
    );
    cp.mem.write(FOLD.back16, fold::ATTN_BACK_TILE_TC16_V4_FOLD);
    cp
}

fn scale() -> f32 {
    ts::loss_scale_for(MINI.vocab, B * T)
}

/// The mini plan (`new_tiles3`), folded or not.
fn plan_mini(folded: bool) -> Plan {
    let (inputs, _) = batch();
    let p = Plan::new_tiles3(MINI, B, T, &inputs, HEAP).unwrap();
    if folded {
        p.with_folded_p().unwrap()
    } else {
        p
    }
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

/// The night's attention on the list (`attn_fwd_tc`, dS, dqkv on the tensor cores).
fn night_list(plan: &Plan, opt: &AdamW, step: u32) -> Vec<MixedLaunch> {
    let l = plan
        .step_mixed(Recipe::AdamW513, opt, step, scale())
        .unwrap();
    ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(l).unwrap()).unwrap()).unwrap()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[derive(Debug, PartialEq)]
struct Out {
    losses: Vec<u32>,
    norms: Vec<u32>,
    weights: Vec<u32>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// Today's plan and programs.
    Today,
    /// `with_folded_p` + `finish_folded`.
    Folded,
    /// `with_folded_p` with today's programs (no `finish_folded`): the wrong thing, for (c).
    FoldedNoFinish,
}

/// `STEPS` steps on the simulated board; `Err` if a step stopped.
fn run(mode: Mode) -> Result<Out, String> {
    let (inputs, targets) = batch();
    let params = initial();
    let plan = plan_mini(mode != Mode::Today);
    let mut cp = board();
    for (va, b) in plan.uploads(&params, &inputs, &targets).unwrap() {
        cp.mem.write(va, &b);
    }
    for (va, b) in plan.mixed_uploads(scale()).unwrap() {
        cp.mem.write(va, &b);
    }
    // dS mapped (zeros), as on the board: v5 keeps the words right of the diagonal tile (reads them first)
    cp.mem
        .write(plan.ds, &vec![0u8; 4 * B * MINI.heads * T * T]);
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let mut first = 0x7000u32;
    let mut out = Out {
        losses: Vec::new(),
        norms: Vec::new(),
        weights: Vec::new(),
    };
    for step in 1..=STEPS {
        let list = night_list(&plan, &opt, step);
        let (mut zone, qmds, _) = pack(&list, ZONE);
        if mode == Mode::Folded {
            let r = fold::finish_folded(
                &mut zone,
                ZONE,
                &list,
                &qmds,
                0,
                &qmds,
                &[],
                &plan,
                TODAY,
                FOLD,
            )
            .unwrap();
            assert_eq!(
                (r.fwd, r.back0, r.back16),
                (MINI.layers, MINI.layers, MINI.layers),
                "o atentie din fiecare pe strat"
            );
        }
        submit(&mut cp, &mut first, &zone, &qmds)?;
        out.losses
            .extend(bits(&cp.mem.read_f32s(plan.loss_rows, B * T).unwrap()));
        out.norms
            .extend(bits(&cp.mem.read_f32s(plan.res, 1).unwrap()));
    }
    out.weights = bits(&cp.mem.read_f32s(plan.w, plan.n_params).unwrap());
    Ok(out)
}

/// T525b (R8T-18), SIMULARE: the whole step, 5 steps — folded = today bit for bit.
#[test]
fn t525b_whole_step_folded_same_bits() {
    let a = plan_mini(false);
    let b = plan_mini(true);
    let saved = a.bytes() - b.bytes();
    // per layer: 2 · 2 · 128 · 128 · 4 = 262 144 → 2 · 2 · 64 · 192 · 4 = 196 608
    assert_eq!(saved, MINI.layers as u64 * 65_536, "R8T-18: arena mini");
    assert_eq!(b.folded_p_saved(), saved);
    let today = run(Mode::Today).unwrap();
    let folded = run(Mode::Folded).unwrap();
    let mean = |v: &[u32], s: usize| -> Vec<f32> {
        v.chunks(s)
            .map(|c| c.iter().map(|&x| f32::from_bits(x)).sum::<f32>() / s as f32)
            .collect()
    };
    let differ = today
        .weights
        .iter()
        .zip(&folded.weights)
        .filter(|(x, y)| x != y)
        .count();
    println!(
        "kt t525b R8T-18 SIMULARE {STEPS} pasi: pierderi medii azi {:?} / impaturit {:?}; norme {:?} / {:?}; greutati diferite {differ} din {}; arena -{saved} octeti",
        mean(&today.losses, B * T),
        mean(&folded.losses, B * T),
        today
            .norms
            .iter()
            .map(|&x| f32::from_bits(x))
            .collect::<Vec<_>>(),
        folded
            .norms
            .iter()
            .map(|&x| f32::from_bits(x))
            .collect::<Vec<_>>(),
        today.weights.len()
    );
    assert_eq!(today.losses, folded.losses, "R8T-18: pierderile pe randuri");
    assert_eq!(today.norms, folded.norms, "R8T-18: normele");
    assert_eq!(differ, 0, "R8T-18: greutatile");
}

/// T525c, SIMULARE: the folded arena with today's programs (no `finish_folded`) is NOT the same step — today's
/// forward program writes P whole over the next zones (or the step stops).
#[test]
fn t525c_folded_plan_needs_the_finish() {
    let today = run(Mode::Today).unwrap();
    match run(Mode::FoldedNoFinish) {
        Ok(o) => {
            println!(
                "kt t525c: fara finish_folded pierderile difera: {}",
                o.losses != today.losses
            );
            assert_ne!(o, today, "fara finish_folded nu poate iesi la bit");
        }
        Err(e) => println!("kt t525c: fara finish_folded pasul s-a oprit: {e}"),
    }
}

/// T525d (R8T-20, the finish's side), SIMULARE list: every refusal leaves the zone as it was.
#[test]
fn t525d_finish_refusals_leave_the_zone() {
    let opt = AdamW::new(&initial(), LR, 0.9, 0.999, 1e-8, 0.1);
    let fp = plan_mini(true);
    let list = night_list(&fp, &opt, 1);
    let (zone, qmds, _) = pack(&list, ZONE);
    let mut cases: Vec<(&str, String)> = Vec::new();
    let mut try_it = |what: &'static str,
                      z0: &[u8],
                      list: &[MixedLaunch],
                      qmds: &[u64],
                      tables: &[(u64, &[u8])],
                      plan: &Plan,
                      today: FoldPrograms,
                      fold_p: FoldPrograms| {
        let mut z = z0.to_vec();
        let r = fold::finish_folded(
            &mut z, ZONE, list, qmds, 0, qmds, tables, plan, today, fold_p,
        );
        assert!(r.is_err(), "{what}: trebuia refuzat");
        assert_eq!(z, z0, "{what}: zona schimbata la refuz");
        cases.push((what, format!("{:?}", r.unwrap_err())));
    };
    // the plan is not folded
    let tp = plan_mini(false);
    try_it(
        "plan neimpaturit",
        &zone,
        &list,
        &qmds,
        &[],
        &tp,
        TODAY,
        FOLD,
    );
    // an address 0 / unaligned / the same in both sets
    let mut f0 = FOLD;
    f0.back0 = 0;
    try_it("adresa 0", &zone, &list, &qmds, &[], &fp, TODAY, f0);
    let mut f1 = FOLD;
    f1.fwd += 0x10;
    try_it(
        "adresa nealiniata",
        &zone,
        &list,
        &qmds,
        &[],
        &fp,
        TODAY,
        f1,
    );
    let mut f2 = FOLD;
    f2.back16 = TODAY.back16;
    try_it("aceeasi adresa", &zone, &list, &qmds, &[], &fp, TODAY, f2);
    // another attention program in the slot: tc16 without `_v4` (today = ATC16 is not what the packer put)
    let mut t1 = TODAY;
    t1.back16 = ATC16;
    try_it("alt program dqkv", &zone, &list, &qmds, &[], &fp, t1, FOLD);
    let mut t2 = TODAY;
    t2.back0 = ATC0;
    try_it(
        "tile0_tc in loc de v5",
        &zone,
        &list,
        &qmds,
        &[],
        &fp,
        t2,
        FOLD,
    );
    // an F32 attention left in the list (the forward pass not moved to attn_fwd_tc)
    let l32 = {
        let l = fp.step_mixed(Recipe::AdamW513, &opt, 1, scale()).unwrap();
        ts::attn0_tc_list(ts::attn_tc_list(l).unwrap()).unwrap()
    };
    let (z32, q32, _) = pack(&l32, ZONE);
    try_it("atentie F32", &z32, &l32, &q32, &[], &fp, TODAY, FOLD);
    // a list of another plan (today's arena): the attention is not on the folded plan's zones
    let ltp = night_list(&tp, &opt, 1);
    let (ztp, qtp, _) = pack(&ltp, ZONE);
    try_it(
        "lista planului de azi",
        &ztp,
        &ltp,
        &qtp,
        &[],
        &fp,
        TODAY,
        FOLD,
    );
    // a table that names a folded zone
    let word = (fp.layers[1].p + 64).to_le_bytes();
    let table: Vec<u8> = [vec![0u8; 16], word.to_vec(), vec![0u8; 8]].concat();
    try_it(
        "tabel spre P",
        &zone,
        &list,
        &qmds,
        &[(VA + 0x7000_0000, &table[..])],
        &fp,
        TODAY,
        FOLD,
    );
    // lists of other lengths
    try_it(
        "liste de alta lungime",
        &zone,
        &list,
        &qmds[..qmds.len() - 1],
        &[],
        &fp,
        TODAY,
        FOLD,
    );
    for (w, e) in &cases {
        println!("kt t525d {w}: {e}");
    }
    // and the good case goes through on the same zone
    let mut z = zone.clone();
    let r =
        fold::finish_folded(&mut z, ZONE, &list, &qmds, 0, &qmds, &[], &fp, TODAY, FOLD).unwrap();
    assert_eq!((r.fwd, r.back0, r.back16), (2, 2, 2));
    assert_eq!(r.scanned, qmds.len());
}
