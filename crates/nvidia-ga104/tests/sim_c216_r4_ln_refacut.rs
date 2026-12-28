//! T543e–f — C-216 (E) b R-4 step 3 (`docs/C-216_R4_REFAC.md` §6; predictions R4-12, R4-13 pushed before this file,
//! `f7dd433`; session 542), **SIMULARE**: the whole step of the mini model of T542 (3 layers, P5c + P5d plan, `attn13`,
//! the os-500 rates, the attention on the tensor cores) with `Plan::with_ln_recompute` (alone, and with
//! `Plan::with_act_recompute` on top) against today's plan: (e) R4-12, 5 steps, the losses, the gradient of step 1 and
//! the weights bit for bit; (f) R4-13, the plan with its `refacere:ln*` launches taken out is NOT the same step, and
//! differs only in the W of `qkv` and `fc` of the two rebuilt layers. This is the mixed list (the forward LayerNorm on
//! `ln_fwd`), not the 8-bit chain (T543a–d: CALCUL on the night's 509 / 520 QMDs). Everything on `gpu-sim` — the CPU
//! model of the programs; nothing here runs on the RTX 3070 Ti.

use gpu_compute::train::{AdamW, Arch, Recipe};
use gpu_sim::cmdproc::{
    ATTN_BACK_TILE_TC16_NEEDS, ATTN_BACK_TILE_TC16_V4_NEEDS, ATTN_BACK_TILE_TC16_V4PF_NEEDS,
    ATTN_BACK_TILE0_TC_NEEDS, ATTN_FWD_TC_NEEDS, CommandProcessor, GNORM_NEEDS, LN_BACK_NEEDS,
    LN_BACK_RES_NEEDS, LN_FWD_NEEDS, MM_TC_GELU_NEEDS, MM_TC_NEEDS, MM_TC_PF_NEEDS, MM_TC_V4_NEEDS,
    MM_TC_V5_NEEDS, MM_TC_V6_NEEDS, MM_TC_V7_GELU_NEEDS, MM_TC_V7_GELUF_NEEDS, MM_TC_V7_NEEDS,
    MM_TC_V7_RES_NEEDS, MM_TC_V8_GELU_NEEDS, MM_TC_V8_GELUF_NEEDS, MM_TC_V8_NEEDS,
    MM_TC_V8_RES_NEEDS, MM_TC_V8N_GELU_NEEDS, MM_TC_V8N_GELUF_NEEDS, MM_TC_V8N_NEEDS,
    MM_TC_V8N_RES_NEEDS, MM_TC_V8R_NEEDS, MM_TC_V8R_RES_NEEDS, MM_TRAIN_GELU_NEEDS, MM_TRAIN_NEEDS,
    Needs, XENT_NEEDS, attn_back_on_cpu, attn_back_tile_on_cpu, attn_back_tile_tc16_on_cpu,
    attn_back_tile_tc16_v4_on_cpu, attn_back_tile_tc16_v4pf_on_cpu, attn_back_tile0_on_cpu,
    attn_back_tile0_tc_on_cpu, attn_fwd_on_cpu, attn_fwd_tc_on_cpu, attn_fwd_tile_on_cpu,
    attn_p_on_cpu, attn_p_tile_on_cpu, colsum_on_cpu, colsum_part_on_cpu, emb_back_on_cpu,
    emb_fwd_on_cpu, gelu_tr_on_cpu, gnorm_on_cpu, ln_back_on_cpu, ln_back_res_on_cpu,
    ln_fwd_on_cpu, mm_tc_gelu_on_cpu, mm_tc_on_cpu, mm_tc_pf_on_cpu, mm_tc_v4_on_cpu,
    mm_tc_v5_on_cpu, mm_tc_v6_on_cpu, mm_tc_v7_gelu_on_cpu, mm_tc_v7_geluf_on_cpu, mm_tc_v7_on_cpu,
    mm_tc_v7_res_on_cpu, mm_tc_v8_gelu_on_cpu, mm_tc_v8_geluf_on_cpu, mm_tc_v8_on_cpu,
    mm_tc_v8_res_on_cpu, mm_tc_v8n_gelu_on_cpu, mm_tc_v8n_geluf_on_cpu, mm_tc_v8n_on_cpu,
    mm_tc_v8n_res_on_cpu, mm_tc_v8r_on_cpu, mm_tc_v8r_res_on_cpu, mm_train_gelu_on_cpu,
    mm_train_on_cpu, opt_step_on_cpu, vadd_on_cpu, xent_on_cpu,
};
use nvidia_ga104::attn_back_tile_tc16::ATTN_BACK_TILE_TC16;
use nvidia_ga104::attn_back_tile_tc16_v4::ATTN_BACK_TILE_TC16_V4;
use nvidia_ga104::attn_back_tile_tc16_v4pf::ATTN_BACK_TILE_TC16_V4PF;
use nvidia_ga104::attn_back_tile0_tc::ATTN_BACK_TILE0_TC;
use nvidia_ga104::attn_fwd_tc::ATTN_FWD_TC;
use nvidia_ga104::mm_tc::MM_TC;
use nvidia_ga104::mm_tc_fast_gelu::{MM_TC_V7_GELU, MM_TC_V8_GELU, MM_TC_V8N_GELU};
use nvidia_ga104::mm_tc_fast_gelu_fwd::{MM_TC_V7_GELUF, MM_TC_V8_GELUF, MM_TC_V8N_GELUF};
use nvidia_ga104::mm_tc_fast_res::{MM_TC_V7_RES, MM_TC_V8_RES, MM_TC_V8N_RES, MM_TC_V8R_RES};
use nvidia_ga104::mm_tc_gelu::MM_TC_GELU;
use nvidia_ga104::mm_tc_pf::MM_TC_PF;
use nvidia_ga104::mm_tc_v4::MM_TC_V4;
use nvidia_ga104::mm_tc_v5::MM_TC_V5;
use nvidia_ga104::mm_tc_v6::MM_TC_V6;
use nvidia_ga104::mm_tc_v7::MM_TC_V7;
use nvidia_ga104::mm_tc_v8::{self as t8, MM_TC_V8, MM_TC_V8N};
use nvidia_ga104::mm_tc_v8r::MM_TC_V8R;
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::train_step::{
    self as ts, Attn0Programs, AttnTcFast, AttnTcProgram, GeluFast, GeluFwdFast, MixedLaunch,
    PROGRAMS_ALL_FUSED2, Plan, Prog, ResFast, TcPick, TcPrograms, V8Programs,
};
use nvidia_ga104::transfer;
use nvidia_rm570::regs::clc7c0 as c;

/// The mini model of T297 / T304 / T311, with **3 layers** (two of them rebuild `act` under R-4).
const MINI: Arch = Arch {
    vocab: 16_384,
    ctx: 64,
    n_emb: 128,
    heads: 2,
    layers: 3,
};
const B: usize = 2;
const T: usize = 64;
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
const G7: u64 = PROGS + 0x1_0000 * 41;
const G8: u64 = PROGS + 0x1_0000 * 42;
const G8N: u64 = PROGS + 0x1_0000 * 43;
const V8R: u64 = PROGS + 0x1_0000 * 44;
const F7: u64 = PROGS + 0x1_0000 * 48;
const F8: u64 = PROGS + 0x1_0000 * 50; // the geluf programs are ~70 KiB: two 64 KiB slots each
const F8N: u64 = PROGS + 0x1_0000 * 52;
const R7: u64 = PROGS + 0x1_0000 * 54;
const R8: u64 = PROGS + 0x1_0000 * 56; // two 64 KiB slots each, as the geluf programs
const R8N: u64 = PROGS + 0x1_0000 * 58;
const R8R: u64 = PROGS + 0x1_0000 * 60;
const RF: ResFast = ResFast {
    v7: R7,
    v8: R8,
    v8n: R8N,
    v8r: R8R,
};
const GFF: GeluFwdFast = GeluFwdFast {
    v7: F7,
    v8: F8,
    v8n: F8N,
};
const GF: GeluFast = GeluFast {
    v7: G7,
    v8: G8,
    v8n: G8N,
};
/// The os-500 rates, as the OS runs `--pas-v8` since os-503.
const P8: V8Programs = V8Programs {
    v8: V8,
    v8n: V8N,
    sms: 48,
    rates: t8::RATES_OS500,
};
/// Where `colsum_part` is loaded (see [`prog_va`]).
const CSP: u64 = PROGS + 0x1_0000 * 40;
const HEAP: u64 = VA + 0x100_0000;
const _: () = assert!(R8R + 0x2_0000 <= HEAP);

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
    if p == Prog::ColsumPart {
        // Index 24 = TCG's slot in this harness: put `colsum_part` after every other program.
        return CSP;
    }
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
    let mut g = Rng(0x00c1_9e10_2026_1126);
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
    let mut g = Rng(0x5eed_0000_0000_0253);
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
    cp.register_program_with_needs(MM_TC_V8R, mm_tc_v8r_on_cpu, MM_TC_V8R_NEEDS);
    cp.mem.write(V8R, MM_TC_V8R);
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
    cp.register_program_with_needs(MM_TC_V7_GELU, mm_tc_v7_gelu_on_cpu, MM_TC_V7_GELU_NEEDS);
    cp.mem.write(G7, MM_TC_V7_GELU);
    cp.register_program_with_needs(MM_TC_V8_GELU, mm_tc_v8_gelu_on_cpu, MM_TC_V8_GELU_NEEDS);
    cp.mem.write(G8, MM_TC_V8_GELU);
    cp.register_program_with_needs(MM_TC_V8N_GELU, mm_tc_v8n_gelu_on_cpu, MM_TC_V8N_GELU_NEEDS);
    cp.mem.write(G8N, MM_TC_V8N_GELU);
    cp.mem.write(AFT, ATTN_FWD_TC);
    cp.register_program_with_needs(MM_TC_V7_GELUF, mm_tc_v7_geluf_on_cpu, MM_TC_V7_GELUF_NEEDS);
    cp.mem.write(F7, MM_TC_V7_GELUF);
    cp.register_program_with_needs(MM_TC_V8_GELUF, mm_tc_v8_geluf_on_cpu, MM_TC_V8_GELUF_NEEDS);
    cp.mem.write(F8, MM_TC_V8_GELUF);
    cp.register_program_with_needs(
        MM_TC_V8N_GELUF,
        mm_tc_v8n_geluf_on_cpu,
        MM_TC_V8N_GELUF_NEEDS,
    );
    cp.mem.write(F8N, MM_TC_V8N_GELUF);
    cp.register_program_with_needs(MM_TC_V7_RES, mm_tc_v7_res_on_cpu, MM_TC_V7_RES_NEEDS);
    cp.mem.write(R7, MM_TC_V7_RES);
    cp.register_program_with_needs(MM_TC_V8_RES, mm_tc_v8_res_on_cpu, MM_TC_V8_RES_NEEDS);
    cp.mem.write(R8, MM_TC_V8_RES);
    cp.register_program_with_needs(MM_TC_V8N_RES, mm_tc_v8n_res_on_cpu, MM_TC_V8N_RES_NEEDS);
    cp.mem.write(R8N, MM_TC_V8N_RES);
    cp.register_program_with_needs(MM_TC_V8R_RES, mm_tc_v8r_res_on_cpu, MM_TC_V8R_RES_NEEDS);
    cp.mem.write(R8R, MM_TC_V8R_RES);
    let csp = Prog::ColsumPart.code();
    cp.register_program(csp, colsum_part_on_cpu);
    cp.mem.write(CSP, csp);
    cp
}

fn scale() -> f32 {
    ts::loss_scale_for(MINI.vocab, B * T)
}

/// The P5d plan shape on the mini model (`new_tiles3` + `with_colsum_split` + `with_fused_back` + `with_fused_gelu` +
/// `with_fused_gelu_fwd` + `with_fused_res_fwd`), + `with_ln_recompute` when `ln`, + `with_act_recompute` when `act`.
fn plan_mini(inputs: &[u32], ln: bool, act: bool) -> Plan {
    let mut p = Plan::new_tiles3(MINI, B, T, inputs, HEAP)
        .unwrap()
        .with_colsum_split()
        .with_fused_back()
        .with_fused_gelu()
        .with_fused_gelu_fwd()
        .with_fused_res_fwd();
    if ln {
        p = p.with_ln_recompute().unwrap();
    }
    if act {
        p = p.with_act_recompute().unwrap();
    }
    p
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

type Packed = (Vec<u8>, Vec<u64>, Vec<Option<TcPick>>);

/// `pack_mixed_fast_attn13` with the P5b GELU' variants, `v8r_va`, the P5c `geluf` programs, `res_fwd`, the os-503
/// guard, the attention on the tensor cores.
fn pack13(
    list: &[MixedLaunch],
    p8: Option<V8Programs>,
    v8r_va: u64,
    res_fwd: Option<ResFast>,
) -> Result<Packed, String> {
    ts::pack_mixed_fast_attn13(
        list,
        prog_va,
        &FAST,
        V5,
        V6,
        V7,
        p8,
        t8::LONG_K_OS503,
        AFT,
        Some(GF),
        v8r_va,
        Some(GFF),
        res_fwd,
        AT,
        FV4,
        A0,
        Some(64 * KIB),
        ZONE,
    )
    .map_err(|e| format!("{e:?}"))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Today,
    Ln,
    LnAct,
    /// The step-3 arena without its `refacere:ln*` launches: the wrong thing, for R4-13.
    LnNoRebuild,
}

struct Out {
    losses: Vec<Vec<u32>>,
    grad1: Vec<u32>,
    weights: Vec<u32>,
    launches: usize,
    bytes: u64,
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn run(mode: Mode) -> Out {
    let (inputs, targets) = batch();
    let params = initial();
    let plan = plan_mini(&inputs, mode != Mode::Today, mode == Mode::LnAct);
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
        grad1: Vec::new(),
        weights: Vec::new(),
        launches: 0,
        bytes: plan.bytes(),
    };
    for step in 1..=STEPS {
        let list = plan
            .step_mixed(Recipe::AdamW513, &opt, step, scale())
            .unwrap();
        assert_eq!(
            list.len(),
            plan.launches_per_step_mixed(Recipe::AdamW513),
            "launches_per_step_mixed"
        );
        let list = if mode == Mode::LnNoRebuild {
            list.into_iter()
                .filter(|l| {
                    !matches!(l, MixedLaunch::Std(x)
                        if x.tag == ts::TAG_LN1_RECOMPUTE || x.tag == ts::TAG_LN2_RECOMPUTE)
                })
                .collect()
        } else {
            list
        };
        let list =
            ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(list).unwrap()).unwrap())
                .unwrap();
        let (zone, qmds, _) = pack13(&list, Some(P8), 0, Some(RF)).unwrap();
        out.launches = list.len();
        submit(&mut cp, &mut first, &zone, &qmds).unwrap();
        out.losses
            .push(bits(&cp.mem.read_f32s(plan.loss_rows, B * T).unwrap()));
        if step == 1 {
            out.grad1 = bits(&cp.mem.read_f32s(plan.g, plan.n_params).unwrap());
        }
    }
    out.weights = bits(&cp.mem.read_f32s(plan.w, plan.n_params).unwrap());
    out
}

fn mean(v: &[u32]) -> f32 {
    v.iter().map(|&x| f32::from_bits(x)).sum::<f32>() / v.len() as f32
}

/// T543e (R4-12), SIMULARE: 5 steps, `h1` / `h2` rebuilt (alone and with `act` rebuilt too) = today bit for bit.
#[test]
fn t543e_whole_step_ln_same_bits() {
    let a = run(Mode::Today);
    let zone_h = (4 * (B * T * MINI.n_emb) as u64).div_ceil(256) * 256 + 256;
    let zone_act = (4 * (B * T * 4 * MINI.n_emb) as u64).div_ceil(256) * 256 + 256;
    let mut r12 = true;
    for (mode, want_saved, want_launches) in [
        (Mode::Ln, 4 * zone_h, 4usize),
        (Mode::LnAct, 4 * zone_h + 2 * zone_act, 6),
    ] {
        let b = run(mode);
        let saved = a.bytes - b.bytes;
        let differ = a
            .weights
            .iter()
            .zip(&b.weights)
            .filter(|(x, y)| x != y)
            .count();
        let g_differ = a.grad1.iter().zip(&b.grad1).filter(|(x, y)| x != y).count();
        let losses_same = a.losses == b.losses;
        println!(
            "kt T543 R4-12 SIMULARE {mode:?} {STEPS} pasi, 3 straturi: pierderi medii azi {:?} / {mode:?} {:?}; pierderile la bit: {losses_same}; gradientul pasului 1 diferit {g_differ} din {}; greutati diferite {differ} din {}; lansari {} -> {}; arena -{saved} octeti (asteptat {want_saved})",
            a.losses.iter().map(|l| mean(l)).collect::<Vec<_>>(),
            b.losses.iter().map(|l| mean(l)).collect::<Vec<_>>(),
            a.grad1.len(),
            a.weights.len(),
            a.launches,
            b.launches
        );
        r12 &= losses_same
            && g_differ == 0
            && differ == 0
            && saved == want_saved
            && b.launches == a.launches + want_launches;
    }
    let sizes = 4 * zone_h == 263_168 && 4 * zone_h + 2 * zone_act == 787_968;
    println!("T543 R4-12 {}", if r12 && sizes { "DA" } else { "NU" });
    assert!(r12 && sizes, "R4-12");
}

/// T543f (R4-13), SIMULARE: without the rebuild the shared `h1` / `h2` hold the last layer's values in every backward
/// layer: the gradient of step 1 differs — only in the W of `qkv` and `fc` of layers 0 and 1 — the loss of step 1
/// does not.
#[test]
fn t543f_without_the_rebuild_not_the_same() {
    let a = run(Mode::Today);
    let c = run(Mode::LnNoRebuild);
    let loss1_same = a.losses[0] == c.losses[0];
    // where the differences are, by tensor
    let mut at = 0usize;
    let mut where_ = Vec::new();
    let mut outside = 0usize;
    let mut total = 0usize;
    let specs = MINI.tensors();
    // straturi.l.* holds 12 tensors from index 2: W of qkv at +2, W of fc at +8
    let allowed: Vec<String> = [0usize, 1]
        .iter()
        .flat_map(|&l| {
            [
                specs[2 + 12 * l + 2].name.clone(),
                specs[2 + 12 * l + 8].name.clone(),
            ]
        })
        .collect();
    for t in specs.iter() {
        let n = t.elements();
        let d = (at..at + n).filter(|&i| a.grad1[i] != c.grad1[i]).count();
        if d > 0 {
            where_.push((t.name.clone(), d));
            total += d;
            if !allowed.contains(&t.name) {
                outside += d;
            }
        }
        at += n;
    }
    println!("T543 R4-13 voie doar in {allowed:?}");
    println!(
        "kt T543 R4-13 SIMULARE fara refacere: pierderea pasului 1 la fel {loss1_same}; gradientul pasului 1 diferit {total} din {}: {where_:?}; in afara W qkv / fc ale straturilor 0, 1: {outside}; lansari {}",
        a.grad1.len(),
        c.launches
    );
    let r13 = loss1_same && total > 0 && total <= 229_376 && outside == 0;
    println!("T543 R4-13 {}", if r13 { "DA" } else { "NU" });
    assert!(r13, "R4-13");
}
