//! C-168 p.3 Z3 in the step (session 300) — T316, SIMULARE: the 100 KiB step of GA10x for the whole fast mixed step
//! (`lift_zone_to_sm_step_100k`, `pack_mixed_fast_attn14_ga10x`, `pack_mixed_fast_via_ram_attn14_ga10x`,
//! `pack_with_sm_step_ga10x`). The plan and the predictions Z3a–Z3e are in `docs/C-168_P3_Z3_IN_PAS.md` (written
//! before this test). The harness (programs, addresses, the mini model, the #513 lists) is T314's.
//!
//! Honesty: everything here runs on the simulated board (`gpu_sim`); no QMD with the value 26 has reached a board
//! (the probe P3j, Z4 / Z5, is handed to the OS and has not come back).
use gpu_compute::train::{self, AdamW, Arch, Recipe};
use gpu_sim::cmdproc::{
    ATTN_BACK_TILE_TC16_NEEDS, ATTN_BACK_TILE_TC16_V4_NEEDS, ATTN_BACK_TILE_TC16_V4PF_NEEDS,
    ATTN_BACK_TILE0_TC_NEEDS, ATTN_FWD_TC_NEEDS, CommandProcessor, GNORM_NEEDS, LN_BACK_NEEDS,
    LN_BACK_RES_NEEDS, LN_FWD_NEEDS, MM_TC_GELU_NEEDS, MM_TC_NEEDS, MM_TC_PF_NEEDS, MM_TC_V4_NEEDS,
    MM_TC_V5_NEEDS, MM_TC_V6_NEEDS, MM_TC_V7_GELU_NEEDS, MM_TC_V7_GELUF_NEEDS, MM_TC_V7_NEEDS,
    MM_TC_V7_RES_NEEDS, MM_TC_V8_GELU_NEEDS, MM_TC_V8_GELUF_NEEDS, MM_TC_V8_NEEDS,
    MM_TC_V8_RES_NEEDS, MM_TC_V8N_GELU_NEEDS, MM_TC_V8N_GELUF_NEEDS, MM_TC_V8N_NEEDS,
    MM_TC_V8N_RES_NEEDS, MM_TC_V8R_NEEDS, MM_TC_V8R_RES_NEEDS, MM_TC_V9_NEEDS, MM_TC_V9N_NEEDS,
    MM_TRAIN_GELU_NEEDS, MM_TRAIN_NEEDS, Needs, XENT_NEEDS, attn_back_on_cpu,
    attn_back_tile_on_cpu, attn_back_tile_tc16_on_cpu, attn_back_tile_tc16_v4_on_cpu,
    attn_back_tile_tc16_v4pf_on_cpu, attn_back_tile0_on_cpu, attn_back_tile0_tc_on_cpu,
    attn_fwd_on_cpu, attn_fwd_tc_on_cpu, attn_fwd_tile_on_cpu, attn_p_on_cpu, attn_p_tile_on_cpu,
    colsum_on_cpu, colsum_part_on_cpu, emb_back_on_cpu, emb_fwd_on_cpu, gelu_tr_on_cpu,
    gnorm_on_cpu, ln_back_on_cpu, ln_back_res_on_cpu, ln_fwd_on_cpu, mm_tc_gelu_on_cpu,
    mm_tc_on_cpu, mm_tc_pf_on_cpu, mm_tc_v4_on_cpu, mm_tc_v5_on_cpu, mm_tc_v6_on_cpu,
    mm_tc_v7_gelu_on_cpu, mm_tc_v7_geluf_on_cpu, mm_tc_v7_on_cpu, mm_tc_v7_res_on_cpu,
    mm_tc_v8_gelu_on_cpu, mm_tc_v8_geluf_on_cpu, mm_tc_v8_on_cpu, mm_tc_v8_res_on_cpu,
    mm_tc_v8n_gelu_on_cpu, mm_tc_v8n_geluf_on_cpu, mm_tc_v8n_on_cpu, mm_tc_v8n_res_on_cpu,
    mm_tc_v8r_on_cpu, mm_tc_v8r_res_on_cpu, mm_tc_v9_nn_on_cpu, mm_tc_v9_nt_on_cpu,
    mm_tc_v9_tn_on_cpu, mm_tc_v9n_nn_on_cpu, mm_tc_v9n_nt_on_cpu, mm_tc_v9n_tn_on_cpu,
    mm_train_gelu_on_cpu, mm_train_on_cpu, opt_step_on_cpu, vadd_on_cpu, xent_on_cpu,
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
use nvidia_ga104::mm_tc_v9 as v9;
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::train_step::{
    self as ts, Attn0Programs, AttnTcFast, AttnTcProgram, GeluFast, GeluFwdFast, LOSS_SCALE_513,
    MixedLaunch, PROGRAMS_ALL_FUSED2, Plan, Prog, ResFast, TcPick, TcPrograms, V8Programs,
    V9Programs,
};
use nvidia_ga104::transfer;
use nvidia_rm570::regs::clc7c0 as c;

/// The mini model of T297 / T304 (d = 16: `attn_fwd_tc` does not take it).
const MINI: Arch = Arch {
    vocab: 16_384,
    ctx: 64,
    n_emb: 128,
    heads: 2,
    layers: 2,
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
const W_NN: u64 = PROGS + 0x1_0000 * 62;
const W_NT: u64 = PROGS + 0x1_0000 * 63;
const W_TN: u64 = PROGS + 0x1_0000 * 64;
const W_N_NN: u64 = PROGS + 0x1_0000 * 65;
const W_N_NT: u64 = PROGS + 0x1_0000 * 66;
const W_N_TN: u64 = PROGS + 0x1_0000 * 67;
const _: () = assert!(W_N_TN + 0x1_0000 <= HEAP);
/// All six v9 programs loaded.
const ALL9: V9Programs = V9Programs {
    nn: W_NN,
    nt: W_NT,
    tn: W_TN,
    n_nn: W_N_NN,
    n_nt: W_N_NT,
    n_tn: W_N_TN,
};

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
    for (p, va) in v9::PROGRAMS.iter().zip(ALL9.all()) {
        let (f, n): (gpu_sim::cmdproc::ProgramFn, _) = match (p.narrow, p.trans) {
            (false, 0) => (mm_tc_v9_nn_on_cpu, MM_TC_V9_NEEDS),
            (false, nvidia_ga104::mm_tc::TB) => (mm_tc_v9_nt_on_cpu, MM_TC_V9_NEEDS),
            (false, _) => (mm_tc_v9_tn_on_cpu, MM_TC_V9_NEEDS),
            (true, 0) => (mm_tc_v9n_nn_on_cpu, MM_TC_V9N_NEEDS),
            (true, nvidia_ga104::mm_tc::TB) => (mm_tc_v9n_nt_on_cpu, MM_TC_V9N_NEEDS),
            (true, _) => (mm_tc_v9n_tn_on_cpu, MM_TC_V9N_NEEDS),
        };
        cp.register_program_with_needs(p.code, f, n);
        cp.mem.write(va, p.code);
    }
    let csp = Prog::ColsumPart.code();
    cp.register_program(csp, colsum_part_on_cpu);
    cp.mem.write(CSP, csp);
    cp
}

fn scale() -> f32 {
    ts::loss_scale_for(MINI.vocab, B * T)
}

/// The P5c plan shape on the mini model (`new_tiles3` + `with_colsum_split` + `with_fused_back` + `with_fused_gelu` +
/// `with_fused_gelu_fwd`), + `with_fused_res_fwd` when `res`.
fn plan_mini(inputs: &[u32], res: bool) -> Plan {
    let p = Plan::new_tiles3(MINI, B, T, inputs, HEAP)
        .unwrap()
        .with_colsum_split()
        .with_fused_back()
        .with_fused_gelu()
        .with_fused_gelu_fwd();
    if res { p.with_fused_res_fwd() } else { p }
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

/// The #513 list of step 1 as the OS would send it after P5c (`new_tiles3` + `with_mm_tile` + `with_colsum_split` +
/// `with_fused_back` + `with_fused_gelu` + `with_fused_gelu_fwd`, the attention on the tensor cores), +
/// `with_fused_res_fwd` when `res`.
fn list_513(bsz: usize, res: bool) -> (Plan, Vec<MixedLaunch>) {
    let m = train::M513;
    let inputs: Vec<u32> = (0..bsz as u32 * 512).map(|i| (i * 7919) % 16_384).collect();
    let base = VA + (1 << 30);
    let plan = Plan::new_tiles3(m, bsz, 512, &inputs, base)
        .unwrap()
        .with_mm_tile()
        .with_colsum_split()
        .with_fused_back()
        .with_fused_gelu()
        .with_fused_gelu_fwd();
    let plan = if res { plan.with_fused_res_fwd() } else { plan };
    let opt = AdamW::new(&[], 1e-3, 0.9, 0.999, 1e-8, 0.1);
    let l = plan
        .step_mixed(Recipe::AdamW513, &opt, 1, LOSS_SCALE_513)
        .unwrap();
    let l = ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(l).unwrap()).unwrap()).unwrap();
    (plan, l)
}

type Packed = (Vec<u8>, Vec<u64>, Vec<Option<TcPick>>);

/// `pack_mixed_fast_attn14` with T314's programs (the P5b GELU' variants, the P5c `geluf`, all four `_res`, the os-503
/// guard, the attention on the tensor cores) + `v9`, at 64 KiB.
fn pack14(
    list: &[MixedLaunch],
    p8: Option<V8Programs>,
    v8r_va: u64,
    w: Option<V9Programs>,
) -> Result<Packed, String> {
    ts::pack_mixed_fast_attn14(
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
        Some(RF),
        w,
        AT,
        FV4,
        A0,
        Some(64 * KIB),
        ZONE,
    )
    .map_err(|e| format!("{e:?}"))
}

fn count(picks: &[Option<TcPick>], p: TcPick) -> usize {
    picks.iter().filter(|x| **x == Some(p)).count()
}

/// Reads one field of a 256-byte QMD.
fn qmd_field(qmd: &[u8], fl: nvidia_rm570::QmdField) -> u64 {
    let mut v = 0u64;
    for i in fl.lo..=fl.hi {
        if qmd[(i / 8) as usize] >> (i % 8) & 1 == 1 {
            v |= 1 << (i - fl.lo);
        }
    }
    v
}

/// Rates that make the waves give v8 every aligned product (to exercise v8 / v8_geluf on the mini model).
const P8_V8: V8Programs = V8Programs {
    rates: t8::Rates {
        v8_pct: 400,
        v8n_pct: 118,
    },
    sms: 1,
    ..P8
};

/// The six v9 picks.
const V9_PICKS: [TcPick; 6] = [
    TcPick::V9Nn,
    TcPick::V9Nt,
    TcPick::V9Tn,
    TcPick::V9nNn,
    TcPick::V9nNt,
    TcPick::V9nTn,
];

fn n9(p: &[Option<TcPick>]) -> usize {
    V9_PICKS.iter().map(|x| count(p, *x)).sum()
}

struct Out {
    losses: Vec<Vec<f32>>,
    grad1: Vec<f32>,
    weights: Vec<f32>,
    picks: Vec<Option<TcPick>>,
    launches: usize,
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn same(a: &Out, b: &Out, what: &str) {
    for (s, (x, y)) in a.losses.iter().zip(&b.losses).enumerate() {
        assert_eq!(bits(x), bits(y), "{what}: pierderile pasului {}", s + 1);
    }
    assert_eq!(
        bits(&a.grad1),
        bits(&b.grad1),
        "{what}: gradientul pasului 1"
    );
    assert_eq!(bits(&a.weights), bits(&b.weights), "{what}: greutatile");
}

/// Rates that make the waves give v8n every aligned product.
const P8_V8N: V8Programs = V8Programs {
    rates: t8::Rates {
        v8_pct: 100,
        v8n_pct: 400,
    },
    ..P8_V8
};

const K64: u32 = 64 * KIB;
const K100: u32 = nvidia_ga104::qmd::SM_CONFIG_STEP_100K;

/// `pack_mixed_fast_attn14_ga10x` with [`pack14`]'s programs at `step`.
fn pack14_ga10x(
    list: &[MixedLaunch],
    p8: Option<V8Programs>,
    v8r_va: u64,
    w: Option<V9Programs>,
    step: Option<u32>,
) -> Result<Packed, String> {
    ts::pack_mixed_fast_attn14_ga10x(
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
        Some(RF),
        w,
        AT,
        FV4,
        A0,
        step,
        ZONE,
    )
    .map_err(|e| format!("{e:?}"))
}

/// The three step fields (MIN, TARGET, MAX) of the QMD at `at` in `zone`.
fn step_fields(zone: &[u8], at: usize) -> [u64; 3] {
    use nvidia_rm570::regs::qmd_v03_00 as q;
    let qmd = &zone[at..at + 0x100];
    [
        qmd_field(qmd, q::NVC6C0_QMDV03_00_MIN_SM_CONFIG_SHARED_MEM_SIZE),
        qmd_field(qmd, q::NVC6C0_QMDV03_00_TARGET_SM_CONFIG_SHARED_MEM_SIZE),
        qmd_field(qmd, q::NVC6C0_QMDV03_00_MAX_SM_CONFIG_SHARED_MEM_SIZE),
    ]
}

/// `zone` with the three step fields of every QMD set back to the 64 KiB step (17): what Z3a says it must be.
fn back_to_64k(zone: &[u8], qmds: &[u64]) -> Vec<u8> {
    use nvidia_rm570::regs::qmd_v03_00 as q;
    let mut z = zone.to_vec();
    for &va in qmds {
        let at = (va - ZONE) as usize;
        let mut w = [0u32; nvidia_rm570::QMD_SIZE / 4];
        for (i, c) in z[at..at + 0x100].as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_le_bytes(*c);
        }
        for f in [
            q::NVC6C0_QMDV03_00_MIN_SM_CONFIG_SHARED_MEM_SIZE,
            q::NVC6C0_QMDV03_00_TARGET_SM_CONFIG_SHARED_MEM_SIZE,
            q::NVC6C0_QMDV03_00_MAX_SM_CONFIG_SHARED_MEM_SIZE,
        ] {
            f.set(&mut w, 17).unwrap();
        }
        for (i, x) in w.iter().enumerate() {
            z[at + 4 * i..at + 4 * i + 4].copy_from_slice(&x.to_le_bytes());
        }
    }
    z
}

/// T316 Z3a + Z3b, CALCUL: #513 lot 2 and lot 6 (the P5d list, v8r), without and with the six v9 programs: the zone at
/// 100 KiB = the zone at 64 KiB except exactly the three step fields of every QMD (26 / 26 / 26 instead of 17 / 17 /
/// 17); same QMD addresses, same picks, same cbufs. Every plain launch's and every v9 launch's QMD = the one built
/// directly with `to_bytes_with_sm_config_ga10x(…, 100 KiB)`.
#[test]
fn t316_z3a_z3b_513_lists() {
    use nvidia_ga104::qmd::{ComputeQmd, MAX_SHARED_BYTES, SharedMemory};
    let mut lines = Vec::new();
    for bsz in [2usize, 6] {
        let (_, l) = list_513(bsz, true);
        for (w, wname) in [(None, "fara v9"), (Some(ALL9), "cu v9")] {
            let (za, qa, ka) = pack14(&l, Some(P8), V8R, w).unwrap();
            assert_eq!(
                pack14_ga10x(&l, Some(P8), V8R, w, Some(K64)).unwrap(),
                (za.clone(), qa.clone(), ka.clone()),
                "64 KiB prin _ga10x = attn14 octet cu octet"
            );
            let (zb, qb, kb) = pack14_ga10x(&l, Some(P8), V8R, w, Some(K100)).unwrap();
            assert_eq!(
                (zb.len(), &qb, &kb),
                (za.len(), &qa, &ka),
                "Z3a lot {bsz} {wname}"
            );
            let mut changed_bytes = 0;
            for (x, y) in za.iter().zip(&zb) {
                changed_bytes += usize::from(x != y);
            }
            assert!(changed_bytes > 0);
            assert_eq!(
                back_to_64k(&zb, &qb),
                za,
                "Z3a lot {bsz} {wname}: doar cele 3 campuri"
            );
            let (mut direct, mut v9n) = (0, 0);
            for (i, lc) in l.iter().enumerate() {
                let at = (qb[i] - ZONE) as usize;
                assert_eq!(step_fields(&za, at), [17, 17, 17], "lansarea {i} la 64 KiB");
                assert_eq!(
                    step_fields(&zb, at),
                    [26, 26, 26],
                    "lansarea {i} la 100 KiB"
                );
                let want = match (lc, kb[i]) {
                    (MixedLaunch::Std(x), None) => {
                        let s = x.prog.shared().unwrap_or(SharedMemory {
                            bytes: 0,
                            max_bytes: MAX_SHARED_BYTES,
                            barriers: 0,
                        });
                        ComputeQmd {
                            program_va: prog_va(x.prog),
                            registers: x.prog.registers(),
                            cbuf0_va: ZONE + at as u64 - 0x100,
                            cbuf0_size: 0x100,
                            grid: x.grid,
                            block: x.prog.block(),
                            release: None,
                        }
                        .to_bytes_with_sm_config_ga10x(&s, K100)
                        .unwrap()
                    }
                    (MixedLaunch::Tc { args, .. }, Some(p)) if ts::v9_program(p).is_some() => {
                        let pr = ts::v9_program(p).unwrap();
                        v9n += 1;
                        ComputeQmd {
                            program_va: ALL9.va(p),
                            registers: pr.registers,
                            cbuf0_va: ZONE + at as u64 - v9::CBUF_BYTES as u64,
                            cbuf0_size: v9::CBUF_BYTES as u32,
                            grid: pr.grid(args),
                            block: pr.block(),
                            release: None,
                        }
                        .to_bytes_with_sm_config_ga10x(&pr.shared(), K100)
                        .unwrap()
                    }
                    _ => continue,
                };
                assert_eq!(
                    &zb[at..at + 0x100],
                    &want[..],
                    "Z3b lansarea {i}: {}",
                    lc.tag()
                );
                direct += 1;
            }
            assert!(direct > 0);
            if w.is_some() {
                assert_eq!(v9n, n9(&kb), "Z3b: toate lansarile v9 verificate");
                assert!(v9n > 0);
            }
            lines.push(format!(
                "lot {bsz} {wname}: {} lansari, {changed_bytes} octeti diferiti (doar MIN/TARGET/MAX), {direct} QMD-uri = constructia directa ({v9n} v9)",
                l.len()
            ));
        }
    }
    println!(
        "kt c316 Z3a/Z3b CALCUL: #513 (lista P5d + v8r) la 100 KiB = la 64 KiB in afara celor 3 campuri ale treptei (26 in loc de 17) pe fiecare QMD; aceleasi adrese, alegeri, cbuf-uri; {}",
        lines.join("; ")
    );
}

struct Run {
    out: Out,
    sm: Vec<[u32; 3]>,
}

/// T314's `run` with the whole list packed by `pack_mixed_fast_attn14_ga10x` at `step`; also returns the step fields the
/// simulated board saw.
fn run_at(p8: V8Programs, v8r_va: u64, w: Option<V9Programs>, step: u32) -> Run {
    let (inputs, targets) = batch();
    let params = initial();
    let plan = plan_mini(&inputs, true);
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
        picks: Vec::new(),
        launches: 0,
    };
    for step_no in 1..=STEPS {
        let list = plan
            .step_mixed(Recipe::AdamW513, &opt, step_no, scale())
            .unwrap();
        let list =
            ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(list).unwrap()).unwrap())
                .unwrap();
        let (zone, qmds, picks) = pack14_ga10x(&list, Some(p8), v8r_va, w, Some(step)).unwrap();
        out.picks = picks;
        out.launches = list.len();
        submit(&mut cp, &mut first, &zone, &qmds).unwrap();
        out.losses
            .push(cp.mem.read_f32s(plan.loss_rows, B * T).unwrap());
        if step_no == 1 {
            out.grad1 = cp.mem.read_f32s(plan.g, plan.n_params).unwrap();
        }
    }
    out.weights = cp.mem.read_f32s(plan.w, plan.n_params).unwrap();
    Run {
        out,
        sm: cp.sm_configs.clone(),
    }
}

/// T316 Z3c, SIMULARE: the mini model, 5 fast mixed steps of the P5d plan: at 100 KiB the same bits as at 64 KiB
/// (losses, the gradient of step 1, the weights) without and with v9, with the os-500 rates and the rates steered to
/// v8n; the simulated board saw [26, 26, 26] on every launch at 100 KiB and [17, 17, 17] at 64 KiB.
#[test]
fn t316_z3c_mini_same_bits_at_100k() {
    let mut lines = Vec::new();
    for (p8, v8r, name) in [(P8, 0, "os-500"), (P8_V8N, V8R, "v8n + v8r")] {
        for (w, wname) in [(None, "fara v9"), (Some(ALL9), "cu v9")] {
            let a = run_at(p8, v8r, w, K64);
            let b = run_at(p8, v8r, w, K100);
            same(&a.out, &b.out, &format!("{name} {wname}"));
            assert_eq!(a.out.picks, b.out.picks);
            assert_eq!(a.sm.len(), b.sm.len());
            assert_eq!(
                a.sm.len(),
                STEPS as usize * a.out.launches,
                "fiecare lansare are treapta"
            );
            assert!(a.sm.iter().all(|s| *s == [17, 17, 17]));
            assert!(b.sm.iter().all(|s| *s == [26, 26, 26]));
            assert!(b.out.weights.iter().all(|x| x.is_finite()));
            if w.is_some() {
                assert!(n9(&b.out.picks) > 0);
            }
            lines.push(format!(
                "{name} {wname}: {} lansari / pas, v9 {}",
                b.out.launches,
                n9(&b.out.picks)
            ));
        }
    }
    println!(
        "kt c316 Z3c SIMULARE: modelul mic, 5 pasi rapizi P5d, toata lista la 100 KiB = aceiasi biti ca la 64 KiB (pierderile, gradientul pasului 1, greutatile); simulatorul a vazut 26/26/26 pe fiecare lansare; {}",
        lines.join("; ")
    );
}

/// T316 Z3d, CALCUL: through RAM — at 64 KiB `…via_ram_attn14_ga10x` = `…via_ram_attn14` byte for byte; at 100 KiB
/// the same zone except the three step fields of every QMD (the copies in / out included: 26 there too).
#[test]
fn t316_z3d_via_ram() {
    use nvidia_ga104::batch_ram as br;
    let (inputs, targets) = batch();
    let opt = AdamW::new(&initial(), LR, 0.9, 0.999, 1e-8, 0.1);
    let plan = plan_mini(&inputs, true).resident().unwrap();
    let v = br::via_ram(&plan, &inputs, &targets, VA + 0x80_0000).unwrap();
    let l = plan.step_mixed(Recipe::AdamW513, &opt, 1, scale()).unwrap();
    let l = ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(l).unwrap()).unwrap()).unwrap();
    let via = |ga10x: bool, step: u32| {
        let f = if ga10x {
            br::pack_mixed_fast_via_ram_attn14_ga10x
        } else {
            br::pack_mixed_fast_via_ram_attn14
        };
        f(
            &l,
            prog_va,
            &FAST,
            V5,
            V6,
            V7,
            Some(P8_V8N),
            t8::LONG_K_OS503,
            AFT,
            Some(GF),
            V8R,
            Some(GFF),
            Some(RF),
            Some(ALL9),
            AT,
            FV4,
            A0,
            Some(step),
            TC,
            ZONE,
            &v,
        )
    };
    let a = via(false, K64).unwrap();
    assert_eq!(via(true, K64).unwrap(), a);
    let (zb, qb, kb) = via(true, K100).unwrap();
    assert_eq!((&qb, &kb), (&a.1, &a.2));
    assert_eq!(back_to_64k(&zb, &qb), a.0);
    for &va in &qb {
        assert_eq!(step_fields(&zb, (va - ZONE) as usize), [26, 26, 26]);
    }
    let copies = v.copies_in.len() + v.copies_out.len();
    assert!(copies > 0);
    assert!(
        via(false, K100).is_err(),
        "via_ram_attn14 vechi refuza 100 KiB"
    );
    println!(
        "kt c316 Z3d CALCUL: prin RAM, {} QMD-uri ({copies} copii), la 100 KiB = la 64 KiB in afara celor 3 campuri; v9 {}",
        qb.len(),
        n9(&kb)
    );
}

/// T316 Z3e, CALCUL: refusals — a zone without a step, a mixed one or one already at 100 KiB is not lifted (and left untouched); a QMD address
/// outside the zone is refused; 80 KiB is refused; the old `pack_mixed_fast_attn14` still refuses 100 KiB; 32 KiB (below v8 / v9's
/// shared memory) is refused by `_ga10x` as by `attn14`; the plain list (`pack_with_sm_step_ga10x`) behaves the same way.
#[test]
fn t316_z3e_refusals_and_plain_list() {
    let (_, l) = list_513(2, true);
    {
        let (z, q, _) = pack14_ga10x(&l, Some(P8), V8R, Some(ALL9), None).unwrap();
        let mut y = z.clone();
        let e = ts::lift_zone_to_sm_step_100k(&mut y, &q, ZONE).unwrap_err();
        assert!(format!("{e:?}").contains("treapta de 64 KiB"), "{e:?}");
        assert_eq!(y, z, "zona neatinsa");
    }
    // 32 KiB is below the shared memory of v8 / v9: refused by `_ga10x` exactly as by `attn14`.
    assert_eq!(
        pack14_ga10x(&l, Some(P8), V8R, Some(ALL9), Some(32 * KIB)).unwrap_err(),
        ts::pack_mixed_fast_attn14(
            &l,
            prog_va,
            &FAST,
            V5,
            V6,
            V7,
            Some(P8),
            t8::LONG_K_OS503,
            AFT,
            Some(GF),
            V8R,
            Some(GFF),
            Some(RF),
            Some(ALL9),
            AT,
            FV4,
            A0,
            Some(32 * KIB),
            ZONE,
        )
        .map_err(|e| format!("{e:?}"))
        .unwrap_err()
    );
    let (z, q, _) = pack14(&l, Some(P8), V8R, Some(ALL9)).unwrap();
    // One QMD already at 100 KiB, the others at 64 KiB: refused as a whole, nothing written.
    {
        let mut lifted = z.clone();
        ts::lift_zone_to_sm_step_100k(&mut lifted, &q, ZONE).unwrap();
        let mut mixed = z.clone();
        let at = (q[q.len() / 2] - ZONE) as usize;
        mixed[at..at + 0x100].copy_from_slice(&lifted[at..at + 0x100]);
        let keep = mixed.clone();
        assert!(ts::lift_zone_to_sm_step_100k(&mut mixed, &q, ZONE).is_err());
        assert_eq!(mixed, keep, "zona amestecata neatinsa");
    }
    let mut y = z.clone();
    let mut q2 = q.clone();
    q2.push(ZONE + z.len() as u64 - 0x80);
    let e = ts::lift_zone_to_sm_step_100k(&mut y, &q2, ZONE).unwrap_err();
    assert!(format!("{e:?}").contains("in afara zonei"), "{e:?}");
    assert_eq!(y, z, "zona neatinsa");
    // Half-lifted is not possible: a zone already at 100 KiB is refused as a whole.
    ts::lift_zone_to_sm_step_100k(&mut y, &q, ZONE).unwrap();
    let lifted = y.clone();
    assert!(ts::lift_zone_to_sm_step_100k(&mut y, &q, ZONE).is_err());
    assert_eq!(y, lifted);
    let e = pack14_ga10x(&l, Some(P8), V8R, Some(ALL9), Some(80 * KIB)).unwrap_err();
    assert!(e.contains("8/16/32/64"), "{e}");
    let e = ts::pack_mixed_fast_attn14(
        &l,
        prog_va,
        &FAST,
        V5,
        V6,
        V7,
        Some(P8),
        t8::LONG_K_OS503,
        AFT,
        Some(GF),
        V8R,
        Some(GFF),
        Some(RF),
        Some(ALL9),
        AT,
        FV4,
        A0,
        Some(K100),
        ZONE,
    )
    .unwrap_err();
    assert!(format!("{e:?}").contains("8/16/32/64"), "{e:?}");
    // The plain list: every `Std` launch of the #513 list.
    let plain: Vec<ts::Launch> = l
        .iter()
        .filter_map(|x| match x {
            MixedLaunch::Std(s) => Some(s.clone()),
            _ => None,
        })
        .collect();
    assert!(!plain.is_empty());
    for s in [8 * KIB, 16 * KIB, 32 * KIB, K64] {
        if let Ok(old) = ts::pack_with_sm_step(&plain, prog_va, ZONE, s) {
            assert_eq!(
                ts::pack_with_sm_step_ga10x(&plain, prog_va, ZONE, s).unwrap(),
                old
            );
        }
    }
    let (pa, qa) = ts::pack_with_sm_step(&plain, prog_va, ZONE, K64).unwrap();
    let (pb, qb) = ts::pack_with_sm_step_ga10x(&plain, prog_va, ZONE, K100).unwrap();
    assert_eq!(qa, qb);
    assert_eq!(back_to_64k(&pb, &qb), pa);
    assert!(ts::pack_with_sm_step(&plain, prog_va, ZONE, K100).is_err());
    println!(
        "kt c316 Z3e CALCUL: zona fara treapta / amestecata / deja la 100 KiB refuzata si neatinsa; 32 KiB refuzat ca la attn14; QMD in afara zonei refuzat; 80 KiB refuzat; attn14 vechi refuza 100 KiB; lista simpla ({} lansari) la fel ca lista mixta",
        plain.len()
    );
}
