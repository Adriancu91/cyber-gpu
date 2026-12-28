//! C-168 p.3 step per launch (session 302) — T318, CALCUL + SIMULARE: only the `mm_tc_v9` launches at the 100 KiB step
//! (`lift_qmds_to_sm_step_100k`, `v9_lift_mask`, `pack_mixed_fast_attn14_tiered`, `pack_mixed_fast_via_ram_attn14_tiered`)
//! and the wide `mm_tc_v9_nt` where the wave rule wants it (`v9_wide_nt_wins`, `widen_v9_nt`). The plan and the
//! predictions W1–W8 are in `docs/C-168_P3_TREAPTA_PE_LANSARE.md` (written before this test). The harness is T316's.
//!
//! Honesty: everything here runs on the simulated board (`gpu_sim`) or is arithmetic; no step with neighbouring
//! launches at 17 and 26 has reached a board (W7 / W8 are for the OS).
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
    // C-183 G2 (T428): the patch programs' indices 31 / 32 are taken by this harness's own slots — put the three
    // patch programs above every other program.
    match p {
        Prog::EmbFwdK => return PATCH_SLOTS[0],
        Prog::XentK => return PATCH_SLOTS[1],
        Prog::EmbBackK => return PATCH_SLOTS[2],
        _ => {}
    }
    PROGS + 0x1_0000 * p.index() as u64
}

/// Where T428 loads `emb_fwd_k`, `xent_k`, `emb_back_k` (see [`prog_va`]; the highest slot used before was 162).
const PATCH_SLOTS: [u64; 3] = [
    PROGS + 0x1_0000 * 170,
    PROGS + 0x1_0000 * 171,
    PROGS + 0x1_0000 * 172,
];
const _: () = assert!(PATCH_SLOTS[2] + 0x1_0000 <= HEAP);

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
use ts::{V9Step, V9Tier};

const PER: V9Tier = V9Tier {
    step: V9Step::PerLaunch,
    wide_nt: false,
};
const WHOLE: V9Tier = V9Tier {
    step: V9Step::Whole,
    wide_nt: false,
};
const PER_WIDE: V9Tier = V9Tier {
    step: V9Step::PerLaunch,
    wide_nt: true,
};

/// `pack_mixed_fast_attn14_tiered` with [`pack14`]'s programs.
fn pack_tiered(
    list: &[MixedLaunch],
    p8: Option<V8Programs>,
    v8r_va: u64,
    w: Option<V9Programs>,
    tier: V9Tier,
) -> Result<Packed, String> {
    ts::pack_mixed_fast_attn14_tiered(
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
        tier,
        ZONE,
    )
    .map_err(|e| format!("{e:?}"))
}

fn is9(p: &Option<TcPick>) -> bool {
    p.is_some_and(|p| ts::v9_program(p).is_some())
}

fn switches(picks: &[Option<TcPick>]) -> usize {
    picks
        .windows(2)
        .filter(|w| is9(&w[0]) != is9(&w[1]))
        .count()
}

/// The QMD a v9 pick gets when built directly at `step` (`to_bytes_with_sm_config_ga10x`).
fn direct_v9(args: &nvidia_ga104::mm_tc::Args, p: TcPick, qmd_va: u64, step: u32) -> Vec<u8> {
    use nvidia_ga104::qmd::ComputeQmd;
    let pr = ts::v9_program(p).unwrap();
    ComputeQmd {
        program_va: ALL9.va(p),
        registers: pr.registers,
        cbuf0_va: qmd_va - v9::CBUF_BYTES as u64,
        cbuf0_size: v9::CBUF_BYTES as u32,
        grid: pr.grid(args),
        block: pr.block(),
        release: None,
    }
    .to_bytes_with_sm_config_ga10x(&pr.shared(), step)
    .unwrap()
    .to_vec()
}

/// T318 W1 + W2, CALCUL: #513 lot 2 and lot 6 (the P5d list, v8r, v9): `PerLaunch` = the 64 KiB zone with exactly
/// the v9 QMDs replaced by the ones of the whole zone at 100 KiB (26 / 26 / 26), every other QMD at 17; the v9 QMDs =
/// the direct construction at 100 KiB; the step changes 100 / 124 times between neighbours; without v9 nothing is
/// lifted; `Whole` = `_ga10x` at 100 KiB byte for byte.
#[test]
fn t318_w1_w2_513_per_launch() {
    let mut lines = Vec::new();
    for (bsz, want9, want_sw) in [(2usize, 50usize, 100usize), (6, 86, 124)] {
        let (_, l) = list_513(bsz, true);
        let (za, qa, ka) = pack14(&l, Some(P8), V8R, Some(ALL9)).unwrap();
        let (zb, qb, kb) = pack14_ga10x(&l, Some(P8), V8R, Some(ALL9), Some(K100)).unwrap();
        assert_eq!(
            pack_tiered(&l, Some(P8), V8R, Some(ALL9), WHOLE).unwrap(),
            (zb.clone(), qb.clone(), kb.clone()),
            "Whole = _ga10x la 100 KiB"
        );
        let (zp, qp, kp) = pack_tiered(&l, Some(P8), V8R, Some(ALL9), PER).unwrap();
        assert_eq!((&qp, &kp), (&qa, &ka), "aceleasi adrese si alegeri");
        let mask = ts::v9_lift_mask(&kp);
        let mut want = za.clone();
        let mut n_lift = 0;
        for (i, lc) in l.iter().enumerate() {
            let at = (qp[i] - ZONE) as usize;
            if mask[i] {
                n_lift += 1;
                want[at..at + 0x100].copy_from_slice(&zb[at..at + 0x100]);
                assert_eq!(step_fields(&zp, at), [26, 26, 26], "lot {bsz} lansarea {i}");
                let MixedLaunch::Tc { args, .. } = lc else {
                    panic!("v9 pe o lansare care nu e Tc")
                };
                assert_eq!(
                    &zp[at..at + 0x100],
                    &direct_v9(args, kp[i].unwrap(), qp[i], K100)[..],
                    "W1 lot {bsz} lansarea {i}: constructia directa"
                );
            } else {
                assert_eq!(step_fields(&zp, at), [17, 17, 17], "lot {bsz} lansarea {i}");
            }
        }
        assert_eq!(zp, want, "W1 lot {bsz}: doar QMD-urile v9 ridicate");
        assert_eq!((n_lift, n9(&kp)), (want9, want9), "W1 lot {bsz}");
        let sw = switches(&kp);
        assert_eq!(sw, want_sw, "W2 lot {bsz}");
        let (z0, q0, k0) = pack14(&l, Some(P8), V8R, None).unwrap();
        assert_eq!(
            pack_tiered(&l, Some(P8), V8R, None, PER).unwrap(),
            (z0, q0, k0.clone()),
            "fara v9: nimic ridicat"
        );
        assert_eq!(switches(&k0), 0);
        lines.push(format!(
            "lot {bsz}: {} lansari, {n_lift} ridicate la 26 (v9), {} la 17, {sw} schimbari de treapta",
            l.len(),
            l.len() - n_lift
        ));
    }
    println!(
        "kt c318 W1/W2 CALCUL: #513 (P5d + v8r + v9) cu treapta pe lansare = zona la 64 KiB cu exact QMD-urile v9 luate din zona la 100 KiB; fara v9 = zona la 64 KiB; {}",
        lines.join("; ")
    );
}

/// The args of a plain `_nt` product (TB, + BIAS when `bias`).
fn nt_args(m: u32, n: u32, k: u32, bias: bool) -> nvidia_ga104::mm_tc::Args {
    use nvidia_ga104::mm_tc as tc;
    tc::Args {
        a: 0x10_0000,
        b: 0x20_0000,
        c: 0x30_0000,
        bias: if bias { 0x40_0000 } else { 0 },
        m,
        n,
        k,
        flags: tc::TB | if bias { tc::BIAS } else { 0 },
    }
}

/// T318 W4, CALCUL: the wave rule — on the #513 step only the head (… × 16 384 × 768) goes wide (lot 2 and lot 6), qkv
/// stays narrow; the probe form qkv-513 (6 144 × 2 304 × 768) goes wide; the widened QMD = the direct construction for
/// `V9Nt` at 100 KiB; `v9.nt = 0` → nothing widened.
#[test]
fn t318_w4_wide_rule() {
    assert!(
        ts::v9_wide_nt_wins(&nt_args(6144, 2304, 768, true), 48),
        "qkv-513 (proba)"
    );
    assert!(
        !ts::v9_wide_nt_wins(&nt_args(3072, 2304, 768, true), 48),
        "qkv lot 6"
    );
    assert!(
        !ts::v9_wide_nt_wins(&nt_args(1024, 2304, 768, true), 48),
        "qkv lot 2"
    );
    assert!(
        ts::v9_wide_nt_wins(&nt_args(3072, 16384, 768, false), 48),
        "capul lot 6"
    );
    assert!(
        !ts::v9_wide_nt_wins(&nt_args(6144, 2304, 768, true), 0),
        "fara SM-uri"
    );
    assert!(
        !ts::v9_wide_nt_wins(&nt_args(6144, 2304 + 64, 768, true), 48),
        "n nu e multiplu de 128"
    );
    let mut lines = Vec::new();
    for bsz in [2usize, 6] {
        let (_, l) = list_513(bsz, true);
        let (_, _, kp) = pack_tiered(&l, Some(P8), V8R, Some(ALL9), PER).unwrap();
        let (zw, qw, kw) = pack_tiered(&l, Some(P8), V8R, Some(ALL9), PER_WIDE).unwrap();
        let mut wide = Vec::new();
        for (i, (a, b)) in kp.iter().zip(&kw).enumerate() {
            if a != b {
                assert_eq!(
                    (*a, *b),
                    (Some(TcPick::V9nNt), Some(TcPick::V9Nt)),
                    "lansarea {i}"
                );
                let MixedLaunch::Tc { args, .. } = &l[i] else {
                    panic!()
                };
                let at = (qw[i] - ZONE) as usize;
                assert_eq!(
                    &zw[at..at + 0x100],
                    &direct_v9(args, TcPick::V9Nt, qw[i], K100)[..],
                    "W4 lot {bsz}: QMD-ul latit = constructia directa"
                );
                wide.push(format!("{}x{}x{}", args.m, args.n, args.k));
            }
        }
        assert_eq!(wide.len(), 1, "W4 lot {bsz}: {wide:?}");
        assert!(wide[0].ends_with("x16384x768"), "W4 lot {bsz}: {wide:?}");
        assert_eq!(ts::v9_lift_mask(&kw), ts::v9_lift_mask(&kp));
        let no_nt = V9Programs { nt: 0, ..ALL9 };
        let (_, _, k0) = pack_tiered(&l, Some(P8), V8R, Some(no_nt), PER_WIDE).unwrap();
        assert_eq!(count(&k0, TcPick::V9Nt), 0);
        lines.push(format!("lot {bsz}: lat doar {}", wide[0]));
    }
    println!(
        "kt c318 W4 CALCUL: regula valurilor (1 239 / 1 000, 48 SM-uri, 2 / 3 blocuri pe SM la 100 KiB): qkv-513 (6 144) lat, qkv in pas (1 024 / 3 072) ingust; {}",
        lines.join("; ")
    );
}

#[derive(Clone, Copy)]
enum Mode {
    At64,
    Ga10x100,
    Tier(V9Tier),
    Wide(ts::V9TierWide),
    Filled(ts::V9TierWide),
    NtFilled(ts::V9TierWide),
}

/// T316's `run_at` with the packer chosen by `mode`.
fn run_mode(p8: V8Programs, v8r_va: u64, w: Option<V9Programs>, mode: Mode) -> (Run, Vec<bool>) {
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
    let mut masks = Vec::new();
    for step_no in 1..=STEPS {
        let list = plan
            .step_mixed(Recipe::AdamW513, &opt, step_no, scale())
            .unwrap();
        let list =
            ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(list).unwrap()).unwrap())
                .unwrap();
        let (zone, qmds, picks) = match mode {
            Mode::At64 => pack14_ga10x(&list, Some(p8), v8r_va, w, Some(K64)),
            Mode::Ga10x100 => pack14_ga10x(&list, Some(p8), v8r_va, w, Some(K100)),
            Mode::Tier(t) => pack_tiered(&list, Some(p8), v8r_va, w, t),
            Mode::Wide(t) => pack_tiered_wide(&list, Some(p8), v8r_va, w, t),
            Mode::Filled(t) => pack_tiered_filled(&list, Some(p8), v8r_va, w, t),
            Mode::NtFilled(t) => pack_tiered_nt_filled(&list, Some(p8), v8r_va, w, t),
        }
        .unwrap();
        let lifted = match mode {
            Mode::At64 => vec![false; picks.len()],
            Mode::Ga10x100
            | Mode::Tier(V9Tier {
                step: V9Step::Whole,
                ..
            }) => {
                vec![true; picks.len()]
            }
            Mode::Wide(ts::V9TierWide {
                step: V9Step::Whole,
                ..
            })
            | Mode::Filled(ts::V9TierWide {
                step: V9Step::Whole,
                ..
            })
            | Mode::NtFilled(ts::V9TierWide {
                step: V9Step::Whole,
                ..
            }) => vec![true; picks.len()],
            Mode::Tier(_) | Mode::Wide(_) | Mode::Filled(_) | Mode::NtFilled(_) => {
                ts::v9_lift_mask(&picks)
            }
        };
        masks.extend(lifted);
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
    (
        Run {
            out,
            sm: cp.sm_configs.clone(),
        },
        masks,
    )
}

struct Run {
    out: Out,
    sm: Vec<[u32; 3]>,
}

/// T318 W3 + W5, SIMULARE: the mini model, 5 fast mixed steps of the P5d plan: `PerLaunch` (and `PerLaunch` + wide) =
/// the same bits as at 64 KiB and as the whole step at 100 KiB; the simulated board saw [26, 26, 26] exactly on the v9
/// launches and [17, 17, 17] on the others. The wide case runs with the rates steered to v8n on one SM (the rule then
/// wants the head wide).
#[test]
fn t318_w3_w5_mini_same_bits() {
    let mut lines = Vec::new();
    for (p8, v8r, name) in [(P8, 0, "os-500"), (P8_V8N, V8R, "v8n + v8r, 1 SM")] {
        let a = run_mode(p8, v8r, Some(ALL9), Mode::At64).0;
        let b = run_mode(p8, v8r, Some(ALL9), Mode::Ga10x100).0;
        same(&a.out, &b.out, name);
        let mut tiers = vec![(PER, "pe lansare")];
        if p8.sms == 1 {
            tiers.push((PER_WIDE, "pe lansare + lat"));
        }
        for (t, tname) in tiers {
            let (c, mask) = run_mode(p8, v8r, Some(ALL9), Mode::Tier(t));
            same(&a.out, &c.out, &format!("{name} {tname}"));
            assert_eq!(c.sm.len(), mask.len(), "fiecare lansare are treapta");
            let mut n26 = 0;
            for (s, m) in c.sm.iter().zip(&mask) {
                assert_eq!(*s, if *m { [26, 26, 26] } else { [17, 17, 17] });
                n26 += usize::from(*m);
            }
            assert!(
                n26 > 0 && n26 < mask.len(),
                "{name} {tname}: treapta amestecata"
            );
            let nw = count(&c.out.picks, TcPick::V9Nt);
            if t.wide_nt {
                assert!(nw > 0, "W5: regula a ales lat pe modelul mic");
            } else {
                assert_eq!(c.out.picks, a.out.picks);
            }
            lines.push(format!(
                "{name} {tname}: {} lansari / pas, {} la 26, {nw} V9Nt",
                c.out.launches,
                n26 / STEPS as usize
            ));
        }
    }
    println!(
        "kt c318 W3/W5 SIMULARE: modelul mic, 5 pasi rapizi P5d: treapta pe lansare (si + lat) = aceiasi biti ca la 64 KiB si ca tot pasul la 100 KiB; simulatorul a vazut 26 exact pe lansarile v9; {}",
        lines.join("; ")
    );
}

/// T318 W6, CALCUL: refusals and the RAM path.
#[test]
fn t318_w6_refusals_and_via_ram() {
    use nvidia_ga104::batch_ram as br;
    let (_, l) = list_513(2, true);
    let (z, q, k) = pack14(&l, Some(P8), V8R, Some(ALL9)).unwrap();
    let mask = ts::v9_lift_mask(&k);
    // A mask of another length.
    let mut y = z.clone();
    let e = ts::lift_qmds_to_sm_step_100k(&mut y, &q, ZONE, &mask[1..]).unwrap_err();
    assert!(format!("{e:?}").contains("alta lungime"), "{e:?}");
    assert_eq!(y, z);
    // A chosen QMD already at 26: refused, nothing written.
    let i9 = mask.iter().position(|m| *m).unwrap();
    let mut one = vec![false; q.len()];
    one[i9] = true;
    ts::lift_qmds_to_sm_step_100k(&mut y, &q, ZONE, &one).unwrap();
    let keep = y.clone();
    assert!(ts::lift_qmds_to_sm_step_100k(&mut y, &q, ZONE, &mask).is_err());
    assert_eq!(y, keep, "zona neatinsa dupa refuz");
    // Widening a zone already at 100 KiB is refused.
    let (mut zb, qb, mut kb) = pack14_ga10x(&l, Some(P8), V8R, Some(ALL9), Some(K100)).unwrap();
    let iw = (0..l.len())
        .find(|i| {
            kb[*i] == Some(TcPick::V9nNt)
                && matches!(&l[*i], MixedLaunch::Tc { args, .. } if ts::v9_wide_nt_wins(args, 48))
        })
        .unwrap();
    let keep = zb.clone();
    let e = ts::widen_v9_nt(&mut zb, ZONE, &l, &qb, &mut kb, &ALL9, 48).unwrap_err();
    assert!(format!("{e:?}").contains("64 KiB"), "{e:?}");
    assert_eq!(zb, keep);
    assert_eq!(kb[iw], Some(TcPick::V9nNt));
    // v9.nt = 0: nothing widened.
    let (mut z2, q2, mut k2) = pack14(&l, Some(P8), V8R, Some(ALL9)).unwrap();
    let keep = z2.clone();
    let no_nt = V9Programs { nt: 0, ..ALL9 };
    assert_eq!(
        ts::widen_v9_nt(&mut z2, ZONE, &l, &q2, &mut k2, &no_nt, 48).unwrap(),
        0
    );
    assert_eq!(z2, keep);
    // Wide without v8 (no SM count) is refused.
    assert!(pack_tiered(&l, None, 0, None, PER_WIDE).is_err());
    // The RAM path (the mini model, as T316 Z3d).
    let (inputs, targets) = batch();
    let opt = AdamW::new(&initial(), LR, 0.9, 0.999, 1e-8, 0.1);
    let plan = plan_mini(&inputs, true).resident().unwrap();
    let v = br::via_ram(&plan, &inputs, &targets, VA + 0x80_0000).unwrap();
    let ml = plan.step_mixed(Recipe::AdamW513, &opt, 1, scale()).unwrap();
    let ml =
        ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(ml).unwrap()).unwrap()).unwrap();
    let tiered = |t: V9Tier| {
        br::pack_mixed_fast_via_ram_attn14_tiered(
            &ml,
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
            t,
            TC,
            ZONE,
            &v,
        )
        .unwrap()
    };
    let ga = br::pack_mixed_fast_via_ram_attn14_ga10x(
        &ml,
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
        Some(K100),
        TC,
        ZONE,
        &v,
    )
    .unwrap();
    assert_eq!(tiered(WHOLE), ga, "prin RAM: Whole = _ga10x la 100 KiB");
    let (zp, qp, kp) = tiered(PER);
    let n_in = v.copies_in.len();
    let mut n26 = 0;
    for (j, va) in qp.iter().enumerate() {
        let f = step_fields(&zp, (va - ZONE) as usize);
        let in_list = j >= n_in && j < n_in + ml.len();
        let lift = in_list && is9(&kp[j - n_in]);
        assert_eq!(f, if lift { [26, 26, 26] } else { [17, 17, 17] }, "QMD {j}");
        n26 += usize::from(lift);
    }
    assert!(n26 > 0);
    assert_eq!(back_to_64k(&zp, &qp), back_to_64k(&ga.0, &ga.1));
    let (_, _, kw) = tiered(PER_WIDE);
    println!(
        "kt c318 W6 CALCUL: masca de alta lungime / QMD deja la 26 / latire pe zona la 100 KiB refuzate, zona neatinsa; v9.nt = 0 nimic latit; lat fara v8 refuzat; prin RAM: {} QMD-uri ({} copii la 17), {n26} v9 la 26, Whole = _ga10x; lat prin RAM: {} V9Nt",
        qp.len(),
        v.copies_in.len() + v.copies_out.len(),
        count(&kw, TcPick::V9Nt)
    );
}

// ---------------------------------------------------------------------------------------------------------------
// T319 (session 303, `docs/C-168_P3_TN_LAT.md`, predictions T1–T4 written before the code): the wave rule for dW
// (`v9_wide_tn_wins`, `widen_v9_tn`, `V9TierWide`, `pack_mixed_fast_attn14_tiered_wide`,
// `pack_mixed_fast_via_ram_attn14_tiered_wide`). CALCUL + SIMULARE; nothing here reached a board.

use ts::V9TierWide;

const fn wide(step: V9Step, wide_nt: bool, wide_tn: bool) -> V9TierWide {
    V9TierWide {
        step,
        wide_nt,
        wide_tn,
    }
}

/// `pack_mixed_fast_attn14_tiered_wide` with [`pack14`]'s programs.
fn pack_tiered_wide(
    list: &[MixedLaunch],
    p8: Option<V8Programs>,
    v8r_va: u64,
    w: Option<V9Programs>,
    tier: V9TierWide,
) -> Result<Packed, String> {
    ts::pack_mixed_fast_attn14_tiered_wide(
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
        tier,
        ZONE,
    )
    .map_err(|e| format!("{e:?}"))
}

/// The args of a plain `_tn` product (TA, + BIAS when `bias`).
fn tn_args(m: u32, n: u32, k: u32) -> nvidia_ga104::mm_tc::Args {
    use nvidia_ga104::mm_tc as tc;
    tc::Args {
        a: 0x10_0000,
        b: 0x20_0000,
        c: 0x30_0000,
        bias: 0,
        m,
        n,
        k,
        flags: tc::TA,
    }
}

/// T319 T1 + T2, CALCUL: on #513 (lot 2 and 6, 48 SMs) the dW rule widens exactly the head's dW (16 384 × 768 × k);
/// qkv-513-dw (the probe form) stays narrow; the widened QMD = the direct construction for `V9Tn` at 100 KiB; the
/// lift mask is unchanged; `wide_tn: false` = `_tiered` byte for byte; `tn = 0` → nothing widened.
#[test]
fn t319_t1_t2_tn_wide_rule_513() {
    assert!(
        !ts::v9_wide_tn_wins(&tn_args(2304, 768, 6144), 48),
        "qkv-513-dw"
    );
    assert!(
        ts::v9_wide_tn_wins(&tn_args(16384, 768, 3072), 48),
        "capul dW"
    );
    assert!(
        !ts::v9_wide_tn_wins(&tn_args(16384, 768, 3072), 0),
        "sms = 0"
    );
    assert!(
        !ts::v9_wide_tn_wins(&tn_args(16384 + 64, 768, 3072), 48),
        "m nu e multiplu de 128"
    );
    let mut lines = Vec::new();
    for bsz in [2usize, 6] {
        let (_, l) = list_513(bsz, true);
        for nt in [false, true] {
            let (z0, q0, k0) = pack_tiered(
                &l,
                Some(P8),
                V8R,
                Some(ALL9),
                V9Tier {
                    step: V9Step::PerLaunch,
                    wide_nt: nt,
                },
            )
            .unwrap();
            assert_eq!(
                pack_tiered_wide(
                    &l,
                    Some(P8),
                    V8R,
                    Some(ALL9),
                    wide(V9Step::PerLaunch, nt, false)
                )
                .unwrap(),
                (z0.clone(), q0.clone(), k0.clone()),
                "wide_tn: false = _tiered"
            );
            let (zw, qw, kw) = pack_tiered_wide(
                &l,
                Some(P8),
                V8R,
                Some(ALL9),
                wide(V9Step::PerLaunch, nt, true),
            )
            .unwrap();
            assert_eq!(qw, q0);
            let mut widened = Vec::new();
            for (i, (a, b)) in k0.iter().zip(&kw).enumerate() {
                let at = (qw[i] - ZONE) as usize;
                if a == b {
                    assert_eq!(
                        &zw[at..at + 0x100],
                        &z0[at..at + 0x100],
                        "lansarea {i} neatinsa"
                    );
                    continue;
                }
                assert_eq!(
                    (*a, *b),
                    (Some(TcPick::V9nTn), Some(TcPick::V9Tn)),
                    "lansarea {i}"
                );
                let MixedLaunch::Tc { args, .. } = &l[i] else {
                    panic!()
                };
                assert_eq!(
                    &zw[at..at + 0x100],
                    &direct_v9(args, TcPick::V9Tn, qw[i], K100)[..],
                    "T2 lot {bsz}: QMD-ul latit = constructia directa"
                );
                widened.push(format!("{}x{}x{}", args.m, args.n, args.k));
            }
            assert_eq!(widened.len(), 1, "T1 lot {bsz}: {widened:?}");
            assert!(
                widened[0].starts_with("16384x768x"),
                "T1 lot {bsz}: {widened:?}"
            );
            assert_eq!(
                ts::v9_lift_mask(&kw),
                ts::v9_lift_mask(&k0),
                "T2: aceeasi masca"
            );
            let no_tn = V9Programs { tn: 0, ..ALL9 };
            let (_, _, kn) = pack_tiered_wide(
                &l,
                Some(P8),
                V8R,
                Some(no_tn),
                wide(V9Step::PerLaunch, nt, true),
            )
            .unwrap();
            assert_eq!(count(&kn, TcPick::V9Tn), 0, "tn = 0");
            if nt {
                lines.push(format!(
                    "lot {bsz}: dW lat doar {} ({} V9nTn ramase)",
                    widened[0],
                    count(&kw, TcPick::V9nTn)
                ));
            }
        }
    }
    println!(
        "kt c319 T1/T2 CALCUL: regula valurilor pentru dW (1 239 / 1 000 IMPRUMUTAT de la _nt, 48 SM-uri, 2 / 3 blocuri pe SM): qkv-513-dw ingust; {}; QMD-ul latit = constructia directa V9Tn la 100 KiB; wide_tn: false = _tiered",
        lines.join("; ")
    );
}

/// T319 T3, SIMULARE: the mini model, 5 fast mixed steps, per launch + wide `_nt` + wide `_tn` (v8n + v8r, 1 SM) =
/// the same bits as at 64 KiB; the simulated board saw 26 exactly on the v9 launches.
#[test]
fn t319_t3_mini_same_bits() {
    let a = run_mode(P8_V8N, V8R, Some(ALL9), Mode::At64).0;
    let mut lines = Vec::new();
    for t in [
        wide(V9Step::PerLaunch, true, true),
        wide(V9Step::PerLaunch, false, true),
    ] {
        let (c, mask) = run_mode(P8_V8N, V8R, Some(ALL9), Mode::Wide(t));
        same(&a.out, &c.out, "pe lansare + lat tn");
        assert_eq!(c.sm.len(), mask.len());
        let mut n26 = 0;
        for (s, m) in c.sm.iter().zip(&mask) {
            assert_eq!(*s, if *m { [26, 26, 26] } else { [17, 17, 17] });
            n26 += usize::from(*m);
        }
        let (ntn, nnt) = (
            count(&c.out.picks, TcPick::V9Tn),
            count(&c.out.picks, TcPick::V9Nt),
        );
        lines.push(format!(
            "wide_nt {}: {} lansari / pas, {} la 26, {ntn} V9Tn, {nnt} V9Nt",
            t.wide_nt,
            c.out.launches,
            n26 / STEPS as usize
        ));
    }
    println!(
        "kt c319 T3 SIMULARE: modelul mic, 5 pasi rapizi, pe lansare + lat dW (1 SM) = aceiasi biti ca la 64 KiB; {}",
        lines.join("; ")
    );
}

/// T319 T4, CALCUL: refusals (zone at 100 KiB, other lengths, wide without v8), zone untouched; the RAM path with
/// `wide_tn` (copies at 17, `wide_tn: false` = `_tiered`).
#[test]
fn t319_t4_refusals_and_via_ram() {
    use nvidia_ga104::batch_ram as br;
    let (_, l) = list_513(2, true);
    let (mut zb, qb, mut kb) = pack14_ga10x(&l, Some(P8), V8R, Some(ALL9), Some(K100)).unwrap();
    let keep = (zb.clone(), kb.clone());
    let e = ts::widen_v9_tn(&mut zb, ZONE, &l, &qb, &mut kb, &ALL9, 48).unwrap_err();
    assert!(format!("{e:?}").contains("64 KiB"), "{e:?}");
    assert_eq!((zb, kb), keep, "zona neatinsa");
    let (mut z, q, mut k) = pack14(&l, Some(P8), V8R, Some(ALL9)).unwrap();
    let keep = z.clone();
    assert!(ts::widen_v9_tn(&mut z, ZONE, &l, &q[1..], &mut k, &ALL9, 48).is_err());
    assert_eq!(z, keep);
    assert_eq!(
        ts::widen_v9_tn(&mut z, ZONE, &l, &q, &mut k, &ALL9, 48).unwrap(),
        1
    );
    assert!(pack_tiered_wide(&l, None, 0, None, wide(V9Step::PerLaunch, false, true)).is_err());
    // The RAM path (the mini model).
    let (inputs, targets) = batch();
    let opt = AdamW::new(&initial(), LR, 0.9, 0.999, 1e-8, 0.1);
    let plan = plan_mini(&inputs, true).resident().unwrap();
    let v = br::via_ram(&plan, &inputs, &targets, VA + 0x80_0000).unwrap();
    let ml = plan.step_mixed(Recipe::AdamW513, &opt, 1, scale()).unwrap();
    let ml =
        ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(ml).unwrap()).unwrap()).unwrap();
    macro_rules! via {
        ($f:ident, $t:expr) => {
            br::$f(
                &ml,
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
                $t,
                TC,
                ZONE,
                &v,
            )
            .unwrap()
        };
    }
    assert_eq!(
        via!(
            pack_mixed_fast_via_ram_attn14_tiered_wide,
            wide(V9Step::PerLaunch, true, false)
        ),
        via!(pack_mixed_fast_via_ram_attn14_tiered, PER_WIDE),
        "prin RAM: wide_tn false = _tiered"
    );
    let (zp, qp, kp) = via!(
        pack_mixed_fast_via_ram_attn14_tiered_wide,
        wide(V9Step::PerLaunch, true, true)
    );
    let n_in = v.copies_in.len();
    for (j, va) in qp.iter().enumerate() {
        let in_list = j >= n_in && j < n_in + ml.len();
        let lift = in_list && is9(&kp[j - n_in]);
        assert_eq!(
            step_fields(&zp, (va - ZONE) as usize),
            if lift { [26, 26, 26] } else { [17, 17, 17] }
        );
    }
    println!(
        "kt c319 T4 CALCUL: latirea dW pe zona la 100 KiB / liste de alta lungime / fara v8 refuzate, zona neatinsa; pe #513 lot 2 widen_v9_tn = 1; prin RAM copiile la 17, wide_tn false = _tiered; lat dW prin RAM (1 SM): {} V9Tn",
        count(&kp, TcPick::V9Tn)
    );
}

// --- T320 (session 304, `docs/C-157_OS523.md`): the wave rules "after filling" (`v9_wide_nt_wins_filled`,
// `v9_wide_tn_wins_filled`, `widen_v9_*_filled`, `pack_mixed_fast_attn14_tiered_filled`,
// `pack_mixed_fast_via_ram_attn14_tiered_filled`). CALCUL + SIMULARE; nothing here reached a board.

/// `pack_mixed_fast_attn14_tiered_filled` with [`pack14`]'s programs.
fn pack_tiered_filled(
    list: &[MixedLaunch],
    p8: Option<V8Programs>,
    v8r_va: u64,
    w: Option<V9Programs>,
    tier: V9TierWide,
) -> Result<Packed, String> {
    ts::pack_mixed_fast_attn14_tiered_filled(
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
        tier,
        ZONE,
    )
    .map_err(|e| format!("{e:?}"))
}

/// T320 U1, CALCUL: the rule "after filling" on the #513 forms (48 SMs, 2 / 3 blocks per SM at 100 KiB).
#[test]
fn t320_u1_filled_rule() {
    assert_eq!(ts::V9_WIDE_TN_FILLED_PERMILLE, 1268);
    // os-523: 1,371 / (108 / 96) over 1,442 / (216 / 144), × 1 000.
    let measured: f64 = (1.371 / (108.0 / 96.0)) / (1.442 / (216.0 / 144.0)) * 1000.0;
    assert_eq!(measured.round() as u64, ts::V9_WIDE_TN_FILLED_PERMILLE);
    let cases = [
        (
            "qkv-513-dw",
            ts::v9_wide_tn_wins_filled(&tn_args(2304, 768, 6144), 48),
            true,
        ),
        (
            "capul dW",
            ts::v9_wide_tn_wins_filled(&tn_args(16384, 768, 3072), 48),
            true,
        ),
        (
            "fc dW",
            ts::v9_wide_tn_wins_filled(&tn_args(3072, 768, 3072), 48),
            true,
        ),
        (
            "proj dW",
            ts::v9_wide_tn_wins_filled(&tn_args(768, 3072, 3072), 48),
            true,
        ),
        (
            "qkv _nt lot 6",
            ts::v9_wide_nt_wins_filled(&nt_args(3072, 2304, 768, true), 48),
            true,
        ),
        (
            "qkv _nt lot 2",
            ts::v9_wide_nt_wins_filled(&nt_args(1024, 2304, 768, true), 48),
            true,
        ),
        (
            "proba qkv-513",
            ts::v9_wide_nt_wins_filled(&nt_args(6144, 2304, 768, true), 48),
            true,
        ),
        (
            "sms = 0",
            ts::v9_wide_tn_wins_filled(&tn_args(16384, 768, 3072), 0),
            false,
        ),
        (
            "m nemultiplu de 128",
            ts::v9_wide_tn_wins_filled(&tn_args(16384 + 64, 768, 3072), 48),
            false,
        ),
    ];
    for (name, got, want) in cases {
        assert_eq!(got, want, "{name}");
    }
    // The old whole-wave rule said "narrow" on qkv-513-dw and on qkv `_nt` in the step: the two rules differ there.
    assert!(!ts::v9_wide_tn_wins(&tn_args(2304, 768, 6144), 48));
    assert!(!ts::v9_wide_nt_wins(&nt_args(3072, 2304, 768, true), 48));
    // A small grid (wide 2 × 6 = 12 blocks < 96 slots): whole waves, 1 268 · 1 < 1 000 · 1 is false → narrow; the
    // pure "after filling" formula would have said wide (1 268 · 12 · 144 < 1 000 · 24 · 96).
    let small = tn_args(256, 768, 3072);
    assert!(!ts::v9_wide_tn_wins_filled(&small, 48), "grila mica");
    println!(
        "kt c320 U1 CALCUL: regula dupa umplere (1 268 / 1 000 dW MASURAT os-523, 1 239 _nt): qkv-513-dw, capul / fc / proj dW, qkv _nt lot 2 / lot 6, proba qkv-513 -> lat; sms 0, m nemultiplu, grila mica -> nu (raportul masurat {measured:.1})"
    );
}

/// T320 U2 + U3, CALCUL: on #513 (lot 2 and 6) `PerLaunch` + `_filled` widens every `V9nNt` and `V9nTn`; each widened
/// QMD = the direct construction at 100 KiB; the lift mask is unchanged; `_filled` with nothing wide = `_tiered_wide`
/// byte for byte.
#[test]
fn t320_u2_u3_filled_513() {
    let mut lines = Vec::new();
    for bsz in [2usize, 6] {
        let (_, l) = list_513(bsz, true);
        let (z0, q0, k0) = pack_tiered(
            &l,
            Some(P8),
            V8R,
            Some(ALL9),
            V9Tier {
                step: V9Step::PerLaunch,
                wide_nt: false,
            },
        )
        .unwrap();
        assert_eq!(
            pack_tiered_filled(
                &l,
                Some(P8),
                V8R,
                Some(ALL9),
                wide(V9Step::PerLaunch, false, false)
            )
            .unwrap(),
            pack_tiered_wide(
                &l,
                Some(P8),
                V8R,
                Some(ALL9),
                wide(V9Step::PerLaunch, false, false)
            )
            .unwrap(),
            "U3: nimic lat = _tiered_wide"
        );
        let (zw, qw, kw) = pack_tiered_filled(
            &l,
            Some(P8),
            V8R,
            Some(ALL9),
            wide(V9Step::PerLaunch, true, true),
        )
        .unwrap();
        assert_eq!(qw, q0);
        let (mut nnt, mut ntn) = (0usize, 0usize);
        for (i, (a, b)) in k0.iter().zip(&kw).enumerate() {
            let at = (qw[i] - ZONE) as usize;
            if a == b {
                assert_ne!(
                    *a,
                    Some(TcPick::V9nNt),
                    "U2 lot {bsz}: {i} V9nNt ramas ingust"
                );
                assert_ne!(
                    *a,
                    Some(TcPick::V9nTn),
                    "U2 lot {bsz}: {i} V9nTn ramas ingust"
                );
                assert_eq!(
                    &zw[at..at + 0x100],
                    &z0[at..at + 0x100],
                    "lansarea {i} neatinsa"
                );
                continue;
            }
            let to = match a {
                Some(TcPick::V9nNt) => {
                    nnt += 1;
                    TcPick::V9Nt
                }
                Some(TcPick::V9nTn) => {
                    ntn += 1;
                    TcPick::V9Tn
                }
                other => panic!("lansarea {i}: {other:?}"),
            };
            assert_eq!(*b, Some(to), "lansarea {i}");
            let MixedLaunch::Tc { args, .. } = &l[i] else {
                panic!()
            };
            assert_eq!(
                &zw[at..at + 0x100],
                &direct_v9(args, to, qw[i], K100)[..],
                "U2 lot {bsz}: QMD-ul latit = constructia directa"
            );
        }
        assert_eq!(nnt, count(&k0, TcPick::V9nNt), "U2 lot {bsz}: toate V9nNt");
        assert_eq!(ntn, count(&k0, TcPick::V9nTn), "U2 lot {bsz}: toate V9nTn");
        assert!(nnt > 0 && ntn > 0);
        assert_eq!(
            ts::v9_lift_mask(&kw),
            ts::v9_lift_mask(&k0),
            "U2: aceeasi masca"
        );
        // The old whole-wave rule on the same list, for the record.
        let (_, _, ko) = pack_tiered_wide(
            &l,
            Some(P8),
            V8R,
            Some(ALL9),
            wide(V9Step::PerLaunch, true, true),
        )
        .unwrap();
        lines.push(format!(
            "lot {bsz}: dupa umplere {nnt} V9Nt + {ntn} V9Tn late (regula veche: {} + {})",
            count(&ko, TcPick::V9Nt),
            count(&ko, TcPick::V9Tn)
        ));
    }
    println!(
        "kt c320 U2/U3 CALCUL: #513 PerLaunch + _filled: toate V9nNt / V9nTn late, QMD-urile = constructia directa la 100 KiB, aceeasi masca; nimic lat = _tiered_wide; {}",
        lines.join("; ")
    );
}

/// T320 U3, CALCUL: refusals as T4 for the filled widenings; the RAM path with nothing wide = `_tiered_wide`.
#[test]
fn t320_u3_refusals_and_via_ram() {
    use nvidia_ga104::batch_ram as br;
    let (_, l) = list_513(2, true);
    let (mut zb, qb, mut kb) = pack14_ga10x(&l, Some(P8), V8R, Some(ALL9), Some(K100)).unwrap();
    let keep = (zb.clone(), kb.clone());
    assert!(ts::widen_v9_tn_filled(&mut zb, ZONE, &l, &qb, &mut kb, &ALL9, 48).is_err());
    assert!(ts::widen_v9_nt_filled(&mut zb, ZONE, &l, &qb, &mut kb, &ALL9, 48).is_err());
    assert_eq!((zb, kb), keep, "zona neatinsa");
    let (mut z, q, mut k) = pack14(&l, Some(P8), V8R, Some(ALL9)).unwrap();
    let keep = z.clone();
    assert!(ts::widen_v9_tn_filled(&mut z, ZONE, &l, &q[1..], &mut k, &ALL9, 48).is_err());
    assert_eq!(z, keep);
    assert!(pack_tiered_filled(&l, None, 0, None, wide(V9Step::PerLaunch, false, true)).is_err());
    let (inputs, targets) = batch();
    let opt = AdamW::new(&initial(), LR, 0.9, 0.999, 1e-8, 0.1);
    let plan = plan_mini(&inputs, true).resident().unwrap();
    let v = br::via_ram(&plan, &inputs, &targets, VA + 0x80_0000).unwrap();
    let ml = plan.step_mixed(Recipe::AdamW513, &opt, 1, scale()).unwrap();
    let ml =
        ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(ml).unwrap()).unwrap()).unwrap();
    macro_rules! via {
        ($f:ident, $t:expr) => {
            br::$f(
                &ml,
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
                $t,
                TC,
                ZONE,
                &v,
            )
            .unwrap()
        };
    }
    assert_eq!(
        via!(
            pack_mixed_fast_via_ram_attn14_tiered_filled,
            wide(V9Step::PerLaunch, false, false)
        ),
        via!(
            pack_mixed_fast_via_ram_attn14_tiered_wide,
            wide(V9Step::PerLaunch, false, false)
        ),
        "prin RAM: nimic lat = _tiered_wide"
    );
    let (zp, qp, kp) = via!(
        pack_mixed_fast_via_ram_attn14_tiered_filled,
        wide(V9Step::PerLaunch, true, true)
    );
    let n_in = v.copies_in.len();
    for (j, va) in qp.iter().enumerate() {
        let in_list = j >= n_in && j < n_in + ml.len();
        let lift = in_list && is9(&kp[j - n_in]);
        assert_eq!(
            step_fields(&zp, (va - ZONE) as usize),
            if lift { [26, 26, 26] } else { [17, 17, 17] }
        );
    }
    println!(
        "kt c320 U3 CALCUL: latirile dupa umplere pe zona la 100 KiB / liste de alta lungime / fara v8 refuzate, zona neatinsa; prin RAM copiile la 17, nimic lat = _tiered_wide; prin RAM (1 SM): {} V9Tn, {} V9Nt",
        count(&kp, TcPick::V9Tn),
        count(&kp, TcPick::V9Nt)
    );
}

/// T320 U4, SIMULARE: the mini model, 5 fast mixed steps, `PerLaunch` + `_filled` (1 SM) = the same bits as at 64 KiB;
/// the simulated board saw 26 exactly on the v9 launches.
#[test]
fn t320_u4_mini_same_bits() {
    let a = run_mode(P8_V8N, V8R, Some(ALL9), Mode::At64).0;
    let (c, mask) = run_mode(
        P8_V8N,
        V8R,
        Some(ALL9),
        Mode::Filled(wide(V9Step::PerLaunch, true, true)),
    );
    same(&a.out, &c.out, "pe lansare + dupa umplere");
    assert_eq!(c.sm.len(), mask.len());
    for (s, m) in c.sm.iter().zip(&mask) {
        assert_eq!(*s, if *m { [26, 26, 26] } else { [17, 17, 17] });
    }
    println!(
        "kt c320 U4 SIMULARE: modelul mic, 5 pasi rapizi, pe lansare + dupa umplere (1 SM) = aceiasi biti ca la 64 KiB; {} lansari / pas, {} V9Tn, {} V9Nt",
        c.out.launches,
        count(&c.out.picks, TcPick::V9Tn),
        count(&c.out.picks, TcPick::V9Nt)
    );
}

// --- T321 (session 307, `docs/C-157_OS526_P3O.md` §4, P3p): `_nt` "after filling" + `_tn` on the whole-wave rule
// (`pack_mixed_fast_attn14_tiered_nt_filled`, `pack_mixed_fast_via_ram_attn14_tiered_nt_filled`). CALCUL + SIMULARE;
// nothing here reached a board.

/// `pack_mixed_fast_attn14_tiered_nt_filled` with [`pack14`]'s programs.
fn pack_tiered_nt_filled(
    list: &[MixedLaunch],
    p8: Option<V8Programs>,
    v8r_va: u64,
    w: Option<V9Programs>,
    tier: V9TierWide,
) -> Result<Packed, String> {
    ts::pack_mixed_fast_attn14_tiered_nt_filled(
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
        tier,
        ZONE,
    )
    .map_err(|e| format!("{e:?}"))
}

/// T321 V1 / V2, CALCUL: on #513 the `_nt` launches are those of P3o and the `_tn` ones those of P3n, QMD for QMD;
/// nothing wide on `_nt` = P3n byte for byte, nothing wide on `_tn` = `_filled` with `wide_tn: false`.
#[test]
fn t321_v1_v2_nt_filled_513() {
    let mut lines = Vec::new();
    for bsz in [2usize, 6] {
        let (_, l) = list_513(bsz, true);
        let t = |nt, tn| wide(V9Step::PerLaunch, nt, tn);
        let p3n = pack_tiered_wide(&l, Some(P8), V8R, Some(ALL9), t(true, true)).unwrap();
        let p3o = pack_tiered_filled(&l, Some(P8), V8R, Some(ALL9), t(true, true)).unwrap();
        let (zp, qp, kp) =
            pack_tiered_nt_filled(&l, Some(P8), V8R, Some(ALL9), t(true, true)).unwrap();
        assert_eq!(qp, p3n.1);
        assert_eq!(qp, p3o.1);
        let (mut nt, mut tn) = (0usize, 0usize);
        for (i, k) in kp.iter().enumerate() {
            let at = (qp[i] - ZONE) as usize;
            let src = match k {
                Some(TcPick::V9Nt) | Some(TcPick::V9nNt) => {
                    nt += usize::from(*k == Some(TcPick::V9Nt));
                    &p3o
                }
                Some(TcPick::V9Tn) | Some(TcPick::V9nTn) => {
                    tn += usize::from(*k == Some(TcPick::V9Tn));
                    &p3n
                }
                _ => &p3n,
            };
            assert_eq!(*k, src.2[i], "V1 lot {bsz}: alegerea {i}");
            assert_eq!(
                &zp[at..at + 0x100],
                &src.0[at..at + 0x100],
                "V1 lot {bsz}: QMD-ul {i}"
            );
        }
        assert_eq!(nt, count(&p3o.2, TcPick::V9Nt), "V1 lot {bsz}: _nt ca P3o");
        assert_eq!(tn, count(&p3n.2, TcPick::V9Tn), "V1 lot {bsz}: _tn ca P3n");
        assert_eq!(
            ts::v9_lift_mask(&kp),
            ts::v9_lift_mask(&p3n.2),
            "V1: aceeasi masca"
        );
        if bsz == 6 {
            assert_eq!((nt, tn), (13, 1), "V1 lot 6: 13 V9Nt + 1 V9Tn");
            assert_eq!(count(&kp, TcPick::V9nTn), 36, "V1 lot 6: 36 V9nTn raman");
        }
        assert_eq!(
            pack_tiered_nt_filled(&l, Some(P8), V8R, Some(ALL9), t(false, true)).unwrap(),
            pack_tiered_wide(&l, Some(P8), V8R, Some(ALL9), t(false, true)).unwrap(),
            "V2 lot {bsz}: _nt nelatit = P3n"
        );
        assert_eq!(
            pack_tiered_nt_filled(&l, Some(P8), V8R, Some(ALL9), t(true, false)).unwrap(),
            pack_tiered_filled(&l, Some(P8), V8R, Some(ALL9), t(true, false)).unwrap(),
            "V2 lot {bsz}: _tn nelatit = _filled"
        );
        lines.push(format!(
            "lot {bsz}: {nt} V9Nt + {tn} V9Tn late, {} V9nTn",
            count(&kp, TcPick::V9nTn)
        ));
    }
    assert!(
        pack_tiered_nt_filled(
            &list_513(2, true).1,
            None,
            0,
            None,
            wide(V9Step::PerLaunch, true, false)
        )
        .is_err()
    );
    println!(
        "kt c321 V1/V2 CALCUL: #513 PerLaunch + _nt_filled: _nt ca P3o, _tn ca P3n, QMD cu QMD, aceeasi masca; _nt nelatit = P3n, _tn nelatit = _filled; fara v8 refuzat; {}",
        lines.join("; ")
    );
}

/// T321 V2, CALCUL: the RAM path, nothing wide = `_tiered_wide`; the 17 / 26 steps as the mask says.
#[test]
fn t321_v2_via_ram() {
    use nvidia_ga104::batch_ram as br;
    let (inputs, targets) = batch();
    let opt = AdamW::new(&initial(), LR, 0.9, 0.999, 1e-8, 0.1);
    let plan = plan_mini(&inputs, true).resident().unwrap();
    let v = br::via_ram(&plan, &inputs, &targets, VA + 0x80_0000).unwrap();
    let ml = plan.step_mixed(Recipe::AdamW513, &opt, 1, scale()).unwrap();
    let ml =
        ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(ml).unwrap()).unwrap()).unwrap();
    macro_rules! via {
        ($f:ident, $t:expr) => {
            br::$f(
                &ml,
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
                $t,
                TC,
                ZONE,
                &v,
            )
            .unwrap()
        };
    }
    assert_eq!(
        via!(
            pack_mixed_fast_via_ram_attn14_tiered_nt_filled,
            wide(V9Step::PerLaunch, false, true)
        ),
        via!(
            pack_mixed_fast_via_ram_attn14_tiered_wide,
            wide(V9Step::PerLaunch, false, true)
        ),
        "prin RAM: _nt nelatit = _tiered_wide"
    );
    let (zp, qp, kp) = via!(
        pack_mixed_fast_via_ram_attn14_tiered_nt_filled,
        wide(V9Step::PerLaunch, true, true)
    );
    let n_in = v.copies_in.len();
    for (j, va) in qp.iter().enumerate() {
        let in_list = j >= n_in && j < n_in + ml.len();
        let lift = in_list && is9(&kp[j - n_in]);
        assert_eq!(
            step_fields(&zp, (va - ZONE) as usize),
            if lift { [26, 26, 26] } else { [17, 17, 17] }
        );
    }
    println!(
        "kt c321 V2 CALCUL: prin RAM copiile la 17, _nt nelatit = _tiered_wide; prin RAM (1 SM): {} V9Tn, {} V9Nt",
        count(&kp, TcPick::V9Tn),
        count(&kp, TcPick::V9Nt)
    );
}

/// T321 V3, SIMULARE: the mini model, 5 fast mixed steps, P3p (1 SM) = the same bits as at 64 KiB; the simulated
/// board saw 26 exactly on the v9 launches.
#[test]
fn t321_v3_mini_same_bits() {
    let a = run_mode(P8_V8N, V8R, Some(ALL9), Mode::At64).0;
    let (c, mask) = run_mode(
        P8_V8N,
        V8R,
        Some(ALL9),
        Mode::NtFilled(wide(V9Step::PerLaunch, true, true)),
    );
    same(&a.out, &c.out, "P3p: _nt dupa umplere + _tn regula veche");
    assert_eq!(c.sm.len(), mask.len());
    for (s, m) in c.sm.iter().zip(&mask) {
        assert_eq!(*s, if *m { [26, 26, 26] } else { [17, 17, 17] });
    }
    println!(
        "kt c321 V3 SIMULARE: modelul mic, 5 pasi rapizi, P3p (1 SM) = aceiasi biti ca la 64 KiB; {} lansari / pas, {} V9Tn, {} V9Nt",
        c.out.launches,
        count(&c.out.picks, TcPick::V9Tn),
        count(&c.out.picks, TcPick::V9Nt)
    );
}

// --- T331 (session 318, `docs/C-168_V10_F16_PROPUNERE.md` §13, C-168 v10 F3b): the P3p step with the 13 `_nt` on
// `mm_tc_v10*` and the producers of the f16 copies (`ln_fwd_h16`, `f16_copy`) — `nvidia_ga104::v10_step`. CALCUL +
// SIMULARE; nothing here reached a board.

use nvidia_ga104::v10_step::{self as vs, V10Kind, V10Programs};
use std::sync::atomic::{AtomicUsize, Ordering};

const P10: u64 = PROGS + 0x1_0000 * 68;
const P10N: u64 = PROGS + 0x1_0000 * 69;
const PLNH: u64 = PROGS + 0x1_0000 * 70;
const PFC: u64 = PROGS + 0x1_0000 * 71;
const _: () = assert!(PFC + 0x1_0000 <= HEAP);
const V10P: V10Programs = V10Programs {
    v10_nt: P10,
    v10n_nt: P10N,
    ln_fwd_h16: PLNH,
    f16_copy: PFC,
};

static RUN_V10: AtomicUsize = AtomicUsize::new(0);
static RUN_V10N: AtomicUsize = AtomicUsize::new(0);
static RUN_LNH: AtomicUsize = AtomicUsize::new(0);
static RUN_FC: AtomicUsize = AtomicUsize::new(0);

fn c_v10(l: &mut gpu_sim::cmdproc::Launch<'_>) -> gpu_core::error::GpuResult<()> {
    RUN_V10.fetch_add(1, Ordering::SeqCst);
    gpu_sim::cmdproc::mm_tc_v10_nt_on_cpu(l)
}
fn c_v10n(l: &mut gpu_sim::cmdproc::Launch<'_>) -> gpu_core::error::GpuResult<()> {
    RUN_V10N.fetch_add(1, Ordering::SeqCst);
    gpu_sim::cmdproc::mm_tc_v10n_nt_on_cpu(l)
}
fn c_lnh(l: &mut gpu_sim::cmdproc::Launch<'_>) -> gpu_core::error::GpuResult<()> {
    RUN_LNH.fetch_add(1, Ordering::SeqCst);
    gpu_sim::cmdproc::ln_fwd_h16_on_cpu(l)
}
fn c_fc(l: &mut gpu_sim::cmdproc::Launch<'_>) -> gpu_core::error::GpuResult<()> {
    RUN_FC.fetch_add(1, Ordering::SeqCst);
    gpu_sim::cmdproc::f16_copy_on_cpu(l)
}

/// [`board`] + the four F3b programs at [`V10P`].
fn board_v10() -> CommandProcessor {
    use gpu_sim::cmdproc::{F16_COPY_NEEDS, LN_FWD_H16_NEEDS, MM_TC_V10_NEEDS, MM_TC_V10N_NEEDS};
    use nvidia_ga104::{f16_copy as fc, ln_fwd as lf, mm_tc_v10 as v10};
    let mut cp = board();
    cp.register_program_with_needs(v10::V10_NT.code, c_v10, MM_TC_V10_NEEDS);
    cp.register_program_with_needs(v10::V10N_NT.code, c_v10n, MM_TC_V10N_NEEDS);
    cp.register_program_with_needs(lf::LN_FWD_H16, c_lnh, LN_FWD_H16_NEEDS);
    cp.register_program_with_needs(fc::F16_COPY, c_fc, F16_COPY_NEEDS);
    for (va, code) in [
        (P10, v10::V10_NT.code),
        (P10N, v10::V10N_NT.code),
        (PLNH, lf::LN_FWD_H16),
        (PFC, fc::F16_COPY),
    ] {
        cp.mem.write(va, code);
    }
    cp
}

const P3P: ts::V9TierWide = wide(V9Step::PerLaunch, true, true);

fn up_mib(x: u64) -> u64 {
    x.div_ceil(1 << 20) << 20
}

/// T331 J1 + J5, CALCUL: on #513 lot 2 and lot 6 `v10_step::plan` finds the 13 `_nt` (12 qkv on v10n + the head on
/// v10), the 13 `ln_fwd` (12 `ln1` + `lnf`), the 13 pieces of weights; nothing left on v9; the copies = F0's memory.
/// J2: the finished zone = P3p's except exactly the 13 `_nt` cbufs (a, b) and the 26 rewritten QMDs; every old QMD
/// keeps its step fields; the QMD list = P3p's with the 13 copies first.
#[test]
fn t331_j1_j2_j5_513() {
    use nvidia_rm570::regs::qmd_v03_00 as q;
    let mut lines = Vec::new();
    for (bsz, mib) in [(2usize, 84u64), (6, 123)] {
        let (plan, l) = list_513(bsz, true);
        let w = (plan.w, 4 * plan.n_params as u64);
        let base = up_mib(VA + (1 << 30) + plan.bytes());
        let v = vs::plan(&l, w, base, vs::narrow_os535).unwrap();
        assert_eq!(
            (v.mms.len(), v.lns.len(), v.copies.len(), v.left),
            (13, 13, 13, 0),
            "J1 lot {bsz}"
        );
        assert_eq!(
            v.mms.iter().filter(|j| j.narrow).count(),
            12,
            "J1: qkv pe v10n"
        );
        let tags: Vec<&str> = v.lns.iter().map(|j| l[j.index].tag()).collect();
        assert_eq!(tags.iter().filter(|t| **t == "inainte:ln1").count(), 12);
        assert_eq!(tags.iter().filter(|t| **t == "inainte:ln-final").count(), 1);
        assert_eq!(v.f16_bytes, mib << 20, "J1 lot {bsz}: memoria copiilor");
        let (zone, qmds, picks) =
            pack_tiered_nt_filled(&l, Some(P8), V8R, Some(ALL9), P3P).unwrap();
        let mut z = zone.clone();
        let (qo, kinds) = vs::finish(&mut z, ZONE, &l, &qmds, 0, &picks, &v, V10P).unwrap();
        // J5
        assert_eq!(qo.len(), qmds.len() + 13);
        assert_eq!(&qo[13..], &qmds[..], "J2: lista P3p dupa cele 13 copii");
        assert!(kinds[..13].iter().all(|k| *k == V10Kind::Copy));
        assert_eq!(z.len(), zone.len().div_ceil(256) * 256 + v.aux_bytes());
        // J2: the bytes that may change.
        let mut may = vec![false; zone.len()];
        for j in &v.mms {
            let at = (qmds[j.index] - ZONE) as usize;
            for b in &mut may[at - 0x800 + 0x700..at - 0x800 + 0x710] {
                *b = true;
            }
            for b in &mut may[at..at + 0x100] {
                *b = true;
            }
        }
        for j in &v.lns {
            let at = (qmds[j.index] - ZONE) as usize;
            for b in &mut may[at..at + 0x100] {
                *b = true;
            }
        }
        let changed = (0..zone.len()).filter(|i| z[*i] != zone[*i]).count();
        for i in 0..zone.len() {
            assert!(
                may[i] || z[i] == zone[i],
                "J2 lot {bsz}: octetul {i:#x} schimbat"
            );
        }
        for va in &qmds {
            assert_eq!(
                step_fields(&z, (va - ZONE) as usize),
                step_fields(&zone, (va - ZONE) as usize),
                "J2: treapta pastrata"
            );
        }
        for (j, k) in v.mms.iter().zip(
            kinds[13..]
                .iter()
                .filter(|k| matches!(k, V10Kind::V10 { .. })),
        ) {
            assert_eq!(*k, V10Kind::V10 { narrow: j.narrow });
            let qmd = &z[(qmds[j.index] - ZONE) as usize..][..0x100];
            let lo = qmd_field(qmd, q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER);
            assert_eq!(lo, if j.narrow { P10N } else { P10 } & 0xffff_ffff);
        }
        assert_eq!(
            kinds.iter().filter(|k| **k == V10Kind::LnH16).count(),
            13,
            "J2: 13 ln_fwd_h16"
        );
        // T334 (after os-538, CALCUL): the profile of the #513 step with v10 has as many names as QMDs.
        let pv = nvidia_ga104::train_profile::StepProfile::from_mixed(&l, &picks)
            .unwrap()
            .with_v10(&kinds)
            .unwrap();
        assert_eq!(
            pv.launches(),
            qo.len(),
            "T334 lot {bsz}: profilul v10 = QMD-urile"
        );
        lines.push(format!(
            "lot {bsz}: 13 _nt (12 v10n + 1 v10), 13 ln_fwd_h16, 13 f16_copy, copii {} MiB, {} lansari / pas (P3p {}), {changed} octeti schimbati in zona P3p + {} adaugati",
            v.f16_bytes >> 20,
            qo.len(),
            qmds.len(),
            z.len() - zone.len()
        ));
    }
    println!("kt c331 J1/J2/J5 CALCUL: {}", lines.join("; "));
}

/// The mini model, 5 fast mixed steps packed as P3p, then (with `v10`) finished by `v10_step`.
fn run_p3p(v10: bool) -> (Out, Vec<V10Kind>) {
    let (inputs, targets) = batch();
    let params = initial();
    let plan = plan_mini(&inputs, true);
    let mut cp = board_v10();
    for (va, b) in plan.uploads(&params, &inputs, &targets).unwrap() {
        cp.mem.write(va, &b);
    }
    for (va, b) in plan.mixed_uploads(scale()).unwrap() {
        cp.mem.write(va, &b);
    }
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let w = (plan.w, 4 * plan.n_params as u64);
    let base = up_mib(HEAP + plan.bytes());
    let mut first = 0x7000u32;
    let mut out = Out {
        losses: Vec::new(),
        grad1: Vec::new(),
        weights: Vec::new(),
        picks: Vec::new(),
        launches: 0,
    };
    let mut kinds = Vec::new();
    for step_no in 1..=STEPS {
        let list = plan
            .step_mixed(Recipe::AdamW513, &opt, step_no, scale())
            .unwrap();
        let list =
            ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(list).unwrap()).unwrap())
                .unwrap();
        let (mut zone, mut qmds, picks) =
            pack_tiered_nt_filled(&list, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
        if v10 {
            let v = vs::plan(&list, w, base, vs::narrow_os535).unwrap();
            let (q, k) = vs::finish(&mut zone, ZONE, &list, &qmds, 0, &picks, &v, V10P).unwrap();
            qmds = q;
            kinds = k;
        }
        out.picks = picks;
        out.launches = qmds.len();
        submit(&mut cp, &mut first, &zone, &qmds).unwrap();
        out.losses
            .push(cp.mem.read_f32s(plan.loss_rows, B * T).unwrap());
        if step_no == 1 {
            out.grad1 = cp.mem.read_f32s(plan.g, plan.n_params).unwrap();
        }
    }
    out.weights = cp.mem.read_f32s(plan.w, plan.n_params).unwrap();
    (out, kinds)
}

/// T331 J3, SIMULARE: the mini model, 5 fast mixed steps: P3p + v10 (the `_nt` on `mm_tc_v10*` reading the copies
/// `ln_fwd_h16` and `f16_copy` wrote in the same step) = P3p **bit for bit** (losses, step-1 gradients, final weights);
/// the simulated board really ran the four programs, as many times as the plan says. The copies start as zeros, so a
/// missing or late producer would change the bits.
#[test]
fn t331_j3_mini_same_bits() {
    // The counters are shared with T342 V5 / T343 N3 (session 331): one at a time.
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (a, _) = run_p3p(false);
    let before = [&RUN_V10, &RUN_V10N, &RUN_LNH, &RUN_FC].map(|c| c.load(Ordering::SeqCst));
    let (c, kinds) = run_p3p(true);
    let after = [&RUN_V10, &RUN_V10N, &RUN_LNH, &RUN_FC].map(|c| c.load(Ordering::SeqCst));
    same(&a, &c, "P3p + v10 (F3b)");
    let ran: Vec<usize> = after.iter().zip(before).map(|(x, y)| x - y).collect();
    let n = |k: V10Kind| kinds.iter().filter(|x| **x == k).count();
    let per = [
        n(V10Kind::V10 { narrow: false }),
        n(V10Kind::V10 { narrow: true }),
        n(V10Kind::LnH16),
        n(V10Kind::Copy),
    ];
    assert!(
        per.iter().all(|x| *x > 0),
        "J3: fiecare program are lansari"
    );
    assert_eq!(
        ran,
        per.iter().map(|x| x * STEPS as usize).collect::<Vec<_>>(),
        "J3: modelul placii a rulat programele F3b"
    );
    assert_eq!(c.launches, a.launches + per[3], "J5 pe modelul mic");
    println!(
        "kt c331 J3 SIMULARE: modelul mic, 5 pasi P3p + v10 = P3p bit cu bit (pierderi, gradientul pasului 1, greutatile); pe pas {} v10 + {} v10n + {} ln_fwd_h16 + {} f16_copy, {} lansari (P3p {})",
        per[0], per[1], per[2], per[3], c.launches, a.launches
    );
}

/// T331 J4: refusals leave the zone as it was; a list without `ln_fwd` leaves every `_nt` on v9; copies over the
/// weights are refused.
#[test]
fn t331_j4_refusals() {
    let (inputs, _) = batch();
    let plan = plan_mini(&inputs, true);
    let opt = AdamW::new(&initial(), LR, 0.9, 0.999, 1e-8, 0.1);
    let l = plan.step_mixed(Recipe::AdamW513, &opt, 1, scale()).unwrap();
    let l = ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(l).unwrap()).unwrap()).unwrap();
    let w = (plan.w, 4 * plan.n_params as u64);
    let base = up_mib(HEAP + plan.bytes());
    let v = vs::plan(&l, w, base, vs::narrow_os535).unwrap();
    assert!(!v.mms.is_empty() && v.left == 0);
    let (zone, qmds, picks) =
        pack_tiered_nt_filled(&l, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
    // a `_nt` whose pick is not v9
    let mut bad_picks = picks.clone();
    bad_picks[v.mms[0].index] = Some(TcPick::V8n);
    let mut z = zone.clone();
    assert!(vs::finish(&mut z, ZONE, &l, &qmds, 0, &bad_picks, &v, V10P).is_err());
    assert_eq!(z, zone, "J4: zona neatinsa (alegere)");
    // a missing program
    let mut z = zone.clone();
    let none = V10Programs {
        f16_copy: 0,
        ..V10P
    };
    assert!(vs::finish(&mut z, ZONE, &l, &qmds, 0, &picks, &v, none).is_err());
    assert_eq!(z, zone, "J4: zona neatinsa (program)");
    // a QMD outside the zone
    let mut z = zone.clone();
    let mut q2 = qmds.clone();
    q2[v.lns[0].index] = ZONE + zone.len() as u64;
    assert!(vs::finish(&mut z, ZONE, &l, &q2, 0, &picks, &v, V10P).is_err());
    assert_eq!(z, zone, "J4: zona neatinsa (QMD)");
    // copies over the weights
    assert!(vs::plan(&l, w, w.0 & !0xff, vs::narrow_os535).is_err());
    assert!(vs::plan(&l, w, base + 4, vs::narrow_os535).is_err());
    // no ln_fwd in the list → every `_nt` stays on v9, nothing to do
    let no_ln: Vec<MixedLaunch> = l
        .iter()
        .filter(|x| !matches!(x, MixedLaunch::Std(s) if s.prog == Prog::LnFwd))
        .cloned()
        .collect();
    let v0 = vs::plan(&no_ln, w, base, vs::narrow_os535).unwrap();
    assert_eq!((v0.mms.len(), v0.lns.len(), v0.copies.len()), (0, 0, 0));
    assert_eq!(v0.left, v.mms.len());
    println!(
        "kt c331 J4: refuzurile (alegere ne-v9, program lipsa, QMD in afara) lasa zona neatinsa; copii peste greutati / nealiniate refuzate; fara ln_fwd: {} _nt raman pe v9",
        v0.left
    );
}

/// T331 J2 on the RAM path (CALCUL): the `f16_copy` launches go right after the batch copies; the batch copies and the
/// copies back keep their QMDs and steps.
#[test]
fn t331_j2_via_ram() {
    use nvidia_ga104::batch_ram as br;
    let (inputs, targets) = batch();
    let opt = AdamW::new(&initial(), LR, 0.9, 0.999, 1e-8, 0.1);
    let plan = plan_mini(&inputs, true).resident().unwrap();
    let rv = br::via_ram(&plan, &inputs, &targets, VA + 0x80_0000).unwrap();
    let ml = plan.step_mixed(Recipe::AdamW513, &opt, 1, scale()).unwrap();
    let ml =
        ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(ml).unwrap()).unwrap()).unwrap();
    let (zone, qmds, picks) = br::pack_mixed_fast_via_ram_attn14_tiered_nt_filled(
        &ml,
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
        P3P,
        TC,
        ZONE,
        &rv,
    )
    .unwrap();
    let n_in = rv.copies_in.len();
    let in_list = &picks[..];
    assert_eq!(picks.len(), ml.len());
    let w = (plan.w, 4 * plan.n_params as u64);
    let v = vs::plan(&ml, w, up_mib(HEAP + plan.bytes()), vs::narrow_os535).unwrap();
    let mut z = zone.clone();
    let (qo, kinds) = vs::finish(&mut z, ZONE, &ml, &qmds, n_in, in_list, &v, V10P).unwrap();
    let k = v.copies.len();
    assert_eq!(&qo[..n_in], &qmds[..n_in]);
    assert_eq!(&qo[n_in + k..], &qmds[n_in..]);
    assert!(kinds[n_in..n_in + k].iter().all(|x| *x == V10Kind::Copy));
    for va in &qmds {
        let at = (va - ZONE) as usize;
        assert_eq!(step_fields(&z, at), step_fields(&zone, at));
    }
    for va in &qo[n_in..n_in + k] {
        assert_eq!(step_fields(&z, (va - ZONE) as usize), [17, 17, 17]);
    }
    println!(
        "kt c331 J2 prin RAM CALCUL: {n_in} copii ale lotului, apoi {k} f16_copy, apoi lista; treptele vechi pastrate, cele noi la 17"
    );
    // T334 (after os-538, CALCUL): the step profile follows the v10 rewrite (the OS skipped it: 419 names, 432 QMDs).
    use nvidia_ga104::train_profile::{F16_COPY_PROG, StepProfile};
    let n_out = rv.copies_out.len();
    let pr = StepProfile::from_mixed(&ml, &picks)
        .unwrap()
        .with_copies(n_in, n_out)
        .unwrap();
    assert_eq!(
        pr.launches(),
        qmds.len(),
        "T334: profilul P3p = QMD-urile P3p"
    );
    let short = StepProfile::from_mixed(&ml, &picks)
        .unwrap()
        .with_copies(n_in, n_out)
        .unwrap();
    assert!(
        short.with_v10(&kinds[1..]).is_err(),
        "T334: alt numar refuzat"
    );
    let mut wrong = kinds.clone();
    wrong[0] = V10Kind::LnH16; // a batch copy (copy_b128), not an ln_fwd
    let other = StepProfile::from_mixed(&ml, &picks)
        .unwrap()
        .with_copies(n_in, n_out)
        .unwrap();
    assert!(other.with_v10(&wrong).is_err(), "T334: alt program refuzat");
    let mut pv = pr.with_v10(&kinds).unwrap();
    assert_eq!(
        pv.launches(),
        qo.len(),
        "T334: profilul v10 = QMD-urile v10"
    );
    // Synthetic times: launch i takes i + 1 ns, so every group's sum is known.
    let ns: Vec<u64> = (0..qo.len() as u64).map(|i| i + 1).collect();
    pv.add_step(&ns).unwrap();
    let progs = pv.by_prog();
    let count = |name: &str| {
        progs
            .iter()
            .find(|g| g.name == name)
            .map_or(0, |g| g.launches)
    };
    assert_eq!(count(F16_COPY_PROG) as usize, k);
    assert_eq!(count("ln_fwd_h16") as usize, v.lns.len());
    assert_eq!(
        (count("mm_tc_v10_nt") + count("mm_tc_v10n_nt")) as usize,
        v.mms.len()
    );
    assert_eq!(
        count("mm_tc_v9_nt") + count("mm_tc_v9n_nt"),
        0,
        "T334: nicio _nt ramasa pe v9"
    );
    let f16 = pv.by_stage().into_iter().find(|g| g.name == "f16").unwrap();
    let want: u64 = (n_in as u64 + 1..=(n_in + k) as u64).sum();
    assert_eq!(
        (f16.launches as usize, f16.median_ns),
        (k, want),
        "T334: copiile f16 la locul lor"
    );
    assert!(pv.with_v10(&kinds).is_err(), "T334: dupa pasi refuzat");
    println!(
        "kt c334 profil v10 prin RAM CALCUL: {} nume = {} QMD-uri; {k} f16_copy in etapa f16, {} ln_fwd_h16, {} mm_tc_v10*_nt, 0 v9 _nt",
        qo.len(),
        qo.len(),
        v.lns.len(),
        v.mms.len()
    );
}

/// T335e (C-168 v10 F3c, §18, L5), CALCUL: the table of `opt_step_h16` from F3b's plan on #513 lot 6 — 13 entries (the
/// token table + 12 `W_qkv`), 33 816 576 numbers, every border a multiple of 256 (one branch per block), the same `bh`
/// addresses F3b's `f16_copy` writes; the launch over the whole flat buffer passes `opt_step_h16::Args::fits` with the
/// table right after the copies (208 bytes, the only new memory).
#[test]
fn t335e_l5_513_table() {
    use nvidia_ga104::opt_step as os;
    use nvidia_ga104::opt_step_h16 as oh;
    let (plan, l) = list_513(6, true);
    let w = (plan.w, 4 * plan.n_params as u64);
    let base = up_mib(VA + (1 << 30) + plan.bytes());
    let v = vs::plan(&l, w, base, vs::narrow_os535).unwrap();
    let n = plan.n_params as u32;
    let es = oh::entries_from_copies(plan.w, n, &v.copies).unwrap();
    assert_eq!(es.len(), 13);
    let total: u64 = es.iter().map(|e| u64::from(e.hi - e.lo)).sum();
    assert_eq!(total, 16_384 * 768 + 12 * 768 * 2304);
    assert!(
        es.iter()
            .all(|e| e.lo.is_multiple_of(256) && e.hi.is_multiple_of(256))
    );
    assert_eq!(
        es[0],
        oh::Entry {
            lo: 0,
            hi: 16_384 * 768,
            dst: es[0].dst
        }
    );
    for c in &v.copies {
        assert!(
            es.iter()
                .any(|e| e.dst == c.dst && u64::from(e.lo) == (c.src - plan.w) / 4)
        );
    }
    let tab = base + v.f16_bytes;
    let a = oh::Args {
        step: os::Args {
            g: plan.g,
            coef: plan.res + 20,
            w: plan.w,
            m: plan.m,
            v: plan.v,
            n,
            mode: os::Mode::AdamW,
            scalars: [0.0, 0.99997, 0.1, 0.95, 0.05, 0.3, -1e-3, 1e-8],
        },
        tab,
        entries: es.clone(),
    };
    assert!(a.fits());
    assert_eq!(a.grid(), [n.div_ceil(256), 1, 1]);
    assert_eq!(oh::table_bytes(&es).len(), 208);
    println!(
        "kt c335 L5 CALCUL: #513 lot 6: 13 intrari, {total} numere, margini la 256, tabel 208 B, n {n}"
    );
}

// --- T338 (session 325, `docs/C-169_PAS_8BITI_PLAN.md` §20, C-169 S4b): the P3p step rewritten for the 8-bit products —
// `nvidia_ga104::q8_train::finish` + `StepProfile::with_q8`. CALCUL on #513, one step of the mini model in SIMULARE;
// nothing here reached a board.

use nvidia_ga104::q8_train::{self as qt, Q8Kind, Q8Programs};

const Q8P: Q8Programs = Q8Programs {
    rows: PROGS + 0x1_0000 * 72,
    colmax: PROGS + 0x1_0000 * 73,
    cols_t: PROGS + 0x1_0000 * 74,
    ln_fwd_q8: PROGS + 0x1_0000 * 75,
    rs: PROGS + 0x1_0000 * 76,
    rs_res: PROGS + 0x1_0000 * 77,
    rs_geluf: PROGS + 0x1_0000 * 78,
    rs_gelu: PROGS + 0x1_0000 * 79,
};
const _: () = assert!(PROGS + 0x1_0000 * 80 <= HEAP);

/// The tests that count or capture the 8-bit programs run one at a time (the counters are shared).
static Q8_SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

static RUN_Q8: [AtomicUsize; 8] = [const { AtomicUsize::new(0) }; 8];

macro_rules! q8_counted {
    ($name:ident, $i:expr, $f:path) => {
        fn $name(l: &mut gpu_sim::cmdproc::Launch<'_>) -> gpu_core::error::GpuResult<()> {
            RUN_Q8[$i].fetch_add(1, Ordering::SeqCst);
            if $i >= 4 && CAPTURE.load(Ordering::SeqCst) {
                capture(l);
            }
            $f(l)
        }
    };
}
q8_counted!(c_q8_rows, 0, gpu_sim::cmdproc::q8_rows_on_cpu);
q8_counted!(c_q8_colmax, 1, gpu_sim::cmdproc::q8_colmax_on_cpu);
q8_counted!(c_q8_cols_t, 2, gpu_sim::cmdproc::q8_cols_t_on_cpu);
q8_counted!(c_q8_ln, 3, gpu_sim::cmdproc::ln_fwd_q8_on_cpu);
q8_counted!(c_q8_cols_t_v3, 2, gpu_sim::cmdproc::q8_cols_t_v3_on_cpu);
q8_counted!(c_q8_rs, 4, gpu_sim::cmdproc::mm_s8_v9n_nt_rs_on_cpu);
q8_counted!(c_q8_res, 5, gpu_sim::cmdproc::mm_s8_v9n_nt_rs_res_on_cpu);
q8_counted!(
    c_q8_geluf,
    6,
    gpu_sim::cmdproc::mm_s8_v9n_nt_rs_geluf_on_cpu
);
q8_counted!(c_q8_gelu, 7, gpu_sim::cmdproc::mm_s8_v9n_nt_rs_gelu_on_cpu);

const Q8_NAMES: [&str; 8] = [
    "q8_rows",
    "q8_colmax",
    "q8_cols_t",
    "ln_fwd_q8",
    "mm_s8_v9n_nt_rs",
    "mm_s8_v9n_nt_rs_res",
    "mm_s8_v9n_nt_rs_geluf",
    "mm_s8_v9n_nt_rs_gelu",
];

/// [`board_v10`] + the eight programs of the 8-bit step at [`Q8P`].
fn board_q8() -> CommandProcessor {
    use gpu_sim::cmdproc::{
        LN_FWD_Q8_NEEDS, MM_S8_V9N_RS_NEEDS, MM_S8_V9N_TAIL_NEEDS, Q8_COLS_T_NEEDS, Q8_ROWS_NEEDS,
    };
    use nvidia_ga104::ln_fwd as lf;
    use nvidia_ga104::mm_s8_v9::{Tail, V9N_NT_RS};
    use nvidia_ga104::q8_step::{COLMAX, COLS_T, ROWS};
    let mut cp = board_v10();
    cp.register_program_with_needs(ROWS.code, c_q8_rows, Q8_ROWS_NEEDS);
    cp.register_program_with_needs(COLMAX.code, c_q8_colmax, Needs::default());
    cp.register_program_with_needs(COLS_T.code, c_q8_cols_t, Q8_COLS_T_NEEDS);
    cp.register_program_with_needs(lf::LN_FWD_Q8, c_q8_ln, LN_FWD_Q8_NEEDS);
    cp.register_program_with_needs(V9N_NT_RS.code, c_q8_rs, MM_S8_V9N_RS_NEEDS);
    cp.register_program_with_needs(Tail::Res.program().code, c_q8_res, MM_S8_V9N_TAIL_NEEDS);
    cp.register_program_with_needs(
        Tail::GeluFwd.program().code,
        c_q8_geluf,
        MM_S8_V9N_TAIL_NEEDS,
    );
    cp.register_program_with_needs(
        Tail::GeluBack.program().code,
        c_q8_gelu,
        MM_S8_V9N_TAIL_NEEDS,
    );
    for (va, code) in [
        (Q8P.rows, ROWS.code),
        (Q8P.colmax, COLMAX.code),
        (Q8P.cols_t, COLS_T.code),
        (Q8P.ln_fwd_q8, lf::LN_FWD_Q8),
        (Q8P.rs, V9N_NT_RS.code),
        (Q8P.rs_res, Tail::Res.program().code),
        (Q8P.rs_geluf, Tail::GeluFwd.program().code),
        (Q8P.rs_gelu, Tail::GeluBack.program().code),
    ] {
        assert!(code.len() <= 0x1_0000);
        cp.mem.write(va, code);
    }
    cp
}

/// T338 B1–B4, CALCUL: #513 lot 2 and 6 — the P3p zone finished by `q8_train::finish`.
#[test]
fn t338_b1_b4_513() {
    use nvidia_rm570::regs::qmd_v03_00 as q;
    let mut lines = Vec::new();
    for bsz in [2usize, 6] {
        let (plan, l) = list_513(bsz, true);
        let bytes = 4 * plan.n_params as u64;
        let base = up_mib(VA + (1 << 30) + plan.bytes());
        let p = qt::plan(&l, (plan.w, bytes), (plan.g, bytes), base).unwrap();
        assert_eq!((p.jobs.len(), p.lns.len(), p.left), (144, 24, 0));
        let (zone, qmds, picks) =
            pack_tiered_nt_filled(&l, Some(P8), V8R, Some(ALL9), P3P).unwrap();
        let mut z = zone.clone();
        let (qo, kinds) = qt::finish(&mut z, ZONE, &l, &qmds, 0, &picks, &p, Q8P).unwrap();
        // B1: 412 + 408; the 144 weight copies first; then P3p's list with each product's roundings right before it.
        assert_eq!(qmds.len(), 412, "B1 lot {bsz}: P3p");
        assert_eq!(qo.len(), 820, "B1 lot {bsz}");
        assert!(
            kinds[..144]
                .iter()
                .all(|k| matches!(k, Q8Kind::Weight { .. }))
        );
        let rest: Vec<u64> = qo[144..]
            .iter()
            .zip(&kinds[144..])
            .filter(|(_, k)| !matches!(k, Q8Kind::Round { .. }))
            .map(|(q, _)| *q)
            .collect();
        assert_eq!(rest, qmds, "B1: lista P3p in ordinea ei");
        for (jn, f) in p.jobs.iter().enumerate() {
            let at = qo.iter().position(|x| *x == qmds[f.index]).unwrap();
            let r = p.job_launches(jn).unwrap().len() - 1;
            assert!(
                kinds[at - r..at]
                    .iter()
                    .all(|k| matches!(k, Q8Kind::Round { .. }))
            );
            assert!(
                !matches!(kinds[at - r - 1], Q8Kind::Round { .. }),
                "B1: exact rotunjirile lui"
            );
        }
        // B2: only the products' cbufs + QMDs and the LayerNorms' QMDs change; the zone grows by 432 slots.
        let mut may = vec![false; zone.len()];
        for f in &p.jobs {
            let at = (qmds[f.index] - ZONE) as usize;
            may[at - 0x800..at + 0x100]
                .iter_mut()
                .for_each(|b| *b = true);
        }
        for j in &p.lns {
            let at = (qmds[j.index] - ZONE) as usize;
            may[at..at + 0x100].iter_mut().for_each(|b| *b = true);
        }
        for i in 0..zone.len() {
            assert!(
                may[i] || z[i] == zone[i],
                "B2 lot {bsz}: octetul {i:#x} schimbat"
            );
        }
        let aux0 = zone.len().div_ceil(256) * 256;
        assert_eq!(z.len(), aux0 + 995_328, "B2: (24 + 144 + 264) x 0x900");
        let changed = (0..zone.len()).filter(|i| z[*i] != zone[*i]).count();
        // B3: program, cbuf and step of every new / rewritten QMD; the others keep their step.
        let wl = p.weight_launches().unwrap();
        let mut launches_of = std::collections::HashMap::new();
        for (k, w) in qo[..144].iter().zip(&wl) {
            launches_of.insert(*k, *w);
        }
        for (jn, f) in p.jobs.iter().enumerate() {
            let v = p.job_launches(jn).unwrap();
            let at = qo.iter().position(|x| *x == qmds[f.index]).unwrap();
            for (x, lch) in qo[at + 1 - v.len()..=at].iter().zip(&v) {
                launches_of.insert(*x, *lch);
            }
        }
        for (i, j) in p.lns.iter().enumerate() {
            let lch = p.ln_launch(i).unwrap();
            let at = (qmds[j.index] - ZONE) as usize;
            assert_eq!(
                &z[aux0 + i * 0x900..aux0 + i * 0x900 + 0x800],
                &lch.cbuf[..],
                "B3: cbuf-ul ln_fwd_q8 in zona adaugata"
            );
            let qmd = &z[at..at + 0x100];
            assert_eq!(
                qmd_field(qmd, q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER),
                Q8P.ln_fwd_q8 & 0xffff_ffff
            );
            assert_eq!(step_fields(&z, at), [17; 3], "B3: ln_fwd_q8 la 64 KiB");
        }
        for (x, lch) in &launches_of {
            let at = (x - ZONE) as usize;
            let qmd = &z[at..at + 0x100];
            assert_eq!(
                qmd_field(qmd, q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER),
                Q8P.of(lch.name).unwrap() & 0xffff_ffff,
                "B3: programul {}",
                lch.name
            );
            assert_eq!(&z[at - 0x800..at], &lch.cbuf[..], "B3: cbuf {}", lch.name);
            let s = if lch.step_100k { 26 } else { 17 };
            assert_eq!(step_fields(&z, at), [s; 3], "B3: treapta {}", lch.name);
        }
        assert_eq!(launches_of.len(), 144 + 144 + 264);
        let touched: std::collections::HashSet<u64> = p
            .jobs
            .iter()
            .map(|f| qmds[f.index])
            .chain(p.lns.iter().map(|j| qmds[j.index]))
            .collect();
        for va in qmds.iter().filter(|v| !touched.contains(v)) {
            let at = (va - ZONE) as usize;
            assert_eq!(
                step_fields(&z, at),
                step_fields(&zone, at),
                "B3: treapta pastrata"
            );
        }
        // B4: the profile has one name per QMD; stage q8 = the 144 copies.
        let mut pv = nvidia_ga104::train_profile::StepProfile::from_mixed(&l, &picks)
            .unwrap()
            .with_q8(&kinds)
            .unwrap();
        assert_eq!(pv.launches(), qo.len(), "B4 lot {bsz}");
        pv.add_step(&vec![1000u64; qo.len()]).unwrap();
        let st = pv.by_stage();
        let q8s = st.iter().find(|g| g.name == "q8").unwrap();
        assert_eq!(q8s.launches, 144, "B4: etapa q8");
        let pr = pv.by_prog();
        let n_of = |name: &str| pr.iter().find(|g| g.name == name).map_or(0, |g| g.launches);
        assert_eq!(n_of("ln_fwd_q8"), 24, "B4");
        assert_eq!(n_of("ln_fwd"), 1, "B4: doar ln-final ramane ln_fwd");
        let s8: u32 = pr
            .iter()
            .filter(|g| g.name.starts_with("mm_s8_"))
            .map(|g| g.launches)
            .sum();
        assert_eq!(s8, 144, "B4: produsele pe 8 biti");
        let tg = pv.by_tag();
        let qkv = tg.iter().find(|g| g.name == "inapoi:qkv-dW").unwrap();
        assert_eq!(
            qkv.launches,
            12 * 5,
            "B4: dW = 4 rotunjiri + produsul, pe eticheta lui"
        );
        let progs: Vec<String> = pr
            .iter()
            .filter(|g| {
                g.name.starts_with("q8_") || g.name.starts_with("mm_s8") || g.name == "ln_fwd_q8"
            })
            .map(|g| format!("{} {}", g.name, g.launches))
            .collect();
        lines.push(format!(
            "lot {bsz}: {} QMD (P3p {} + {}), {changed} octeti schimbati in zona P3p + {} adaugati; {}",
            qo.len(),
            qmds.len(),
            qo.len() - qmds.len(),
            z.len() - zone.len(),
            progs.join(", ")
        ));
    }
    println!("kt c338 B1-B4 CALCUL: {}", lines.join("; "));
}

/// The mini model, step 1: the uploads, the list, P3p's zone (and, with `q8`, the 8-bit plan and the finished zone).
struct Mini {
    cp: CommandProcessor,
    plan: Plan,
    list: Vec<MixedLaunch>,
    zone: Vec<u8>,
    qmds: Vec<u64>,
    picks: Vec<Option<TcPick>>,
}

fn mini_step1() -> Mini {
    let (inputs, targets) = batch();
    let params = initial();
    let plan = plan_mini(&inputs, true);
    let mut cp = board_q8();
    for (va, b) in plan.uploads(&params, &inputs, &targets).unwrap() {
        cp.mem.write(va, &b);
    }
    for (va, b) in plan.mixed_uploads(scale()).unwrap() {
        cp.mem.write(va, &b);
    }
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let list = plan.step_mixed(Recipe::AdamW513, &opt, 1, scale()).unwrap();
    let list =
        ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(list).unwrap()).unwrap()).unwrap();
    let (zone, qmds, picks) =
        pack_tiered_nt_filled(&list, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
    Mini {
        cp,
        plan,
        list,
        zone,
        qmds,
        picks,
    }
}

fn q8_mini(m: &Mini) -> qt::Plan {
    let bytes = 4 * m.plan.n_params as u64;
    let base = up_mib(HEAP + m.plan.bytes());
    qt::plan(&m.list, (m.plan.w, bytes), (m.plan.g, bytes), base).unwrap()
}

fn mean(v: &[f32]) -> f64 {
    v.iter().map(|x| f64::from(*x)).sum::<f64>() / v.len() as f64
}

/// T338 B6 + B7, SIMULARE: one step of the mini model, P3p rewritten by `q8_train::finish`, through the
/// command-processor model. Every 8-bit program ran as often as the plan says, the kept int8 copies of the weights are
/// the oracle's (`gpu_compute::q8_step`) bit for bit, and the loss is close to P3p's (B7: not a verdict — that is S4c).
#[test]
fn t338_b6_b7_mini_one_step() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    use gpu_compute::q8_step as oq;
    let mut a = mini_step1();
    let mut first = 0x7000u32;
    submit(&mut a.cp, &mut first, &a.zone, &a.qmds).unwrap();
    let loss_p3p = a.cp.mem.read_f32s(a.plan.loss_rows, B * T).unwrap();

    let mut m = mini_step1();
    let p = q8_mini(&m);
    assert_eq!(
        (p.jobs.len(), p.lns.len(), p.left),
        (24, 4, 0),
        "planul pe modelul mic"
    );
    let w0: Vec<Vec<f32>> = p
        .weights
        .iter()
        .map(|w| m.cp.mem.read_f32s(w.w, (w.n * w.k) as usize).unwrap())
        .collect();
    let mut zone = m.zone.clone();
    let (qo, kinds) = qt::finish(&mut zone, ZONE, &m.list, &m.qmds, 0, &m.picks, &p, Q8P).unwrap();
    let before = RUN_Q8.each_ref().map(|c| c.load(Ordering::SeqCst));
    let mut first = 0x7000u32;
    submit(&mut m.cp, &mut first, &zone, &qo).unwrap();
    let after = RUN_Q8.each_ref().map(|c| c.load(Ordering::SeqCst));
    // B6: each program ran as many times as the finished zone sends it.
    let mut want = [0usize; 8];
    for k in &kinds {
        let name = match k {
            Q8Kind::Weight { prog } | Q8Kind::Round { prog } | Q8Kind::Product { prog } => *prog,
            Q8Kind::LnQ8 => "ln_fwd_q8",
            Q8Kind::LnQ8W => "ln_fwd_q8_w",
            Q8Kind::Same => continue,
        };
        want[Q8_NAMES.iter().position(|x| *x == name).unwrap()] += 1;
    }
    let ran: Vec<usize> = after.iter().zip(before).map(|(x, y)| x - y).collect();
    assert_eq!(
        ran,
        want.to_vec(),
        "B6: modelul placii a rulat programele pe 8 biti"
    );
    // B6: the kept copies = the oracle, bit for bit (made at the start of the step, from the weights before opt_step).
    for (w, x) in p.weights.iter().zip(&w0) {
        let (n, k) = (w.n as usize, w.k as usize);
        let r = oq::quantize_rows(x, n, k).unwrap();
        let c = oq::quantize_cols_t(x, n, k).unwrap();
        let q_rows: Vec<i8> = {
            let mut raw = vec![0u8; n * k];
            m.cp.mem.read(w.q_rows, &mut raw).unwrap();
            raw.iter().map(|b| *b as i8).collect()
        };
        let q_cols: Vec<i8> = {
            let mut raw = vec![0u8; n * k];
            m.cp.mem.read(w.q_cols, &mut raw).unwrap();
            raw.iter().map(|b| *b as i8).collect()
        };
        assert_eq!(q_rows, r.q, "B6: W<-> {:?} strat {}", w.linear, w.layer);
        assert_eq!(bits(&m.cp.mem.read_f32s(w.s_rows, n).unwrap()), bits(&r.s));
        assert_eq!(q_cols, c.q, "B6: W^T {:?} strat {}", w.linear, w.layer);
        assert_eq!(bits(&m.cp.mem.read_f32s(w.s_cols, k).unwrap()), bits(&c.s));
    }
    // B7: the loss of the step.
    let loss_q8 = m.cp.mem.read_f32s(m.plan.loss_rows, B * T).unwrap();
    assert!(loss_q8.iter().all(|x| x.is_finite()), "B7: pierderi finite");
    let (lp, lq) = (mean(&loss_p3p), mean(&loss_q8));
    let rel = (lq - lp).abs() / lp;
    let maxrow = loss_p3p
        .iter()
        .zip(&loss_q8)
        .map(|(x, y)| (f64::from(*x) - f64::from(*y)).abs())
        .fold(0f64, f64::max);
    println!(
        "kt c338 B6/B7 SIMULARE: modelul mic, 1 pas P3p rescris pe 8 biti: {} lansari (P3p {}), programele pe 8 biti {:?} = planul; copiile int8 ale celor {} Linear = oracolul bit cu bit; pierderea medie P3p {lp:.6}, pe 8 biti {lq:.6}, diferenta {:.4} % (cel mai mare rand {maxrow:.2e})",
        qo.len(),
        m.qmds.len(),
        Q8_NAMES
            .iter()
            .zip(&ran)
            .map(|(n, r)| format!("{n} {r}"))
            .collect::<Vec<_>>(),
        p.weights.len(),
        100.0 * rel
    );
    assert!(
        rel < 0.01,
        "B7: diferenta {:.4} % (prezis < 1 %)",
        100.0 * rel
    );
}

/// T338 B5: refusals leave the zone as it was.
#[test]
fn t338_b5_refusals() {
    let m = mini_step1();
    let p = q8_mini(&m);
    let (zone, qmds, picks, l) = (&m.zone, &m.qmds, &m.picks, &m.list);
    let fin =
        |z: &mut Vec<u8>, l: &[MixedLaunch], q: &[u64], pk: &[Option<TcPick>], pr: Q8Programs| {
            qt::finish(z, ZONE, l, q, 0, pk, &p, pr)
        };
    // a missing / unaligned program
    for pr in [
        Q8Programs { rs_gelu: 0, ..Q8P },
        Q8Programs {
            rows: Q8P.rows + 4,
            ..Q8P
        },
    ] {
        let mut z = zone.clone();
        assert!(fin(&mut z, l, qmds, picks, pr).is_err());
        assert_eq!(&z, zone, "B5: zona neatinsa (program)");
    }
    // a product not packed as an mm_tc
    let mut bp = picks.clone();
    bp[p.jobs[3].index] = None;
    let mut z = zone.clone();
    assert!(fin(&mut z, l, qmds, &bp, Q8P).is_err());
    assert_eq!(&z, zone, "B5: zona neatinsa (alegere)");
    // the job is not that launch any more (another output)
    let mut bl = l.clone();
    if let MixedLaunch::Tc { args, .. } = &mut bl[p.jobs.last().unwrap().index] {
        args.c += 256;
    } else {
        panic!("ultimul produs e un dW (Tc)");
    }
    let mut z = zone.clone();
    assert!(fin(&mut z, &bl, qmds, picks, Q8P).is_err());
    assert_eq!(&z, zone, "B5: zona neatinsa (lucrarea)");
    // a QMD outside the zone, and a QMD with an unknown step
    let mut q2 = qmds.clone();
    q2[p.jobs[0].index] = ZONE + zone.len() as u64;
    let mut z = zone.clone();
    assert!(fin(&mut z, l, &q2, picks, Q8P).is_err());
    assert_eq!(&z, zone, "B5: zona neatinsa (QMD)");
    let mut z = zone.clone();
    let at = (qmds[p.lns[0].index] - ZONE) as usize;
    {
        use nvidia_rm570::regs::qmd_v03_00 as q;
        let mut w = [0u32; 64];
        for (i, c) in z[at..at + 0x100].chunks(4).enumerate() {
            w[i] = u32::from_le_bytes(c.try_into().unwrap());
        }
        q::NVC6C0_QMDV03_00_MIN_SM_CONFIG_SHARED_MEM_SIZE
            .set(&mut w, 9)
            .unwrap();
        for (i, x) in w.iter().enumerate() {
            z[at + 4 * i..at + 4 * i + 4].copy_from_slice(&x.to_le_bytes());
        }
    }
    let z0 = z.clone();
    assert!(fin(&mut z, l, qmds, picks, Q8P).is_err());
    assert_eq!(z, z0, "B5: zona neatinsa (treapta)");
    // the profile refuses kinds of another length
    let pf = nvidia_ga104::train_profile::StepProfile::from_mixed(l, picks).unwrap();
    assert!(pf.with_q8(&[Q8Kind::Same]).is_err());
    println!(
        "kt c338 B5: program lipsa / nealiniat, produs neimpachetat ca mm_tc, lucrare schimbata, QMD in afara zonei, treapta necunoscuta = eroare, zona neatinsa; profilul refuza alt numar de lansari"
    );
}

// --- T339 (session 327, `docs/C-169_PAS_8BITI_PLAN.md` §24, C-169 S4c): the whole 8-bit step against the CPU oracle
// `gpu_compute::train::loss_and_grad_q8` — the mini model, 5 steps, SIMULARE (the command-processor model); nothing here
// reached a board.

/// Losses of every step, the step-1 gradient (divided by S on the board) and the weights after the last step.
struct Run8 {
    losses: Vec<f64>,
    grad1: Vec<Vec<f32>>,
    after: Vec<Vec<f32>>,
}

/// The CPU oracle on the same 5 steps: the 8-bit step (`q8`) or the mixed step (P3p's oracle).
fn cpu_run(q8: bool) -> Run8 {
    let (inputs, targets) = batch();
    let b = train::Batch {
        inputs: &inputs,
        targets: &targets,
        batch: B,
        len: T,
    };
    let mut p = initial();
    let mut adam = AdamW::new(&p, LR, 0.9, 0.999, 1e-8, 0.1);
    let mut run = Run8 {
        losses: Vec::new(),
        grad1: Vec::new(),
        after: Vec::new(),
    };
    for k in 0..STEPS {
        let (loss, mut g) = if q8 {
            train::loss_and_grad_q8(&MINI, &p, &b, scale())
        } else {
            train::loss_and_grad_mixed(&MINI, &p, &b, scale())
        }
        .unwrap();
        run.losses.push(loss as f64);
        if k == 0 {
            run.grad1 = g.clone();
        }
        train::clip_grad_norm(&mut g, 1.0);
        adam.step(&mut p, &g).unwrap();
    }
    run.after = p;
    run
}

/// The simulated board on 5 steps: P3p (`q8 = false`) or P3p rewritten by `q8_train::finish` at every step.
fn sim_run(q8: bool) -> (Run8, usize) {
    let (inputs, targets) = batch();
    let params = initial();
    let plan = plan_mini(&inputs, true);
    let mut cp = board_q8();
    for (va, b) in plan.uploads(&params, &inputs, &targets).unwrap() {
        cp.mem.write(va, &b);
    }
    for (va, b) in plan.mixed_uploads(scale()).unwrap() {
        cp.mem.write(va, &b);
    }
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let mut first = 0x7000u32;
    let mut run = Run8 {
        losses: Vec::new(),
        grad1: Vec::new(),
        after: Vec::new(),
    };
    let mut launches = 0;
    for step in 1..=STEPS {
        let list = plan
            .step_mixed(Recipe::AdamW513, &opt, step, scale())
            .unwrap();
        let list =
            ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(list).unwrap()).unwrap())
                .unwrap();
        let (zone, qmds, picks) =
            pack_tiered_nt_filled(&list, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
        if q8 {
            let bytes = 4 * plan.n_params as u64;
            let base = up_mib(HEAP + plan.bytes());
            let p = qt::plan(&list, (plan.w, bytes), (plan.g, bytes), base).unwrap();
            let mut z = zone.clone();
            let (qo, _) = qt::finish(&mut z, ZONE, &list, &qmds, 0, &picks, &p, Q8P).unwrap();
            launches = qo.len();
            submit(&mut cp, &mut first, &z, &qo).unwrap_or_else(|e| panic!("pasul {step}: {e}"));
        } else {
            launches = qmds.len();
            submit(&mut cp, &mut first, &zone, &qmds)
                .unwrap_or_else(|e| panic!("pasul {step}: {e}"));
        }
        let rows = cp.mem.read_f32s(plan.loss_rows, B * T).unwrap();
        run.losses.push(ts::Outcome::mean_loss(&rows) as f64);
        if step == 1 {
            let inv = 1.0 / scale();
            let g = cp.mem.read_f32s(plan.g, plan.n_params).unwrap();
            let g: Vec<f32> = g.iter().map(|x| x * inv).collect();
            run.grad1 = plan.unflat(&g).unwrap();
        }
    }
    run.after = plan
        .unflat(&cp.mem.read_f32s(plan.w, plan.n_params).unwrap())
        .unwrap();
    (run, launches)
}

/// ‖a − b‖ / ‖b‖ (f64 sums).
fn rel8(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut n) = (0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        d += (f64::from(*x) - f64::from(*y)).powi(2);
        n += f64::from(*y).powi(2);
    }
    (d / n.max(1e-300)).sqrt()
}

/// Worst loss (relative, over the steps), worst step-1 gradient tensor (without `in_proj_bias`), worst movement
/// (w − w₀) after the last step, against `o`.
fn against(r: &Run8, o: &Run8) -> (f64, (f64, String), (f64, String)) {
    let names: Vec<String> = MINI.tensors().iter().map(|t| t.name.clone()).collect();
    let w0 = initial();
    let loss = r
        .losses
        .iter()
        .zip(&o.losses)
        .map(|(a, b)| ((a - b) / b).abs())
        .fold(0.0, f64::max);
    let (mut g, mut m) = ((0.0, String::new()), (0.0, String::new()));
    for (i, n) in names.iter().enumerate() {
        if n.ends_with("in_proj_bias") {
            continue;
        }
        let x = rel8(&r.grad1[i], &o.grad1[i]);
        if x > g.0 {
            g = (x, n.clone());
        }
        let a: Vec<f32> = r.after[i].iter().zip(&w0[i]).map(|(x, z)| x - z).collect();
        let b: Vec<f32> = o.after[i].iter().zip(&w0[i]).map(|(x, z)| x - z).collect();
        let y = rel8(&a, &b);
        if y > m.0 {
            m = (y, n.clone());
        }
    }
    (loss, g, m)
}

/// T339 C1 + C2, CPU: the 8-bit oracle against the mixed one (the price of 8 bits: small, not zero), and the scaling
/// of the gradient exact (dX / dW on dY·S = S × the same on dY, bit for bit) on the mini model's eight backward shapes.
#[test]
fn t339_c1_c2_oracle() {
    use gpu_compute::q8_step::{self as oq, Order};
    let (inputs, targets) = batch();
    let b = train::Batch {
        inputs: &inputs,
        targets: &targets,
        batch: B,
        len: T,
    };
    let p = initial();
    let (lm, gm) = train::loss_and_grad_mixed(&MINI, &p, &b, scale()).unwrap();
    let (lq, gq) = train::loss_and_grad_q8(&MINI, &p, &b, scale()).unwrap();
    let dl = ((lq - lm) / lm).abs() as f64;
    let names: Vec<String> = MINI.tensors().iter().map(|t| t.name.clone()).collect();
    let mut worst = (0.0f64, String::new());
    for (i, n) in names.iter().enumerate() {
        if n.ends_with("in_proj_bias") {
            continue;
        }
        let x = rel8(&gq[i], &gm[i]);
        if x > worst.0 {
            worst = (x, n.clone());
        }
    }
    // C2: the 8 backward products of a layer (qkv, out, fc, proj × dX, dW) on gradient-sized values (1e-9 … 1e-3).
    let c = MINI.n_emb;
    let n = B * T;
    let s = scale();
    let mut g = Rng(0x5c4c_0000_2026_1201);
    let mut exact = 0;
    for (k, o) in [(c, 3 * c), (c, c), (c, 4 * c), (4 * c, c)] {
        let w: Vec<f32> = (0..o * k)
            .map(|_| ((g.unit() * 2.0 - 1.0) * 0.05) as f32)
            .collect();
        let x: Vec<f32> = (0..n * k).map(|_| (g.unit() * 2.0 - 1.0) as f32).collect();
        let dy: Vec<f32> = (0..n * o)
            .map(|_| {
                let e = -9.0 + 6.0 * g.unit();
                ((g.unit() * 2.0 - 1.0) * 10f64.powf(e)) as f32
            })
            .collect();
        let dys: Vec<f32> = dy.iter().map(|v| v * s).collect();
        let dx1 = oq::linear_dx(Order::Oracle, &dy, &w, n, k, o).unwrap();
        let dx2 = oq::linear_dx(Order::Oracle, &dys, &w, n, k, o).unwrap();
        let dw1 = oq::linear_dw(Order::Oracle, &dy, &x, n, k, o).unwrap();
        let dw2 = oq::linear_dw(Order::Oracle, &dys, &x, n, k, o).unwrap();
        let sc = |v: &[f32]| -> Vec<u32> { v.iter().map(|z| (z * s).to_bits()).collect() };
        assert_eq!(sc(&dx1), bits(&dx2), "C2: dX {k}x{o}");
        assert_eq!(sc(&dw1), bits(&dw2), "C2: dW {k}x{o}");
        exact += 2;
    }
    println!(
        "kt c339 C1/C2 CPU: pasul 1, oracolul pe 8 biti fata de cel mixt: pierderea {lq:.6} / {lm:.6} ({:.4} %), cel mai rau gradient {:.3} % ({}); scalarea cu S = {s}: {exact} / 8 produse inapoi = S x produsul nescalat, bit cu bit",
        100.0 * dl,
        100.0 * worst.0,
        worst.1
    );
    assert!(dl < 1e-3, "C1: pierderea {:.4} %", 100.0 * dl);
    assert!(
        worst.0 > 2e-3 && worst.0 < 5e-2,
        "C1: gradientul {:.3} % ({})",
        100.0 * worst.0,
        worst.1
    );
}

/// T339 C3–C6, SIMULARE: 5 steps of the mini model through the command-processor model, the 8-bit step against
/// `loss_and_grad_q8`; P3p against `loss_and_grad_mixed` as the witness.
///
/// Result (plan §25): the predictions C3–C5 were too tight. The board's attention runs on the tensor cores (f16 inside),
/// its output differs from the oracle's f64 attention by ~3·10⁻⁴, and the 8-bit rounding turns that into ~1 % of the
/// values moved by one step (C7); the rounding of the gradients then behaves as a fresh draw of a ~1–2 % noise. So the
/// whole step cannot be compared more tightly than the 8-bit noise itself (oracle q8 against oracle mixed). The bounds
/// asserted below are **regression bounds set after the measurement** (not predictions): the simulated 8-bit step stays
/// inside the noise band of 8 bits, nearer the 8-bit oracle than the mixed one on most tensors, and learns.
#[test]
fn t339_c3_c6_mini_five_steps() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let oq8 = cpu_run(true);
    let omx = cpu_run(false);
    let (s8, n8) = sim_run(true);
    let (sp, np) = sim_run(false);
    let (l8, g8, m8) = against(&s8, &oq8);
    let (l8x, g8x, _) = against(&s8, &omx);
    let (lqm, gqm, _) = against(&oq8, &omx);
    let (lp, gp, mp) = against(&sp, &omx);
    let names: Vec<String> = MINI.tensors().iter().map(|t| t.name.clone()).collect();
    let nearer = (0..names.len())
        .filter(|&i| rel8(&s8.grad1[i], &oq8.grad1[i]) < rel8(&s8.grad1[i], &omx.grad1[i]))
        .count();
    let fmt = |v: &[f64]| {
        v.iter()
            .map(|x| format!("{x:.5}"))
            .collect::<Vec<_>>()
            .join(" ")
    };
    println!(
        "kt c339 C3-C6 SIMULARE: modelul mic, 5 pasi. 8 biti ({n8} lansari / pas) fata de loss_and_grad_q8: pierderea {l8:.2e}, gradientul {:.2e} ({}), miscarea {:.2e} ({}); fata de oracolul mixt: {l8x:.2e} / {:.2e} ({}). Zgomotul pe 8 biti (oracol q8 fata de oracol mixt): {lqm:.2e} / {:.2e} ({}). Mai aproape de oracolul q8 la {nearer} / {} tensori. Martor P3p ({np} lansari) fata de oracolul mixt: {lp:.2e} / {:.2e} ({}) / {:.2e} ({}). Pierderi: 8 biti simulat [{}], oracol 8 biti [{}], P3p simulat [{}]",
        g8.0,
        g8.1,
        m8.0,
        m8.1,
        g8x.0,
        g8x.1,
        gqm.0,
        gqm.1,
        names.len(),
        gp.0,
        gp.1,
        mp.0,
        mp.1,
        fmt(&s8.losses),
        fmt(&oq8.losses),
        fmt(&sp.losses)
    );
    // Regression bounds (after the measurement, plan §25).
    assert!(l8 <= 2e-4, "C3: pierderea {l8:e}");
    assert!(
        g8.0 <= 1.5 * gqm.0,
        "C4: gradientul {:e} iese din banda zgomotului pe 8 biti {:e}",
        g8.0,
        gqm.0
    );
    assert!(
        2 * nearer > names.len(),
        "C5: mai aproape de oracolul q8 la {nearer} tensori"
    );
    // The P3p witness keeps its own (tight) agreement with the mixed oracle.
    assert!(lp <= 1e-4 && gp.0 <= 1e-2, "martorul P3p");
    for r in [&s8, &oq8, &sp] {
        assert!(
            r.losses[STEPS as usize - 1] < r.losses[0],
            "C6: pierderea scade"
        );
    }
}

static CAPTURE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// What every 8-bit product read, in launch order: (m, k, A int8, the scales of A, B int8).
#[allow(clippy::type_complexity)]
static CAPTURED: std::sync::Mutex<Vec<(usize, usize, Vec<i8>, Vec<f32>, Vec<i8>)>> =
    std::sync::Mutex::new(Vec::new());

fn capture(l: &gpu_sim::cmdproc::Launch<'_>) {
    let at = l.cbuf0 + gpu_sim::cmdproc::MMA16_PUSH_BASE;
    let u64_at = |o: u64| l.mem.read_u64(at + o).unwrap();
    let u32_at = |o: u64| l.mem.read_u32(at + o).unwrap() as usize;
    let (a, b, m, n, k, sa) = (
        u64_at(0),
        u64_at(8),
        u32_at(0x20),
        u32_at(0x24),
        u32_at(0x28),
        u64_at(0x30),
    );
    let i8s = |va: u64, len: usize| {
        let mut raw = vec![0u8; len];
        l.mem.read(va, &mut raw).unwrap();
        raw.into_iter().map(|v| v as i8).collect::<Vec<i8>>()
    };
    let rec = (
        m,
        k,
        i8s(a, m * k),
        l.mem.read_f32s(sa, m).unwrap(),
        i8s(b, n * k),
    );
    CAPTURED.lock().unwrap().push(rec);
}

/// T339 C7, SIMULARE (added after C3–C5 missed, to find where the board leaves the oracle): step 1 of the mini model,
/// the int8 operands of the first two products. qkv of layer 0 (X = LayerNorm, W) = the oracle's, bit for bit; out of
/// layer 0 (X = the attention, run on the tensor cores) differs by one rounding step on ~1 % of the values.
#[test]
fn t339_c7_where_the_board_leaves_the_oracle() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    use gpu_compute::q8_step::{self as oq, Order};
    let mut m = mini_step1();
    let p = q8_mini(&m);
    let mut zone = m.zone.clone();
    let (qo, _) = qt::finish(&mut zone, ZONE, &m.list, &m.qmds, 0, &m.picks, &p, Q8P).unwrap();
    let mut first = 0x7000u32;
    CAPTURED.lock().unwrap().clear();
    CAPTURE.store(true, Ordering::SeqCst);
    let r = submit(&mut m.cp, &mut first, &zone, &qo);
    CAPTURE.store(false, Ordering::SeqCst);
    r.unwrap();
    let got = CAPTURED.lock().unwrap();
    assert_eq!(got.len(), 24, "C7: cele 24 de produse");
    let (inputs, _) = batch();
    let params = initial();
    let names: Vec<String> = MINI.tensors().iter().map(|t| t.name.clone()).collect();
    let ix = |s: &str| names.iter().position(|n| n == s).unwrap();
    let (c, n) = (MINI.n_emb, B * T);
    let x0 = train::embed_rows(&params[0], &params[1], &inputs, T, c).unwrap();
    let h1 = train::layernorm_rows(
        &x0,
        &params[ix("straturi.0.ln1.weight")],
        &params[ix("straturi.0.ln1.bias")],
        n,
        c,
    )
    .unwrap();
    let w = &params[ix("straturi.0.atentie.in_proj_weight")];
    let qx = oq::quantize_rows(&h1, n, c).unwrap();
    let qw = oq::quantize_rows(w, 3 * c, c).unwrap();
    let (m0, k0, a0, s0, b0) = &got[0];
    assert_eq!((*m0, *k0), (n, c));
    assert_eq!(a0, &qx.q, "C7: X int8 al lui qkv = oracolul");
    assert_eq!(b0, &qw.q, "C7: W int8 al lui qkv = oracolul");
    let s_rel = s0
        .iter()
        .zip(&qx.s)
        .map(|(x, y)| ((x - y) / y).abs())
        .fold(0f32, f32::max);
    assert!(
        s_rel < 1e-6,
        "C7: scarile lui X la 1-2 ulp (LayerNorm f32 / f64)"
    );
    let qkv = oq::linear_fwd(
        Order::Oracle,
        &h1,
        w,
        Some(&params[ix("straturi.0.atentie.in_proj_bias")]),
        n,
        c,
        3 * c,
    )
    .unwrap();
    let (att, _) = train::attention_rows(c, MINI.heads, &qkv, B, T).unwrap();
    let qa = oq::quantize_rows(&att, n, c).unwrap();
    let (_, _, a1, s1, _) = &got[1];
    let moved = a1.iter().zip(&qa.q).filter(|(x, y)| x != y).count();
    let step = a1
        .iter()
        .zip(&qa.q)
        .map(|(x, y)| (i32::from(*x) - i32::from(*y)).abs())
        .max()
        .unwrap();
    let a_rel = s1
        .iter()
        .zip(&qa.s)
        .map(|(x, y)| ((x - y) / y).abs())
        .fold(0f32, f32::max);
    println!(
        "kt c339 C7 SIMULARE: pasul 1, qkv strat 0: X si W int8 = oracolul bit cu bit (scarile lui X la {s_rel:.1e}); out strat 0 (X = atentia pe nucleele tensoriale): {moved} / {} valori int8 mutate (cel mult {step} treapta), scarile la {a_rel:.1e}",
        a1.len()
    );
    assert!(step <= 1, "C7: cel mult o treapta");
    assert!(
        moved > 0 && moved * 20 < a1.len(),
        "C7: sub 5 % mutate ({moved})"
    );
}

// ---------------------------------------------------------------------------------------------------------------
// T340 — C-169 S4d (`docs/C-169_PAS_8BITI_PLAN.md` §26, session 328): the 8-bit step on the OS's packing, the batch
// **through RAM** (`batch_ram::pack_mixed_fast_via_ram_attn14_tiered_nt_filled`: the batch copies before the list,
// the result copies after it). `q8_train::finish` had only seen `n_in = 0` (T338 / T339). CALCUL + SIMULARE on the
// mini model; nothing here reached a board.

/// The copy program and the RAM staging area of T340 (free slots above the 8-bit programs).
const COPY340: u64 = PROGS + 0x1_0000 * 80;
const STAGE340: u64 = PROGS + 0x1_0000 * 96;
const _: () = assert!(STAGE340 + 0x20_0000 <= HEAP);

/// T340 D1–D3: one step of the mini model, P3p packed through RAM, finished by `q8_train::finish` with the batch
/// copies in front.
#[test]
fn t340_d1_d3_q8_via_ram() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    use nvidia_ga104::batch_ram as br;
    use nvidia_ga104::train_profile::{Q8_COPY_TAG, StepProfile};
    let (inputs, targets) = batch();
    let params = initial();
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let plan = plan_mini(&inputs, true).resident().unwrap();
    let rv = br::via_ram(&plan, &inputs, &targets, STAGE340).unwrap();
    assert!(rv.staging.len() <= 0x20_0000);
    let ml = plan.step_mixed(Recipe::AdamW513, &opt, 1, scale()).unwrap();
    let ml =
        ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(ml).unwrap()).unwrap()).unwrap();
    let (zone, qmds, picks) = br::pack_mixed_fast_via_ram_attn14_tiered_nt_filled(
        &ml,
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
        P3P,
        COPY340,
        ZONE,
        &rv,
    )
    .unwrap();
    let (n_in, n_out) = (rv.copies_in.len(), rv.copies_out.len());
    assert!(n_in > 0 && n_out > 0);
    assert_eq!(qmds.len(), n_in + ml.len() + n_out);
    let bytes = 4 * plan.n_params as u64;
    let base = up_mib(HEAP + plan.bytes());
    let p = qt::plan(&ml, (plan.w, bytes), (plan.g, bytes), base).unwrap();
    assert_eq!((p.jobs.len(), p.lns.len(), p.left), (24, 4, 0));
    let mut z = zone.clone();
    let (qo, kinds) = qt::finish(&mut z, ZONE, &ml, &qmds, n_in, &picks, &p, Q8P).unwrap();
    // D1: the batch copies untouched and first, then the 8 weight copies, then the list with each product's
    // roundings right before it, then the result copies.
    let k = p.weights.len() * 3; // W<->: q8_rows; W^T: q8_colmax + q8_cols_t
    let wl = p.weight_launches().unwrap().len();
    assert_eq!(wl, k, "D1: 3 lansari pe copie de greutati");
    assert_eq!(&qo[..n_in], &qmds[..n_in], "D1: copiile lotului primele");
    assert!(kinds[..n_in].iter().all(|x| *x == Q8Kind::Same));
    assert!(
        kinds[n_in..n_in + k]
            .iter()
            .all(|x| matches!(x, Q8Kind::Weight { .. }))
    );
    assert_eq!(
        &qo[qo.len() - n_out..],
        &qmds[qmds.len() - n_out..],
        "D1: copiile de iesire ultimele"
    );
    let rest: Vec<u64> = qo[n_in + k..]
        .iter()
        .zip(&kinds[n_in + k..])
        .filter(|(_, x)| !matches!(x, Q8Kind::Round { .. }))
        .map(|(q, _)| *q)
        .collect();
    assert_eq!(rest, qmds[n_in..], "D1: lista P3p in ordinea ei");
    for va in &qmds {
        let at = (va - ZONE) as usize;
        assert!(step_fields(&z, at).iter().all(|s| [17, 26].contains(s)));
    }
    for va in &qmds[..n_in] {
        let at = (va - ZONE) as usize;
        assert_eq!(
            z[at..at + 0x100],
            zone[at..at + 0x100],
            "D1: copia lotului neatinsa"
        );
    }
    // D2: the profile follows.
    let pr = StepProfile::from_mixed(&ml, &picks)
        .unwrap()
        .with_copies(n_in, n_out)
        .unwrap();
    assert_eq!(pr.launches(), qmds.len());
    let pq = pr.with_q8(&kinds).unwrap();
    assert_eq!(
        pq.launches(),
        qo.len(),
        "D2: profilul = QMD-urile pe 8 biti"
    );
    let mut pq = pq;
    let ns: Vec<u64> = (0..qo.len() as u64).map(|i| i + 1).collect();
    pq.add_step(&ns).unwrap();
    let copies = pq
        .by_tag()
        .iter()
        .find(|g| g.name == Q8_COPY_TAG)
        .map_or(0, |g| g.launches);
    assert_eq!(copies as usize, k, "D2: grupul copiilor de greutati");

    // D3, SIMULARE: the same step through the board model = the step without RAM (T338 B6), bit for bit.
    let mut cp = board_q8();
    cp.register_program(
        nvidia_ga104::transfer::COPY_B128,
        gpu_sim::cmdproc::copy_b128_on_cpu,
    );
    cp.mem.write(COPY340, nvidia_ga104::transfer::COPY_B128);
    for (va, b) in plan.uploads(&params, &inputs, &targets).unwrap() {
        cp.mem.write(va, &b);
    }
    for (va, b) in plan.mixed_uploads(scale()).unwrap() {
        cp.mem.write(va, &b);
    }
    cp.mem.write(STAGE340, &rv.staging);
    let mut first = 0x7000u32;
    submit(&mut cp, &mut first, &z, &qo).unwrap();
    let mut staged = vec![0u8; rv.staging.len()];
    cp.mem.read(STAGE340, &mut staged).unwrap();
    let (rows_ram, norm_ram) = br::results(&staged, &rv).unwrap();
    let g_ram = cp.mem.read_f32s(plan.g, plan.n_params).unwrap();

    let mut m = mini_step1();
    let pm = q8_mini(&m);
    let mut zm = m.zone.clone();
    let (qm, _) = qt::finish(&mut zm, ZONE, &m.list, &m.qmds, 0, &m.picks, &pm, Q8P).unwrap();
    let mut first = 0x7000u32;
    submit(&mut m.cp, &mut first, &zm, &qm).unwrap();
    let rows = m.cp.mem.read_f32s(m.plan.loss_rows, B * T).unwrap();
    let g = m.cp.mem.read_f32s(m.plan.g, m.plan.n_params).unwrap();
    assert_eq!(bits(&rows_ram), bits(&rows), "D3: pierderile pe randuri");
    assert_eq!(bits(&g_ram), bits(&g), "D3: gradientul");
    println!(
        "kt c340 D1-D3 CALCUL + SIMULARE: prin RAM {n_in} copii ale lotului, {k} lansari de copii ale greutatilor, lista cu {} rotunjiri, {n_out} copii de iesire = {} QMD (P3p prin RAM {}); profilul la fel; pierderea {:.6} si gradientul = pasul fara RAM, bit cu bit; norma {norm_ram:.4}",
        kinds
            .iter()
            .filter(|x| matches!(x, Q8Kind::Round { .. }))
            .count(),
        qo.len(),
        qmds.len(),
        mean(&rows_ram)
    );
}

// ---------------------------------------------------------------------------------------------------------------
// T341b — C-169 S2b (`docs/C-169_PAS_8BITI_PLAN.md` §28, session 328): one step of the mini model finished by
// `q8_train::finish_cols_t_v2` (v2's code at `Q8P.cols_t`, its QMDs with 4 608 B of shared memory) = the same step
// with v1, bit for bit. SIMULARE; nothing here reached a board.

#[test]
fn t341b_mini_step_cols_t_v2() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    use gpu_sim::cmdproc::Q8_COLS_T_V2_NEEDS;
    use nvidia_ga104::q8_step::{COLS_T, COLS_T_V2};
    use nvidia_rm570::regs::qmd_v03_00 as q;
    let mut a = mini_step1();
    let pa = q8_mini(&a);
    let mut za = a.zone.clone();
    let (qa, ka) = qt::finish(&mut za, ZONE, &a.list, &a.qmds, 0, &a.picks, &pa, Q8P).unwrap();
    let mut first = 0x7000u32;
    submit(&mut a.cp, &mut first, &za, &qa).unwrap();

    let mut b = mini_step1();
    b.cp.register_program_with_needs(COLS_T_V2.code, c_q8_cols_t, Q8_COLS_T_V2_NEEDS);
    assert!(COLS_T_V2.code.len() <= 0x1_0000);
    b.cp.mem.write(Q8P.cols_t, COLS_T_V2.code);
    let pb = q8_mini(&b);
    let mut zb = b.zone.clone();
    let (qb, kb) =
        qt::finish_cols_t_v2(&mut zb, ZONE, &b.list, &b.qmds, 0, &b.picks, &pb, Q8P).unwrap();
    assert_eq!((&qa, &ka), (&qb, &kb), "aceeasi lista de QMD-uri");
    // Only the shared-memory size of the q8_cols_t QMDs differs.
    let n = nvidia_rm570::QMD_SIZE;
    let mut v2_qmds = 0;
    for va in &qa {
        let at = (va - ZONE) as usize;
        if za[at..at + n] == zb[at..at + n] {
            continue;
        }
        let f = q::NVC6C0_QMDV03_00_SHARED_MEMORY_SIZE;
        assert_eq!(qmd_field(&za[at..at + n], f), 256);
        assert_eq!(qmd_field(&zb[at..at + n], f), 4608);
        v2_qmds += 1;
    }
    let want = ka
        .iter()
        .filter(|k| {
            matches!(k, Q8Kind::Weight { prog } | Q8Kind::Round { prog } if *prog == COLS_T.name)
        })
        .count();
    assert_eq!(v2_qmds, want, "exact QMD-urile lui q8_cols_t");
    let before = RUN_Q8[2].load(Ordering::SeqCst);
    let mut first = 0x7000u32;
    submit(&mut b.cp, &mut first, &zb, &qb).unwrap();
    assert_eq!(RUN_Q8[2].load(Ordering::SeqCst) - before, want);
    let la = a.cp.mem.read_f32s(a.plan.loss_rows, B * T).unwrap();
    let lb = b.cp.mem.read_f32s(b.plan.loss_rows, B * T).unwrap();
    assert_eq!(bits(&la), bits(&lb), "pierderile");
    let ga = a.cp.mem.read_f32s(a.plan.g, a.plan.n_params).unwrap();
    let gb = b.cp.mem.read_f32s(b.plan.g, b.plan.n_params).unwrap();
    assert_eq!(bits(&ga), bits(&gb), "gradientul");
    println!(
        "kt c341b SIMULARE: pasul mic cu q8_cols_t_v2: aceleasi {} QMD, {want} QMD-uri q8_cols_t cu 4 608 B de memorie comuna (in rest zona identica), pierderea {:.6} si gradientul = v1 bit cu bit",
        qa.len(),
        mean(&lb)
    );
}

// ---------------------------------------------------------------------------------------------------------------
// T342 — C-169 S4e (`docs/C-169_PAS_8BITI_PLAN.md` §30, session 329): the 8-bit step **over v10** — the tied head on
// `mm_tc_v10_nt` (`lnf` on `ln_fwd_h16`, one `f16_copy` of the token table) next to the 144 8-bit products, bound as
// `v10_step::finish` first, then `q8_train::finish` with the `f16_copy` passed through like a batch copy. CALCUL on
// #513, SIMULARE on the mini model; nothing here reached a board.

/// The two rewrites on `zone` (P3p packed for `list`, `n_in` batch copies in front of `qmds`): the head's v10 plan with
/// its f16 copies after the 8-bit area, `v10_step::finish`, then `q8_train::finish` on the list v10 returned.
#[allow(clippy::type_complexity)]
fn finish_q8_head(
    zone: &mut Vec<u8>,
    list: &[MixedLaunch],
    qmds: &[u64],
    n_in: usize,
    picks: &[Option<TcPick>],
    p: &qt::Plan,
    w: (u64, u64),
) -> (vs::V10Plan, Vec<u64>, Vec<V10Kind>, Vec<Q8Kind>) {
    let f16 = up_mib(p.base + p.bytes);
    let v = qt::plan_v10_head(list, p, w, f16).unwrap();
    let (q1, k10) = vs::finish(zone, ZONE, list, qmds, n_in, picks, &v, V10P).unwrap();
    let (q2, k8) = qt::finish(zone, ZONE, list, &q1, n_in + v.copies.len(), picks, p, Q8P).unwrap();
    (v, q2, k10, k8)
}

/// T342 V1–V4, CALCUL: #513 lot 2 and 6.
#[test]
fn t342_v1_v4_513() {
    use nvidia_rm570::regs::qmd_v03_00 as q;
    let mut lines = Vec::new();
    for (bsz, yh) in [(2usize, 1_572_864u64), (6, 4_718_592)] {
        let (plan, l) = list_513(bsz, true);
        let bytes = 4 * plan.n_params as u64;
        let w = (plan.w, bytes);
        let base = up_mib(VA + (1 << 30) + plan.bytes());
        let p = qt::plan(&l, w, (plan.g, bytes), base).unwrap();
        let (zone, qmds, picks) =
            pack_tiered_nt_filled(&l, Some(P8), V8R, Some(ALL9), P3P).unwrap();
        // V1: one head product (wide), lnf, the table; nothing left.
        let f16 = up_mib(p.base + p.bytes);
        let v = qt::plan_v10_head(&l, &p, w, f16).unwrap();
        assert_eq!(
            (v.mms.len(), v.lns.len(), v.copies.len(), v.left),
            (1, 1, 1, 0),
            "V1 lot {bsz}"
        );
        assert!(!v.mms[0].narrow, "V1: capul pe v10 lat");
        assert_eq!(l[v.mms[0].index].tag(), "inainte:logit");
        assert_eq!(l[v.lns[0].index].tag(), "inainte:ln-final");
        assert_eq!(v.copies[0].n, 16_384 * 768, "V1: tabelul simbolurilor");
        assert!(p.jobs.iter().all(|f| f.index != v.mms[0].index));
        assert_eq!(
            v.f16_bytes,
            2 * 16_384 * 768 + yh,
            "V1 lot {bsz}: copiile f16"
        );
        // V2: 820 + 1 QMDs; batch copies (none here), f16_copy, the 144 weight copies, the list.
        let mut z = zone.clone();
        let (_, qo, k10, k8) = finish_q8_head(&mut z, &l, &qmds, 0, &picks, &p, w);
        assert_eq!(qo.len(), 821, "V2 lot {bsz}");
        assert_eq!(k10.iter().filter(|k| **k == V10Kind::Copy).count(), 1);
        assert_eq!(k10[0], V10Kind::Copy, "V2: f16_copy primul");
        assert_eq!(k8[0], Q8Kind::Same);
        assert!(
            k8[1..145]
                .iter()
                .all(|k| matches!(k, Q8Kind::Weight { .. })),
            "V2: apoi cele 144 de copii de greutati"
        );
        let rest: Vec<u64> = qo[145..]
            .iter()
            .zip(&k8[145..])
            .filter(|(_, k)| !matches!(k, Q8Kind::Round { .. }))
            .map(|(q, _)| *q)
            .collect();
        assert_eq!(rest, qmds, "V2: lista P3p in ordinea ei");
        let aux10 = zone.len().div_ceil(256) * 256 + 2 * 0x900;
        assert_eq!(
            z.len(),
            aux10.div_ceil(256) * 256 + 995_328,
            "V2: zona creste cu 2 x 0x900 + 995 328"
        );
        // The head's QMD is v10's, lnf's is ln_fwd_h16's, at their old place.
        let hq = (qmds[v.mms[0].index] - ZONE) as usize;
        assert_eq!(
            qmd_field(
                &z[hq..hq + 0x100],
                q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER
            ),
            P10 & 0xffff_ffff
        );
        assert_eq!(
            step_fields(&z, hq),
            step_fields(&zone, hq),
            "V2: treapta capului"
        );
        let lq = (qmds[v.lns[0].index] - ZONE) as usize;
        assert_eq!(
            qmd_field(
                &z[lq..lq + 0x100],
                q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER
            ),
            PLNH & 0xffff_ffff
        );
        // V3: the profile.
        let pf = nvidia_ga104::train_profile::StepProfile::from_mixed(&l, &picks)
            .unwrap()
            .with_v10(&k10)
            .unwrap()
            .with_q8(&k8)
            .unwrap();
        assert_eq!(pf.launches(), 821, "V3 lot {bsz}");
        let mut pf = pf;
        pf.add_step(&vec![1; 821]).unwrap();
        let by = pf.by_prog();
        let n = |name: &str| by.iter().find(|g| g.name == name).map_or(0, |g| g.launches);
        assert_eq!(
            (
                n("mm_tc_v10_nt"),
                n("ln_fwd_h16"),
                n("ln_fwd_q8"),
                n("f16_copy"),
                n("mm_tc_v9_nt"),
                n("ln_fwd")
            ),
            (1, 1, 24, 1, 0, 0),
            "V3 lot {bsz}"
        );
        // V4: the refusals.
        assert!(
            qt::plan_v10_head(&l, &p, w, p.base).is_err(),
            "V4: peste zona pe 8 biti"
        );
        assert!(
            qt::plan_v10_head(&l, &p, w, p.base + p.bytes - 256).is_err(),
            "V4: capatul zonei pe 8 biti"
        );
        assert!(
            qt::plan_v10_head(&l, &p, w, plan.w).is_err(),
            "V4: peste greutati"
        );
        let mut p0 = p.clone();
        p0.jobs.clear();
        assert!(
            qt::plan_v10_head(&l, &p0, w, f16).is_err(),
            "V4: ln1 cerut de amandoua"
        );
        lines.push(format!(
            "lot {bsz}: 1 cap (v10 lat) + lnf + tabelul, copiile f16 {} B, {} QMD (P3p {}), zona +{} B",
            v.f16_bytes,
            qo.len(),
            qmds.len(),
            z.len() - zone.len()
        ));
    }
    println!(
        "kt c342 V1-V4 CALCUL: {}; profilul 821 = QMD-urile (1 mm_tc_v10_nt, 1 ln_fwd_h16, 24 ln_fwd_q8, 1 f16_copy, 0 mm_tc_v9_nt); refuzurile ies",
        lines.join("; ")
    );
}

/// The simulated board on 5 steps: the 8-bit step (T339's `sim_run(true)`) with the head on v10 on top.
fn sim_run_q8_head() -> (Run8, usize, [usize; 3]) {
    let (inputs, targets) = batch();
    let params = initial();
    let plan = plan_mini(&inputs, true);
    let mut cp = board_q8();
    for (va, b) in plan.uploads(&params, &inputs, &targets).unwrap() {
        cp.mem.write(va, &b);
    }
    for (va, b) in plan.mixed_uploads(scale()).unwrap() {
        cp.mem.write(va, &b);
    }
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let mut first = 0x7000u32;
    let mut run = Run8 {
        losses: Vec::new(),
        grad1: Vec::new(),
        after: Vec::new(),
    };
    let mut launches = 0;
    let mut per = [0usize; 3];
    for step in 1..=STEPS {
        let list = plan
            .step_mixed(Recipe::AdamW513, &opt, step, scale())
            .unwrap();
        let list =
            ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(list).unwrap()).unwrap())
                .unwrap();
        let (zone, qmds, picks) =
            pack_tiered_nt_filled(&list, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
        let bytes = 4 * plan.n_params as u64;
        let base = up_mib(HEAP + plan.bytes());
        let p = qt::plan(&list, (plan.w, bytes), (plan.g, bytes), base).unwrap();
        let mut z = zone.clone();
        let (_, qo, k10, _) = finish_q8_head(&mut z, &list, &qmds, 0, &picks, &p, (plan.w, bytes));
        launches = qo.len();
        per = [
            k10.iter()
                .filter(|k| **k == V10Kind::V10 { narrow: false })
                .count(),
            k10.iter().filter(|k| **k == V10Kind::LnH16).count(),
            k10.iter().filter(|k| **k == V10Kind::Copy).count(),
        ];
        submit(&mut cp, &mut first, &z, &qo).unwrap_or_else(|e| panic!("pasul {step}: {e}"));
        let rows = cp.mem.read_f32s(plan.loss_rows, B * T).unwrap();
        run.losses.push(ts::Outcome::mean_loss(&rows) as f64);
        if step == 1 {
            let inv = 1.0 / scale();
            let g = cp.mem.read_f32s(plan.g, plan.n_params).unwrap();
            let g: Vec<f32> = g.iter().map(|x| x * inv).collect();
            run.grad1 = plan.unflat(&g).unwrap();
        }
    }
    run.after = plan
        .unflat(&cp.mem.read_f32s(plan.w, plan.n_params).unwrap())
        .unwrap();
    (run, launches, per)
}

/// T342 V5, SIMULARE: the mini model, 5 steps — the 8-bit step with the head on v10 = the 8-bit step, bit for bit
/// (losses, step-1 gradient, weights after 5 steps); the three v10 programs ran once per step. Then one step through
/// RAM with the head = the same step without RAM, bit for bit.
#[test]
fn t342_v5_mini_q8_over_v10() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (a, na) = sim_run(true);
    let before = [&RUN_V10, &RUN_V10N, &RUN_LNH, &RUN_FC].map(|c| c.load(Ordering::SeqCst));
    let (b, nb, per) = sim_run_q8_head();
    let after = [&RUN_V10, &RUN_V10N, &RUN_LNH, &RUN_FC].map(|c| c.load(Ordering::SeqCst));
    let ran: Vec<usize> = after.iter().zip(before).map(|(x, y)| x - y).collect();
    let s = STEPS as usize;
    assert_eq!(per, [1, 1, 1], "V5: un cap, un lnf, o copie pe pas");
    assert_eq!(
        ran,
        vec![s, 0, s, s],
        "V5: modelul placii a rulat v10 / ln_fwd_h16 / f16_copy"
    );
    assert_eq!(nb, na + 1, "V5: o lansare in plus pe pas");
    let lb = |r: &Run8| r.losses.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(lb(&a), lb(&b), "V5: pierderile");
    for (x, y) in a.grad1.iter().zip(&b.grad1) {
        assert_eq!(bits(x), bits(y), "V5: gradientul pasului 1");
    }
    for (x, y) in a.after.iter().zip(&b.after) {
        assert_eq!(bits(x), bits(y), "V5: greutatile dupa 5 pasi");
    }

    // Through RAM, one step: the RAM packer's zone, the batch copies first, then f16_copy, then the 8-bit work.
    use nvidia_ga104::batch_ram as br;
    let (inputs, targets) = batch();
    let params = initial();
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let plan = plan_mini(&inputs, true).resident().unwrap();
    let rv = br::via_ram(&plan, &inputs, &targets, STAGE340).unwrap();
    let ml = plan.step_mixed(Recipe::AdamW513, &opt, 1, scale()).unwrap();
    let ml =
        ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(ml).unwrap()).unwrap()).unwrap();
    let (zone, qmds, picks) = br::pack_mixed_fast_via_ram_attn14_tiered_nt_filled(
        &ml,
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
        P3P,
        COPY340,
        ZONE,
        &rv,
    )
    .unwrap();
    let (n_in, n_out) = (rv.copies_in.len(), rv.copies_out.len());
    let bytes = 4 * plan.n_params as u64;
    let base = up_mib(HEAP + plan.bytes());
    let p = qt::plan(&ml, (plan.w, bytes), (plan.g, bytes), base).unwrap();
    let mut z = zone.clone();
    let (_, qo, k10, k8) = finish_q8_head(&mut z, &ml, &qmds, n_in, &picks, &p, (plan.w, bytes));
    assert_eq!(
        &qo[..n_in],
        &qmds[..n_in],
        "V5 RAM: copiile lotului primele"
    );
    assert_eq!(k10[n_in], V10Kind::Copy, "V5 RAM: apoi f16_copy");
    assert!(
        matches!(k8[n_in + 1], Q8Kind::Weight { .. }),
        "V5 RAM: apoi copiile greutatilor"
    );
    assert_eq!(&qo[qo.len() - n_out..], &qmds[qmds.len() - n_out..]);
    let pr = nvidia_ga104::train_profile::StepProfile::from_mixed(&ml, &picks)
        .unwrap()
        .with_copies(n_in, n_out)
        .unwrap()
        .with_v10(&k10)
        .unwrap()
        .with_q8(&k8)
        .unwrap();
    assert_eq!(pr.launches(), qo.len(), "V5 RAM: profilul");
    let mut cp = board_q8();
    cp.register_program(
        nvidia_ga104::transfer::COPY_B128,
        gpu_sim::cmdproc::copy_b128_on_cpu,
    );
    cp.mem.write(COPY340, nvidia_ga104::transfer::COPY_B128);
    for (va, bb) in plan.uploads(&params, &inputs, &targets).unwrap() {
        cp.mem.write(va, &bb);
    }
    for (va, bb) in plan.mixed_uploads(scale()).unwrap() {
        cp.mem.write(va, &bb);
    }
    cp.mem.write(STAGE340, &rv.staging);
    let mut first = 0x7000u32;
    submit(&mut cp, &mut first, &z, &qo).unwrap();
    let mut staged = vec![0u8; rv.staging.len()];
    cp.mem.read(STAGE340, &mut staged).unwrap();
    let (rows_ram, _) = br::results(&staged, &rv).unwrap();
    let g_ram = cp.mem.read_f32s(plan.g, plan.n_params).unwrap();

    let mut m = mini_step1();
    let pm = q8_mini(&m);
    let bytes_m = 4 * m.plan.n_params as u64;
    let mut zm = m.zone.clone();
    let (_, qm, _, _) = finish_q8_head(
        &mut zm,
        &m.list,
        &m.qmds,
        0,
        &m.picks,
        &pm,
        (m.plan.w, bytes_m),
    );
    let mut first = 0x7000u32;
    submit(&mut m.cp, &mut first, &zm, &qm).unwrap();
    let rows = m.cp.mem.read_f32s(m.plan.loss_rows, B * T).unwrap();
    let g = m.cp.mem.read_f32s(m.plan.g, m.plan.n_params).unwrap();
    assert_eq!(
        bits(&rows_ram),
        bits(&rows),
        "V5 RAM: pierderile pe randuri"
    );
    assert_eq!(bits(&g_ram), bits(&g), "V5 RAM: gradientul");
    println!(
        "kt c342 V5 SIMULARE: modelul mic, 5 pasi pe 8 biti + capul pe v10 ({nb} lansari / pas, pe 8 biti {na}) = pasul pe 8 biti bit cu bit (pierderi [{}], gradientul pasului 1, greutatile); pe pas 1 mm_tc_v10_nt + 1 ln_fwd_h16 + 1 f16_copy; prin RAM {} QMD (copiile lotului, f16_copy, copiile greutatilor), pierderea {:.6} si gradientul = fara RAM bit cu bit",
        b.losses
            .iter()
            .map(|x| format!("{x:.5}"))
            .collect::<Vec<_>>()
            .join(" "),
        qo.len(),
        mean(&rows_ram)
    );
}

// --- T343 (session 331, `docs/C-168_V10_F16_PROPUNERE.md` §20, C-168 v10 F4c-a): the tied head's backward
// (`inapoi:cap-dW` / `cap-dX`) on `mm_tc_v10_tn` / `mm_tc_v10n_nn_t2` over the F3b step, `dlogits` copied to f16 by
// one `f16_copy` after xent — `nvidia_ga104::v10_head`. CALCUL + SIMULARE; nothing here reached a board.

use nvidia_ga104::v10_head::{self as vh, HeadKind, HeadPrograms};

const PTN: u64 = PROGS + 0x1_0000 * 130;
const PNN: u64 = PROGS + 0x1_0000 * 131;
const _: () = assert!(PNN + 0x1_0000 <= HEAP);
const HP: HeadPrograms = HeadPrograms {
    v10_tn: PTN,
    v10n_nn: PNN,
    f16_copy: PFC,
};

static RUN_TN: AtomicUsize = AtomicUsize::new(0);
static RUN_NN: AtomicUsize = AtomicUsize::new(0);

fn c_tn(l: &mut gpu_sim::cmdproc::Launch<'_>) -> gpu_core::error::GpuResult<()> {
    RUN_TN.fetch_add(1, Ordering::SeqCst);
    gpu_sim::cmdproc::mm_tc_v10_tn_on_cpu(l)
}
fn c_nn(l: &mut gpu_sim::cmdproc::Launch<'_>) -> gpu_core::error::GpuResult<()> {
    RUN_NN.fetch_add(1, Ordering::SeqCst);
    gpu_sim::cmdproc::mm_tc_v10n_nn_on_cpu(l)
}

/// [`board_v10`] + the two F4a programs of the head at [`HP`].
fn board_head() -> CommandProcessor {
    use gpu_sim::cmdproc::{MM_TC_V10_DXDW_NEEDS, MM_TC_V10N_DXDW_NEEDS};
    use nvidia_ga104::mm_tc_v10 as v10;
    let mut cp = board_v10();
    cp.register_program_with_needs(v10::V10_TN.code, c_tn, MM_TC_V10_DXDW_NEEDS);
    cp.register_program_with_needs(v10::V10N_NN.code, c_nn, MM_TC_V10N_DXDW_NEEDS);
    cp.mem.write(PTN, v10::V10_TN.code);
    cp.mem.write(PNN, v10::V10N_NN.code);
    cp
}

/// T343 N1 + N2 + N5, CALCUL: #513 lot 2 / 6 over the F3b zone: 2 jobs (cap-dW on v10_tn, cap-dX on v10n_nn) and one
/// copy of `dlogits` (32 / 96 MiB), B from the v10 plan's copies; only the 2 cbufs (a, b) and 2 QMDs change, the copy is
/// inserted right after xent, the step fields are kept; the profile has as many names as QMDs. `dx = false`: 1 job.
#[test]
fn t343_n1_n2_n5_513() {
    use nvidia_rm570::regs::qmd_v03_00 as q;
    let mut lines = Vec::new();
    for (bsz, mib) in [(2usize, 32u64), (6, 96)] {
        let (plan, l) = list_513(bsz, true);
        let w = (plan.w, 4 * plan.n_params as u64);
        let base = up_mib(VA + (1 << 30) + plan.bytes());
        let v = vs::plan(&l, w, base, vs::narrow_os535).unwrap();
        let hbase = base + v.f16_bytes;
        let h = vh::plan(&l, &v, hbase, true).unwrap();
        assert_eq!(h.jobs.len(), 2, "N1 lot {bsz}");
        assert_eq!(l[h.xent].tag(), "eroarea");
        assert_eq!(l[h.jobs[0].index].tag(), vh::TAG_DW);
        assert_eq!(l[h.jobs[1].index].tag(), vh::TAG_DX);
        assert_eq!(h.f16_bytes, mib << 20, "N1 lot {bsz}: memoria copiei dY");
        assert_eq!(u64::from(h.copy.n) * 2, mib << 20);
        let lnf = v
            .lns
            .iter()
            .find(|j| l[j.index].tag() == "inainte:ln-final")
            .unwrap();
        assert_eq!(h.jobs[0].args.b, lnf.args.yh, "N1: B al lui cap-dW = yh");
        assert!(
            v.copies.iter().any(|c| c.dst == h.jobs[1].args.b),
            "N1: B al lui cap-dX = copia tabelului"
        );
        let h1 = vh::plan(&l, &v, hbase, false).unwrap();
        assert_eq!(h1.jobs.len(), 1, "N1: doar dW");
        let (zone, qmds, picks) =
            pack_tiered_nt_filled(&l, Some(P8), V8R, Some(ALL9), P3P).unwrap();
        let (pw, px) = (picks[h.jobs[0].index], picks[h.jobs[1].index]);
        let mut z = zone.clone();
        let (qv, kv) = vs::finish(&mut z, ZONE, &l, &qmds, 0, &picks, &v, V10P).unwrap();
        let first = qv.len() - l.len();
        let mut zh = z.clone();
        let (qh, kh) = vh::finish(&mut zh, ZONE, &l, &qv, first, &picks, &h, HP).unwrap();
        assert_eq!(qh.len(), qv.len() + 1, "N2: o lansare in plus");
        let cut = first + h.xent + 1;
        assert_eq!(&qh[..cut], &qv[..cut]);
        assert_eq!(&qh[cut + 1..], &qv[cut..], "N2: copia dupa xent");
        assert_eq!(kh[cut], HeadKind::Copy);
        assert_eq!(kh.iter().filter(|k| **k == HeadKind::Dw).count(), 1);
        assert_eq!(kh.iter().filter(|k| **k == HeadKind::Dx).count(), 1);
        assert_eq!(zh.len(), z.len().div_ceil(256) * 256 + h.aux_bytes());
        let mut may = vec![false; z.len()];
        for j in &h.jobs {
            let at = (qv[first + j.index] - ZONE) as usize;
            for b in &mut may[at - 0x800 + 0x700..at - 0x800 + 0x710] {
                *b = true;
            }
            for b in &mut may[at..at + 0x100] {
                *b = true;
            }
        }
        let changed = (0..z.len()).filter(|i| zh[*i] != z[*i]).count();
        for i in 0..z.len() {
            assert!(
                may[i] || zh[i] == z[i],
                "N2 lot {bsz}: octetul {i:#x} schimbat"
            );
        }
        for va in &qv {
            assert_eq!(
                step_fields(&zh, (va - ZONE) as usize),
                step_fields(&z, (va - ZONE) as usize),
                "N2: treapta pastrata"
            );
        }
        let cq = &zh[(qh[cut] - ZONE) as usize..][..0x100];
        assert_eq!(
            qmd_field(cq, q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER),
            PFC & 0xffff_ffff
        );
        for (j, p) in h.jobs.iter().zip([PTN, PNN]) {
            let qq = &zh[(qv[first + j.index] - ZONE) as usize..][..0x100];
            assert_eq!(
                qmd_field(qq, q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER),
                p & 0xffff_ffff
            );
        }
        // N5: the profile.
        let pv = nvidia_ga104::train_profile::StepProfile::from_mixed(&l, &picks)
            .unwrap()
            .with_v10(&kv)
            .unwrap()
            .with_v10_head(&kh)
            .unwrap();
        assert_eq!(
            pv.launches(),
            qh.len(),
            "N5 lot {bsz}: profilul = QMD-urile"
        );
        lines.push(format!(
            "lot {bsz}: cap-dW {pw:?} -> v10_tn, cap-dX {px:?} -> v10n_nn, copia dY {} MiB, {} lansari / pas (F3b {}), {changed} octeti schimbati in zona F3b + {} adaugati",
            h.f16_bytes >> 20,
            qh.len(),
            qv.len(),
            zh.len() - z.len()
        ));
    }
    println!("kt c343 N1/N2/N5 CALCUL: {}", lines.join("; "));
}

/// The mini model, 5 fast mixed steps packed as P3p, finished by `v10_step`, then (with `head = Some(dx)`) by
/// `v10_head`.
fn run_p3p_head(head: Option<bool>) -> (Out, Vec<HeadKind>) {
    let (inputs, targets) = batch();
    let params = initial();
    let plan = plan_mini(&inputs, true);
    let mut cp = board_head();
    for (va, b) in plan.uploads(&params, &inputs, &targets).unwrap() {
        cp.mem.write(va, &b);
    }
    for (va, b) in plan.mixed_uploads(scale()).unwrap() {
        cp.mem.write(va, &b);
    }
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let w = (plan.w, 4 * plan.n_params as u64);
    let base = up_mib(HEAP + plan.bytes());
    let mut first = 0x7000u32;
    let mut out = Out {
        losses: Vec::new(),
        grad1: Vec::new(),
        weights: Vec::new(),
        picks: Vec::new(),
        launches: 0,
    };
    let mut kinds = Vec::new();
    for step_no in 1..=STEPS {
        let list = plan
            .step_mixed(Recipe::AdamW513, &opt, step_no, scale())
            .unwrap();
        let list =
            ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(list).unwrap()).unwrap())
                .unwrap();
        let (mut zone, qmds, picks) =
            pack_tiered_nt_filled(&list, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
        let v = vs::plan(&list, w, base, vs::narrow_os535).unwrap();
        let (mut q, _) = vs::finish(&mut zone, ZONE, &list, &qmds, 0, &picks, &v, V10P).unwrap();
        if let Some(dx) = head {
            let h = vh::plan(&list, &v, up_mib(base + v.f16_bytes), dx).unwrap();
            let first_i = q.len() - list.len();
            let (q2, k) = vh::finish(&mut zone, ZONE, &list, &q, first_i, &picks, &h, HP).unwrap();
            q = q2;
            kinds = k;
        }
        out.picks = picks;
        out.launches = q.len();
        submit(&mut cp, &mut first, &zone, &q).unwrap();
        out.losses
            .push(cp.mem.read_f32s(plan.loss_rows, B * T).unwrap());
        if step_no == 1 {
            out.grad1 = cp.mem.read_f32s(plan.g, plan.n_params).unwrap();
        }
    }
    out.weights = cp.mem.read_f32s(plan.w, plan.n_params).unwrap();
    (out, kinds)
}

/// T343 N3, SIMULARE: the mini model, 5 steps: F3b + the head on v10 (with and without cap-dX) = F3b **bit for bit**
/// (losses, step-1 gradients, final weights); the simulated board ran v10_tn / v10n_nn once per step each. The dY
/// copy starts as zeros, so a copy sent late (or not at all) would change the bits.
#[test]
fn t343_n3_mini_same_bits() {
    // The f16_copy counter (`RUN_FC`) is shared with T331 J3 / T342 V5: one at a time.
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (a, _) = run_p3p_head(None);
    let mut lines = Vec::new();
    for dx in [true, false] {
        let before = [&RUN_TN, &RUN_NN, &RUN_FC].map(|c| c.load(Ordering::SeqCst));
        let (c, kinds) = run_p3p_head(Some(dx));
        let after = [&RUN_TN, &RUN_NN, &RUN_FC].map(|c| c.load(Ordering::SeqCst));
        same(
            &a,
            &c,
            if dx {
                "F3b + cap (dW, dX)"
            } else {
                "F3b + cap (dW)"
            },
        );
        let ran: Vec<usize> = after.iter().zip(before).map(|(x, y)| x - y).collect();
        let n = |k: HeadKind| kinds.iter().filter(|x| **x == k).count();
        assert_eq!(
            (n(HeadKind::Dw), n(HeadKind::Dx), n(HeadKind::Copy)),
            (1, usize::from(dx), 1)
        );
        assert_eq!(ran[0], STEPS as usize, "N3: v10_tn o data pe pas");
        assert_eq!(ran[1], if dx { STEPS as usize } else { 0 }, "N3: v10n_nn");
        assert_eq!(c.launches, a.launches + 1, "N3: o lansare in plus pe pas");
        lines.push(format!(
            "dx={dx}: {} lansari / pas (F3b {}), v10_tn {} + v10n_nn {} rulate, f16_copy {} in 5 pasi",
            c.launches, a.launches, ran[0], ran[1], ran[2]
        ));
    }
    println!(
        "kt c343 N3 SIMULARE: modelul mic, 5 pasi F3b + capul pe v10 = F3b bit cu bit (pierderi, gradientul pasului 1, greutatile); {}",
        lines.join("; ")
    );
}

/// T343 N4: refusals leave the zone as it was; plans without xent / with B not in the v10 plan are refused.
#[test]
fn t343_n4_refusals() {
    let (inputs, _) = batch();
    let plan = plan_mini(&inputs, true);
    let opt = AdamW::new(&initial(), LR, 0.9, 0.999, 1e-8, 0.1);
    let l = plan.step_mixed(Recipe::AdamW513, &opt, 1, scale()).unwrap();
    let l = ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(l).unwrap()).unwrap()).unwrap();
    let w = (plan.w, 4 * plan.n_params as u64);
    let base = up_mib(HEAP + plan.bytes());
    let v = vs::plan(&l, w, base, vs::narrow_os535).unwrap();
    let hb = up_mib(base + v.f16_bytes);
    let h = vh::plan(&l, &v, hb, true).unwrap();
    let mut refused = 0;
    // plan: unaligned base, base over a v10 copy, a v10 plan without lnf / the table's copy, no xent.
    assert!(vh::plan(&l, &v, hb + 16, true).is_err());
    assert!(vh::plan(&l, &v, base, true).is_err());
    let mut v_no_ln = v.clone();
    v_no_ln
        .lns
        .retain(|j| l[j.index].tag() != "inainte:ln-final");
    assert!(vh::plan(&l, &v_no_ln, hb, true).is_err());
    let mut v_no_tab = v.clone();
    let tab = h.jobs[1].args.b;
    v_no_tab.copies.retain(|c| c.dst != tab);
    assert!(vh::plan(&l, &v_no_tab, hb, true).is_err());
    assert!(
        vh::plan(&l, &v_no_tab, hb, false).is_ok(),
        "doar dW nu cere tabelul"
    );
    let no_xent: Vec<MixedLaunch> = l.iter().filter(|x| x.tag() != "eroarea").cloned().collect();
    assert!(vh::plan(&no_xent, &v, hb, true).is_err());
    refused += 6;
    // finish: refused before the zone is touched.
    let (zone0, qmds, picks) =
        pack_tiered_nt_filled(&l, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
    let mut zone = zone0.clone();
    let (qv, _) = vs::finish(&mut zone, ZONE, &l, &qmds, 0, &picks, &v, V10P).unwrap();
    let first = qv.len() - l.len();
    let try_finish =
        |picks: &[Option<TcPick>], qv: &[u64], h: &vh::HeadPlan, p: HeadPrograms, first: usize| {
            let mut z = zone.clone();
            let r = vh::finish(&mut z, ZONE, &l, qv, first, picks, h, p);
            assert_eq!(z, zone, "N4: zona neatinsa");
            r.is_err()
        };
    let mut bad = picks.clone();
    bad[h.jobs[0].index] = Some(TcPick::V8n);
    assert!(
        try_finish(&bad, &qv, &h, HP, first),
        "cap-dW pe alt program"
    );
    let mut bad = picks.clone();
    bad[h.jobs[1].index] = Some(TcPick::V9Tn);
    assert!(
        try_finish(&bad, &qv, &h, HP, first),
        "cap-dX pe alt program"
    );
    let mut p0 = HP;
    p0.v10n_nn = 0;
    assert!(try_finish(&picks, &qv, &h, p0, first), "program lipsa");
    let mut p1 = HP;
    p1.v10_tn += 16;
    assert!(try_finish(&picks, &qv, &h, p1, first), "program nealiniat");
    let mut hx = h.clone();
    hx.xent += 1;
    assert!(try_finish(&picks, &qv, &hx, HP, first), "xent mutat");
    let mut hj = h.clone();
    hj.jobs[0].args.m += 128;
    assert!(try_finish(&picks, &qv, &hj, HP, first), "alta forma");
    let mut q_out = qv.clone();
    q_out[first + h.jobs[0].index] = ZONE + 0x10_0000_0000;
    assert!(
        try_finish(&picks, &q_out, &h, HP, first),
        "QMD in afara zonei"
    );
    assert!(
        try_finish(&picks, &qv, &h, HP, first + 1),
        "alt inceput al listei"
    );
    refused += 8;
    println!("kt c343 N4: {refused} refuzuri, zona neatinsa la fiecare");
}

// --- T344 (session 332, `docs/C-168_V10_F16_PROPUNERE.md` §22, C-168 v10 F3d): `opt:pas` on `opt_step_h16` (it writes
// the f16 copies of the weights), the 13 `f16_copy` of F3b out of the step and sent once at start-up —
// `nvidia_ga104::v10_opt`. CALCUL + SIMULARE; nothing here reached a board.

use nvidia_ga104::v10_opt::{self as vo, OptKind};

const POH: u64 = PROGS + 0x1_0000 * 132;
const _: () = assert!(POH + 0x1_0000 <= HEAP);

static RUN_OH: AtomicUsize = AtomicUsize::new(0);

fn c_oh(l: &mut gpu_sim::cmdproc::Launch<'_>) -> gpu_core::error::GpuResult<()> {
    RUN_OH.fetch_add(1, Ordering::SeqCst);
    gpu_sim::cmdproc::opt_step_h16_on_cpu(l)
}

/// [`board_head`] + `opt_step_h16` at [`POH`].
fn board_opt() -> CommandProcessor {
    use nvidia_ga104::opt_step_h16 as oh;
    let mut cp = board_head();
    cp.register_program(oh::OPT_STEP_H16, c_oh);
    cp.mem.write(POH, oh::OPT_STEP_H16);
    // T356 (F3e): opt_step_h16_v2 next to it
    cp.register_program(nvidia_ga104::opt_step_h16_v2::OPT_STEP_H16_V2, c_oh2);
    cp.mem
        .write(POH2, nvidia_ga104::opt_step_h16_v2::OPT_STEP_H16_V2);
    cp
}

/// T344 O1 + O2 + O5, CALCUL: on #513 lot 2 and lot 6, over F3b and over F3b + the head (F4c): one `opt:pas` over the
/// whole buffer, a table of 13 entries; the zone = the F3b one except ≤ 12 bytes of the `opt:pas` cbuf (0x78..0x84) and
/// the program address of its QMD, + 256 B; the step list = the F3b one without the 13 copies (425 → 412, 426 → 413);
/// the start-up list = the 13 copies; every SM step kept; the profile has as many names as the step's QMDs.
#[test]
fn t344_o1_o2_o5_513() {
    use nvidia_ga104::opt_step_h16 as oh;
    use nvidia_ga104::train_profile::StepProfile;
    use nvidia_rm570::regs::qmd_v03_00 as q;
    let mut lines = Vec::new();
    for bsz in [2usize, 6] {
        let (plan, l) = list_513(bsz, true);
        let w = (plan.w, 4 * plan.n_params as u64);
        let base = up_mib(VA + (1 << 30) + plan.bytes());
        let v = vs::plan(&l, w, base, vs::narrow_os535).unwrap();
        let o = vo::plan(&l, &v, w).unwrap();
        // O1
        assert_eq!(l[o.index].tag(), "opt:pas");
        assert_eq!(o.step.n as usize, plan.n_params);
        assert_eq!(o.entries.len(), 13, "O1 lot {bsz}");
        assert_eq!(oh::table_bytes(&o.entries).len(), 208);
        assert_eq!(
            o.entries,
            oh::entries_from_copies(plan.w, o.step.n, &v.copies).unwrap(),
            "O1: tabelul = T335e"
        );
        let (zone, qmds, picks) =
            pack_tiered_nt_filled(&l, Some(P8), V8R, Some(ALL9), P3P).unwrap();
        let mut z = zone.clone();
        let (qv, kv) = vs::finish(&mut z, ZONE, &l, &qmds, 0, &picks, &v, V10P).unwrap();
        for head in [false, true] {
            let (mut zb, qb, kh) = if head {
                let h = vh::plan(&l, &v, up_mib(base + v.f16_bytes), true).unwrap();
                let mut zh = z.clone();
                let first = qv.len() - l.len();
                let (qh, kh) = vh::finish(&mut zh, ZONE, &l, &qv, first, &picks, &h, HP).unwrap();
                (zh, qh, Some(kh))
            } else {
                (z.clone(), qv.clone(), None)
            };
            let before = zb.clone();
            let out = vo::finish(&mut zb, ZONE, &l, &qmds, 0, &qb, &o, &v, POH).unwrap();
            // O2: the lists
            assert_eq!(out.startup, &qb[..13], "O2: pornirea = cele 13 copii");
            assert_eq!(out.step.len(), qb.len() - 13);
            assert_eq!(&out.step[..], &qb[13..]);
            assert_eq!(
                out.step.len(),
                qmds.len() + usize::from(head),
                "O2: = P3p (+ capul)"
            );
            assert_eq!(out.kinds.len(), qb.len());
            assert_eq!(
                out.kinds.iter().filter(|k| **k == OptKind::OptH16).count(),
                1
            );
            // O2: the bytes that may change
            let qo = (qmds[o.index] - ZONE) as usize;
            assert_eq!(zb.len(), before.len().div_ceil(256) * 256 + 256);
            let changed: Vec<usize> = (0..before.len()).filter(|i| zb[*i] != before[*i]).collect();
            let in_cb = changed
                .iter()
                .filter(|i| (qo - 0x100 + 0x78..qo - 0x100 + 0x84).contains(*i))
                .count();
            let in_q = changed
                .iter()
                .filter(|i| (qo..qo + 0x100).contains(*i))
                .count();
            assert_eq!(
                in_cb + in_q,
                changed.len(),
                "O2 lot {bsz}: alti octeti schimbati"
            );
            assert!(in_cb <= 12 && in_q <= 8);
            let qq = &zb[qo..][..0x100];
            assert_eq!(
                qmd_field(qq, q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER),
                POH & 0xffff_ffff
            );
            for va in &qb {
                let at = (va - ZONE) as usize;
                assert_eq!(
                    step_fields(&zb, at),
                    step_fields(&before, at),
                    "O2: treapta"
                );
            }
            let tab = ZONE + before.len().div_ceil(256) as u64 * 256;
            let cb = &zb[qo - 0x100..qo];
            assert_eq!(&cb[0x78..0x80], &tab.to_le_bytes());
            assert_eq!(&cb[0x80..0x84], &13u32.to_le_bytes());
            let at = (tab - ZONE) as usize;
            assert_eq!(&zb[at..at + 208], &oh::table_bytes(&o.entries)[..]);
            // O5: the profile
            let mut pr = StepProfile::from_mixed(&l, &picks)
                .unwrap()
                .with_v10(&kv)
                .unwrap();
            if let Some(kh) = &kh {
                pr = pr.with_v10_head(kh).unwrap();
            }
            let pr = pr.with_v10_opt(&out.kinds).unwrap();
            assert_eq!(pr.launches(), out.step.len(), "O5 lot {bsz}");
            let progs = {
                let mut p = pr.clone();
                p.add_step(&vec![1; out.step.len()]).unwrap();
                p.by_prog()
            };
            let cnt = |n: &str| progs.iter().find(|g| g.name == n).map_or(0, |g| g.launches);
            assert_eq!(
                (cnt("opt_step_h16") as usize, cnt("opt_step") as usize),
                (1, 0)
            );
            assert_eq!(
                cnt("f16_copy") as usize,
                usize::from(head),
                "O5: doar copia dY in pas"
            );
            lines.push(format!(
                "lot {bsz}{}: {} lansari / pas (F3b {}), pornire {}, {} octeti schimbati (cbuf {in_cb}, QMD {in_q}) + {} adaugati",
                if head { " + cap" } else { "" },
                out.step.len(),
                qb.len(),
                out.startup.len(),
                changed.len(),
                zb.len() - before.len()
            ));
        }
    }
    println!("kt c344 O1/O2/O5 CALCUL: {}", lines.join("; "));
}

/// The mini model, 5 fast mixed steps: F3b (+ the head when `head`), then (with `opt`) finished by `v10_opt`; the
/// start-up list is sent once before step 1 unless `startup` is false (the negative control).
fn run_f3d(opt: bool, head: bool, startup: bool) -> Out {
    run_f3d_any(opt, head, startup, false)
}

/// [`run_f3d`]; with `v2` the step is finished by `v10_opt::finish_v2` (`opt_step_h16_v2`, T356).
fn run_f3d_any(opt: bool, head: bool, startup: bool, v2: bool) -> Out {
    let (inputs, targets) = batch();
    let params = initial();
    let plan = plan_mini(&inputs, true);
    let mut cp = board_opt();
    for (va, b) in plan.uploads(&params, &inputs, &targets).unwrap() {
        cp.mem.write(va, &b);
    }
    for (va, b) in plan.mixed_uploads(scale()).unwrap() {
        cp.mem.write(va, &b);
    }
    let opt_w = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let w = (plan.w, 4 * plan.n_params as u64);
    let base = up_mib(HEAP + plan.bytes());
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
            .step_mixed(Recipe::AdamW513, &opt_w, step_no, scale())
            .unwrap();
        let list =
            ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(list).unwrap()).unwrap())
                .unwrap();
        let (mut zone, qmds, picks) =
            pack_tiered_nt_filled(&list, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
        let v = vs::plan(&list, w, base, vs::narrow_os535).unwrap();
        let (mut q, _) = vs::finish(&mut zone, ZONE, &list, &qmds, 0, &picks, &v, V10P).unwrap();
        if head {
            let h = vh::plan(&list, &v, up_mib(base + v.f16_bytes), true).unwrap();
            let first_i = q.len() - list.len();
            q = vh::finish(&mut zone, ZONE, &list, &q, first_i, &picks, &h, HP)
                .unwrap()
                .0;
        }
        if opt {
            let o = vo::plan(&list, &v, w).unwrap();
            let r = if v2 {
                vo::finish_v2(&mut zone, ZONE, &list, &qmds, 0, &q, &o, &v, POH2).unwrap()
            } else {
                vo::finish(&mut zone, ZONE, &list, &qmds, 0, &q, &o, &v, POH).unwrap()
            };
            if step_no == 1 {
                if startup {
                    submit(&mut cp, &mut first, &zone, &r.startup).unwrap();
                } else {
                    // the simulated memory is unmapped until written: the copies start as zeros
                    cp.mem.write(base, &vec![0u8; v.f16_bytes as usize]);
                }
            }
            q = r.step;
        }
        out.picks = picks;
        out.launches = q.len();
        submit(&mut cp, &mut first, &zone, &q).unwrap();
        out.losses
            .push(cp.mem.read_f32s(plan.loss_rows, B * T).unwrap());
        if step_no == 1 {
            out.grad1 = cp.mem.read_f32s(plan.g, plan.n_params).unwrap();
        }
    }
    out.weights = cp.mem.read_f32s(plan.w, plan.n_params).unwrap();
    out
}

/// T344 O3, SIMULARE: the mini model, 5 steps: F3d = F3b **bit for bit** (losses, step-1 gradients, final weights),
/// also over the head (F4c); `f16_copy` of the weights ran only at start-up, `opt_step_h16` once per step. Negative
/// control: without the start-up list the copies start as zeros and step 1's loss changes.
#[test]
fn t344_o3_mini_same_bits() {
    // The f16_copy counter (`RUN_FC`) is shared with T331 J3 / T342 V5 / T343 N3: one at a time.
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mut lines = Vec::new();
    for head in [false, true] {
        let a = run_f3d(false, head, true);
        let before = [&RUN_FC, &RUN_OH].map(|c| c.load(Ordering::SeqCst));
        let c = run_f3d(true, head, true);
        let after = [&RUN_FC, &RUN_OH].map(|c| c.load(Ordering::SeqCst));
        same(
            &a,
            &c,
            if head {
                "F3d + cap = F3b + cap"
            } else {
                "F3d = F3b"
            },
        );
        let ran: Vec<usize> = after.iter().zip(before).map(|(x, y)| x - y).collect();
        // the mini model: 3 copies of weights (F3b J3), + 1 dY copy per step with the head
        let fc_want = 3 + if head { STEPS as usize } else { 0 };
        assert_eq!(
            ran,
            [fc_want, STEPS as usize],
            "O3: f16_copy la pornire, opt_step_h16 pe pas"
        );
        assert_eq!(c.launches, a.launches - 3, "O3: 3 copii scoase din pas");
        lines.push(format!(
            "{}: {} lansari / pas (F3b {}), f16_copy {} in 5 pasi, opt_step_h16 {}",
            if head { "cu capul" } else { "fara cap" },
            c.launches,
            a.launches,
            ran[0],
            ran[1]
        ));
    }
    let a = run_f3d(false, false, true);
    let z = run_f3d(true, false, false);
    assert_ne!(
        bits(&a.losses[0]),
        bits(&z.losses[0]),
        "O3: fara pornire pierderea pasului 1 trebuie sa difere"
    );
    println!(
        "kt c344 O3 SIMULARE: F3d = F3b bit cu bit (pierderi, gradientul pasului 1, greutatile), si peste cap; {}; fara lista de pornire pierderea pasului 1 difera (martor negativ)",
        lines.join("; ")
    );
}

/// T344 O4: refusals leave the zone as it was.
#[test]
fn t344_o4_refusals() {
    let (inputs, _) = batch();
    let plan = plan_mini(&inputs, true);
    let opt = AdamW::new(&initial(), LR, 0.9, 0.999, 1e-8, 0.1);
    let l = plan.step_mixed(Recipe::AdamW513, &opt, 1, scale()).unwrap();
    let l = ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(l).unwrap()).unwrap()).unwrap();
    let w = (plan.w, 4 * plan.n_params as u64);
    let base = up_mib(HEAP + plan.bytes());
    let v = vs::plan(&l, w, base, vs::narrow_os535).unwrap();
    let o = vo::plan(&l, &v, w).unwrap();
    let (mut z0, qmds, picks) =
        pack_tiered_nt_filled(&l, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
    let (qv, _) = vs::finish(&mut z0, ZONE, &l, &qmds, 0, &picks, &v, V10P).unwrap();
    let mut n = 0;
    // plan: no opt:pas / two / not the whole buffer / a cbuf with more in it / no copies
    let no_opt: Vec<MixedLaunch> = l.iter().filter(|x| x.tag() != "opt:pas").cloned().collect();
    let mut two = l.clone();
    two.push(l[o.index].clone());
    let mut hidden = l.clone();
    if let MixedLaunch::Std(x) = &mut hidden[o.index] {
        x.cbuf[0x80] = 1;
    }
    let empty = vs::V10Plan {
        copies: Vec::new(),
        ..v.clone()
    };
    for r in [
        vo::plan(&no_opt, &v, w),
        vo::plan(&two, &v, w),
        vo::plan(&l, &v, (w.0, w.1 - 4)),
        vo::plan(&l, &v, (w.0 + 4, w.1)),
        vo::plan(&hidden, &v, w),
        vo::plan(&l, &empty, w),
    ] {
        assert!(r.is_err());
        n += 1;
    }
    // finish
    let check = |q: &[u64], p: &vo::OptPlan, list: &[MixedLaunch], prog: u64, n_in: usize| {
        let mut z = z0.clone();
        let r = vo::finish(&mut z, ZONE, list, &qmds, n_in, q, p, &v, prog);
        assert!(r.is_err());
        assert_eq!(z, z0, "O4: zona neatinsa");
    };
    let mut q_no_copies = qv.clone();
    q_no_copies.drain(..v.copies.len());
    check(&q_no_copies, &o, &l, POH, 0); // the copies are not at n_in
    let mut q_swapped = qv.clone();
    q_swapped.swap(0, 1);
    check(&q_swapped, &o, &l, POH, 0); // another copy at a place
    let mut q_two = qv.clone();
    q_two.push(qmds[o.index]);
    check(&q_two, &o, &l, POH, 0); // opt:pas twice
    let mut q_out = qv.clone();
    q_out.retain(|x| *x != qmds[o.index]);
    check(&q_out, &o, &l, POH, 0); // opt:pas missing
    check(&qv, &o, &l, 0, 0); // no program
    check(&qv, &o, &l, POH + 4, 0); // misaligned program
    check(&qv, &o, &hidden, POH, 0); // the list's opt:pas is not the plan's
    let mut o2 = o.clone();
    o2.index = 0;
    check(&qv, &o2, &l, POH, 0); // another launch at the index
    let mut o3 = o.clone();
    o3.entries.pop();
    check(&qv, &o3, &l, POH, 0); // the table is not the copies'
    n += 9;
    // a QMD outside the zone
    let mut z = z0.clone();
    let mut qm = qmds.clone();
    qm[o.index] = ZONE + z0.len() as u64;
    let mut qv2 = qv.clone();
    let at = qv2.iter().position(|x| *x == qmds[o.index]).unwrap();
    qv2[at] = qm[o.index];
    assert!(vo::finish(&mut z, ZONE, &l, &qm, 0, &qv2, &o, &v, POH).is_err());
    assert_eq!(z, z0);
    n += 1;
    // and the good one passes
    let mut z = z0.clone();
    assert!(vo::finish(&mut z, ZONE, &l, &qmds, 0, &qv, &o, &v, POH).is_ok());
    // the profile refuses a kind on another launch
    let pr = nvidia_ga104::train_profile::StepProfile::from_mixed(&l, &picks).unwrap();
    let mut bad_k = vec![OptKind::Same; qmds.len()];
    bad_k[0] = OptKind::OptH16;
    assert!(pr.clone().with_v10_opt(&bad_k).is_err());
    assert!(pr.with_v10_opt(&bad_k[1..]).is_err());
    n += 2;
    println!("kt c344 O4: {n} refuzuri, zona neatinsa la fiecare");
}

/// T344 O2 on the RAM path (CALCUL): the batch copies stay at the start of the step (they bring the batch, not the
/// weights — the weights stay in VRAM), the 13 copies after them go to the start-up list, the copies back stay; the
/// profile follows.
#[test]
fn t344_o2_via_ram() {
    use nvidia_ga104::batch_ram as br;
    let (inputs, targets) = batch();
    let opt = AdamW::new(&initial(), LR, 0.9, 0.999, 1e-8, 0.1);
    let plan = plan_mini(&inputs, true).resident().unwrap();
    let rv = br::via_ram(&plan, &inputs, &targets, VA + 0x80_0000).unwrap();
    let ml = plan.step_mixed(Recipe::AdamW513, &opt, 1, scale()).unwrap();
    let ml =
        ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(ml).unwrap()).unwrap()).unwrap();
    let (zone, qmds, picks) = br::pack_mixed_fast_via_ram_attn14_tiered_nt_filled(
        &ml,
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
        P3P,
        TC,
        ZONE,
        &rv,
    )
    .unwrap();
    let n_in = rv.copies_in.len();
    let n_out = rv.copies_out.len();
    let w = (plan.w, 4 * plan.n_params as u64);
    let v = vs::plan(&ml, w, up_mib(HEAP + plan.bytes()), vs::narrow_os535).unwrap();
    for c in &v.copies {
        assert!(
            rv.copies_in
                .iter()
                .all(|b| b.dst + b.bytes <= c.src || c.src + 4 * u64::from(c.n) <= b.dst),
            "O2: copiile lotului nu ating greutatile"
        );
    }
    let mut z = zone.clone();
    let (qv, kv) = vs::finish(&mut z, ZONE, &ml, &qmds, n_in, &picks, &v, V10P).unwrap();
    let k = v.copies.len();
    let o = vo::plan(&ml, &v, w).unwrap();
    let r = vo::finish(&mut z, ZONE, &ml, &qmds, n_in, &qv, &o, &v, POH).unwrap();
    assert_eq!(&r.startup[..], &qv[n_in..n_in + k]);
    assert_eq!(
        &r.step[..n_in],
        &qmds[..n_in],
        "O2: copiile lotului raman primele"
    );
    assert_eq!(
        &r.step[n_in..],
        &qmds[n_in..],
        "O2: lista pasului = P3p prin RAM"
    );
    use nvidia_ga104::train_profile::StepProfile;
    let pr = StepProfile::from_mixed(&ml, &picks)
        .unwrap()
        .with_copies(n_in, n_out)
        .unwrap()
        .with_v10(&kv)
        .unwrap()
        .with_v10_opt(&r.kinds)
        .unwrap();
    assert_eq!(pr.launches(), r.step.len());
    println!(
        "kt c344 O2 prin RAM CALCUL: {n_in} copii ale lotului raman in pas, {k} f16_copy la pornire, {} lansari / pas = P3p prin RAM",
        r.step.len()
    );
}

// T346 — C-168 v10 F4d-b (`docs/C-168_V10_F16_PROPUNERE.md` §24, session 333): `eroarea` on `xent_h16` (it writes the
// f16 copy of dY itself), the `f16_copy` of dY inserted by F4c-a out of the step.

use nvidia_ga104::v10_xent16::{self as vx, XentKind};

const PXH: u64 = PROGS + 0x1_0000 * 133;
const _: () = assert!(PXH + 0x1_0000 <= HEAP);

static RUN_XH: AtomicUsize = AtomicUsize::new(0);

fn c_xh(l: &mut gpu_sim::cmdproc::Launch<'_>) -> gpu_core::error::GpuResult<()> {
    RUN_XH.fetch_add(1, Ordering::SeqCst);
    gpu_sim::cmdproc::xent_h16_on_cpu(l)
}

/// [`board_opt`] + `xent_h16` at [`PXH`].
fn board_xent16() -> CommandProcessor {
    use nvidia_ga104::xent_h16 as xh;
    let mut cp = board_opt();
    cp.register_program_with_needs(xh::XENT_H16, c_xh, XENT_NEEDS);
    cp.mem.write(PXH, xh::XENT_H16);
    cp
}

/// T346 X5 + X8 (CALCUL): #513 lot 2 / 6 over F4c-a (F3b + the head with dX), then also under F3d: the list = F4c-a
/// without the dY copy (426 → 425, with F3d 413 → 412); in the zone only the xent cbuf's 8 bytes at 0x50 and its QMD's
/// program address (+ registers) change; the SM steps kept; the copy's address = F4c-a's (no new memory); the profile
/// has as many names as QMDs.
#[test]
fn t346_x5_x8_513() {
    use nvidia_ga104::train_profile::StepProfile;
    use nvidia_ga104::xent_h16 as xh;
    use nvidia_rm570::regs::qmd_v03_00 as q;
    let mut lines = Vec::new();
    for bsz in [2usize, 6] {
        let (plan, l) = list_513(bsz, true);
        let w = (plan.w, 4 * plan.n_params as u64);
        let base = up_mib(VA + (1 << 30) + plan.bytes());
        let v = vs::plan(&l, w, base, vs::narrow_os535).unwrap();
        let h = vh::plan(&l, &v, up_mib(base + v.f16_bytes), true).unwrap();
        let (zone, qmds, picks) =
            pack_tiered_nt_filled(&l, Some(P8), V8R, Some(ALL9), P3P).unwrap();
        let mut z = zone.clone();
        let (qv, kv) = vs::finish(&mut z, ZONE, &l, &qmds, 0, &picks, &v, V10P).unwrap();
        let first = qv.len() - l.len();
        let (qh, kh) = vh::finish(&mut z, ZONE, &l, &qv, first, &picks, &h, HP).unwrap();
        let before = z.clone();
        let (qx, kx) = vx::finish(&mut z, ZONE, &l, &qh, &kh, first, &h, PXH).unwrap();
        // X8: the lists
        assert_eq!(qx.len(), qh.len() - 1, "X8 lot {bsz}: o lansare mai putin");
        assert_eq!(qx.len(), qv.len(), "X8: = F3b");
        assert_eq!(qx, qv, "X8: lista = cea F3b");
        let xi = first + h.xent;
        assert_eq!(kx[xi], XentKind::XentH16);
        assert_eq!(kx[xi + 1], XentKind::Dropped);
        assert_eq!(kx.iter().filter(|k| **k != XentKind::Same).count(), 2);
        // X8: the bytes that changed
        assert_eq!(z.len(), before.len(), "X8: nimic adaugat in zona");
        let xo = (qh[xi] - ZONE) as usize;
        let changed: Vec<usize> = (0..z.len()).filter(|i| z[*i] != before[*i]).collect();
        let in_cb = changed
            .iter()
            .filter(|i| (xo - 0x100 + 0x50..xo - 0x100 + 0x58).contains(*i))
            .count();
        let in_q = changed
            .iter()
            .filter(|i| (xo..xo + 0x100).contains(*i))
            .count();
        assert_eq!(
            in_cb + in_q,
            changed.len(),
            "X8 lot {bsz}: alti octeti schimbati"
        );
        assert!(in_cb > 0 && in_cb <= 8 && in_q > 0);
        let qq = &z[xo..xo + 0x100];
        assert_eq!(
            qmd_field(qq, q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER),
            PXH & 0xffff_ffff
        );
        assert_eq!(
            qmd_field(qq, q::NVC6C0_QMDV03_00_REGISTER_COUNT_V),
            u64::from(xh::REGISTERS)
        );
        assert_eq!(
            u64::from_le_bytes(z[xo - 0x100 + 0x50..xo - 0x100 + 0x58].try_into().unwrap()),
            h.copy.dst,
            "X5: copia la aceeasi adresa ca F4c-a"
        );
        for va in &qx {
            assert_eq!(
                step_fields(&z, (va - ZONE) as usize),
                step_fields(&before, (va - ZONE) as usize),
                "X8: treapta pastrata"
            );
        }
        // X8 under F3d: 413 → 412
        let o = vo::plan(&l, &v, w).unwrap();
        let mut zo = z.clone();
        let out = vo::finish(&mut zo, ZONE, &l, &qmds, 0, &qx, &o, &v, POH).unwrap();
        assert_eq!(out.step.len(), qmds.len(), "X8: cu F3d = P3p");
        // the profile
        let pv = StepProfile::from_mixed(&l, &picks)
            .unwrap()
            .with_v10(&kv)
            .unwrap()
            .with_v10_head(&kh)
            .unwrap()
            .with_v10_xent16(&kx)
            .unwrap();
        assert_eq!(pv.launches(), qx.len(), "X8: profilul = QMD-urile");
        lines.push(format!(
            "lot {bsz}: {} -> {} lansari / pas (F3b {}), cu F3d {}; {} octeti schimbati ({in_cb} in cbuf-ul xent, {in_q} in QMD), copia dY {} MiB la aceeasi adresa",
            qh.len(),
            qx.len(),
            qv.len(),
            out.step.len(),
            changed.len(),
            h.f16_bytes >> 20
        ));
    }
    println!("kt c346 X5/X8 CALCUL: {}", lines.join("; "));
}

/// The mini model, 5 fast mixed steps: F3b + the head (dX), then with `x16` finished by `v10_xent16`, then with `opt`
/// by `v10_opt` (start-up list once).
fn run_x16(x16: bool, opt: bool) -> (Out, Vec<XentKind>) {
    let (inputs, targets) = batch();
    let params = initial();
    let plan = plan_mini(&inputs, true);
    let mut cp = board_xent16();
    for (va, b) in plan.uploads(&params, &inputs, &targets).unwrap() {
        cp.mem.write(va, &b);
    }
    for (va, b) in plan.mixed_uploads(scale()).unwrap() {
        cp.mem.write(va, &b);
    }
    let opt_w = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let w = (plan.w, 4 * plan.n_params as u64);
    let base = up_mib(HEAP + plan.bytes());
    let mut first = 0x7000u32;
    let mut out = Out {
        losses: Vec::new(),
        grad1: Vec::new(),
        weights: Vec::new(),
        picks: Vec::new(),
        launches: 0,
    };
    let mut kinds = Vec::new();
    for step_no in 1..=STEPS {
        let list = plan
            .step_mixed(Recipe::AdamW513, &opt_w, step_no, scale())
            .unwrap();
        let list =
            ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(list).unwrap()).unwrap())
                .unwrap();
        let (mut zone, qmds, picks) =
            pack_tiered_nt_filled(&list, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
        let v = vs::plan(&list, w, base, vs::narrow_os535).unwrap();
        let (q, _) = vs::finish(&mut zone, ZONE, &list, &qmds, 0, &picks, &v, V10P).unwrap();
        let h = vh::plan(&list, &v, up_mib(base + v.f16_bytes), true).unwrap();
        let first_i = q.len() - list.len();
        let (mut q, kh) = vh::finish(&mut zone, ZONE, &list, &q, first_i, &picks, &h, HP).unwrap();
        if x16 {
            let (q2, k) = vx::finish(&mut zone, ZONE, &list, &q, &kh, first_i, &h, PXH).unwrap();
            q = q2;
            kinds = k;
        }
        if opt {
            let o = vo::plan(&list, &v, w).unwrap();
            let r = vo::finish(&mut zone, ZONE, &list, &qmds, 0, &q, &o, &v, POH).unwrap();
            if step_no == 1 {
                submit(&mut cp, &mut first, &zone, &r.startup).unwrap();
            }
            q = r.step;
        }
        out.picks = picks;
        out.launches = q.len();
        submit(&mut cp, &mut first, &zone, &q).unwrap();
        out.losses
            .push(cp.mem.read_f32s(plan.loss_rows, B * T).unwrap());
        if step_no == 1 {
            out.grad1 = cp.mem.read_f32s(plan.g, plan.n_params).unwrap();
        }
    }
    out.weights = cp.mem.read_f32s(plan.w, plan.n_params).unwrap();
    (out, kinds)
}

/// T346 X8 (SIMULARE): the mini model, 5 steps: F4c-a with `eroarea` on `xent_h16` = F4c-a **bit for bit** (losses,
/// step-1 gradients, final weights), also under F3d; `xent_h16` ran once per step, the dY `f16_copy` not at all.
#[test]
fn t346_x8_mini_same_bits() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mut lines = Vec::new();
    for opt in [false, true] {
        let (a, _) = run_x16(false, opt);
        let before = [&RUN_FC, &RUN_XH].map(|c| c.load(Ordering::SeqCst));
        let (c, kinds) = run_x16(true, opt);
        let after = [&RUN_FC, &RUN_XH].map(|c| c.load(Ordering::SeqCst));
        same(
            &a,
            &c,
            if opt {
                "F3d + cap + xent16 = F3d + cap"
            } else {
                "F3b + cap + xent16 = F3b + cap"
            },
        );
        let ran: Vec<usize> = after.iter().zip(before).map(|(x, y)| x - y).collect();
        // f16_copy: the weights' copies of F3b (3 per step) or of the start-up (3 once); never the dY copy
        let fc_want = if opt { 3 } else { 3 * STEPS as usize };
        assert_eq!(
            ran,
            [fc_want, STEPS as usize],
            "X8: xent_h16 pe pas, fara copia dY"
        );
        assert_eq!(c.launches, a.launches - 1, "X8: o lansare mai putin pe pas");
        assert_eq!(kinds.iter().filter(|k| **k == XentKind::Dropped).count(), 1);
        lines.push(format!(
            "{}: {} lansari / pas (fara xent16 {}), xent_h16 {} in 5 pasi, f16_copy {}",
            if opt { "cu F3d" } else { "F3b" },
            c.launches,
            a.launches,
            ran[1],
            ran[0]
        ));
    }
    println!(
        "kt c346 X8 SIMULARE: modelul mic, 5 pasi, xent_h16 in locul copiei dY = F4c-a bit cu bit (pierderi, gradientul pasului 1, greutatile); {}",
        lines.join("; ")
    );
}

/// T346 X4 (binding): refusals leave the zone as it was.
#[test]
fn t346_x4_refusals() {
    let (inputs, _) = batch();
    let plan = plan_mini(&inputs, true);
    let opt = AdamW::new(&initial(), LR, 0.9, 0.999, 1e-8, 0.1);
    let l = plan.step_mixed(Recipe::AdamW513, &opt, 1, scale()).unwrap();
    let l = ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(l).unwrap()).unwrap()).unwrap();
    let w = (plan.w, 4 * plan.n_params as u64);
    let base = up_mib(HEAP + plan.bytes());
    let v = vs::plan(&l, w, base, vs::narrow_os535).unwrap();
    let (mut zone, qmds, picks) =
        pack_tiered_nt_filled(&l, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
    let (qv, _) = vs::finish(&mut zone, ZONE, &l, &qmds, 0, &picks, &v, V10P).unwrap();
    let h = vh::plan(&l, &v, up_mib(base + v.f16_bytes), true).unwrap();
    let first = qv.len() - l.len();
    let (qh, kh) = vh::finish(&mut zone, ZONE, &l, &qv, first, &picks, &h, HP).unwrap();
    let mut n = 0;
    let mut check =
        |what: &str, r: Result<(Vec<u64>, Vec<XentKind>), gpu_core::error::GpuError>, z: &[u8]| {
            assert!(r.is_err(), "{what}");
            assert_eq!(z, &zone[..], "{what}: zona atinsa");
            n += 1;
        };
    // program 0 / unaligned
    for p in [0u64, PXH + 4] {
        let mut z = zone.clone();
        let r = vx::finish(&mut z, ZONE, &l, &qh, &kh, first, &h, p);
        check("program", r, &z);
    }
    // the copy not after xent (F3b list, no head kinds)
    let mut z = zone.clone();
    let r = vx::finish(
        &mut z,
        ZONE,
        &l,
        &qv,
        &vec![vh::HeadKind::Same; qv.len()],
        first,
        &h,
        PXH,
    );
    check("fara copie", r, &z);
    // kinds of another length
    let mut z = zone.clone();
    let r = vx::finish(&mut z, ZONE, &l, &qh, &kh[1..], first, &h, PXH);
    check("lungimi", r, &z);
    // another xent index
    let mut h2 = h.clone();
    h2.xent -= 1;
    let mut z = zone.clone();
    let r = vx::finish(&mut z, ZONE, &l, &qh, &kh, first, &h2, PXH);
    check("alt index", r, &z);
    // a copy with another destination (its cbuf in the zone is not the plan's)
    let mut h3 = h.clone();
    h3.copy.dst += 256;
    let mut z = zone.clone();
    let r = vx::finish(&mut z, ZONE, &l, &qh, &kh, first, &h3, PXH);
    check("alta copie", r, &z);
    // a QMD outside the zone
    let mut qo = qh.clone();
    qo[first + h.xent] = ZONE + zone.len() as u64;
    let mut z = zone.clone();
    let r = vx::finish(&mut z, ZONE, &l, &qo, &kh, first, &h, PXH);
    check("QMD in afara", r, &z);
    // the xent cbuf in the zone changed
    let xo = (qh[first + h.xent] - ZONE) as usize;
    let mut zb = zone.clone();
    zb[xo - 0x100 + 0x60] = 1;
    let keep = zb.clone();
    let r = vx::finish(&mut zb, ZONE, &l, &qh, &kh, first, &h, PXH);
    assert!(r.is_err() && zb == keep, "cbuf xent schimbat");
    n += 1;
    println!("kt c346 X4: {n} refuzuri, zona neatinsa la fiecare");
}

// T347 — C-168 v10 F4e (`docs/C-168_V10_F16_PROPUNERE.md` §26, session 334): `eroarea` on `xent_o16` (it writes the
// loss and ONLY the f16 copy of dY; nobody reads dY f32 once both head products read the copy).

use nvidia_ga104::v10_xent_o16::{self as vo16, O16Kind};

const PXO: u64 = PROGS + 0x1_0000 * 134;
const _: () = assert!(PXO + 0x1_0000 <= HEAP);

static RUN_XO: AtomicUsize = AtomicUsize::new(0);

fn c_xo(l: &mut gpu_sim::cmdproc::Launch<'_>) -> gpu_core::error::GpuResult<()> {
    RUN_XO.fetch_add(1, Ordering::SeqCst);
    gpu_sim::cmdproc::xent_o16_on_cpu(l)
}

/// [`board_xent16`] + `xent_o16` at [`PXO`].
fn board_xent_o16() -> CommandProcessor {
    use nvidia_ga104::xent_o16 as xo;
    let mut cp = board_xent16();
    cp.register_program_with_needs(xo::XENT_O16, c_xo, XENT_NEEDS);
    cp.mem.write(PXO, xo::XENT_O16);
    cp
}

/// T347 E3 (CALCUL): #513 lot 2 / 6 over F4d (F3b + the head with dX + `xent_h16`), then under F3d: the list does not
/// change (425 / 412 launches); in the zone only the program fields of the `eroarea` QMD; its cbuf untouched; the SM
/// steps kept; the profile renames `xent_h16` → `xent_o16`.
#[test]
fn t347_e3_513() {
    use nvidia_ga104::train_profile::StepProfile;
    use nvidia_ga104::xent_o16 as xo;
    use nvidia_rm570::regs::qmd_v03_00 as q;
    let mut lines = Vec::new();
    for bsz in [2usize, 6] {
        let (plan, l) = list_513(bsz, true);
        let w = (plan.w, 4 * plan.n_params as u64);
        let base = up_mib(VA + (1 << 30) + plan.bytes());
        let v = vs::plan(&l, w, base, vs::narrow_os535).unwrap();
        let h = vh::plan(&l, &v, up_mib(base + v.f16_bytes), true).unwrap();
        let (zone, qmds, picks) =
            pack_tiered_nt_filled(&l, Some(P8), V8R, Some(ALL9), P3P).unwrap();
        let mut z = zone.clone();
        let (qv, kv) = vs::finish(&mut z, ZONE, &l, &qmds, 0, &picks, &v, V10P).unwrap();
        let first = qv.len() - l.len();
        let (qh, kh) = vh::finish(&mut z, ZONE, &l, &qv, first, &picks, &h, HP).unwrap();
        let (qx, kx) = vx::finish(&mut z, ZONE, &l, &qh, &kh, first, &h, PXH).unwrap();
        let before = z.clone();
        let ko = vo16::finish(&mut z, ZONE, &l, &qx, first, &h, PXO).unwrap();
        let xi = first + h.xent;
        assert_eq!(ko.len(), qx.len());
        assert_eq!(ko[xi], O16Kind::XentO16);
        assert_eq!(ko.iter().filter(|k| **k != O16Kind::Same).count(), 1);
        assert_eq!(qx.len(), qv.len(), "E3: lista = F4d = F3b");
        let xo_ = (qx[xi] - ZONE) as usize;
        let changed: Vec<usize> = (0..z.len()).filter(|i| z[*i] != before[*i]).collect();
        assert!(
            !changed.is_empty() && changed.iter().all(|i| (xo_..xo_ + 0x100).contains(i)),
            "E3 lot {bsz}: doar QMD-ul eroarea"
        );
        assert!(changed.len() <= 4, "E3 lot {bsz}: {} octeti", changed.len());
        let qq = &z[xo_..xo_ + 0x100];
        assert_eq!(
            qmd_field(qq, q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER),
            PXO & 0xffff_ffff
        );
        assert_eq!(
            qmd_field(qq, q::NVC6C0_QMDV03_00_REGISTER_COUNT_V),
            u64::from(xo::REGISTERS)
        );
        for va in &qx {
            assert_eq!(
                step_fields(&z, (va - ZONE) as usize),
                step_fields(&before, (va - ZONE) as usize),
                "E3: treapta pastrata"
            );
        }
        // under F3d
        let o = vo::plan(&l, &v, w).unwrap();
        let mut zo = z.clone();
        let out = vo::finish(&mut zo, ZONE, &l, &qmds, 0, &qx, &o, &v, POH).unwrap();
        assert_eq!(out.step.len(), qmds.len(), "E3: cu F3d = P3p");
        let pv = StepProfile::from_mixed(&l, &picks)
            .unwrap()
            .with_v10(&kv)
            .unwrap()
            .with_v10_head(&kh)
            .unwrap()
            .with_v10_xent16(&kx)
            .unwrap()
            .with_v10_xent_o16(&ko)
            .unwrap();
        assert_eq!(pv.launches(), qx.len(), "E3: profilul = QMD-urile");
        let dy_mib = (4 * u64::from(h.copy.n)) >> 20;
        lines.push(format!(
            "lot {bsz}: {} lansari / pas (= F4d), cu F3d {}; {} octeti schimbati (doar in QMD-ul eroarea), cbuf neatins; dY f32 {dy_mib} MiB nescris si necitit",
            qx.len(),
            out.step.len(),
            changed.len()
        ));
    }
    println!("kt c347 E3 CALCUL: {}", lines.join("; "));
}

/// The mini model, 5 fast mixed steps: F4d (F3b + the head with dX + `xent_h16`), with `o16` finished by
/// `v10_xent_o16`, with `opt` by `v10_opt`. `poison` writes NaN over dY f32 before step 1. Returns the run and the
/// bits of dY f32 after the 5 steps.
fn run_o16(o16: bool, opt: bool, poison: bool) -> (Out, Vec<u32>) {
    let (inputs, targets) = batch();
    let params = initial();
    let plan = plan_mini(&inputs, true);
    let mut cp = board_xent_o16();
    for (va, b) in plan.uploads(&params, &inputs, &targets).unwrap() {
        cp.mem.write(va, &b);
    }
    for (va, b) in plan.mixed_uploads(scale()).unwrap() {
        cp.mem.write(va, &b);
    }
    let opt_w = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let w = (plan.w, 4 * plan.n_params as u64);
    let base = up_mib(HEAP + plan.bytes());
    let mut first = 0x7000u32;
    let mut out = Out {
        losses: Vec::new(),
        grad1: Vec::new(),
        weights: Vec::new(),
        picks: Vec::new(),
        launches: 0,
    };
    let mut dy = (0u64, 0usize);
    for step_no in 1..=STEPS {
        let list = plan
            .step_mixed(Recipe::AdamW513, &opt_w, step_no, scale())
            .unwrap();
        let list =
            ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(list).unwrap()).unwrap())
                .unwrap();
        let (mut zone, qmds, picks) =
            pack_tiered_nt_filled(&list, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
        let v = vs::plan(&list, w, base, vs::narrow_os535).unwrap();
        let (q, _) = vs::finish(&mut zone, ZONE, &list, &qmds, 0, &picks, &v, V10P).unwrap();
        let h = vh::plan(&list, &v, up_mib(base + v.f16_bytes), true).unwrap();
        let first_i = q.len() - list.len();
        let (q, kh) = vh::finish(&mut zone, ZONE, &list, &q, first_i, &picks, &h, HP).unwrap();
        let (mut q, _) = vx::finish(&mut zone, ZONE, &list, &q, &kh, first_i, &h, PXH).unwrap();
        if o16 {
            vo16::finish(&mut zone, ZONE, &list, &q, first_i, &h, PXO).unwrap();
        }
        if step_no == 1 {
            dy = (h.copy.src, h.copy.n as usize);
            if poison {
                let nan: Vec<f32> = vec![f32::NAN; dy.1];
                let raw: Vec<u8> = nan.iter().flat_map(|x| x.to_le_bytes()).collect();
                cp.mem.write(dy.0, &raw);
            }
        }
        if opt {
            let o = vo::plan(&list, &v, w).unwrap();
            let r = vo::finish(&mut zone, ZONE, &list, &qmds, 0, &q, &o, &v, POH).unwrap();
            if step_no == 1 {
                submit(&mut cp, &mut first, &zone, &r.startup).unwrap();
            }
            q = r.step;
        }
        out.picks = picks;
        out.launches = q.len();
        submit(&mut cp, &mut first, &zone, &q).unwrap();
        out.losses
            .push(cp.mem.read_f32s(plan.loss_rows, B * T).unwrap());
        if step_no == 1 {
            out.grad1 = cp.mem.read_f32s(plan.g, plan.n_params).unwrap();
        }
    }
    out.weights = cp.mem.read_f32s(plan.w, plan.n_params).unwrap();
    let bits = cp
        .mem
        .read_f32s(dy.0, dy.1)
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect();
    (out, bits)
}

/// T347 E4 (SIMULARE): the mini model, 5 steps: F4d with `eroarea` on `xent_o16` = F4d **bit for bit** (losses,
/// step-1 gradients, final weights), also under F3d; dY f32 filled with NaN before step 1 is still NaN everywhere after
/// the 5 steps (nobody writes it, and a reader would have changed the losses). Control: F4d with the same poison
/// overwrites it (xent_h16 still writes dY f32).
#[test]
fn t347_e4_mini_same_bits() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mut lines = Vec::new();
    for opt in [false, true] {
        let (a, a_dy) = run_o16(false, opt, true);
        let before = [&RUN_XH, &RUN_XO].map(|c| c.load(Ordering::SeqCst));
        let (c, c_dy) = run_o16(true, opt, true);
        let after = [&RUN_XH, &RUN_XO].map(|c| c.load(Ordering::SeqCst));
        same(
            &a,
            &c,
            if opt {
                "F3d + cap + xent_o16 = F3d + cap + xent16"
            } else {
                "F3b + cap + xent_o16 = F3b + cap + xent16"
            },
        );
        let ran: Vec<usize> = after.iter().zip(before).map(|(x, y)| x - y).collect();
        assert_eq!(
            ran,
            [0, STEPS as usize],
            "E4: xent_o16 pe pas, xent_h16 deloc"
        );
        assert_eq!(c.launches, a.launches, "E4: aceleasi lansari");
        let nan = f32::NAN.to_bits();
        assert!(c_dy.iter().all(|b| *b == nan), "E4: dY f32 ramas NaN");
        assert!(
            a_dy.iter().all(|b| *b != nan),
            "E4 martor: xent_h16 scrie dY f32"
        );
        lines.push(format!(
            "{}: {} lansari / pas, xent_o16 {} in 5 pasi, dY f32 {} numere ramase NaN",
            if opt { "cu F3d" } else { "F3b" },
            c.launches,
            ran[1],
            c_dy.len()
        ));
    }
    println!(
        "kt c347 E4 SIMULARE: modelul mic, 5 pasi, xent_o16 = F4d bit cu bit (pierderi, gradientul pasului 1, greutatile); {}",
        lines.join("; ")
    );
}

/// T347 E5 (binding): refusals leave the zone as it was.
#[test]
fn t347_e5_refusals() {
    let (inputs, _) = batch();
    let plan = plan_mini(&inputs, true);
    let opt = AdamW::new(&initial(), LR, 0.9, 0.999, 1e-8, 0.1);
    let l = plan.step_mixed(Recipe::AdamW513, &opt, 1, scale()).unwrap();
    let l = ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(l).unwrap()).unwrap()).unwrap();
    let w = (plan.w, 4 * plan.n_params as u64);
    let base = up_mib(HEAP + plan.bytes());
    let v = vs::plan(&l, w, base, vs::narrow_os535).unwrap();
    let (mut zone, qmds, picks) =
        pack_tiered_nt_filled(&l, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
    let (qv, _) = vs::finish(&mut zone, ZONE, &l, &qmds, 0, &picks, &v, V10P).unwrap();
    let h = vh::plan(&l, &v, up_mib(base + v.f16_bytes), true).unwrap();
    let first = qv.len() - l.len();
    let zone_f3b = zone.clone();
    let (qh, kh) = vh::finish(&mut zone, ZONE, &l, &qv, first, &picks, &h, HP).unwrap();
    let zone_f4c = zone.clone();
    let (qx, _) = vx::finish(&mut zone, ZONE, &l, &qh, &kh, first, &h, PXH).unwrap();
    let mut n = 0;
    let mut check =
        |what: &str, r: Result<Vec<O16Kind>, gpu_core::error::GpuError>, z: &[u8], want: &[u8]| {
            assert!(r.is_err(), "{what}");
            assert_eq!(z, want, "{what}: zona atinsa");
            n += 1;
        };
    // program 0 / unaligned
    for p in [0u64, PXO + 4] {
        let mut z = zone.clone();
        let r = vo16::finish(&mut z, ZONE, &l, &qx, first, &h, p);
        check("program", r, &z, &zone);
    }
    // the head without dX (cap-dX still reads dY f32)
    let h_nodx = vh::plan(&l, &v, up_mib(base + v.f16_bytes), false).unwrap();
    let mut z = zone.clone();
    let r = vo16::finish(&mut z, ZONE, &l, &qx, first, &h_nodx, PXO);
    check("fara dX", r, &z, &zone);
    // another launch naming dY f32: a list with one more reader (the copy of a launch whose cbuf names dY)
    let mut l2 = l.clone();
    let MixedLaunch::Std(x) = &l[h.xent] else {
        unreachable!()
    };
    let mut extra = x.clone();
    extra.tag = "inapoi:alt-cititor";
    l2.push(MixedLaunch::Std(extra));
    let mut z = zone.clone();
    let r = vo16::finish(&mut z, ZONE, &l2, &qx, first, &h, PXO);
    check("alt cititor", r, &z, &zone);
    // eroarea still on xent (the F4c-a zone: cbuf without dl16)
    let mut z = zone_f4c.clone();
    let r = vo16::finish(&mut z, ZONE, &l, &qh, first, &h, PXO);
    check("eroarea pe xent (F4c-a)", r, &z, &zone_f4c);
    // the F3b zone
    let mut z = zone_f3b.clone();
    let r = vo16::finish(&mut z, ZONE, &l, &qv, first, &h, PXO);
    check("eroarea pe xent (F3b)", r, &z, &zone_f3b);
    // another xent index in the plan
    let mut h2 = h.clone();
    h2.xent -= 1;
    let mut z = zone.clone();
    let r = vo16::finish(&mut z, ZONE, &l, &qx, first, &h2, PXO);
    check("alt index", r, &z, &zone);
    // a QMD outside the zone
    let mut qo = qx.clone();
    qo[first + h.xent] = ZONE + zone.len() as u64;
    let mut z = zone.clone();
    let r = vo16::finish(&mut z, ZONE, &l, &qo, first, &h, PXO);
    check("QMD in afara", r, &z, &zone);
    // registers of the eroarea QMD changed (not xent_h16's)
    let xo_ = (qx[first + h.xent] - ZONE) as usize;
    let mut zr = zone.clone();
    {
        use nvidia_rm570::regs::qmd_v03_00 as q;
        let mut wds = [0u32; nvidia_rm570::QMD_SIZE / 4];
        for (i, c) in zr[xo_..xo_ + nvidia_rm570::QMD_SIZE].chunks(4).enumerate() {
            wds[i] = u32::from_le_bytes(c.try_into().unwrap());
        }
        q::NVC6C0_QMDV03_00_REGISTER_COUNT_V
            .set(&mut wds, 40)
            .unwrap();
        for (i, val) in wds.iter().enumerate() {
            zr[xo_ + 4 * i..xo_ + 4 * i + 4].copy_from_slice(&val.to_le_bytes());
        }
    }
    let keep = zr.clone();
    let r = vo16::finish(&mut zr, ZONE, &l, &qx, first, &h, PXO);
    check("alte registre", r, &zr, &keep);
    println!("kt c347 E5 legare: {n} refuzuri, zona neatinsa la fiecare");
}

// T351 — C-168 v10 F4f (`docs/C-168_V10_F16_PROPUNERE.md` §30, session 338): `eroarea` on `xent_r` (the row read once
// into registers; the same bits as `xent_o16`).

use nvidia_ga104::v10_xent_r::{self as vr, RKind};

const PXR: u64 = PROGS + 0x1_0000 * 135;
const _: () = assert!(PXR + 0x1_0000 <= HEAP);

static RUN_XR: AtomicUsize = AtomicUsize::new(0);

fn c_xr(l: &mut gpu_sim::cmdproc::Launch<'_>) -> gpu_core::error::GpuResult<()> {
    RUN_XR.fetch_add(1, Ordering::SeqCst);
    gpu_sim::cmdproc::xent_r_on_cpu(l)
}

/// [`board_xent_o16`] + `xent_r` at [`PXR`].
fn board_xent_r() -> CommandProcessor {
    use nvidia_ga104::xent_r as xr;
    let mut cp = board_xent_o16();
    cp.register_program_with_needs(xr::XENT_R, c_xr, XENT_NEEDS);
    cp.mem.write(PXR, xr::XENT_R);
    cp
}

/// T351 R4 (CALCUL): #513 lot 2 / 6 over F4e, then under F3d: the list does not change (425 / 412 launches); in the
/// zone only the program fields + register count of the `eroarea` QMD; its cbuf untouched; the SM steps kept; the
/// profile renames `xent_o16` → `xent_r`.
#[test]
fn t351_r4_513() {
    use nvidia_ga104::train_profile::StepProfile;
    use nvidia_ga104::xent_r as xr;
    use nvidia_rm570::regs::qmd_v03_00 as q;
    let mut lines = Vec::new();
    for bsz in [2usize, 6] {
        let (plan, l) = list_513(bsz, true);
        let w = (plan.w, 4 * plan.n_params as u64);
        let base = up_mib(VA + (1 << 30) + plan.bytes());
        let v = vs::plan(&l, w, base, vs::narrow_os535).unwrap();
        let h = vh::plan(&l, &v, up_mib(base + v.f16_bytes), true).unwrap();
        let (zone, qmds, picks) =
            pack_tiered_nt_filled(&l, Some(P8), V8R, Some(ALL9), P3P).unwrap();
        let mut z = zone.clone();
        let (qv, kv) = vs::finish(&mut z, ZONE, &l, &qmds, 0, &picks, &v, V10P).unwrap();
        let first = qv.len() - l.len();
        let (qh, kh) = vh::finish(&mut z, ZONE, &l, &qv, first, &picks, &h, HP).unwrap();
        let (qx, kx) = vx::finish(&mut z, ZONE, &l, &qh, &kh, first, &h, PXH).unwrap();
        let ko = vo16::finish(&mut z, ZONE, &l, &qx, first, &h, PXO).unwrap();
        let before = z.clone();
        let kr = vr::finish(&mut z, ZONE, &l, &qx, first, &h, PXO, PXR).unwrap();
        let xi = first + h.xent;
        assert_eq!(kr.len(), qx.len());
        assert_eq!(kr[xi], RKind::XentR);
        assert_eq!(kr.iter().filter(|k| **k != RKind::Same).count(), 1);
        let xo_ = (qx[xi] - ZONE) as usize;
        let changed: Vec<usize> = (0..z.len()).filter(|i| z[*i] != before[*i]).collect();
        assert!(
            !changed.is_empty() && changed.iter().all(|i| (xo_..xo_ + 0x100).contains(i)),
            "R4 lot {bsz}: doar QMD-ul eroarea"
        );
        assert!(changed.len() <= 5, "R4 lot {bsz}: {} octeti", changed.len());
        let qq = &z[xo_..xo_ + 0x100];
        assert_eq!(
            qmd_field(qq, q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER),
            PXR & 0xffff_ffff
        );
        assert_eq!(
            qmd_field(qq, q::NVC6C0_QMDV03_00_REGISTER_COUNT_V),
            u64::from(xr::REGISTERS)
        );
        for va in &qx {
            assert_eq!(
                step_fields(&z, (va - ZONE) as usize),
                step_fields(&before, (va - ZONE) as usize),
                "R4: treapta pastrata"
            );
        }
        let o = vo::plan(&l, &v, w).unwrap();
        let mut zo = z.clone();
        let out = vo::finish(&mut zo, ZONE, &l, &qmds, 0, &qx, &o, &v, POH).unwrap();
        assert_eq!(out.step.len(), qmds.len(), "R4: cu F3d = P3p");
        let pv = StepProfile::from_mixed(&l, &picks)
            .unwrap()
            .with_v10(&kv)
            .unwrap()
            .with_v10_head(&kh)
            .unwrap()
            .with_v10_xent16(&kx)
            .unwrap()
            .with_v10_xent_o16(&ko)
            .unwrap()
            .with_v10_xent_r(&kr)
            .unwrap();
        assert_eq!(pv.launches(), qx.len(), "R4: profilul = QMD-urile");
        lines.push(format!(
            "lot {bsz}: {} lansari / pas (= F4e), cu F3d {}; {} octeti schimbati (program + registre in QMD-ul eroarea), cbuf neatins",
            qx.len(),
            out.step.len(),
            changed.len()
        ));
    }
    println!("kt c351 R4 CALCUL: {}", lines.join("; "));
}

/// The mini model, 5 fast mixed steps over F4e (`xent_o16`), with `r` the `eroarea` QMD moved to `xent_r`.
fn run_r(r: bool) -> Out {
    let (inputs, targets) = batch();
    let params = initial();
    let plan = plan_mini(&inputs, true);
    let mut cp = board_xent_r();
    for (va, b) in plan.uploads(&params, &inputs, &targets).unwrap() {
        cp.mem.write(va, &b);
    }
    for (va, b) in plan.mixed_uploads(scale()).unwrap() {
        cp.mem.write(va, &b);
    }
    let opt_w = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let w = (plan.w, 4 * plan.n_params as u64);
    let base = up_mib(HEAP + plan.bytes());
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
            .step_mixed(Recipe::AdamW513, &opt_w, step_no, scale())
            .unwrap();
        let list =
            ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(list).unwrap()).unwrap())
                .unwrap();
        let (mut zone, qmds, picks) =
            pack_tiered_nt_filled(&list, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
        let v = vs::plan(&list, w, base, vs::narrow_os535).unwrap();
        let (q, _) = vs::finish(&mut zone, ZONE, &list, &qmds, 0, &picks, &v, V10P).unwrap();
        let h = vh::plan(&list, &v, up_mib(base + v.f16_bytes), true).unwrap();
        let first_i = q.len() - list.len();
        let (q, kh) = vh::finish(&mut zone, ZONE, &list, &q, first_i, &picks, &h, HP).unwrap();
        let (q, _) = vx::finish(&mut zone, ZONE, &list, &q, &kh, first_i, &h, PXH).unwrap();
        vo16::finish(&mut zone, ZONE, &list, &q, first_i, &h, PXO).unwrap();
        if r {
            vr::finish(&mut zone, ZONE, &list, &q, first_i, &h, PXO, PXR).unwrap();
        }
        out.picks = picks;
        out.launches = q.len();
        submit(&mut cp, &mut first, &zone, &q).unwrap();
        out.losses
            .push(cp.mem.read_f32s(plan.loss_rows, B * T).unwrap());
        if step_no == 1 {
            out.grad1 = cp.mem.read_f32s(plan.g, plan.n_params).unwrap();
        }
    }
    out.weights = cp.mem.read_f32s(plan.w, plan.n_params).unwrap();
    out
}

/// T351 R4 (SIMULARE): the mini model, 5 steps: F4e with `eroarea` on `xent_r` = F4e **bit for bit** (losses, step-1
/// gradients, final weights); `xent_r` ran once per step, `xent_o16` not at all.
#[test]
fn t351_r4_mini_same_bits() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let a = run_r(false);
    let before = [&RUN_XO, &RUN_XR].map(|c| c.load(Ordering::SeqCst));
    let c = run_r(true);
    let after = [&RUN_XO, &RUN_XR].map(|c| c.load(Ordering::SeqCst));
    same(&a, &c, "F3b + cap + xent_r = F3b + cap + xent_o16");
    let ran: Vec<usize> = after.iter().zip(before).map(|(x, y)| x - y).collect();
    assert_eq!(
        ran,
        [0, STEPS as usize],
        "R4: xent_r pe pas, xent_o16 deloc"
    );
    assert_eq!(c.launches, a.launches, "R4: aceleasi lansari");
    println!(
        "kt c351 R4 SIMULARE: modelul mic, 5 pasi, xent_r = F4e bit cu bit (pierderi, gradientul pasului 1, greutatile); {} lansari / pas, xent_r {} in 5 pasi",
        c.launches, ran[1]
    );
}

/// T351 (binding): refusals leave the zone as it was.
#[test]
fn t351_r4_refusals() {
    let (inputs, _) = batch();
    let plan = plan_mini(&inputs, true);
    let opt = AdamW::new(&initial(), LR, 0.9, 0.999, 1e-8, 0.1);
    let l = plan.step_mixed(Recipe::AdamW513, &opt, 1, scale()).unwrap();
    let l = ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(l).unwrap()).unwrap()).unwrap();
    let w = (plan.w, 4 * plan.n_params as u64);
    let base = up_mib(HEAP + plan.bytes());
    let v = vs::plan(&l, w, base, vs::narrow_os535).unwrap();
    let (mut zone, qmds, picks) =
        pack_tiered_nt_filled(&l, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
    let (qv, _) = vs::finish(&mut zone, ZONE, &l, &qmds, 0, &picks, &v, V10P).unwrap();
    let h = vh::plan(&l, &v, up_mib(base + v.f16_bytes), true).unwrap();
    let first = qv.len() - l.len();
    let (qh, kh) = vh::finish(&mut zone, ZONE, &l, &qv, first, &picks, &h, HP).unwrap();
    let (qx, _) = vx::finish(&mut zone, ZONE, &l, &qh, &kh, first, &h, PXH).unwrap();
    let zone_f4d = zone.clone();
    vo16::finish(&mut zone, ZONE, &l, &qx, first, &h, PXO).unwrap();
    let mut n = 0;
    let mut check =
        |what: &str, r: Result<Vec<RKind>, gpu_core::error::GpuError>, z: &[u8], want: &[u8]| {
            assert!(r.is_err(), "{what}");
            assert_eq!(z, want, "{what}: zona atinsa");
            n += 1;
        };
    for (from, p) in [(PXO, 0u64), (PXO, PXR + 4), (0, PXR), (PXO, PXO)] {
        let mut z = zone.clone();
        let r = vr::finish(&mut z, ZONE, &l, &qx, first, &h, from, p);
        check("program", r, &z, &zone);
    }
    // eroarea still on xent_h16 (the F4d zone: same cbuf, another program address)
    let mut z = zone_f4d.clone();
    let r = vr::finish(&mut z, ZONE, &l, &qx, first, &h, PXO, PXR);
    check("eroarea pe xent_h16 (F4d)", r, &z, &zone_f4d);
    // another xent index in the plan
    let mut h2 = h.clone();
    h2.xent -= 1;
    let mut z = zone.clone();
    let r = vr::finish(&mut z, ZONE, &l, &qx, first, &h2, PXO, PXR);
    check("alt index", r, &z, &zone);
    // a QMD outside the zone
    let mut qo = qx.clone();
    qo[first + h.xent] = ZONE + zone.len() as u64;
    let mut z = zone.clone();
    let r = vr::finish(&mut z, ZONE, &l, &qo, first, &h, PXO, PXR);
    check("QMD in afara", r, &z, &zone);
    // the cbuf of eroarea changed in the zone
    let xo_ = (qx[first + h.xent] - ZONE) as usize;
    let mut zb = zone.clone();
    zb[xo_ - 0x100 + 0x50] ^= 1;
    let keep = zb.clone();
    let r = vr::finish(&mut zb, ZONE, &l, &qx, first, &h, PXO, PXR);
    check("cbuf", r, &zb, &keep);
    println!("kt c351 legare: {n} refuzuri, zona neatinsa la fiecare");
}

// ---------------------------------------------------------------------------------------------------------------
// T353 — C-169 F4q (`docs/C-169_PAS_8BITI_PLAN.md` §37, session 339): the head's backward and the cross-entropy on f16
// over the 8-bit step with the head forward on v10 — the F4c + F4d + F4e chain (`v10_head`, `v10_xent16`,
// `v10_xent_o16`) applied after `v10_step::finish` and **before** `q8_train::finish`. No new library code: only the
// order of the existing finishers. CALCUL on #513, SIMULARE on the mini model; nothing here reached a board.

/// The F4q rewrites on `zone` (P3p packed for `list`, `n_in` batch copies in front of `qmds`): the head's v10 plan with
/// its f16 copies after the 8-bit area, `v10_step::finish`, the head (dW + dX) with the `dlogits` copy after those,
/// `v10_xent16::finish`, `v10_xent_o16::finish`, then `q8_train::finish` on the list that comes out.
#[allow(clippy::type_complexity)]
fn finish_q8_cap(
    zone: &mut Vec<u8>,
    list: &[MixedLaunch],
    qmds: &[u64],
    n_in: usize,
    picks: &[Option<TcPick>],
    p: &qt::Plan,
    w: (u64, u64),
) -> (
    vs::V10Plan,
    vh::HeadPlan,
    Vec<u64>,
    (
        Vec<V10Kind>,
        Vec<HeadKind>,
        Vec<XentKind>,
        Vec<O16Kind>,
        Vec<Q8Kind>,
    ),
) {
    let f16 = up_mib(p.base + p.bytes);
    let v = qt::plan_v10_head(list, p, w, f16).unwrap();
    let (q1, k10) = vs::finish(zone, ZONE, list, qmds, n_in, picks, &v, V10P).unwrap();
    let first = n_in + v.copies.len();
    let h = vh::plan(list, &v, up_mib(f16 + v.f16_bytes), true).unwrap();
    let (q2, kh) = vh::finish(zone, ZONE, list, &q1, first, picks, &h, HP).unwrap();
    let (q3, kx) = vx::finish(zone, ZONE, list, &q2, &kh, first, &h, PXH).unwrap();
    let ko = vo16::finish(zone, ZONE, list, &q3, first, &h, PXO).unwrap();
    let (q4, k8) = qt::finish(zone, ZONE, list, &q3, first, picks, p, Q8P).unwrap();
    (v, h, q4, (k10, kh, kx, ko, k8))
}

/// The program address and register count of every QMD sent.
fn progs_of(zone: &[u8], qmds: &[u64]) -> Vec<(u64, u64)> {
    use nvidia_rm570::regs::qmd_v03_00 as q;
    qmds.iter()
        .map(|va| {
            let o = (va - ZONE) as usize;
            let qq = &zone[o..o + 0x100];
            (
                qmd_field(qq, q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER)
                    | (qmd_field(qq, q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_UPPER) << 32),
                qmd_field(qq, q::NVC6C0_QMDV03_00_REGISTER_COUNT_V),
            )
        })
        .collect()
}

/// T353 Q1 + Q2 (CALCUL): #513 lot 2 / 6 — the chain passes; as many QMDs as `--pas-q8-v10`, the same program in every
/// place except `cap-dW` / `cap-dX` / `eroarea`; the `dlogits` copy (32 / 96 MiB) after the v10 copies, clear of the
/// 8-bit area; the profile has as many names as QMDs, with `mm_tc_v10_tn` / `mm_tc_v10n_nn_t2` / `xent_o16` once and
/// no `mm_tc_v7`, `mm_tc_v9_tn` or `xent` left.
#[test]
fn t353_q1_q2_513() {
    use nvidia_ga104::train_profile::StepProfile;
    let mut lines = Vec::new();
    for (bsz, mib) in [(2usize, 32u64), (6, 96)] {
        let (plan, l) = list_513(bsz, true);
        let bytes = 4 * plan.n_params as u64;
        let w = (plan.w, bytes);
        let base = up_mib(VA + (1 << 30) + plan.bytes());
        let p = qt::plan(&l, w, (plan.g, bytes), base).unwrap();
        let (zone, qmds, picks) =
            pack_tiered_nt_filled(&l, Some(P8), V8R, Some(ALL9), P3P).unwrap();
        let mut za = zone.clone();
        let (_, qa, _, _) = finish_q8_head(&mut za, &l, &qmds, 0, &picks, &p, w);
        let mut zb = zone.clone();
        let (v, h, qb, (k10, kh, kx, ko, k8)) = finish_q8_cap(&mut zb, &l, &qmds, 0, &picks, &p, w);
        // Q1: the same number of QMDs.
        assert_eq!(qb.len(), qa.len(), "Q1 lot {bsz}: QMD-uri = --pas-q8-v10");
        // Q2: the same program everywhere except the three head launches.
        let (pa, pb) = (progs_of(&za, &qa), progs_of(&zb, &qb));
        let moved: Vec<usize> = (0..pa.len()).filter(|i| pa[*i] != pb[*i]).collect();
        let want: Vec<u64> = vec![PXO, PTN, PNN];
        assert_eq!(moved.len(), 3, "Q2 lot {bsz}: trei QMD-uri schimbate");
        assert_eq!(
            moved.iter().map(|i| pb[*i].0).collect::<Vec<_>>(),
            want,
            "Q2 lot {bsz}: eroarea, cap-dW, cap-dX"
        );
        assert_eq!(moved[1], moved[0] + 1, "Q2: cap-dW chiar dupa eroarea");
        assert_eq!(moved[2], moved[0] + 2, "Q2: cap-dX chiar dupa cap-dW");
        // the dlogits copy: its size, after the v10 copies, clear of the 8-bit area
        assert_eq!(h.f16_bytes >> 20, mib, "Q2 lot {bsz}: copia dY");
        let f16 = up_mib(p.base + p.bytes);
        assert!(h.copy.dst >= f16 + v.f16_bytes, "Q2: dupa copiile v10");
        assert!(h.copy.dst >= p.base + p.bytes, "Q2: dupa zona pe 8 biti");
        // the profile
        let mut pr = StepProfile::from_mixed(&l, &picks)
            .unwrap()
            .with_v10(&k10)
            .unwrap()
            .with_v10_head(&kh)
            .unwrap()
            .with_v10_xent16(&kx)
            .unwrap()
            .with_v10_xent_o16(&ko)
            .unwrap()
            .with_q8(&k8)
            .unwrap();
        assert_eq!(pr.launches(), qb.len(), "Q1: profilul = QMD-urile");
        pr.add_step(&vec![1; qb.len()]).unwrap();
        let count = |name: &str| {
            pr.by_prog()
                .iter()
                .find(|g| g.name == name)
                .map_or(0, |g| g.launches)
        };
        for (name, n) in [
            ("mm_tc_v10_tn", 1),
            ("mm_tc_v10n_nn_t2", 1),
            ("xent_o16", 1),
            ("mm_tc_v10_nt", 1),
            ("ln_fwd_h16", 1),
            ("f16_copy", 1),
            ("mm_tc_v7", 0),
            ("mm_tc_v9_tn", 0),
            ("mm_tc_v9_nt", 0),
            ("xent", 0),
            ("xent_h16", 0),
            ("ln_fwd_q8", 24),
        ] {
            assert_eq!(count(name), n, "Q1 lot {bsz}: {name}");
        }
        lines.push(format!(
            "lot {bsz}: {} QMD (= --pas-q8-v10), schimbate doar eroarea / cap-dW / cap-dX (indicii {}..{}), copia dY {mib} MiB dupa copiile v10, zona +{} B",
            qb.len(),
            moved[0],
            moved[2],
            zb.len() - za.len()
        ));
    }
    println!("kt c353 Q1-Q2 CALCUL: {}", lines.join("; "));
}

/// [`board_q8`] + the head programs (`mm_tc_v10_tn`, `mm_tc_v10n_nn`) + `xent_h16` + `xent_o16`.
fn board_q8_cap() -> CommandProcessor {
    let mut cp = board_q8();
    add_cap_programs(&mut cp);
    cp
}

/// The four programs of the f16 head (`--pas-q8-cap`: `mm_tc_v10_tn`, `mm_tc_v10n_nn`, `xent_h16`, `xent_o16`) on `cp`.
fn add_cap_programs(cp: &mut CommandProcessor) {
    use gpu_sim::cmdproc::{MM_TC_V10_DXDW_NEEDS, MM_TC_V10N_DXDW_NEEDS};
    use nvidia_ga104::mm_tc_v10 as v10;
    use nvidia_ga104::xent_h16 as xh;
    use nvidia_ga104::xent_o16 as xo;
    cp.register_program_with_needs(v10::V10_TN.code, c_tn, MM_TC_V10_DXDW_NEEDS);
    cp.register_program_with_needs(v10::V10N_NN.code, c_nn, MM_TC_V10N_DXDW_NEEDS);
    cp.register_program_with_needs(xh::XENT_H16, c_xh, XENT_NEEDS);
    cp.register_program_with_needs(xo::XENT_O16, c_xo, XENT_NEEDS);
    for (va, code) in [
        (PTN, v10::V10_TN.code),
        (PNN, v10::V10N_NN.code),
        (PXH, xh::XENT_H16),
        (PXO, xo::XENT_O16),
    ] {
        cp.mem.write(va, code);
    }
}

/// The simulated board on 5 steps: the 8-bit step with the head on v10 (`cap = false`, T342's binding) or with the
/// F4q chain on top (`cap = true`).
fn sim_run_q8_cap(cap: bool) -> (Run8, usize) {
    let (inputs, targets) = batch();
    let params = initial();
    let plan = plan_mini(&inputs, true);
    let mut cp = board_q8_cap();
    for (va, b) in plan.uploads(&params, &inputs, &targets).unwrap() {
        cp.mem.write(va, &b);
    }
    for (va, b) in plan.mixed_uploads(scale()).unwrap() {
        cp.mem.write(va, &b);
    }
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let mut first = 0x7000u32;
    let mut run = Run8 {
        losses: Vec::new(),
        grad1: Vec::new(),
        after: Vec::new(),
    };
    let mut launches = 0;
    for step in 1..=STEPS {
        let list = plan
            .step_mixed(Recipe::AdamW513, &opt, step, scale())
            .unwrap();
        let list =
            ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(list).unwrap()).unwrap())
                .unwrap();
        let (zone, qmds, picks) =
            pack_tiered_nt_filled(&list, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
        let bytes = 4 * plan.n_params as u64;
        let base = up_mib(HEAP + plan.bytes());
        let p = qt::plan(&list, (plan.w, bytes), (plan.g, bytes), base).unwrap();
        let mut z = zone.clone();
        let qo = if cap {
            finish_q8_cap(&mut z, &list, &qmds, 0, &picks, &p, (plan.w, bytes)).2
        } else {
            finish_q8_head(&mut z, &list, &qmds, 0, &picks, &p, (plan.w, bytes)).1
        };
        launches = qo.len();
        submit(&mut cp, &mut first, &z, &qo).unwrap_or_else(|e| panic!("pasul {step}: {e}"));
        let rows = cp.mem.read_f32s(plan.loss_rows, B * T).unwrap();
        run.losses.push(ts::Outcome::mean_loss(&rows) as f64);
        if step == 1 {
            let inv = 1.0 / scale();
            let g = cp.mem.read_f32s(plan.g, plan.n_params).unwrap();
            let g: Vec<f32> = g.iter().map(|x| x * inv).collect();
            run.grad1 = plan.unflat(&g).unwrap();
        }
    }
    run.after = plan
        .unflat(&cp.mem.read_f32s(plan.w, plan.n_params).unwrap())
        .unwrap();
    (run, launches)
}

/// T353 Q3 (SIMULARE): the mini model, 5 steps — the 8-bit step with the F4q chain = the 8-bit step with the head
/// forward on v10, **bit for bit** (losses, step-1 gradient, weights after 5 steps); `mm_tc_v10_tn`, `mm_tc_v10n_nn`
/// and `xent_o16` ran once per step, `xent_h16` never.
#[test]
fn t353_q3_mini_same_bits() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (a, na) = sim_run_q8_cap(false);
    let ctr = [&RUN_TN, &RUN_NN, &RUN_XO, &RUN_XH];
    let before = ctr.map(|c| c.load(Ordering::SeqCst));
    let (b, nb) = sim_run_q8_cap(true);
    let after = ctr.map(|c| c.load(Ordering::SeqCst));
    let ran: Vec<usize> = after.iter().zip(before).map(|(x, y)| x - y).collect();
    let s = STEPS as usize;
    assert_eq!(
        ran,
        vec![s, s, s, 0],
        "Q3: v10_tn / v10n_nn / xent_o16 pe pas, xent_h16 deloc"
    );
    assert_eq!(nb, na, "Q3: acelasi numar de lansari");
    let lb = |r: &Run8| r.losses.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(lb(&a), lb(&b), "Q3: pierderile");
    for (x, y) in a.grad1.iter().zip(&b.grad1) {
        assert_eq!(bits(x), bits(y), "Q3: gradientul pasului 1");
    }
    for (x, y) in a.after.iter().zip(&b.after) {
        assert_eq!(bits(x), bits(y), "Q3: greutatile dupa 5 pasi");
    }
    println!(
        "kt c353 Q3 SIMULARE: modelul mic, 5 pasi pe 8 biti + capul inainte pe v10 + capul inapoi / eroarea pe f16 ({nb} lansari / pas) = --pas-q8-v10 bit cu bit (pierderi [{}], gradientul pasului 1, greutatile); pe pas 1 mm_tc_v10_tn + 1 mm_tc_v10n_nn + 1 xent_o16",
        b.losses
            .iter()
            .map(|x| format!("{x:.5}"))
            .collect::<Vec<_>>()
            .join(" ")
    );
}

/// T353 Q4 (SIMULARE): one step through RAM (the way the OS binds it: the batch copies first, then the head's
/// `f16_copy`, then the 8-bit weight copies) with the F4q chain = the same step without RAM, bit for bit; the profile
/// (`with_copies` → `with_v10` → `with_v10_head` → `with_v10_xent16` → `with_v10_xent_o16` → `with_q8`) has as many
/// names as QMDs.
#[test]
fn t353_q4_through_ram() {
    use nvidia_ga104::batch_ram as br;
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (inputs, targets) = batch();
    let params = initial();
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let plan = plan_mini(&inputs, true).resident().unwrap();
    let rv = br::via_ram(&plan, &inputs, &targets, STAGE340).unwrap();
    let ml = plan.step_mixed(Recipe::AdamW513, &opt, 1, scale()).unwrap();
    let ml =
        ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(ml).unwrap()).unwrap()).unwrap();
    let (zone, qmds, picks) = br::pack_mixed_fast_via_ram_attn14_tiered_nt_filled(
        &ml,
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
        P3P,
        COPY340,
        ZONE,
        &rv,
    )
    .unwrap();
    let (n_in, n_out) = (rv.copies_in.len(), rv.copies_out.len());
    let bytes = 4 * plan.n_params as u64;
    let base = up_mib(HEAP + plan.bytes());
    let p = qt::plan(&ml, (plan.w, bytes), (plan.g, bytes), base).unwrap();
    let mut z = zone.clone();
    let (_, _, qo, (k10, kh, kx, ko, k8)) =
        finish_q8_cap(&mut z, &ml, &qmds, n_in, &picks, &p, (plan.w, bytes));
    assert_eq!(&qo[..n_in], &qmds[..n_in], "Q4: copiile lotului primele");
    assert_eq!(k10[n_in], V10Kind::Copy, "Q4: apoi f16_copy");
    assert!(
        matches!(k8[n_in + 1], Q8Kind::Weight { .. }),
        "Q4: apoi copiile greutatilor"
    );
    assert_eq!(&qo[qo.len() - n_out..], &qmds[qmds.len() - n_out..]);
    let pr = nvidia_ga104::train_profile::StepProfile::from_mixed(&ml, &picks)
        .unwrap()
        .with_copies(n_in, n_out)
        .unwrap()
        .with_v10(&k10)
        .unwrap()
        .with_v10_head(&kh)
        .unwrap()
        .with_v10_xent16(&kx)
        .unwrap()
        .with_v10_xent_o16(&ko)
        .unwrap()
        .with_q8(&k8)
        .unwrap();
    assert_eq!(pr.launches(), qo.len(), "Q4: profilul");
    let mut cp = board_q8_cap();
    cp.register_program(
        nvidia_ga104::transfer::COPY_B128,
        gpu_sim::cmdproc::copy_b128_on_cpu,
    );
    cp.mem.write(COPY340, nvidia_ga104::transfer::COPY_B128);
    for (va, bb) in plan.uploads(&params, &inputs, &targets).unwrap() {
        cp.mem.write(va, &bb);
    }
    for (va, bb) in plan.mixed_uploads(scale()).unwrap() {
        cp.mem.write(va, &bb);
    }
    cp.mem.write(STAGE340, &rv.staging);
    let mut first = 0x7000u32;
    submit(&mut cp, &mut first, &z, &qo).unwrap();
    let mut staged = vec![0u8; rv.staging.len()];
    cp.mem.read(STAGE340, &mut staged).unwrap();
    let (rows_ram, _) = br::results(&staged, &rv).unwrap();
    let g_ram = cp.mem.read_f32s(plan.g, plan.n_params).unwrap();

    let mut m = mini_step1();
    for (va, code) in [
        (PTN, nvidia_ga104::mm_tc_v10::V10_TN.code),
        (PNN, nvidia_ga104::mm_tc_v10::V10N_NN.code),
        (PXH, nvidia_ga104::xent_h16::XENT_H16),
        (PXO, nvidia_ga104::xent_o16::XENT_O16),
    ] {
        m.cp.mem.write(va, code);
    }
    {
        use gpu_sim::cmdproc::{MM_TC_V10_DXDW_NEEDS, MM_TC_V10N_DXDW_NEEDS};
        m.cp.register_program_with_needs(
            nvidia_ga104::mm_tc_v10::V10_TN.code,
            c_tn,
            MM_TC_V10_DXDW_NEEDS,
        );
        m.cp.register_program_with_needs(
            nvidia_ga104::mm_tc_v10::V10N_NN.code,
            c_nn,
            MM_TC_V10N_DXDW_NEEDS,
        );
        m.cp.register_program_with_needs(nvidia_ga104::xent_h16::XENT_H16, c_xh, XENT_NEEDS);
        m.cp.register_program_with_needs(nvidia_ga104::xent_o16::XENT_O16, c_xo, XENT_NEEDS);
    }
    let pm = q8_mini(&m);
    let bytes_m = 4 * m.plan.n_params as u64;
    let mut zm = m.zone.clone();
    let (_, _, qm, _) = finish_q8_cap(
        &mut zm,
        &m.list,
        &m.qmds,
        0,
        &m.picks,
        &pm,
        (m.plan.w, bytes_m),
    );
    let mut first = 0x7000u32;
    submit(&mut m.cp, &mut first, &zm, &qm).unwrap();
    let rows = m.cp.mem.read_f32s(m.plan.loss_rows, B * T).unwrap();
    let g = m.cp.mem.read_f32s(m.plan.g, m.plan.n_params).unwrap();
    assert_eq!(bits(&rows_ram), bits(&rows), "Q4: pierderile pe randuri");
    assert_eq!(bits(&g_ram), bits(&g), "Q4: gradientul");
    println!(
        "kt c353 Q4 SIMULARE: prin RAM {} QMD (copiile lotului, f16_copy, copiile greutatilor, ..., capul inapoi pe f16), profilul {} nume, pierderea {:.6} si gradientul = fara RAM bit cu bit",
        qo.len(),
        pr.launches(),
        mean(&rows_ram)
    );
}

// ---------------------------------------------------------------------------------------------------------------
// T355c — C-169 S2c (`docs/C-169_PAS_8BITI_PLAN.md` §40, session 342): one step of the mini model finished by
// `q8_train::finish_cols_t_v3` (v3's code at `Q8P.cols_t`; its stand-in takes the column maximum in v3's order) = the
// same step with v1, bit for bit (Y4). Against v2's zone only the q8_cols_t QMDs may differ, and only in the register
// count (the shared memory stays 4 608 B). SIMULARE; nothing here reached a board.

#[test]
fn t355c_mini_step_cols_t_v3() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    use gpu_sim::cmdproc::{Q8_COLS_T_V2_NEEDS, Q8_COLS_T_V3_NEEDS};
    use nvidia_ga104::q8_step::{COLS_T, COLS_T_V2, COLS_T_V3};
    use nvidia_rm570::regs::qmd_v03_00 as q;
    let mut a = mini_step1();
    let pa = q8_mini(&a);
    let mut za = a.zone.clone();
    let (qa, ka) = qt::finish(&mut za, ZONE, &a.list, &a.qmds, 0, &a.picks, &pa, Q8P).unwrap();
    let mut first = 0x7000u32;
    submit(&mut a.cp, &mut first, &za, &qa).unwrap();

    let mut b = mini_step1();
    b.cp.register_program_with_needs(COLS_T_V2.code, c_q8_cols_t, Q8_COLS_T_V2_NEEDS);
    let pb = q8_mini(&b);
    let mut zb = b.zone.clone();
    let (qb, kb) =
        qt::finish_cols_t_v2(&mut zb, ZONE, &b.list, &b.qmds, 0, &b.picks, &pb, Q8P).unwrap();

    let mut c = mini_step1();
    c.cp.register_program_with_needs(COLS_T_V3.code, c_q8_cols_t_v3, Q8_COLS_T_V3_NEEDS);
    assert!(COLS_T_V3.code.len() <= 0x1_0000);
    c.cp.mem.write(Q8P.cols_t, COLS_T_V3.code);
    let pc = q8_mini(&c);
    let mut zc = c.zone.clone();
    let (qc, kc) =
        qt::finish_cols_t_v3(&mut zc, ZONE, &c.list, &c.qmds, 0, &c.picks, &pc, Q8P).unwrap();
    assert_eq!((&qa, &ka), (&qc, &kc), "aceeasi lista de QMD-uri ca v1");
    assert_eq!((&qb, &kb), (&qc, &kc), "aceeasi lista de QMD-uri ca v2");
    let n = nvidia_rm570::QMD_SIZE;
    let want = ka
        .iter()
        .filter(|k| {
            matches!(k, Q8Kind::Weight { prog } | Q8Kind::Round { prog } if *prog == COLS_T.name)
        })
        .count();
    let (mut d1, mut d2) = (0, 0);
    for va in &qa {
        let at = (va - ZONE) as usize;
        if za[at..at + n] != zc[at..at + n] {
            assert_eq!(
                qmd_field(&zc[at..at + n], q::NVC6C0_QMDV03_00_SHARED_MEMORY_SIZE),
                4608
            );
            d1 += 1;
        }
        if zb[at..at + n] != zc[at..at + n] {
            // v2 -> v3: the same shared memory; only the register count may differ
            for f in [
                q::NVC6C0_QMDV03_00_SHARED_MEMORY_SIZE,
                q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER,
            ] {
                assert_eq!(qmd_field(&zb[at..at + n], f), qmd_field(&zc[at..at + n], f));
            }
            d2 += 1;
        }
    }
    assert_eq!(d1, want, "fata de v1: exact QMD-urile lui q8_cols_t");
    assert!(
        d2 == 0 || d2 == want,
        "fata de v2: niciunul sau toate q8_cols_t"
    );
    // the zones outside the QMDs are identical
    assert_eq!(za.len(), zc.len());
    let before = RUN_Q8[2].load(Ordering::SeqCst);
    let mut first = 0x7000u32;
    submit(&mut c.cp, &mut first, &zc, &qc).unwrap();
    assert_eq!(RUN_Q8[2].load(Ordering::SeqCst) - before, want);
    let la = a.cp.mem.read_f32s(a.plan.loss_rows, B * T).unwrap();
    let lc = c.cp.mem.read_f32s(c.plan.loss_rows, B * T).unwrap();
    assert_eq!(bits(&la), bits(&lc), "pierderile");
    let ga = a.cp.mem.read_f32s(a.plan.g, a.plan.n_params).unwrap();
    let gc = c.cp.mem.read_f32s(c.plan.g, c.plan.n_params).unwrap();
    assert_eq!(bits(&ga), bits(&gc), "gradientul");
    println!(
        "kt c355c SIMULARE: pasul mic cu q8_cols_t_v3: aceleasi {} QMD, {want} QMD-uri q8_cols_t schimbate fata de v1 ({d2} fata de v2, doar registrele), pierderea {:.6} si gradientul = v1 bit cu bit",
        qa.len(),
        mean(&lc)
    );
}

// --- T356 (session 343, `docs/C-168_V10_F16_PROPUNERE.md` §32, C-168 v10 F3e): `opt:pas` on `opt_step_h16_v2` (the
// table read once per warp, no walk) — `nvidia_ga104::v10_opt::finish_v2`. CALCUL + SIMULARE; nothing here reached a
// board.

const POH2: u64 = PROGS + 0x1_0000 * 136;
const _: () = assert!(POH2 + 0x1_0000 <= HEAP);

static RUN_OH2: AtomicUsize = AtomicUsize::new(0);

fn c_oh2(l: &mut gpu_sim::cmdproc::Launch<'_>) -> gpu_core::error::GpuResult<()> {
    RUN_OH2.fetch_add(1, Ordering::SeqCst);
    gpu_sim::cmdproc::opt_step_h16_v2_on_cpu(l)
}

/// T356 Z5, CALCUL: #513 lot 2 and lot 6, over F3b and over F3b + the head: the F3d table passes v2 (13 entries, every
/// edge on 256); the `finish_v2` zone = the `finish` zone except, in the `opt:pas` QMD, the program address and the
/// register count; the lists (start-up, step, kinds) are the same; the profile names `opt_step_h16_v2`.
#[test]
fn t356_z5_513() {
    use nvidia_ga104::opt_step_h16 as oh;
    use nvidia_ga104::opt_step_h16_v2 as oh2;
    use nvidia_ga104::train_profile::StepProfile;
    use nvidia_rm570::regs::qmd_v03_00 as q;
    let mut lines = Vec::new();
    for bsz in [2usize, 6] {
        let (plan, l) = list_513(bsz, true);
        let w = (plan.w, 4 * plan.n_params as u64);
        let base = up_mib(VA + (1 << 30) + plan.bytes());
        let v = vs::plan(&l, w, base, vs::narrow_os535).unwrap();
        let o = vo::plan(&l, &v, w).unwrap();
        assert_eq!(o.entries.len(), 13);
        assert!(
            o.entries.iter().all(|e| e.lo % 256 == 0 && e.hi % 256 == 0),
            "Z5: marginile pe 256"
        );
        let a = oh::Args {
            step: o.step,
            tab: 0x100,
            entries: o.entries.clone(),
        };
        assert!(oh2::fits(&a), "Z5: tabelul F3d trece v2");
        let (zone, qmds, picks) =
            pack_tiered_nt_filled(&l, Some(P8), V8R, Some(ALL9), P3P).unwrap();
        let mut z = zone.clone();
        let (qv, kv) = vs::finish(&mut z, ZONE, &l, &qmds, 0, &picks, &v, V10P).unwrap();
        for head in [false, true] {
            let (zb, qb, kh) = if head {
                let h = vh::plan(&l, &v, up_mib(base + v.f16_bytes), true).unwrap();
                let mut zh = z.clone();
                let first = qv.len() - l.len();
                let (qh, kh) = vh::finish(&mut zh, ZONE, &l, &qv, first, &picks, &h, HP).unwrap();
                (zh, qh, Some(kh))
            } else {
                (z.clone(), qv.clone(), None)
            };
            let mut z1 = zb.clone();
            let mut z2 = zb.clone();
            let r1 = vo::finish(&mut z1, ZONE, &l, &qmds, 0, &qb, &o, &v, POH).unwrap();
            let r2 = vo::finish_v2(&mut z2, ZONE, &l, &qmds, 0, &qb, &o, &v, POH2).unwrap();
            assert_eq!(r1, r2, "Z5: aceleasi liste");
            assert_eq!(z1.len(), z2.len());
            let qo = (qmds[o.index] - ZONE) as usize;
            let diff: Vec<usize> = (0..z1.len()).filter(|i| z1[*i] != z2[*i]).collect();
            assert!(
                diff.iter().all(|i| (qo..qo + 0x100).contains(i)),
                "Z5 lot {bsz}: alti octeti decat QMD-ul opt:pas"
            );
            let (q1, q2) = (&z1[qo..qo + 0x100], &z2[qo..qo + 0x100]);
            assert_eq!(
                qmd_field(q2, q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER),
                POH2 & 0xffff_ffff
            );
            assert_eq!(
                qmd_field(q2, q::NVC6C0_QMDV03_00_REGISTER_COUNT_V),
                u64::from(oh2::REGISTERS)
            );
            assert_eq!(
                qmd_field(q1, q::NVC6C0_QMDV03_00_REGISTER_COUNT_V),
                u64::from(nvidia_ga104::opt_step::REGISTERS)
            );
            for va in &qb {
                let at = (va - ZONE) as usize;
                assert_eq!(step_fields(&z2, at), step_fields(&z1, at), "Z5: treapta");
            }
            let mut pr = StepProfile::from_mixed(&l, &picks)
                .unwrap()
                .with_v10(&kv)
                .unwrap();
            if let Some(kh) = &kh {
                pr = pr.with_v10_head(kh).unwrap();
            }
            let pr = pr.with_v10_opt_v2(&r2.kinds).unwrap();
            let progs = {
                let mut p = pr.clone();
                p.add_step(&vec![1; r2.step.len()]).unwrap();
                p.by_prog()
            };
            let cnt = |n: &str| progs.iter().find(|g| g.name == n).map_or(0, |g| g.launches);
            assert_eq!(
                (cnt("opt_step_h16_v2"), cnt("opt_step_h16"), cnt("opt_step")),
                (1, 0, 0)
            );
            lines.push(format!(
                "lot {bsz}{}: {} lansari / pas, {} octeti diferiti fata de F3d (QMD opt:pas)",
                if head { " + cap" } else { "" },
                r2.step.len(),
                diff.len()
            ));
        }
    }
    println!("kt c356 Z5 CALCUL: {}", lines.join("; "));
}

/// T356 Z6, SIMULARE: the mini model, 5 steps: F3e (`finish_v2`) = F3d = F3b **bit for bit**, with and without the
/// head; `opt_step_h16_v2` ran once per step, `opt_step_h16` never.
#[test]
fn t356_z6_mini_same_bits() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mut lines = Vec::new();
    for head in [false, true] {
        let a = run_f3d(false, head, true);
        let before = [&RUN_OH, &RUN_OH2].map(|c| c.load(Ordering::SeqCst));
        let c = run_f3d_any(true, head, true, true);
        let after = [&RUN_OH, &RUN_OH2].map(|c| c.load(Ordering::SeqCst));
        same(
            &a,
            &c,
            if head {
                "F3e + cap = F3b + cap"
            } else {
                "F3e = F3b"
            },
        );
        let ran: Vec<usize> = after.iter().zip(before).map(|(x, y)| x - y).collect();
        assert_eq!(ran, [0, STEPS as usize], "Z6: opt_step_h16_v2 pe pas");
        assert_eq!(c.launches, a.launches - 3);
        lines.push(format!(
            "{}: {} lansari / pas (F3b {}), opt_step_h16_v2 {}",
            if head { "cu capul" } else { "fara cap" },
            c.launches,
            a.launches,
            ran[1]
        ));
    }
    println!(
        "kt c356 Z6 SIMULARE: F3e = F3b bit cu bit (pierderi, gradientul pasului 1, greutatile); {}",
        lines.join("; ")
    );
}

// --- T359 (session 345, `docs/C-169_PAS_8BITI_PLAN.md` §43, C-169 S5-B): the weight copies of the 8-bit step made by
// `q8_rows_cm` + `q8_cols_t` (`q8_train::finish_rows_cm`) instead of `q8_rows` + `q8_colmax` + `q8_cols_t`. CALCUL +
// SIMULARE; nothing here reached a board.

const PRCM: u64 = PROGS + 0x1_0000 * 137;
const _: () = assert!(PRCM + 0x1_0000 <= HEAP);

static RUN_RCM: AtomicUsize = AtomicUsize::new(0);

fn c_rcm(l: &mut gpu_sim::cmdproc::Launch<'_>) -> gpu_core::error::GpuResult<()> {
    RUN_RCM.fetch_add(1, Ordering::SeqCst);
    gpu_sim::cmdproc::q8_rows_cm_on_cpu(l)
}

/// The simulated board on 5 steps of the 8-bit step (v2's `q8_cols_t`), with the weight copies on `q8_rows_cm` or not.
/// Returns the run, the QMDs of one step and the kinds of the last step.
fn sim_run_q8_rcm(rcm: bool) -> (Run8, usize, Vec<Q8Kind>) {
    use gpu_sim::cmdproc::{Q8_COLS_T_V2_NEEDS, Q8_ROWS_CM_NEEDS};
    use nvidia_ga104::q8_step::{COLS_T_V2, ROWS_CM};
    let (inputs, targets) = batch();
    let params = initial();
    let plan = plan_mini(&inputs, true);
    let mut cp = board_q8();
    cp.register_program_with_needs(COLS_T_V2.code, c_q8_cols_t, Q8_COLS_T_V2_NEEDS);
    cp.mem.write(Q8P.cols_t, COLS_T_V2.code);
    cp.register_program_with_needs(ROWS_CM.code, c_rcm, Q8_ROWS_CM_NEEDS);
    assert!(ROWS_CM.code.len() <= 0x1_0000);
    cp.mem.write(PRCM, ROWS_CM.code);
    for (va, b) in plan.uploads(&params, &inputs, &targets).unwrap() {
        cp.mem.write(va, &b);
    }
    for (va, b) in plan.mixed_uploads(scale()).unwrap() {
        cp.mem.write(va, &b);
    }
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let mut first = 0x7000u32;
    let mut run = Run8 {
        losses: Vec::new(),
        grad1: Vec::new(),
        after: Vec::new(),
    };
    let (mut launches, mut kinds) = (0, Vec::new());
    for step in 1..=STEPS {
        let list = plan
            .step_mixed(Recipe::AdamW513, &opt, step, scale())
            .unwrap();
        let list =
            ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(list).unwrap()).unwrap())
                .unwrap();
        let (zone, qmds, picks) =
            pack_tiered_nt_filled(&list, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
        let bytes = 4 * plan.n_params as u64;
        let base = up_mib(HEAP + plan.bytes());
        let p = qt::plan(&list, (plan.w, bytes), (plan.g, bytes), base).unwrap();
        let mut z = zone.clone();
        let (qo, k) = if rcm {
            qt::finish_rows_cm(&mut z, ZONE, &list, &qmds, 0, &picks, &p, Q8P, PRCM, 2).unwrap()
        } else {
            qt::finish_cols_t_v2(&mut z, ZONE, &list, &qmds, 0, &picks, &p, Q8P).unwrap()
        };
        launches = qo.len();
        kinds = k;
        submit(&mut cp, &mut first, &z, &qo).unwrap_or_else(|e| panic!("pasul {step}: {e}"));
        let rows = cp.mem.read_f32s(plan.loss_rows, B * T).unwrap();
        run.losses.push(ts::Outcome::mean_loss(&rows) as f64);
        if step == 1 {
            let inv = 1.0 / scale();
            let g = cp.mem.read_f32s(plan.g, plan.n_params).unwrap();
            let g: Vec<f32> = g.iter().map(|x| x * inv).collect();
            run.grad1 = plan.unflat(&g).unwrap();
        }
    }
    run.after = plan
        .unflat(&cp.mem.read_f32s(plan.w, plan.n_params).unwrap())
        .unwrap();
    (run, launches, kinds)
}

/// T359b S3, SIMULARE: the mini model, 5 steps — the weight copies on `q8_rows_cm` = the 8-bit step with v2, bit for bit
/// (losses, step-1 gradient, weights after 5 steps); one QMD fewer per Linear and step; `q8_rows_cm` ran once per Linear
/// and step, `q8_colmax` / `q8_rows` only for the activations. Refusals leave the zone as it was.
#[test]
fn t359b_mini_rows_cm() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let s = STEPS as usize;
    let r0 = [
        RUN_Q8[0].load(Ordering::SeqCst),
        RUN_Q8[1].load(Ordering::SeqCst),
    ];
    let (a, na, ka) = sim_run_q8_rcm(false);
    let r1 = [
        RUN_Q8[0].load(Ordering::SeqCst),
        RUN_Q8[1].load(Ordering::SeqCst),
    ];
    let c0 = RUN_RCM.load(Ordering::SeqCst);
    let (b, nb, kb) = sim_run_q8_rcm(true);
    let c1 = RUN_RCM.load(Ordering::SeqCst);
    let r2 = [
        RUN_Q8[0].load(Ordering::SeqCst),
        RUN_Q8[1].load(Ordering::SeqCst),
    ];
    let linears = ka
        .iter()
        .filter(|k| matches!(k, Q8Kind::Weight { prog } if *prog == "q8_rows"))
        .count();
    assert_eq!(linears, 8, "S3: 8 Linear in modelul mic");
    assert_eq!(nb, na - linears, "S3: un QMD mai putin pe Linear");
    let w = |k: &[Q8Kind], name: &str| {
        k.iter()
            .filter(|x| matches!(x, Q8Kind::Weight { prog } if *prog == name))
            .count()
    };
    assert_eq!(
        (
            w(&kb, "q8_rows_cm"),
            w(&kb, "q8_cols_t"),
            w(&kb, "q8_rows"),
            w(&kb, "q8_colmax")
        ),
        (linears, linears, 0, 0),
        "S3: copiile greutatilor"
    );
    assert_eq!(
        c1 - c0,
        s * linears,
        "S3: q8_rows_cm rulat o data pe Linear si pas"
    );
    assert_eq!(
        [
            r1[0] - r0[0] - (r2[0] - r1[0]),
            r1[1] - r0[1] - (r2[1] - r1[1])
        ],
        [s * linears, s * linears],
        "S3: q8_rows / q8_colmax doar pentru activari"
    );
    let lb = |r: &Run8| r.losses.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(lb(&a), lb(&b), "S3: pierderile");
    for (x, y) in a.grad1.iter().zip(&b.grad1) {
        assert_eq!(bits(x), bits(y), "S3: gradientul pasului 1");
    }
    for (x, y) in a.after.iter().zip(&b.after) {
        assert_eq!(bits(x), bits(y), "S3: greutatile dupa 5 pasi");
    }
    // the profile takes the new names
    let m1 = mini_step1();
    let pr = nvidia_ga104::train_profile::StepProfile::from_mixed(&m1.list, &m1.picks)
        .unwrap()
        .with_q8(&kb)
        .unwrap();
    assert_eq!(pr.launches(), nb);

    // refusals: another cols_t version, a missing / unaligned program; the zone is left as it was
    let m = mini_step1();
    let p = q8_mini(&m);
    for (va, v) in [(PRCM, 1u8), (PRCM, 4), (0, 2), (PRCM + 0x80, 2)] {
        let mut z = m.zone.clone();
        assert!(
            qt::finish_rows_cm(&mut z, ZONE, &m.list, &m.qmds, 0, &m.picks, &p, Q8P, va, v)
                .is_err()
        );
        assert_eq!(z, m.zone, "refuzul nu atinge zona");
    }
    println!(
        "kt c359b S3 SIMULARE: modelul mic, 5 pasi: copiile greutatilor pe q8_rows_cm ({nb} QMD / pas, azi {na}) = pasul pe 8 biti cu v2 bit cu bit (pierderi [{}], gradientul pasului 1, greutatile); q8_rows_cm rulat {} ori",
        b.losses
            .iter()
            .map(|x| format!("{x:.6}"))
            .collect::<Vec<_>>()
            .join(", "),
        c1 - c0
    );
}

/// T359c S3, CALCUL: #513 lot 2 and 6 — `finish_rows_cm` gives 48 QMDs fewer than `finish_cols_t_v2` (820 -> 772 without
/// the head), the same list otherwise: every QMD of the v2 list that is not a weight copy appears in the same order.
#[test]
fn t359c_513_rows_cm() {
    for bsz in [2usize, 6] {
        let (plan, l) = list_513(bsz, true);
        let bytes = 4 * plan.n_params as u64;
        let base = up_mib(VA + (1 << 30) + plan.bytes());
        let p = qt::plan(&l, (plan.w, bytes), (plan.g, bytes), base).unwrap();
        assert_eq!(p.weight_launches_rows_cm().unwrap().len(), 96, "96 lansari");
        let (zone, qmds, picks) =
            pack_tiered_nt_filled(&l, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
        let mut za = zone.clone();
        let (qa, ka) = qt::finish_cols_t_v2(&mut za, ZONE, &l, &qmds, 0, &picks, &p, Q8P).unwrap();
        let mut zb = zone.clone();
        let (qb, kb) =
            qt::finish_rows_cm(&mut zb, ZONE, &l, &qmds, 0, &picks, &p, Q8P, PRCM, 2).unwrap();
        assert_eq!(qb.len() + 48, qa.len(), "lot {bsz}: 48 QMD-uri mai putin");
        let not_w = |k: &Q8Kind| !matches!(k, Q8Kind::Weight { .. });
        assert_eq!(
            ka.iter().filter(|k| not_w(k)).collect::<Vec<_>>(),
            kb.iter().filter(|k| not_w(k)).collect::<Vec<_>>(),
            "aceeasi lista in afara copiilor"
        );
        assert_eq!(ka.iter().filter(|k| !not_w(k)).count(), 144);
        assert_eq!(kb.iter().filter(|k| !not_w(k)).count(), 96);
        println!(
            "kt c359c CALCUL: #513 lot {bsz}: {} QMD pe pas cu q8_rows_cm (v2: {}), zona {} B (v2: {} B)",
            qb.len(),
            qa.len(),
            zb.len(),
            za.len()
        );
    }
}

// T363 — C-168 v10 F4h (`docs/C-168_V10_F16_PROPUNERE.md` §38, session 347): `eroarea` on `xent_r3` (the row in
// registers without per-value conditions when v = 16 384, the `xent_o16` loop otherwise; the same bits as `xent_r`).

use nvidia_ga104::v10_xent_r3::{self as vr3, R3Kind};

const PX3: u64 = PROGS + 0x1_0000 * 138;
const _: () = assert!(PX3 + 0x1_0000 <= HEAP);

static RUN_X3: AtomicUsize = AtomicUsize::new(0);

fn c_x3(l: &mut gpu_sim::cmdproc::Launch<'_>) -> gpu_core::error::GpuResult<()> {
    RUN_X3.fetch_add(1, Ordering::SeqCst);
    gpu_sim::cmdproc::xent_r3_on_cpu(l)
}

/// [`board_xent_r`] + `xent_r3` at [`PX3`].
fn board_xent_r3() -> CommandProcessor {
    use nvidia_ga104::xent_r3 as x3;
    let mut cp = board_xent_r();
    cp.register_program_with_needs(x3::XENT_R3, c_x3, gpu_sim::cmdproc::XENT_R3_NEEDS);
    cp.mem.write(PX3, x3::XENT_R3);
    cp
}

/// T363 H4 (CALCUL): #513 lot 2 / 6 over F4e: the zone = the F4f zone (`xent_r`) except the program address and the
/// register count of the `eroarea` QMD; the same list (432 / with F3d 419 launches with the batch copies); the SM steps
/// kept; the profile renames `xent_o16` → `xent_r3`.
#[test]
fn t363_h4_513() {
    use nvidia_ga104::train_profile::StepProfile;
    use nvidia_ga104::xent_r3 as x3;
    use nvidia_rm570::regs::qmd_v03_00 as q;
    let mut lines = Vec::new();
    for bsz in [2usize, 6] {
        let (plan, l) = list_513(bsz, true);
        let w = (plan.w, 4 * plan.n_params as u64);
        let base = up_mib(VA + (1 << 30) + plan.bytes());
        let v = vs::plan(&l, w, base, vs::narrow_os535).unwrap();
        let h = vh::plan(&l, &v, up_mib(base + v.f16_bytes), true).unwrap();
        let (zone, qmds, picks) =
            pack_tiered_nt_filled(&l, Some(P8), V8R, Some(ALL9), P3P).unwrap();
        let mut z = zone.clone();
        let (qv, kv) = vs::finish(&mut z, ZONE, &l, &qmds, 0, &picks, &v, V10P).unwrap();
        let first = qv.len() - l.len();
        let (qh, kh) = vh::finish(&mut z, ZONE, &l, &qv, first, &picks, &h, HP).unwrap();
        let (qx, kx) = vx::finish(&mut z, ZONE, &l, &qh, &kh, first, &h, PXH).unwrap();
        let ko = vo16::finish(&mut z, ZONE, &l, &qx, first, &h, PXO).unwrap();
        let mut zr = z.clone();
        vr::finish(&mut zr, ZONE, &l, &qx, first, &h, PXO, PXR).unwrap();
        let k3 = vr3::finish(&mut z, ZONE, &l, &qx, first, &h, PXO, PX3).unwrap();
        let xi = first + h.xent;
        assert_eq!(k3.len(), qx.len());
        assert_eq!(k3[xi], R3Kind::XentR3);
        assert_eq!(k3.iter().filter(|k| **k != R3Kind::Same).count(), 1);
        let xo_ = (qx[xi] - ZONE) as usize;
        let changed: Vec<usize> = (0..z.len()).filter(|i| z[*i] != zr[*i]).collect();
        assert!(
            !changed.is_empty() && changed.iter().all(|i| (xo_..xo_ + 0x100).contains(i)),
            "H4 lot {bsz}: fata de F4f doar QMD-ul eroarea"
        );
        assert!(changed.len() <= 3, "H4 lot {bsz}: {} octeti", changed.len());
        let qq = &z[xo_..xo_ + 0x100];
        assert_eq!(
            qmd_field(qq, q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER),
            PX3 & 0xffff_ffff
        );
        assert_eq!(
            qmd_field(qq, q::NVC6C0_QMDV03_00_REGISTER_COUNT_V),
            u64::from(x3::REGISTERS)
        );
        for va in &qx {
            assert_eq!(
                step_fields(&z, (va - ZONE) as usize),
                step_fields(&zr, (va - ZONE) as usize),
                "H4: treapta pastrata"
            );
        }
        let o = vo::plan(&l, &v, w).unwrap();
        let mut zo = z.clone();
        let out = vo::finish(&mut zo, ZONE, &l, &qmds, 0, &qx, &o, &v, POH).unwrap();
        assert_eq!(out.step.len(), qmds.len(), "H4: cu F3d = P3p");
        let pv = StepProfile::from_mixed(&l, &picks)
            .unwrap()
            .with_v10(&kv)
            .unwrap()
            .with_v10_head(&kh)
            .unwrap()
            .with_v10_xent16(&kx)
            .unwrap()
            .with_v10_xent_o16(&ko)
            .unwrap()
            .with_v10_xent_r3(&k3)
            .unwrap();
        assert_eq!(pv.launches(), qx.len(), "H4: profilul = QMD-urile");
        lines.push(format!(
            "lot {bsz}: {} lansari / pas (= F4f), cu F3d {}; fata de F4f {} octeti schimbati (program + registre in QMD-ul eroarea)",
            qx.len(),
            out.step.len(),
            changed.len()
        ));
    }
    println!("kt c363 H4 CALCUL: {}", lines.join("; "));
}

/// The mini model, 5 fast mixed steps over F4e (`xent_o16`), with the `eroarea` QMD moved to `xent_r3`.
fn run_r3() -> Out {
    let (inputs, targets) = batch();
    let params = initial();
    let plan = plan_mini(&inputs, true);
    let mut cp = board_xent_r3();
    for (va, b) in plan.uploads(&params, &inputs, &targets).unwrap() {
        cp.mem.write(va, &b);
    }
    for (va, b) in plan.mixed_uploads(scale()).unwrap() {
        cp.mem.write(va, &b);
    }
    let opt_w = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let w = (plan.w, 4 * plan.n_params as u64);
    let base = up_mib(HEAP + plan.bytes());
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
            .step_mixed(Recipe::AdamW513, &opt_w, step_no, scale())
            .unwrap();
        let list =
            ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(list).unwrap()).unwrap())
                .unwrap();
        let (mut zone, qmds, picks) =
            pack_tiered_nt_filled(&list, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
        let v = vs::plan(&list, w, base, vs::narrow_os535).unwrap();
        let (q, _) = vs::finish(&mut zone, ZONE, &list, &qmds, 0, &picks, &v, V10P).unwrap();
        let h = vh::plan(&list, &v, up_mib(base + v.f16_bytes), true).unwrap();
        let first_i = q.len() - list.len();
        let (q, kh) = vh::finish(&mut zone, ZONE, &list, &q, first_i, &picks, &h, HP).unwrap();
        let (q, _) = vx::finish(&mut zone, ZONE, &list, &q, &kh, first_i, &h, PXH).unwrap();
        vo16::finish(&mut zone, ZONE, &list, &q, first_i, &h, PXO).unwrap();
        vr3::finish(&mut zone, ZONE, &list, &q, first_i, &h, PXO, PX3).unwrap();
        out.picks = picks;
        out.launches = q.len();
        submit(&mut cp, &mut first, &zone, &q).unwrap();
        out.losses
            .push(cp.mem.read_f32s(plan.loss_rows, B * T).unwrap());
        if step_no == 1 {
            out.grad1 = cp.mem.read_f32s(plan.g, plan.n_params).unwrap();
        }
    }
    out.weights = cp.mem.read_f32s(plan.w, plan.n_params).unwrap();
    out
}

/// T363 H4 (SIMULARE): the mini model, 5 steps: `eroarea` on `xent_r3` = on `xent_r` (F4f) = on `xent_o16` (F4e)
/// **bit for bit** (losses, step-1 gradients, final weights); `xent_r3` ran once per step, the other two not at all.
#[test]
fn t363_h4_mini_same_bits() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let r = run_r(true);
    let before = [&RUN_XO, &RUN_XR, &RUN_X3].map(|c| c.load(Ordering::SeqCst));
    let c = run_r3();
    let after = [&RUN_XO, &RUN_XR, &RUN_X3].map(|c| c.load(Ordering::SeqCst));
    same(&r, &c, "F3b + cap + xent_r3 = F3b + cap + xent_r");
    let ran: Vec<usize> = after.iter().zip(before).map(|(x, y)| x - y).collect();
    assert_eq!(
        ran,
        [0, 0, STEPS as usize],
        "H4: xent_r3 pe pas, xent_o16 / xent_r deloc"
    );
    assert_eq!(c.launches, r.launches, "H4: aceleasi lansari");
    println!(
        "kt c363 H4 SIMULARE: modelul mic, 5 pasi, xent_r3 = F4f bit cu bit (pierderi, gradientul pasului 1, greutatile); {} lansari / pas, xent_r3 {} in 5 pasi",
        c.launches, ran[2]
    );
}

/// T363 (binding): refusals leave the zone as it was — the program checks, and `eroarea` already moved to `xent_r`
/// (F4h replaces F4f, it does not go after it).
#[test]
fn t363_h4_refusals() {
    let (inputs, _) = batch();
    let plan = plan_mini(&inputs, true);
    let opt = AdamW::new(&initial(), LR, 0.9, 0.999, 1e-8, 0.1);
    let l = plan.step_mixed(Recipe::AdamW513, &opt, 1, scale()).unwrap();
    let l = ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(l).unwrap()).unwrap()).unwrap();
    let w = (plan.w, 4 * plan.n_params as u64);
    let base = up_mib(HEAP + plan.bytes());
    let v = vs::plan(&l, w, base, vs::narrow_os535).unwrap();
    let (mut zone, qmds, picks) =
        pack_tiered_nt_filled(&l, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
    let (qv, _) = vs::finish(&mut zone, ZONE, &l, &qmds, 0, &picks, &v, V10P).unwrap();
    let h = vh::plan(&l, &v, up_mib(base + v.f16_bytes), true).unwrap();
    let first = qv.len() - l.len();
    let (qh, kh) = vh::finish(&mut zone, ZONE, &l, &qv, first, &picks, &h, HP).unwrap();
    let (qx, _) = vx::finish(&mut zone, ZONE, &l, &qh, &kh, first, &h, PXH).unwrap();
    vo16::finish(&mut zone, ZONE, &l, &qx, first, &h, PXO).unwrap();
    let mut n = 0;
    for (from, p) in [
        (PXO, 0u64),
        (PXO, PX3 + 4),
        (0, PX3),
        (PXO, PXO),
        (PXR, PX3),
    ] {
        let mut z = zone.clone();
        assert!(vr3::finish(&mut z, ZONE, &l, &qx, first, &h, from, p).is_err());
        assert_eq!(z, zone, "zona atinsa");
        n += 1;
    }
    let mut zr = zone.clone();
    vr::finish(&mut zr, ZONE, &l, &qx, first, &h, PXO, PXR).unwrap();
    let keep = zr.clone();
    assert!(vr3::finish(&mut zr, ZONE, &l, &qx, first, &h, PXO, PX3).is_err());
    assert_eq!(zr, keep, "dupa F4f: refuz, zona neatinsa");
    n += 1;
    println!("kt c363 H4 legare: {n} refuzuri, zona neatinsa la fiecare");
}

// T364 — C-169 S6 (`docs/C-169_PAS_8BITI_PLAN.md` §46, session 348): the dY of every dX / dW pair read once —
// `q8_rows_cm(dY)` in the dX job (rows into qa / sa, partial column maxima into part), no `q8_colmax(dY)` in the dW job
// (`q8_train::finish_dy_cm`). CALCUL + SIMULARE; nothing here reached a board.

/// The simulated board on 5 steps of the 8-bit step: `cols_t` 2 or 3, the weight copies on `q8_rows_cm` (`wcm`) or
/// not, the dY pairs on `q8_rows_cm` (`dcm`) or not. Returns the run, the QMDs of one step, the kinds of the last step
/// and how many times `q8_rows_cm` ran.
fn sim_run_q8_dy(cols_t: u8, wcm: bool, dcm: bool) -> (Run8, usize, Vec<Q8Kind>, usize) {
    use gpu_sim::cmdproc::{Q8_COLS_T_V2_NEEDS, Q8_COLS_T_V3_NEEDS, Q8_ROWS_CM_NEEDS};
    use nvidia_ga104::q8_step::{COLS_T_V2, COLS_T_V3, ROWS_CM};
    let (inputs, targets) = batch();
    let params = initial();
    let plan = plan_mini(&inputs, true);
    let mut cp = board_q8();
    if cols_t == 3 {
        cp.register_program_with_needs(COLS_T_V3.code, c_q8_cols_t_v3, Q8_COLS_T_V3_NEEDS);
        cp.mem.write(Q8P.cols_t, COLS_T_V3.code);
    } else {
        cp.register_program_with_needs(COLS_T_V2.code, c_q8_cols_t, Q8_COLS_T_V2_NEEDS);
        cp.mem.write(Q8P.cols_t, COLS_T_V2.code);
    }
    cp.register_program_with_needs(ROWS_CM.code, c_rcm, Q8_ROWS_CM_NEEDS);
    cp.mem.write(PRCM, ROWS_CM.code);
    for (va, b) in plan.uploads(&params, &inputs, &targets).unwrap() {
        cp.mem.write(va, &b);
    }
    for (va, b) in plan.mixed_uploads(scale()).unwrap() {
        cp.mem.write(va, &b);
    }
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let mut first = 0x7000u32;
    let mut run = Run8 {
        losses: Vec::new(),
        grad1: Vec::new(),
        after: Vec::new(),
    };
    let c0 = RUN_RCM.load(Ordering::SeqCst);
    let (mut launches, mut kinds) = (0, Vec::new());
    for step in 1..=STEPS {
        let list = plan
            .step_mixed(Recipe::AdamW513, &opt, step, scale())
            .unwrap();
        let list =
            ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(list).unwrap()).unwrap())
                .unwrap();
        let (zone, qmds, picks) =
            pack_tiered_nt_filled(&list, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
        let bytes = 4 * plan.n_params as u64;
        let base = up_mib(HEAP + plan.bytes());
        let p = qt::plan(&list, (plan.w, bytes), (plan.g, bytes), base).unwrap();
        let mut z = zone.clone();
        let (qo, k) = match (wcm, dcm, cols_t) {
            (_, true, v) => {
                qt::finish_dy_cm(&mut z, ZONE, &list, &qmds, 0, &picks, &p, Q8P, PRCM, v, wcm)
                    .unwrap()
            }
            (true, false, v) => {
                qt::finish_rows_cm(&mut z, ZONE, &list, &qmds, 0, &picks, &p, Q8P, PRCM, v).unwrap()
            }
            (false, false, 3) => {
                qt::finish_cols_t_v3(&mut z, ZONE, &list, &qmds, 0, &picks, &p, Q8P).unwrap()
            }
            (false, false, _) => {
                qt::finish_cols_t_v2(&mut z, ZONE, &list, &qmds, 0, &picks, &p, Q8P).unwrap()
            }
        };
        launches = qo.len();
        kinds = k;
        submit(&mut cp, &mut first, &z, &qo).unwrap_or_else(|e| panic!("pasul {step}: {e}"));
        let rows = cp.mem.read_f32s(plan.loss_rows, B * T).unwrap();
        run.losses.push(ts::Outcome::mean_loss(&rows) as f64);
        if step == 1 {
            let inv = 1.0 / scale();
            let g = cp.mem.read_f32s(plan.g, plan.n_params).unwrap();
            let g: Vec<f32> = g.iter().map(|x| x * inv).collect();
            run.grad1 = plan.unflat(&g).unwrap();
        }
    }
    run.after = plan
        .unflat(&cp.mem.read_f32s(plan.w, plan.n_params).unwrap())
        .unwrap();
    let ran = RUN_RCM.load(Ordering::SeqCst) - c0;
    (run, launches, kinds, ran)
}

fn round_count(k: &[Q8Kind], name: &str) -> usize {
    k.iter()
        .filter(|x| matches!(x, Q8Kind::Round { prog } if *prog == name))
        .count()
}

/// T364a D3 / D4, SIMULARE: the mini model, 5 steps — S6 = the 8-bit step without it, bit for bit (losses, step-1
/// gradient, weights after 5 steps), with v2 and v3, with and without S5-B; one QMD fewer per dX / dW pair; refusals
/// leave the zone as it was.
#[test]
fn t364a_mini_dy_cm() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let m = mini_step1();
    let p = q8_mini(&m);
    let pairs = p.dy_pairs();
    let dx = p
        .jobs
        .iter()
        .filter(|f| f.product == nvidia_ga104::q8_linear::Product::Dx)
        .count();
    assert!(!pairs.is_empty(), "D3: modelul mic are perechi dX / dW");
    assert_eq!(pairs.len(), dx, "D3: fiecare dX are perechea lui dW");
    let s = STEPS as usize;
    let lb = |r: &Run8| r.losses.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let mut lines = Vec::new();
    for (v, wcm) in [(2u8, false), (3, false), (2, true), (3, true)] {
        let (a, na, ka, ra) = sim_run_q8_dy(v, wcm, false);
        let (b, nb, kb, rb) = sim_run_q8_dy(v, wcm, true);
        assert_eq!(nb + pairs.len(), na, "D3: un QMD mai putin pe pereche");
        assert_eq!(
            round_count(&kb, "q8_rows_cm"),
            pairs.len(),
            "D3: q8_rows_cm in locul lui q8_rows(dY)"
        );
        assert_eq!(
            round_count(&ka, "q8_rows") - round_count(&kb, "q8_rows"),
            pairs.len()
        );
        assert_eq!(
            round_count(&ka, "q8_colmax") - round_count(&kb, "q8_colmax"),
            pairs.len()
        );
        assert_eq!(
            rb - ra,
            s * pairs.len(),
            "D3: q8_rows_cm rulat o data pe pereche si pas"
        );
        assert_eq!(lb(&a), lb(&b), "D3: pierderile (v{v}, S5-B {wcm})");
        for (x, y) in a.grad1.iter().zip(&b.grad1) {
            assert_eq!(
                bits(x),
                bits(y),
                "D3: gradientul pasului 1 (v{v}, S5-B {wcm})"
            );
        }
        for (x, y) in a.after.iter().zip(&b.after) {
            assert_eq!(
                bits(x),
                bits(y),
                "D3: greutatile dupa 5 pasi (v{v}, S5-B {wcm})"
            );
        }
        // the profile takes the list
        let m1 = mini_step1();
        let pr = nvidia_ga104::train_profile::StepProfile::from_mixed(&m1.list, &m1.picks)
            .unwrap()
            .with_q8(&kb)
            .unwrap();
        assert_eq!(pr.launches(), nb);
        lines.push(format!("v{v} S5-B {wcm}: {nb} QMD / pas (fara S6 {na})"));
        if v == 2 && !wcm {
            lines.push(format!(
                "pierderi [{}]",
                b.losses
                    .iter()
                    .map(|x| format!("{x:.6}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
    }
    // D4: refusals (another cols_t, a missing / unaligned program); the zone is left as it was
    for (va, v) in [(PRCM, 1u8), (PRCM, 4), (0, 2), (PRCM + 0x80, 3)] {
        for wcm in [false, true] {
            let mut z = m.zone.clone();
            assert!(
                qt::finish_dy_cm(
                    &mut z, ZONE, &m.list, &m.qmds, 0, &m.picks, &p, Q8P, va, v, wcm
                )
                .is_err()
            );
            assert_eq!(z, m.zone, "D4: refuzul nu atinge zona");
        }
    }
    println!(
        "kt c364a D3 SIMULARE: modelul mic, 5 pasi, {} perechi dX / dW: S6 = pasul pe 8 biti fara S6 bit cu bit (pierderi, gradientul pasului 1, greutatile); {}",
        pairs.len(),
        lines.join("; ")
    );
}

/// T364b D1 / D2, CALCUL: #513 lot 2 and 6 — 48 pairs, 48 QMDs fewer (with and without S5-B), the same list otherwise:
/// every QMD that is not `q8_rows(dY)` / `q8_colmax(dY)` appears in the same order, a `q8_rows_cm` in place of each
/// `q8_rows(dY)`.
#[test]
fn t364b_513_dy_cm() {
    for bsz in [2usize, 6] {
        let (plan, l) = list_513(bsz, true);
        let bytes = 4 * plan.n_params as u64;
        let base = up_mib(VA + (1 << 30) + plan.bytes());
        let p = qt::plan(&l, (plan.w, bytes), (plan.g, bytes), base).unwrap();
        let pairs = p.dy_pairs();
        assert_eq!(pairs.len(), 48, "D1: lot {bsz}: 48 perechi");
        let (zone, qmds, picks) =
            pack_tiered_nt_filled(&l, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
        let mut lines = Vec::new();
        for wcm in [false, true] {
            let mut za = zone.clone();
            let (qa, ka) = if wcm {
                qt::finish_rows_cm(&mut za, ZONE, &l, &qmds, 0, &picks, &p, Q8P, PRCM, 3).unwrap()
            } else {
                qt::finish_cols_t_v3(&mut za, ZONE, &l, &qmds, 0, &picks, &p, Q8P).unwrap()
            };
            let mut zb = zone.clone();
            let (qb, kb) =
                qt::finish_dy_cm(&mut zb, ZONE, &l, &qmds, 0, &picks, &p, Q8P, PRCM, 3, wcm)
                    .unwrap();
            assert_eq!(
                qb.len() + 48,
                qa.len(),
                "D1: lot {bsz}: 48 QMD-uri mai putin"
            );
            assert_eq!(round_count(&kb, "q8_rows_cm"), 48);
            assert_eq!(
                round_count(&ka, "q8_colmax") - round_count(&kb, "q8_colmax"),
                48
            );
            assert_eq!(
                round_count(&kb, "q8_colmax"),
                48,
                "D1: q8_colmax ramane doar pe X"
            );
            // D2: drop from the old list the dY roundings S6 removes or replaces, rename q8_rows_cm -> q8_rows in the
            // new one: the same sequence.
            let strip = |k: &[Q8Kind]| -> Vec<Q8Kind> {
                k.iter()
                    .filter(|x| !matches!(x, Q8Kind::Round { prog } if *prog == "q8_colmax"))
                    .map(|x| match x {
                        Q8Kind::Round { prog } if *prog == "q8_rows_cm" => {
                            Q8Kind::Round { prog: "q8_rows" }
                        }
                        o => *o,
                    })
                    .collect()
            };
            assert_eq!(strip(&ka), strip(&kb), "D2: aceeasi lista in rest");
            lines.push(format!(
                "S5-B {wcm}: {} QMD (fara S6 {}), zona {} B (fara S6 {} B)",
                qb.len(),
                qa.len(),
                zb.len(),
                za.len()
            ));
        }
        println!(
            "kt c364b CALCUL: #513 lot {bsz}: 48 perechi dX / dW; {}",
            lines.join("; ")
        );
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// C-169 S7 (session 349, docs/C-169_PAS_8BITI_PLAN.md §48): the four step programs compiled with -DPF (the ending's
// reads of the next piece issued ahead). The OS loads the `_pf` code and passes its addresses in `Q8Programs`; nothing
// else changes. CALCUL + SIMULARE; nothing here reached a board (the CPU stand-ins are today's, so the bits are
// guaranteed by construction here — what the test checks is the binding: the `_pf` code runs, at its address, with the
// same QMD fields; the program itself is checked on the listing, G1–G3, and on the board, G5–G7).

const Q8P_PF: Q8Programs = Q8Programs {
    rs: PROGS + 0x1_0000 * 139,
    rs_res: PROGS + 0x1_0000 * 140,
    rs_geluf: PROGS + 0x1_0000 * 141,
    rs_gelu: PROGS + 0x1_0000 * 142,
    ..Q8P
};
const _: () = assert!(PROGS + 0x1_0000 * 143 <= HEAP);

static RUN_PF: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];

macro_rules! pf_counted {
    ($name:ident, $i:expr, $f:path) => {
        fn $name(l: &mut gpu_sim::cmdproc::Launch<'_>) -> gpu_core::error::GpuResult<()> {
            RUN_PF[$i].fetch_add(1, Ordering::SeqCst);
            $f(l)
        }
    };
}
pf_counted!(c_pf_rs, 0, gpu_sim::cmdproc::mm_s8_v9n_nt_rs_on_cpu);
pf_counted!(c_pf_res, 1, gpu_sim::cmdproc::mm_s8_v9n_nt_rs_res_on_cpu);
pf_counted!(
    c_pf_geluf,
    2,
    gpu_sim::cmdproc::mm_s8_v9n_nt_rs_geluf_on_cpu
);
pf_counted!(c_pf_gelu, 3, gpu_sim::cmdproc::mm_s8_v9n_nt_rs_gelu_on_cpu);

/// The simulated board on 5 steps of the 8-bit step with `q8_cols_t` v3, the products on today's programs (`pf` =
/// false) or on the `_pf` ones at [`Q8P_PF`]. Returns the run, the QMDs of one step, the kinds of the last step and how
/// many times each of today's four products / each `_pf` program ran.
fn sim_run_q8_pf(pf: bool) -> (Run8, usize, Vec<Q8Kind>, [usize; 4], [usize; 4]) {
    use gpu_sim::cmdproc::{MM_S8_V9N_RS_NEEDS, MM_S8_V9N_TAIL_NEEDS, Q8_COLS_T_V3_NEEDS};
    use nvidia_ga104::mm_s8_v9 as s9;
    use nvidia_ga104::q8_step::COLS_T_V3;
    let (inputs, targets) = batch();
    let params = initial();
    let plan = plan_mini(&inputs, true);
    let mut cp = board_q8();
    cp.register_program_with_needs(COLS_T_V3.code, c_q8_cols_t_v3, Q8_COLS_T_V3_NEEDS);
    cp.mem.write(Q8P.cols_t, COLS_T_V3.code);
    cp.register_program_with_needs(s9::V9N_NT_RS_PF.code, c_pf_rs, MM_S8_V9N_RS_NEEDS);
    cp.register_program_with_needs(s9::V9N_NT_RS_RES_PF.code, c_pf_res, MM_S8_V9N_TAIL_NEEDS);
    cp.register_program_with_needs(
        s9::V9N_NT_RS_GELUF_PF.code,
        c_pf_geluf,
        MM_S8_V9N_TAIL_NEEDS,
    );
    cp.register_program_with_needs(s9::V9N_NT_RS_GELU_PF.code, c_pf_gelu, MM_S8_V9N_TAIL_NEEDS);
    for (va, p) in [Q8P_PF.rs, Q8P_PF.rs_res, Q8P_PF.rs_geluf, Q8P_PF.rs_gelu]
        .into_iter()
        .zip(s9::PF_PROGRAMS)
    {
        assert!(p.code.len() <= 0x1_0000);
        cp.mem.write(va, p.code);
    }
    for (va, b) in plan.uploads(&params, &inputs, &targets).unwrap() {
        cp.mem.write(va, &b);
    }
    for (va, b) in plan.mixed_uploads(scale()).unwrap() {
        cp.mem.write(va, &b);
    }
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let mut first = 0x7000u32;
    let mut run = Run8 {
        losses: Vec::new(),
        grad1: Vec::new(),
        after: Vec::new(),
    };
    let old0: [usize; 4] = core::array::from_fn(|i| RUN_Q8[4 + i].load(Ordering::SeqCst));
    let pf0: [usize; 4] = core::array::from_fn(|i| RUN_PF[i].load(Ordering::SeqCst));
    let progs = if pf { Q8P_PF } else { Q8P };
    let (mut launches, mut kinds) = (0, Vec::new());
    for step in 1..=STEPS {
        let list = plan
            .step_mixed(Recipe::AdamW513, &opt, step, scale())
            .unwrap();
        let list =
            ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(list).unwrap()).unwrap())
                .unwrap();
        let (zone, qmds, picks) =
            pack_tiered_nt_filled(&list, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
        let bytes = 4 * plan.n_params as u64;
        let base = up_mib(HEAP + plan.bytes());
        let p = qt::plan(&list, (plan.w, bytes), (plan.g, bytes), base).unwrap();
        let mut z = zone.clone();
        let (qo, k) =
            qt::finish_cols_t_v3(&mut z, ZONE, &list, &qmds, 0, &picks, &p, progs).unwrap();
        launches = qo.len();
        kinds = k;
        submit(&mut cp, &mut first, &z, &qo).unwrap_or_else(|e| panic!("pasul {step}: {e}"));
        let rows = cp.mem.read_f32s(plan.loss_rows, B * T).unwrap();
        run.losses.push(ts::Outcome::mean_loss(&rows) as f64);
        if step == 1 {
            let inv = 1.0 / scale();
            let g = cp.mem.read_f32s(plan.g, plan.n_params).unwrap();
            let g: Vec<f32> = g.iter().map(|x| x * inv).collect();
            run.grad1 = plan.unflat(&g).unwrap();
        }
    }
    run.after = plan
        .unflat(&cp.mem.read_f32s(plan.w, plan.n_params).unwrap())
        .unwrap();
    let old: [usize; 4] = core::array::from_fn(|i| RUN_Q8[4 + i].load(Ordering::SeqCst) - old0[i]);
    let pfr: [usize; 4] = core::array::from_fn(|i| RUN_PF[i].load(Ordering::SeqCst) - pf0[i]);
    (run, launches, kinds, old, pfr)
}

/// The QMD bytes of each address in `qo` that lies in `zone` (at `ZONE`), in order.
fn qmd_slices<'a>(zone: &'a [u8], qo: &[u64]) -> Vec<(u64, &'a [u8])> {
    let n = nvidia_rm570::QMD_SIZE;
    qo.iter()
        .filter(|va| **va >= ZONE && **va + n as u64 <= ZONE + zone.len() as u64)
        .map(|va| {
            let o = (*va - ZONE) as usize;
            (*va, &zone[o..o + n])
        })
        .collect()
}

/// G4 (CALCUL): the zone finished with `Q8P_PF` against the one finished with `Q8P`: the same QMD addresses and kinds,
/// the same bytes everywhere except inside the QMDs of the products, and there only in the bytes of one field (the
/// program address — the same few offsets in every such QMD). Returns (QMDs that differ, the differing offsets).
fn pf_zone_diff(
    za: &[u8],
    qa: &[u64],
    ka: &[Q8Kind],
    zb: &[u8],
    qb: &[u64],
    kb: &[Q8Kind],
) -> (usize, Vec<usize>) {
    assert_eq!(qa, qb, "G4: aceleasi adrese de QMD");
    assert_eq!(ka, kb, "G4: aceeasi lista de lansari");
    assert_eq!(za.len(), zb.len(), "G4: aceeasi marime a zonei");
    let products = ka
        .iter()
        .filter(|k| matches!(k, Q8Kind::Product { .. }))
        .count();
    let sa = qmd_slices(za, qa);
    let sb = qmd_slices(zb, qb);
    let mut offs = std::collections::BTreeSet::new();
    let mut differ = 0;
    let mut inside = vec![false; za.len()];
    for ((va, a), (_, b)) in sa.iter().zip(&sb) {
        let o0 = (*va - ZONE) as usize;
        for i in 0..a.len() {
            inside[o0 + i] = true;
        }
        if a != b {
            differ += 1;
            for i in 0..a.len() {
                if a[i] != b[i] {
                    offs.insert(i);
                }
            }
        }
    }
    for i in 0..za.len() {
        if !inside[i] {
            assert_eq!(
                za[i], zb[i],
                "G4: in afara QMD-urilor zona e aceeasi (octetul {i})"
            );
        }
    }
    assert!(differ <= products, "G4: difera doar QMD-urile produselor");
    let offs: Vec<usize> = offs.into_iter().collect();
    assert!(
        !offs.is_empty() && offs.len() <= 8 && offs[offs.len() - 1] - offs[0] < 8,
        "G4: doar campul adresei programului difera: {offs:?}"
    );
    (differ, offs)
}

/// T365a G4, SIMULARE: the mini model, 5 steps — the 8-bit step (v3) with the four `_pf` programs = with today's, bit
/// for bit (losses, step-1 gradient, weights after 5 steps); every product ran on its `_pf` program, none on today's;
/// the zone differs only in the program address of the products' QMDs; a missing / unaligned `_pf` address is refused
/// with the zone untouched.
#[test]
fn t365a_mini_pf() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (a, na, ka, olda, pfa) = sim_run_q8_pf(false);
    let (b, nb, kb, oldb, pfb) = sim_run_q8_pf(true);
    assert_eq!(na, nb, "G4: acelasi numar de QMD-uri");
    assert_eq!(ka, kb, "G4: aceeasi lista");
    assert_eq!(pfa, [0; 4], "fara PF nu ruleaza niciun _pf");
    assert_eq!(oldb, [0; 4], "cu PF nu ruleaza niciun program de azi");
    assert_eq!(
        olda, pfb,
        "G4: fiecare produs pe geamanul lui _pf, de tot atatea ori"
    );
    assert!(
        pfb.iter().all(|x| *x > 0),
        "G4: toate cele 4 _pf au rulat: {pfb:?}"
    );
    let lb = |r: &Run8| r.losses.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(lb(&a), lb(&b), "G4: pierderile");
    for (x, y) in a.grad1.iter().zip(&b.grad1) {
        assert_eq!(bits(x), bits(y), "G4: gradientul pasului 1");
    }
    for (x, y) in a.after.iter().zip(&b.after) {
        assert_eq!(bits(x), bits(y), "G4: greutatile dupa 5 pasi");
    }
    // the zone of one step: only the program addresses of the products differ
    let m = mini_step1();
    let p = q8_mini(&m);
    let mut za = m.zone.clone();
    let (qa, ka1) =
        qt::finish_cols_t_v3(&mut za, ZONE, &m.list, &m.qmds, 0, &m.picks, &p, Q8P).unwrap();
    let mut zb = m.zone.clone();
    let (qb, kb1) =
        qt::finish_cols_t_v3(&mut zb, ZONE, &m.list, &m.qmds, 0, &m.picks, &p, Q8P_PF).unwrap();
    let (differ, offs) = pf_zone_diff(&za, &qa, &ka1, &zb, &qb, &kb1);
    // refusals: a missing / unaligned `_pf` address
    for bad in [
        Q8Programs { rs: 0, ..Q8P_PF },
        Q8Programs {
            rs_gelu: Q8P_PF.rs_gelu + 0x80,
            ..Q8P_PF
        },
    ] {
        let mut z = m.zone.clone();
        assert!(
            qt::finish_cols_t_v3(&mut z, ZONE, &m.list, &m.qmds, 0, &m.picks, &p, bad).is_err()
        );
        assert_eq!(z, m.zone, "G4: refuzul nu atinge zona");
    }
    println!(
        "kt c365a G4 SIMULARE: modelul mic, 5 pasi, v3: cu cele 4 _pf = fara ele bit cu bit (pierderi [{}], gradientul pasului 1, greutatile); {nb} QMD / pas; rulari _pf {pfb:?} = rularile de azi {olda:?}; zona: {differ} QMD-uri difera, doar la octetii {offs:?}",
        b.losses
            .iter()
            .map(|x| format!("{x:.6}"))
            .collect::<Vec<_>>()
            .join(", ")
    );
}

/// T365b G4, CALCUL: #513 lot 2 and 6 — with the `_pf` addresses the finished zone (v3, with and without S5-B / S6) has
/// the same QMD list and kinds, and differs from today's only in the program address of the 144 products' QMDs.
#[test]
fn t365b_513_pf() {
    for bsz in [2usize, 6] {
        let (plan, l) = list_513(bsz, true);
        let bytes = 4 * plan.n_params as u64;
        let base = up_mib(VA + (1 << 30) + plan.bytes());
        let p = qt::plan(&l, (plan.w, bytes), (plan.g, bytes), base).unwrap();
        let (zone, qmds, picks) =
            pack_tiered_nt_filled(&l, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
        let mut lines = Vec::new();
        for (wcm, dcm) in [(false, false), (true, false), (true, true)] {
            let fin = |progs: Q8Programs| {
                let mut z = zone.clone();
                let (q, k) = match (wcm, dcm) {
                    (false, false) => {
                        qt::finish_cols_t_v3(&mut z, ZONE, &l, &qmds, 0, &picks, &p, progs)
                    }
                    (true, false) => {
                        qt::finish_rows_cm(&mut z, ZONE, &l, &qmds, 0, &picks, &p, progs, PRCM, 3)
                    }
                    _ => qt::finish_dy_cm(
                        &mut z, ZONE, &l, &qmds, 0, &picks, &p, progs, PRCM, 3, wcm,
                    ),
                }
                .unwrap();
                (z, q, k)
            };
            let (za, qa, ka) = fin(Q8P);
            let (zb, qb, kb) = fin(Q8P_PF);
            let products = kb
                .iter()
                .filter(|k| matches!(k, Q8Kind::Product { .. }))
                .count();
            assert_eq!(products, 144, "lot {bsz}: 144 de produse");
            let (differ, offs) = pf_zone_diff(&za, &qa, &ka, &zb, &qb, &kb);
            assert_eq!(
                differ, 144,
                "G4: lot {bsz}: exact QMD-urile celor 144 de produse"
            );
            lines.push(format!(
                "S5-B {wcm} S6 {dcm}: {} QMD, {differ} difera la octetii {offs:?}",
                qb.len()
            ));
        }
        println!(
            "kt c365b CALCUL: #513 lot {bsz}, v3, adresele _pf: aceeasi lista; {}",
            lines.join("; ")
        );
    }
}

// T368 — C-173 (1b) (`docs/C-169_PAS_8BITI_PLAN.md` §51–§52, session 351): the int8 copies of all the weight matrices in
// three launches (`q8_wmax`, `q8_wscale`, `q8_wq`) over one table, in place of 3 launches per Linear. SIMULARE / CALCUL;
// nothing here reached a board.

const PWQ: qt::WqPrograms = qt::WqPrograms {
    wmax: PROGS + 0x1_0000 * 143,
    wscale: PROGS + 0x1_0000 * 144,
    wq: PROGS + 0x1_0000 * 145,
};
const _: () = assert!(PROGS + 0x1_0000 * 146 <= HEAP);

static RUN_WQ: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];

fn c_wmax(l: &mut gpu_sim::cmdproc::Launch<'_>) -> gpu_core::error::GpuResult<()> {
    RUN_WQ[0].fetch_add(1, Ordering::SeqCst);
    gpu_sim::cmdproc::q8_wmax_on_cpu(l)
}
fn c_wscale(l: &mut gpu_sim::cmdproc::Launch<'_>) -> gpu_core::error::GpuResult<()> {
    RUN_WQ[1].fetch_add(1, Ordering::SeqCst);
    gpu_sim::cmdproc::q8_wscale_on_cpu(l)
}
fn c_wq(l: &mut gpu_sim::cmdproc::Launch<'_>) -> gpu_core::error::GpuResult<()> {
    RUN_WQ[2].fetch_add(1, Ordering::SeqCst);
    gpu_sim::cmdproc::q8_wq_on_cpu(l)
}

/// The simulated board on 5 steps of the 8-bit step with v3's `q8_cols_t`, the weight copies on the three programs or
/// not. Returns the run, the QMDs of one step, the kinds of the last step and the int8 weight copies after step 5.
fn sim_run_q8_wq(wq: bool) -> (Run8, usize, Vec<Q8Kind>, Vec<u8>) {
    use gpu_sim::cmdproc::{Q8_COLS_T_V3_NEEDS, Q8_WMAX_NEEDS, Q8_WQ_NEEDS};
    use nvidia_ga104::q8_step::{COLS_T_V3, WMAX, WQ, WSCALE};
    let (inputs, targets) = batch();
    let params = initial();
    let plan = plan_mini(&inputs, true);
    let mut cp = board_q8();
    cp.register_program_with_needs(COLS_T_V3.code, c_q8_cols_t_v3, Q8_COLS_T_V3_NEEDS);
    cp.mem.write(Q8P.cols_t, COLS_T_V3.code);
    cp.register_program_with_needs(WMAX.code, c_wmax, Q8_WMAX_NEEDS);
    cp.register_program_with_needs(WSCALE.code, c_wscale, Needs::default());
    cp.register_program_with_needs(WQ.code, c_wq, Q8_WQ_NEEDS);
    for (va, p) in [(PWQ.wmax, WMAX), (PWQ.wscale, WSCALE), (PWQ.wq, WQ)] {
        assert!(p.code.len() <= 0x1_0000);
        cp.mem.write(va, p.code);
    }
    for (va, b) in plan.uploads(&params, &inputs, &targets).unwrap() {
        cp.mem.write(va, &b);
    }
    for (va, b) in plan.mixed_uploads(scale()).unwrap() {
        cp.mem.write(va, &b);
    }
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let mut first = 0x7000u32;
    let mut run = Run8 {
        losses: Vec::new(),
        grad1: Vec::new(),
        after: Vec::new(),
    };
    let (mut launches, mut kinds, mut copies) = (0, Vec::new(), Vec::new());
    for step in 1..=STEPS {
        let list = plan
            .step_mixed(Recipe::AdamW513, &opt, step, scale())
            .unwrap();
        let list =
            ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(list).unwrap()).unwrap())
                .unwrap();
        let (zone, qmds, picks) =
            pack_tiered_nt_filled(&list, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
        let bytes = 4 * plan.n_params as u64;
        let base = up_mib(HEAP + plan.bytes());
        let p = qt::plan(&list, (plan.w, bytes), (plan.g, bytes), base).unwrap();
        let mut z = zone.clone();
        let (qo, k) = if wq {
            let a = p
                .wq_area(up_mib(p.base + p.bytes), (plan.w, bytes), (plan.g, bytes))
                .unwrap();
            if step == 1 {
                cp.mem.write(a.table, &a.table_bytes);
            }
            qt::finish_wq(&mut z, ZONE, &list, &qmds, 0, &picks, &p, Q8P, &a, PWQ, 3).unwrap()
        } else {
            qt::finish_cols_t_v3(&mut z, ZONE, &list, &qmds, 0, &picks, &p, Q8P).unwrap()
        };
        launches = qo.len();
        kinds = k;
        submit(&mut cp, &mut first, &z, &qo).unwrap_or_else(|e| panic!("pasul {step}: {e}"));
        let rows = cp.mem.read_f32s(plan.loss_rows, B * T).unwrap();
        run.losses.push(ts::Outcome::mean_loss(&rows) as f64);
        if step == 1 {
            let inv = 1.0 / scale();
            let g = cp.mem.read_f32s(plan.g, plan.n_params).unwrap();
            let g: Vec<f32> = g.iter().map(|x| x * inv).collect();
            run.grad1 = plan.unflat(&g).unwrap();
        }
        if step == STEPS {
            let mut v = vec![0u8; p.weight_bytes as usize];
            cp.mem.read(p.base, &mut v).unwrap();
            copies = v;
        }
    }
    run.after = plan
        .unflat(&cp.mem.read_f32s(plan.w, plan.n_params).unwrap())
        .unwrap();
    (run, launches, kinds, copies)
}

/// T368b (B3), SIMULARE: the mini model, 5 steps — the weight copies on `q8_wmax` + `q8_wscale` + `q8_wq` = the 8-bit
/// step with v3, bit for bit (losses, step-1 gradient, weights after 5 steps, and the kept int8 copies and their scales
/// after step 5); 3 QMDs in place of 3 per Linear; each of the three programs ran once per step. Refusals leave the zone
/// as it was.
#[test]
fn t368b_mini_wq() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let s = STEPS as usize;
    let (a, na, ka, ca) = sim_run_q8_wq(false);
    let w0: [usize; 3] = core::array::from_fn(|i| RUN_WQ[i].load(Ordering::SeqCst));
    let (b, nb, kb, cb) = sim_run_q8_wq(true);
    let w1: [usize; 3] = core::array::from_fn(|i| RUN_WQ[i].load(Ordering::SeqCst));
    let linears = ka
        .iter()
        .filter(|k| matches!(k, Q8Kind::Weight { prog } if *prog == "q8_rows"))
        .count();
    assert_eq!(linears, 8, "8 Linear in modelul mic");
    assert_eq!(nb, na - 3 * linears + 3, "B3: 3 QMD in locul a 3 pe Linear");
    let w = |k: &[Q8Kind], name: &str| {
        k.iter()
            .filter(|x| matches!(x, Q8Kind::Weight { prog } if *prog == name))
            .count()
    };
    assert_eq!(
        (
            w(&kb, "q8_wmax"),
            w(&kb, "q8_wscale"),
            w(&kb, "q8_wq"),
            w(&kb, "q8_rows") + w(&kb, "q8_colmax") + w(&kb, "q8_cols_t")
        ),
        (1, 1, 1, 0),
        "B3: copiile greutatilor"
    );
    assert_eq!(
        [w1[0] - w0[0], w1[1] - w0[1], w1[2] - w0[2]],
        [s, s, s],
        "B3: fiecare program o data pe pas"
    );
    let lb = |r: &Run8| r.losses.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(lb(&a), lb(&b), "B3: pierderile");
    for (x, y) in a.grad1.iter().zip(&b.grad1) {
        assert_eq!(bits(x), bits(y), "B3: gradientul pasului 1");
    }
    for (x, y) in a.after.iter().zip(&b.after) {
        assert_eq!(bits(x), bits(y), "B3: greutatile dupa 5 pasi");
    }
    assert_eq!(ca, cb, "B3: copiile int8 si scarile dupa pasul 5");
    let m1 = mini_step1();
    let pr = nvidia_ga104::train_profile::StepProfile::from_mixed(&m1.list, &m1.picks)
        .unwrap()
        .with_q8(&kb)
        .unwrap();
    assert_eq!(pr.launches(), nb);

    // refusals: another cols_t, a missing / unaligned program, another plan's table; the zone is left as it was
    let m = mini_step1();
    let p = q8_mini(&m);
    let bytes = 4 * m.plan.n_params as u64;
    let area = p
        .wq_area(
            up_mib(p.base + p.bytes),
            (m.plan.w, bytes),
            (m.plan.g, bytes),
        )
        .unwrap();
    let mut other = area.clone();
    other.table_bytes[40] ^= 1;
    for (wp, v, ar) in [
        (PWQ, 1u8, &area),
        (PWQ, 4, &area),
        (qt::WqPrograms { wq: 0, ..PWQ }, 3, &area),
        (
            qt::WqPrograms {
                wscale: PWQ.wscale + 0x80,
                ..PWQ
            },
            3,
            &area,
        ),
        (PWQ, 3, &other),
    ] {
        let mut z = m.zone.clone();
        assert!(
            qt::finish_wq(
                &mut z, ZONE, &m.list, &m.qmds, 0, &m.picks, &p, Q8P, ar, wp, v
            )
            .is_err()
        );
        assert_eq!(z, m.zone, "refuzul nu atinge zona");
    }
    // the area: unaligned, over the 8-bit area, over the weights
    assert!(
        p.wq_area(
            up_mib(p.base + p.bytes) + 0x40,
            (m.plan.w, bytes),
            (m.plan.g, bytes)
        )
        .is_err()
    );
    assert!(
        p.wq_area(p.base, (m.plan.w, bytes), (m.plan.g, bytes))
            .is_err()
    );
    assert!(
        p.wq_area(m.plan.w & !0xff, (m.plan.w, bytes), (m.plan.g, bytes))
            .is_err()
    );
    println!(
        "kt c368b B3 SIMULARE: modelul mic, 5 pasi: copiile greutatilor pe q8_wmax + q8_wscale + q8_wq ({nb} QMD / pas, v3: {na}) = pasul pe 8 biti cu v3 bit cu bit (pierderi [{}], gradientul pasului 1, greutatile, copiile int8 + scarile); tabelul {} B, partialele {} B",
        b.losses
            .iter()
            .map(|x| format!("{x:.6}"))
            .collect::<Vec<_>>()
            .join(", "),
        area.table_bytes.len(),
        area.bytes - (area.part - area.table)
    );
}

/// T368c (B3), CALCUL: #513 lot 2 and 6 — the table has the 48 matrices, the three programs 10 368 / 576 / 20 736 blocks;
/// `finish_wq` gives 141 QMDs fewer than `finish_cols_t_v3` (144 → 3), the same list otherwise; the area's bytes.
#[test]
fn t368c_513_wq() {
    for bsz in [2usize, 6] {
        let (plan, l) = list_513(bsz, true);
        let bytes = 4 * plan.n_params as u64;
        let base = up_mib(VA + (1 << 30) + plan.bytes());
        let p = qt::plan(&l, (plan.w, bytes), (plan.g, bytes), base).unwrap();
        let a = p
            .wq_area(up_mib(p.base + p.bytes), (plan.w, bytes), (plan.g, bytes))
            .unwrap();
        assert_eq!(a.count, 48, "48 de matrici");
        assert_eq!(
            a.blocks,
            [10_368, 576, 20_736],
            "blocurile celor trei programe"
        );
        assert_eq!(a.table_bytes.len(), 48 * 64);
        let wl = p.weight_launches_wq(&a).unwrap();
        assert_eq!(wl.len(), 3);
        assert_eq!(
            wl.iter().map(|x| x.grid[0]).collect::<Vec<_>>(),
            vec![10_368, 576, 20_736]
        );
        let (zone, qmds, picks) =
            pack_tiered_nt_filled(&l, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
        let mut za = zone.clone();
        let (qa, ka) = qt::finish_cols_t_v3(&mut za, ZONE, &l, &qmds, 0, &picks, &p, Q8P).unwrap();
        let mut zb = zone.clone();
        let (qb, kb) =
            qt::finish_wq(&mut zb, ZONE, &l, &qmds, 0, &picks, &p, Q8P, &a, PWQ, 3).unwrap();
        assert_eq!(qb.len() + 141, qa.len(), "lot {bsz}: 141 QMD-uri mai putin");
        let not_w = |k: &Q8Kind| !matches!(k, Q8Kind::Weight { .. });
        assert_eq!(
            ka.iter().filter(|k| not_w(k)).collect::<Vec<_>>(),
            kb.iter().filter(|k| not_w(k)).collect::<Vec<_>>(),
            "aceeasi lista in afara copiilor"
        );
        assert_eq!(kb.iter().filter(|k| !not_w(k)).count(), 3);
        // the same byte traffic socoteala as §51: W read twice, the two copies written, the partials
        let w_bytes: u64 = p
            .weights
            .iter()
            .map(|w| 4 * u64::from(w.n) * u64::from(w.k))
            .sum();
        let part = a.bytes - (a.part - a.table);
        println!(
            "kt c368c CALCUL: #513 lot {bsz}: {} QMD pe pas cu q8_wq (v3: {}), W {:.1} MB, partialele {:.2} MB, tabelul {} B, zona {} B (v3: {} B)",
            qb.len(),
            qa.len(),
            w_bytes as f64 / 1e6,
            part as f64 / 1e6,
            a.table_bytes.len(),
            zb.len(),
            za.len()
        );
    }
}

/// C-173 (1a), §56: the simulated board on 5 steps of the 8-bit step with the weight copies on 1b, and the dY / X of
/// every dX / dW pair on the same three programs or not. Returns the run, the QMDs of one step, the kinds of the last
/// step, the int8 weight copies after step 5 and the number of pairs taken.
fn sim_run_q8_dyx(dyx: bool) -> (Run8, usize, Vec<Q8Kind>, Vec<u8>, usize) {
    use gpu_sim::cmdproc::{Q8_COLS_T_V3_NEEDS, Q8_WMAX_NEEDS, Q8_WQ_NEEDS};
    use nvidia_ga104::q8_step::{COLS_T_V3, WMAX, WQ, WSCALE};
    let (inputs, targets) = batch();
    let params = initial();
    let plan = plan_mini(&inputs, true);
    let mut cp = board_q8();
    cp.register_program_with_needs(COLS_T_V3.code, c_q8_cols_t_v3, Q8_COLS_T_V3_NEEDS);
    cp.mem.write(Q8P.cols_t, COLS_T_V3.code);
    cp.register_program_with_needs(WMAX.code, c_wmax, Q8_WMAX_NEEDS);
    cp.register_program_with_needs(WSCALE.code, c_wscale, Needs::default());
    cp.register_program_with_needs(WQ.code, c_wq, Q8_WQ_NEEDS);
    for (va, p) in [(PWQ.wmax, WMAX), (PWQ.wscale, WSCALE), (PWQ.wq, WQ)] {
        cp.mem.write(va, p.code);
    }
    for (va, b) in plan.uploads(&params, &inputs, &targets).unwrap() {
        cp.mem.write(va, &b);
    }
    for (va, b) in plan.mixed_uploads(scale()).unwrap() {
        cp.mem.write(va, &b);
    }
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let mut first = 0x7000u32;
    let mut run = Run8 {
        losses: Vec::new(),
        grad1: Vec::new(),
        after: Vec::new(),
    };
    let (mut launches, mut kinds, mut copies, mut pairs) = (0, Vec::new(), Vec::new(), 0);
    for step in 1..=STEPS {
        let list = plan
            .step_mixed(Recipe::AdamW513, &opt, step, scale())
            .unwrap();
        let list =
            ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(list).unwrap()).unwrap())
                .unwrap();
        let (zone, qmds, picks) =
            pack_tiered_nt_filled(&list, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
        let bytes = 4 * plan.n_params as u64;
        let base = up_mib(HEAP + plan.bytes());
        let p = qt::plan(&list, (plan.w, bytes), (plan.g, bytes), base).unwrap();
        let mut z = zone.clone();
        let a = p
            .wq_area(up_mib(p.base + p.bytes), (plan.w, bytes), (plan.g, bytes))
            .unwrap();
        if step == 1 {
            cp.mem.write(a.table, &a.table_bytes);
        }
        let (qo, k) = if dyx {
            let d = p
                .dyx_area(
                    up_mib(a.table + a.bytes),
                    (plan.w, bytes),
                    (plan.g, bytes),
                    &a,
                )
                .unwrap();
            if step == 1 {
                cp.mem.write(d.base, &d.table_bytes);
            }
            pairs = d.pairs.len();
            qt::finish_wq_dyx(
                &mut z, ZONE, &list, &qmds, 0, &picks, &p, Q8P, &a, PWQ, &d, 3,
            )
            .unwrap()
        } else {
            qt::finish_wq(&mut z, ZONE, &list, &qmds, 0, &picks, &p, Q8P, &a, PWQ, 3).unwrap()
        };
        launches = qo.len();
        kinds = k;
        submit(&mut cp, &mut first, &z, &qo).unwrap_or_else(|e| panic!("pasul {step}: {e}"));
        let rows = cp.mem.read_f32s(plan.loss_rows, B * T).unwrap();
        run.losses.push(ts::Outcome::mean_loss(&rows) as f64);
        if step == 1 {
            let inv = 1.0 / scale();
            let g = cp.mem.read_f32s(plan.g, plan.n_params).unwrap();
            let g: Vec<f32> = g.iter().map(|x| x * inv).collect();
            run.grad1 = plan.unflat(&g).unwrap();
        }
        if step == STEPS {
            let mut v = vec![0u8; p.weight_bytes as usize];
            cp.mem.read(p.base, &mut v).unwrap();
            copies = v;
        }
    }
    run.after = plan
        .unflat(&cp.mem.read_f32s(plan.w, plan.n_params).unwrap())
        .unwrap();
    (run, launches, kinds, copies, pairs)
}

/// T376a (L2), SIMULARE: the mini model, 5 steps — the dY and X of every dX / dW pair on `q8_wmax` + `q8_wscale` +
/// `q8_wq` = the 8-bit step with 1b, bit for bit (losses, step-1 gradient, weights after 5 steps, the kept int8 copies);
/// 2 QMDs fewer per pair; each of the three programs ran 1 + pairs times per step. Refusals leave the zone as it was.
#[test]
fn t376a_mini_dyx() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let s = STEPS as usize;
    let (a, na, ka, ca, _) = sim_run_q8_dyx(false);
    let w0: [usize; 3] = core::array::from_fn(|i| RUN_WQ[i].load(Ordering::SeqCst));
    let (b, nb, kb, cb, pairs) = sim_run_q8_dyx(true);
    let w1: [usize; 3] = core::array::from_fn(|i| RUN_WQ[i].load(Ordering::SeqCst));
    assert_eq!(pairs, 8, "L2: cele 8 perechi dX / dW ale modelului mic");
    assert_eq!(nb + 2 * pairs, na, "L2: 2 QMD mai putin pe pereche");
    let r = |k: &[Q8Kind], name: &str| {
        k.iter()
            .filter(|x| matches!(x, Q8Kind::Round { prog } if *prog == name))
            .count()
    };
    assert_eq!(
        [r(&kb, "q8_colmax"), r(&kb, "q8_cols_t")],
        [0, 0],
        "L2: nicio rotunjire pe coloane ramasa"
    );
    assert_eq!(
        r(&kb, "q8_rows") + pairs,
        r(&ka, "q8_rows"),
        "L2: q8_rows(dY) scos"
    );
    assert_eq!(
        [r(&kb, "q8_wmax"), r(&kb, "q8_wscale"), r(&kb, "q8_wq")],
        [pairs; 3]
    );
    assert_eq!(
        [w1[0] - w0[0], w1[1] - w0[1], w1[2] - w0[2]],
        [s * (1 + pairs); 3],
        "L2: fiecare program de 1 + perechi ori pe pas"
    );
    let lb = |r: &Run8| r.losses.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(lb(&a), lb(&b), "L2: pierderile");
    for (x, y) in a.grad1.iter().zip(&b.grad1) {
        assert_eq!(bits(x), bits(y), "L2: gradientul pasului 1");
    }
    for (x, y) in a.after.iter().zip(&b.after) {
        assert_eq!(bits(x), bits(y), "L2: greutatile dupa 5 pasi");
    }
    assert_eq!(ca, cb, "L2: copiile int8 si scarile dupa pasul 5");
    let m1 = mini_step1();
    let pr = nvidia_ga104::train_profile::StepProfile::from_mixed(&m1.list, &m1.picks)
        .unwrap()
        .with_q8(&kb)
        .unwrap();
    assert_eq!(pr.launches(), nb);

    // refusals: another plan's area (a table byte, a moved part), no 1b table, another cols_t, a missing program
    let m = mini_step1();
    let p = q8_mini(&m);
    let bytes = 4 * m.plan.n_params as u64;
    let w = (m.plan.w, bytes);
    let g = (m.plan.g, bytes);
    let wa = p.wq_area(up_mib(p.base + p.bytes), w, g).unwrap();
    let d = p.dyx_area(up_mib(wa.table + wa.bytes), w, g, &wa).unwrap();
    let mut o1 = d.clone();
    o1.table_bytes[8] ^= 1;
    let o2 = qt::DyxArea {
        part: d.part + 256,
        ..d.clone()
    };
    let mut wo = wa.clone();
    wo.table_bytes[40] ^= 1;
    for (wp, v, war, dar) in [
        (PWQ, 3u8, &wa, &o1),
        (PWQ, 3, &wa, &o2),
        (PWQ, 3, &wo, &d),
        (PWQ, 1, &wa, &d),
        (qt::WqPrograms { wq: 0, ..PWQ }, 3, &wa, &d),
    ] {
        let mut z = m.zone.clone();
        assert!(
            qt::finish_wq_dyx(
                &mut z, ZONE, &m.list, &m.qmds, 0, &m.picks, &p, Q8P, war, wp, dar, v
            )
            .is_err()
        );
        assert_eq!(z, m.zone, "refuzul nu atinge zona");
    }
    // the area: unaligned, over the 1b area, over the 8-bit area, over the weights
    let base = up_mib(wa.table + wa.bytes);
    assert!(p.dyx_area(base + 0x40, w, g, &wa).is_err());
    assert!(p.dyx_area(wa.table, w, g, &wa).is_err());
    assert!(p.dyx_area(p.base, w, g, &wa).is_err());
    assert!(p.dyx_area(m.plan.w & !0xff, w, g, &wa).is_err());
    println!(
        "kt c376a L2 SIMULARE: modelul mic, 5 pasi: dY si X ale celor {pairs} perechi dX / dW pe q8_wmax + q8_wscale + q8_wq ({nb} QMD / pas, cu 1b: {na}) = pasul cu 1b bit cu bit (pierderi [{}], gradientul pasului 1, greutatile, copiile int8); zona {} B (tabelele {} B)",
        b.losses
            .iter()
            .map(|x| format!("{x:.6}"))
            .collect::<Vec<_>>()
            .join(", "),
        d.bytes,
        d.table_bytes.len()
    );
}

/// T376b (L1), CALCUL: #513 lot 2 and 6 — 48 pairs taken; `finish_wq_dyx` gives 96 QMDs fewer than `finish_wq`; the
/// per-program counts; the area ≤ 14 MB; the bytes of the roundings per step (today's programs vs the pairs).
#[test]
fn t376b_513_dyx() {
    for bsz in [2usize, 6] {
        let (plan, l) = list_513(bsz, true);
        let bytes = 4 * plan.n_params as u64;
        let (w, g) = ((plan.w, bytes), (plan.g, bytes));
        let base = up_mib(VA + (1 << 30) + plan.bytes());
        let p = qt::plan(&l, w, g, base).unwrap();
        let a = p.wq_area(up_mib(p.base + p.bytes), w, g).unwrap();
        let d = p.dyx_area(up_mib(a.table + a.bytes), w, g, &a).unwrap();
        assert_eq!(d.pairs.len(), 48, "lot {bsz}: 48 de perechi");
        assert_eq!(p.dyx_pairs(), p.dy_pairs(), "aceleasi perechi ca S6");
        let shapes: std::collections::BTreeSet<(u32, u32, u32)> = d
            .pairs
            .iter()
            .map(|q| (p.jobs[q.dx].t, p.jobs[q.dx].n, p.jobs[q.dw].k))
            .collect();
        println!(
            "kt c376b lot {bsz}: formele (t, n, k) {shapes:?}; qc {} sc {} dump {} / {} part {} B",
            d.sc - d.qc,
            d.dump_q - d.sc,
            d.dump_s - d.dump_q,
            d.part - d.dump_s,
            d.bytes - (d.part - d.base)
        );
        assert!(d.bytes <= 21 << 20, "zona {} B", d.bytes);
        let (zone, qmds, picks) =
            pack_tiered_nt_filled(&l, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
        let mut za = zone.clone();
        let (qa, ka) =
            qt::finish_wq(&mut za, ZONE, &l, &qmds, 0, &picks, &p, Q8P, &a, PWQ, 3).unwrap();
        let mut zb = zone.clone();
        let (qb, kb) =
            qt::finish_wq_dyx(&mut zb, ZONE, &l, &qmds, 0, &picks, &p, Q8P, &a, PWQ, &d, 3)
                .unwrap();
        assert_eq!(qb.len() + 96, qa.len(), "lot {bsz}: 96 QMD-uri mai putin");
        let cnt = |k: &[Q8Kind], name: &str| {
            k.iter()
                .filter(|x| {
                    matches!(x, Q8Kind::Round { prog } | Q8Kind::Weight { prog } if *prog == name)
                })
                .count()
        };
        let names = [
            "q8_rows",
            "q8_colmax",
            "q8_cols_t",
            "q8_wmax",
            "q8_wscale",
            "q8_wq",
        ];
        let ca: Vec<usize> = names.iter().map(|n| cnt(&ka, n)).collect();
        let cb: Vec<usize> = names.iter().map(|n| cnt(&kb, n)).collect();
        assert_eq!(ca, vec![72, 96, 96, 1, 1, 1], "lot {bsz}: azi (cu 1b)");
        assert_eq!(cb, vec![24, 0, 0, 49, 49, 49], "lot {bsz}: cu perechile");
        // the same products in the same order
        let prods = |k: &[Q8Kind]| {
            k.iter()
                .filter(|x| !matches!(x, Q8Kind::Round { .. } | Q8Kind::Weight { .. }))
                .copied()
                .collect::<Vec<_>>()
        };
        assert_eq!(
            prods(&ka),
            prods(&kb),
            "aceleasi produse si lansari in rest"
        );
        // bytes of the pairs' roundings (CALCUL, §56): today q8_rows(dY) + 2 x (q8_colmax + q8_cols_t) vs the 3 programs
        let (mut today, mut pairs_b, mut blk) = (0u64, 0u64, [u32::MAX, 0u32, u32::MAX]);
        for pr in &d.pairs {
            let (x, y) = (&p.jobs[pr.dx], &p.jobs[pr.dw]);
            let (t, n, k) = (u64::from(x.t), u64::from(x.n), u64::from(y.k));
            let pt = |c: u64| 4 * (t / 64) * c;
            let rows = 4 * t * n + t * n + 4 * t;
            let cols = |c: u64| (4 * t * c + pt(c)) + (4 * t * c + pt(c) + c * t + 4 * c);
            today += rows + cols(n) + cols(k);
            let pf = |c: u64| 4 * (t * (c / 128) + (t / 64) * c);
            pairs_b += (4 * t * (n + k) + pf(n) + pf(k))
                + (2 * (pf(n) + pf(k)) + 4 * (2 * t + n + k))
                + (4 * t * (n + k) + 4 * (2 * t + n + k) + 2 * t * (n + k));
            blk[0] = blk[0].min(pr.blocks[0]);
            blk[1] = blk[1].max(pr.blocks[0]);
            blk[2] = blk[2].min(pr.blocks[1]);
        }
        println!(
            "kt c376b CALCUL: #513 lot {bsz}: {} QMD pe pas cu perechile (cu 1b: {}); rotunjirile perechilor {:.3} GB -> {:.3} GB pe pas; q8_wmax {}-{} blocuri pe pereche, q8_wscale >= {}; zona {:.2} MB (tabelele {} B)",
            qb.len(),
            qa.len(),
            today as f64 / 1e9,
            pairs_b as f64 / 1e9,
            blk[0],
            blk[1],
            blk[2],
            d.bytes as f64 / 1e6,
            d.table_bytes.len()
        );
    }
}

// T379 — C-173 (1a) step 2 (`docs/C-169_PAS_8BITI_PLAN.md` §59–§61, session 356): the second pass of every split column
// sum in one `colsum_tab` launch before the first `gnorm` (`qt::cst_area` + `qt::finish_cst`, over `finish_wq` /
// `finish_wq_dyx`). SIMULARE / CALCUL; nothing here reached a board.

const PCST: u64 = PROGS + 0x1_0000 * 146;
const _: () = assert!(PROGS + 0x1_0000 * 147 <= HEAP);

static RUN_CST: AtomicUsize = AtomicUsize::new(0);

fn c_cst(l: &mut gpu_sim::cmdproc::Launch<'_>) -> gpu_core::error::GpuResult<()> {
    RUN_CST.fetch_add(1, Ordering::SeqCst);
    gpu_sim::cmdproc::colsum_tab_on_cpu(l)
}

/// 5 steps of the 8-bit step with 1b (`finish_wq`), with or without the column sums' second pass on `colsum_tab`.
/// Returns the run, the QMDs of one step, the kinds of the last step, the int8 copies after step 5 and the area.
fn sim_run_q8_cst(cst: bool) -> (Run8, usize, Vec<Q8Kind>, Vec<u8>, Option<qt::CstArea>) {
    use gpu_sim::cmdproc::{Q8_COLS_T_V3_NEEDS, Q8_WMAX_NEEDS, Q8_WQ_NEEDS};
    use nvidia_ga104::colsum_tab::COLSUM_TAB;
    use nvidia_ga104::q8_step::{COLS_T_V3, WMAX, WQ, WSCALE};
    let (inputs, targets) = batch();
    let params = initial();
    let plan = plan_mini(&inputs, true);
    let mut cp = board_q8();
    cp.register_program_with_needs(COLS_T_V3.code, c_q8_cols_t_v3, Q8_COLS_T_V3_NEEDS);
    cp.mem.write(Q8P.cols_t, COLS_T_V3.code);
    cp.register_program_with_needs(WMAX.code, c_wmax, Q8_WMAX_NEEDS);
    cp.register_program_with_needs(WSCALE.code, c_wscale, Needs::default());
    cp.register_program_with_needs(WQ.code, c_wq, Q8_WQ_NEEDS);
    for (va, p) in [(PWQ.wmax, WMAX), (PWQ.wscale, WSCALE), (PWQ.wq, WQ)] {
        cp.mem.write(va, p.code);
    }
    cp.register_program_with_needs(COLSUM_TAB.code, c_cst, Needs::default());
    cp.mem.write(PCST, COLSUM_TAB.code);
    for (va, b) in plan.uploads(&params, &inputs, &targets).unwrap() {
        cp.mem.write(va, &b);
    }
    for (va, b) in plan.mixed_uploads(scale()).unwrap() {
        cp.mem.write(va, &b);
    }
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let mut first = 0x7000u32;
    let mut run = Run8 {
        losses: Vec::new(),
        grad1: Vec::new(),
        after: Vec::new(),
    };
    let (mut launches, mut kinds, mut copies, mut area) = (0, Vec::new(), Vec::new(), None);
    for step in 1..=STEPS {
        let list = plan
            .step_mixed(Recipe::AdamW513, &opt, step, scale())
            .unwrap();
        let list =
            ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(list).unwrap()).unwrap())
                .unwrap();
        let (zone, qmds, picks) =
            pack_tiered_nt_filled(&list, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
        let bytes = 4 * plan.n_params as u64;
        let base = up_mib(HEAP + plan.bytes());
        let p = qt::plan(&list, (plan.w, bytes), (plan.g, bytes), base).unwrap();
        let mut z = zone.clone();
        let a = p
            .wq_area(up_mib(p.base + p.bytes), (plan.w, bytes), (plan.g, bytes))
            .unwrap();
        if step == 1 {
            cp.mem.write(a.table, &a.table_bytes);
        }
        let out =
            qt::finish_wq(&mut z, ZONE, &list, &qmds, 0, &picks, &p, Q8P, &a, PWQ, 3).unwrap();
        let (qo, k) = if cst {
            let avoid = [(HEAP, plan.bytes()), (p.base, p.bytes), (a.table, a.bytes)];
            let c = qt::cst_area(&list, up_mib(a.table + a.bytes), &avoid).unwrap();
            if step == 1 {
                cp.mem.write(c.base, &c.table_bytes);
            }
            let r = qt::finish_cst(&mut z, ZONE, &list, &qmds, 0, out, &c, PCST).unwrap();
            area = Some(c);
            r
        } else {
            out
        };
        launches = qo.len();
        kinds = k;
        submit(&mut cp, &mut first, &z, &qo).unwrap_or_else(|e| panic!("pasul {step}: {e}"));
        let rows = cp.mem.read_f32s(plan.loss_rows, B * T).unwrap();
        run.losses.push(ts::Outcome::mean_loss(&rows) as f64);
        if step == 1 {
            let inv = 1.0 / scale();
            let g = cp.mem.read_f32s(plan.g, plan.n_params).unwrap();
            let g: Vec<f32> = g.iter().map(|x| x * inv).collect();
            run.grad1 = plan.unflat(&g).unwrap();
        }
        if step == STEPS {
            let mut v = vec![0u8; p.weight_bytes as usize];
            cp.mem.read(p.base, &mut v).unwrap();
            copies = v;
        }
    }
    run.after = plan
        .unflat(&cp.mem.read_f32s(plan.w, plan.n_params).unwrap())
        .unwrap();
    (run, launches, kinds, copies, area)
}

/// T379a (C3 on the step), SIMULARE: the mini model, 5 steps — the column sums' second pass on one `colsum_tab`
/// launch = the 8-bit step with 1b, bit for bit (losses, step-1 gradient, weights after 5 steps, int8 copies); the
/// 8 × layers + 2 second passes leave, one launch comes in, right before `gnorm`; the profile follows. Refusals leave
/// the zone as it was.
#[test]
fn t379a_mini_cst() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let s = STEPS as usize;
    let (a, na, _ka, ca, _) = sim_run_q8_cst(false);
    let r0 = RUN_CST.load(Ordering::SeqCst);
    let (b, nb, kb, cb, area) = sim_run_q8_cst(true);
    let r1 = RUN_CST.load(Ordering::SeqCst);
    let area = area.unwrap();
    let entries = 8 * MINI.layers + 2;
    assert_eq!(
        area.args.count as usize, entries,
        "C1: 8 x straturi + 2 intrari"
    );
    assert_eq!(area.sums.len(), 6 * MINI.layers + 1);
    assert_eq!(nb + entries - 1, na, "C1: -(8L+2) +1 QMD");
    assert_eq!(r1 - r0, s, "colsum_tab o data pe pas");
    let lb = |r: &Run8| r.losses.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(lb(&a), lb(&b), "C3: pierderile");
    for (x, y) in a.grad1.iter().zip(&b.grad1) {
        assert_eq!(bits(x), bits(y), "C3: gradientul pasului 1");
    }
    for (x, y) in a.after.iter().zip(&b.after) {
        assert_eq!(bits(x), bits(y), "C3: greutatile dupa 5 pasi");
    }
    assert_eq!(ca, cb, "C3: copiile int8 dupa pasul 5");
    // The profile: names with the sums moved, then the 8-bit kinds.
    let m1 = mini_step1();
    let pr = nvidia_ga104::train_profile::StepProfile::from_mixed(&m1.list, &m1.picks)
        .unwrap()
        .with_cst(&area)
        .unwrap()
        .with_q8(&kb)
        .unwrap();
    assert_eq!(pr.launches(), nb);

    // refusals: a moved table, another list, a missing program, a second pass already gone, an area over the arena
    let m = mini_step1();
    let p = q8_mini(&m);
    let bytes = 4 * m.plan.n_params as u64;
    let (w, g) = ((m.plan.w, bytes), (m.plan.g, bytes));
    let wa = p.wq_area(up_mib(p.base + p.bytes), w, g).unwrap();
    let mut zw = m.zone.clone();
    let out = qt::finish_wq(
        &mut zw, ZONE, &m.list, &m.qmds, 0, &m.picks, &p, Q8P, &wa, PWQ, 3,
    )
    .unwrap();
    let c = qt::cst_area(&m.list, up_mib(wa.table + wa.bytes), &[]).unwrap();
    assert!(qt::cst_area(&m.list, HEAP, &[(HEAP, m.plan.bytes())]).is_err());
    assert!(qt::cst_area(&m.list, up_mib(wa.table + wa.bytes) + 8, &[]).is_err());
    let moved = qt::CstArea {
        base: c.base + 256,
        ..c.clone()
    };
    let mut fewer = out.clone();
    let gone = m.qmds[c.sums[0].sums[0].unwrap()];
    let at = fewer.0.iter().position(|q| *q == gone).unwrap();
    fewer.0.remove(at);
    fewer.1.remove(at);
    let short = &m.list[..m.list.len() - 1];
    for (list, o, ar, pv) in [
        (&m.list[..], out.clone(), &moved, PCST),
        (&m.list[..], out.clone(), &c, 0),
        (&m.list[..], out.clone(), &c, PCST + 8),
        (&m.list[..], fewer, &c, PCST),
        (short, out.clone(), &c, PCST),
    ] {
        let mut z = zw.clone();
        assert!(qt::finish_cst(&mut z, ZONE, list, &m.qmds, 0, o, ar, pv).is_err());
        assert_eq!(z, zw, "refuzul nu atinge zona");
    }
}

/// T379b (C1), CALCUL on #513's lists (lot 2 and 6): 98 second passes → one launch of 474 blocks; 687 → 590 QMDs
/// over `finish_wq`, 591 → 494 over `finish_wq_dyx`; the partial areas; `colsum_part` grids unchanged.
#[test]
fn t379b_513_cst() {
    for bsz in [2usize, 6] {
        let (plan, l) = list_513(bsz, true);
        let bytes = 4 * plan.n_params as u64;
        let (w, g) = ((plan.w, bytes), (plan.g, bytes));
        let base = up_mib(VA + (1 << 30) + plan.bytes());
        let p = qt::plan(&l, w, g, base).unwrap();
        let a = p.wq_area(up_mib(p.base + p.bytes), w, g).unwrap();
        let d = p.dyx_area(up_mib(a.table + a.bytes), w, g, &a).unwrap();
        let avoid = [
            (VA + (1 << 30), plan.bytes()),
            (p.base, p.bytes),
            (a.table, a.bytes),
            (d.base, d.bytes),
        ];
        let c = qt::cst_area(&l, up_mib(d.base + d.bytes), &avoid).unwrap();
        assert_eq!(c.args.count, 98, "lot {bsz}: 98 de sume");
        assert_eq!(c.args.blocks, 474, "lot {bsz}: 474 de blocuri");
        assert_eq!(c.sums.len(), 73);
        let parts = c.bytes - (c.table_bytes.len() as u64).div_ceil(256) * 256;
        println!(
            "kt c379b lot {bsz}: zona {} B (parțiale + goluri {parts} B)",
            c.bytes
        );
        if bsz == 6 {
            assert!(c.bytes <= 28_000_000, "C1: zona {} B", c.bytes);
            assert!(c.bytes >= 26_695_680);
        }
        let (zone, qmds, picks) =
            pack_tiered_nt_filled(&l, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
        let mut za = zone.clone();
        let wq = qt::finish_wq(&mut za, ZONE, &l, &qmds, 0, &picks, &p, Q8P, &a, PWQ, 3).unwrap();
        let mut zb = zone.clone();
        let wqa = qt::finish_wq_dyx(&mut zb, ZONE, &l, &qmds, 0, &picks, &p, Q8P, &a, PWQ, &d, 3)
            .unwrap();
        assert_eq!(
            (wq.0.len(), wqa.0.len()),
            (679, 583),
            "fara cap (+8 cu capul)"
        );
        let mut zc = za.clone();
        let x = qt::finish_cst(&mut zc, ZONE, &l, &qmds, 0, wq, &c, PCST).unwrap();
        let mut zd = zb.clone();
        let y = qt::finish_cst(&mut zd, ZONE, &l, &qmds, 0, wqa, &c, PCST).unwrap();
        assert_eq!(
            (x.0.len(), y.0.len()),
            (582, 486),
            "C1: -97 (cu capul 687 -> 590, 591 -> 494)"
        );
        // the profile of the step with the head: 590 names
        let pr = nvidia_ga104::train_profile::StepProfile::from_mixed(&l, &picks)
            .unwrap()
            .with_cst(&c)
            .unwrap()
            .with_q8(&x.1)
            .unwrap();
        assert_eq!(pr.launches(), 582);
    }
}

// T385 — C-173 "pieces left": the first pass of the bias column sums (`colsum_part`, bias mode) folded into the pairs'
// `q8_wmax` over dY (`docs/C-169_PAS_8BITI_PLAN.md` §65, session 360). CALCUL on #513's lists; nothing reached a board.

/// dy, p0, rows, c, hat, chunk of a `colsum_part`.
type T385Part = (u64, u64, u32, u32, u32, u32);

/// The `colsum_part` arguments of a launch, read from its cbuf.
fn t385_part(l: &MixedLaunch) -> Option<T385Part> {
    let MixedLaunch::Std(x) = l else { return None };
    if x.prog != Prog::ColsumPart {
        return None;
    }
    let cb = &x.cbuf;
    let u64_at = |o: usize| u64::from_le_bytes(cb[o..o + 8].try_into().unwrap());
    let u32_at = |o: usize| u32::from_le_bytes(cb[o..o + 4].try_into().unwrap());
    Some((
        u64_at(0x28),
        u64_at(0x48),
        u32_at(0x58),
        u32_at(0x5c),
        u32_at(0x60),
        u32_at(0x64),
    ))
}

/// T385a (P1), CALCUL: on #513 lot 2 and 6, every bias `colsum_part` sums the dY of exactly one `-wqa` pair (48 of
/// the 73), with the chunk of `default_chunk(t)`; the other 25 are the LayerNorms. Where each sits in the list
/// relative to its pair's dX product, and that no product between them writes over its dY.
#[test]
fn t385a_bias_sums_are_the_pairs_dy() {
    for bsz in [2usize, 6] {
        let (plan, l) = list_513(bsz, true);
        let bytes = 4 * plan.n_params as u64;
        let (w, g) = ((plan.w, bytes), (plan.g, bytes));
        let base = up_mib(VA + (1 << 30) + plan.bytes());
        let p = qt::plan(&l, w, g, base).unwrap();
        let pairs = p.dyx_pairs();
        assert_eq!(pairs.len(), 48);
        let t = bsz as u32 * 512;
        let chunk = nvidia_ga104::colsum_part::default_chunk(t);
        let parts: Vec<(usize, T385Part)> = l
            .iter()
            .enumerate()
            .filter_map(|(i, x)| t385_part(x).map(|a| (i, a)))
            .collect();
        assert_eq!(parts.len(), 73);
        let bias: Vec<_> = parts.iter().filter(|(_, a)| a.4 == 0).collect();
        let lns = parts.iter().filter(|(_, a)| a.4 == 1).count();
        assert_eq!((bias.len(), lns), (48, 25), "lot {bsz}");
        let mut deltas = std::collections::BTreeMap::new();
        let mut used = std::collections::BTreeMap::new();
        let (mut b_bias, mut b_ln) = (0u64, 0u64);
        for (_, a) in &parts {
            let v = 4 * u64::from(a.2) * u64::from(a.3);
            if a.4 == 0 {
                b_bias += v;
            } else {
                b_ln += 2 * v + 8 * u64::from(a.2);
            }
        }
        for (ci, a) in &bias {
            assert_eq!((a.2, a.5), (t, chunk), "lot {bsz}: rows / chunk");
            // the dY buffers are reused layer after layer: the pair is the nearest one with the same dY
            let (dx, dw) = *pairs
                .iter()
                .filter(|(dx, _)| p.jobs[*dx].dy == a.0)
                .min_by_key(|(dx, _)| (p.jobs[*dx].index as i64 - *ci as i64).abs())
                .expect("o pereche cu acelasi dY");
            *used.entry(dx).or_insert(0usize) += 1;
            let jx = &p.jobs[dx];
            assert_eq!(jx.n, a.3, "c = n al perechii");
            // positions in the list: the sum vs the dX product (the pair's q8_wmax runs right before dX)
            let d = *ci as i64 - jx.index as i64;
            *deltas.entry(d).or_insert(0usize) += 1;
            // no product between the two positions writes over dY
            let (lo, hi) = if *ci < jx.index {
                (*ci, jx.index)
            } else {
                (jx.index, *ci)
            };
            let len = 4 * u64::from(t) * u64::from(a.3);
            for f in &p.jobs {
                if f.index > lo && f.index < hi {
                    let out_len = match f.product {
                        nvidia_ga104::q8_linear::Product::Fwd => {
                            4 * u64::from(f.t) * u64::from(f.n)
                        }
                        nvidia_ga104::q8_linear::Product::Dx => 4 * u64::from(f.t) * u64::from(f.k),
                        nvidia_ga104::q8_linear::Product::Dw => 4 * u64::from(f.n) * u64::from(f.k),
                    };
                    assert!(
                        f.out + out_len <= a.0 || a.0 + len <= f.out,
                        "lot {bsz}: produsul {} scrie peste dY intre suma si pereche",
                        f.index
                    );
                }
            }
            let _ = dw;
        }
        assert_eq!(used.len(), 48, "lot {bsz}: fiecare pereche are suma ei");
        assert!(used.values().all(|v| *v == 1));
        println!(
            "kt c385a lot {bsz}: t {t} chunk {chunk} G {}; suma bias - dX (pozitii in lista): {deltas:?}; octeti colsum_part: bias {:.3} GB, LayerNorm {:.3} GB",
            t.div_ceil(chunk),
            b_bias as f64 / 1e9,
            b_ln as f64 / 1e9
        );
    }
}

const PCSW: [u64; 2] = [PROGS + 0x1_0000 * 147, PROGS + 0x1_0000 * 148];
const _: () = assert!(PROGS + 0x1_0000 * 149 <= HEAP);
const PLNS: u64 = PROGS + 0x1_0000 * 149;
const _: () = assert!(PROGS + 0x1_0000 * 150 <= HEAP);
static RUN_LNS: AtomicUsize = AtomicUsize::new(0);

fn c_ln_back_res_cs(l: &mut gpu_sim::cmdproc::Launch<'_>) -> gpu_core::error::GpuResult<()> {
    RUN_LNS.fetch_add(1, Ordering::SeqCst);
    gpu_sim::cmdproc::ln_back_res_cs_on_cpu(l)
}

static RUN_CSW: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];

const PPP: u64 = PROGS + 0x1_0000 * 150;
const _: () = assert!(PROGS + 0x1_0000 * 151 <= HEAP);
static RUN_PP: AtomicUsize = AtomicUsize::new(0);
/// C-169 §72 (U): where `q8_wscale_u` is loaded (after `_pp`, whose 100 080 B take slots 150–151), and how many times
/// it ran.
const PWSU: u64 = PROGS + 0x1_0000 * 152;
const _: () = assert!(PPP + nvidia_ga104::mm_s8_v9::V9N_NT_RS_PP.code.len() as u64 <= PWSU);
const _: () = assert!(PROGS + 0x1_0000 * 153 <= HEAP);
static RUN_WSU: AtomicUsize = AtomicUsize::new(0);
/// C-169 §72 (F): where `q8_wmax_sc` is loaded, and how many times it ran.
const PWSF: u64 = PROGS + 0x1_0000 * 153;
const _: () = assert!(PROGS + 0x1_0000 * 154 <= HEAP);
static RUN_WSF: AtomicUsize = AtomicUsize::new(0);

fn c_wmax_sc(l: &mut gpu_sim::cmdproc::Launch<'_>) -> gpu_core::error::GpuResult<()> {
    RUN_WSF.fetch_add(1, Ordering::SeqCst);
    gpu_sim::cmdproc::q8_wmax_sc_on_cpu(l)
}

/// The last rewrite of [`sim_run_q8_x`]: none, `finish_wsu` (C-169 §72 (U)), `finish_wsf` (§72 (F)) or
/// `finish_rows_w` (§75: `ln_fwd_q8` / `q8_rows` on one warp per row).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum WsLast {
    No,
    U,
    F,
    Rw,
}

/// C-169 §75: where `ln_fwd_q8_w` and `q8_rows_w` are loaded, and how many times each ran.
const PLNW: u64 = PROGS + 0x1_0000 * 154;
const PROWSW: u64 = PROGS + 0x1_0000 * 155;
const _: () = assert!(PROGS + 0x1_0000 * 156 <= HEAP);
static RUN_RW: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];

fn c_ln_q8_w(l: &mut gpu_sim::cmdproc::Launch<'_>) -> gpu_core::error::GpuResult<()> {
    RUN_RW[0].fetch_add(1, Ordering::SeqCst);
    gpu_sim::cmdproc::ln_fwd_q8_w_on_cpu(l)
}

fn c_rows_w(l: &mut gpu_sim::cmdproc::Launch<'_>) -> gpu_core::error::GpuResult<()> {
    RUN_RW[1].fetch_add(1, Ordering::SeqCst);
    gpu_sim::cmdproc::q8_rows_w_on_cpu(l)
}

fn c_wscale_u(l: &mut gpu_sim::cmdproc::Launch<'_>) -> gpu_core::error::GpuResult<()> {
    RUN_WSU.fetch_add(1, Ordering::SeqCst);
    gpu_sim::cmdproc::q8_wscale_on_cpu(l)
}

fn c_q8_rs_pp(l: &mut gpu_sim::cmdproc::Launch<'_>) -> gpu_core::error::GpuResult<()> {
    RUN_PP.fetch_add(1, Ordering::SeqCst);
    gpu_sim::cmdproc::mm_s8_v9n_nt_rs_pp_on_cpu(l)
}

fn c_wmax_cs(l: &mut gpu_sim::cmdproc::Launch<'_>) -> gpu_core::error::GpuResult<()> {
    RUN_CSW[0].fetch_add(1, Ordering::SeqCst);
    gpu_sim::cmdproc::q8_wmax_cs_on_cpu(l)
}
fn c_wscale_h(l: &mut gpu_sim::cmdproc::Launch<'_>) -> gpu_core::error::GpuResult<()> {
    RUN_CSW[1].fetch_add(1, Ordering::SeqCst);
    gpu_sim::cmdproc::q8_wscale_h_on_cpu(l)
}

/// C-169 §65: 5 steps of the 8-bit step with 1b, the pairs (`finish_wq_dyx`) and the sums' second pass on `colsum_tab`
/// (`finish_cst`), with or without the pairs' bias sums folded into `q8_wmax_cs` (`finish_csw`). Returns the run, the
/// QMDs of one step, the kinds of the last step, the int8 copies after step 5 and the areas.
#[allow(clippy::type_complexity)]
fn sim_run_q8_csw(
    csw: bool,
    lns: bool,
    pp: bool,
) -> (
    Run8,
    usize,
    Vec<Q8Kind>,
    Vec<u8>,
    Option<(qt::CstArea, qt::CswArea)>,
) {
    sim_run_q8_x(csw, lns, pp, WsLast::No)
}

#[allow(clippy::type_complexity)]
/// [`sim_run_q8_csw`] with, as the last rewrite, every `q8_wscale` moved onto `q8_wscale_u` (`finish_wsu`, [`WsLast::U`])
/// or every `q8_wmax` + `q8_wscale` folded into `q8_wmax_sc` (`finish_wsf`, [`WsLast::F`]; its counter area written
/// once, before step 1: every launch must leave it 0 for the next).
fn sim_run_q8_x(
    csw: bool,
    lns: bool,
    pp: bool,
    ws: WsLast,
) -> (
    Run8,
    usize,
    Vec<Q8Kind>,
    Vec<u8>,
    Option<(qt::CstArea, qt::CswArea)>,
) {
    sim_run_q8_y(csw, lns, pp, ws, 0)
}

/// C-169 §77 P3: where `mm_s8_v9n_nt_rs_gelu_pm`, `_geluf_pm` and `q8_wscale_g` are loaded, how many times each ran,
/// and the `-pmax` area of the last run.
const PMAXP: qt::PmaxPrograms = qt::PmaxPrograms {
    gelu_pm: PROGS + 0x1_0000 * 157,
    geluf_pm: PROGS + 0x1_0000 * 158,
    wscale_g: PROGS + 0x1_0000 * 159,
};
// q8_rows_w (at slot 155) is 76 496 B: it runs into slot 156, so the new programs start at 157.
const _: () = assert!(PROWSW + 76_496 <= PMAXP.gelu_pm);
const _: () = assert!(PROGS + 0x1_0000 * 160 <= HEAP);
static RUN_PM: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];
static LAST_PMAX: std::sync::Mutex<Option<qt::PmaxArea>> = std::sync::Mutex::new(None);

fn c_gelu_pm(l: &mut gpu_sim::cmdproc::Launch<'_>) -> gpu_core::error::GpuResult<()> {
    RUN_PM[0].fetch_add(1, Ordering::SeqCst);
    gpu_sim::cmdproc::mm_s8_v9n_nt_rs_gelu_pm_on_cpu(l)
}
fn c_geluf_pm(l: &mut gpu_sim::cmdproc::Launch<'_>) -> gpu_core::error::GpuResult<()> {
    RUN_PM[1].fetch_add(1, Ordering::SeqCst);
    gpu_sim::cmdproc::mm_s8_v9n_nt_rs_geluf_pm_on_cpu(l)
}
fn c_wscale_g(l: &mut gpu_sim::cmdproc::Launch<'_>) -> gpu_core::error::GpuResult<()> {
    RUN_PM[2].fetch_add(1, Ordering::SeqCst);
    gpu_sim::cmdproc::q8_wscale_g_on_cpu(l)
}

/// C-169 §81 Q3: where `attn_fwd_tc_pm` and `attn_back_tile_tc16_v4_pm` are loaded, and how many times each ran.
const PATTN: qt::AttnPmPrograms = qt::AttnPmPrograms {
    fwd: AFT,
    fwd_pm: PROGS + 0x1_0000 * 160,
    back_v4: ATC16V4,
    back_pm: PROGS + 0x1_0000 * 161,
};
const _: () = assert!(PROGS + 0x1_0000 * 162 <= HEAP);
static RUN_APM: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
static LAST_PMAX2: std::sync::Mutex<Option<qt::PmaxAttnArea>> = std::sync::Mutex::new(None);

fn c_attn_fwd_pm(l: &mut gpu_sim::cmdproc::Launch<'_>) -> gpu_core::error::GpuResult<()> {
    RUN_APM[0].fetch_add(1, Ordering::SeqCst);
    gpu_sim::cmdproc::attn_fwd_tc_pm_on_cpu(l)
}
fn c_attn_back_pm(l: &mut gpu_sim::cmdproc::Launch<'_>) -> gpu_core::error::GpuResult<()> {
    RUN_APM[1].fetch_add(1, Ordering::SeqCst);
    gpu_sim::cmdproc::attn_back_tile_tc16_v4_pm_on_cpu(l)
}

/// The simulated board with every program of the 8-bit chains of [`sim_run_q8_y`] registered and loaded (`-wq`,
/// `-wqa`, `-cst`, `-csw`, `-lns`, `-pp`, `-wsu`, `-wsf`, `-rw`, `-pmax`, `-pmax2`).
fn board_q8_full() -> CommandProcessor {
    use gpu_sim::cmdproc::{Q8_COLS_T_V3_NEEDS, Q8_WMAX_CS_NEEDS, Q8_WMAX_NEEDS, Q8_WQ_NEEDS};
    use nvidia_ga104::colsum_tab::COLSUM_TAB;
    use nvidia_ga104::q8_step::{COLS_T_V3, WMAX, WMAX_CS, WQ, WSCALE, WSCALE_H};
    let mut cp = board_q8();
    cp.register_program_with_needs(COLS_T_V3.code, c_q8_cols_t_v3, Q8_COLS_T_V3_NEEDS);
    cp.mem.write(Q8P.cols_t, COLS_T_V3.code);
    cp.register_program_with_needs(WMAX.code, c_wmax, Q8_WMAX_NEEDS);
    cp.register_program_with_needs(WSCALE.code, c_wscale, Needs::default());
    cp.register_program_with_needs(WQ.code, c_wq, Q8_WQ_NEEDS);
    for (va, p) in [(PWQ.wmax, WMAX), (PWQ.wscale, WSCALE), (PWQ.wq, WQ)] {
        cp.mem.write(va, p.code);
    }
    cp.register_program_with_needs(COLSUM_TAB.code, c_cst, Needs::default());
    cp.mem.write(PCST, COLSUM_TAB.code);
    cp.register_program_with_needs(WMAX_CS.code, c_wmax_cs, Q8_WMAX_CS_NEEDS);
    cp.register_program_with_needs(WSCALE_H.code, c_wscale_h, Needs::default());
    cp.mem.write(PCSW[0], WMAX_CS.code);
    cp.mem.write(PCSW[1], WSCALE_H.code);
    cp.register_program_with_needs(
        nvidia_ga104::ln_back_res_cs::LN_BACK_RES_CS,
        c_ln_back_res_cs,
        gpu_sim::cmdproc::LN_BACK_RES_CS_NEEDS,
    );
    cp.mem
        .write(PLNS, nvidia_ga104::ln_back_res_cs::LN_BACK_RES_CS);
    cp.register_program_with_needs(
        nvidia_ga104::mm_s8_v9::V9N_NT_RS_PP.code,
        c_q8_rs_pp,
        gpu_sim::cmdproc::MM_S8_V9N_RS_PP_NEEDS,
    );
    cp.mem.write(PPP, nvidia_ga104::mm_s8_v9::V9N_NT_RS_PP.code);
    cp.register_program_with_needs(
        nvidia_ga104::q8_step::WSCALE_U.code,
        c_wscale_u,
        Needs::default(),
    );
    cp.mem.write(PWSU, nvidia_ga104::q8_step::WSCALE_U.code);
    cp.register_program_with_needs(
        nvidia_ga104::q8_step::WMAX_SC.code,
        c_wmax_sc,
        gpu_sim::cmdproc::Q8_WMAX_SC_NEEDS,
    );
    cp.mem.write(PWSF, nvidia_ga104::q8_step::WMAX_SC.code);
    cp.register_program_with_needs(
        nvidia_ga104::ln_fwd::LN_FWD_Q8_W,
        c_ln_q8_w,
        gpu_sim::cmdproc::ROWS_W_NEEDS,
    );
    cp.mem.write(PLNW, nvidia_ga104::ln_fwd::LN_FWD_Q8_W);
    cp.register_program_with_needs(
        nvidia_ga104::q8_step::ROWS_W.code,
        c_rows_w,
        gpu_sim::cmdproc::ROWS_W_NEEDS,
    );
    cp.mem.write(PROWSW, nvidia_ga104::q8_step::ROWS_W.code);
    {
        use nvidia_ga104::mm_s8_v9::{V9N_NT_RS_GELU_PM, V9N_NT_RS_GELUF_PM};
        let rs = gpu_sim::cmdproc::MM_S8_V9N_RS_NEEDS;
        cp.register_program_with_needs(V9N_NT_RS_GELU_PM.code, c_gelu_pm, rs);
        cp.register_program_with_needs(V9N_NT_RS_GELUF_PM.code, c_geluf_pm, rs);
        cp.register_program_with_needs(
            nvidia_ga104::q8_step::WSCALE_G.code,
            c_wscale_g,
            Needs::default(),
        );
        cp.mem.write(PMAXP.gelu_pm, V9N_NT_RS_GELU_PM.code);
        cp.mem.write(PMAXP.geluf_pm, V9N_NT_RS_GELUF_PM.code);
        cp.mem
            .write(PMAXP.wscale_g, nvidia_ga104::q8_step::WSCALE_G.code);
        use nvidia_ga104::attn_back_tile_tc16_v4::ATTN_BACK_TILE_TC16_V4_PM;
        use nvidia_ga104::attn_fwd_tc::ATTN_FWD_TC_PM;
        cp.register_program_with_needs(
            ATTN_FWD_TC_PM,
            c_attn_fwd_pm,
            gpu_sim::cmdproc::ATTN_FWD_TC_PM_NEEDS,
        );
        cp.register_program_with_needs(
            ATTN_BACK_TILE_TC16_V4_PM,
            c_attn_back_pm,
            gpu_sim::cmdproc::ATTN_BACK_TILE_TC16_V4_PM_NEEDS,
        );
        cp.mem.write(PATTN.fwd_pm, ATTN_FWD_TC_PM);
        cp.mem.write(PATTN.back_pm, ATTN_BACK_TILE_TC16_V4_PM);
    }
    cp
}

/// [`sim_run_q8_x`] with, when `pmax` = 1, the producers' partial maxima (`finish_pmax`, C-169 §77 P3) applied after
/// `finish_pp` and before the last rewrite (its tables written once, before step 1); when `pmax` = 2, the same with
/// the attention producers too (`pmax_area_attn` + `finish_pmax_attn`, C-169 §81 Q3).
#[allow(clippy::type_complexity)]
fn sim_run_q8_y(
    csw: bool,
    lns: bool,
    pp: bool,
    ws: WsLast,
    pmax: u8,
) -> (
    Run8,
    usize,
    Vec<Q8Kind>,
    Vec<u8>,
    Option<(qt::CstArea, qt::CswArea)>,
) {
    let (inputs, targets) = batch();
    let params = initial();
    let plan = plan_mini(&inputs, true);
    let mut cp = board_q8_full();
    for (va, b) in plan.uploads(&params, &inputs, &targets).unwrap() {
        cp.mem.write(va, &b);
    }
    for (va, b) in plan.mixed_uploads(scale()).unwrap() {
        cp.mem.write(va, &b);
    }
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let mut first = 0x7000u32;
    let mut run = Run8 {
        losses: Vec::new(),
        grad1: Vec::new(),
        after: Vec::new(),
    };
    let (mut launches, mut kinds, mut copies, mut areas) = (0, Vec::new(), Vec::new(), None);
    for step in 1..=STEPS {
        let list = plan
            .step_mixed(Recipe::AdamW513, &opt, step, scale())
            .unwrap();
        let list =
            ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(list).unwrap()).unwrap())
                .unwrap();
        let (zone, qmds, picks) =
            pack_tiered_nt_filled(&list, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
        let bytes = 4 * plan.n_params as u64;
        let (w, g) = ((plan.w, bytes), (plan.g, bytes));
        let base = up_mib(HEAP + plan.bytes());
        let p = qt::plan(&list, w, g, base).unwrap();
        let mut z = zone.clone();
        let a = p.wq_area(up_mib(p.base + p.bytes), w, g).unwrap();
        let d = p.dyx_area(up_mib(a.table + a.bytes), w, g, &a).unwrap();
        let avoid = [
            (HEAP, plan.bytes()),
            (p.base, p.bytes),
            (a.table, a.bytes),
            (d.base, d.bytes),
        ];
        let c = qt::cst_area(&list, up_mib(d.base + d.bytes), &avoid).unwrap();
        if step == 1 {
            cp.mem.write(a.table, &a.table_bytes);
            cp.mem.write(d.base, &d.table_bytes);
            cp.mem.write(c.base, &c.table_bytes);
        }
        let out = qt::finish_wq_dyx(
            &mut z, ZONE, &list, &qmds, 0, &picks, &p, Q8P, &a, PWQ, &d, 3,
        )
        .unwrap();
        let out = qt::finish_cst(&mut z, ZONE, &list, &qmds, 0, out, &c, PCST).unwrap();
        let mut av_all = avoid.to_vec();
        av_all.push((c.base, c.bytes));
        let (qo, k) = if csw {
            let mut av = avoid.to_vec();
            av.push((c.base, c.bytes));
            let s = p
                .csw_area(&list, &d, &c, up_mib(c.base + c.bytes), &av)
                .unwrap();
            if step == 1 {
                cp.mem.write(s.base, &s.table_bytes);
            }
            av_all.push((s.base, s.bytes));
            let r =
                qt::finish_csw(&mut z, ZONE, &list, &qmds, 0, out, &p, &d, &c, &s, PCSW).unwrap();
            let r = if lns {
                let la = qt::lns_area(&list, &c).unwrap();
                qt::finish_lns(&mut z, ZONE, &list, &qmds, 0, r, &c, &la, PLNS).unwrap()
            } else {
                r
            };
            areas = Some((c, s));
            r
        } else {
            out
        };
        let (qo, k) = if pp {
            qt::finish_pp(&mut z, ZONE, (qo, k), Q8P.rs, PPP).unwrap()
        } else {
            (qo, k)
        };
        let (qo, k) = if pmax == 2 {
            let end = av_all.iter().map(|r| r.0 + r.1).max().unwrap();
            let m = p
                .pmax_area_attn(&list, &d, up_mib(end), w, g, &av_all)
                .unwrap();
            if step == 1 {
                cp.mem.write(m.area.base, &m.area.table_bytes);
            }
            av_all.push((m.area.base, m.area.bytes));
            let r = qt::finish_pmax_attn(
                &mut z,
                ZONE,
                &list,
                &qmds,
                0,
                (qo, k),
                &p,
                Q8P,
                PWQ,
                &d,
                &m,
                PMAXP,
                PATTN,
            )
            .unwrap();
            *LAST_PMAX2.lock().unwrap() = Some(m);
            r
        } else if pmax == 1 {
            let end = av_all.iter().map(|r| r.0 + r.1).max().unwrap();
            let m = p.pmax_area(&d, up_mib(end), w, g, &av_all).unwrap();
            if step == 1 {
                cp.mem.write(m.base, &m.table_bytes);
            }
            av_all.push((m.base, m.bytes));
            let r = qt::finish_pmax(
                &mut z,
                ZONE,
                &list,
                &qmds,
                0,
                (qo, k),
                &p,
                Q8P,
                PWQ,
                &d,
                &m,
                PMAXP,
            )
            .unwrap();
            *LAST_PMAX.lock().unwrap() = Some(m);
            r
        } else {
            (qo, k)
        };
        let (qo, k) = match ws {
            WsLast::No => (qo, k),
            WsLast::U => qt::finish_wsu(&mut z, ZONE, (qo, k), [PWQ.wscale, PWSU]).unwrap(),
            WsLast::F => {
                let end = av_all.iter().map(|r| r.0 + r.1).max().unwrap();
                let f = p
                    .wsf_area(up_mib(end), w, g, &a, Some(&d), &av_all)
                    .unwrap();
                if step == 1 {
                    cp.mem.write(f.base, &f.counter_bytes);
                }
                qt::finish_wsf(&mut z, ZONE, (qo, k), &f, [PWQ.wmax, PWQ.wscale, PWSF]).unwrap()
            }
            WsLast::Rw => qt::finish_rows_w(
                &mut z,
                ZONE,
                (qo, k),
                [Q8P.ln_fwd_q8, PLNW, Q8P.rows, PROWSW],
            )
            .unwrap(),
        };
        launches = qo.len();
        kinds = k;
        submit(&mut cp, &mut first, &z, &qo).unwrap_or_else(|e| panic!("pasul {step}: {e}"));
        let rows = cp.mem.read_f32s(plan.loss_rows, B * T).unwrap();
        run.losses.push(ts::Outcome::mean_loss(&rows) as f64);
        if step == 1 {
            let inv = 1.0 / scale();
            let g = cp.mem.read_f32s(plan.g, plan.n_params).unwrap();
            let g: Vec<f32> = g.iter().map(|x| x * inv).collect();
            run.grad1 = plan.unflat(&g).unwrap();
        }
        if step == STEPS {
            let mut v = vec![0u8; p.weight_bytes as usize];
            cp.mem.read(p.base, &mut v).unwrap();
            copies = v;
        }
    }
    run.after = plan
        .unflat(&cp.mem.read_f32s(plan.w, plan.n_params).unwrap())
        .unwrap();
    (run, launches, kinds, copies, areas)
}

/// T385e (K3 on the step), SIMULARE: the mini model, 5 steps, over `-wqa -cst` — the pairs' bias sums folded into
/// `q8_wmax_cs` = without, bit for bit (losses, step-1 gradient, weights after 5 steps, int8 copies); one QMD fewer per
/// pair (8); `q8_wmax_cs` / `q8_wscale_h` ran once per pair and step; the profile follows. Refusals leave the zone.
#[test]
fn t385e_mini_csw() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let s = STEPS as usize;
    let (a, na, _ka, ca, _) = sim_run_q8_csw(false, false, false);
    let r0: [usize; 2] = core::array::from_fn(|i| RUN_CSW[i].load(Ordering::SeqCst));
    let (b, nb, kb, cb, areas) = sim_run_q8_csw(true, false, false);
    let r1: [usize; 2] = core::array::from_fn(|i| RUN_CSW[i].load(Ordering::SeqCst));
    let (cst, csw) = areas.unwrap();
    assert_eq!(csw.pairs.len(), 8, "8 perechi in modelul mic");
    assert_eq!(csw.h, 16, "H = bucata lui colsum_part la t = 128");
    assert_eq!(nb + 8, na, "K4: o lansare mai putin pe pereche");
    assert_eq!([r1[0] - r0[0], r1[1] - r0[1]], [8 * s, 8 * s]);
    let lb = |r: &Run8| r.losses.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(lb(&a), lb(&b), "K3: pierderile");
    for (x, y) in a.grad1.iter().zip(&b.grad1) {
        assert_eq!(bits(x), bits(y), "K3: gradientul pasului 1");
    }
    for (x, y) in a.after.iter().zip(&b.after) {
        assert_eq!(bits(x), bits(y), "K3: greutatile dupa 5 pasi");
    }
    assert_eq!(ca, cb, "K3: copiile int8 dupa pasul 5");
    let m1 = mini_step1();
    let pr = nvidia_ga104::train_profile::StepProfile::from_mixed(&m1.list, &m1.picks)
        .unwrap()
        .with_csw(&cst, &csw)
        .unwrap()
        .with_q8(&kb)
        .unwrap();
    assert_eq!(pr.launches(), nb);

    // refusals: a moved area, a missing / unaligned program, another list; the zone is left as it was
    let m = mini_step1();
    let p = q8_mini(&m);
    let bytes = 4 * m.plan.n_params as u64;
    let (w, g) = ((m.plan.w, bytes), (m.plan.g, bytes));
    let wa = p.wq_area(up_mib(p.base + p.bytes), w, g).unwrap();
    let d = p.dyx_area(up_mib(wa.table + wa.bytes), w, g, &wa).unwrap();
    let c = qt::cst_area(&m.list, up_mib(d.base + d.bytes), &[]).unwrap();
    let s1 = p
        .csw_area(&m.list, &d, &c, up_mib(c.base + c.bytes), &[])
        .unwrap();
    assert!(p.csw_area(&m.list, &d, &c, d.base, &[]).is_err());
    assert!(p.csw_area(&m.list, &d, &c, s1.base + 8, &[]).is_err());
    let mut zw = m.zone.clone();
    let out = qt::finish_wq_dyx(
        &mut zw, ZONE, &m.list, &m.qmds, 0, &m.picks, &p, Q8P, &wa, PWQ, &d, 3,
    )
    .unwrap();
    let out = qt::finish_cst(&mut zw, ZONE, &m.list, &m.qmds, 0, out, &c, PCST).unwrap();
    let moved = qt::CswArea {
        base: s1.base + 256,
        ..s1.clone()
    };
    for (ar, pv) in [
        (&moved, PCSW),
        (&s1, [0, PCSW[1]]),
        (&s1, [PCSW[0], PCSW[1] + 8]),
    ] {
        let mut z = zw.clone();
        assert!(
            qt::finish_csw(
                &mut z,
                ZONE,
                &m.list,
                &m.qmds,
                0,
                out.clone(),
                &p,
                &d,
                &c,
                ar,
                pv
            )
            .is_err()
        );
        assert_eq!(z, zw, "refuzul nu atinge zona");
    }
    // a pair's cbuf that is not the one job_launches_dyx made: refused, zone untouched
    let (q, _) = out
        .0
        .iter()
        .zip(&out.1)
        .find(|(_, k)| matches!(k, Q8Kind::Round { prog } if *prog == "q8_wmax"))
        .unwrap();
    let mut zb = zw.clone();
    zb[(q - ZONE) as usize - nvidia_ga104::q8_step::CBUF_BYTES + 0x700] ^= 0x40;
    let before = zb.clone();
    assert!(
        qt::finish_csw(
            &mut zb,
            ZONE,
            &m.list,
            &m.qmds,
            0,
            out.clone(),
            &p,
            &d,
            &c,
            &s1,
            PCSW
        )
        .is_err()
    );
    assert_eq!(zb, before, "refuzul nu atinge zona");
}

/// T385f (K4), CALCUL on #513's lists (lot 2 and 6): 48 pairs folded; 486 → 438 QMDs over `-wqa -cst` without the
/// head (494 → 446 with it); H; the area; `q8_wmax_cs` blocks per pair.
#[test]
fn t385f_513_csw() {
    for bsz in [2usize, 6] {
        let (plan, l) = list_513(bsz, true);
        let bytes = 4 * plan.n_params as u64;
        let (w, g) = ((plan.w, bytes), (plan.g, bytes));
        let base = up_mib(VA + (1 << 30) + plan.bytes());
        let p = qt::plan(&l, w, g, base).unwrap();
        let a = p.wq_area(up_mib(p.base + p.bytes), w, g).unwrap();
        let d = p.dyx_area(up_mib(a.table + a.bytes), w, g, &a).unwrap();
        let avoid = [
            (VA + (1 << 30), plan.bytes()),
            (p.base, p.bytes),
            (a.table, a.bytes),
            (d.base, d.bytes),
        ];
        let c = qt::cst_area(&l, up_mib(d.base + d.bytes), &avoid).unwrap();
        let mut av = avoid.to_vec();
        av.push((c.base, c.bytes));
        let s = p
            .csw_area(&l, &d, &c, up_mib(c.base + c.bytes), &av)
            .unwrap();
        assert_eq!(s.pairs.len(), 48);
        assert_eq!(s.h, if bsz == 6 { 56 } else { 32 });
        let (zone, qmds, picks) =
            pack_tiered_nt_filled(&l, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
        let mut z = zone.clone();
        let wqa =
            qt::finish_wq_dyx(&mut z, ZONE, &l, &qmds, 0, &picks, &p, Q8P, &a, PWQ, &d, 3).unwrap();
        let y = qt::finish_cst(&mut z, ZONE, &l, &qmds, 0, wqa, &c, PCST).unwrap();
        let ny = y.0.len();
        let x = qt::finish_csw(&mut z, ZONE, &l, &qmds, 0, y, &p, &d, &c, &s, PCSW).unwrap();
        assert_eq!((ny, x.0.len()), (486, 438), "K4: -48 (cu capul 494 -> 446)");
        let cnt = |name: &str| {
            x.1.iter()
                .filter(|k| matches!(k, Q8Kind::Round { prog } if *prog == name))
                .count()
        };
        assert_eq!(
            [
                cnt("q8_wmax"),
                cnt("q8_wscale"),
                cnt("q8_wmax_cs"),
                cnt("q8_wscale_h")
            ],
            [0, 0, 48, 48]
        );
        let pr = nvidia_ga104::train_profile::StepProfile::from_mixed(&l, &picks)
            .unwrap()
            .with_csw(&c, &s)
            .unwrap()
            .with_q8(&x.1)
            .unwrap();
        assert_eq!(pr.launches(), 438);
        let (bmin, bmax) = s.pairs.iter().fold((u32::MAX, 0), |(lo, hi), q| {
            (lo.min(q.blocks[0]), hi.max(q.blocks[0]))
        });
        println!(
            "kt c385f CALCUL: #513 lot {bsz}: H {} ; {ny} -> {} QMD (fara cap); q8_wmax_cs {bmin}-{bmax} blocuri pe pereche; zona {} B (tabele {} B)",
            s.h,
            x.0.len(),
            s.bytes,
            s.table_bytes.len()
        );
    }
}

/// T386a (§67, CALCUL): the 25 LayerNorm `colsum_part` (hat = 1) on #513 lot 2 and 6. Each one reads exactly the
/// dy, x, μ and rstd of one LayerNorm-backward launch (24 `ln_back_res`, 1 `ln_back` for the final LayerNorm), with
/// the chunk of `default_chunk(t)`, and the programs between the two positions in the list are only other column
/// sums (nothing that writes) — so the sums could be made by the LayerNorm-backward block itself.
#[test]
fn t386a_ln_sums_are_the_ln_back_inputs() {
    for bsz in [2usize, 6] {
        let (_plan, l) = list_513(bsz, true);
        let t = bsz as u32 * 512;
        let chunk = nvidia_ga104::colsum_part::default_chunk(t);
        let u64_at = |cb: &[u8], o: usize| u64::from_le_bytes(cb[o..o + 8].try_into().unwrap());
        // (index, prog, x, dy, mean, rstd)
        let mut backs = Vec::new();
        for (i, m) in l.iter().enumerate() {
            let MixedLaunch::Std(s) = m else { continue };
            if s.prog == Prog::LnBackRes || s.prog == Prog::LnBack {
                let cb = &s.cbuf;
                backs.push((
                    i,
                    s.prog,
                    u64_at(cb, 0x28),
                    u64_at(cb, 0x30),
                    u64_at(cb, 0x40),
                    u64_at(cb, 0x48),
                ));
            }
        }
        assert_eq!(
            backs.iter().filter(|b| b.1 == Prog::LnBackRes).count(),
            24,
            "lot {bsz}"
        );
        assert_eq!(backs.iter().filter(|b| b.1 == Prog::LnBack).count(), 1);
        let mut deltas = std::collections::BTreeMap::new();
        let mut between = std::collections::BTreeMap::new();
        let mut used = std::collections::BTreeSet::new();
        let mut n_ln = 0;
        for (ci, m) in l.iter().enumerate() {
            let Some(a) = t385_part(m) else { continue };
            if a.4 != 1 {
                continue;
            }
            n_ln += 1;
            assert_eq!(
                (a.2, a.3, a.5),
                (t, 768, chunk),
                "lot {bsz}: rows / c / chunk"
            );
            let MixedLaunch::Std(s) = m else {
                unreachable!()
            };
            let cb = &s.cbuf;
            let (dy, x, mean, rstd) = (
                u64_at(cb, 0x28),
                u64_at(cb, 0x30),
                u64_at(cb, 0x38),
                u64_at(cb, 0x40),
            );
            let b = backs
                .iter()
                .filter(|b| (b.2, b.3, b.4, b.5) == (x, dy, mean, rstd))
                .min_by_key(|b| (b.0 as i64 - ci as i64).abs())
                .expect("un LayerNorm inapoi cu aceleasi intrari");
            assert!(
                used.insert(b.0),
                "lot {bsz}: doua sume pe acelasi LayerNorm"
            );
            *deltas
                .entry((b.1 == Prog::LnBack, ci as i64 - b.0 as i64))
                .or_insert(0usize) += 1;
            let (lo, hi) = (ci.min(b.0), ci.max(b.0));
            for (j, mm) in l.iter().enumerate().take(hi).skip(lo + 1) {
                let name = match mm {
                    MixedLaunch::Std(s2) => format!("{:?}", s2.prog),
                    _ => "altul".to_string(),
                };
                let _ = j;
                *between.entry(name).or_insert(0usize) += 1;
            }
        }
        assert_eq!(n_ln, 25, "lot {bsz}");
        eprintln!(
            "T386a lot {bsz}: chunk {chunk}, G {}, deltas (lnf?, suma - ln_back) {deltas:?}, intre {between:?}",
            t.div_ceil(chunk)
        );
        // nothing between the LayerNorm backward and its sums except other column sums (read-only on dy / x)
        for k in between.keys() {
            assert!(k == "ColsumPart" || k == "Colsum", "lot {bsz}: {k} intre");
        }
    }
}

/// T386g (N3 on the step), SIMULARE: the mini model, 5 steps, over `-wqa -cst -csw` — the LayerNorm sums made by
/// `ln_back_res_cs` = without, bit for bit (losses, step-1 gradient, weights after 5 steps, int8 copies); one QMD fewer
/// per `ln_back_res`; `ln_back_res_cs` ran once per LayerNorm and step; the profile follows. Refusals leave the zone.
#[test]
fn t386g_mini_lns() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let s = STEPS as usize;
    let (a, na, _ka, ca, _) = sim_run_q8_csw(true, false, false);
    let r0 = RUN_LNS.load(Ordering::SeqCst);
    let (b, nb, kb, cb, areas) = sim_run_q8_csw(true, true, false);
    let r1 = RUN_LNS.load(Ordering::SeqCst);
    let (cst, csw) = areas.unwrap();
    let m1 = mini_step1();
    let la = qt::lns_area(&m1.list, &cst).unwrap();
    let n_ln = la.pairs.len();
    assert!(n_ln >= 2, "modelul mic are LayerNorm-uri inapoi: {n_ln}");
    eprintln!("T386g: {n_ln} LayerNorm pe ln_back_res_cs; {na} -> {nb} QMD");
    assert_eq!(nb + n_ln, na, "N4: o lansare mai putin pe LayerNorm");
    assert_eq!(r1 - r0, n_ln * s);
    let lb = |r: &Run8| r.losses.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(lb(&a), lb(&b), "N3: pierderile");
    for (x, y) in a.grad1.iter().zip(&b.grad1) {
        assert_eq!(bits(x), bits(y), "N3: gradientul pasului 1");
    }
    for (x, y) in a.after.iter().zip(&b.after) {
        assert_eq!(bits(x), bits(y), "N3: greutatile dupa 5 pasi");
    }
    assert_eq!(ca, cb, "N3: copiile int8 dupa pasul 5");
    let pr = nvidia_ga104::train_profile::StepProfile::from_mixed(&m1.list, &m1.picks)
        .unwrap()
        .with_lns(&cst, Some(&csw), &la)
        .unwrap()
        .with_q8(&kb)
        .unwrap();
    assert_eq!(pr.launches(), nb);

    // refusals: an unaligned / missing program, a changed area, an ln_back_res cbuf that is not the list's
    let m = mini_step1();
    let p = q8_mini(&m);
    let bytes = 4 * m.plan.n_params as u64;
    let (w, g) = ((m.plan.w, bytes), (m.plan.g, bytes));
    let wa = p.wq_area(up_mib(p.base + p.bytes), w, g).unwrap();
    let d = p.dyx_area(up_mib(wa.table + wa.bytes), w, g, &wa).unwrap();
    let c = qt::cst_area(&m.list, up_mib(d.base + d.bytes), &[]).unwrap();
    let mut zw = m.zone.clone();
    let out = qt::finish_wq_dyx(
        &mut zw, ZONE, &m.list, &m.qmds, 0, &m.picks, &p, Q8P, &wa, PWQ, &d, 3,
    )
    .unwrap();
    let out = qt::finish_cst(&mut zw, ZONE, &m.list, &m.qmds, 0, out, &c, PCST).unwrap();
    let l1 = qt::lns_area(&m.list, &c).unwrap();
    let mut changed = l1.clone();
    changed.pairs[0].args.chunk += 1;
    for (ar, pv) in [(&changed, PLNS), (&l1, 0), (&l1, PLNS + 8)] {
        let mut z = zw.clone();
        assert!(
            qt::finish_lns(&mut z, ZONE, &m.list, &m.qmds, 0, out.clone(), &c, ar, pv).is_err()
        );
        assert_eq!(z, zw, "refuzul nu atinge zona");
    }
    let qb = m.qmds[l1.pairs[0].back];
    let mut zb = zw.clone();
    zb[(qb - ZONE) as usize - 0x100 + 0x30] ^= 0x40;
    let before = zb.clone();
    assert!(
        qt::finish_lns(
            &mut zb,
            ZONE,
            &m.list,
            &m.qmds,
            0,
            out.clone(),
            &c,
            &l1,
            PLNS
        )
        .is_err()
    );
    assert_eq!(zb, before, "refuzul nu atinge zona");
}

/// T386h (N4), CALCUL on #513's lists (lot 2 and 6): 24 LayerNorms on `ln_back_res_cs`; 438 → 414 QMDs over
/// `-wqa -cst -csw` without the head (446 → 422 with it), 486 → 462 without `-csw`; the final LayerNorm keeps its sum.
#[test]
fn t386h_513_lns() {
    for bsz in [2usize, 6] {
        let (plan, l) = list_513(bsz, true);
        let bytes = 4 * plan.n_params as u64;
        let (w, g) = ((plan.w, bytes), (plan.g, bytes));
        let base = up_mib(VA + (1 << 30) + plan.bytes());
        let p = qt::plan(&l, w, g, base).unwrap();
        let a = p.wq_area(up_mib(p.base + p.bytes), w, g).unwrap();
        let d = p.dyx_area(up_mib(a.table + a.bytes), w, g, &a).unwrap();
        let avoid = [
            (VA + (1 << 30), plan.bytes()),
            (p.base, p.bytes),
            (a.table, a.bytes),
            (d.base, d.bytes),
        ];
        let c = qt::cst_area(&l, up_mib(d.base + d.bytes), &avoid).unwrap();
        let mut av = avoid.to_vec();
        av.push((c.base, c.bytes));
        let s = p
            .csw_area(&l, &d, &c, up_mib(c.base + c.bytes), &av)
            .unwrap();
        let la = qt::lns_area(&l, &c).unwrap();
        assert_eq!(la.pairs.len(), 24, "lot {bsz}");
        let chunk = nvidia_ga104::colsum_part::default_chunk(bsz as u32 * 512);
        assert!(
            la.pairs
                .iter()
                .all(|q| q.args.chunk == chunk && q.part == q.back + 1)
        );
        assert!(
            la.pairs
                .iter()
                .all(|q| q.args.grid()[0] == (bsz as u32 * 512).div_ceil(chunk))
        );
        let (zone, qmds, picks) =
            pack_tiered_nt_filled(&l, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
        // over -wqa -cst -csw
        let mut z = zone.clone();
        let wqa =
            qt::finish_wq_dyx(&mut z, ZONE, &l, &qmds, 0, &picks, &p, Q8P, &a, PWQ, &d, 3).unwrap();
        let y = qt::finish_cst(&mut z, ZONE, &l, &qmds, 0, wqa, &c, PCST).unwrap();
        let x = qt::finish_csw(&mut z, ZONE, &l, &qmds, 0, y, &p, &d, &c, &s, PCSW).unwrap();
        let nx = x.0.len();
        let v = qt::finish_lns(&mut z, ZONE, &l, &qmds, 0, x, &c, &la, PLNS).unwrap();
        assert_eq!((nx, v.0.len()), (438, 414), "N4: -24 (cu capul 446 -> 422)");
        let pr = nvidia_ga104::train_profile::StepProfile::from_mixed(&l, &picks)
            .unwrap()
            .with_lns(&c, Some(&s), &la)
            .unwrap()
            .with_q8(&v.1)
            .unwrap();
        assert_eq!(pr.launches(), 414);
        // over -wqa -cst only
        let mut z2 = zone.clone();
        let wqa = qt::finish_wq_dyx(&mut z2, ZONE, &l, &qmds, 0, &picks, &p, Q8P, &a, PWQ, &d, 3)
            .unwrap();
        let y = qt::finish_cst(&mut z2, ZONE, &l, &qmds, 0, wqa, &c, PCST).unwrap();
        let v2 = qt::finish_lns(&mut z2, ZONE, &l, &qmds, 0, y, &c, &la, PLNS).unwrap();
        assert_eq!(v2.0.len(), 462, "N4: fara -csw 486 -> 462");
        println!(
            "kt c386h CALCUL: #513 lot {bsz}: {} LayerNorm pe ln_back_res_cs, bucata {chunk}; {nx} -> {} QMD (fara cap, peste -csw)",
            la.pairs.len(),
            v.0.len()
        );
    }
}

/// T388 (C-157 point 2 after os-579, `docs/C-157_OS579.md` §3), CALCUL on #513 lot 2 / 6, the chain the OS runs: the
/// f16 head (v10 + head + `xent_h16` + `xent_o16`), then `-wqa`, `-cst` (and `-csw` / `-lns`). (a) The order of the
/// `-cst` note (`with_cst` right after `from_mixed`, then `with_v10`) is refused with the message os-579's `-cst` row
/// stopped on. (b) `mark_cst` + `apply_cst_marks` around the v10 rewrites: as many names as QMDs sent, and the names sit
/// on the right QMDs — a step timed by program address puts `colsum_tab` (and `ln_back_res_cs`) exactly on their
/// QMDs; no `colsum` left. (c) Without v10 the two orders give the same profile.
#[test]
fn t388_513_cst_profile_with_head() {
    use nvidia_ga104::train_profile::StepProfile;
    for bsz in [2usize, 6] {
        let (plan, l) = list_513(bsz, true);
        let bytes = 4 * plan.n_params as u64;
        let (w, g) = ((plan.w, bytes), (plan.g, bytes));
        let base = up_mib(VA + (1 << 30) + plan.bytes());
        let p = qt::plan(&l, w, g, base).unwrap();
        let (zone, qmds, picks) =
            pack_tiered_nt_filled(&l, Some(P8), V8R, Some(ALL9), P3P).unwrap();
        for (csw_on, lns_on) in [(false, false), (true, false), (true, true), (false, true)] {
            let mut z = zone.clone();
            let f16 = up_mib(p.base + p.bytes);
            let v = qt::plan_v10_head(&l, &p, w, f16).unwrap();
            let (q1, k10) = vs::finish(&mut z, ZONE, &l, &qmds, 0, &picks, &v, V10P).unwrap();
            let first = v.copies.len();
            let h = vh::plan(&l, &v, up_mib(f16 + v.f16_bytes), true).unwrap();
            let (q2, kh) = vh::finish(&mut z, ZONE, &l, &q1, first, &picks, &h, HP).unwrap();
            let (q3, kx) = vx::finish(&mut z, ZONE, &l, &q2, &kh, first, &h, PXH).unwrap();
            let ko = vo16::finish(&mut z, ZONE, &l, &q3, first, &h, PXO).unwrap();
            let after = up_mib(up_mib(f16 + v.f16_bytes) + h.f16_bytes);
            let a = p.wq_area(after, w, g).unwrap();
            let d = p.dyx_area(up_mib(a.table + a.bytes), w, g, &a).unwrap();
            let avoid = [
                (VA + (1 << 30), plan.bytes()),
                (p.base, p.bytes),
                (f16, after - f16),
                (a.table, a.bytes),
                (d.base, d.bytes),
            ];
            let c = qt::cst_area(&l, up_mib(d.base + d.bytes), &avoid).unwrap();
            let out = qt::finish_wq_dyx(
                &mut z, ZONE, &l, &q3, first, &picks, &p, Q8P, &a, PWQ, &d, 3,
            )
            .unwrap();
            let out = qt::finish_cst(&mut z, ZONE, &l, &q3, first, out, &c, PCST).unwrap();
            let mut av = avoid.to_vec();
            av.push((c.base, c.bytes));
            let s = csw_on.then(|| {
                p.csw_area(&l, &d, &c, up_mib(c.base + c.bytes), &av)
                    .unwrap()
            });
            let out = match &s {
                Some(s) => {
                    qt::finish_csw(&mut z, ZONE, &l, &q3, first, out, &p, &d, &c, s, PCSW).unwrap()
                }
                None => out,
            };
            let la = lns_on.then(|| qt::lns_area(&l, &c).unwrap());
            let out = match &la {
                Some(la) => {
                    qt::finish_lns(&mut z, ZONE, &l, &q3, first, out, &c, la, PLNS).unwrap()
                }
                None => out,
            };
            let (qo, k8) = out;
            // (a) the note's order: refused, as on the board
            let early = StepProfile::from_mixed(&l, &picks).unwrap();
            let early = match (&s, &la) {
                (s, Some(la)) => early.with_lns(&c, s.as_ref(), la),
                (Some(s), None) => early.with_csw(&c, s),
                (None, None) => early.with_cst(&c),
            }
            .unwrap();
            let e = early.with_v10(&k10).unwrap_err();
            assert!(
                format!("{e:?}").contains("profil: v10 cu alt numar de lansari decat profilul"),
                "T388a: {e:?}"
            );
            // (b) marked, then applied after the v10 rewrites
            let mut pr = StepProfile::from_mixed(&l, &picks)
                .unwrap()
                .mark_cst(&c, s.as_ref(), la.as_ref())
                .unwrap()
                .with_v10(&k10)
                .unwrap()
                .with_v10_head(&kh)
                .unwrap()
                .with_v10_xent16(&kx)
                .unwrap()
                .with_v10_xent_o16(&ko)
                .unwrap()
                .apply_cst_marks()
                .unwrap()
                .with_q8(&k8)
                .unwrap();
            assert_eq!(
                pr.launches(),
                qo.len(),
                "T388b lot {bsz}: profilul = QMD-urile"
            );
            let ns: Vec<u64> = progs_of(&z, &qo)
                .iter()
                .map(|(pa, _)| match *pa {
                    PCST => 1_000_000,
                    PLNS => 1_000,
                    _ => 1,
                })
                .collect();
            pr.add_step(&ns).unwrap();
            let grp = |name: &str| pr.by_prog().into_iter().find(|g| g.name == name);
            let tab = grp("colsum_tab").expect("colsum_tab");
            assert_eq!(
                (tab.launches, tab.median_ns),
                (1, 1_000_000),
                "T388b: colsum_tab pe QMD-ul lui"
            );
            assert!(grp("colsum").is_none(), "T388b: niciun colsum");
            if lns_on {
                let lb = grp("ln_back_res_cs").expect("ln_back_res_cs");
                assert_eq!(
                    (lb.launches, lb.median_ns),
                    (24, 24_000),
                    "T388b: ln_back_res_cs pe QMD-urile lui"
                );
            }
            // (c) without the v10 rewrites, marks = the immediate version
            let direct = match (&s, &la) {
                (s, Some(la)) => {
                    StepProfile::from_mixed(&l, &picks)
                        .unwrap()
                        .with_lns(&c, s.as_ref(), la)
                }
                (Some(s), None) => StepProfile::from_mixed(&l, &picks).unwrap().with_csw(&c, s),
                (None, None) => StepProfile::from_mixed(&l, &picks).unwrap().with_cst(&c),
            }
            .unwrap();
            let marked = StepProfile::from_mixed(&l, &picks)
                .unwrap()
                .mark_cst(&c, s.as_ref(), la.as_ref())
                .unwrap()
                .apply_cst_marks()
                .unwrap();
            assert_eq!(marked.launches(), direct.launches());
            let flat = |mut x: StepProfile| {
                let n = x.launches();
                x.add_step(&(1..=n as u64).collect::<Vec<_>>()).unwrap();
                x.lines(usize::MAX)
            };
            assert_eq!(
                flat(marked),
                flat(direct),
                "T388c: aceleasi nume, aceeasi ordine"
            );
            println!(
                "kt c388 CALCUL: #513 lot {bsz} cap f16 + wqa + cst{}{}: {} QMD = {} nume",
                if csw_on { " + csw" } else { "" },
                if lns_on { " + lns" } else { "" },
                qo.len(),
                pr.launches()
            );
        }
        // refusals: twice marked, applied without marks, after steps
        let c = qt::cst_area(&l, up_mib(VA + (3u64 << 30) + plan.bytes()), &[]).unwrap();
        let m = StepProfile::from_mixed(&l, &picks)
            .unwrap()
            .mark_cst(&c, None, None)
            .unwrap();
        assert!(m.clone().mark_cst(&c, None, None).is_err());
        assert!(
            StepProfile::from_mixed(&l, &picks)
                .unwrap()
                .apply_cst_marks()
                .is_err()
        );
        let mut st = m.clone();
        st.add_step(&vec![1; st.launches()]).unwrap();
        assert!(st.apply_cst_marks().is_err());
    }
}

/// T391e (C-169 §70, R3 on the step), SIMULARE: the mini model, 5 steps, over `-wqa -cst -csw -lns` — the plain
/// products on the persistent `mm_s8_v9n_nt_rs_pp` (`finish_pp`, the last rewrite) = on `mm_s8_v9n_nt_rs`, bit for bit
/// (losses, step-1 gradient, weights after 5 steps, int8 copies); the same number of QMDs; `_pp` ran once per plain
/// product and step; the profile names them. Refusals leave the zone.
#[test]
fn t391e_mini_pp() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let s = STEPS as usize;
    let (a, na, ka, ca, _) = sim_run_q8_csw(true, true, false);
    let r0 = RUN_PP.load(Ordering::SeqCst);
    let (b, nb, kb, cb, areas) = sim_run_q8_csw(true, true, true);
    let r1 = RUN_PP.load(Ordering::SeqCst);
    let rs_k = Q8Kind::Product {
        prog: "mm_s8_v9n_nt_rs",
    };
    let pp_k = Q8Kind::Product {
        prog: "mm_s8_v9n_nt_rs_pp",
    };
    let plain = ka.iter().filter(|k| **k == rs_k).count();
    let moved = kb.iter().filter(|k| **k == pp_k).count();
    assert!(plain >= 8, "modelul mic: {plain} produse simple");
    eprintln!("T391e: {plain} produse simple pe mm_s8_v9n_nt_rs_pp; {na} = {nb} QMD");
    assert_eq!(
        (moved, nb),
        (plain, na),
        "R3: aceleasi QMD-uri, doar programul altul"
    );
    assert!(!kb.contains(&rs_k));
    assert_eq!(r1 - r0, plain * s);
    let lb = |r: &Run8| r.losses.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(lb(&a), lb(&b), "R3: pierderile");
    for (x, y) in a.grad1.iter().zip(&b.grad1) {
        assert_eq!(bits(x), bits(y), "R3: gradientul pasului 1");
    }
    for (x, y) in a.after.iter().zip(&b.after) {
        assert_eq!(bits(x), bits(y), "R3: greutatile dupa 5 pasi");
    }
    assert_eq!(ca, cb, "R3: copiile int8 dupa pasul 5");
    let (cst, csw) = areas.unwrap();
    let m1 = mini_step1();
    let la = qt::lns_area(&m1.list, &cst).unwrap();
    let pr = nvidia_ga104::train_profile::StepProfile::from_mixed(&m1.list, &m1.picks)
        .unwrap()
        .with_lns(&cst, Some(&csw), &la)
        .unwrap()
        .with_q8(&kb)
        .unwrap();
    assert_eq!(pr.launches(), nb);

    // refusals: missing / unaligned / equal programs, another program at rs_va, a second pass, a kind that lies
    let m = mini_step1();
    let p = q8_mini(&m);
    let mut z = m.zone.clone();
    let out = qt::finish(&mut z, ZONE, &m.list, &m.qmds, 0, &m.picks, &p, Q8P).unwrap();
    for (rs, ppv) in [
        (0, PPP),
        (Q8P.rs, 0),
        (Q8P.rs, PPP + 8),
        (Q8P.rs, Q8P.rs),
        (Q8P.rs + 0x100, PPP),
    ] {
        let mut zz = z.clone();
        assert!(qt::finish_pp(&mut zz, ZONE, out.clone(), rs, ppv).is_err());
        assert_eq!(zz, z);
    }
    let mut zz = z.clone();
    let once = qt::finish_pp(&mut zz, ZONE, out.clone(), Q8P.rs, PPP).unwrap();
    let z1 = zz.clone();
    assert!(qt::finish_pp(&mut zz, ZONE, once.clone(), Q8P.rs, PPP).is_err());
    assert_eq!(zz, z1);
    let (q1, mut k1) = once;
    let i = k1.iter().position(|k| *k == pp_k).unwrap();
    k1[i] = rs_k;
    assert!(qt::finish_pp(&mut zz, ZONE, (q1, k1), Q8P.rs, PPP).is_err());
    assert_eq!(zz, z1);
}

/// T391f (C-169 §70, R3 on #513), CALCUL on lot 2 and 6 over `-wqa -cst -csw -lns`: exactly 96 products move
/// (12 layers × qkv forward + 3 dX + 4 dW), the QMD list keeps its length (414); in each moved QMD only the program
/// address, the register count and the grid differ, in its cbuf only the words at 0x740 / 0x744; the tiles per shape.
#[test]
fn t391f_513_pp() {
    use nvidia_rm570::regs::qmd_v03_00 as q;
    let nq = nvidia_rm570::QMD_SIZE;
    let rs_k = Q8Kind::Product {
        prog: "mm_s8_v9n_nt_rs",
    };
    let pp_k = Q8Kind::Product {
        prog: "mm_s8_v9n_nt_rs_pp",
    };
    let pp_prog = nvidia_ga104::mm_s8_v9::V9N_NT_RS_PP;
    let tx = nvidia_ga104::mm_s8_v9::TILES_X_AT;
    for bsz in [2usize, 6] {
        let (plan, l) = list_513(bsz, true);
        let bytes = 4 * plan.n_params as u64;
        let (w, g) = ((plan.w, bytes), (plan.g, bytes));
        let base = up_mib(VA + (1 << 30) + plan.bytes());
        let p = qt::plan(&l, w, g, base).unwrap();
        let a = p.wq_area(up_mib(p.base + p.bytes), w, g).unwrap();
        let d = p.dyx_area(up_mib(a.table + a.bytes), w, g, &a).unwrap();
        let avoid = [
            (VA + (1 << 30), plan.bytes()),
            (p.base, p.bytes),
            (a.table, a.bytes),
            (d.base, d.bytes),
        ];
        let c = qt::cst_area(&l, up_mib(d.base + d.bytes), &avoid).unwrap();
        let mut av = avoid.to_vec();
        av.push((c.base, c.bytes));
        let s = p
            .csw_area(&l, &d, &c, up_mib(c.base + c.bytes), &av)
            .unwrap();
        let la = qt::lns_area(&l, &c).unwrap();
        let (zone, qmds, picks) =
            pack_tiered_nt_filled(&l, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
        let mut z = zone.clone();
        let wqa =
            qt::finish_wq_dyx(&mut z, ZONE, &l, &qmds, 0, &picks, &p, Q8P, &a, PWQ, &d, 3).unwrap();
        let y = qt::finish_cst(&mut z, ZONE, &l, &qmds, 0, wqa, &c, PCST).unwrap();
        let x = qt::finish_csw(&mut z, ZONE, &l, &qmds, 0, y, &p, &d, &c, &s, PCSW).unwrap();
        let v = qt::finish_lns(&mut z, ZONE, &l, &qmds, 0, x, &c, &la, PLNS).unwrap();
        let before = z.clone();
        let pp = qt::finish_pp(&mut z, ZONE, v.clone(), Q8P.rs, PPP).unwrap();
        assert_eq!(pp.0, v.0, "R3: aceeasi lista de QMD-uri");
        assert_eq!(pp.0.len(), 414);
        assert_eq!(v.1.iter().filter(|k| **k == rs_k).count(), 96, "lot {bsz}");
        assert_eq!(pp.1.iter().filter(|k| **k == pp_k).count(), 96);
        assert!(!pp.1.contains(&rs_k));
        let words = |b: &[u8]| -> [u32; nvidia_rm570::QMD_SIZE / 4] {
            core::array::from_fn(|i| u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap()))
        };
        let mut shapes: Vec<(u32, u32, u32, usize)> = Vec::new();
        for (qva, (k0, k1)) in v.0.iter().zip(v.1.iter().zip(&pp.1)) {
            let off = (*qva - ZONE) as usize;
            if *k0 != rs_k {
                assert_eq!(z[off..off + nq], before[off..off + nq]);
                assert_eq!(k0, k1);
                continue;
            }
            let (a0, a1) = (words(&before[off..off + nq]), words(&z[off..off + nq]));
            let (mut m0, mut m1) = (a0, a1);
            for f in [
                q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER,
                q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_UPPER,
                q::NVC6C0_QMDV03_00_REGISTER_COUNT_V,
                q::NVC6C0_QMDV03_00_CTA_RASTER_WIDTH,
                q::NVC6C0_QMDV03_00_CTA_RASTER_HEIGHT,
                q::NVC6C0_QMDV03_00_CTA_RASTER_DEPTH,
            ] {
                f.set(&mut m0, 0).unwrap();
                f.set(&mut m1, 0).unwrap();
            }
            assert_eq!(m0, m1, "R3: alt camp schimbat in QMD");
            assert_eq!(
                u64::from(q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER.get(&a1))
                    | (u64::from(q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_UPPER.get(&a1)) << 32),
                PPP
            );
            assert_eq!(
                q::NVC6C0_QMDV03_00_REGISTER_COUNT_V.get(&a1),
                pp_prog.registers
            );
            let cva = u64::from(q::NVC6C0_QMDV03_00_CONSTANT_BUFFER_ADDR_LOWER(0).get(&a1))
                | (u64::from(q::NVC6C0_QMDV03_00_CONSTANT_BUFFER_ADDR_UPPER(0).get(&a1)) << 32);
            let co = (cva - ZONE) as usize;
            assert_eq!(z[co..co + tx], before[co..co + tx]);
            assert_eq!(z[co + tx + 8..co + 0x800], before[co + tx + 8..co + 0x800]);
            assert!(before[co + tx..co + tx + 8].iter().all(|b| *b == 0));
            let rd = |at: usize| u32::from_le_bytes(z[co + at..co + at + 4].try_into().unwrap());
            let (m, n, kk) = (rd(0x720), rd(0x724), rd(0x728));
            let tiles = (m / 128) * (n / 64);
            assert_eq!((rd(tx), rd(tx + 4)), (n / 64, tiles));
            let grid = [
                q::NVC6C0_QMDV03_00_CTA_RASTER_WIDTH.get(&a1),
                q::NVC6C0_QMDV03_00_CTA_RASTER_HEIGHT.get(&a1),
                q::NVC6C0_QMDV03_00_CTA_RASTER_DEPTH.get(&a1),
            ];
            assert_eq!(grid, [tiles.min(144), 1, 1]);
            match shapes.iter_mut().find(|s| (s.0, s.1, s.2) == (m, n, kk)) {
                Some(s) => s.3 += 1,
                None => shapes.push((m, n, kk, 1)),
            }
        }
        shapes.sort();
        assert_eq!(shapes.iter().map(|s| s.3).sum::<usize>(), 96);
        let txt: Vec<String> = shapes
            .iter()
            .map(|(m, n, k, c)| {
                let t = (m / 128) * (n / 64);
                format!(
                    "{c} x {m}x{n}x{k}: {t} placi ({:.2} valuri)",
                    t as f64 / 144.0
                )
            })
            .collect();
        println!(
            "kt c391f CALCUL: #513 lot {bsz}: 96 produse pe mm_s8_v9n_nt_rs_pp, {} QMD; {}",
            pp.0.len(),
            txt.join("; ")
        );
    }
}

/// T394a (C-169 §72 (U), W3 on the step), SIMULARE: the mini model, 5 steps — over `-wqa -cst` (the weights' and the 8
/// pairs' `q8_wscale` all move) and over `-wqa -cst -csw -lns -pp` (only the weights' one; the pairs run
/// `q8_wscale_h`) — with `finish_wsu` = without, bit for bit (losses, step-1 gradient, weights after 5 steps, int8
/// copies); the same number of QMDs; `q8_wscale_u` ran once per moved launch and step; the profile follows through
/// the kinds. In the model U's stand-in is `q8_wscale`'s (same arithmetic): this checks the plumbing (QMDs, cbufs,
/// addresses), the 8 loads in flight are a board matter. Refusals leave the zone.
#[test]
fn t394a_mini_wsu() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let s = STEPS as usize;
    let ws_k = |n: &'static str| move |k: &Q8Kind| matches!(k, Q8Kind::Weight { prog } | Q8Kind::Round { prog } if *prog == n);
    for (csw, lns, pp, moved) in [(false, false, false, 9usize), (true, true, true, 1)] {
        let (a, na, ka, ca, _) = sim_run_q8_x(csw, lns, pp, WsLast::No);
        let r0 = RUN_WSU.load(Ordering::SeqCst);
        let (b, nb, kb, cb, areas) = sim_run_q8_x(csw, lns, pp, WsLast::U);
        let r1 = RUN_WSU.load(Ordering::SeqCst);
        assert_eq!(ka.iter().filter(|k| ws_k("q8_wscale")(k)).count(), moved);
        assert_eq!(kb.iter().filter(|k| ws_k("q8_wscale_u")(k)).count(), moved);
        assert!(!kb.iter().any(ws_k("q8_wscale")));
        assert_eq!(na, nb, "W3: aceleasi QMD-uri");
        assert_eq!(r1 - r0, moved * s);
        let lb = |r: &Run8| r.losses.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(lb(&a), lb(&b), "W3: pierderile");
        for (x, y) in a.grad1.iter().zip(&b.grad1) {
            assert_eq!(bits(x), bits(y), "W3: gradientul pasului 1");
        }
        for (x, y) in a.after.iter().zip(&b.after) {
            assert_eq!(bits(x), bits(y), "W3: greutatile dupa 5 pasi");
        }
        assert_eq!(ca, cb, "W3: copiile int8 dupa pasul 5");
        if let Some((cst, csw)) = areas {
            let m1 = mini_step1();
            let la = qt::lns_area(&m1.list, &cst).unwrap();
            let pr = nvidia_ga104::train_profile::StepProfile::from_mixed(&m1.list, &m1.picks)
                .unwrap()
                .with_lns(&cst, Some(&csw), &la)
                .unwrap()
                .with_q8(&kb)
                .unwrap();
            assert_eq!(pr.launches(), nb);
        }
    }

    // refusal: a list without -wqa has no q8_wscale (the other refusals: T394b)
    let m = mini_step1();
    let p = q8_mini(&m);
    let (zone, qmds, picks) = (m.zone.clone(), m.qmds.clone(), m.picks.clone());
    let out = qt::finish(&mut zone.clone(), ZONE, &m.list, &qmds, 0, &picks, &p, Q8P).unwrap();
    let mut zz = zone.clone();
    assert!(
        qt::finish_wsu(&mut zz, ZONE, out.clone(), [PWQ.wscale, PWSU]).is_err(),
        "fara -wqa nu exista q8_wscale"
    );
    assert_eq!(zz, zone);
}

/// T394b (C-169 §72 (U), W3 on #513), CALCUL on lot 2 and 6: over `-wqa` the 49 `q8_wscale` (1 weights + 48 pairs) move,
/// over `-wqa -cst -csw -lns` only the weights' one; the QMD list keeps its order and length; in each moved QMD only
/// the program address and the register count differ, the cbuf not at all; every other QMD is untouched. Refusals
/// (wrong `q8_wscale` address, missing / unaligned programs, a second pass) leave the zone.
#[test]
fn t394b_513_wsu() {
    use nvidia_rm570::regs::qmd_v03_00 as q;
    let nq = nvidia_rm570::QMD_SIZE;
    let cbb = nvidia_ga104::q8_step::CBUF_BYTES;
    let u = nvidia_ga104::q8_step::WSCALE_U;
    let is = |n: &'static str| move |k: &Q8Kind| matches!(k, Q8Kind::Weight { prog } | Q8Kind::Round { prog } if *prog == n);
    for bsz in [2usize, 6] {
        let (plan, l) = list_513(bsz, true);
        let bytes = 4 * plan.n_params as u64;
        let (w, g) = ((plan.w, bytes), (plan.g, bytes));
        let base = up_mib(VA + (1 << 30) + plan.bytes());
        let p = qt::plan(&l, w, g, base).unwrap();
        let a = p.wq_area(up_mib(p.base + p.bytes), w, g).unwrap();
        let d = p.dyx_area(up_mib(a.table + a.bytes), w, g, &a).unwrap();
        let avoid = [
            (VA + (1 << 30), plan.bytes()),
            (p.base, p.bytes),
            (a.table, a.bytes),
            (d.base, d.bytes),
        ];
        let c = qt::cst_area(&l, up_mib(d.base + d.bytes), &avoid).unwrap();
        let mut av = avoid.to_vec();
        av.push((c.base, c.bytes));
        let s = p
            .csw_area(&l, &d, &c, up_mib(c.base + c.bytes), &av)
            .unwrap();
        let la = qt::lns_area(&l, &c).unwrap();
        let (zone, qmds, picks) =
            pack_tiered_nt_filled(&l, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
        for full in [false, true] {
            let mut z = zone.clone();
            let mut v =
                qt::finish_wq_dyx(&mut z, ZONE, &l, &qmds, 0, &picks, &p, Q8P, &a, PWQ, &d, 3)
                    .unwrap();
            if full {
                let y = qt::finish_cst(&mut z, ZONE, &l, &qmds, 0, v, &c, PCST).unwrap();
                let x =
                    qt::finish_csw(&mut z, ZONE, &l, &qmds, 0, y, &p, &d, &c, &s, PCSW).unwrap();
                v = qt::finish_lns(&mut z, ZONE, &l, &qmds, 0, x, &c, &la, PLNS).unwrap();
            }
            let before = z.clone();
            for bad in [
                [PWQ.wscale + 0x100, PWSU],
                [0, PWSU],
                [PWQ.wscale, 0],
                [PWQ.wscale, PWSU + 8],
            ] {
                let mut zz = before.clone();
                assert!(qt::finish_wsu(&mut zz, ZONE, v.clone(), bad).is_err());
                assert_eq!(zz, before);
            }
            let r = qt::finish_wsu(&mut z, ZONE, v.clone(), [PWQ.wscale, PWSU]).unwrap();
            let moved = if full { 1 } else { 49 };
            assert_eq!(r.0, v.0, "W3: aceeasi lista de QMD-uri");
            assert_eq!(
                v.1.iter().filter(|k| is("q8_wscale")(k)).count(),
                moved,
                "lot {bsz}"
            );
            assert_eq!(r.1.iter().filter(|k| is("q8_wscale_u")(k)).count(), moved);
            if !full {
                eprintln!(
                    "T394b lot {bsz}: {} QMD in lista -wqa (n_in = 0 aici)",
                    r.0.len()
                );
            }
            let words = |b: &[u8]| -> [u32; nvidia_rm570::QMD_SIZE / 4] {
                core::array::from_fn(|i| {
                    u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap())
                })
            };
            for (qva, (k0, k1)) in v.0.iter().zip(v.1.iter().zip(&r.1)) {
                let off = (*qva - ZONE) as usize;
                if !is("q8_wscale")(k0) {
                    assert_eq!(z[off..off + nq], before[off..off + nq]);
                    assert_eq!(k0, k1);
                    continue;
                }
                assert_eq!(
                    z[off - cbb..off],
                    before[off - cbb..off],
                    "W3: cbuf-ul neatins"
                );
                let (a0, a1) = (words(&before[off..off + nq]), words(&z[off..off + nq]));
                let (mut m0, mut m1) = (a0, a1);
                for f in [
                    q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER,
                    q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_UPPER,
                    q::NVC6C0_QMDV03_00_REGISTER_COUNT_V,
                ] {
                    f.set(&mut m0, 0).unwrap();
                    f.set(&mut m1, 0).unwrap();
                }
                assert_eq!(m0, m1, "W3: alt camp schimbat in QMD");
                assert_eq!(
                    u64::from(q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER.get(&a1))
                        | (u64::from(q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_UPPER.get(&a1)) << 32),
                    PWSU
                );
                assert_eq!(q::NVC6C0_QMDV03_00_REGISTER_COUNT_V.get(&a1), u.registers);
            }
            // a second pass finds no q8_wscale left
            let z1 = z.clone();
            assert!(qt::finish_wsu(&mut z, ZONE, r, [PWQ.wscale, PWSU]).is_err());
            assert_eq!(z, z1);
        }
    }
}

/// T395a (C-169 §72 (F), W3 on the step), SIMULARE: the mini model, 5 steps — over `-wqa -cst` (the weights' and the 8
/// pairs' `q8_wmax` + `q8_wscale` all fold) and over `-wqa -cst -csw -lns -pp` (only the weights'; the pairs run
/// `q8_wmax_cs` + `q8_wscale_h`) — with `finish_wsf` = without, bit for bit (losses, step-1 gradient, weights after 5
/// steps, int8 copies); one QMD fewer per folded pair; `q8_wmax_sc` ran once per folded pair and step; the counter
/// area, written once before step 1, is back to exactly what was written after step 5 (every launch left it 0); the
/// profile follows through the kinds. Refusals leave the zone.
#[test]
fn t395a_mini_wsf() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let s = STEPS as usize;
    let k_is = |n: &'static str| move |k: &Q8Kind| matches!(k, Q8Kind::Weight { prog } | Q8Kind::Round { prog } if *prog == n);
    for (csw, lns, pp, moved) in [(false, false, false, 9usize), (true, true, true, 1)] {
        let (a, na, ka, ca, _) = sim_run_q8_x(csw, lns, pp, WsLast::No);
        let r0 = RUN_WSF.load(Ordering::SeqCst);
        let (b, nb, kb, cb, areas) = sim_run_q8_x(csw, lns, pp, WsLast::F);
        let r1 = RUN_WSF.load(Ordering::SeqCst);
        assert_eq!(ka.iter().filter(|k| k_is("q8_wmax")(k)).count(), moved);
        assert_eq!(ka.iter().filter(|k| k_is("q8_wscale")(k)).count(), moved);
        assert_eq!(kb.iter().filter(|k| k_is("q8_wmax_sc")(k)).count(), moved);
        assert!(!kb.iter().any(k_is("q8_wmax")) && !kb.iter().any(k_is("q8_wscale")));
        assert_eq!(na, nb + moved, "W3: un QMD mai putin pe pereche");
        assert_eq!(r1 - r0, moved * s);
        let lb = |r: &Run8| r.losses.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(lb(&a), lb(&b), "W3: pierderile");
        for (x, y) in a.grad1.iter().zip(&b.grad1) {
            assert_eq!(bits(x), bits(y), "W3: gradientul pasului 1");
        }
        for (x, y) in a.after.iter().zip(&b.after) {
            assert_eq!(bits(x), bits(y), "W3: greutatile dupa 5 pasi");
        }
        assert_eq!(ca, cb, "W3: copiile int8 dupa pasul 5");
        if let Some((cst, csw)) = areas {
            let m1 = mini_step1();
            let la = qt::lns_area(&m1.list, &cst).unwrap();
            let pr = nvidia_ga104::train_profile::StepProfile::from_mixed(&m1.list, &m1.picks)
                .unwrap()
                .with_lns(&cst, Some(&csw), &la)
                .unwrap()
                .with_q8(&kb)
                .unwrap();
            assert_eq!(pr.launches(), nb);
        }
    }

    // refusal: a list without -wqa has no q8_wmax + q8_wscale pair (the other refusals: T395b)
    let m = mini_step1();
    let p = q8_mini(&m);
    let (zone, qmds, picks) = (m.zone.clone(), m.qmds.clone(), m.picks.clone());
    let out = qt::finish(&mut zone.clone(), ZONE, &m.list, &qmds, 0, &picks, &p, Q8P).unwrap();
    let f = qt::WsfArea {
        base: 0x7f00_0000,
        bytes: 256,
        tables: Vec::new(),
        counter_bytes: vec![0; 256],
    };
    let mut zz = zone.clone();
    assert!(
        qt::finish_wsf(&mut zz, ZONE, out, &f, [PWQ.wmax, PWQ.wscale, PWSF]).is_err(),
        "fara -wqa nu exista q8_wmax + q8_wscale"
    );
    assert_eq!(zz, zone);
}

/// T395b (C-169 §72 (F), W3 on #513), CALCUL on lot 2 and 6: over `-wqa` the 49 `q8_wmax` (1 weights + 48 pairs) move
/// onto `q8_wmax_sc` and their 49 `q8_wscale` leave the list (583 → 534 QMDs, the rest in the same order); over
/// `-wqa -cst -csw -lns` only the weights' pair. In each moved QMD only the program address and the register count
/// differ; its cbuf = the old one + the counter address at 0x718; every other QMD and cbuf is untouched. The counter
/// area: shared regions per pair shape, ≤ 8 KiB per region, header = `encode_sc_counters`. Refusals (wrong addresses,
/// missing / unaligned programs, a table without counters, after `finish_wsu`, a second pass) leave the zone.
#[test]
fn t395b_513_wsf() {
    use nvidia_rm570::regs::qmd_v03_00 as q;
    let nq = nvidia_rm570::QMD_SIZE;
    let cbb = nvidia_ga104::q8_step::CBUF_BYTES;
    let sc = nvidia_ga104::q8_step::WMAX_SC;
    let is = |n: &'static str| move |k: &Q8Kind| matches!(k, Q8Kind::Weight { prog } | Q8Kind::Round { prog } if *prog == n);
    for bsz in [2usize, 6] {
        let (plan, l) = list_513(bsz, true);
        let bytes = 4 * plan.n_params as u64;
        let (w, g) = ((plan.w, bytes), (plan.g, bytes));
        let base = up_mib(VA + (1 << 30) + plan.bytes());
        let p = qt::plan(&l, w, g, base).unwrap();
        let a = p.wq_area(up_mib(p.base + p.bytes), w, g).unwrap();
        let d = p.dyx_area(up_mib(a.table + a.bytes), w, g, &a).unwrap();
        let avoid = [
            (VA + (1 << 30), plan.bytes()),
            (p.base, p.bytes),
            (a.table, a.bytes),
            (d.base, d.bytes),
        ];
        let c = qt::cst_area(&l, up_mib(d.base + d.bytes), &avoid).unwrap();
        let mut av = avoid.to_vec();
        av.push((c.base, c.bytes));
        let s = p
            .csw_area(&l, &d, &c, up_mib(c.base + c.bytes), &av)
            .unwrap();
        av.push((s.base, s.bytes));
        let la = qt::lns_area(&l, &c).unwrap();
        let fbase = up_mib(s.base + s.bytes);
        let f = p.wsf_area(fbase, w, g, &a, Some(&d), &av).unwrap();
        // the area: 49 tables, each with counters whose header is its own; refused over another area / unaligned
        assert_eq!(f.tables.len(), 49);
        assert_eq!(f.bytes as usize, f.counter_bytes.len());
        assert!(p.wsf_area(fbase + 4, w, g, &a, Some(&d), &av).is_err());
        assert!(p.wsf_area(s.base, w, g, &a, Some(&d), &av).is_err());
        let wt = p.wq_table();
        let hdr = wt.encode_sc_counters().unwrap();
        let o = (f.tables[0].2 - f.base) as usize;
        assert_eq!(f.tables[0].0, a.table);
        assert_eq!(&f.counter_bytes[o..o + hdr.len()], &hdr[..]);
        let mut regions: Vec<u64> = f.tables.iter().map(|t| t.2).collect();
        regions.sort_unstable();
        regions.dedup();
        for t in &f.tables[1..] {
            let o = (t.2 - f.base) as usize;
            assert_eq!(t.1, 2);
            let h0 = u32::from_le_bytes(f.counter_bytes[o..o + 4].try_into().unwrap());
            let h1 = u32::from_le_bytes(f.counter_bytes[o + 4..o + 8].try_into().unwrap());
            assert_eq!(h0, 0);
            assert!(h1 > 0 && 4 * (2 + h1 as usize) <= 8192);
        }
        println!(
            "kt c395b CALCUL: #513 lot {bsz}: zona contoarelor {} B, {} regiuni (greutati {} B)",
            f.bytes,
            regions.len(),
            hdr.len()
        );
        let (zone, qmds, picks) =
            pack_tiered_nt_filled(&l, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
        for full in [false, true] {
            let mut z = zone.clone();
            let mut v =
                qt::finish_wq_dyx(&mut z, ZONE, &l, &qmds, 0, &picks, &p, Q8P, &a, PWQ, &d, 3)
                    .unwrap();
            if full {
                let y = qt::finish_cst(&mut z, ZONE, &l, &qmds, 0, v, &c, PCST).unwrap();
                let x =
                    qt::finish_csw(&mut z, ZONE, &l, &qmds, 0, y, &p, &d, &c, &s, PCSW).unwrap();
                v = qt::finish_lns(&mut z, ZONE, &l, &qmds, 0, x, &c, &la, PLNS).unwrap();
            }
            let before = z.clone();
            let mut f_no_w = f.clone();
            f_no_w.tables.remove(0);
            for (bad, area) in [
                ([PWQ.wmax + 0x100, PWQ.wscale, PWSF], &f),
                ([PWQ.wmax, PWQ.wscale + 0x100, PWSF], &f),
                ([0, PWQ.wscale, PWSF], &f),
                ([PWQ.wmax, PWQ.wscale, 0], &f),
                ([PWQ.wmax, PWQ.wscale, PWSF + 8], &f),
                ([PWQ.wmax, PWQ.wscale, PWSF], &f_no_w),
            ] {
                let mut zz = before.clone();
                assert!(qt::finish_wsf(&mut zz, ZONE, v.clone(), area, bad).is_err());
                assert_eq!(zz, before);
            }
            {
                // after finish_wsu there is no q8_wscale behind q8_wmax: refused (the two are exclusive)
                let mut zz = before.clone();
                let u = qt::finish_wsu(&mut zz, ZONE, v.clone(), [PWQ.wscale, PWSU]).unwrap();
                let z1 = zz.clone();
                assert!(
                    qt::finish_wsf(&mut zz, ZONE, u, &f, [PWQ.wmax, PWQ.wscale, PWSF]).is_err()
                );
                assert_eq!(zz, z1);
            }
            let r =
                qt::finish_wsf(&mut z, ZONE, v.clone(), &f, [PWQ.wmax, PWQ.wscale, PWSF]).unwrap();
            let moved = if full { 1 } else { 49 };
            assert_eq!(
                v.1.iter().filter(|k| is("q8_wmax")(k)).count(),
                moved,
                "lot {bsz}"
            );
            assert_eq!(r.1.iter().filter(|k| is("q8_wmax_sc")(k)).count(), moved);
            assert_eq!(r.0.len(), v.0.len() - moved, "W3: -{moved} QMD");
            // the same list minus the q8_wscale right after each moved q8_wmax, in the same order
            let kept: Vec<u64> = v
                .0
                .iter()
                .zip(&v.1)
                .enumerate()
                .filter(|(i, (_, k))| !(is("q8_wscale")(k) && *i > 0 && is("q8_wmax")(&v.1[i - 1])))
                .map(|(_, (q, _))| *q)
                .collect();
            assert_eq!(r.0, kept);
            if !full {
                println!(
                    "kt c395b CALCUL: #513 lot {bsz}: {} -> {} QMD cu -wsf (n_in = 0 aici)",
                    v.0.len(),
                    r.0.len()
                );
            }
            let words = |b: &[u8]| -> [u32; nvidia_rm570::QMD_SIZE / 4] {
                core::array::from_fn(|i| {
                    u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap())
                })
            };
            let moved_q: Vec<u64> =
                r.0.iter()
                    .zip(&r.1)
                    .filter(|(_, k)| is("q8_wmax_sc")(k))
                    .map(|(q, _)| *q)
                    .collect();
            for qva in &v.0 {
                let off = (*qva - ZONE) as usize;
                if !moved_q.contains(qva) {
                    let lo = off.saturating_sub(cbb);
                    assert_eq!(z[lo..off + nq], before[lo..off + nq]);
                    continue;
                }
                let (c0, c1) = (&before[off - cbb..off], &z[off - cbb..off]);
                assert_eq!(c0[..0x718], c1[..0x718], "W3: cbuf-ul vechi pastrat");
                let tab = u64::from_le_bytes(c0[0x700..0x708].try_into().unwrap());
                let cnt = u64::from_le_bytes(c1[0x718..0x720].try_into().unwrap());
                assert_eq!(Some(cnt), f.tables.iter().find(|t| t.0 == tab).map(|t| t.2));
                assert!(c1[0x720..].iter().zip(&c0[0x720..]).all(|(x, y)| x == y));
                let (a0, a1) = (words(&before[off..off + nq]), words(&z[off..off + nq]));
                let (mut m0, mut m1) = (a0, a1);
                for fl in [
                    q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER,
                    q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_UPPER,
                    q::NVC6C0_QMDV03_00_REGISTER_COUNT_V,
                ] {
                    fl.set(&mut m0, 0).unwrap();
                    fl.set(&mut m1, 0).unwrap();
                }
                assert_eq!(m0, m1, "W3: alt camp schimbat in QMD");
                assert_eq!(
                    u64::from(q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER.get(&a1))
                        | (u64::from(q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_UPPER.get(&a1)) << 32),
                    PWSF
                );
                assert_eq!(q::NVC6C0_QMDV03_00_REGISTER_COUNT_V.get(&a1), sc.registers);
            }
            // a second pass finds no q8_wmax left
            let z1 = z.clone();
            assert!(qt::finish_wsf(&mut z, ZONE, r, &f, [PWQ.wmax, PWQ.wscale, PWSF]).is_err());
            assert_eq!(z, z1);
        }
    }
}

// ---- T397 (C-169 §75, `docs/C-169_PAS_8BITI_PLAN.md` §76): the row programs on one warp per row, in the step ----------

fn is_rw(k: &Q8Kind) -> bool {
    *k == Q8Kind::LnQ8W || *k == (Q8Kind::Round { prog: "q8_rows_w" })
}

fn is_rw_old(k: &Q8Kind) -> bool {
    *k == Q8Kind::LnQ8 || *k == (Q8Kind::Round { prog: "q8_rows" })
}

/// T397c (V3, SIMULARE): the mini model, 5 steps — over `-wqa -cst` and over `-wqa -cst -csw -lns -pp` — with
/// `finish_rows_w` = without, bit for bit (losses, step-1 gradient, weights after 5 steps, int8 copies); every
/// `ln_fwd_q8` and every `q8_rows` rounding moved (n_emb = 128: c % 128 == 0, cols ≤ 3 072), the same number of QMDs;
/// `ln_fwd_q8_w` / `q8_rows_w` ran once per moved launch and step; the profile names them.
#[test]
fn t397c_mini_rows_w() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let s = STEPS as usize;
    for (csw, lns, pp) in [(false, false, false), (true, true, true)] {
        let (a, na, ka, ca, _) = sim_run_q8_x(csw, lns, pp, WsLast::No);
        let r0 = [
            RUN_RW[0].load(Ordering::SeqCst),
            RUN_RW[1].load(Ordering::SeqCst),
        ];
        let (b, nb, kb, cb, areas) = sim_run_q8_x(csw, lns, pp, WsLast::Rw);
        let r1 = [
            RUN_RW[0].load(Ordering::SeqCst),
            RUN_RW[1].load(Ordering::SeqCst),
        ];
        let ln = ka.iter().filter(|k| **k == Q8Kind::LnQ8).count();
        let rows = ka.iter().filter(|k| is_rw_old(k)).count() - ln;
        assert!(ln > 0 && rows > 0);
        assert_eq!(kb.iter().filter(|k| **k == Q8Kind::LnQ8W).count(), ln);
        assert_eq!(kb.iter().filter(|k| is_rw(k)).count(), ln + rows);
        assert!(!kb.iter().any(is_rw_old));
        assert_eq!(na, nb, "V3: acelasi numar de QMD");
        assert_eq!([r1[0] - r0[0], r1[1] - r0[1]], [ln * s, rows * s]);
        let lb = |r: &Run8| r.losses.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(lb(&a), lb(&b), "V3: pierderile");
        for (x, y) in a.grad1.iter().zip(&b.grad1) {
            assert_eq!(bits(x), bits(y), "V3: gradientul pasului 1");
        }
        for (x, y) in a.after.iter().zip(&b.after) {
            assert_eq!(bits(x), bits(y), "V3: greutatile dupa 5 pasi");
        }
        assert_eq!(ca, cb, "V3: copiile int8 dupa pasul 5");
        if let Some((cst, csw)) = areas {
            let m1 = mini_step1();
            let la = qt::lns_area(&m1.list, &cst).unwrap();
            let pr = nvidia_ga104::train_profile::StepProfile::from_mixed(&m1.list, &m1.picks)
                .unwrap()
                .with_lns(&cst, Some(&csw), &la)
                .unwrap()
                .with_q8(&kb)
                .unwrap();
            assert_eq!(pr.launches(), nb);
        }
        println!(
            "kt c397c SIMULARE: modelul mic -wqa{}: {ln} ln_fwd_q8 + {rows} q8_rows mutate pe pas, {nb} QMD, 5 pasi bit cu bit",
            if csw { " -cst -csw -lns -pp" } else { " -cst" }
        );
    }
    // refusal: before finish there is nothing to move
    let m = mini_step1();
    let mut zz = m.zone.clone();
    let none = (m.qmds.clone(), vec![Q8Kind::Same; m.qmds.len()]);
    assert!(
        qt::finish_rows_w(&mut zz, ZONE, none, [Q8P.ln_fwd_q8, PLNW, Q8P.rows, PROWSW]).is_err()
    );
    assert_eq!(zz, m.zone);
}

/// T397d (V3, CALCUL on #513, lot 2 and 6): over `-wqa` and over `-wqa -cst -csw -lns -pp`, the 24 `ln_fwd_q8` and the
/// 24 `q8_rows` roundings (A of out [t, 768] and of proj [t, 3 072]) move; the list (591 at lot 6 in the OS, here
/// without its copies) and its order unchanged; in a moved QMD only the program address, the register count, the
/// block and the shared-memory fields differ (grid and cbuf address the same); every other byte of the zone
/// untouched. Refusals (missing / unaligned / swapped programs, a second pass) leave the zone.
#[test]
fn t397d_513_rows_w() {
    use nvidia_rm570::regs::qmd_v03_00 as q;
    let nq = nvidia_rm570::QMD_SIZE;
    let progs = [Q8P.ln_fwd_q8, PLNW, Q8P.rows, PROWSW];
    for bsz in [2usize, 6] {
        let (plan, l) = list_513(bsz, true);
        let bytes = 4 * plan.n_params as u64;
        let (w, g) = ((plan.w, bytes), (plan.g, bytes));
        let base = up_mib(VA + (1 << 30) + plan.bytes());
        let p = qt::plan(&l, w, g, base).unwrap();
        let a = p.wq_area(up_mib(p.base + p.bytes), w, g).unwrap();
        let d = p.dyx_area(up_mib(a.table + a.bytes), w, g, &a).unwrap();
        let avoid = [
            (VA + (1 << 30), plan.bytes()),
            (p.base, p.bytes),
            (a.table, a.bytes),
            (d.base, d.bytes),
        ];
        let c = qt::cst_area(&l, up_mib(d.base + d.bytes), &avoid).unwrap();
        let mut av = avoid.to_vec();
        av.push((c.base, c.bytes));
        let s = p
            .csw_area(&l, &d, &c, up_mib(c.base + c.bytes), &av)
            .unwrap();
        let la = qt::lns_area(&l, &c).unwrap();
        let (zone, qmds, picks) =
            pack_tiered_nt_filled(&l, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
        for full in [false, true] {
            let mut z = zone.clone();
            let mut v =
                qt::finish_wq_dyx(&mut z, ZONE, &l, &qmds, 0, &picks, &p, Q8P, &a, PWQ, &d, 3)
                    .unwrap();
            if full {
                let y = qt::finish_cst(&mut z, ZONE, &l, &qmds, 0, v, &c, PCST).unwrap();
                let x =
                    qt::finish_csw(&mut z, ZONE, &l, &qmds, 0, y, &p, &d, &c, &s, PCSW).unwrap();
                let x = qt::finish_lns(&mut z, ZONE, &l, &qmds, 0, x, &c, &la, PLNS).unwrap();
                v = qt::finish_pp(&mut z, ZONE, x, Q8P.rs, PPP).unwrap();
            }
            let before = z.clone();
            for bad in [
                [0, PLNW, Q8P.rows, PROWSW],
                [Q8P.ln_fwd_q8, PLNW + 8, Q8P.rows, PROWSW],
                [Q8P.ln_fwd_q8 + 0x100, PLNW, Q8P.rows, PROWSW],
                [Q8P.ln_fwd_q8, PLNW, Q8P.rows + 0x100, PROWSW],
                [Q8P.rows, PLNW, Q8P.ln_fwd_q8, PROWSW],
            ] {
                let mut zz = before.clone();
                assert!(qt::finish_rows_w(&mut zz, ZONE, v.clone(), bad).is_err());
                assert_eq!(zz, before);
            }
            let r = qt::finish_rows_w(&mut z, ZONE, v.clone(), progs).unwrap();
            {
                // a second pass finds nothing left to move
                let mut zz = z.clone();
                assert!(qt::finish_rows_w(&mut zz, ZONE, r.clone(), progs).is_err());
                assert_eq!(zz, z);
            }
            let ln = v.1.iter().filter(|k| **k == Q8Kind::LnQ8).count();
            let rows = v.1.iter().filter(|k| is_rw_old(k)).count() - ln;
            assert_eq!((ln, rows), (24, 24), "lot {bsz}");
            assert_eq!(r.0, v.0, "V3: aceeasi lista, aceeasi ordine");
            assert_eq!(r.1.iter().filter(|k| is_rw(k)).count(), 48);
            let mut touched = vec![false; z.len()];
            for (i, (qva, k)) in v.0.iter().zip(&v.1).enumerate() {
                let off = (qva - ZONE) as usize;
                if !is_rw_old(k) {
                    assert_eq!(r.1[i], *k);
                    continue;
                }
                touched[off..off + nq].iter_mut().for_each(|t| *t = true);
                let wo: Vec<u32> = before[off..off + nq]
                    .chunks(4)
                    .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                    .collect();
                let wn: Vec<u32> = z[off..off + nq]
                    .chunks(4)
                    .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                    .collect();
                let (wo, wn): ([u32; 64], [u32; 64]) =
                    (wo.try_into().unwrap(), wn.try_into().unwrap());
                let prog = |w: &[u32; 64]| {
                    u64::from(q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER.get(w))
                        | (u64::from(q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_UPPER.get(w)) << 32)
                };
                let (po, pn) = if *k == Q8Kind::LnQ8 {
                    (Q8P.ln_fwd_q8, PLNW)
                } else {
                    (Q8P.rows, PROWSW)
                };
                assert_eq!((prog(&wo), prog(&wn)), (po, pn));
                assert_eq!(q::NVC6C0_QMDV03_00_CTA_THREAD_DIMENSION0.get(&wo), 256);
                assert_eq!(q::NVC6C0_QMDV03_00_CTA_THREAD_DIMENSION0.get(&wn), 32);
                for f in [
                    q::NVC6C0_QMDV03_00_CTA_RASTER_WIDTH,
                    q::NVC6C0_QMDV03_00_CTA_RASTER_HEIGHT,
                    q::NVC6C0_QMDV03_00_CTA_RASTER_DEPTH,
                    q::NVC6C0_QMDV03_00_CONSTANT_BUFFER_ADDR_LOWER(0),
                    q::NVC6C0_QMDV03_00_CONSTANT_BUFFER_ADDR_UPPER(0),
                    q::NVC6C0_QMDV03_00_CONSTANT_BUFFER_SIZE_SHIFTED4(0),
                ] {
                    assert_eq!(f.get(&wo), f.get(&wn), "grila / cbuf neschimbate");
                }
                assert_eq!(q::NVC6C0_QMDV03_00_SHARED_MEMORY_SIZE.get(&wn), 0);
                assert_eq!(q::NVC6C0_QMDV03_00_BARRIER_COUNT.get(&wn), 0);
            }
            for (i, (a0, a1)) in before.iter().zip(&z).enumerate() {
                if !touched[i] {
                    assert_eq!(a0, a1, "octetul {i} din zona, in afara QMD-urilor mutate");
                }
            }
            println!(
                "kt c397d CALCUL: #513 lot {bsz}{}: {ln} ln_fwd_q8 + {rows} q8_rows -> _w, {} QMD neschimbate ca numar",
                if full { " -cst -csw -lns -pp" } else { "" },
                r.0.len()
            );
        }
    }
}

/// T400a (CALCUL, C-169 §77 — the plan "the maxima in the producers", written before any code): on the #513 list (lot 2
/// and 6) the 48 `dyx_pairs` are 12 per Linear, and in every Fc pair dY is EXACTLY the C of the same layer's
/// `proj-dX+gelu` product (tail `GeluBack`, an `mm_s8_v9n_nt_rs_gelu` today), in every Proj pair X is EXACTLY the `act`
/// of the same layer's `fc+gelu` forward (tail `GeluFwd`, an `mm_s8_v9n_nt_rs_geluf` today) — the last product that
/// writes it before the pair, and no product writes it again before the pair's dW. Their shapes fit the producers' 128 x 64 tiles (t % 128, n % 64), and every 64-row
/// / 128-column tile of `q8_wmax` lies inside two whole producer tiles (so the producer can make the same partials).
#[test]
fn t400a_513_pmax_producers() {
    use nvidia_ga104::mm_s8_v9::Tail as S9;
    use nvidia_ga104::q8_linear::Product;
    use nvidia_ga104::q8_train::Linear;
    for bsz in [2usize, 6] {
        let (plan, l) = list_513(bsz, true);
        let bytes = 4 * plan.n_params as u64;
        let base = up_mib(VA + (1 << 30) + plan.bytes());
        let p = qt::plan(&l, (plan.w, bytes), (plan.g, bytes), base).unwrap();
        let pairs = p.dyx_pairs();
        assert_eq!(pairs.len(), 48, "lot {bsz}");
        let mut per = [0u32; 4];
        let (mut fc, mut proj) = (0u32, 0u32);
        let mut moved_cols = 0u64;
        let mut all_cols = 0u64;
        for &(j, k) in &pairs {
            let (a, b) = (p.jobs[j], p.jobs[k]);
            let li = Linear::ALL.iter().position(|x| *x == a.linear).unwrap();
            per[li] += 1;
            all_cols += u64::from(a.n) + u64::from(a.k);
            // who else writes an address: the out and the tail matrix of every product
            let writers = |addr: u64| -> Vec<usize> {
                p.jobs
                    .iter()
                    .enumerate()
                    .filter(|(_, f)| f.out == addr || f.tail.is_some_and(|t| t.1 == addr))
                    .map(|(i, _)| i)
                    .collect()
            };
            match a.linear {
                Linear::Fc => {
                    // the buffer may be reused layer after layer: the LAST writer before the pair, and nobody
                    // writes it again until the pair's dW has run
                    let w = writers(a.dy);
                    let last = *w
                        .iter()
                        .filter(|&&i| i < j)
                        .max()
                        .expect("dY of fc: a writer before");
                    assert!(
                        !w.iter().any(|&i| i > last && i <= k),
                        "dY of fc: written in between"
                    );
                    let f = p.jobs[last];
                    assert_eq!(
                        (f.layer, f.linear, f.product),
                        (a.layer, Linear::Proj, Product::Dx)
                    );
                    assert_eq!(f.out, a.dy);
                    assert!(matches!(f.tail, Some((S9::GeluBack, _))));
                    // C of proj-dX is [t, k_proj] = [t, n_fc]
                    assert_eq!((f.t, f.k), (a.t, a.n));
                    assert_eq!((f.t % 128, f.k % 64), (0, 0));
                    moved_cols += u64::from(a.n);
                    fc += 1;
                }
                Linear::Proj => {
                    // the buffer may be reused layer after layer: the LAST writer before the pair, and nobody
                    // writes it again until the pair's dW has run
                    let w = writers(b.x);
                    let last = *w
                        .iter()
                        .filter(|&&i| i < j)
                        .max()
                        .expect("X of proj: a writer before");
                    assert!(
                        !w.iter().any(|&i| i > last && i <= k),
                        "X of proj: written in between"
                    );
                    let f = p.jobs[last];
                    assert_eq!(
                        (f.layer, f.linear, f.product),
                        (a.layer, Linear::Fc, Product::Fwd)
                    );
                    assert_eq!(f.tail.map(|t| t.1), Some(b.x));
                    assert!(matches!(f.tail, Some((S9::GeluFwd, _))));
                    assert_eq!((f.t, f.n), (b.t, b.k));
                    assert_eq!((f.t % 128, f.n % 64), (0, 0));
                    moved_cols += u64::from(b.k);
                    proj += 1;
                }
                _ => {}
            }
            assert_eq!((a.t % 64, a.n % 128, a.k % 128), (0, 0, 0));
        }
        assert_eq!(per, [12, 12, 12, 12], "lot {bsz}");
        assert_eq!((fc, proj), (12, 12));
        // the columns (of t rows) q8_wmax would no longer read: 2 x 3 072 of the 12 288 per layer = 50 %
        assert_eq!((moved_cols, all_cols), (12 * 6_144, 12 * 12_288));
        println!(
            "kt c400a: lot {bsz}: 48 perechi (12 pe Linear); fc dY = C al lui proj-dX+gelu, proj X = act al lui fc+gelu (12 + 12); {moved_cols} din {all_cols} coloane"
        );
    }
}

/// T403a (C-169 §77 P3, SIMULARE): the mini model, 5 steps, over `-wqa -cst`, `-wqa -cst -pp -rw` and `-wqa -cst -wsu`
/// — with `finish_pmax` = without, **bit for bit** (losses, step-1 gradient, weights after 5 steps, int8 copies); the
/// same QMD count and order; per step every moved pair's producer ran on its `_pm` program and its `q8_wscale` on
/// `q8_wscale_g`; the kinds follow (the profile still adds up).
#[test]
fn t403a_mini_pmax() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let s = STEPS as usize;
    for (pp, ws) in [(false, WsLast::No), (true, WsLast::Rw), (false, WsLast::U)] {
        let (a, na, ka, ca, _) = sim_run_q8_y(false, false, pp, ws, 0);
        let r0: [usize; 3] = core::array::from_fn(|i| RUN_PM[i].load(Ordering::SeqCst));
        let (b, nb, kb, cb, _) = sim_run_q8_y(false, false, pp, ws, 1);
        let r1: [usize; 3] = core::array::from_fn(|i| RUN_PM[i].load(Ordering::SeqCst));
        let m = LAST_PMAX.lock().unwrap().clone().unwrap();
        let moved: Vec<_> = m
            .pairs
            .iter()
            .flat_map(|p| p.moved.iter().flatten())
            .collect();
        let n_gelu = kb
            .iter()
            .filter(|k| {
                **k == (Q8Kind::Product {
                    prog: "mm_s8_v9n_nt_rs_gelu_pm",
                })
            })
            .count();
        let n_geluf = kb
            .iter()
            .filter(|k| {
                **k == (Q8Kind::Product {
                    prog: "mm_s8_v9n_nt_rs_geluf_pm",
                })
            })
            .count();
        let n_g = kb
            .iter()
            .filter(|k| {
                **k == (Q8Kind::Round {
                    prog: "q8_wscale_g",
                })
            })
            .count();
        assert!(
            n_gelu > 0 && n_geluf > 0,
            "P3: ambele feluri de producatori"
        );
        assert_eq!(n_gelu + n_geluf, moved.len());
        assert_eq!(n_g, m.pairs.len());
        assert_eq!(na, nb, "P3: acelasi numar de QMD");
        assert_eq!(
            ka.iter()
                .filter(|k| !matches!(k, Q8Kind::Product { .. } | Q8Kind::Round { .. }))
                .count(),
            kb.iter()
                .filter(|k| !matches!(k, Q8Kind::Product { .. } | Q8Kind::Round { .. }))
                .count()
        );
        assert_eq!(
            [r1[0] - r0[0], r1[1] - r0[1], r1[2] - r0[2]],
            [n_gelu * s, n_geluf * s, n_g * s],
            "P3: programele noi au rulat o data pe pas"
        );
        let lb = |r: &Run8| r.losses.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(lb(&a), lb(&b), "P3: pierderile");
        for (x, y) in a.grad1.iter().zip(&b.grad1) {
            assert_eq!(bits(x), bits(y), "P3: gradientul pasului 1");
        }
        for (x, y) in a.after.iter().zip(&b.after) {
            assert_eq!(bits(x), bits(y), "P3: greutatile dupa 5 pasi");
        }
        assert_eq!(ca, cb, "P3: copiile int8 dupa pasul 5");
        let m1 = mini_step1();
        let c1 = qt::cst_area(&m1.list, up_mib(HEAP + (1 << 30)), &[]).unwrap();
        let prof = |k: &[Q8Kind]| {
            nvidia_ga104::train_profile::StepProfile::from_mixed(&m1.list, &m1.picks)
                .unwrap()
                .with_cst(&c1)
                .unwrap()
                .with_q8(k)
                .unwrap()
        };
        assert_eq!(prof(&kb).launches(), nb, "P3: profilul urmeaza");
        assert_eq!(prof(&ka).launches(), na);
        println!(
            "kt c403a SIMULARE: modelul mic -wqa -cst{}{}: {} perechi, {n_gelu} _gelu_pm + {n_geluf} _geluf_pm, {} zone de {} B, {nb} QMD, 5 pasi bit cu bit",
            if pp { " -pp" } else { "" },
            match ws {
                WsLast::Rw => " -rw",
                WsLast::U => " -wsu",
                _ => "",
            },
            m.pairs.len(),
            m.regions,
            m.region_bytes
        );
    }
}

/// T403b (C-169 §77 P3, CALCUL on #513, lot 2 and 6): over `-wqa -cst` and `-wqa -cst -pp -rw`, `pmax_area` finds the 24
/// producers of T400a (12 `proj-dX+gelu` → dY of fc, 12 `fc+gelu` → X of proj), one per pair, in **13** partial regions
/// of 1 179 648 B at lot 6 (12 for the X of proj, which lives forward → backward, one shared by the dY of fc) = T400d's
/// 15.34 MB; `finish_pmax` keeps the list and its order, rewrites only the 24 producers (program, cbuf `pm`) and the
/// 24 pairs' three roundings (table, `q8_wmax` blocks halved or less, `q8_wscale` → `q8_wscale_g`); `q8_wmax` on the
/// pairs reads 50 % of the columns. Refusals (`-csw`, after `-wsu`, a second pass, wrong programs, another area, an area
/// over the pairs') leave the zone.
#[test]
fn t403b_513_pmax() {
    let nq = nvidia_rm570::QMD_SIZE;
    for bsz in [2usize, 6] {
        let (plan, l) = list_513(bsz, true);
        let bytes = 4 * plan.n_params as u64;
        let (w, g) = ((plan.w, bytes), (plan.g, bytes));
        let base = up_mib(VA + (1 << 30) + plan.bytes());
        let p = qt::plan(&l, w, g, base).unwrap();
        let a = p.wq_area(up_mib(p.base + p.bytes), w, g).unwrap();
        let d = p.dyx_area(up_mib(a.table + a.bytes), w, g, &a).unwrap();
        let avoid = [
            (VA + (1 << 30), plan.bytes()),
            (p.base, p.bytes),
            (a.table, a.bytes),
            (d.base, d.bytes),
        ];
        let c = qt::cst_area(&l, up_mib(d.base + d.bytes), &avoid).unwrap();
        let mut av = avoid.to_vec();
        av.push((c.base, c.bytes));
        let mb = up_mib(c.base + c.bytes);
        let m = p.pmax_area(&d, mb, w, g, &av).unwrap();
        // the area: 24 pairs, one entry each, 13 regions
        assert_eq!(m.pairs.len(), 24, "lot {bsz}");
        let t = (bsz * 512) as u64;
        assert_eq!(m.region_bytes, 4 * (t * 48 + (t / 64) * 3072));
        assert_eq!(
            m.regions, 13,
            "lot {bsz}: 12 X ale lui proj + 1 dY al lui fc"
        );
        let (mut fc, mut proj) = (0, 0);
        for pp in &m.pairs {
            let dp = &d.pairs[pp.pair];
            let f = p.jobs[dp.dx];
            match (f.linear, pp.moved) {
                (qt::Linear::Fc, [Some(_), None]) => fc += 1,
                (qt::Linear::Proj, [None, Some(_)]) => proj += 1,
                x => panic!("pereche neasteptata {x:?}"),
            }
            assert!(
                pp.blocks[0] * 2 <= dp.blocks[0],
                "q8_wmax: cel mult jumatate"
            );
            assert_eq!(&pp.blocks[1..], &dp.blocks[1..]);
        }
        assert_eq!((fc, proj), (12, 12));
        let wmax_old: u64 = d.pairs.iter().map(|x| u64::from(x.blocks[0])).sum();
        let wmax_new: u64 = d
            .pairs
            .iter()
            .enumerate()
            .map(|(i, x)| {
                m.pairs
                    .iter()
                    .find(|q| q.pair == i)
                    .map_or(u64::from(x.blocks[0]), |q| u64::from(q.blocks[0]))
            })
            .sum();
        if bsz == 6 {
            assert_eq!(13 * m.region_bytes, 15_335_424, "T400d: 15,34 MB");
        }
        let (zone, qmds, picks) =
            pack_tiered_nt_filled(&l, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
        for full in [false, true] {
            let mut z = zone.clone();
            let v = qt::finish_wq_dyx(&mut z, ZONE, &l, &qmds, 0, &picks, &p, Q8P, &a, PWQ, &d, 3)
                .unwrap();
            let mut v = qt::finish_cst(&mut z, ZONE, &l, &qmds, 0, v, &c, PCST).unwrap();
            if full {
                v = qt::finish_pp(&mut z, ZONE, v, Q8P.rs, PPP).unwrap();
                v = qt::finish_rows_w(&mut z, ZONE, v, [Q8P.ln_fwd_q8, PLNW, Q8P.rows, PROWSW])
                    .unwrap();
            }
            let before = z.clone();
            let refuse = |zz: &mut Vec<u8>, r: Result<_, _>| {
                assert!(r.is_err());
                assert_eq!(*zz, before);
            };
            // wrong programs, another area
            for bad in [
                qt::PmaxPrograms {
                    gelu_pm: 0,
                    ..PMAXP
                },
                qt::PmaxPrograms {
                    wscale_g: PMAXP.wscale_g + 8,
                    ..PMAXP
                },
            ] {
                let mut zz = before.clone();
                let r = qt::finish_pmax(
                    &mut zz,
                    ZONE,
                    &l,
                    &qmds,
                    0,
                    v.clone(),
                    &p,
                    Q8P,
                    PWQ,
                    &d,
                    &m,
                    bad,
                );
                refuse(&mut zz, r);
            }
            {
                let mut zz = before.clone();
                let wrong = qt::WqPrograms {
                    wscale: PWQ.wq,
                    ..PWQ
                };
                let r = qt::finish_pmax(
                    &mut zz,
                    ZONE,
                    &l,
                    &qmds,
                    0,
                    v.clone(),
                    &p,
                    Q8P,
                    wrong,
                    &d,
                    &m,
                    PMAXP,
                );
                refuse(&mut zz, r);
                let mut m2 = m.clone();
                m2.base += 0x1000;
                let r = qt::finish_pmax(
                    &mut zz,
                    ZONE,
                    &l,
                    &qmds,
                    0,
                    v.clone(),
                    &p,
                    Q8P,
                    PWQ,
                    &d,
                    &m2,
                    PMAXP,
                );
                refuse(&mut zz, r);
                // after -wsu the pairs' q8_wscale is gone
                let u = qt::finish_wsu(&mut zz, ZONE, v.clone(), [PWQ.wscale, PWSU]).unwrap();
                let after_u = zz.clone();
                assert!(
                    qt::finish_pmax(&mut zz, ZONE, &l, &qmds, 0, u, &p, Q8P, PWQ, &d, &m, PMAXP)
                        .is_err()
                );
                assert_eq!(zz, after_u);
            }
            let r = qt::finish_pmax(
                &mut z,
                ZONE,
                &l,
                &qmds,
                0,
                v.clone(),
                &p,
                Q8P,
                PWQ,
                &d,
                &m,
                PMAXP,
            )
            .unwrap();
            {
                // a second pass refuses (the producers / pairs are no longer today's)
                let mut zz = z.clone();
                assert!(
                    qt::finish_pmax(
                        &mut zz,
                        ZONE,
                        &l,
                        &qmds,
                        0,
                        r.clone(),
                        &p,
                        Q8P,
                        PWQ,
                        &d,
                        &m,
                        PMAXP
                    )
                    .is_err()
                );
                assert_eq!(zz, z);
                // -wsu after -pmax: only the other q8_wscale move
                let u = qt::finish_wsu(&mut zz, ZONE, r.clone(), [PWQ.wscale, PWSU]).unwrap();
                assert_eq!(
                    u.1.iter()
                        .filter(|k| **k
                            == (Q8Kind::Round {
                                prog: "q8_wscale_g"
                            }))
                        .count(),
                    24
                );
            }
            assert_eq!(r.0, v.0, "P3: aceeasi lista, aceeasi ordine");
            let changed: Vec<usize> = (0..v.1.len()).filter(|&i| r.1[i] != v.1[i]).collect();
            assert_eq!(changed.len(), 48, "24 producatori + 24 q8_wscale");
            // which bytes of the zone moved: only the rewritten launches (cbuf + QMD)
            let c8 = nvidia_ga104::q8_step::CBUF_BYTES;
            let mut touched = vec![false; z.len()];
            let mut wm = 0;
            for (i, qva) in v.0.iter().enumerate() {
                let off = (qva - ZONE) as usize;
                let is_pair_round = matches!(v.1[i], Q8Kind::Round { prog } if prog == "q8_wmax" || prog == "q8_wscale" || prog == "q8_wq");
                if (changed.contains(&i) || is_pair_round)
                    && z[off - c8..off + nq] != before[off - c8..off + nq]
                {
                    touched[off - c8..off + nq]
                        .iter_mut()
                        .for_each(|t| *t = true);
                    if v.1[i] == (Q8Kind::Round { prog: "q8_wmax" }) {
                        wm += 1;
                    }
                }
            }
            assert_eq!(wm, 24, "q8_wmax rescris doar la cele 24 de perechi mutate");
            for (i, (x, y)) in z.iter().zip(&before).enumerate() {
                if !touched[i] {
                    assert_eq!(x, y, "octetul {i:#x} schimbat in afara lansarilor rescrise");
                }
            }
            println!(
                "kt c403b: lot {bsz}{}: 24 producatori, 13 zone x {} B = {} B, q8_wmax pe perechi {wmax_old} -> {wmax_new} blocuri, {} QMD (aceeasi lista)",
                if full { " -pp -rw" } else { "" },
                m.region_bytes,
                13 * m.region_bytes,
                r.0.len()
            );
        }
        // with -csw the pairs no longer have today's q8_wmax / q8_wscale
        {
            let s = p
                .csw_area(&l, &d, &c, up_mib(c.base + c.bytes), &av)
                .unwrap();
            let mut av2 = av.clone();
            av2.push((s.base, s.bytes));
            let m3 = p
                .pmax_area(&d, up_mib(s.base + s.bytes), w, g, &av2)
                .unwrap();
            let mut z = zone.clone();
            let v = qt::finish_wq_dyx(&mut z, ZONE, &l, &qmds, 0, &picks, &p, Q8P, &a, PWQ, &d, 3)
                .unwrap();
            let v = qt::finish_cst(&mut z, ZONE, &l, &qmds, 0, v, &c, PCST).unwrap();
            let v = qt::finish_csw(&mut z, ZONE, &l, &qmds, 0, v, &p, &d, &c, &s, PCSW).unwrap();
            let before = z.clone();
            assert!(
                qt::finish_pmax(&mut z, ZONE, &l, &qmds, 0, v, &p, Q8P, PWQ, &d, &m3, PMAXP)
                    .is_err()
            );
            assert_eq!(z, before);
        }
        // an area over the pairs' area is refused
        assert!(p.pmax_area(&d, d.base, w, g, &av).is_err());
        assert!(p.pmax_area(&d, mb + 8, w, g, &av).is_err());
    }
}

/// Does the launch name the address `m` (its cbuf, or the arguments of a `mm_tc` variant)? A CALCUL helper of T404a:
/// it cannot tell a read from a write, so the test lists every launch that names the matrix and judges them by tag.
fn names_addr(l: &MixedLaunch, m: u64) -> bool {
    let cb = match l {
        MixedLaunch::Std(x)
        | MixedLaunch::AttnTc(x)
        | MixedLaunch::Attn0Tc(x)
        | MixedLaunch::AttnFwdTc(x) => Some(x.cbuf),
        _ => None,
    };
    if let Some(cb) = cb {
        return cb
            .as_chunks::<8>()
            .0
            .iter()
            .any(|w| u64::from_le_bytes(*w) == m);
    }
    // the mm_tc variants: their Debug text holds every address as a decimal number
    let s = format!("{l:?}");
    let d = m.to_string();
    s.match_indices(&d).any(|(i, _)| {
        let b = s.as_bytes();
        (i == 0 || !b[i - 1].is_ascii_digit())
            && b.get(i + d.len()).is_none_or(|c| !c.is_ascii_digit())
    })
}

/// T404a (CALCUL, C-169 §81 — written BEFORE any code): who writes the pair matrices §77 step 1 left with `q8_wmax`
/// (lot 2 and 6 of #513, the list the q8 step is built from). For every pair: the launches that name the matrix,
/// from its last writer to the pair's dW. Step 2a = the producers whose tiles are §77's shapes (64 x 64, one
/// writer per tile): `attn_fwd_tc` (att = X of out) and `attn_back_tile_tc16_v4` (dqkv = dY of qkv).
#[test]
fn t404a_513_pmax_step2_producers() {
    use nvidia_ga104::q8_train::Linear;
    for bsz in [2usize, 6] {
        let (plan, l) = list_513(bsz, true);
        let bytes = 4 * plan.n_params as u64;
        let base = up_mib(VA + (1 << 30) + plan.bytes());
        let p = qt::plan(&l, (plan.w, bytes), (plan.g, bytes), base).unwrap();
        let pairs = p.dyx_pairs();
        assert_eq!(pairs.len(), 48);
        let mut seen: std::collections::BTreeMap<String, u32> = Default::default();
        let (mut attn_fwd, mut attn_back) = (0u32, 0u32);
        let mut cols_2a = 0u64;
        for &(j, k) in &pairs {
            let (a, b) = (p.jobs[j], p.jobs[k]);
            let (ij, ik) = (a.index, b.index);
            for (what, m, rows, cols) in [("dY", a.dy, a.t, a.n), ("X", b.x, b.t, b.k)] {
                // the last launch before the pair's dX that names m and is not a product reading it
                // products that only read m (as their x or dY) are readers, not writers
                let reads_only = |i: usize| {
                    p.jobs.iter().any(|f| {
                        f.index == i
                            && f.out != m
                            && f.tail.is_none_or(|t| t.1 != m)
                            && (f.x == m || f.dy == m)
                    })
                };
                let names: Vec<usize> = (0..ik).filter(|&i| names_addr(&l[i], m)).collect();
                let writers: Vec<usize> =
                    names.iter().copied().filter(|&i| !reads_only(i)).collect();
                let before: Vec<usize> = writers.iter().copied().filter(|&i| i < ij).collect();
                let last = *before.last().expect("a launch before the pair");
                let key = format!("{:?} {what} <- {}", a.linear, l[last].name());
                *seen.entry(key).or_default() += 1;
                // between the last one and dW only the pair itself (and products that read it) may name m
                let between: Vec<&str> = names
                    .iter()
                    .filter(|&&i| i > last && i != ij && i != ik && !reads_only(i))
                    .map(|&i| l[i].tag())
                    .collect();
                match (a.linear, what) {
                    (Linear::Out, "X") => {
                        let MixedLaunch::AttnFwdTc(x) = &l[last] else {
                            panic!("X of out: {}", l[last].name())
                        };
                        assert_eq!(x.layer, Some(a.layer));
                        // att at 0x38 (attn_fwd_tc: qkv, p, att), [t, C], C = d * heads, d = 64
                        assert_eq!(&x.cbuf[0x38..0x40], &m.to_le_bytes());
                        assert_eq!((rows % 64, cols % 64), (0, 0));
                        // nothing but readers between the forward and the pair
                        assert!(between.is_empty(), "{between:?}");
                        attn_fwd += 1;
                        cols_2a += u64::from(cols);
                    }
                    (Linear::Qkv, "dY") => {
                        let MixedLaunch::AttnTc(x) = &l[last] else {
                            panic!("dY of qkv: {}", l[last].name())
                        };
                        assert_eq!(x.layer, Some(a.layer));
                        // dqkv at 0x48 (qkv, p, dout, ds, dqkv), [t, 3C]: the three passes dQ, dK, dV, 64 x 64 tiles
                        assert_eq!(&x.cbuf[0x48..0x50], &m.to_le_bytes());
                        assert_eq!((rows % 64, cols % 64), (0, 0));
                        assert!(between.is_empty(), "{between:?}");
                        attn_back += 1;
                        cols_2a += u64::from(cols);
                    }
                    _ => {}
                }
            }
        }
        for (k, v) in &seen {
            println!("kt c404a: lot {bsz}: {k}: {v}");
        }
        assert_eq!((attn_fwd, attn_back), (12, 12), "lot {bsz}");
        // 768 + 2 304 columns per layer move in step 2a: 25 % of the 12 288 q8_wmax reads today
        assert_eq!(cols_2a, 12 * 3_072);
        println!(
            "kt c404a: lot {bsz}: pasul 2a: 12 attn_fwd_tc (X al lui out) + 12 attn_back_tile_tc16_v4 (dY al lui qkv), {cols_2a} coloane"
        );
    }
}

/// T406a (C-169 §81 Q3, SIMULARE): the mini model (d = 128 / 2 = 64, T = 64: `attn_fwd_tc` and
/// `attn_back_tile_tc16_v4` take it), 5 steps, over `-wqa -cst`, `-wqa -cst -pp -rw` and `-wqa -cst -wsu` — `-pmax2`
/// (`pmax_area_attn` + `finish_pmax_attn`) = `-pmax` **bit for bit** (losses, step-1 gradient, weights after 5 steps,
/// int8 copies); the same QMD count and kinds apart from the new `q8_wscale_g`; every layer's `attn_fwd_tc` and
/// `attn_back_tile_tc16_v4` ran on `_pm` once per step; every pair has exactly one moved entry.
#[test]
fn t406a_mini_pmax2() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let s = STEPS as usize;
    for (pp, ws) in [(false, WsLast::No), (true, WsLast::Rw), (false, WsLast::U)] {
        let (a, na, ka, ca, _) = sim_run_q8_y(false, false, pp, ws, 1);
        let r0: [usize; 2] = core::array::from_fn(|i| RUN_APM[i].load(Ordering::SeqCst));
        let (b, nb, kb, cb, _) = sim_run_q8_y(false, false, pp, ws, 2);
        let r1: [usize; 2] = core::array::from_fn(|i| RUN_APM[i].load(Ordering::SeqCst));
        let m = LAST_PMAX2.lock().unwrap().clone().unwrap();
        let nf = m.attn.iter().filter(|x| x.kind == qt::AttnPm::Fwd).count();
        let nbk = m.attn.len() - nf;
        let layers = MINI.layers;
        assert_eq!((nf, nbk), (layers, layers), "Q3: atentia fiecarui strat");
        // every pair: exactly one moved entry (product or attention)
        for p in &m.area.pairs {
            let jobs = p.moved.iter().flatten().count();
            let att = m.attn.iter().filter(|x| x.pair == p.pair).count();
            assert_eq!(jobs + att, 1, "Q3: o intrare mutata pe pereche");
        }
        assert_eq!(na, nb, "Q3: acelasi numar de QMD");
        let n_g = |k: &[Q8Kind]| {
            k.iter()
                .filter(|k| {
                    **k == (Q8Kind::Round {
                        prog: "q8_wscale_g",
                    })
                })
                .count()
        };
        assert_eq!(n_g(&kb), m.area.pairs.len());
        assert_eq!(n_g(&kb), n_g(&ka) + 2 * layers);
        assert_eq!(
            [r1[0] - r0[0], r1[1] - r0[1]],
            [nf * s, nbk * s],
            "Q3: atentia _pm a rulat o data pe pas"
        );
        let lb = |r: &Run8| r.losses.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(lb(&a), lb(&b), "Q3: pierderile");
        for (x, y) in a.grad1.iter().zip(&b.grad1) {
            assert_eq!(bits(x), bits(y), "Q3: gradientul pasului 1");
        }
        for (x, y) in a.after.iter().zip(&b.after) {
            assert_eq!(bits(x), bits(y), "Q3: greutatile dupa 5 pasi");
        }
        assert_eq!(ca, cb, "Q3: copiile int8 dupa pasul 5");
        println!(
            "kt c406a SIMULARE: modelul mic -wqa -cst{}{}: {} perechi mutate ({nf} attn_fwd_tc_pm + {nbk} attn_back_tile_tc16_v4_pm), {} zone de {} B, {nb} QMD, 5 pasi = -pmax bit cu bit",
            if pp { " -pp" } else { "" },
            match ws {
                WsLast::Rw => " -rw",
                WsLast::U => " -wsu",
                _ => "",
            },
            m.area.pairs.len(),
            m.area.regions,
            m.area.region_bytes
        );
    }
}

/// T406b (C-169 §81 Q3, CALCUL on #513, lot 2 and 6): `pmax_area_attn` keeps the 24 step-1 producers and adds the 24
/// attention launches of T404a (12 `attn_fwd_tc` → X of out, 12 `attn_back_tile_tc16_v4` → dY of qkv): **48 pairs,
/// one moved entry each**, 25 regions (12 X of proj + 12 att live forward → backward, one shared by the short ones)
/// × 1 179 648 B at lot 6 = 29.49 MB (T404d); `finish_pmax_attn` keeps the list and its order and rewrites only the
/// 24 producers, the 24 attention launches (program, cbuf `pm`) and the 48 pairs' roundings. Refusals (another
/// attention program, a missing one, another area, a second pass, `-csw`) leave the zone.
#[test]
fn t406b_513_pmax2() {
    let nq = nvidia_rm570::QMD_SIZE;
    for bsz in [2usize, 6] {
        let (plan, l) = list_513(bsz, true);
        let bytes = 4 * plan.n_params as u64;
        let (w, g) = ((plan.w, bytes), (plan.g, bytes));
        let base = up_mib(VA + (1 << 30) + plan.bytes());
        let p = qt::plan(&l, w, g, base).unwrap();
        let a = p.wq_area(up_mib(p.base + p.bytes), w, g).unwrap();
        let d = p.dyx_area(up_mib(a.table + a.bytes), w, g, &a).unwrap();
        let avoid = [
            (VA + (1 << 30), plan.bytes()),
            (p.base, p.bytes),
            (a.table, a.bytes),
            (d.base, d.bytes),
        ];
        let c = qt::cst_area(&l, up_mib(d.base + d.bytes), &avoid).unwrap();
        let mut av = avoid.to_vec();
        av.push((c.base, c.bytes));
        let mb = up_mib(c.base + c.bytes);
        let m1 = p.pmax_area(&d, mb, w, g, &av).unwrap();
        let m = p.pmax_area_attn(&l, &d, mb, w, g, &av).unwrap();
        assert_eq!(m.area.pairs.len(), 48, "lot {bsz}");
        assert_eq!(m.attn.len(), 24);
        let t = (bsz * 512) as u64;
        assert_eq!(m.area.region_bytes, m1.region_bytes);
        assert_eq!(m.area.region_bytes, 4 * (t * 48 + (t / 64) * 3072));
        assert_eq!(
            m.area.regions, 25,
            "lot {bsz}: 12 X proj + 12 att + 1 scurta"
        );
        if bsz == 6 {
            assert_eq!(25 * m.area.region_bytes, 29_491_200, "T404d: 29,49 MB");
        }
        // the step-1 producers are the same
        let jobs1: Vec<_> = m1
            .pairs
            .iter()
            .map(|x| (x.pair, x.moved.map(|o| o.map(|q| q.0))))
            .collect();
        let jobs2: Vec<_> = m
            .area
            .pairs
            .iter()
            .filter(|x| x.moved.iter().any(Option::is_some))
            .map(|x| (x.pair, x.moved.map(|o| o.map(|q| q.0))))
            .collect();
        assert_eq!(jobs1, jobs2);
        let (mut fwd, mut back) = (0, 0);
        for pp in &m.area.pairs {
            let dp = &d.pairs[pp.pair];
            let f = p.jobs[dp.dx];
            let at: Vec<_> = m.attn.iter().filter(|x| x.pair == pp.pair).collect();
            assert_eq!(pp.moved.iter().flatten().count() + at.len(), 1);
            if let [x] = at[..] {
                match (f.linear, x.entry, x.kind, &l[x.launch]) {
                    (qt::Linear::Out, 1, qt::AttnPm::Fwd, MixedLaunch::AttnFwdTc(y)) => {
                        assert_eq!(y.layer, Some(f.layer));
                        fwd += 1;
                    }
                    (qt::Linear::Qkv, 0, qt::AttnPm::Back, MixedLaunch::AttnTc(y)) => {
                        assert_eq!(y.layer, Some(f.layer));
                        back += 1;
                    }
                    z => panic!("atentie neasteptata {:?}", (z.0, z.1, z.2)),
                }
            }
            assert!(pp.blocks[0] < dp.blocks[0], "q8_wmax: mai putine blocuri");
            assert_eq!(&pp.blocks[1..], &dp.blocks[1..]);
        }
        assert_eq!((fwd, back), (12, 12));
        let wmax_old: u64 = d.pairs.iter().map(|x| u64::from(x.blocks[0])).sum();
        let wmax_new: u64 = m.area.pairs.iter().map(|x| u64::from(x.blocks[0])).sum();
        let (zone, qmds, picks) =
            pack_tiered_nt_filled(&l, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
        for full in [false, true] {
            let mut z = zone.clone();
            let v = qt::finish_wq_dyx(&mut z, ZONE, &l, &qmds, 0, &picks, &p, Q8P, &a, PWQ, &d, 3)
                .unwrap();
            let mut v = qt::finish_cst(&mut z, ZONE, &l, &qmds, 0, v, &c, PCST).unwrap();
            if full {
                v = qt::finish_pp(&mut z, ZONE, v, Q8P.rs, PPP).unwrap();
                v = qt::finish_rows_w(&mut z, ZONE, v, [Q8P.ln_fwd_q8, PLNW, Q8P.rows, PROWSW])
                    .unwrap();
            }
            let before = z.clone();
            let run = |zz: &mut Vec<u8>, ap: qt::AttnPmPrograms, mm: &qt::PmaxAttnArea| {
                qt::finish_pmax_attn(
                    zz,
                    ZONE,
                    &l,
                    &qmds,
                    0,
                    v.clone(),
                    &p,
                    Q8P,
                    PWQ,
                    &d,
                    mm,
                    PMAXP,
                    ap,
                )
            };
            // refusals: the v4pf / tc16 address for today's attention, a missing _pm program, another area
            for ap in [
                qt::AttnPmPrograms {
                    back_v4: ATC16V4PF,
                    ..PATTN
                },
                qt::AttnPmPrograms {
                    back_v4: ATC16,
                    ..PATTN
                },
                qt::AttnPmPrograms {
                    fwd: PATTN.fwd_pm,
                    ..PATTN
                },
                qt::AttnPmPrograms {
                    back_pm: 0,
                    ..PATTN
                },
            ] {
                let mut zz = before.clone();
                assert!(run(&mut zz, ap, &m).is_err());
                assert_eq!(zz, before);
            }
            {
                let mut m2 = m.clone();
                m2.attn[0].pm += 0x100;
                let mut zz = before.clone();
                assert!(run(&mut zz, PATTN, &m2).is_err());
                assert_eq!(zz, before);
                // the step-1 area is not this one, nor the reverse
                let mut zz = before.clone();
                assert!(
                    qt::finish_pmax(
                        &mut zz,
                        ZONE,
                        &l,
                        &qmds,
                        0,
                        v.clone(),
                        &p,
                        Q8P,
                        PWQ,
                        &d,
                        &m.area,
                        PMAXP
                    )
                    .is_err()
                );
                assert_eq!(zz, before);
            }
            let r = run(&mut z, PATTN, &m).unwrap();
            {
                // a second pass refuses
                let mut zz = z.clone();
                let r2 = qt::finish_pmax_attn(
                    &mut zz,
                    ZONE,
                    &l,
                    &qmds,
                    0,
                    r.clone(),
                    &p,
                    Q8P,
                    PWQ,
                    &d,
                    &m,
                    PMAXP,
                    PATTN,
                );
                assert!(r2.is_err());
                assert_eq!(zz, z);
            }
            assert_eq!(r.0, v.0, "Q3: aceeasi lista, aceeasi ordine");
            let changed: Vec<usize> = (0..v.1.len()).filter(|&i| r.1[i] != v.1[i]).collect();
            assert_eq!(changed.len(), 24 + 48, "24 producatori + 48 q8_wscale_g");
            // the attention launches: their cbuf (0x800) + QMD changed, nothing else outside the rewritten ones
            let c8 = nvidia_ga104::q8_step::CBUF_BYTES;
            let att: Vec<u64> = m.attn.iter().map(|x| qmds[x.launch]).collect();
            let mut touched = vec![false; z.len()];
            let (mut wm, mut na) = (0, 0);
            for (i, qva) in v.0.iter().enumerate() {
                let off = (qva - ZONE) as usize;
                let is_pair_round = matches!(v.1[i], Q8Kind::Round { prog } if prog == "q8_wmax" || prog == "q8_wscale" || prog == "q8_wq");
                let is_att = att.contains(qva);
                if (changed.contains(&i) || is_pair_round || is_att)
                    && z[off - c8..off + nq] != before[off - c8..off + nq]
                {
                    touched[off - c8..off + nq]
                        .iter_mut()
                        .for_each(|t| *t = true);
                    if v.1[i] == (Q8Kind::Round { prog: "q8_wmax" }) {
                        wm += 1;
                    }
                    if is_att {
                        assert_eq!(r.1[i], Q8Kind::Same);
                        na += 1;
                    }
                }
            }
            assert_eq!((wm, na), (48, 24));
            for (i, (x, y)) in z.iter().zip(&before).enumerate() {
                if !touched[i] {
                    assert_eq!(x, y, "octetul {i:#x} schimbat in afara lansarilor rescrise");
                }
            }
            println!(
                "kt c406b: lot {bsz}{}: 24 producatori + 12 attn_fwd_tc_pm + 12 attn_back_tile_tc16_v4_pm, 25 zone x {} B = {} B, q8_wmax pe perechi {wmax_old} -> {wmax_new} blocuri ({:.1} %), {} QMD (aceeasi lista)",
                if full { " -pp -rw" } else { "" },
                m.area.region_bytes,
                25 * m.area.region_bytes,
                100.0 * wmax_new as f64 / wmax_old as f64,
                r.0.len()
            );
        }
        // with -csw the pairs no longer have today's q8_wmax / q8_wscale
        {
            let s = p
                .csw_area(&l, &d, &c, up_mib(c.base + c.bytes), &av)
                .unwrap();
            let mut av2 = av.clone();
            av2.push((s.base, s.bytes));
            let m3 = p
                .pmax_area_attn(&l, &d, up_mib(s.base + s.bytes), w, g, &av2)
                .unwrap();
            let mut z = zone.clone();
            let v = qt::finish_wq_dyx(&mut z, ZONE, &l, &qmds, 0, &picks, &p, Q8P, &a, PWQ, &d, 3)
                .unwrap();
            let v = qt::finish_cst(&mut z, ZONE, &l, &qmds, 0, v, &c, PCST).unwrap();
            let v = qt::finish_csw(&mut z, ZONE, &l, &qmds, 0, v, &p, &d, &c, &s, PCSW).unwrap();
            let before = z.clone();
            assert!(
                qt::finish_pmax_attn(
                    &mut z, ZONE, &l, &qmds, 0, v, &p, Q8P, PWQ, &d, &m3, PMAXP, PATTN
                )
                .is_err()
            );
            assert_eq!(z, before);
        }
        // an area over the pairs' area / unaligned is refused
        assert!(p.pmax_area_attn(&l, &d, d.base, w, g, &av).is_err());
        assert!(p.pmax_area_attn(&l, &d, mb + 8, w, g, &av).is_err());
    }
}

// ------------------------------------------------------------------ C-170 G3 (b) step 2b (session 389): T416
// Gradient accumulation on the **8-bit step** (`step_mixed_accum` → the tiered P3p packer → `q8_train::finish_wq`):
// the packed sequence is cut at the QMD of its first `opt:` launch; micro-batch 0 runs the part before the cut of the
// chain packed on the plan with g = acc. Predictions M8–M9: `docs/C-170_G3_ADUNAREA_LOTURILOR.md` §6. SIMULARE only.

/// One packed 8-bit step (`-wq`, T368b's chain; with `dyx`, `-wqa`: `finish_wq_dyx`, T368c's) of `plan` for
/// `n`-fold accumulation, its 8-bit areas from `base`: (zone, QMDs in order, cut, the tables to write in VRAM).
type Q8AccumZone = (Vec<u8>, Vec<u64>, usize, Vec<(u64, Vec<u8>)>);

fn q8_accum_zone(
    plan: &Plan,
    opt: &AdamW,
    step: u32,
    n: usize,
    base: u64,
    dyx: bool,
) -> Q8AccumZone {
    let list = plan
        .step_mixed_accum(Recipe::AdamW513, opt, step, scale(), n)
        .unwrap();
    let list =
        ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(list).unwrap()).unwrap()).unwrap();
    let cut = nvidia_ga104::grad_accum::opt_start(&list).unwrap();
    let (zone, qmds, picks) =
        pack_tiered_nt_filled(&list, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
    let bytes = 4 * plan.n_params as u64;
    let p = qt::plan(&list, (plan.w, bytes), (plan.g, bytes), base).unwrap();
    let a = p
        .wq_area(up_mib(p.base + p.bytes), (plan.w, bytes), (plan.g, bytes))
        .unwrap();
    let mut tables = vec![(a.table, a.table_bytes.clone())];
    let mut z = zone.clone();
    let (qo, _) = if dyx {
        let d = p
            .dyx_area(
                up_mib(a.table + a.bytes),
                (plan.w, bytes),
                (plan.g, bytes),
                &a,
            )
            .unwrap();
        tables.push((d.base, d.table_bytes.clone()));
        qt::finish_wq_dyx(
            &mut z, ZONE, &list, &qmds, 0, &picks, &p, Q8P, &a, PWQ, &d, 3,
        )
        .unwrap()
    } else {
        qt::finish_wq(&mut z, ZONE, &list, &qmds, 0, &picks, &p, Q8P, &a, PWQ, 3).unwrap()
    };
    let at = qo
        .iter()
        .position(|&q| q == qmds[cut])
        .expect("QMD-ul primei lansari opt: lipseste din lant");
    (z, qo, at, tables)
}

struct Run8Accum {
    losses: Vec<f32>,
    norms: Vec<f32>,
    weights: Vec<u32>,
    /// The program of every QMD after the cut (step 1, the plan with g).
    after_cut: Vec<u64>,
    /// M9: g unchanged by micro-batch 0 of step 1.
    g_left_alone: bool,
}

fn sim_run_q8_accum(n: usize, steps: u32, dyx: bool) -> Run8Accum {
    use gpu_sim::cmdproc::{Q8_COLS_T_V3_NEEDS, Q8_WMAX_NEEDS, Q8_WQ_NEEDS};
    use nvidia_ga104::grad_accum::Accum;
    use nvidia_ga104::q8_step::{COLS_T_V3, WMAX, WQ, WSCALE};
    let (inputs, targets) = batch();
    let params = initial();
    let plan = plan_mini(&inputs, true);
    let acc = Accum::new(&plan, n).unwrap();
    let mut cp = board_q8();
    cp.register_program_with_needs(COLS_T_V3.code, c_q8_cols_t_v3, Q8_COLS_T_V3_NEEDS);
    cp.mem.write(Q8P.cols_t, COLS_T_V3.code);
    cp.register_program_with_needs(WMAX.code, c_wmax, Q8_WMAX_NEEDS);
    cp.register_program_with_needs(WSCALE.code, c_wscale, Needs::default());
    cp.register_program_with_needs(WQ.code, c_wq, Q8_WQ_NEEDS);
    for (va, p) in [(PWQ.wmax, WMAX), (PWQ.wscale, WSCALE), (PWQ.wq, WQ)] {
        cp.mem.write(va, p.code);
    }
    for (va, b) in plan.uploads(&params, &inputs, &targets).unwrap() {
        cp.mem.write(va, &b);
    }
    for (va, b) in acc.uploads(&plan) {
        cp.mem.write(va, &b);
    }
    for (va, b) in acc.mixed_uploads(&plan, scale()).unwrap() {
        cp.mem.write(va, &b);
    }
    let mut plan_acc = plan.clone();
    plan_acc.g = acc.acc;
    // the 8-bit areas after the accumulation area; the chain on g = acc gets its own (its tables name acc)
    let base_g = up_mib(acc.end.max(HEAP + plan.bytes()));
    let base_acc = base_g + 0x400_0000;
    let put_tables = |cp: &mut CommandProcessor, t: &[(u64, Vec<u8>)]| {
        for (va, b) in t {
            cp.mem.write(*va, b);
        }
    };
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let mut first = 0x7000u32;
    let mut out = Run8Accum {
        losses: Vec::new(),
        norms: Vec::new(),
        weights: Vec::new(),
        after_cut: Vec::new(),
        g_left_alone: true,
    };
    let vadd = |o: (u64, u64, u64), tag| {
        let l = Plan::vadd_launch(o, plan.n_params, tag).unwrap();
        ts::pack(&[l], prog_va, ZONE).unwrap()
    };
    let qmd_prog = |zone: &[u8], q: u64| {
        let off = (q - ZONE) as usize;
        qmd_field(
            &zone[off..off + 0x100],
            nvidia_rm570::regs::qmd_v03_00::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER,
        )
    };
    for step in 1..=steps {
        let (zg, qg, cg, tg) = q8_accum_zone(&plan, &opt, step, n, base_g, dyx);
        put_tables(&mut cp, &tg);
        if step == 1 {
            out.after_cut = qg[cg..].iter().map(|&q| qmd_prog(&zg, q)).collect();
        }
        let mut sum = 0.0f64;
        for i in 0..n {
            if n == 1 {
                submit(&mut cp, &mut first, &zg, &qg).unwrap();
            } else if i == 0 {
                let (za, qa, ca, ta) = q8_accum_zone(&plan_acc, &opt, step, n, base_acc, dyx);
                put_tables(&mut cp, &ta);
                let pattern: Vec<u8> = if step == 1 {
                    let p: Vec<u8> = (0..4 * plan.n_params)
                        .map(|k| (k * 37 % 251) as u8)
                        .collect();
                    cp.mem.write(plan.g, &p);
                    p
                } else {
                    Vec::new()
                };
                submit(&mut cp, &mut first, &za, &qa[..ca]).unwrap();
                if step == 1 {
                    let mut now = vec![0u8; 4 * plan.n_params];
                    cp.mem.read(plan.g, &mut now).unwrap();
                    out.g_left_alone = now == pattern;
                }
            } else {
                submit(&mut cp, &mut first, &zg, &qg[..cg]).unwrap();
                let last = i + 1 == n;
                let (vz, vq) = if last {
                    vadd((acc.acc, plan.g, plan.g), "adunare:final")
                } else {
                    vadd((acc.acc, plan.g, acc.acc), "adunare:acc")
                };
                submit(&mut cp, &mut first, &vz, &vq).unwrap();
                if last {
                    submit(&mut cp, &mut first, &zg, &qg[cg..]).unwrap();
                }
            }
            let rows = cp.mem.read_f32s(plan.loss_rows, B * T).unwrap();
            sum += ts::Outcome::mean_loss(&rows) as f64;
        }
        out.losses.push((sum / n as f64) as f32);
        out.norms.push(cp.mem.read_f32s(plan.res, 1).unwrap()[0]);
    }
    out.weights = cp
        .mem
        .read_f32s(plan.w, plan.n_params)
        .unwrap()
        .iter()
        .map(|x| x.to_bits())
        .collect();
    out
}

/// T416 (M8, M9), SIMULARE: the 8-bit step with 2-fold accumulation on the same batch twice = the plain 8-bit step,
/// bit for bit (3 optimizer steps, the norm exactly doubled); after the cut only the optimizer's programs; micro-batch
/// 0 leaves g alone. `-wq` (T368b's chain) and `-wqa` (`finish_wq_dyx`, T368c's).
fn t416_case(dyx: bool) {
    let plain = sim_run_q8_accum(1, 3, dyx);
    let two = sim_run_q8_accum(2, 3, dyx);
    let names: Vec<&str> = plain
        .after_cut
        .iter()
        .map(|&a| {
            let lo = |v: u64| v & 0xffff_ffff;
            if a == lo(prog_va(Prog::Gnorm)) {
                "gnorm"
            } else if a == lo(prog_va(Prog::OptStep)) {
                "opt_step"
            } else if a == lo(prog_va(Prog::MmTrain)) {
                "mm_train"
            } else {
                "ALTUL"
            }
        })
        .collect();
    let differ = two
        .weights
        .iter()
        .zip(&plain.weights)
        .filter(|(a, b)| a != b)
        .count();
    eprintln!(
        "T416 (dyx {dyx}): dupa taietura {names:?}; pierderi {:?} / {:?}; norme {:?} / {:?}; greutati diferite {differ} din {}; g neatins {}",
        two.losses,
        plain.losses,
        two.norms,
        plain.norms,
        plain.weights.len(),
        two.g_left_alone
    );
    assert_eq!(
        names,
        ["gnorm", "gnorm", "mm_train", "opt_step"],
        "M8: dupa taietura doar optimizatorul"
    );
    assert!(two.g_left_alone, "M9: micro-lotul 0 nu atinge g");
    let lb = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(lb(&two.losses), lb(&plain.losses), "pierderile bit cu bit");
    let twice: Vec<f32> = plain.norms.iter().map(|x| 2.0 * x).collect();
    assert_eq!(lb(&two.norms), lb(&twice), "norma exact 2 x");
    assert_eq!(differ, 0, "greutatile bit cu bit");
}

#[test]
fn t416_q8_chain_accumulation() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    t416_case(false);
}

#[test]
fn t416_q8_wqa_chain_accumulation() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    t416_case(true);
}

// ------------------------------------------------------------------ C-170 G3 (b) step 2c (session 390): T417
// The same accumulation probe as T416 on the rest of the 8-bit chain (`sim_run_q8_y`'s: `finish_wq_dyx` →
// `finish_cst` → [`finish_csw` → `finish_lns`] → [`finish_pp`] → [`finish_pmax`] → [`finish_wsu` / `finish_wsf` /
// `finish_rows_w`]), started from `step_mixed_accum`. Predictions M11–M14: `docs/C-170_G3_ADUNAREA_LOTURILOR.md` §7.
// SIMULARE only.

/// Which rewrites go on top of `-wqa -cst`.
struct ChainX {
    /// C-170 G3 (b) 2d: the head on v10 + the f16 head (`-v10 -cap`, the OS's `--pas-q8`) before the 8-bit rewrites.
    head: bool,
    csw: bool,
    lns: bool,
    pp: bool,
    pmax: bool,
    ws: WsLast,
}

/// One packed step of the chain `x` for `n`-fold accumulation, its areas from `base` (avoiding `[HEAP, arena_end)`).
struct Q8XZone {
    zone: Vec<u8>,
    qmds: Vec<u64>,
    /// Index in `qmds` of the first `opt:` launch's QMD.
    cut: usize,
    /// (address, bytes) to write once, before the chain's first use.
    tables: Vec<(u64, Vec<u8>)>,
    /// `-wsf`'s counter area (address, its bytes as written): headers + counters every launch must leave 0 again.
    wsf_counter: Option<(u64, Vec<u8>)>,
    /// End (exclusive) of the chain's areas.
    end: u64,
    /// C-173 F-d 2d (T450): what each QMD runs, when F7 is in (else empty).
    flash_kinds: Vec<nvidia_ga104::flash_step::FlashKind>,
    /// C-210 L-3 (T522): the 8-bit kind of every QMD of `qmds` (for `weights_once`); empty when F7 is in.
    kinds: Vec<Q8Kind>,
}

fn q8x_accum_zone(
    plan: &Plan,
    opt: &AdamW,
    step: u32,
    n: usize,
    base: u64,
    arena_end: u64,
    x: &ChainX,
) -> Q8XZone {
    // C-173 F with accumulation (T453, §24): on a flash plan the flash list, `finish_flash` last + `splice_dsum`
    if plan.flash() {
        let list = plan
            .step_mixed_flash_accum(Recipe::AdamW513, opt, step, scale(), n)
            .unwrap();
        return q8x_zone_of(plan, &list, base, arena_end, x, Some(FlashAt::Last));
    }
    let list = plan
        .step_mixed_accum(Recipe::AdamW513, opt, step, scale(), n)
        .unwrap();
    let list =
        ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(list).unwrap()).unwrap()).unwrap();
    q8x_zone_of(plan, &list, base, arena_end, x, None)
}

/// C-173 F-d 2d (T450): where `finish_flash` goes in the 8-bit chain (§21).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FlashAt {
    /// Right after the packer, before the head and the 8-bit rewrites.
    First,
    /// After everything (the recommended order).
    Last,
}

/// The chain `x` over an already built list (`flash`: F7 rewritten in, at that place, then `splice_dsum`).
fn q8x_zone_of(
    plan: &Plan,
    list: &[MixedLaunch],
    base: u64,
    arena_end: u64,
    x: &ChainX,
    flash: Option<FlashAt>,
) -> Q8XZone {
    q8x_zone_ram(plan, list, base, arena_end, x, flash, None)
}

/// T451: the OS's P3p packing through RAM (as T340), the copy program at `COPY340`.
fn pack_ram451(list: &[MixedLaunch], rv: &nvidia_ga104::batch_ram::ViaRam) -> Packed {
    nvidia_ga104::batch_ram::pack_mixed_fast_via_ram_attn14_tiered_nt_filled(
        list,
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
        P3P,
        COPY340,
        ZONE,
        rv,
    )
    .unwrap()
}

/// C-173 F7 through RAM (T451, §22): [`q8x_zone_of`] with the batch through RAM when `ram` is given (packed by
/// `batch_ram::pack_mixed_fast_via_ram_attn14_tiered_nt_filled`, the copy program at `COPY340`, as T340): the batch
/// copies first (`n_in` of them, before the head's copies), the result copies last. `None` = [`q8x_zone_of`]'s path.
fn q8x_zone_ram(
    plan: &Plan,
    list: &[MixedLaunch],
    base: u64,
    arena_end: u64,
    x: &ChainX,
    flash: Option<FlashAt>,
    ram: Option<&nvidia_ga104::batch_ram::ViaRam>,
) -> Q8XZone {
    let list = list.to_vec();
    let cut = nvidia_ga104::grad_accum::opt_start(&list).unwrap();
    let (zone, qmds, picks) = match ram {
        None => pack_tiered_nt_filled(&list, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap(),
        Some(rv) => pack_ram451(&list, rv),
    };
    let n0 = ram.map_or(0, |rv| rv.copies_in.len());
    let bytes = 4 * plan.n_params as u64;
    let (w, g) = ((plan.w, bytes), (plan.g, bytes));
    let p = qt::plan(&list, w, g, base).unwrap();
    let mut z = zone.clone();
    let mut flash_out = if flash == Some(FlashAt::First) {
        Some(
            nvidia_ga104::flash_step::finish_flash(&mut z, ZONE, &list, &qmds, n0, plan, F7Q)
                .unwrap(),
        )
    } else {
        None
    };
    // the head (OS order, T353 / T388): v10 first, then the f16 head, `xent_h16`, `xent_o16`; the 8-bit rewrites then
    // take v10's QMD list with the head's copies counted among the batch copies
    let f16 = up_mib(p.base + p.bytes);
    let (qb, n_in, after) = if x.head {
        let v = qt::plan_v10_head(&list, &p, w, f16).unwrap();
        let (q1, _) = vs::finish(&mut z, ZONE, &list, &qmds, n0, &picks, &v, V10P).unwrap();
        let first = n0 + v.copies.len();
        let h = vh::plan(&list, &v, up_mib(f16 + v.f16_bytes), true).unwrap();
        let (q2, kh) = vh::finish(&mut z, ZONE, &list, &q1, first, &picks, &h, HP).unwrap();
        // C-183 G2 2c (T430): on a patch plan `eroarea` is `xent_k`, finished by `xent_ko16` (the copy leaves, as
        // with `xent_h16` on tokens, so the 8-bit rewrites get a list of the same shape)
        let q3 = if plan.patch_k() > 0 {
            vko::finish(&mut z, ZONE, &list, &q2, &kh, first, &h, PXKO)
                .unwrap()
                .0
        } else {
            let (q3, _) = vx::finish(&mut z, ZONE, &list, &q2, &kh, first, &h, PXH).unwrap();
            vo16::finish(&mut z, ZONE, &list, &q3, first, &h, PXO).unwrap();
            q3
        };
        (q3, first, up_mib(up_mib(f16 + v.f16_bytes) + h.f16_bytes))
    } else {
        (qmds.clone(), n0, f16)
    };
    let a = p.wq_area(after, w, g).unwrap();
    let d = p.dyx_area(up_mib(a.table + a.bytes), w, g, &a).unwrap();
    let mut av = vec![
        (HEAP, arena_end - HEAP),
        (p.base, p.bytes),
        (f16, after - f16),
        (a.table, a.bytes),
        (d.base, d.bytes),
    ];
    let c = qt::cst_area(&list, up_mib(d.base + d.bytes), &av).unwrap();
    av.push((c.base, c.bytes));
    let mut tables = vec![
        (a.table, a.table_bytes.clone()),
        (d.base, d.table_bytes.clone()),
        (c.base, c.table_bytes.clone()),
    ];
    let out = qt::finish_wq_dyx(
        &mut z, ZONE, &list, &qb, n_in, &picks, &p, Q8P, &a, PWQ, &d, 3,
    )
    .unwrap();
    let out = qt::finish_cst(&mut z, ZONE, &list, &qb, n_in, out, &c, PCST).unwrap();
    let out = if x.csw {
        let s = p
            .csw_area(&list, &d, &c, up_mib(c.base + c.bytes), &av)
            .unwrap();
        tables.push((s.base, s.table_bytes.clone()));
        av.push((s.base, s.bytes));
        let r = qt::finish_csw(&mut z, ZONE, &list, &qb, n_in, out, &p, &d, &c, &s, PCSW).unwrap();
        if x.lns {
            let la = qt::lns_area(&list, &c).unwrap();
            qt::finish_lns(&mut z, ZONE, &list, &qb, n_in, r, &c, &la, PLNS).unwrap()
        } else {
            r
        }
    } else {
        out
    };
    let out = if x.pp {
        qt::finish_pp(&mut z, ZONE, out, Q8P.rs, PPP).unwrap()
    } else {
        out
    };
    let out = if x.pmax {
        let end = av.iter().map(|r| r.0 + r.1).max().unwrap();
        let m = p.pmax_area(&d, up_mib(end), w, g, &av).unwrap();
        tables.push((m.base, m.table_bytes.clone()));
        av.push((m.base, m.bytes));
        qt::finish_pmax(
            &mut z, ZONE, &list, &qb, n_in, out, &p, Q8P, PWQ, &d, &m, PMAXP,
        )
        .unwrap()
    } else {
        out
    };
    let mut wsf_counter = None;
    let (qo, q8_kinds) = match x.ws {
        WsLast::No => out,
        WsLast::U => qt::finish_wsu(&mut z, ZONE, out, [PWQ.wscale, PWSU]).unwrap(),
        WsLast::F => {
            let end = av.iter().map(|r| r.0 + r.1).max().unwrap();
            let f = p.wsf_area(up_mib(end), w, g, &a, Some(&d), &av).unwrap();
            tables.push((f.base, f.counter_bytes.clone()));
            wsf_counter = Some((f.base, f.counter_bytes.clone()));
            av.push((f.base, f.counter_bytes.len() as u64));
            qt::finish_wsf(&mut z, ZONE, out, &f, [PWQ.wmax, PWQ.wscale, PWSF]).unwrap()
        }
        WsLast::Rw => {
            qt::finish_rows_w(&mut z, ZONE, out, [Q8P.ln_fwd_q8, PLNW, Q8P.rows, PROWSW]).unwrap()
        }
    };
    if flash == Some(FlashAt::Last) {
        flash_out = Some(
            nvidia_ga104::flash_step::finish_flash(&mut z, ZONE, &list, &qb, n_in, plan, F7Q)
                .unwrap(),
        );
    }
    let kinds = if flash_out.is_some() {
        Vec::new()
    } else {
        q8_kinds
    };
    let (qo, flash_kinds) = match &flash_out {
        Some(f) => {
            let (q, k) = nvidia_ga104::flash_step::splice_dsum(&qo, f).unwrap();
            (q, k)
        }
        None => (qo, Vec::new()),
    };
    let at = qo
        .iter()
        .position(|&q| q == qmds[n0 + cut])
        .expect("QMD-ul primei lansari opt: lipseste din lant");
    let end = av[1..].iter().map(|r| r.0 + r.1).max().unwrap();
    Q8XZone {
        zone: z,
        qmds: qo,
        cut: at,
        tables,
        wsf_counter,
        end,
        flash_kinds,
        kinds,
    }
}

struct Run8X {
    losses: Vec<f32>,
    norms: Vec<f32>,
    weights: Vec<u32>,
    /// The program of every QMD after the cut (step 1, the chain on g).
    after_cut: Vec<u64>,
    /// M12: g unchanged by micro-batch 0 of step 1.
    g_left_alone: bool,
    /// M14: the chains' areas do not overlap, and `-wsf`'s area is as written (counters 0) after every part that ran.
    apart: bool,
    counter_zero: bool,
}

fn sim_run_q8x_accum(n: usize, steps: u32, x: &ChainX) -> Run8X {
    let (inputs, targets) = batch();
    let plan = plan_mini(&inputs, true);
    let ups = plan.uploads(&initial(), &inputs, &targets).unwrap();
    let mut cp = board_q8_full();
    if x.head {
        add_cap_programs(&mut cp);
    }
    sim_run_q8x_accum_on(&plan, ups, cp, n, steps, x)
}

/// [`sim_run_q8x_accum`] on `plan` (its uploads `ups`, on the board `cp`); C-183 G2 2c (T430): also a patch plan.
fn sim_run_q8x_accum_on(
    plan: &Plan,
    ups: Vec<(u64, Vec<u8>)>,
    mut cp: CommandProcessor,
    n: usize,
    steps: u32,
    x: &ChainX,
) -> Run8X {
    use nvidia_ga104::grad_accum::Accum;
    let params = initial();
    let plan = plan.clone();
    let acc = Accum::new(&plan, n).unwrap();
    for (va, b) in ups {
        cp.mem.write(va, &b);
    }
    for (va, b) in acc.uploads(&plan) {
        cp.mem.write(va, &b);
    }
    for (va, b) in acc.mixed_uploads(&plan, scale()).unwrap() {
        cp.mem.write(va, &b);
    }
    let mut plan_acc = plan.clone();
    plan_acc.g = acc.acc;
    let arena_end = acc.end.max(HEAP + plan.bytes());
    let base_g = up_mib(arena_end);
    let base_acc = base_g + 0x400_0000;
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let mut first = 0x7000u32;
    let mut out = Run8X {
        losses: Vec::new(),
        norms: Vec::new(),
        weights: Vec::new(),
        after_cut: Vec::new(),
        g_left_alone: true,
        apart: true,
        counter_zero: true,
    };
    let vadd = |o: (u64, u64, u64), tag| {
        let l = Plan::vadd_launch(o, plan.n_params, tag).unwrap();
        ts::pack(&[l], prog_va, ZONE).unwrap()
    };
    let qmd_prog = |zone: &[u8], q: u64| {
        let off = (q - ZONE) as usize;
        qmd_field(
            &zone[off..off + 0x100],
            nvidia_rm570::regs::qmd_v03_00::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER,
        )
    };
    let counter_ok = |cp: &CommandProcessor, c: &Option<(u64, Vec<u8>)>| match c {
        None => true,
        Some((va, want)) => {
            let mut v = vec![0u8; want.len()];
            cp.mem.read(*va, &mut v).unwrap();
            &v == want
        }
    };
    let (mut wrote_g, mut wrote_acc) = (false, false);
    for step in 1..=steps {
        let zg = q8x_accum_zone(&plan, &opt, step, n, base_g, arena_end, x);
        if !wrote_g {
            for (va, b) in &zg.tables {
                cp.mem.write(*va, b);
            }
            wrote_g = true;
            out.after_cut = zg.qmds[zg.cut..]
                .iter()
                .map(|&q| qmd_prog(&zg.zone, q))
                .collect();
            out.apart &= zg.end <= base_acc;
        }
        let mut sum = 0.0f64;
        for i in 0..n {
            if n == 1 {
                submit(&mut cp, &mut first, &zg.zone, &zg.qmds).unwrap();
                out.counter_zero &= counter_ok(&cp, &zg.wsf_counter);
            } else if i == 0 {
                let za = q8x_accum_zone(&plan_acc, &opt, step, n, base_acc, arena_end, x);
                if !wrote_acc {
                    for (va, b) in &za.tables {
                        cp.mem.write(*va, b);
                    }
                    wrote_acc = true;
                    out.apart &= za.end <= base_acc + 0x400_0000;
                }
                let pattern: Vec<u8> = if step == 1 {
                    let p: Vec<u8> = (0..4 * plan.n_params)
                        .map(|k| (k * 37 % 251) as u8)
                        .collect();
                    cp.mem.write(plan.g, &p);
                    p
                } else {
                    Vec::new()
                };
                submit(&mut cp, &mut first, &za.zone, &za.qmds[..za.cut]).unwrap();
                out.counter_zero &= counter_ok(&cp, &za.wsf_counter);
                if step == 1 {
                    let mut now = vec![0u8; 4 * plan.n_params];
                    cp.mem.read(plan.g, &mut now).unwrap();
                    out.g_left_alone = now == pattern;
                }
            } else {
                submit(&mut cp, &mut first, &zg.zone, &zg.qmds[..zg.cut]).unwrap();
                out.counter_zero &= counter_ok(&cp, &zg.wsf_counter);
                let last = i + 1 == n;
                let (vz, vq) = if last {
                    vadd((acc.acc, plan.g, plan.g), "adunare:final")
                } else {
                    vadd((acc.acc, plan.g, acc.acc), "adunare:acc")
                };
                submit(&mut cp, &mut first, &vz, &vq).unwrap();
                if last {
                    submit(&mut cp, &mut first, &zg.zone, &zg.qmds[zg.cut..]).unwrap();
                    out.counter_zero &= counter_ok(&cp, &zg.wsf_counter);
                }
            }
            let rows = cp.mem.read_f32s(plan.loss_rows, B * T).unwrap();
            sum += ts::Outcome::mean_loss(&rows) as f64;
        }
        out.losses.push((sum / n as f64) as f32);
        out.norms.push(cp.mem.read_f32s(plan.res, 1).unwrap()[0]);
    }
    out.weights = cp
        .mem
        .read_f32s(plan.w, plan.n_params)
        .unwrap()
        .iter()
        .map(|x| x.to_bits())
        .collect();
    out
}

/// T417 (M11–M14), SIMULARE: the chain `x` with 2-fold accumulation on the same batch twice = the plain step of the
/// same chain, bit for bit (3 optimizer steps, the norm exactly doubled); after the cut only the optimizer; micro-batch
/// 0 leaves g alone; the two chains' areas apart; `-wsf`'s counter back to 0.
fn t417_case(what: &str, x: ChainX) -> Run8X {
    t417_case_with(what, x, &sim_run_q8x_accum)
}

/// [`t417_case`] with the runner `run` (`n`, steps, chain); C-183 G2 2c (T430): the patch plan's runner.
fn t417_case_with(what: &str, x: ChainX, run: &dyn Fn(usize, u32, &ChainX) -> Run8X) -> Run8X {
    let plain = run(1, 3, &x);
    let two = run(2, 3, &x);
    let names: Vec<&str> = plain
        .after_cut
        .iter()
        .map(|&a| {
            let lo = |v: u64| v & 0xffff_ffff;
            if a == lo(prog_va(Prog::Gnorm)) {
                "gnorm"
            } else if a == lo(prog_va(Prog::OptStep)) {
                "opt_step"
            } else if a == lo(prog_va(Prog::MmTrain)) {
                "mm_train"
            } else {
                "ALTUL"
            }
        })
        .collect();
    let differ = two
        .weights
        .iter()
        .zip(&plain.weights)
        .filter(|(a, b)| a != b)
        .count();
    eprintln!(
        "T417 {what}: dupa taietura {names:?}; pierderi {:?} / {:?}; norme {:?} / {:?}; greutati diferite {differ} din {}; g neatins {}; zone separate {}; contor 0 {}",
        two.losses,
        plain.losses,
        two.norms,
        plain.norms,
        plain.weights.len(),
        two.g_left_alone,
        two.apart && plain.apart,
        two.counter_zero && plain.counter_zero
    );
    assert_eq!(
        names,
        ["gnorm", "gnorm", "mm_train", "opt_step"],
        "M11 {what}: dupa taietura doar optimizatorul"
    );
    assert!(two.g_left_alone, "M12 {what}: micro-lotul 0 nu atinge g");
    assert!(two.apart && plain.apart, "M14 {what}: zonele separate");
    assert!(
        two.counter_zero && plain.counter_zero,
        "M14 {what}: contorul -wsf ramane 0"
    );
    let lb = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        lb(&two.losses),
        lb(&plain.losses),
        "M13 {what}: pierderile bit cu bit"
    );
    let twice: Vec<f32> = plain.norms.iter().map(|x| 2.0 * x).collect();
    assert_eq!(lb(&two.norms), lb(&twice), "M13 {what}: norma exact 2 x");
    assert_eq!(differ, 0, "M13 {what}: greutatile bit cu bit");
    plain
}

#[test]
fn t417a_accum_os_default_wqa_cst_pmax() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    t417_case(
        "-wqa -cst -pmax",
        ChainX {
            head: false,
            csw: false,
            lns: false,
            pp: false,
            pmax: true,
            ws: WsLast::No,
        },
    );
}

#[test]
fn t417b_accum_all_options_wsf() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    t417_case(
        "-wqa -cst -csw -lns -pp -wsf",
        ChainX {
            head: false,
            csw: true,
            lns: true,
            pp: true,
            pmax: false,
            ws: WsLast::F,
        },
    );
}

/// `-pmax` refuses pairs already moved by `-csw` / `-wsu` / `-wsf` (the OS treats them as exclusive too): on top of
/// the OS default, only `-pp` stacks.
#[test]
fn t417e_accum_pp_pmax() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    t417_case(
        "-wqa -cst -pp -pmax",
        ChainX {
            head: false,
            csw: false,
            lns: false,
            pp: true,
            pmax: true,
            ws: WsLast::No,
        },
    );
}

#[test]
fn t417c_accum_pmax_wsu() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    t417_case(
        "-wqa -cst -pmax -wsu",
        ChainX {
            head: false,
            csw: false,
            lns: false,
            pp: false,
            pmax: true,
            ws: WsLast::U,
        },
    );
}

#[test]
fn t417d_accum_rows_w() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    t417_case(
        "-wqa -cst -rw",
        ChainX {
            head: false,
            csw: false,
            lns: false,
            pp: false,
            pmax: false,
            ws: WsLast::Rw,
        },
    );
}

// ------------------------------------------------------------------ C-170 G3 (b) step 2d (session 393): T419
// T417's probe with the head (`-v10 -cap`: `plan_v10_head` + `v10_step::finish`, `v10_head`, `xent_h16`, `xent_o16`)
// before the 8-bit rewrites — the OS's production `--pas-q8`. Predictions M15–M19:
// `docs/C-170_G3_ADUNAREA_LOTURILOR.md` §8. SIMULARE only.

/// T419 (M15–M18): [`t417_case`] with the head; the head's programs ran on every micro-batch (3 steps × (1 + 2)
/// micro-batches), `xent_h16` never (`xent_o16` replaces it, as in T353).
fn t419_case(what: &str, mut x: ChainX) -> Run8X {
    x.head = true;
    let ctr = [&RUN_TN, &RUN_NN, &RUN_XO, &RUN_XH];
    let before = ctr.map(|c| c.load(Ordering::SeqCst));
    let plain = t417_case(what, x);
    let after = ctr.map(|c| c.load(Ordering::SeqCst));
    let ran: Vec<usize> = after.iter().zip(before).map(|(a, b)| a - b).collect();
    eprintln!("T419 {what}: tn / nn / xent_o16 / xent_h16 au rulat {ran:?}");
    assert_eq!(
        ran,
        vec![9, 9, 9, 0],
        "T419 {what}: capul pe fiecare micro-lot"
    );
    plain
}

#[test]
fn t419a_accum_head_os_default() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let x = || ChainX {
        head: false,
        csw: false,
        lns: false,
        pp: false,
        pmax: true,
        ws: WsLast::No,
    };
    let with = t419_case("cap + -wqa -cst -pmax", x());
    // M19: the head on v10 gives the same bits as the 8-bit step without it (N = 1)
    let without = sim_run_q8x_accum(1, 3, &x());
    let lb = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let differ = with
        .weights
        .iter()
        .zip(&without.weights)
        .filter(|(a, b)| a != b)
        .count();
    eprintln!(
        "T419a M19: pierderi cu cap {:?} / fara {:?}; norme {:?} / {:?}; greutati diferite {differ} din {}",
        with.losses,
        without.losses,
        with.norms,
        without.norms,
        with.weights.len()
    );
    assert_eq!(lb(&with.losses), lb(&without.losses), "M19: pierderile");
    assert_eq!(differ, 0, "M19: greutatile");
}

#[test]
fn t419b_accum_head_pmax_wsu() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    t419_case(
        "cap + -wqa -cst -pmax -wsu",
        ChainX {
            head: true,
            csw: false,
            lns: false,
            pp: false,
            pmax: true,
            ws: WsLast::U,
        },
    );
}

#[test]
fn t419c_accum_head_all_options_wsf() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    t419_case(
        "cap + -wqa -cst -csw -lns -pp -wsf",
        ChainX {
            head: true,
            csw: true,
            lns: true,
            pp: true,
            pmax: false,
            ws: WsLast::F,
        },
    );
}

// ------------------------------------------------------------------ C-183 G2 part 2a (session 398): T428
// The patch plan on the production chain's plan shape: `Plan::new_patches_tiles3` /
// `Plan::new_patches_resident_tiles3` + the options of `plan_mini`. Predictions T1–T5:
// `docs/C-183_G2_FAZA_PE_BUCATI.md` §5.13 (written before the code). SIMULARE only — nothing here ran on the RTX 3070 Ti.

/// The windows `[B, (T+1)·K]`: with K = 1 exactly the rows of [`batch`] (inputs = the first T, targets = the last T);
/// with K = 4 pseudo-random tokens.
fn patch_windows(k: usize) -> Vec<u32> {
    if k == 1 {
        let mut g = Rng(0x5eed_0000_0000_0253);
        return (0..B * (T + 1))
            .map(|_| (g.next() % MINI.vocab as u64) as u32)
            .collect();
    }
    let mut g = Rng(0x0c18_3a2a_2026_1206);
    (0..B * (T + 1) * k)
        .map(|_| (g.next() % MINI.vocab as u64) as u32)
        .collect()
}

/// `plan_mini`'s options on a patch plan.
fn patch_plan_mini(k: usize, w: &[u32], resident: bool) -> Plan {
    let p = if resident {
        Plan::new_patches_resident_tiles3(MINI, B, T, k, w, HEAP)
    } else {
        Plan::new_patches_tiles3(MINI, B, T, k, w, HEAP)
    }
    .unwrap();
    p.with_colsum_split()
        .with_fused_back()
        .with_fused_gelu()
        .with_fused_gelu_fwd()
        .with_fused_res_fwd()
}

fn board_patch() -> CommandProcessor {
    use gpu_sim::cmdproc::{emb_back_k_on_cpu, emb_fwd_k_on_cpu, xent_k_on_cpu};
    let mut cp = board_q8();
    for p in ts::PROGRAMS_PATCH_EXTRA {
        let code = p.code();
        match p {
            Prog::EmbFwdK => cp.register_program(code, emb_fwd_k_on_cpu),
            Prog::XentK => cp.register_program_with_needs(code, xent_k_on_cpu, XENT_NEEDS),
            Prog::EmbBackK => cp.register_program(code, emb_back_k_on_cpu),
            other => panic!("program neasteptat: {other:?}"),
        };
        cp.mem.write(prog_va(p), code);
    }
    cp
}

fn bits_at(cp: &CommandProcessor, va: u64, n: usize) -> Vec<u32> {
    cp.mem
        .read_f32s(va, n)
        .unwrap()
        .iter()
        .map(|x| x.to_bits())
        .collect()
}

/// After every step: the losses' bits; at the end w, m, v (bits).
struct Run428 {
    losses: Vec<Vec<u32>>,
    w: Vec<u32>,
    m: Vec<u32>,
    v: Vec<u32>,
}

#[derive(Clone, Copy, PartialEq)]
enum Kind428 {
    F32,
    Mixed,
    Q8,
}

/// `steps` steps of `kind` on `plan` (already uploaded by `ups`).
fn run428(plan: &Plan, ups: Vec<(u64, Vec<u8>)>, kind: Kind428, steps: u32) -> Run428 {
    let params = initial();
    let mut cp = board_patch();
    for (va, b) in ups {
        cp.mem.write(va, &b);
    }
    if kind != Kind428::F32 {
        for (va, b) in plan.mixed_uploads(scale()).unwrap() {
            cp.mem.write(va, &b);
        }
    }
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let mut first = 0x7000u32;
    let mut losses = Vec::new();
    for step in 1..=steps {
        if kind == Kind428::F32 {
            let list = plan.step(Recipe::AdamW513, &opt, step).unwrap();
            let (zone, qmds) = ts::pack(&list, prog_va, ZONE).unwrap();
            submit(&mut cp, &mut first, &zone, &qmds)
                .unwrap_or_else(|e| panic!("pasul {step}: {e}"));
        } else {
            let list = plan
                .step_mixed(Recipe::AdamW513, &opt, step, scale())
                .unwrap();
            let list =
                ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(list).unwrap()).unwrap())
                    .unwrap();
            let (zone, qmds, picks) =
                pack_tiered_nt_filled(&list, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
            if kind == Kind428::Q8 {
                let bytes = 4 * plan.n_params as u64;
                let base = up_mib(HEAP + plan.bytes());
                let p = qt::plan(&list, (plan.w, bytes), (plan.g, bytes), base).unwrap();
                let mut z = zone.clone();
                let (qo, _) = qt::finish(&mut z, ZONE, &list, &qmds, 0, &picks, &p, Q8P).unwrap();
                submit(&mut cp, &mut first, &z, &qo)
                    .unwrap_or_else(|e| panic!("pasul {step}: {e}"));
            } else {
                submit(&mut cp, &mut first, &zone, &qmds)
                    .unwrap_or_else(|e| panic!("pasul {step}: {e}"));
            }
        }
        losses.push(bits_at(&cp, plan.loss_rows, B * T));
    }
    Run428 {
        losses,
        w: bits_at(&cp, plan.w, plan.n_params),
        m: bits_at(&cp, plan.m, plan.n_params),
        v: bits_at(&cp, plan.v, plan.n_params),
    }
}

fn token_run428(kind: Kind428) -> Run428 {
    let (inputs, targets) = batch();
    let plan = plan_mini(&inputs, true);
    let ups = plan.uploads(&initial(), &inputs, &targets).unwrap();
    run428(&plan, ups, kind, 3)
}

fn patch_run428(k: usize, kind: Kind428) -> (Plan, Run428) {
    let w = patch_windows(k);
    let plan = patch_plan_mini(k, &w, true);
    let ups = plan.uploads_patches(&initial(), &w).unwrap();
    let r = run428(&plan, ups, kind, 3);
    (plan, r)
}

fn same428(a: &Run428, b: &Run428, what: &str) {
    for (s, (x, y)) in a.losses.iter().zip(&b.losses).enumerate() {
        assert_eq!(x, y, "{what}: pierderile pasului {}", s + 1);
    }
    let differ = |x: &[u32], y: &[u32]| x.iter().zip(y).filter(|(p, q)| p != q).count();
    let (dw, dm, dv) = (differ(&a.w, &b.w), differ(&a.m, &b.m), differ(&a.v, &b.v));
    println!(
        "kt t428/t429 {what}: bit cu bit; greutati diferite {dw}, m {dm}, v {dv} din {} (3 pasi, SIMULARE)",
        a.w.len()
    );
    assert_eq!((dw, dm, dv), (0, 0, 0), "{what}: w, m, v bit cu bit");
}

/// T428a (T1): the arena and the launches; refusals.
#[test]
fn t428a_tiles3_patch_arena_and_launches() {
    let w = patch_windows(4);
    let addrs = |p: &Plan| {
        (
            [
                p.w,
                p.g,
                p.m,
                p.v,
                p.tok,
                p.tgt,
                p.hf,
                p.logits,
                p.dlogits,
                p.loss_rows,
                p.res,
                p.end,
            ],
            p.seg_tok,
            p.seg_pos,
            p.xs.clone(),
        )
    };
    for resident in [false, true] {
        let (simple, tiled) = if resident {
            (
                Plan::new_patches_resident(MINI, B, T, 4, &w, HEAP).unwrap(),
                Plan::new_patches_resident_tiles3(MINI, B, T, 4, &w, HEAP).unwrap(),
            )
        } else {
            (
                Plan::new_patches(MINI, B, T, 4, &w, HEAP).unwrap(),
                Plan::new_patches_tiles3(MINI, B, T, 4, &w, HEAP).unwrap(),
            )
        };
        assert_eq!(
            addrs(&simple),
            addrs(&tiled),
            "T1: aceleasi adrese (rezident {resident})"
        );
        assert_eq!(tiled.programs(), &ts::PROGRAMS_TILES3[..]);
        assert_eq!(tiled.patch_programs(), &ts::PROGRAMS_PATCH_EXTRA[..]);
        assert!(tiled.tiles() && tiled.patch_k() == 4 && tiled.is_resident() == resident);
        let params = initial();
        let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
        let a = simple.step(Recipe::AdamW513, &opt, 1).unwrap();
        let b = tiled.step(Recipe::AdamW513, &opt, 1).unwrap();
        assert_eq!(a.len(), b.len(), "T1: acelasi numar de lansari");
        let mut attn = 0;
        for (x, y) in a.iter().zip(&b) {
            if x.prog == y.prog {
                assert_eq!(
                    (x.cbuf, x.grid, x.tag),
                    (y.cbuf, y.grid, y.tag),
                    "T1: {}",
                    x.tag
                );
            } else {
                attn += 1;
                assert!(
                    matches!(x.prog, Prog::AttnFwd | Prog::AttnBack)
                        && matches!(
                            y.prog,
                            Prog::AttnFwdTile3 | Prog::AttnBackTile0_3 | Prog::AttnBackTile3
                        ),
                    "T1: doar atentia difera ({:?} -> {:?}, {})",
                    x.prog,
                    y.prog,
                    x.tag
                );
                assert_eq!(y.grid, [T.div_ceil(64) as u32, MINI.heads as u32, B as u32]);
            }
        }
        println!(
            "kt t428a rezident {resident}: {} lansari, {attn} pe atentia pe placi (_3), restul identice",
            b.len()
        );
        assert!(attn > 0);
        if resident {
            let w2: Vec<u32> = w.iter().rev().copied().collect();
            let next = tiled.rebatch_patches(&w2).unwrap();
            assert_eq!(
                addrs(&next),
                addrs(&tiled),
                "rebatch_patches: aceleasi adrese"
            );
            assert!(next.tiles() && next.programs() == &ts::PROGRAMS_TILES3[..]);
        }
    }
    // d = 128 > 64: refused, as `new_tiles`.
    let wide = Arch { heads: 1, ..MINI };
    assert!(Plan::new_patches(wide, B, T, 4, &w, HEAP).is_ok());
    assert!(Plan::new_patches_tiles3(wide, B, T, 4, &w, HEAP).is_err());
    assert!(Plan::new_patches_resident_tiles3(wide, B, T, 4, &w, HEAP).is_err());
    // the patch-shape refusals stay
    assert!(Plan::new_patches_tiles3(MINI, B, T, 5, &w, HEAP).is_err());
    assert!(Plan::new_patches_tiles3(MINI, B, T, 4, &w[1..], HEAP).is_err());
}

/// T428b (T2), SIMULARE: K = 1 on the patch plan = the token plan, F32 step, bit for bit.
#[test]
fn t428b_k1_f32_same_bits_as_tokens() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (_, p) = patch_run428(1, Kind428::F32);
    let t = token_run428(Kind428::F32);
    same428(&p, &t, "K = 1 pe bucati = pe simboluri, F32");
}

/// T428c (T3), SIMULARE: K = 1, the mixed step and the base 8-bit step, bit for bit.
#[test]
fn t428c_k1_mixed_and_q8_same_bits_as_tokens() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (_, p) = patch_run428(1, Kind428::Mixed);
    let t = token_run428(Kind428::Mixed);
    same428(&p, &t, "K = 1 pe bucati = pe simboluri, mixt");
    let (_, p) = patch_run428(1, Kind428::Q8);
    let t = token_run428(Kind428::Q8);
    same428(
        &p,
        &t,
        "K = 1 pe bucati = pe simboluri, 8 biti (q8_train::finish)",
    );
}

/// T428d (T4), SIMULARE: K = 4 on the resident tiles3 patch arena against the processor oracle (F32) and the mixed
/// step against the board's F32 step.
#[test]
fn t428d_k4_against_oracle() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let w = patch_windows(4);
    let (plan, f) = patch_run428(4, Kind428::F32);
    let mut params = initial();
    let mut adam = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let pb = train::PatchBatch::new(&w, B, 4).unwrap();
    let mut worst = 0.0f64;
    let mut board_losses = Vec::new();
    for step_rows in &f.losses {
        let (loss, mut g) = train::loss_and_grad_patches(&MINI, &params, &pb).unwrap();
        train::clip_grad_norm(&mut g, 1.0);
        adam.step(&mut params, &g).unwrap();
        let rows: Vec<f32> = step_rows.iter().map(|&x| f32::from_bits(x)).collect();
        let b = ts::Outcome::mean_loss(&rows);
        board_losses.push(b);
        worst = worst.max((b as f64 - loss as f64).abs() / (loss as f64).abs());
    }
    let flat: Vec<f32> = params.iter().flatten().copied().collect();
    let ww =
        f.w.iter()
            .zip(&flat)
            .map(|(a, b)| (f32::from_bits(*a) as f64 - *b as f64).abs())
            .fold(0.0f64, f64::max);
    // Where the largest weight gap sits (tensor, and how many elements are above 1e-4).
    {
        let mut at = 0usize;
        for (t, ten) in MINI.tensors().iter().zip(&params) {
            let (mut worst_t, mut over) = (0.0f64, 0usize);
            for (i, x) in ten.iter().enumerate() {
                let d = (f32::from_bits(f.w[at + i]) as f64 - *x as f64).abs();
                worst_t = worst_t.max(d);
                over += usize::from(d > 1e-4);
            }
            if worst_t > 1e-5 {
                println!(
                    "kt t428d   {}: max {worst_t:.2e}, peste 1e-4: {over} din {}",
                    t.name,
                    ten.len()
                );
            }
            at += ten.len();
        }
    }
    // The same measure on the token plan (`plan_mini`, the same LR): how far AdamW's weights drift from the
    // processor on this model at all (session 398: the K = 4 prediction 1e-4 was the 513 recipe's, lr 5e-5).
    let t = token_run428(Kind428::F32);
    let (inputs, targets) = batch();
    let tb = train::Batch {
        inputs: &inputs,
        targets: &targets,
        batch: B,
        len: T,
    };
    let mut tp = initial();
    let mut tadam = AdamW::new(&tp, LR, 0.9, 0.999, 1e-8, 0.1);
    for _ in 0..3 {
        let (_, mut g) = train::loss_and_grad(&MINI, &tp, &tb).unwrap();
        train::clip_grad_norm(&mut g, 1.0);
        tadam.step(&mut tp, &g).unwrap();
    }
    let tflat: Vec<f32> = tp.iter().flatten().copied().collect();
    let tw =
        t.w.iter()
            .zip(&tflat)
            .map(|(a, b)| (f32::from_bits(*a) as f64 - *b as f64).abs())
            .fold(0.0f64, f64::max);
    let (_, m) = patch_run428(4, Kind428::Mixed);
    let mut worst_mixed = 0.0f64;
    let mut mixed_losses = Vec::new();
    for (ml, &bl) in m.losses.iter().zip(board_losses.iter()).take(3) {
        let rows: Vec<f32> = ml.iter().map(|&x| f32::from_bits(x)).collect();
        let x = ts::Outcome::mean_loss(&rows);
        mixed_losses.push(x);
        worst_mixed = worst_mixed.max((x as f64 - bl as f64).abs() / bl as f64);
    }
    println!(
        "kt t428d K = 4, n = {T}, MINI, arena rezidenta tiles3 ({} MiB): pierderi F32 {board_losses:?} fata de procesor {worst:.2e} rel, greutati dupa 3 pasi {ww:.2e} abs (pe simboluri, acelasi LR: {tw:.2e}); mixt {mixed_losses:?} fata de F32 {worst_mixed:.2e} rel (SIMULARE)",
        plan.bytes() >> 20
    );
    assert!(worst <= 1e-5, "T4 pierderi F32: {worst:e}");
    // The project's AdamW rule is 2 · lr (`TOL_ADAMW_W_ABS` = 2 · 5e-5 for the 513 recipe); here lr = 1e-3.
    assert!(ww <= 2.0 * LR, "T4 greutati: {ww:e}");
    assert!(tw <= 2.0 * LR, "pe simboluri: {tw:e}");
    assert!(worst_mixed <= 1e-3, "T4 mixt: {worst_mixed:e}");
}

// ------------------------------------------------------------------ C-183 G2 part 2b (session 399): T429
// The f16 head on the patch step: `v10_head::plan` on `eroarea` = `xent_k`, then `v10_xent_ko16::finish` (`xent_k` →
// `xent_ko16`, the head's `f16_copy` of `dlogits` out). Predictions U1–U6: `docs/C-183_G2_FAZA_PE_BUCATI.md` §5.15
// (written before the code). SIMULARE only — nothing here ran on the RTX 3070 Ti.

use nvidia_ga104::v10_xent_ko16::{self as vko, KoKind};

const PXKO: u64 = PROGS + 0x1_0000 * 173;
const _: () = assert!(PXKO + 0x1_0000 <= HEAP);

static RUN_XKO: AtomicUsize = AtomicUsize::new(0);

fn c_xko(l: &mut gpu_sim::cmdproc::Launch<'_>) -> gpu_core::error::GpuResult<()> {
    RUN_XKO.fetch_add(1, Ordering::SeqCst);
    gpu_sim::cmdproc::xent_ko16_on_cpu(l)
}

/// [`board_patch`] + the head's programs (`add_cap_programs`) + `xent_ko16` at [`PXKO`].
fn board_patch_head() -> CommandProcessor {
    use nvidia_ga104::xent_ko16 as xko;
    let mut cp = board_patch();
    add_cap_programs(&mut cp);
    cp.register_program_with_needs(xko::XENT_KO16, c_xko, XENT_NEEDS);
    cp.mem.write(PXKO, xko::XENT_KO16);
    cp
}

/// One packed mixed step finished by `v10_step` and, with `head`, by `v10_head` + (`xent_h16`, `xent_o16`) on tokens
/// or `xent_ko16` on patches. Returns the zone, the QMDs to send and the profile's launch count.
fn zone429(plan: &Plan, opt: &AdamW, step: u32, head: bool) -> (Vec<u8>, Vec<u64>, usize) {
    let list = plan
        .step_mixed(Recipe::AdamW513, opt, step, scale())
        .unwrap();
    let list =
        ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(list).unwrap()).unwrap()).unwrap();
    let (mut zone, qmds, picks) =
        pack_tiered_nt_filled(&list, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
    let w = (plan.w, 4 * plan.n_params as u64);
    let base = up_mib(HEAP + plan.bytes());
    let v = vs::plan(&list, w, base, vs::narrow_os535).unwrap();
    let (q, kv) = vs::finish(&mut zone, ZONE, &list, &qmds, 0, &picks, &v, V10P).unwrap();
    let prof = nvidia_ga104::train_profile::StepProfile::from_mixed(&list, &picks)
        .unwrap()
        .with_v10(&kv)
        .unwrap();
    if !head {
        let n = prof.launches();
        return (zone, q, n);
    }
    let h = vh::plan(&list, &v, up_mib(base + v.f16_bytes), true).unwrap();
    let first = q.len() - list.len();
    let (q2, kh) = vh::finish(&mut zone, ZONE, &list, &q, first, &picks, &h, HP).unwrap();
    let prof = prof.with_v10_head(&kh).unwrap();
    if plan.patch_k() > 0 {
        let (q3, kk) = vko::finish(&mut zone, ZONE, &list, &q2, &kh, first, &h, PXKO).unwrap();
        let prof = prof.with_v10_xent_ko16(&kk).unwrap();
        (zone, q3, prof.launches())
    } else {
        let (q3, kx) = vx::finish(&mut zone, ZONE, &list, &q2, &kh, first, &h, PXH).unwrap();
        let ko = vo16::finish(&mut zone, ZONE, &list, &q3, first, &h, PXO).unwrap();
        let prof = prof
            .with_v10_xent16(&kx)
            .unwrap()
            .with_v10_xent_o16(&ko)
            .unwrap();
        (zone, q3, prof.launches())
    }
}

/// 3 steps of [`zone429`] on `plan` (uploaded by `ups`); with `poison`, `dlogits` f32 is filled with NaN first. Returns
/// the run, whether `dlogits` is still all NaN at the end, and the launches sent per step.
fn run429(
    plan: &Plan,
    ups: Vec<(u64, Vec<u8>)>,
    head: bool,
    poison: bool,
) -> (Run428, bool, usize) {
    let params = initial();
    let mut cp = board_patch_head();
    for (va, b) in ups {
        cp.mem.write(va, &b);
    }
    for (va, b) in plan.mixed_uploads(scale()).unwrap() {
        cp.mem.write(va, &b);
    }
    let nd = B * T * MINI.vocab;
    if poison {
        let nan: Vec<u8> = (0..nd).flat_map(|_| 0x7fc0_0000u32.to_le_bytes()).collect();
        cp.mem.write(plan.dlogits, &nan);
    }
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let mut first = 0x7000u32;
    let mut losses = Vec::new();
    let mut sent = 0;
    for step in 1..=3 {
        let (zone, q, n) = zone429(plan, &opt, step, head);
        assert_eq!(n, q.len(), "U5: profilul = QMD-urile trimise");
        sent = q.len();
        submit(&mut cp, &mut first, &zone, &q).unwrap_or_else(|e| panic!("pasul {step}: {e}"));
        losses.push(bits_at(&cp, plan.loss_rows, B * T));
    }
    let still_nan = poison
        && bits_at(&cp, plan.dlogits, nd)
            .iter()
            .all(|&b| b == 0x7fc0_0000);
    (
        Run428 {
            losses,
            w: bits_at(&cp, plan.w, plan.n_params),
            m: bits_at(&cp, plan.m, plan.n_params),
            v: bits_at(&cp, plan.v, plan.n_params),
        },
        still_nan,
        sent,
    )
}

/// T429a (U1, U2, U5), CALCUL: the head plan on the patch list = the token one (same indices, same shapes); the
/// refusals leave the zone as it was.
#[test]
fn t429a_head_plan_on_xent_k_and_refusals() {
    let params = initial();
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let (inputs, _) = batch();
    let tp = plan_mini(&inputs, true);
    let wnd = patch_windows(4);
    let pp = patch_plan_mini(4, &wnd, true);
    let prep = |plan: &Plan| {
        let list = plan.step_mixed(Recipe::AdamW513, &opt, 1, scale()).unwrap();
        let list =
            ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(list).unwrap()).unwrap())
                .unwrap();
        let (mut zone, qmds, picks) =
            pack_tiered_nt_filled(&list, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
        let w = (plan.w, 4 * plan.n_params as u64);
        let base = up_mib(HEAP + plan.bytes());
        let v = vs::plan(&list, w, base, vs::narrow_os535).unwrap();
        let (q, _) = vs::finish(&mut zone, ZONE, &list, &qmds, 0, &picks, &v, V10P).unwrap();
        let hb = up_mib(base + v.f16_bytes);
        let h = vh::plan(&list, &v, hb, true).unwrap();
        let h1 = vh::plan(&list, &v, hb, false).unwrap();
        let first = q.len() - list.len();
        let (q2, kh) = vh::finish(&mut zone, ZONE, &list, &q, first, &picks, &h, HP).unwrap();
        (list, zone, q2, kh, first, h, h1)
    };
    let (tl, tz, tq, tk, tf, th, _) = prep(&tp);
    let (pl, pz, pq, pk, pf, ph, ph1) = prep(&pp);
    // U1
    let shape = |h: &vh::HeadPlan| {
        h.jobs
            .iter()
            .map(|j| {
                (
                    j.index,
                    j.prog.name,
                    j.args.m,
                    j.args.n,
                    j.args.k,
                    j.args.flags,
                )
            })
            .collect::<Vec<_>>()
    };
    assert!(matches!(&pl[ph.xent], MixedLaunch::Std(x) if x.prog == Prog::XentK));
    assert!(matches!(&tl[th.xent], MixedLaunch::Std(x) if x.prog == Prog::Xent));
    assert_eq!(ph.xent, th.xent, "U1: acelasi index al erorii");
    assert_eq!(shape(&ph), shape(&th), "U1: aceleasi lucrari");
    assert_eq!(
        ph.copy.n as usize,
        B * T * MINI.vocab,
        "U1: copia n = B n V"
    );
    assert_eq!(ph.f16_bytes, 4 << 20, "U1: 4 MiB");
    assert_eq!(
        (pq.len(), pf),
        (tq.len(), tf),
        "U1: aceeasi lungime a listei"
    );
    // U2: the token rewrites refuse the patch plan, the patch rewrite refuses the token plan; zone untouched.
    let mut z = pz.clone();
    assert!(vx::finish(&mut z, ZONE, &pl, &pq, &pk, pf, &ph, PXH).is_err());
    assert!(vo16::finish(&mut z, ZONE, &pl, &pq, pf, &ph, PXO).is_err());
    assert!(vko::finish(&mut z, ZONE, &pl, &pq, &pk, pf, &ph1, PXKO).is_err());
    assert!(vko::finish(&mut z, ZONE, &pl, &pq, &pk, pf, &ph, 0).is_err());
    assert!(vko::finish(&mut z, ZONE, &pl, &pq, &pk, pf, &ph, PXKO + 0x80).is_err());
    let mut moved = pk.clone();
    let ci = pf + ph.xent + 1;
    moved.swap(ci, ci + 1);
    assert!(vko::finish(&mut z, ZONE, &pl, &pq, &moved, pf, &ph, PXKO).is_err());
    assert_eq!(z, pz, "U2: zona pe bucati neatinsa");
    let mut z = tz.clone();
    assert!(vko::finish(&mut z, ZONE, &tl, &tq, &tk, tf, &th, PXKO).is_err());
    assert_eq!(z, tz, "U2: zona pe simboluri neatinsa");
    // and the accepted one: the copy out, eroarea on xent_ko16
    let mut z = pz.clone();
    let (q3, kk) = vko::finish(&mut z, ZONE, &pl, &pq, &pk, pf, &ph, PXKO).unwrap();
    assert_eq!(q3.len(), pq.len() - 1);
    assert_eq!(kk[ci], KoKind::Dropped);
    assert_eq!(kk[ci - 1], KoKind::XentKo16);
    assert_eq!(kk.iter().filter(|k| **k != KoKind::Same).count(), 2);
    let xq = &z[(pq[ci - 1] - ZONE) as usize..][..0x100];
    assert_eq!(
        qmd_field(
            xq,
            nvidia_rm570::regs::qmd_v03_00::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER
        ),
        PXKO & 0xffff_ffff
    );
    let changed = (0..z.len()).filter(|i| z[*i] != pz[*i]).count();
    println!(
        "kt t429a U1/U2/U5 CALCUL: eroarea xent_k la indexul {} (= pe simboluri), lucrarile {:?}, copia dY {} MiB; {} QMD-uri pe pas cu cap (pe simboluri {}); {changed} octeti schimbati de xent_ko16",
        ph.xent,
        shape(&ph),
        ph.f16_bytes >> 20,
        q3.len(),
        tq.len() - 1
    );
}

/// T429b (U3), SIMULARE: K = 1, the patch step with the f16 head on `xent_ko16` = the token step with the f16 head on
/// `xent_h16` + `xent_o16`, bit for bit, 3 steps.
#[test]
fn t429b_k1_head_same_bits_as_tokens() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (inputs, targets) = batch();
    let tp = plan_mini(&inputs, true);
    let tups = tp.uploads(&initial(), &inputs, &targets).unwrap();
    let wnd = patch_windows(1);
    let pp = patch_plan_mini(1, &wnd, true);
    let pups = pp.uploads_patches(&initial(), &wnd).unwrap();
    let before = RUN_XKO.load(Ordering::SeqCst);
    let (p, p_nan, p_sent) = run429(&pp, pups, true, true);
    let ran = RUN_XKO.load(Ordering::SeqCst) - before;
    let (t, _, t_sent) = run429(&tp, tups, true, false);
    assert_eq!(ran, 3, "U3: xent_ko16 o data pe pas");
    assert!(p_nan, "U3: dlogits f32 nescris pe bucati");
    assert_eq!(p_sent, t_sent, "U3: acelasi numar de lansari");
    same428(
        &p,
        &t,
        "K = 1 cap f16 pe bucati (xent_ko16) = pe simboluri (xent_h16 + xent_o16)",
    );
}

/// T429c (U4), SIMULARE: K = 4, the patch step with the f16 head = the same patch step on v10 without the head, bit
/// for bit, 3 steps; `dlogits` f32 stays NaN.
#[test]
fn t429c_k4_head_same_bits_as_without() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let wnd = patch_windows(4);
    let pp = patch_plan_mini(4, &wnd, true);
    let ups = || pp.uploads_patches(&initial(), &wnd).unwrap();
    let (with, nan, sent_with) = run429(&pp, ups(), true, true);
    let (without, _, sent_without) = run429(&pp, ups(), false, true);
    assert!(nan, "U4: dlogits f32 ramane NaN");
    // the head adds nothing to the launches: the copy came in with v10_head and left with xent_ko16
    assert_eq!(sent_with, sent_without, "U4: aceleasi lansari pe pas");
    same428(&with, &without, "K = 4, cap f16 fata de fara cap");
}

// ------------------------------------------------------------------ C-183 G2 part 2c (session 400): T430
// The OS's whole production chain (`-v10 -cap -wqa -cst -pmax`, T419's) on the patch step: T417 / T419's probe on the
// resident tiles3 patch plan, the head finished by `xent_ko16`. Predictions V1–V6: `docs/C-183_G2_FAZA_PE_BUCATI.md`
// §5.17 (written before the code). SIMULARE only — nothing here ran on the RTX 3070 Ti.

/// [`board_q8_full`] + the three patch programs + the head's programs + `xent_ko16`.
fn board_q8_full_patch_head() -> CommandProcessor {
    use gpu_sim::cmdproc::{emb_back_k_on_cpu, emb_fwd_k_on_cpu, xent_k_on_cpu};
    use nvidia_ga104::xent_ko16 as xko;
    let mut cp = board_q8_full();
    for p in ts::PROGRAMS_PATCH_EXTRA {
        let code = p.code();
        match p {
            Prog::EmbFwdK => cp.register_program(code, emb_fwd_k_on_cpu),
            Prog::XentK => cp.register_program_with_needs(code, xent_k_on_cpu, XENT_NEEDS),
            Prog::EmbBackK => cp.register_program(code, emb_back_k_on_cpu),
            other => panic!("program neasteptat: {other:?}"),
        };
        cp.mem.write(prog_va(p), code);
    }
    add_cap_programs(&mut cp);
    cp.register_program_with_needs(xko::XENT_KO16, c_xko, XENT_NEEDS);
    cp.mem.write(PXKO, xko::XENT_KO16);
    cp
}

/// The runner of T417 / T419's probe on the resident tiles3 patch plan with `k` targets.
fn patch_runner(k: usize) -> impl Fn(usize, u32, &ChainX) -> Run8X {
    move |n, steps, x| {
        let wnd = patch_windows(k);
        let plan = patch_plan_mini(k, &wnd, true);
        let ups = plan.uploads_patches(&initial(), &wnd).unwrap();
        sim_run_q8x_accum_on(&plan, ups, board_q8_full_patch_head(), n, steps, x)
    }
}

fn os_chain(head: bool) -> ChainX {
    ChainX {
        head,
        csw: false,
        lns: false,
        pp: false,
        pmax: true,
        ws: WsLast::No,
    }
}

fn same430(a: &Run8X, b: &Run8X, what: &str) {
    let lb = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let differ = a
        .weights
        .iter()
        .zip(&b.weights)
        .filter(|(p, q)| p != q)
        .count();
    println!(
        "kt t430 {what}: pierderi {:?} / {:?}; norme {:?} / {:?}; greutati diferite {differ} din {} (3 pasi, SIMULARE)",
        a.losses,
        b.losses,
        a.norms,
        b.norms,
        a.weights.len()
    );
    assert_eq!(lb(&a.losses), lb(&b.losses), "{what}: pierderile");
    assert_eq!(lb(&a.norms), lb(&b.norms), "{what}: normele");
    assert_eq!(differ, 0, "{what}: greutatile");
}

/// T430 (V3, V4): T419's probe on the patch plan: the accumulation of 2 = the plain step, and the head's programs ran
/// on every micro-batch (`xent_ko16` instead of `xent_h16` / `xent_o16`).
fn t430_case(what: &str, k: usize, mut x: ChainX) -> Run8X {
    x.head = true;
    let ctr = [&RUN_TN, &RUN_NN, &RUN_XO, &RUN_XH, &RUN_XKO];
    let before = ctr.map(|c| c.load(Ordering::SeqCst));
    let plain = t417_case_with(what, x, &patch_runner(k));
    let after = ctr.map(|c| c.load(Ordering::SeqCst));
    let ran: Vec<usize> = after.iter().zip(before).map(|(a, b)| a - b).collect();
    println!("kt t430 {what}: tn / nn / xent_o16 / xent_h16 / xent_ko16 au rulat {ran:?}");
    assert_eq!(
        ran,
        vec![9, 9, 0, 0, 9],
        "V4 {what}: capul pe fiecare micro-lot, pe xent_ko16"
    );
    plain
}

/// T430a (V1), SIMULARE: K = 1, the OS's chain on the patch plan = the same chain on tokens (T419a's), bit for bit.
#[test]
fn t430a_k1_os_chain_same_bits_as_tokens() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let before = RUN_XKO.load(Ordering::SeqCst);
    let p = patch_runner(1)(1, 3, &os_chain(true));
    assert_eq!(
        RUN_XKO.load(Ordering::SeqCst) - before,
        3,
        "V1: xent_ko16 o data pe pas"
    );
    let t = sim_run_q8x_accum(1, 3, &os_chain(true));
    same430(
        &p,
        &t,
        "V1 K = 1 cap + -wqa -cst -pmax pe bucati = pe simboluri",
    );
}

/// T430b (V2, V3, V4), SIMULARE: K = 4, the OS's chain: the accumulation of 2 = the plain step, and with the head =
/// without it (M19 on patches), bit for bit.
#[test]
fn t430b_k4_os_chain_accum_and_head() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let with = t430_case("V3 K = 4 cap + -wqa -cst -pmax", 4, os_chain(true));
    let without = patch_runner(4)(1, 3, &os_chain(false));
    same430(
        &with,
        &without,
        "V2 K = 4 cu cap = fara cap (M19 pe bucati)",
    );
}

/// T430c (V5), SIMULARE: K = 4 with every option (`-wqa -cst -csw -lns -pp -wsf`).
#[test]
fn t430c_k4_all_options_wsf() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let x = |head| ChainX {
        head,
        csw: true,
        lns: true,
        pp: true,
        pmax: false,
        ws: WsLast::F,
    };
    let with = t430_case("V5 K = 4 cap + -wqa -cst -csw -lns -pp -wsf", 4, x(true));
    let without = patch_runner(4)(1, 3, &x(false));
    same430(
        &with,
        &without,
        "V5 K = 4 toate optiunile, cu cap = fara cap",
    );
}

// ------------------------------------------------------------------ C-183 G2 part 2d (session 400): T431
// The switch patches → tokens **on the board**: w, g, m, v sit at the same addresses in both plans (`build_cap` lays
// them out first), so at the switch the CPU writes the token plan's uploads without w, g, m, v (+ 1/S and the token
// chain's tables) and the step number goes on. Predictions W1–W5: `docs/C-183_G2_FAZA_PE_BUCATI.md` §5.19 (written
// before the code). SIMULARE only — nothing here ran on the RTX 3070 Ti.

/// The token plan's uploads without w, g, m, v: what the CPU writes at the switch.
fn switch_uploads(tp: &Plan, inputs: &[u32], targets: &[u32]) -> Vec<(u64, Vec<u8>)> {
    let state = [tp.w, tp.g, tp.m, tp.v];
    let ups = tp.uploads(&initial(), inputs, targets).unwrap();
    let n = ups.len();
    let kept: Vec<_> = ups
        .into_iter()
        .filter(|(va, _)| !state.contains(va))
        .collect();
    assert_eq!(kept.len() + 4, n, "w, g, m, v in uploads, o data fiecare");
    kept
}

/// The patch plan (K = 4, resident tiles3) and the token plan (`plan_mini`) on the same base; the common end of the
/// two arenas (the chains' areas go after it).
fn plans431() -> (Plan, Vec<u32>, Plan, Vec<u32>, Vec<u32>, u64) {
    let wnd = patch_windows(4);
    let pp = patch_plan_mini(4, &wnd, true);
    let (inputs, targets) = batch();
    let tp = plan_mini(&inputs, true);
    let end = HEAP + pp.bytes().max(tp.bytes());
    (pp, wnd, tp, inputs, targets, end)
}

/// Steps `steps` of the OS's chain `x` (N = 1) on `plan`; the chain's tables written before its first step.
fn os_steps431(
    cp: &mut CommandProcessor,
    first: &mut u32,
    plan: &Plan,
    x: &ChainX,
    steps: core::ops::RangeInclusive<u32>,
    arena_end: u64,
    losses: &mut Vec<Vec<u32>>,
) {
    let opt = AdamW::new(&initial(), LR, 0.9, 0.999, 1e-8, 0.1);
    for (va, b) in plan.mixed_uploads(scale()).unwrap() {
        cp.mem.write(va, &b);
    }
    let start = *steps.start();
    for step in steps {
        let z = q8x_accum_zone(plan, &opt, step, 1, up_mib(arena_end), arena_end, x);
        if step == start {
            for (va, b) in &z.tables {
                cp.mem.write(*va, b);
            }
        }
        submit(cp, first, &z.zone, &z.qmds).unwrap_or_else(|e| panic!("pasul {step}: {e}"));
        losses.push(bits_at(cp, plan.loss_rows, B * T));
    }
}

/// T431a (W1), CALCUL: w, g, m, v at the same addresses in the patch plan and the token plan from the same base.
#[test]
fn t431a_state_at_same_addresses() {
    let (pp, _, tp, _, _, _) = plans431();
    let st = |p: &Plan| (p.w, p.g, p.m, p.v);
    assert_eq!(st(&pp), st(&tp), "W1: MINI, n = T = 64");
    // the #513 shape: lot 6, the patch phase n = 128 (K = 4) against the token phase T = 512
    let mut g = Rng(0x513_0000_2026_1206);
    let mut toks = |n: usize| -> Vec<u32> {
        (0..n)
            .map(|_| (g.next() % train::M513.vocab as u64) as u32)
            .collect()
    };
    let w513 = toks(6 * 129 * 4);
    let i513 = toks(6 * 512);
    let p513 = Plan::new_patches_resident_tiles3(train::M513, 6, 128, 4, &w513, HEAP).unwrap();
    let t513 = Plan::new_tiles3(train::M513, 6, 512, &i513, HEAP).unwrap();
    assert_eq!(st(&p513), st(&t513), "W1: #513, n = 128 fata de T = 512");
    println!(
        "kt t431a W1 CALCUL: w, g, m, v la aceleasi adrese (MINI n = T = 64; #513 n = 128, K = 4 fata de T = 512); arenele #513 {} / {} MiB",
        p513.bytes() >> 20,
        t513.bytes() >> 20
    );
}

/// T431b (W2), SIMULARE: the OS's chain, 3 patch steps + 3 token steps on the same board (the switch writes no w, g,
/// m, v) = a fresh board given w, m, v after step 3, bit for bit.
#[test]
fn t431b_os_chain_switch_on_board() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (pp, wnd, tp, inputs, targets, end) = plans431();
    let x = os_chain(true);
    // the same board through both phases
    let mut cp = board_q8_full_patch_head();
    let mut first = 0x7000u32;
    let mut la = Vec::new();
    for (va, b) in pp.uploads_patches(&initial(), &wnd).unwrap() {
        cp.mem.write(va, &b);
    }
    os_steps431(&mut cp, &mut first, &pp, &x, 1..=3, end, &mut la);
    let snap = [pp.w, pp.m, pp.v].map(|va| bits_at(&cp, va, pp.n_params));
    for (va, b) in switch_uploads(&tp, &inputs, &targets) {
        cp.mem.write(va, &b);
    }
    os_steps431(&mut cp, &mut first, &tp, &x, 4..=6, end, &mut la);
    let a = Run428 {
        losses: la[3..].to_vec(),
        w: bits_at(&cp, tp.w, tp.n_params),
        m: bits_at(&cp, tp.m, tp.n_params),
        v: bits_at(&cp, tp.v, tp.n_params),
    };
    // a fresh board, the token plan's uploads, then w, m, v of step 3
    let mut cb = board_q8_full_patch_head();
    let mut fb = 0x7000u32;
    let mut lb = Vec::new();
    for (va, b) in tp.uploads(&initial(), &inputs, &targets).unwrap() {
        cb.mem.write(va, &b);
    }
    for (va, s) in [tp.w, tp.m, tp.v].iter().zip(&snap) {
        let bytes: Vec<u8> = s.iter().flat_map(|x| x.to_le_bytes()).collect();
        cb.mem.write(*va, &bytes);
    }
    os_steps431(&mut cb, &mut fb, &tp, &x, 4..=6, end, &mut lb);
    let b = Run428 {
        losses: lb,
        w: bits_at(&cb, tp.w, tp.n_params),
        m: bits_at(&cb, tp.m, tp.n_params),
        v: bits_at(&cb, tp.v, tp.n_params),
    };
    let mean = |r: &[Vec<u32>]| {
        r.iter()
            .map(|s| {
                ts::Outcome::mean_loss(&s.iter().map(|x| f32::from_bits(*x)).collect::<Vec<_>>())
            })
            .collect::<Vec<_>>()
    };
    println!(
        "kt t431b W2 pierderi pe bucati {:?}, pe simboluri dupa trecere {:?}",
        mean(&la[..3]),
        mean(&a.losses)
    );
    same428(
        &a,
        &b,
        "W2 lantul OS: trecerea pe aceeasi placa = placa noua cu w, m, v",
    );
}

/// T431c (W3, W4), SIMULARE: the F32 step through the same switch against the processor oracle (the same AdamW), and
/// the witness with AdamW restarted at step 4.
#[test]
fn t431c_f32_switch_against_oracle() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (pp, wnd, tp, inputs, targets, _) = plans431();
    let mut cp = board_patch();
    let mut first = 0x7000u32;
    for (va, b) in pp.uploads_patches(&initial(), &wnd).unwrap() {
        cp.mem.write(va, &b);
    }
    let opt = AdamW::new(&initial(), LR, 0.9, 0.999, 1e-8, 0.1);
    let mut board = Vec::new();
    for step in 1..=6u32 {
        let plan = if step <= 3 { &pp } else { &tp };
        if step == 4 {
            for (va, b) in switch_uploads(&tp, &inputs, &targets) {
                cp.mem.write(va, &b);
            }
        }
        let list = plan.step(Recipe::AdamW513, &opt, step).unwrap();
        let (zone, qmds) = ts::pack(&list, prog_va, ZONE).unwrap();
        submit(&mut cp, &mut first, &zone, &qmds).unwrap_or_else(|e| panic!("pasul {step}: {e}"));
        let rows = cp.mem.read_f32s(plan.loss_rows, B * T).unwrap();
        board.push(ts::Outcome::mean_loss(&rows));
    }
    // the oracle: the same AdamW through both phases; the witness restarts it at step 4
    let pb = train::PatchBatch::new(&wnd, B, 4).unwrap();
    let tb = train::Batch {
        inputs: &inputs,
        targets: &targets,
        batch: B,
        len: T,
    };
    let mut params = initial();
    let mut adam = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let mut oracle = Vec::new();
    for _ in 0..3 {
        let (loss, mut g) = train::loss_and_grad_patches(&MINI, &params, &pb).unwrap();
        train::clip_grad_norm(&mut g, 1.0);
        adam.step(&mut params, &g).unwrap();
        oracle.push(loss);
    }
    let mut rp = params.clone();
    let mut radam = AdamW::new(&rp, LR, 0.9, 0.999, 1e-8, 0.1);
    for _ in 0..3 {
        let (loss, mut g) = train::loss_and_grad(&MINI, &params, &tb).unwrap();
        train::clip_grad_norm(&mut g, 1.0);
        adam.step(&mut params, &g).unwrap();
        oracle.push(loss);
        let (_, mut g) = train::loss_and_grad(&MINI, &rp, &tb).unwrap();
        train::clip_grad_norm(&mut g, 1.0);
        radam.step(&mut rp, &g).unwrap();
    }
    let rel = board
        .iter()
        .zip(&oracle)
        .map(|(b, o)| ((*b as f64 - *o as f64) / *o as f64).abs())
        .fold(0.0f64, f64::max);
    let gap = |va: u64, want: &[Vec<f32>]| {
        bits_at(&cp, va, tp.n_params)
            .iter()
            .zip(want.iter().flatten())
            .map(|(a, b)| (f32::from_bits(*a) as f64 - *b as f64).abs())
            .fold(0.0f64, f64::max)
    };
    let ww = gap(tp.w, &params);
    let mm = gap(tp.m, &adam.m);
    let mm_restart = gap(tp.m, &radam.m);
    println!(
        "kt t431c W3/W4 F32: pierderi placa {board:?} / procesor {oracle:?}, {rel:.2e} rel; greutati {ww:.2e} abs; m fata de AdamW nerepornit {mm:.2e}, fata de repornit {mm_restart:.2e} (SIMULARE)"
    );
    assert!(rel <= 1e-5, "W3 pierderi: {rel:e}");
    assert!(ww <= 2.0 * LR, "W3 greutati: {ww:e}");
    assert!(
        mm_restart >= 10.0 * mm,
        "W4 martorul: {mm_restart:e} / {mm:e}"
    );
}

// ------------------------------------------------------------------ C-198 step 1.9 (session 469): T485f
// The patch phase's batch through RAM, on the second batch slot, in the OS's 8-bit chain. Prediction Z6:
// `docs/C-198_1.9_BUCATI_PRIN_RAM.md` (written before the code). SIMULARE only — nothing here ran on the RTX 3070 Ti.

/// T485f (Z6), SIMULARE: K = 4, `cap + -wqa -cst -pmax`, 3 steps on 3 different batches: two slots and the batch and
/// results through RAM = one slot with the batch written straight into the arena, bit for bit.
#[test]
fn t485f_os_chain_patch_batch_through_ram_on_two_slots() {
    use nvidia_ga104::batch_ram as br;
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let w0 = patch_windows(4);
    let data: Vec<Vec<u32>> = (0..3u32)
        .map(|i| {
            w0.iter()
                .map(|t| (t * (i + 1) + 13 * i) % MINI.vocab as u32)
                .collect()
        })
        .collect();
    let x = os_chain(true);
    let opt = AdamW::new(&initial(), LR, 0.9, 0.999, 1e-8, 0.1);
    let run = |ram: bool| {
        let one = patch_plan_mini(4, &data[0], true);
        let two = one.clone().with_batch_slots_patches().unwrap();
        // the same chain areas in both runs: after the two-slot arena
        let end = HEAP + two.bytes();
        let plan0 = if ram { two } else { one };
        let mut cp = board_q8_full_patch_head();
        cp.register_program(transfer::COPY_B128, gpu_sim::cmdproc::copy_b128_on_cpu);
        cp.mem.write(COPY340, transfer::COPY_B128);
        for (va, b) in plan0.uploads_patches(&initial(), &data[0]).unwrap() {
            cp.mem.write(va, &b);
        }
        for (va, b) in plan0.mixed_uploads(scale()).unwrap() {
            cp.mem.write(va, &b);
        }
        if ram {
            for (va, b) in plan0.batch_uploads_patches(&data[0]).unwrap() {
                cp.mem.write(va, &vec![0u8; b.len()]);
            }
            let s1 = plan0.slot(1).unwrap();
            for (va, b) in s1.slot_uploads() {
                cp.mem.write(va, &b);
            }
            for (va, b) in s1.mixed_uploads(scale()).unwrap() {
                cp.mem.write(va, &b);
            }
        }
        let mut first = 0x7000u32;
        let (mut losses, mut norms) = (Vec::new(), Vec::new());
        for (k, w) in data.iter().enumerate() {
            let base = if ram {
                plan0.slot(k % 2).unwrap()
            } else {
                plan0.clone()
            };
            let plan = base.rebatch_patches(w).unwrap();
            let rv = ram.then(|| br::via_ram_patches(&plan, w, STAGE340).unwrap());
            match &rv {
                Some(v) => cp.mem.write(STAGE340, &v.staging),
                None => {
                    for (va, b) in plan.batch_uploads_patches(w).unwrap() {
                        cp.mem.write(va, &b);
                    }
                }
            }
            let list = plan
                .step_mixed(Recipe::AdamW513, &opt, k as u32 + 1, scale())
                .unwrap();
            let list =
                ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(list).unwrap()).unwrap())
                    .unwrap();
            let z = q8x_zone_ram(&plan, &list, up_mib(end), end, &x, None, rv.as_ref());
            if k == 0 {
                for (va, b) in &z.tables {
                    cp.mem.write(*va, b);
                }
            }
            submit(&mut cp, &mut first, &z.zone, &z.qmds)
                .unwrap_or_else(|e| panic!("pasul {}: {e}", k + 1));
            let (rows, norm) = match &rv {
                Some(v) => {
                    let mut b = vec![0u8; v.staging.len()];
                    cp.mem.read(STAGE340, &mut b).unwrap();
                    br::results(&b, v).unwrap()
                }
                None => (
                    cp.mem.read_f32s(plan.loss_rows, B * T).unwrap(),
                    cp.mem.read_f32s(plan.res, 1).unwrap()[0],
                ),
            };
            losses.push(ts::Outcome::mean_loss(&rows));
            norms.push(norm);
        }
        let bits = [plan0.w, plan0.m, plan0.v].map(|va| bits_at(&cp, va, plan0.n_params));
        (losses, norms, bits)
    };
    let (a, b) = (run(false), run(true));
    println!(
        "kt t485f pierderi {:?} / {:?}; norme {:?} / {:?} (3 pasi, SIMULARE)",
        a.0, b.0, a.1, b.1
    );
    let lb = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert!(a.0.iter().all(|l| l.is_finite()));
    assert_eq!(lb(&a.0), lb(&b.0), "Z6: pierderile");
    assert_eq!(lb(&a.1), lb(&b.1), "Z6: normele");
    for (i, what) in ["w", "m", "v"].iter().enumerate() {
        let d = a.2[i].iter().zip(&b.2[i]).filter(|(p, q)| p != q).count();
        assert_eq!(d, 0, "Z6: {what} diferite");
    }
}

// ------------------------------------------------------------------ T450: C-173 F-d 2d — F7 in the OS's 8-bit step
// (`docs/C-173_ATENTIA_PROPRIE_PLAN.md` §21, predictions K-1…K-7 pushed before this code, `f04322a`). SIMULARE / CALCUL.

/// Where the four F7 programs are loaded (C-173 F).
const F7Q: nvidia_ga104::flash_step::FlashPrograms = nvidia_ga104::flash_step::FlashPrograms {
    fwd: PROGS + 0x1_0000 * 174,
    dsum: PROGS + 0x1_0000 * 175,
    kv: PROGS + 0x1_0000 * 176,
    dq: PROGS + 0x1_0000 * 177,
};
const _: () = assert!(PROGS + 0x1_0000 * 178 <= HEAP);
/// T450 runs 10 steps (§21, as §20).
const STEPS450: u32 = 10;

/// The four F7 programs registered and loaded on `cp`.
fn add_f7_programs(cp: &mut CommandProcessor) {
    use gpu_sim::cmdproc as sc;
    use nvidia_ga104::attn_fwd_fa as fa;
    use nvidia_ga104::{attn_back_h16 as h16, attn_back_kv_fa as kv, attn_dsum as dsm};
    for (code, _) in [
        (fa::ATTN_FWD_FA, 0),
        (dsm::ATTN_DSUM, 1),
        (kv::ATTN_BACK_KV_FA, 2),
        (h16::ATTN_BACK_TILE_TC16_H16_DQ, 3),
    ] {
        assert!(code.len() <= 0x1_0000, "un program F7 trece de 64 KiB");
    }
    cp.register_program_with_needs(
        fa::ATTN_FWD_FA,
        sc::attn_fwd_fa_on_cpu,
        sc::ATTN_FWD_FA_NEEDS,
    );
    cp.mem.write(F7Q.fwd, fa::ATTN_FWD_FA);
    cp.register_program_with_needs(dsm::ATTN_DSUM, sc::attn_dsum_on_cpu, sc::ATTN_DSUM_NEEDS);
    cp.mem.write(F7Q.dsum, dsm::ATTN_DSUM);
    cp.register_program_with_needs(
        kv::ATTN_BACK_KV_FA,
        sc::attn_back_kv_fa_on_cpu,
        sc::ATTN_BACK_KV_FA_NEEDS,
    );
    cp.mem.write(F7Q.kv, kv::ATTN_BACK_KV_FA);
    cp.register_program_with_needs(
        h16::ATTN_BACK_TILE_TC16_H16_DQ,
        sc::attn_back_tile_tc16_h16_dq_on_cpu,
        sc::ATTN_BACK_TILE_TC16_H16_DQ_NEEDS,
    );
    cp.mem.write(F7Q.dq, h16::ATTN_BACK_TILE_TC16_H16_DQ);
}

/// The attention of a T450 run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum A450 {
    /// Today: tensor cores (`attn_fwd_tc` + dS + `tc16_v4`).
    Today,
    /// The legitimate pair: the F32 programs (`_3`), the rest as today.
    F32,
    /// F7, `finish_flash` at that place.
    Flash(FlashAt),
}

struct Out450 {
    losses: Vec<f64>,
    norms: Vec<f64>,
    weights: Vec<f32>,
    /// Layer 0's qkv after step 1 (K-3).
    qkv0: Vec<u32>,
    /// The QMDs sent per step and, with F7, what each runs.
    launches: usize,
    kinds: Vec<nvidia_ga104::flash_step::FlashKind>,
}

fn bits450(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The mini 8-bit model, `steps` steps of the chain `x` with the attention `a`. With F7, step 1 also checks K-2: D of
/// layer 0 (sent up to the last `attn_dsum`) and att / lse of every layer = the oracle `attn_flash`, bit for bit.
fn run450(a: A450, x: &ChainX, steps: u32) -> Out450 {
    run45x(a, x, steps, false)
}

/// [`run450`]; with `ram` (T451, §22) the plan is resident, the batch reaches the arena only through the RAM staging
/// area (its arena areas zeroed after the uploads) and every step's losses / norm are read back from the staging area,
/// checked against the arena's bit for bit (L-4).
fn run45x(a: A450, x: &ChainX, steps: u32, ram: bool) -> Out450 {
    use gpu_compute::attn_flash;
    use gpu_compute::layer::AttnShape;
    use nvidia_ga104::batch_ram as br;
    use nvidia_ga104::flash_step::FlashKind;
    let (inputs, targets) = batch();
    let params = initial();
    let flash = matches!(a, A450::Flash(_));
    let plan = plan_mini(&inputs, true);
    let plan = if ram { plan.resident().unwrap() } else { plan };
    let plan = if flash {
        plan.with_flash().unwrap()
    } else {
        plan
    };
    let mut cp = board_q8_full();
    if x.head {
        add_cap_programs(&mut cp);
    }
    add_f7_programs(&mut cp);
    for (va, b) in plan.uploads(&params, &inputs, &targets).unwrap() {
        cp.mem.write(va, &b);
    }
    let rv = if ram {
        let rv = br::via_ram(&plan, &inputs, &targets, STAGE340).unwrap();
        assert!(rv.staging.len() <= 0x20_0000, "zona de tranzit prea mare");
        for (va, b) in plan.batch_uploads(&inputs, &targets).unwrap() {
            cp.mem.write(va, &vec![0u8; b.len()]);
        }
        cp.register_program(transfer::COPY_B128, gpu_sim::cmdproc::copy_b128_on_cpu);
        cp.mem.write(COPY340, transfer::COPY_B128);
        cp.mem.write(STAGE340, &rv.staging);
        Some(rv)
    } else {
        None
    };
    for (va, b) in plan.mixed_uploads(scale()).unwrap() {
        cp.mem.write(va, &b);
    }
    let arena_end = HEAP + plan.bytes();
    let base = up_mib(arena_end);
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let mut first = 0x7000u32;
    let mut out = Out450 {
        losses: Vec::new(),
        norms: Vec::new(),
        weights: Vec::new(),
        qkv0: Vec::new(),
        launches: 0,
        kinds: Vec::new(),
    };
    let n = B * T;
    let cc = MINI.n_emb;
    let s = AttnShape {
        batch: B,
        t: T,
        c: cc,
        heads: MINI.heads,
    };
    for step in 1..=steps {
        let list = match a {
            A450::Flash(_) => plan
                .step_mixed_flash(Recipe::AdamW513, &opt, step, scale())
                .unwrap(),
            A450::Today => {
                let l = plan
                    .step_mixed(Recipe::AdamW513, &opt, step, scale())
                    .unwrap();
                ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(l).unwrap()).unwrap())
                    .unwrap()
            }
            A450::F32 => plan
                .step_mixed(Recipe::AdamW513, &opt, step, scale())
                .unwrap(),
        };
        let at = match a {
            A450::Flash(f) => Some(f),
            _ => None,
        };
        let zq = q8x_zone_ram(&plan, &list, base, arena_end, x, at, rv.as_ref());
        if step == 1 {
            for (va, b) in &zq.tables {
                cp.mem.write(*va, b);
            }
            out.launches = zq.qmds.len();
            out.kinds = zq.flash_kinds.clone();
        }
        if step == 1 && flash {
            let cut = zq
                .flash_kinds
                .iter()
                .rposition(|k| *k == FlashKind::Dsum)
                .unwrap()
                + 1;
            submit(&mut cp, &mut first, &zq.zone, &zq.qmds[..cut]).unwrap();
            let dout = cp.mem.read_f32s(plan.dtmp, n * cc).unwrap();
            let att0 = cp.mem.read_f32s(plan.layers[0].att, n * cc).unwrap();
            let d = cp.mem.read_f32s(plan.dsum, B * MINI.heads * T).unwrap();
            let want = attn_flash::dsum(&s, &dout, &att0).unwrap();
            assert_eq!(bits450(&d), bits450(&want), "K-2: D al stratului 0");
            submit(&mut cp, &mut first, &zq.zone, &zq.qmds[cut..]).unwrap();
            for (l, ly) in plan.layers.iter().enumerate() {
                let qkv = cp.mem.read_f32s(ly.qkv, n * 3 * cc).unwrap();
                let f = attn_flash::fwd(&s, &qkv, nvidia_ga104::attn_back::Args::scale_for(64))
                    .unwrap();
                let att = cp.mem.read_f32s(ly.att, n * cc).unwrap();
                let lse = cp.mem.read_f32s(ly.p, B * MINI.heads * T).unwrap();
                assert_eq!(bits450(&att), bits450(&f.att), "K-2: att al stratului {l}");
                assert_eq!(bits450(&lse), bits450(&f.lse), "K-2: lse al stratului {l}");
            }
        } else {
            submit(&mut cp, &mut first, &zq.zone, &zq.qmds)
                .unwrap_or_else(|e| panic!("{a:?} pasul {step}: {e}"));
        }
        if step == 1 {
            out.qkv0 = bits450(&cp.mem.read_f32s(plan.layers[0].qkv, n * 3 * cc).unwrap());
        }
        let rows = cp.mem.read_f32s(plan.loss_rows, n).unwrap();
        let norm = cp.mem.read_f32s(plan.res, 1).unwrap()[0];
        let (rows, norm) = match &rv {
            None => (rows, norm),
            Some(rv) => {
                let mut staged = vec![0u8; rv.staging.len()];
                cp.mem.read(STAGE340, &mut staged).unwrap();
                let (r, nr) = br::results(&staged, rv).unwrap();
                assert_eq!(
                    bits450(&r),
                    bits450(&rows),
                    "L-4: pierderile din RAM, pasul {step}"
                );
                assert_eq!(
                    nr.to_bits(),
                    norm.to_bits(),
                    "L-4: norma din RAM, pasul {step}"
                );
                (r, nr)
            }
        };
        out.losses.push(ts::Outcome::mean_loss(&rows) as f64);
        out.norms.push(f64::from(norm));
    }
    out.weights = cp.mem.read_f32s(plan.w, plan.n_params).unwrap();
    out
}

fn rel450(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut n) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        d += (*x as f64 - *y as f64).powi(2);
        n += (*y as f64).powi(2);
    }
    (d / n.max(f64::MIN_POSITIVE)).sqrt()
}

/// The worst per-tensor ‖Δ‖/‖w‖ (the K third of every `in_proj_bias` apart, as T449c / T305).
fn worst450(x: &[f32], y: &[f32]) -> (f64, String) {
    let mut at = 0usize;
    let mut worst = (0f64, String::new());
    for t in MINI.tensors() {
        let n = t.elements();
        let (a, b) = (&x[at..at + n], &y[at..at + n]);
        let r = if t.name.ends_with("in_proj_bias") {
            let th = n / 3;
            let aa: Vec<f32> = a[..th].iter().chain(&a[2 * th..]).copied().collect();
            let bb: Vec<f32> = b[..th].iter().chain(&b[2 * th..]).copied().collect();
            rel450(&aa, &bb)
        } else {
            rel450(a, b)
        };
        if r > worst.0 {
            worst = (r, t.name.to_string());
        }
        at += n;
    }
    worst
}

/// (loss, norm): the worst step of `x` against `y`, relative.
fn steps450(x: &Out450, y: &Out450) -> (f64, f64) {
    let (mut l, mut n) = (0f64, 0f64);
    for k in 0..x.losses.len() {
        l = l.max((x.losses[k] - y.losses[k]).abs() / y.losses[k].abs());
        n = n.max((x.norms[k] - y.norms[k]).abs() / y.norms[k].abs());
    }
    (l, n)
}

fn same450(a: &Out450, b: &Out450, what: &str) {
    let lb = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let differ = a
        .weights
        .iter()
        .zip(&b.weights)
        .filter(|(p, q)| p.to_bits() != q.to_bits())
        .count();
    println!(
        "kt t450 {what}: pierderi {:?} / {:?}; greutati diferite {differ} din {} (SIMULARE)",
        a.losses,
        b.losses,
        a.weights.len()
    );
    assert_eq!(lb(&a.losses), lb(&b.losses), "{what}: pierderile");
    assert_eq!(lb(&a.norms), lb(&b.norms), "{what}: normele");
    assert_eq!(differ, 0, "{what}: greutatile");
}

/// The OS's chain without `-pmax` (`--pas-q8 -v3 -v10 -cap -wq -wqa -cst`) and with it (os-620's witness).
fn os_chain450(pmax: bool) -> ChainX {
    let mut x = os_chain(true);
    x.pmax = pmax;
    x
}

/// T450a — K-1 (CALCUL, the mini model, step 1): the OS chain without `-pmax`, `finish_flash` last + `splice_dsum`: the
/// list = the chain's + one `attn_dsum` per layer, each right before its kv; outside the 3 attention slots per layer and
/// the appended area the zone = the chain's (on the same flash plan, without `finish_flash`) byte for byte.
#[test]
fn t450a_k1_chain_plus_flash_zone() {
    use nvidia_ga104::flash_step::FlashKind;
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (inputs, _) = batch();
    let params = initial();
    let plan = plan_mini(&inputs, true).with_flash().unwrap();
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let arena_end = HEAP + plan.bytes();
    let base = up_mib(arena_end);
    let list = plan
        .step_mixed_flash(Recipe::AdamW513, &opt, 1, scale())
        .unwrap();
    let x = os_chain450(false);
    let plain = q8x_zone_of(&plan, &list, base, arena_end, &x, None);
    let fz = q8x_zone_of(&plan, &list, base, arena_end, &x, Some(FlashAt::Last));
    let layers = MINI.layers;
    // the list: the chain's with one dsum before each kv
    assert_eq!(
        fz.qmds.len(),
        plain.qmds.len() + layers,
        "K-1: +1 lansare pe strat"
    );
    let without: Vec<u64> = fz
        .qmds
        .iter()
        .zip(&fz.flash_kinds)
        .filter(|(_, k)| **k != FlashKind::Dsum)
        .map(|(q, _)| *q)
        .collect();
    assert_eq!(without, plain.qmds, "K-1: restul listei = lantul");
    let count = |k: FlashKind| fz.flash_kinds.iter().filter(|x| **x == k).count();
    assert_eq!(
        [
            FlashKind::Fwd,
            FlashKind::Dsum,
            FlashKind::Kv,
            FlashKind::Dq
        ]
        .map(count),
        [layers; 4],
        "K-1: cate un fwd / dsum / kv / dQ pe strat"
    );
    for (i, k) in fz.flash_kinds.iter().enumerate() {
        if *k == FlashKind::Dsum {
            assert_eq!(
                fz.flash_kinds[i + 1],
                FlashKind::Kv,
                "K-1: dsum chiar inaintea kv-ului"
            );
        }
    }
    // the zone: equal outside the rewritten slots and the appended area
    let c = nvidia_ga104::mm_tc::CBUF_BYTES;
    let qs = nvidia_rm570::QMD_SIZE;
    let mut changed = vec![false; plain.zone.len()];
    for (q, k) in fz.qmds.iter().zip(&fz.flash_kinds) {
        if matches!(k, FlashKind::Fwd | FlashKind::Kv | FlashKind::Dq) {
            let o = (q - ZONE) as usize;
            for b in &mut changed[o - c..o + qs] {
                *b = true;
            }
        }
    }
    let grown = fz.zone.len() - plain.zone.len();
    println!(
        "kt t450a K-1: lansari {} -> {}; zona {} -> {} B (+{grown}, {} x 0x900 = {})",
        plain.qmds.len(),
        fz.qmds.len(),
        plain.zone.len(),
        fz.zone.len(),
        layers,
        layers * 0x900
    );
    assert!(
        grown >= layers * 0x900 && grown <= layers * 0x900 + 255,
        "K-1: zona adaugata"
    );
    let differ = (0..plain.zone.len())
        .filter(|&i| !changed[i] && plain.zone[i] != fz.zone[i])
        .count();
    assert_eq!(
        differ, 0,
        "K-1: zona in afara locurilor atentiei = a lantului"
    );
}

/// T450b — K-2 (inside `run450`), K-3, K-6 (F-5′ on the 8-bit step), SIMULARE, 10 steps: today, the F32 pair, F7 last.
#[test]
fn t450b_k2_k3_k6_f5_prime_on_q8() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let x = os_chain450(false);
    let today = run450(A450::Today, &x, STEPS450);
    let pair = run450(A450::F32, &x, STEPS450);
    let f7 = run450(A450::Flash(FlashAt::Last), &x, STEPS450);
    assert_eq!(f7.qkv0, today.qkv0, "K-3: qkv al stratului 0 la pasul 1");
    let (lf, nf) = steps450(&f7, &today);
    let (ll, nl) = steps450(&pair, &today);
    let (wf, wf_at) = worst450(&f7.weights, &today.weights);
    let (wl, wl_at) = worst450(&pair.weights, &today.weights);
    println!("kt t450b pierderi azi {:?}", today.losses);
    println!("kt t450b pierderi F7  {:?}", f7.losses);
    println!("kt t450b norme azi {:?}", today.norms);
    println!("kt t450b norme F7  {:?}", f7.norms);
    println!(
        "kt t450b K-6: Lf {lf:.3e} Ll {ll:.3e}; Nf {nf:.3e} Nl {nl:.3e} (raport {:.2}); Wf {wf:.3e} ({wf_at}) Wl {wl:.3e} ({wl_at}) (raport {:.2}); lansari azi {} F7 {} (SIMULARE)",
        nf / nl.max(2e-3),
        wf / wl.max(1e-3),
        today.launches,
        f7.launches
    );
    for o in [&today, &pair, &f7] {
        assert!(o.losses.iter().chain(&o.norms).all(|v| v.is_finite()));
        assert!(o.weights.iter().all(|v| v.is_finite()));
        assert!(
            o.losses[o.losses.len() - 1] < o.losses[0],
            "pierderea scade"
        );
    }
    assert!(lf <= 1e-3 && ll <= 1e-3, "K-6: pierderile");
    assert!(nf <= 3.0 * nl.max(2e-3), "K-6: norma");
    assert!(wf <= 3.0 * wl.max(1e-3), "K-6: greutatile");
}

/// T450c — K-4, SIMULARE, 10 steps: `finish_flash` first = last, bit for bit.
#[test]
fn t450c_k4_order_same_bits() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let x = os_chain450(false);
    let last = run450(A450::Flash(FlashAt::Last), &x, STEPS450);
    let first = run450(A450::Flash(FlashAt::First), &x, STEPS450);
    same450(&first, &last, "K-4 intai / ultima");
}

/// T450d — K-5, SIMULARE, 10 steps: the OS's whole chain (with `-pmax`, os-620's witness) + F7 = without `-pmax` + F7.
#[test]
fn t450d_k5_pmax_same_bits() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let without = run450(A450::Flash(FlashAt::Last), &os_chain450(false), STEPS450);
    let with = run450(A450::Flash(FlashAt::Last), &os_chain450(true), STEPS450);
    assert_eq!(
        with.launches, without.launches,
        "K-5: -pmax nu schimba lista"
    );
    same450(&with, &without, "K-5 cu / fara -pmax");
}

/// T450e — K-7 (CALCUL): `splice_dsum` refuses a kv missing from the chain or there twice, an `attn_dsum` already in it,
/// a malformed F7 result; `finish_flash` after `-pmax2` (the attention's cbuf / program changed) is refused, the zone
/// left as it was.
#[test]
fn t450e_k7_refusals() {
    use nvidia_ga104::flash_step::{FlashKind, finish_flash, splice_dsum};
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (inputs, _) = batch();
    let params = initial();
    let plan = plan_mini(&inputs, true).with_flash().unwrap();
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let list = plan
        .step_mixed_flash(Recipe::AdamW513, &opt, 1, scale())
        .unwrap();
    let (zone, qmds, picks) =
        pack_tiered_nt_filled(&list, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
    // splice_dsum on the packer's own list
    let mut z = zone.clone();
    let f = finish_flash(&mut z, ZONE, &list, &qmds, 0, &plan, F7Q).unwrap();
    let ok = splice_dsum(&qmds, &f).unwrap();
    assert_eq!(
        ok.0, f.0,
        "splice pe lista impachetatorului = lista lui finish_flash"
    );
    assert_eq!(ok.1, f.1);
    let kv0 = f.0[f.1.iter().position(|k| *k == FlashKind::Kv).unwrap()];
    let d0 = f.0[f.1.iter().position(|k| *k == FlashKind::Dsum).unwrap()];
    let missing: Vec<u64> = qmds.iter().copied().filter(|&q| q != kv0).collect();
    let mut twice = qmds.clone();
    twice.push(kv0);
    let mut has_d = qmds.clone();
    has_d.insert(0, d0);
    let mut broken = f.clone();
    broken.1.pop();
    let mut no_kv = f.clone();
    let i = no_kv.1.iter().position(|k| *k == FlashKind::Dsum).unwrap();
    no_kv.1[i + 1] = FlashKind::Same;
    for (what, chain, fr) in [
        ("kv lipsa", &missing, &f),
        ("kv dublat", &twice, &f),
        ("dsum deja in lant", &has_d, &f),
        ("rezultat stricat", &qmds, &broken),
        ("dsum fara kv", &qmds, &no_kv),
    ] {
        assert!(
            splice_dsum(chain, fr).is_err(),
            "K-7: {what} trebuia refuzat"
        );
    }
    // -pmax2 first (as sim_run_q8_y's), then finish_flash: refused, zone unchanged
    let bytes = 4 * plan.n_params as u64;
    let (w, g) = ((plan.w, bytes), (plan.g, bytes));
    let base = up_mib(HEAP + plan.bytes());
    let p = qt::plan(&list, w, g, base).unwrap();
    let mut z = zone.clone();
    let a = p.wq_area(up_mib(p.base + p.bytes), w, g).unwrap();
    let d = p.dyx_area(up_mib(a.table + a.bytes), w, g, &a).unwrap();
    let mut av = vec![
        (HEAP, plan.bytes()),
        (p.base, p.bytes),
        (a.table, a.bytes),
        (d.base, d.bytes),
    ];
    let c = qt::cst_area(&list, up_mib(d.base + d.bytes), &av).unwrap();
    av.push((c.base, c.bytes));
    let out = qt::finish_wq_dyx(
        &mut z, ZONE, &list, &qmds, 0, &picks, &p, Q8P, &a, PWQ, &d, 3,
    )
    .unwrap();
    let out = qt::finish_cst(&mut z, ZONE, &list, &qmds, 0, out, &c, PCST).unwrap();
    let end = av.iter().map(|r| r.0 + r.1).max().unwrap();
    let m = p.pmax_area_attn(&list, &d, up_mib(end), w, g, &av).unwrap();
    let _ = qt::finish_pmax_attn(
        &mut z, ZONE, &list, &qmds, 0, out, &p, Q8P, PWQ, &d, &m, PMAXP, PATTN,
    )
    .unwrap();
    let before = z.clone();
    let r = finish_flash(&mut z, ZONE, &list, &qmds, 0, &plan, F7Q);
    println!("kt t450e K-7: dupa -pmax2: {r:?}");
    assert!(r.is_err(), "K-7: finish_flash dupa -pmax2 trebuia refuzat");
    assert_eq!(z, before, "K-7: zona neatinsa la refuz");
}

// ---------------------------------------------------------------------------------------------------------------
// T451 — C-173 F, F7 on the `--lot-prin-ram` path (`docs/C-173_ATENTIA_PROPRIE_PLAN.md` §22, predictions L-1…L-5 pushed
// before this code, `4d79312`): the batch copies in front of the 8-bit chain + F7, the result copies at the end.
// CALCUL + SIMULARE on the mini model; nothing here reached a board.

/// The resident flash plan of T451, its staging and one step's list.
fn plan451() -> (
    Plan,
    nvidia_ga104::batch_ram::ViaRam,
    Vec<MixedLaunch>,
    u64,
    u64,
) {
    let (inputs, targets) = batch();
    let params = initial();
    let plan = plan_mini(&inputs, true)
        .resident()
        .unwrap()
        .with_flash()
        .unwrap();
    let rv = nvidia_ga104::batch_ram::via_ram(&plan, &inputs, &targets, STAGE340).unwrap();
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let list = plan
        .step_mixed_flash(Recipe::AdamW513, &opt, 1, scale())
        .unwrap();
    let arena_end = HEAP + plan.bytes();
    (plan, rv, list, up_mib(arena_end), arena_end)
}

/// T451a — L-1 (CALCUL, step 1, the OS chain without `-pmax`, F7 last, through RAM) and L-5 (`finish_flash` with
/// `n_in` = 0 on the RAM zone refused, the zone unchanged).
#[test]
fn t451a_l1_l5_ram_zone() {
    use nvidia_ga104::flash_step::{FlashKind, finish_flash};
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (plan, rv, list, base, arena_end) = plan451();
    let (n_in, n_out) = (rv.copies_in.len(), rv.copies_out.len());
    assert!(n_in > 0 && n_out > 0);
    let x = os_chain450(false);
    let plain = q8x_zone_ram(&plan, &list, base, arena_end, &x, None, Some(&rv));
    let fz = q8x_zone_ram(
        &plan,
        &list,
        base,
        arena_end,
        &x,
        Some(FlashAt::Last),
        Some(&rv),
    );
    // T450a's list (no RAM, not resident) for the kinds
    let (inputs, _) = batch();
    let p0 = plan_mini(&inputs, true).with_flash().unwrap();
    let opt = AdamW::new(&initial(), LR, 0.9, 0.999, 1e-8, 0.1);
    let l0 = p0
        .step_mixed_flash(Recipe::AdamW513, &opt, 1, scale())
        .unwrap();
    let e0 = HEAP + p0.bytes();
    let r0 = q8x_zone_of(&p0, &l0, up_mib(e0), e0, &x, Some(FlashAt::Last));
    let m = fz.qmds.len();
    assert_eq!(m, r0.qmds.len() + n_in + n_out, "L-1: lungimea listei");
    assert_eq!(
        &fz.qmds[..n_in],
        &plain.qmds[..n_in],
        "L-1: copiile lotului"
    );
    assert_eq!(
        &fz.qmds[m - n_out..],
        &plain.qmds[plain.qmds.len() - n_out..],
        "L-1: copiile rezultatelor ultimele"
    );
    assert!(
        fz.flash_kinds[..n_in]
            .iter()
            .chain(&fz.flash_kinds[m - n_out..])
            .all(|k| *k == FlashKind::Same)
    );
    assert_eq!(
        &fz.flash_kinds[n_in..m - n_out],
        &r0.flash_kinds[..],
        "L-1: tipurile = ale lui T450a"
    );
    let layers = MINI.layers;
    let without: Vec<u64> = fz
        .qmds
        .iter()
        .zip(&fz.flash_kinds)
        .filter(|(_, k)| **k != FlashKind::Dsum)
        .map(|(q, _)| *q)
        .collect();
    assert_eq!(without, plain.qmds, "L-1: restul listei = lantul prin RAM");
    let c = nvidia_ga104::mm_tc::CBUF_BYTES;
    let qs = nvidia_rm570::QMD_SIZE;
    let mut changed = vec![false; plain.zone.len()];
    for (q, k) in fz.qmds.iter().zip(&fz.flash_kinds) {
        if matches!(k, FlashKind::Fwd | FlashKind::Kv | FlashKind::Dq) {
            let o = (q - ZONE) as usize;
            for b in &mut changed[o - c..o + qs] {
                *b = true;
            }
        }
    }
    let grown = fz.zone.len() - plain.zone.len();
    assert!(
        grown >= layers * 0x900 && grown <= layers * 0x900 + 255,
        "L-1: zona adaugata"
    );
    let differ = (0..plain.zone.len())
        .filter(|&i| !changed[i] && plain.zone[i] != fz.zone[i])
        .count();
    assert_eq!(differ, 0, "L-1: zona in afara locurilor atentiei");
    println!(
        "kt t451a L-1 CALCUL: prin RAM {n_in} copii ale lotului + {} (= T450a) + {n_out} copii de iesire = {m} QMD; zona {} -> {} B (+{grown})",
        r0.qmds.len(),
        plain.zone.len(),
        fz.zone.len()
    );
    // L-5: n_in forgotten -> refused, zone untouched; the right n_in passes
    let (zone, qmds, _) = pack_ram451(&list, &rv);
    let mut z = zone.clone();
    let r = finish_flash(&mut z, ZONE, &list, &qmds, 0, &plan, F7Q);
    println!("kt t451a L-5: n_in = 0 -> {r:?}");
    assert!(r.is_err(), "L-5: n_in = 0 trebuia refuzat");
    assert_eq!(z, zone, "L-5: zona neatinsa");
    assert!(finish_flash(&mut z, ZONE, &list, &qmds, n_in, &plan, F7Q).is_ok());
}

/// T451b — L-2 / L-4 (SIMULARE, 10 steps): F7 through RAM = F7 without RAM (T450), bit for bit; the staged results =
/// the arena's at every step (checked inside `run45x`).
#[test]
fn t451b_l2_l4_ram_same_bits() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let x = os_chain450(false);
    let ram = run45x(A450::Flash(FlashAt::Last), &x, STEPS450, true);
    let plain = run45x(A450::Flash(FlashAt::Last), &x, STEPS450, false);
    same450(&ram, &plain, "L-2 prin RAM = fara RAM");
}

/// T451c — L-3 (SIMULARE, 10 steps): through RAM, the chain with `-pmax` + F7 = without `-pmax` + F7, bit for bit.
#[test]
fn t451c_l3_ram_pmax_same_bits() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let with = run45x(
        A450::Flash(FlashAt::Last),
        &os_chain450(true),
        STEPS450,
        true,
    );
    let without = run45x(
        A450::Flash(FlashAt::Last),
        &os_chain450(false),
        STEPS450,
        true,
    );
    assert_eq!(with.launches, without.launches, "L-3: aceeasi lungime");
    same450(
        &with,
        &without,
        "L-3 prin RAM: -pmax + F7 = fara -pmax + F7",
    );
}

/// C-173 F with accumulation (T453, §24): [`sim_run_q8x_accum`] on the mini plan `with_flash` (the four F7 programs
/// loaded); every micro-batch's chain gets the flash list, `finish_flash` last and `splice_dsum`.
fn sim_run_q8x_accum_flash(n: usize, steps: u32, x: &ChainX) -> Run8X {
    let (inputs, targets) = batch();
    let plan = plan_mini(&inputs, true).with_flash().unwrap();
    let ups = plan.uploads(&initial(), &inputs, &targets).unwrap();
    let mut cp = board_q8_full();
    if x.head {
        add_cap_programs(&mut cp);
    }
    add_f7_programs(&mut cp);
    sim_run_q8x_accum_on(&plan, ups, cp, n, steps, x)
}

/// T453a — M-1 / M-5 / M-6 (CALCUL): `step_mixed_flash_accum(n = 1)` = `step_mixed_flash`; at n = 2 only the launches
/// from `opt_start` on differ; on the OS chain (with `-pmax`) both `attn_dsum` sit before the cut, only `Same` after it;
/// the refusals.
#[test]
fn t453a_m1_m5_m6_flash_accum_list() {
    use nvidia_ga104::flash_step::FlashKind;
    use nvidia_ga104::grad_accum::{Accum, opt_start};
    let (inputs, _) = batch();
    let params = initial();
    let today = plan_mini(&inputs, true);
    let plan = today.clone().with_flash().unwrap();
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    for step in [1u32, 2] {
        let one = plan
            .step_mixed_flash_accum(Recipe::AdamW513, &opt, step, scale(), 1)
            .unwrap();
        let plain = plan
            .step_mixed_flash(Recipe::AdamW513, &opt, step, scale())
            .unwrap();
        assert_eq!(one, plain, "M-1: n = 1 = step_mixed_flash (pasul {step})");
        let two = plan
            .step_mixed_flash_accum(Recipe::AdamW513, &opt, step, scale(), 2)
            .unwrap();
        let cut = opt_start(&plain).unwrap();
        assert_eq!(opt_start(&two), Some(cut), "M-1: aceeasi taietura");
        assert_eq!(two.len(), plain.len(), "M-1: aceeasi lungime");
        assert_eq!(
            two[..cut],
            plain[..cut],
            "M-1: inainte de taietura identice"
        );
        let differ = two[cut..]
            .iter()
            .zip(&plain[cut..])
            .filter(|(a, b)| a != b)
            .count();
        println!(
            "kt t453a pasul {step}: {} lansari, taietura la {cut}, dupa taietura {differ} din {} diferite (S*2)",
            plain.len(),
            plain.len() - cut
        );
        assert!(differ > 0, "M-1: optimizatorul pe S*2 difera");
    }
    // M-5: the OS chain with -pmax, step 1, n = 2 (the chain on g)
    let acc = Accum::new(&plan, 2).unwrap();
    let arena_end = acc.end.max(HEAP + plan.bytes());
    let z = q8x_accum_zone(
        &plan,
        &opt,
        1,
        2,
        up_mib(arena_end),
        arena_end,
        &os_chain450(true),
    );
    let dsums: Vec<usize> = z
        .flash_kinds
        .iter()
        .enumerate()
        .filter(|(_, k)| **k == FlashKind::Dsum)
        .map(|(i, _)| i)
        .collect();
    println!(
        "kt t453a M-5: {} QMD, taietura la {}, attn_dsum la {dsums:?}",
        z.qmds.len(),
        z.cut
    );
    assert_eq!(z.flash_kinds.len(), z.qmds.len(), "M-5: un fel pe QMD");
    assert_eq!(dsums.len(), MINI.layers, "M-5: un attn_dsum pe strat");
    assert!(
        dsums.iter().all(|&i| i < z.cut),
        "M-5: dsum inainte de taietura"
    );
    assert!(
        z.flash_kinds[z.cut..].iter().all(|k| *k == FlashKind::Same),
        "M-5: dupa taietura doar Same"
    );
    // M-6: the refusals
    let e = today
        .step_mixed_flash_accum(Recipe::AdamW513, &opt, 1, scale(), 2)
        .unwrap_err();
    println!("kt t453a M-6 plan fara flash: {e}");
    for n in [0usize, 3, 128] {
        assert!(
            plan.step_mixed_flash_accum(Recipe::AdamW513, &opt, 1, scale(), n)
                .is_err(),
            "M-6: n = {n} refuzat"
        );
    }
}

/// T453b — M-2 (SIMULARE, 3 steps): the OS chain with `-pmax` (os-620's witness) + F7, 2-fold accumulation on the same
/// batch = the same chain + F7 without accumulation, bit for bit (losses, weights, the norm exactly 2 ×); after the
/// cut only the optimizer; micro-batch 0 leaves g alone; the chains' areas apart.
#[test]
fn t453b_m2_flash_accum_pmax() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    t417_case_with(
        "T453b F7 + -pmax",
        os_chain450(true),
        &sim_run_q8x_accum_flash,
    );
}

/// T453c — M-3 (SIMULARE, 3 steps): as T453b without `-pmax`.
#[test]
fn t453c_m3_flash_accum_no_pmax() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    t417_case_with(
        "T453c F7 fara -pmax",
        os_chain450(false),
        &sim_run_q8x_accum_flash,
    );
}

/// T453d — M-4 (SIMULARE, 3 steps): the accumulation's path at n = 1 (the new list) = T450's F7 step (`run450`, F7
/// last), bit for bit.
#[test]
fn t453d_m4_n1_same_as_t450() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let x = os_chain450(true);
    let acc = sim_run_q8x_accum_flash(1, 3, &x);
    let t450 = run450(A450::Flash(FlashAt::Last), &x, 3);
    let lf = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let ld = |v: &[f64]| v.iter().map(|x| (*x as f32).to_bits()).collect::<Vec<_>>();
    let differ = acc
        .weights
        .iter()
        .zip(&t450.weights)
        .filter(|(a, b)| **a != b.to_bits())
        .count();
    println!(
        "kt t453d: pierderi {:?} / {:?}; greutati diferite {differ} din {} (SIMULARE)",
        acc.losses,
        t450.losses,
        acc.weights.len()
    );
    assert_eq!(lf(&acc.losses), ld(&t450.losses), "M-4: pierderile");
    assert_eq!(lf(&acc.norms), ld(&t450.norms), "M-4: normele");
    assert_eq!(differ, 0, "M-4: greutatile");
}

// ------------------------------------------------------------------ e25-revizie-motor VITEZA nr. 4 (session 486): T503
// The weights rounded once per step (`grad_accum::weights_once`): on the shared zones (C-205, every micro-batch on the
// plan with g, `acc = g` after micro-batch 0), micro-batches 1 … n−1 send their 8-bit list without the launches that
// remake the kept int8 copies of the weights. Predictions V4-1…V4-6 written before this code:
// `docs/C-210_V4_GREUTATI_O_DATA.md` §2. SIMULARE only; nothing here ran on a board.

/// How T503 runs the accumulation.
#[derive(Clone, Copy, PartialEq, Debug)]
enum V4Mode {
    /// Shared zones, every micro-batch remakes the weight copies (today's shared path).
    Shared,
    /// Shared zones, `weights_once` (micro-batches 1 … n−1 without the copies).
    SharedOnce,
    /// Today's old path (micro-batch 0 on the plan with g = acc and its own 8-bit areas) with the same skipping (V4-3).
    OldOnce,
}

struct V4Zone {
    zone: Vec<u8>,
    qmds: Vec<u64>,
    cut: usize,
    tables: Vec<(u64, Vec<u8>)>,
    kinds: Vec<Q8Kind>,
    list: Vec<MixedLaunch>,
    picks: Vec<Option<TcPick>>,
    /// Where the kept int8 copies are, and their bytes.
    copies: (u64, u64),
}

/// [`q8_accum_zone`] (`-wqa`) that also returns the kinds, the list, the packer's picks and the copies' place.
fn v4_zone(plan: &Plan, opt: &AdamW, step: u32, n: usize, base: u64) -> V4Zone {
    let list = plan
        .step_mixed_accum(Recipe::AdamW513, opt, step, scale(), n)
        .unwrap();
    let list =
        ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(list).unwrap()).unwrap()).unwrap();
    let cut = nvidia_ga104::grad_accum::opt_start(&list).unwrap();
    let (zone, qmds, picks) =
        pack_tiered_nt_filled(&list, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
    let bytes = 4 * plan.n_params as u64;
    let p = qt::plan(&list, (plan.w, bytes), (plan.g, bytes), base).unwrap();
    let a = p
        .wq_area(up_mib(p.base + p.bytes), (plan.w, bytes), (plan.g, bytes))
        .unwrap();
    let d = p
        .dyx_area(
            up_mib(a.table + a.bytes),
            (plan.w, bytes),
            (plan.g, bytes),
            &a,
        )
        .unwrap();
    let tables = vec![
        (a.table, a.table_bytes.clone()),
        (d.base, d.table_bytes.clone()),
    ];
    let mut z = zone.clone();
    let (qo, kinds) = qt::finish_wq_dyx(
        &mut z, ZONE, &list, &qmds, 0, &picks, &p, Q8P, &a, PWQ, &d, 3,
    )
    .unwrap();
    let at = qo
        .iter()
        .position(|&q| q == qmds[cut])
        .expect("QMD-ul primei lansari opt: lipseste din lant");
    V4Zone {
        zone: z,
        qmds: qo,
        cut: at,
        tables,
        kinds,
        list,
        picks,
        copies: (p.base, p.weight_bytes),
    }
}

/// 12 different batches (one per micro-batch of 3 steps × 4).
fn v4_batches() -> Vec<(Vec<u32>, Vec<u32>)> {
    let mut g = Rng(0x5eed_0000_0000_0503);
    (0..12)
        .map(|_| {
            let (mut inp, mut tgt) = (Vec::new(), Vec::new());
            for _ in 0..B {
                let row: Vec<u32> = (0..=T)
                    .map(|_| (g.next() % MINI.vocab as u64) as u32)
                    .collect();
                inp.extend_from_slice(&row[..T]);
                tgt.extend_from_slice(&row[1..]);
            }
            (inp, tgt)
        })
        .collect()
}

#[derive(Debug, PartialEq)]
struct V4Run {
    losses: Vec<u32>,
    norms: Vec<u32>,
    weights: Vec<u32>,
    acc: Vec<u32>,
    copies: Vec<u8>,
    /// QMDs sent per step (the step's micro-batch lists, without the separate vadd / copy).
    sent: Vec<usize>,
    /// QMDs `weights_once` left out per step.
    gone: Vec<usize>,
    /// Runs of `q8_wmax` / `q8_wscale` / `q8_wq` over the whole run.
    wq_runs: [usize; 3],
    /// Pairs taken by `-wqa`.
    pairs: usize,
}

fn sim_run_v4(n: usize, steps: u32, mode: V4Mode) -> V4Run {
    use gpu_sim::cmdproc::{Q8_COLS_T_V3_NEEDS, Q8_WMAX_NEEDS, Q8_WQ_NEEDS};
    use nvidia_ga104::grad_accum::{self as ga, Accum};
    use nvidia_ga104::q8_step::{COLS_T_V3, WMAX, WQ, WSCALE};
    let data = v4_batches();
    let params = initial();
    let one = plan_mini(&data[0].0, true).resident().unwrap();
    let acc = Accum::new(&one, n).unwrap();
    let mut cp = board_q8();
    cp.register_program_with_needs(COLS_T_V3.code, c_q8_cols_t_v3, Q8_COLS_T_V3_NEEDS);
    cp.mem.write(Q8P.cols_t, COLS_T_V3.code);
    cp.register_program_with_needs(WMAX.code, c_wmax, Q8_WMAX_NEEDS);
    cp.register_program_with_needs(WSCALE.code, c_wscale, Needs::default());
    cp.register_program_with_needs(WQ.code, c_wq, Q8_WQ_NEEDS);
    for (va, p) in [(PWQ.wmax, WMAX), (PWQ.wscale, WSCALE), (PWQ.wq, WQ)] {
        cp.mem.write(va, p.code);
    }
    for (va, b) in one.uploads(&params, &data[0].0, &data[0].1).unwrap() {
        cp.mem.write(va, &b);
    }
    for (va, b) in acc.uploads(&one) {
        cp.mem.write(va, &b);
    }
    for (va, b) in acc.mixed_uploads(&one, scale()).unwrap() {
        cp.mem.write(va, &b);
    }
    let base_g = up_mib(acc.end.max(HEAP + one.bytes()));
    let base_acc = base_g + 0x400_0000;
    let put_tables = |cp: &mut CommandProcessor, t: &[(u64, Vec<u8>)]| {
        for (va, b) in t {
            cp.mem.write(*va, b);
        }
    };
    let vadd = |o: (u64, u64, u64), tag| {
        let l = Plan::vadd_launch(o, one.n_params, tag).unwrap();
        ts::pack(&[l], prog_va, ZONE).unwrap()
    };
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let w0: [usize; 3] = core::array::from_fn(|i| RUN_WQ[i].load(Ordering::SeqCst));
    let mut first = 0x7000u32;
    let mut out = V4Run {
        losses: Vec::new(),
        norms: Vec::new(),
        weights: Vec::new(),
        acc: Vec::new(),
        copies: Vec::new(),
        sent: Vec::new(),
        gone: Vec::new(),
        wq_runs: [0; 3],
        pairs: 0,
    };
    // the board memory of the copies on the plan with g exists from the start (zeros here; on a board, whatever it
    // held): the shared paths write it at micro-batch 0, the old path (V4-3) would read it as it is
    let z0 = v4_zone(&one, &opt, 1, n, base_g);
    cp.mem.write(z0.copies.0, &vec![0u8; z0.copies.1 as usize]);
    let mut last_copies = (0u64, 0u64);
    for step in 1..=steps {
        let (mut sent, mut gone) = (0usize, 0usize);
        for i in 0..n {
            let (x, y) = &data[(step as usize - 1) * n + i];
            let plan = one.rebatch(x).unwrap();
            for (va, b) in plan.batch_uploads(x, y).unwrap() {
                cp.mem.write(va, &b);
            }
            let old0 = mode == V4Mode::OldOnce && i == 0;
            let zp = if old0 {
                let mut pa = plan.clone();
                pa.g = acc.acc;
                v4_zone(&pa, &opt, step, n, base_acc)
            } else {
                v4_zone(&plan, &opt, step, n, base_g)
            };
            put_tables(&mut cp, &zp.tables);
            if !old0 {
                last_copies = zp.copies;
            }
            let before = &zp.qmds[..zp.cut];
            let mask = ga::weight_copy_mask_q8(&zp.kinds[..zp.cut]);
            let (q, g) = match mode {
                V4Mode::Shared => (before.to_vec(), 0),
                V4Mode::SharedOnce | V4Mode::OldOnce => {
                    ga::weights_once(before, &mask, i, n).unwrap()
                }
            };
            sent += q.len();
            gone += g;
            submit(&mut cp, &mut first, &zp.zone, &q).unwrap();
            if i == 0 {
                if mode != V4Mode::OldOnce {
                    // the copy acc = g (by the host here: the same bytes as the copy program, T495)
                    let mut gb = vec![0u8; 4 * one.n_params];
                    cp.mem.read(one.g, &mut gb).unwrap();
                    cp.mem.write(acc.acc, &gb);
                }
            } else {
                let last = i + 1 == n;
                let (vz, vq) = if last {
                    vadd((acc.acc, one.g, one.g), "adunare:final")
                } else {
                    vadd((acc.acc, one.g, acc.acc), "adunare:acc")
                };
                submit(&mut cp, &mut first, &vz, &vq).unwrap();
                if last {
                    let after = &zp.qmds[zp.cut..];
                    sent += after.len();
                    submit(&mut cp, &mut first, &zp.zone, after).unwrap();
                }
            }
            let rows = cp.mem.read_f32s(plan.loss_rows, B * T).unwrap();
            out.losses.push(ts::Outcome::mean_loss(&rows).to_bits());
            out.pairs = zp
                .kinds
                .iter()
                .filter(|k| matches!(k, Q8Kind::Round { prog } if *prog == "q8_wq"))
                .count();
        }
        out.norms
            .push(cp.mem.read_f32s(one.res, 1).unwrap()[0].to_bits());
        out.sent.push(sent);
        out.gone.push(gone);
    }
    out.weights = bits(&cp.mem.read_f32s(one.w, one.n_params).unwrap());
    out.acc = bits(&cp.mem.read_f32s(acc.acc, one.n_params).unwrap());
    let mut v = vec![0u8; last_copies.1 as usize];
    cp.mem.read(last_copies.0, &mut v).unwrap();
    out.copies = v;
    out.wq_runs = core::array::from_fn(|i| RUN_WQ[i].load(Ordering::SeqCst) - w0[i]);
    out
}

/// T503a (V4-1, V4-2), SIMULARE: n = 4, 3 steps, 12 different batches, shared zones — the weights rounded once per
/// step = today's shared path bit for bit (the 12 losses, the 3 norms, the weights, acc, the kept int8 copies);
/// 3 × (n − 1) QMDs fewer per step; the weight-rounding programs once per step.
#[test]
fn t503a_weights_once_same_bits() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (n, steps) = (4usize, 3u32);
    let a = sim_run_v4(n, steps, V4Mode::Shared);
    let b = sim_run_v4(n, steps, V4Mode::SharedOnce);
    eprintln!(
        "kt c503a SIMULARE: n = {n}, {steps} pasi, 12 loturi diferite, zonele comune: QMD pe pas azi {:?}, o data {:?} (scoase {:?}); q8_wmax/q8_wscale/q8_wq rulate azi {:?}, o data {:?} ({} perechi); pierderile [{}]",
        a.sent,
        b.sent,
        b.gone,
        a.wq_runs,
        b.wq_runs,
        a.pairs,
        b.losses
            .iter()
            .map(|x| format!("{:.6}", f32::from_bits(*x)))
            .collect::<Vec<_>>()
            .join(", ")
    );
    // V4-1
    assert_eq!(a.losses, b.losses, "V4-1: cele 12 pierderi");
    assert_eq!(a.norms, b.norms, "V4-1: normele celor 3 pasi");
    assert_eq!(a.weights, b.weights, "V4-1: greutatile dupa pasul 3");
    assert_eq!(a.acc, b.acc, "V4-1: acc");
    assert_eq!(a.copies, b.copies, "V4-1: copiile int8 pastrate");
    // V4-2
    let s = steps as usize;
    assert_eq!(
        b.gone,
        vec![3 * (n - 1); s],
        "V4-2: 3 x (n - 1) QMD mai putin pe pas"
    );
    for (x, y) in a.sent.iter().zip(&b.sent) {
        assert_eq!(x - y, 3 * (n - 1), "V4-2: lansarile trimise");
    }
    assert_eq!(a.gone, vec![0; s]);
    let p = a.pairs;
    assert_eq!(
        a.wq_runs,
        [s * n * (1 + p); 3],
        "azi: greutatile la fiecare micro-lot"
    );
    assert_eq!(
        b.wq_runs,
        [s * (n * p + 1); 3],
        "V4-2: greutatile o data pe pas"
    );
}

/// T503b (V4-3), SIMULARE: the same skipping on the old path (micro-batch 0 on its own 8-bit areas) reads stale copies —
/// the weights after 3 steps differ from today's; why `weights_once` is only for the shared zones.
#[test]
fn t503b_old_path_guard() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let a = sim_run_v4(4, 3, V4Mode::Shared);
    let c = sim_run_v4(4, 3, V4Mode::OldOnce);
    let differ = a
        .weights
        .iter()
        .zip(&c.weights)
        .filter(|(x, y)| x != y)
        .count();
    let loss_differ = a
        .losses
        .iter()
        .zip(&c.losses)
        .filter(|(x, y)| x != y)
        .count();
    eprintln!(
        "kt c503b SIMULARE: drumul vechi cu saritul: greutati diferite {differ} din {}, pierderi diferite {loss_differ} din 12",
        a.weights.len()
    );
    assert!(
        differ > 0,
        "V4-3: pe drumul vechi saritul strica greutatile"
    );
}

/// T503c (V4-4, V4-5): the refusals of `weights_once`; the mask from the profile's tags = the mask from the kinds.
#[test]
fn t503c_refusals_and_tags() {
    use nvidia_ga104::grad_accum as ga;
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let q: Vec<u64> = (0..6).map(|k| 0x1000 + 0x100 * k).collect();
    let m = [true, true, true, false, false, false];
    // fine: i = 0 whole, i = 1 without the copies, n = 1 whole
    assert_eq!(ga::weights_once(&q, &m, 0, 4).unwrap(), (q.clone(), 0));
    assert_eq!(
        ga::weights_once(&q, &m, 3, 4).unwrap(),
        (q[3..].to_vec(), 3)
    );
    assert_eq!(ga::weights_once(&q, &m, 0, 1).unwrap(), (q.clone(), 0));
    // after the batch copies (unmarked) the block is still fine
    let mb = [false, true, true, true, false, false];
    assert_eq!(
        ga::weights_once(&q, &mb, 1, 2).unwrap(),
        (vec![q[0], q[4], q[5]], 3)
    );
    // a list without copies: the same list, 0 left out
    assert_eq!(
        ga::weights_once(&q, &[false; 6], 2, 4).unwrap(),
        (q.clone(), 0)
    );
    // refusals
    assert!(ga::weights_once(&q, &m[..5], 1, 4).is_err(), "alta lungime");
    assert!(ga::weights_once(&q, &m, 4, 4).is_err(), "i >= n");
    assert!(
        ga::weights_once(&q, &m, 1, 3).is_err(),
        "n nu e putere a lui 2"
    );
    assert!(ga::weights_once(&q, &m, 0, 0).is_err(), "n = 0");
    assert!(ga::weights_once(&q, &m, 1, 128).is_err(), "n > 64");
    let split = [true, true, false, true, false, false];
    assert!(
        ga::weights_once(&q, &split, 1, 4).is_err(),
        "copie dupa calcul"
    );
    assert!(
        ga::weights_once(&q, &split, 0, 4).is_err(),
        "refuzat si la i = 0"
    );
    // V4-5: the tags on the mini list
    let data = v4_batches();
    let params = initial();
    let plan = plan_mini(&data[0].0, true);
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let acc = nvidia_ga104::grad_accum::Accum::new(&plan, 4).unwrap();
    let base = up_mib(acc.end.max(HEAP + plan.bytes()));
    let z = v4_zone(&plan, &opt, 1, 4, base);
    let tags = nvidia_ga104::train_profile::StepProfile::from_mixed(&z.list, &z.picks)
        .unwrap()
        .with_q8(&z.kinds)
        .unwrap()
        .tags();
    assert_eq!(tags.len(), z.qmds.len());
    let from_tags = ga::weight_copy_mask_tags(&tags);
    let from_kinds = ga::weight_copy_mask_q8(&z.kinds);
    assert_eq!(from_tags, from_kinds, "V4-5: aceleasi semne");
    assert_eq!(
        from_kinds.iter().filter(|x| **x).count(),
        3,
        "3 lansari ale greutatilor"
    );
    assert!(from_kinds[..3].iter().all(|x| *x), "la inceputul pasului");
    // the f16 copies of the weights are marked, dlogits' copy is not
    assert_eq!(
        ga::weight_copy_mask_tags(&[
            nvidia_ga104::train_profile::F16_COPY_TAG,
            nvidia_ga104::train_profile::Q8_COPY_TAG,
            nvidia_ga104::train_profile::HEAD_COPY_TAG,
            "inainte:qkv",
        ]),
        vec![true, true, false, false]
    );
    eprintln!(
        "kt c503c: refuzurile DA; semnele din etichete = din Q8Kind ({} QMD, 3 copii la inceput)",
        tags.len()
    );
}

/// T503d (V4-6), CALCUL: #513 lot 6, the `-wqa` list — 3 weight launches at the start, `weights_once` leaves them out
/// at micro-batches 1 … 3; with the head's `f16_copy` (1 per micro-batch, MĂSURAT in stage `f16`) 12 QMDs fewer per
/// 6 × 4 step; the time from the MĂSURAT profile (`HARTA-PAS.md`: q8 1 632 µs, f16 169 µs; the step 273,4 ms), DEDUS.
#[test]
fn t503d_513_calcul() {
    use nvidia_ga104::grad_accum as ga;
    let (plan, l) = list_513(6, true);
    let bytes = 4 * plan.n_params as u64;
    let (w, g) = ((plan.w, bytes), (plan.g, bytes));
    let base = up_mib(VA + (1 << 30) + plan.bytes());
    let p = qt::plan(&l, w, g, base).unwrap();
    let a = p.wq_area(up_mib(p.base + p.bytes), w, g).unwrap();
    let d = p.dyx_area(up_mib(a.table + a.bytes), w, g, &a).unwrap();
    let (zone, qmds, picks) =
        pack_tiered_nt_filled(&l, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
    let mut z = zone.clone();
    let (q, k) =
        qt::finish_wq_dyx(&mut z, ZONE, &l, &qmds, 0, &picks, &p, Q8P, &a, PWQ, &d, 3).unwrap();
    let mask = ga::weight_copy_mask_q8(&k);
    assert_eq!(
        mask.iter().filter(|x| **x).count(),
        3,
        "3 lansari ale greutatilor"
    );
    let (q1, gone) = ga::weights_once(&q, &mask, 1, 4).unwrap();
    assert_eq!((gone, q1.len() + 3), (3, q.len()));
    let (n, q8_us, f16_us, step_us) = (4u64, 1_632u64, 169u64, 273_400u64);
    let fewer = (n - 1) * (3 + 1);
    let saved = (n - 1) * (q8_us + f16_us);
    assert_eq!(fewer, 12, "V4-6: 12 QMD mai putin pe pas");
    assert_eq!(saved, 5_403);
    let pct = 100.0 * saved as f64 / step_us as f64;
    assert!((1.9..=2.1).contains(&pct), "V4-6: {pct:.2} %");
    eprintln!(
        "kt c503d CALCUL: #513 lot 6: {} QMD pe micro-lot, {} la micro-loturile 1-3 (+ f16_copy: 12 mai putin pe pasul 6 x 4); DEDUS -{:.1} ms din 273,4 (-{pct:.2} %)",
        q.len(),
        q1.len(),
        saved as f64 / 1000.0
    );
}

// ------------------------------------------------------------------ C-210 VITEZA nr. 5 step (4b) (session 494): T510
// The plan without `acc` (variant A, `grad_accum::NoG`) through the whole OS chain (`cap + -wqa -cst -pmax`): the list of
// micro-batches 1 … n−1 goes through the chain like any list, then `q8_train::finish_no_g` switches its 48 dW products to
// `rs_res` with `res = C` and its `colsum_tab` to `colsum_tab_add` on an all-"add" table; `q8_train::check_no_g` guards the
// zone before it is sent. Predictions V5-21 … V5-25 written before this code: `docs/C-210_V5_ADUNAREA_IN_COADA.md` §5.
// SIMULARE / CALCUL only; nothing here ran on a board.

/// Where `colsum_tab_add` is loaded on the simulated board.
const PCSTA: u64 = PROGS + 0x1_0000 * 185;
const NOGP: qt::NoGPrograms = qt::NoGPrograms {
    rs: Q8P.rs,
    rs_res: Q8P.rs_res,
    tab: PCST,
    tab_add: PCSTA,
};

/// One packed list through the OS chain, and what step (4b) needs to look at it.
struct NoGZone {
    zone: Vec<u8>,
    /// The chain's QMDs (what is sent).
    qmds: Vec<u64>,
    kinds: Vec<Q8Kind>,
    /// Index in `qmds` of the first `opt:` launch's QMD.
    cut: usize,
    /// (address, bytes) to write once, before the chain's first use.
    tables: Vec<(u64, Vec<u8>)>,
    list: Vec<MixedLaunch>,
    /// The QMD list and the batch-copy count the 8-bit rewrites took (after the head).
    qb: Vec<u64>,
    n_in: usize,
    cst: qt::CstArea,
    /// End (exclusive) of the chain's areas.
    end: u64,
    /// The zone before `finish_no_g` (the chain up to `-pmax`), and what `finish_no_g` returned.
    before: Vec<u8>,
    add: Option<qt::NoGAdd>,
}

/// `list` through `cap + -wqa -cst [-pmax]` (`head`: the head on v10 + the f16 head first; `cst` = false: the chain stops
/// after `-wqa`, for the refusal), its areas from `base` avoiding `arena`; `add`: then `finish_no_g` with the table
/// right after the chain's areas.
fn nog_chain(
    plan: &Plan,
    list: Vec<MixedLaunch>,
    base: u64,
    arena: (u64, u64),
    head: bool,
    add: bool,
) -> NoGZone {
    nog_chain_cst(plan, list, base, arena, head, add, true)
}

/// [`nog_chain`]; `cst` = false: the chain stops after `-wqa` (no `colsum_tab`), for a refusal.
fn nog_chain_cst(
    plan: &Plan,
    list: Vec<MixedLaunch>,
    base: u64,
    arena: (u64, u64),
    head: bool,
    add: bool,
    cst: bool,
) -> NoGZone {
    let cut = nvidia_ga104::grad_accum::opt_start(&list).unwrap();
    let (zone, qmds, picks) =
        pack_tiered_nt_filled(&list, Some(P8_V8N), V8R, Some(ALL9), P3P).unwrap();
    let bytes = 4 * plan.n_params as u64;
    let (w, g) = ((plan.w, bytes), (plan.g, bytes));
    let p = qt::plan(&list, w, g, base).unwrap();
    let mut z = zone.clone();
    let f16 = up_mib(p.base + p.bytes);
    let (qb, n_in, after) = if head {
        let v = qt::plan_v10_head(&list, &p, w, f16).unwrap();
        let (q1, _) = vs::finish(&mut z, ZONE, &list, &qmds, 0, &picks, &v, V10P).unwrap();
        let first = v.copies.len();
        let h = vh::plan(&list, &v, up_mib(f16 + v.f16_bytes), true).unwrap();
        let (q2, kh) = vh::finish(&mut z, ZONE, &list, &q1, first, &picks, &h, HP).unwrap();
        let (q3, _) = vx::finish(&mut z, ZONE, &list, &q2, &kh, first, &h, PXH).unwrap();
        vo16::finish(&mut z, ZONE, &list, &q3, first, &h, PXO).unwrap();
        (q3, first, up_mib(up_mib(f16 + v.f16_bytes) + h.f16_bytes))
    } else {
        (qmds.clone(), 0, f16)
    };
    let a = p.wq_area(after, w, g).unwrap();
    let d = p.dyx_area(up_mib(a.table + a.bytes), w, g, &a).unwrap();
    let mut av = vec![
        arena,
        (p.base, p.bytes),
        (f16, after - f16),
        (a.table, a.bytes),
        (d.base, d.bytes),
    ];
    let c = qt::cst_area(&list, up_mib(d.base + d.bytes), &av).unwrap();
    av.push((c.base, c.bytes));
    let mut tables = vec![
        (a.table, a.table_bytes.clone()),
        (d.base, d.table_bytes.clone()),
        (c.base, c.table_bytes.clone()),
    ];
    let out = qt::finish_wq_dyx(
        &mut z, ZONE, &list, &qb, n_in, &picks, &p, Q8P, &a, PWQ, &d, 3,
    )
    .unwrap();
    let out = if cst {
        let out = qt::finish_cst(&mut z, ZONE, &list, &qb, n_in, out, &c, PCST).unwrap();
        let end = av.iter().map(|r| r.0 + r.1).max().unwrap();
        let m = p.pmax_area(&d, up_mib(end), w, g, &av).unwrap();
        tables.push((m.base, m.table_bytes.clone()));
        av.push((m.base, m.bytes));
        qt::finish_pmax(
            &mut z, ZONE, &list, &qb, n_in, out, &p, Q8P, PWQ, &d, &m, PMAXP,
        )
        .unwrap()
    } else {
        out
    };
    let before = z.clone();
    let mut end = av[1..].iter().map(|r| r.0 + r.1).max().unwrap();
    let (out, add) = if add {
        let t = up_mib(end);
        let (o, r) = qt::finish_no_g(&mut z, ZONE, &list, &qb, n_in, out, g, &c, NOGP, t).unwrap();
        tables.push((r.table, r.table_bytes.clone()));
        end = t + r.table_bytes.len() as u64;
        (o, Some(r))
    } else {
        (out, None)
    };
    let at = out
        .0
        .iter()
        .position(|&q| q == qmds[cut])
        .expect("QMD-ul primei lansari opt: lipseste din lant");
    NoGZone {
        zone: z,
        qmds: out.0,
        kinds: out.1,
        cut: at,
        tables,
        list,
        qb,
        n_in,
        cst: c,
        end,
        before,
        add,
    }
}

/// The OS's list form of a mixed list (the attention on the tensor cores).
fn os_list(l: Vec<MixedLaunch>) -> Vec<MixedLaunch> {
    ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(l).unwrap()).unwrap()).unwrap()
}

/// How T510 runs the accumulation.
#[derive(Clone, Copy, PartialEq, Debug)]
enum V5Mode {
    /// Today's shared path: every micro-batch on the plan with g, `acc = g` after micro-batch 0, `vadd` into `acc`, at
    /// the last `g = acc + g`.
    Today,
    /// The plan without `acc` (variant A) with step (4b).
    NoG,
    /// The same without `finish_no_g` (the signs not applied): V5-24's witness.
    NoGUnapplied,
}

#[derive(Debug, PartialEq)]
struct V5Run {
    losses: Vec<u32>,
    norms: Vec<u32>,
    weights: Vec<u32>,
    /// `g` after each step's last micro-batch (before the next step).
    g: Vec<Vec<u32>>,
    /// QMDs sent per micro-batch 1 … n−1 of step 1 (with today's separate `vadd`).
    sent_mid: usize,
    /// What `check_no_g` returned per micro-batch of step 1 (`None` for today's path).
    checks: Vec<Option<Result<usize, String>>>,
}

fn sim_run_v5(n: usize, steps: u32, mode: V5Mode) -> V5Run {
    use gpu_sim::cmdproc::{
        MM_S8_V9N_TAIL_NEEDS, colsum_tab_add_on_cpu, mm_s8_v9n_nt_rs_res_acc_on_cpu,
    };
    use nvidia_ga104::colsum_tab::COLSUM_TAB_ADD;
    use nvidia_ga104::grad_accum::{self as ga, Accum, NoG};
    use nvidia_ga104::mm_s8_v9::Tail;
    let data = v4_batches();
    let params = initial();
    let one = plan_mini(&data[0].0, true).resident().unwrap();
    let acc = Accum::new(&one, n).unwrap();
    let mut cp = board_q8_full();
    add_cap_programs(&mut cp);
    // the same program `mm_s8_v9n_nt_rs_res` with the model that also takes `res = C` (step 2); out / proj forward
    // (res ≠ C) are the strict model's bits
    assert_eq!(
        cp.replace_program(
            Tail::Res.program().code,
            mm_s8_v9n_nt_rs_res_acc_on_cpu,
            MM_S8_V9N_TAIL_NEEDS,
        ),
        1
    );
    cp.register_program_with_needs(COLSUM_TAB_ADD.code, colsum_tab_add_on_cpu, Needs::default());
    cp.mem.write(PCSTA, COLSUM_TAB_ADD.code);
    for (va, b) in one.uploads(&params, &data[0].0, &data[0].1).unwrap() {
        cp.mem.write(va, &b);
    }
    for (va, b) in acc.uploads(&one) {
        cp.mem.write(va, &b);
    }
    for (va, b) in acc.mixed_uploads(&one, scale()).unwrap() {
        cp.mem.write(va, &b);
    }
    let arena = (HEAP, acc.end.max(HEAP + one.bytes()) - HEAP);
    let base_g = up_mib(arena.0 + arena.1);
    let base_add = base_g + 0x400_0000;
    let vadd = |o: (u64, u64, u64), tag| {
        let l = Plan::vadd_launch(o, one.n_params, tag).unwrap();
        ts::pack(&[l], prog_va, ZONE).unwrap()
    };
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let bytes = 4 * one.n_params as u64;
    let mut first = 0x7000u32;
    let mut out = V5Run {
        losses: Vec::new(),
        norms: Vec::new(),
        weights: Vec::new(),
        g: Vec::new(),
        sent_mid: 0,
        checks: Vec::new(),
    };
    for step in 1..=steps {
        for i in 0..n {
            let (x, y) = &data[(step as usize - 1) * n + i];
            let plan = one.rebatch(x).unwrap();
            for (va, b) in plan.batch_uploads(x, y).unwrap() {
                cp.mem.write(va, &b);
            }
            let last = i + 1 == n;
            let nog = mode != V5Mode::Today && i > 0;
            let z = if nog {
                let l0 = plan
                    .step_mixed_accum(Recipe::AdamW513, &opt, step, scale(), n)
                    .unwrap();
                let c0 = ga::opt_start(&l0).unwrap();
                let map = ga::no_g_map(&l0[..c0], plan.g, plan.n_params).unwrap();
                let ng = NoG::new(&plan, n, &map).unwrap();
                assert_eq!(ng.tab, acc.acc, "tab sta unde statea acc");
                let (l, _) = ng
                    .micro(&plan, n - 1, Recipe::AdamW513, &opt, step, scale())
                    .unwrap();
                nog_chain(
                    &plan,
                    os_list(l),
                    base_add,
                    arena,
                    true,
                    mode == V5Mode::NoG,
                )
            } else {
                let l = plan
                    .step_mixed_accum(Recipe::AdamW513, &opt, step, scale(), n)
                    .unwrap();
                nog_chain(&plan, os_list(l), base_g, arena, true, false)
            };
            for (va, b) in &z.tables {
                cp.mem.write(*va, b);
            }
            let sent: &[u64] = if nog && last {
                &z.qmds
            } else {
                &z.qmds[..z.cut]
            };
            if step == 1 && mode != V5Mode::Today {
                let (t, tb) = match &z.add {
                    Some(a) => (a.table, a.table_bytes.clone()),
                    None => (up_mib(z.end), Vec::new()),
                };
                out.checks.push(Some(
                    qt::check_no_g(
                        &z.zone,
                        ZONE,
                        &z.list,
                        &z.qb,
                        z.n_in,
                        sent,
                        (plan.g, bytes),
                        &z.cst,
                        NOGP,
                        t,
                        &tb,
                    )
                    .map_err(|e| format!("{e:?}")),
                ));
            }
            submit(&mut cp, &mut first, &z.zone, sent).unwrap();
            let mut mid = sent.len();
            if mode == V5Mode::Today {
                if i == 0 {
                    // the copy acc = g (by the host here: the same bytes as the copy program, T495)
                    let mut gb = vec![0u8; bytes as usize];
                    cp.mem.read(one.g, &mut gb).unwrap();
                    cp.mem.write(acc.acc, &gb);
                } else {
                    let (vz, vq) = if last {
                        vadd((acc.acc, one.g, one.g), "adunare:final")
                    } else {
                        vadd((acc.acc, one.g, acc.acc), "adunare:acc")
                    };
                    submit(&mut cp, &mut first, &vz, &vq).unwrap();
                    mid += vq.len();
                    if last {
                        submit(&mut cp, &mut first, &z.zone, &z.qmds[z.cut..]).unwrap();
                    }
                }
            }
            if step == 1 && i == 1 {
                out.sent_mid = mid;
            }
            if last {
                out.g
                    .push(bits(&cp.mem.read_f32s(one.g, one.n_params).unwrap()));
            }
            let rows = cp.mem.read_f32s(plan.loss_rows, B * T).unwrap();
            out.losses.push(ts::Outcome::mean_loss(&rows).to_bits());
        }
        out.norms
            .push(cp.mem.read_f32s(one.res, 1).unwrap()[0].to_bits());
    }
    out.weights = bits(&cp.mem.read_f32s(one.w, one.n_params).unwrap());
    out
}

/// T510a (V5-22, V5-24), SIMULARE: n = 4, 3 steps, 12 different batches, the OS chain with the head — the plan without
/// `acc` with step (4b) = today's shared path bit for bit (the 12 losses, the 3 norms, the weights, the sum in `g` after
/// every step); the same chain without `finish_no_g` erases the sum (V5-24); the guard passes the right zones and
/// refuses the unapplied ones.
#[test]
fn t510a_nog_whole_step_same_bits() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (n, steps) = (4usize, 3u32);
    let a = sim_run_v5(n, steps, V5Mode::Today);
    let b = sim_run_v5(n, steps, V5Mode::NoG);
    let c = sim_run_v5(n, steps, V5Mode::NoGUnapplied);
    let differ = |x: &[u32], y: &[u32]| x.iter().zip(y).filter(|(p, q)| p != q).count();
    eprintln!(
        "kt c510a SIMULARE: n = {n}, {steps} pasi, 12 loturi diferite, cap + -wqa -cst -pmax: QMD pe micro-lotul 1 azi {} (cu vadd), fara g {}; paza fara g {:?}; fara semne {:?}; pierderile [{}]; greutati diferite fara semne {} din {}",
        a.sent_mid,
        b.sent_mid,
        b.checks,
        c.checks,
        b.losses
            .iter()
            .map(|x| format!("{:.6}", f32::from_bits(*x)))
            .collect::<Vec<_>>()
            .join(", "),
        differ(&c.weights, &a.weights),
        a.weights.len()
    );
    // V5-22
    assert_eq!(a.losses, b.losses, "V5-22: cele 12 pierderi");
    assert_eq!(a.norms, b.norms, "V5-22: normele celor 3 pasi");
    assert_eq!(a.g, b.g, "V5-22: suma din g dupa fiecare pas");
    assert_eq!(a.weights, b.weights, "V5-22: greutatile dupa pasul 3");
    // V5-25 on the mini model: as many QMDs per micro-batch 1 … n−1 as today (today's separate vadd counted)
    assert_eq!(a.sent_mid, b.sent_mid, "V5-25: aceleasi QMD pe micro-lot");
    // the guard on the run: micro-batch 0 → 0, 1 … n−1 → every sign; unapplied → refused
    let nd = b.checks[1].clone().unwrap().unwrap();
    assert!(nd > 0);
    assert_eq!(b.checks[0], Some(Ok(0)), "V5-23: micro-lotul 0");
    assert!(b.checks[1..].iter().all(|x| *x == Some(Ok(nd))), "V5-23");
    assert_eq!(c.checks[0], Some(Ok(0)));
    assert!(
        c.checks[1..]
            .iter()
            .all(|x| matches!(x, Some(Err(e)) if e.contains("semn neaplicat"))),
        "V5-23: lantul fara finish_no_g refuzat"
    );
    // V5-24
    assert_ne!(c.weights, a.weights, "V5-24: fara semne suma se sterge");
    assert_ne!(c.g[0], a.g[0], "V5-24: g dupa pasul 1");
}

/// T539 VA-4 (C-216 E a, `docs/C-216_E_ECONOMII_24.md`, prediction pushed before this test, `607d8b3`), SIMULARE:
/// T510a's run at **n = 8** (the 3 × 8 accumulation), 1 step, 8 different batches: the plan without `acc` = today's
/// shared path bit for bit (the 8 losses, the norm, the sum in `g`, the weights); the guard; the unapplied witness.
#[test]
fn t539_nog_n8_same_bits() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (n, steps) = (8usize, 1u32);
    let a = sim_run_v5(n, steps, V5Mode::Today);
    let b = sim_run_v5(n, steps, V5Mode::NoG);
    let c = sim_run_v5(n, steps, V5Mode::NoGUnapplied);
    let differ = |x: &[u32], y: &[u32]| x.iter().zip(y).filter(|(p, q)| p != q).count();
    let nd = b.checks[1].clone().and_then(|r| r.ok());
    let va4 = a.losses == b.losses
        && a.losses.len() == 8
        && a.norms == b.norms
        && a.g == b.g
        && a.weights == b.weights
        && b.checks[0] == Some(Ok(0))
        && nd.is_some_and(|k| k > 0 && b.checks[1..].iter().all(|x| *x == Some(Ok(k))))
        && c.weights != a.weights
        && c.checks[1..]
            .iter()
            .all(|x| matches!(x, Some(Err(e)) if e.contains("semn neaplicat")));
    eprintln!(
        "kt T539 VA-4 SIMULARE n = 8: pierderile [{}]; paza {:?}; fara semne: greutati diferite {} din {} -> {va4}",
        b.losses
            .iter()
            .map(|x| format!("{:.6}", f32::from_bits(*x)))
            .collect::<Vec<_>>()
            .join(", "),
        b.checks,
        differ(&c.weights, &a.weights),
        a.weights.len()
    );
    assert!(va4, "T539 VA-4");
}

/// T510b (V5-21, V5-23, V5-25), CALCUL on #513 lot 6 (the chain `-wqa -cst -pmax`, nothing runs): `finish_no_g` on the
/// list of micro-batches 1 … n−1 moves exactly the 48 dW products and the one `colsum_tab` (98 entries, all "add"),
/// nothing else in the zone; the guard and the refusals; the launches and the bytes the additions move.
#[test]
fn t510b_513_nog_chain() {
    use nvidia_ga104::colsum_tab::ENTRY_BYTES;
    use nvidia_ga104::grad_accum::{self as ga, NoG};
    let nq = nvidia_rm570::QMD_SIZE;
    let (plan, l1) = list_513(6, true);
    let opt = AdamW::new(&[], 1e-3, 0.9, 0.999, 1e-8, 0.1);
    let n = 4usize;
    let cut1 = ga::opt_start(&l1).unwrap();
    let map = ga::no_g_map(&l1[..cut1], plan.g, plan.n_params).unwrap();
    let ng = NoG::new(&plan, n, &map).unwrap();
    let arena = (VA + (1 << 30), ng.end - (VA + (1 << 30)));
    let base = up_mib(ng.end);
    let (la, _) = ng
        .micro(&plan, n - 1, Recipe::AdamW513, &opt, 1, LOSS_SCALE_513)
        .unwrap();
    let l0 = plan
        .step_mixed_accum(Recipe::AdamW513, &opt, 1, LOSS_SCALE_513, n)
        .unwrap();
    let z = nog_chain(&plan, os_list(la.clone()), base, arena, false, true);
    let zb = nog_chain(&plan, os_list(la.clone()), base, arena, false, false);
    let z0 = nog_chain(&plan, os_list(l0), base, arena, false, false);
    let r = z.add.clone().unwrap();
    let g = (plan.g, 4 * plan.n_params as u64);
    // V5-21
    assert_eq!(r.dw.len(), 48, "V5-21: 48 dW pe rs_res");
    assert_eq!(r.sums, 98, "V5-21: 98 de sume");
    assert_eq!(z.qmds, zb.qmds, "V5-21: lista QMD-urilor neschimbata");
    assert_eq!(
        z.before, zb.zone,
        "V5-21: zona de dinainte = lantul fara 4b"
    );
    let moved: Vec<u64> = r.dw.iter().copied().chain([r.tab_qmd]).collect();
    let inside = |o: usize| {
        moved.iter().any(|&q| {
            let qo = (q - ZONE) as usize;
            o + 0x800 >= qo && o < qo + nq
        })
    };
    let diff: Vec<usize> = (0..z.zone.len())
        .filter(|&o| z.zone[o] != zb.zone[o])
        .collect();
    assert_eq!(z.zone.len(), zb.zone.len());
    assert!(
        diff.iter().all(|&o| inside(o)),
        "V5-21: nimic altceva schimbat"
    );
    let touched = moved
        .iter()
        .filter(|&&q| {
            let qo = (q - ZONE) as usize;
            diff.iter().any(|&o| o + 0x800 >= qo && o < qo + nq)
        })
        .count();
    assert_eq!(touched, 49, "V5-21: 48 dW + colsum_tab schimbate");
    let tb = &r.table_bytes;
    assert_eq!(tb.len(), ENTRY_BYTES * 98);
    assert!(
        tb.as_chunks::<ENTRY_BYTES>()
            .0
            .iter()
            .all(|e| u32::from_le_bytes([e[28], e[29], e[30], e[31]]) == 1),
        "V5-21: toate intrarile aduna"
    );
    let kinds_res = z
        .kinds
        .iter()
        .filter(|k| matches!(k, Q8Kind::Product { prog } if *prog == "mm_s8_v9n_nt_rs_res"))
        .count();
    let kinds_res0 = zb
        .kinds
        .iter()
        .filter(|k| matches!(k, Q8Kind::Product { prog } if *prog == "mm_s8_v9n_nt_rs_res"))
        .count();
    assert_eq!(kinds_res - kinds_res0, 48, "V5-21: felurile");
    // V5-23
    let chk = |zone: &[u8], zz: &NoGZone, sent: &[u64], t: u64, b: &[u8]| {
        qt::check_no_g(
            zone, ZONE, &zz.list, &zz.qb, zz.n_in, sent, g, &zz.cst, NOGP, t, b,
        )
        .map_err(|e| format!("{e:?}"))
    };
    let sent = &z.qmds[..z.cut];
    assert_eq!(
        chk(&z.zone, &z, sent, r.table, tb),
        Ok(146),
        "V5-23: 48 + 98"
    );
    assert_eq!(chk(&z.zone, &z, &z.qmds, r.table, tb), Ok(146));
    assert_eq!(
        chk(&z0.zone, &z0, &z0.qmds[..z0.cut], r.table, &[]),
        Ok(0),
        "V5-23: micro-lotul 0"
    );
    let e = chk(&zb.zone, &zb, &zb.qmds[..zb.cut], r.table, tb).unwrap_err();
    assert!(e.contains("semn neaplicat"), "V5-23: fara finish_no_g: {e}");
    let revert = |q: u64| {
        let mut x = z.zone.clone();
        let qo = (q - ZONE) as usize;
        x[qo - 0x800..qo + nq].copy_from_slice(&zb.zone[qo - 0x800..qo + nq]);
        x
    };
    let e = chk(&revert(r.dw[17]), &z, sent, r.table, tb).unwrap_err();
    assert!(
        e.contains("semn neaplicat"),
        "V5-23: un dW lasat pe rs: {e}"
    );
    let e = chk(&revert(r.tab_qmd), &z, sent, r.table, tb).unwrap_err();
    assert!(
        e.contains("sumele nu aduna"),
        "V5-23: colsum_tab vechi: {e}"
    );
    let mut tw = tb.clone();
    tw[ENTRY_BYTES * 40 + 28] = 0;
    let e = chk(&z.zone, &z, sent, r.table, &tw).unwrap_err();
    assert!(e.contains("care scrie"), "V5-23: o intrare scrie: {e}");
    let e = chk(&z.zone, &z, sent, r.table + 256, tb).unwrap_err();
    assert!(e.contains("nu citeste tabelul"), "V5-23: alta adresa: {e}");
    // finish_no_g's refusals leave the zone as it was
    let t = up_mib(z.end);
    let mut x = z0.zone.clone();
    let e = qt::finish_no_g(
        &mut x,
        ZONE,
        &z0.list,
        &z0.qb,
        z0.n_in,
        (z0.qmds.clone(), z0.kinds.clone()),
        g,
        &z0.cst,
        NOGP,
        t,
    )
    .unwrap_err();
    assert!(format!("{e:?}").contains("micro-lotul 0"), "V5-23: {e:?}");
    assert_eq!(x, z0.zone);
    let zn = nog_chain_cst(&plan, os_list(la.clone()), base, arena, false, false, false);
    let mut x = zn.zone.clone();
    let e = qt::finish_no_g(
        &mut x,
        ZONE,
        &zn.list,
        &zn.qb,
        zn.n_in,
        (zn.qmds.clone(), zn.kinds.clone()),
        g,
        &zn.cst,
        NOGP,
        t,
    )
    .unwrap_err();
    assert!(
        format!("{e:?}").contains("colsum_tab"),
        "V5-23: fara -cst: {e:?}"
    );
    assert_eq!(x, zn.zone);
    let mut x = zb.zone.clone();
    for bad_t in [zb.cst.base, plan.g + 4096, t + 4] {
        let e = qt::finish_no_g(
            &mut x,
            ZONE,
            &zb.list,
            &zb.qb,
            zb.n_in,
            (zb.qmds.clone(), zb.kinds.clone()),
            g,
            &zb.cst,
            NOGP,
            bad_t,
        );
        assert!(e.is_err(), "V5-23: tabelul la {bad_t:#x}");
    }
    assert_eq!(x, zb.zone);
    // V5-25
    assert_eq!(
        z.cut,
        z0.cut + 1,
        "V5-25: + vadd pe tabel (azi + vadd pe tot g)"
    );
    let dw_bytes: u64 = la[..ga::opt_start(&la).unwrap()]
        .iter()
        .filter_map(|l| match l {
            MixedLaunch::Tc { tag, args, .. }
                if *tag != "inapoi:cap-dW" && tag.ends_with("-dW") =>
            {
                Some(4 * u64::from(args.m) * u64::from(args.n))
            }
            _ => None,
        })
        .sum();
    let sum_bytes: u64 = tb
        .as_chunks::<ENTRY_BYTES>()
        .0
        .iter()
        .map(|e| 4 * u64::from(u32::from_le_bytes([e[20], e[21], e[22], e[23]])))
        .sum();
    let today = ga::Accum::vadd_traffic(plan.n_params);
    let tab_vadd = ga::Accum::vadd_traffic((ng.table.1 / 4) as usize);
    let now = dw_bytes + sum_bytes + tab_vadd;
    eprintln!(
        "kt c510b CALCUL: #513 lot 6: {} dW + colsum_tab mutate ({} sume); QMD pana la taietura {} (micro-lotul 0: {}); octeti pe micro-lot azi {today}, acum {now} (dW {dw_bytes} + sume {sum_bytes} + vadd tabel {tab_vadd})",
        r.dw.len(),
        r.sums,
        z.cut,
        z0.cut
    );
    assert_eq!(today, 1_176_385_536, "V5-25: azi");
    assert_eq!(dw_bytes, 339_738_624, "V5-25: dW");
    assert_eq!(sum_bytes, 485_376, "V5-25: sume");
    assert_eq!(tab_vadd, 150_994_944, "V5-25: vadd pe tabel");
    assert_eq!(now, 491_218_944, "V5-25: acum");
}

// ------------------------------------------------------------------ C-210 L-3 (session 510): T522
// R-3 (`dlogits` and `dwide` out of the arena, `Plan::with_dead_zones_out`) on the patch plan: the night's row has
// `--faza-bucati`, and the R-3 arena was only built and tested on the token plan. Here: the patch arena of #513 and
// the switch to tokens (CALCUL), then the OS's patch chain (head v10 + f16, `xent_ko16`, `-wqa -cst -pmax`) with the
// shared zones and `weights_once`, with and without R-3 (SIMULARE). Predictions L3-1…L3-6 written before this code:
// `docs/C-210_L3_R3_PE_BUCATI.md` §2. Nothing here ran on a board.

/// The guard window of T522: the OS's (`DEAD_GUARD_513` = `VA_BASE + VA_SIZE` = 0x101000000000, P6-613), far from every zone and area of this board. A
/// first try at `VA + 4 GiB` (0x11_0000_0000) was refused by `check` on the `-cst` table: two neighbouring u32 there,
/// 0x80 and 0x11, read as one 4-aligned 64-bit word, look like `guard + 0x80` — the check fails closed, as written
/// (`dead_zones.rs`); the OS's address, with 0x1010 in the high half, does not meet such small pairs here.
const GUARD_L3: u64 = VA + nvidia_ga104::mmu::VA_SIZE;
const _: () = assert!(GUARD_L3 == 0x1010_0000_0000);

/// T522a (L3-1, L3-2), CALCUL: the #513 patch arena (batch 6, n = 128, K = 4) and MINI's, with R-3; the switch
/// patches → tokens keeps w, g, m, v at the same addresses with R-3 on both plans.
#[test]
fn t522a_patch_arena_and_switch() {
    let mut g = Rng(0x0522_0000_2026_1225);
    let mut toks = |n: usize| -> Vec<u32> {
        (0..n)
            .map(|_| (g.next() % train::M513.vocab as u64) as u32)
            .collect()
    };
    let w513 = toks(6 * 129 * 4);
    let i513 = toks(6 * 512);
    let opts = |p: Plan| {
        p.with_colsum_split()
            .with_fused_back()
            .with_fused_gelu()
            .with_fused_gelu_fwd()
            .with_fused_res_fwd()
    };
    let pp = opts(Plan::new_patches_resident_tiles3(train::M513, 6, 128, 4, &w513, HEAP).unwrap());
    let tp = opts(Plan::new_tiles3(train::M513, 6, 512, &i513, HEAP).unwrap());
    let pr = pp.clone().with_dead_zones_out(GUARD_L3).unwrap();
    let tr = tp.clone().with_dead_zones_out(GUARD_L3).unwrap();
    let (dp, dt) = (pr.dead_zones().unwrap(), tr.dead_zones().unwrap());
    // L3-1
    let saved = pp.bytes() - pr.bytes();
    let w = MINI_PATCH_K;
    let wnd = patch_windows(w);
    let mp = patch_plan_mini(w, &wnd, true);
    let mr = mp.clone().with_dead_zones_out(GUARD_L3).unwrap();
    let md = mr.dead_zones().unwrap();
    println!(
        "kt t522a L3-1 CALCUL #513 pe bucati: arena {:.4} -> {:.4} MiB (-{saved} octeti = {:.4} MiB: dlogits {} + dwide {}); pe simboluri -{} octeti; MINI pe bucati -{} (dlogits {} + dwide {})",
        pp.bytes() as f64 / (1u64 << 20) as f64,
        pr.bytes() as f64 / (1u64 << 20) as f64,
        saved as f64 / (1u64 << 20) as f64,
        dp.dlogits_bytes,
        dp.dwide_bytes,
        tp.bytes() - tr.bytes(),
        mp.bytes() - mr.bytes(),
        md.dlogits_bytes,
        md.dwide_bytes
    );
    // L3-1 as written (§2): 59 768 832 bytes — the two zones without their 256-byte gaps. Measured here: 512 more
    // (50 331 648 + 256 and 9 437 184 + 256, as R3-1 counted them on tokens): the written rule says NU (our arithmetic).
    let l1_rule = saved == 59_768_832;
    let l1 = saved == (50_331_648 + 256) + (9_437_184 + 256)
        && dp.saved() == saved
        && pr.dlogits == GUARD_L3
        && pr.dwide == GUARD_L3 + dp.dlogits_bytes
        && pr.patch_k() == 4
        && mp.bytes() - mr.bytes() == md.saved();
    // L3-2
    let st = |p: &Plan| (p.w, p.g, p.m, p.v);
    let (g0, gl) = dp.window();
    let (h0, hl) = dt.window();
    let l2 = st(&pr) == st(&tr) && st(&pr) == st(&pp) && st(&tr) == st(&tp) && g0 == h0 && gl <= hl;
    println!(
        "kt t522a L3-2 CALCUL: w, g, m, v la aceleasi adrese (R-3 pe ambele: {}); fereastra pe bucati {:#x} + {gl}, pe simboluri {:#x} + {hl} | L3-1 dupa regula scrisa {} (cu golurile de 256: {}) | L3-2 {}",
        st(&pr) == st(&tr),
        g0,
        h0,
        if l1_rule { "DA" } else { "NU" },
        if l1 { "DA" } else { "NU" },
        if l2 { "DA" } else { "NU" }
    );
    assert!(!l1_rule && l1, "L3-1: -57,0005 MiB, cu cele doua goluri");
    assert!(l2, "L3-2");
}

/// K of T522's MINI patch plan (the night's K).
const MINI_PATCH_K: usize = 4;

/// The windows of micro-batch `j` of T522 (12 different sets: 3 steps × 4).
fn l3_windows(j: usize) -> Vec<u32> {
    let mut g = Rng(0x0522_0000_0000_0000 + j as u64);
    (0..B * (T + 1) * MINI_PATCH_K)
        .map(|_| (g.next() % MINI.vocab as u64) as u32)
        .collect()
}

#[derive(Debug, PartialEq)]
struct L3Run {
    losses: Vec<u32>,
    norms: Vec<u32>,
    weights: Vec<u32>,
    acc: Vec<u32>,
    m: Vec<u32>,
    v: Vec<u32>,
    /// QMDs `weights_once` left out, per step.
    gone: Vec<usize>,
}

/// What T522 saw of the guard window (R-3 runs only).
#[derive(Debug, Default)]
struct L3Guard {
    /// `dead_zones::check` passed on every micro-batch's final list.
    checks_ok: usize,
    /// Quiet launches counted per list (each should be 1: `xent_ko16`).
    quiet: Vec<usize>,
    /// Pages of the guard window the model holds after the run (0 = nothing wrote there).
    pages: usize,
}

/// The OS's patch chain on MINI (K = 4), `n`-fold accumulation on the shared zones (every micro-batch on the plan with
/// g; `acc = g` after micro-batch 0), 3 steps, 12 window sets; `once` = `weights_once`, `r3` = R-3 on the plan.
fn sim_run_l3(n: usize, steps: u32, once: bool, r3: bool, head: bool) -> (L3Run, L3Guard) {
    use nvidia_ga104::dead_zones as dz;
    use nvidia_ga104::grad_accum::{self as ga, Accum};
    let x = os_chain(head);
    let params = initial();
    let w0 = l3_windows(0);
    let base = patch_plan_mini(MINI_PATCH_K, &w0, true);
    let one = if r3 {
        base.with_dead_zones_out(GUARD_L3).unwrap()
    } else {
        base
    };
    let acc = Accum::new(&one, n).unwrap();
    let mut cp = board_q8_full_patch_head();
    for (va, b) in one.uploads_patches(&params, &w0).unwrap() {
        cp.mem.write(va, &b);
    }
    for (va, b) in acc.uploads(&one) {
        cp.mem.write(va, &b);
    }
    for (va, b) in acc.mixed_uploads(&one, scale()).unwrap() {
        cp.mem.write(va, &b);
    }
    let arena_end = acc.end.max(HEAP + one.bytes());
    let base_g = up_mib(arena_end);
    let vadd = |o: (u64, u64, u64), tag| {
        let l = Plan::vadd_launch(o, one.n_params, tag).unwrap();
        ts::pack(&[l], prog_va, ZONE).unwrap()
    };
    let opt = AdamW::new(&params, LR, 0.9, 0.999, 1e-8, 0.1);
    let mut first = 0x7000u32;
    let mut out = L3Run {
        losses: Vec::new(),
        norms: Vec::new(),
        weights: Vec::new(),
        acc: Vec::new(),
        m: Vec::new(),
        v: Vec::new(),
        gone: Vec::new(),
    };
    let mut guard = L3Guard::default();
    for step in 1..=steps {
        let mut gone = 0usize;
        for i in 0..n {
            let wnd = l3_windows((step as usize - 1) * n + i);
            let plan = one.rebatch_patches(&wnd).unwrap();
            for (va, b) in plan.batch_uploads_patches(&wnd).unwrap() {
                cp.mem.write(va, &b);
            }
            let z = q8x_accum_zone(&plan, &opt, step, n, base_g, arena_end, &x);
            for (va, b) in &z.tables {
                cp.mem.write(*va, b);
            }
            if let Some(d) = plan.dead_zones() {
                let t: Vec<(u64, &[u8])> = z.tables.iter().map(|(a, b)| (*a, &b[..])).collect();
                match dz::check(&z.zone, ZONE, &z.qmds, &t, &d, &[PXKO]) {
                    Ok(s) => {
                        guard.checks_ok += 1;
                        guard.quiet.push(s.quiet);
                    }
                    Err(e) => panic!("pasul {step}, micro-lotul {i}: {}", e.line()),
                }
            }
            let before = &z.qmds[..z.cut];
            let (q, g) = if once {
                let mask = ga::weight_copy_mask_q8(&z.kinds[..z.cut]);
                ga::weights_once(before, &mask, i, n).unwrap()
            } else {
                (before.to_vec(), 0)
            };
            gone += g;
            submit(&mut cp, &mut first, &z.zone, &q)
                .unwrap_or_else(|e| panic!("pasul {step}, micro-lotul {i}: {e}"));
            if i == 0 {
                // acc = g (by the host here: the same bytes as the copy program, T495)
                let mut gb = vec![0u8; 4 * one.n_params];
                cp.mem.read(one.g, &mut gb).unwrap();
                cp.mem.write(acc.acc, &gb);
            } else {
                let last = i + 1 == n;
                let (vz, vq) = if last {
                    vadd((acc.acc, one.g, one.g), "adunare:final")
                } else {
                    vadd((acc.acc, one.g, acc.acc), "adunare:acc")
                };
                submit(&mut cp, &mut first, &vz, &vq).unwrap();
                if last {
                    submit(&mut cp, &mut first, &z.zone, &z.qmds[z.cut..])
                        .unwrap_or_else(|e| panic!("pasul {step}, optimizatorul: {e}"));
                }
            }
            let rows = cp.mem.read_f32s(plan.loss_rows, B * T).unwrap();
            out.losses.push(ts::Outcome::mean_loss(&rows).to_bits());
        }
        out.norms
            .push(cp.mem.read_f32s(one.res, 1).unwrap()[0].to_bits());
        out.gone.push(gone);
    }
    out.weights = bits(&cp.mem.read_f32s(one.w, one.n_params).unwrap());
    out.acc = bits(&cp.mem.read_f32s(acc.acc, one.n_params).unwrap());
    out.m = bits(&cp.mem.read_f32s(one.m, one.n_params).unwrap());
    out.v = bits(&cp.mem.read_f32s(one.v, one.n_params).unwrap());
    if let Some(d) = one.dead_zones() {
        let (g0, gl) = d.window();
        let page = 4096u64;
        let mut a = g0 - g0 % page;
        while a < g0 + gl {
            if cp.mem.read(a, &mut [0u8; 1]).is_ok() {
                guard.pages += 1;
            }
            a += page;
        }
    }
    (out, guard)
}

/// T522b (L3-3, L3-4, L3-5), SIMULARE: the OS's patch chain with the shared zones + `weights_once`, n = 4, 3 steps,
/// 12 window sets: R-3 = without R-3 bit for bit; `weights_once` = the shared zones without it; `check` passes on
/// every final list with one quiet launch (`xent_ko16`), and the guard window has no page after the run.
#[test]
fn t522b_patch_chain_shared_once_r3_same_bits() {
    let _serial = Q8_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (n, steps) = (4usize, 3u32);
    let (want, _) = sim_run_l3(n, steps, true, false, true);
    let (got, gd) = sim_run_l3(n, steps, true, true, true);
    let (plain, _) = sim_run_l3(n, steps, false, false, true);
    println!(
        "kt t522b SIMULARE K = 4, n = {n}, {steps} pasi, 12 seturi de ferestre, zone comune + weights_once: pierderi [{}]; scoase pe pas {:?} (R-3) / {:?} (martor); check {} liste, tacute {:?}; pagini in fereastra dupa rulare {}",
        got.losses
            .iter()
            .map(|x| format!("{:.6}", f32::from_bits(*x)))
            .collect::<Vec<_>>()
            .join(", "),
        got.gone,
        want.gone,
        gd.checks_ok,
        gd.quiet,
        gd.pages
    );
    let l3 = got.losses == want.losses
        && got.norms == want.norms
        && got.weights == want.weights
        && got.acc == want.acc
        && got.m == want.m
        && got.v == want.v;
    let l4 = got.gone == want.gone
        && want.gone.iter().all(|g| *g > 0)
        && plain.gone == vec![0; steps as usize]
        && plain.losses == want.losses
        && plain.norms == want.norms
        && plain.weights == want.weights
        && plain.acc == want.acc
        && plain.m == want.m
        && plain.v == want.v;
    let l5 =
        gd.checks_ok == n * steps as usize && gd.quiet.iter().all(|q| *q == 1) && gd.pages == 0;
    println!(
        "kt t522b L3-3 {} | L3-4 {} | L3-5 {}",
        if l3 { "DA" } else { "NU" },
        if l4 { "DA" } else { "NU" },
        if l5 { "DA" } else { "NU" }
    );
    assert_eq!(got, want, "L3-3: R-3 = fara R-3 la bit");
    assert!(l4, "L3-4");
    assert!(l5, "L3-5");
}

/// T522c (L3-6), CALCUL on the packed list: the R-3 patch plan without the f16 head (the error stays `xent_k`, which
/// loads and writes `dlogits`): `check` refuses the list at cbuf + 0x38 of `xent_k` with the guard — Z-2 on patches.
#[test]
fn t522c_patch_old_error_refused() {
    use nvidia_ga104::dead_zones::{self as dz, Violation};
    let w0 = l3_windows(0);
    let plan = patch_plan_mini(MINI_PATCH_K, &w0, true)
        .with_dead_zones_out(GUARD_L3)
        .unwrap();
    let d = plan.dead_zones().unwrap();
    let opt = AdamW::new(&initial(), LR, 0.9, 0.999, 1e-8, 0.1);
    let end = HEAP + plan.bytes();
    let z = q8x_accum_zone(&plan, &opt, 1, 1, up_mib(end), end, &os_chain(false));
    let t: Vec<(u64, &[u8])> = z.tables.iter().map(|(a, b)| (*a, &b[..])).collect();
    let v = dz::check(&z.zone, ZONE, &z.qmds, &t, &d, &[PXKO]);
    println!(
        "kt t522c L3-6 fara capul f16: {:?}",
        v.map_err(|x| x.line())
    );
    let l6 = matches!(v, Err(Violation::Qmd { prog, at: 0x38, word, .. }) if prog == prog_va(Prog::XentK) && word == GUARD_L3);
    println!("kt t522c L3-6 {}", if l6 { "DA" } else { "NU" });
    assert!(l6, "L3-6");
}
