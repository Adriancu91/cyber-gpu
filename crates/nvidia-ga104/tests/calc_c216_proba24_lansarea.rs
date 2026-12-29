//! T549 (C-216, nota centrului 29 dec 18:30, proba-24 a treia: lansarea 2868 din 7633 a pasului 11 nu s-a terminat, Xid 31,
//! VA-ul defectului 0xf49313000 / 0xf66b45000; `docs/C-216_PROBA24_LANSAREA_2868.md`). CALCUL only, host: the whole step of
//! the probe (24 x 768, patch phase 3 x 128 x K 4, 8 micro-batches on the shared zones, `--greutati-o-data`, the RAM path)
//! rebuilt with the library the OS uses — the same plan options, the same packer, the same finishes (v10, the head, the
//! patch head `xent_ko16`, `-wq -wqa -cst -pmax`), the same RAM copies — then laid out with
//! [`nvidia_ga104::grad_accum::SharedStepLayout`] as the OS sends it (P6-447 / P6-600). Program addresses are made up;
//! nothing here runs on (or simulates) the board. This is the reproducible form of the session's count, not a prediction:
//! the predictions of the next probe (LZ-1…LZ-5) are in the note, written before any new board number.
#![allow(dead_code)]

use gpu_compute::train::{AdamW, Recipe};
use nvidia_ga104::mm_tc_v8 as t8;
use nvidia_ga104::q8_train as qt;
use nvidia_ga104::train_step::{self as ts, MixedLaunch, Plan, Prog};
use nvidia_ga104::{v10_head as vh, v10_step as vs};
use nvidia_rm570::regs::qmd_v03_00 as q;

const VA: u64 = nvidia_ga104::mmu::VA_BASE;
const ZONE: u64 = VA + 0x20_0000;
const ARENA: u64 = VA + (1 << 30);
/// The guard window: far above everything the step maps (made up; on the board the OS picks an unmapped hole).
const GUARD: u64 = VA + (64 << 30);
const MIB: f64 = (1u64 << 20) as f64;

/// A made-up, aligned program address: slot `i` (the QMDs only carry it).
const fn at(i: u64) -> u64 {
    VA + 0x40_0000 + 0x2_0000 * i
}

fn up_mib(x: u64) -> u64 {
    x.div_ceil(1 << 20) << 20
}

/// Everything the step maps after the arena, as the OS lays it out (T473's order).
struct Areas {
    wq: qt::WqArea,
    dyx: qt::DyxArea,
    cst: qt::CstArea,
    pmax: qt::PmaxArea,
}

struct Step {
    init: Vec<u64>,
    zone: Vec<u8>,
    qmds: Vec<u64>,
    areas: Areas,
}

fn step(
    plan: &Plan,
    after_arena: u64,
    l: Vec<MixedLaunch>,
    via: &nvidia_ga104::batch_ram::ViaRam,
) -> Step {
    let list: Vec<MixedLaunch> =
        ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(l).unwrap()).unwrap()).unwrap();
    let prog = |p: Prog| at(p.index() as u64);
    let (mut z, qmds, picks) =
        nvidia_ga104::batch_ram::pack_mixed_fast_via_ram_attn14_tiered_nt_filled(
            &list,
            prog,
            &ts::TcPrograms {
                tc: at(60),
                pf: at(61),
                v4: at(62),
                gelu: at(63),
            },
            at(64),
            at(65),
            at(66),
            Some(ts::V8Programs {
                v8: at(67),
                v8n: at(68),
                sms: 48,
                rates: t8::RATES_OS500,
            }),
            t8::LONG_K_OS503,
            at(69),
            Some(ts::GeluFast {
                v7: at(70),
                v8: at(71),
                v8n: at(72),
            }),
            at(73),
            Some(ts::GeluFwdFast {
                v7: at(74),
                v8: at(75),
                v8n: at(76),
            }),
            Some(ts::ResFast {
                v7: at(77),
                v8: at(78),
                v8n: at(79),
                v8r: at(80),
            }),
            Some(ts::V9Programs {
                nn: at(81),
                nt: at(82),
                tn: at(83),
                n_nn: at(84),
                n_nt: at(85),
                n_tn: at(86),
            }),
            Some(ts::AttnTcProgram::Tc16(at(87))),
            Some(ts::AttnTcFast::V4(at(88))),
            ts::Attn0Programs { tc: at(89), v4: 0 },
            ts::V9TierWide {
                step: ts::V9Step::PerLaunch,
                wide_nt: true,
                wide_tn: true,
            },
            at(120),
            ZONE,
            via,
        )
        .unwrap();
    let n_in = via.copies_in.len();
    let bytes = 4 * plan.n_params as u64;
    let (w, g) = ((plan.w, bytes), (plan.g, bytes));
    let base = after_arena;
    let p = qt::plan(&list, w, g, base).unwrap();
    let f16 = up_mib(p.base + p.bytes);
    let v = qt::plan_v10_head(&list, &p, w, f16).unwrap();
    let v10 = vs::V10Programs {
        v10_nt: at(90),
        v10n_nt: at(91),
        ln_fwd_h16: at(92),
        f16_copy: at(93),
    };
    let (q1, _) = vs::finish(&mut z, ZONE, &list, &qmds, n_in, &picks, &v, v10).unwrap();
    let first = n_in + v.copies.len();
    let cap = up_mib(f16 + v.f16_bytes);
    let h = vh::plan(&list, &v, cap, true).unwrap();
    let hp = vh::HeadPrograms {
        v10_tn: at(94),
        v10n_nn: at(95),
        f16_copy: at(93),
    };
    let (q2, k2) = vh::finish(&mut z, ZONE, &list, &q1, first, &picks, &h, hp).unwrap();
    let (q3, _) =
        nvidia_ga104::v10_xent_ko16::finish(&mut z, ZONE, &list, &q2, &k2, first, &h, at(111))
            .unwrap();
    let (qb, n_in, after) = (q3, first, up_mib(cap + h.f16_bytes));
    let (q8, wq) = (
        qt::Q8Programs {
            rows: at(96),
            colmax: at(97),
            cols_t: at(98),
            ln_fwd_q8: at(99),
            rs: at(100),
            rs_res: at(101),
            rs_geluf: at(102),
            rs_gelu: at(103),
        },
        qt::WqPrograms {
            wmax: at(104),
            wscale: at(105),
            wq: at(106),
        },
    );
    let a = p.wq_area(after, w, g).unwrap();
    let d = p.dyx_area(up_mib(a.table + a.bytes), w, g, &a).unwrap();
    let mut av = vec![
        (ARENA, plan.bytes()),
        (p.base, p.bytes),
        (f16, after - f16),
        (a.table, a.bytes),
        (d.base, d.bytes),
    ];
    let c = qt::cst_area(&list, up_mib(d.base + d.bytes), &av).unwrap();
    av.push((c.base, c.bytes));
    let m = p
        .pmax_area(&d, up_mib(c.base + c.bytes), w, g, &av)
        .unwrap();
    let o = qt::finish_wq_dyx(
        &mut z, ZONE, &list, &qb, n_in, &picks, &p, q8, &a, wq, &d, 3,
    )
    .unwrap();
    let o = qt::finish_cst(&mut z, ZONE, &list, &qb, n_in, o, &c, at(107)).unwrap();
    let pm = qt::PmaxPrograms {
        gelu_pm: at(108),
        geluf_pm: at(109),
        wscale_g: at(110),
    };
    let out = qt::finish_pmax(&mut z, ZONE, &list, &qb, n_in, o, &p, q8, wq, &d, &m, pm).unwrap();
    Step {
        init: qmds.clone(),
        zone: z,
        qmds: out.0,
        areas: Areas {
            wq: a,
            dyx: d,
            cst: c,
            pmax: m,
        },
    }
}

fn qmd_word(zone: &[u8], qva: u64) -> [u32; 64] {
    let off = (qva - ZONE) as usize;
    let mut w = [0u32; 64];
    for (i, c) in zone[off..off + 256].chunks(4).enumerate() {
        w[i] = u32::from_le_bytes(c.try_into().unwrap());
    }
    w
}

fn prog_of(zone: &[u8], qva: u64) -> u64 {
    let w = qmd_word(zone, qva);
    u64::from(q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_LOWER.get(&w))
        | u64::from(q::NVC6C0_QMDV03_00_PROGRAM_ADDRESS_UPPER.get(&w)) << 32
}

use nvidia_ga104::grad_accum::{Accum, SharedStepLayout, StepSpot};
use nvidia_ga104::model_mare as mm;
/// MĂSURAT (both rows, `ciclu-auto-20261229-1813.txt` / `-1818.txt`): 7 633 QMDs per step, 7 661 before
/// `--greutati-o-data` (-28), launch 2868 (1-based) not finished, the emb table = `w` at 0x10_34ba_b000 (P6-674 map).
const MEASURED_QMDS: usize = 7633;
const STOPPED: usize = 2868;
const W_BOARD: u64 = 0x10_34ba_b000;
const FAULTS: [u64; 2] = [0xf_4931_3000, 0xf_66b4_5000];

#[test]
fn t549_proba24_launch_2868() {
    let (b, n, k) = (3usize, 128usize, 4usize);
    let w: Vec<u32> = (0..b * (n + 1) * k)
        .map(|i| ((i as u32) * 7919) % 16_384)
        .collect();
    // The OS's order (`gpu_i14.rs` r. 16630-16655): patches resident on the tiles3 attention, then the rewrites.
    let plan = Plan::new_patches_resident_tiles3(mm::arch(24), b, n, k, &w, ARENA)
        .unwrap()
        .with_colsum_split()
        .with_fused_back()
        .with_fused_gelu()
        .with_fused_gelu_fwd()
        .with_fused_res_fwd();
    let acc = Accum::new(&plan, 8).unwrap();
    let via = nvidia_ga104::batch_ram::via_ram_patches(&plan, &w, VA + (40 << 30)).unwrap();
    let opt = AdamW::new(&[], 1e-3, 0.9, 0.999, 1e-8, 0.1);
    let l = plan
        .step_mixed_accum(Recipe::AdamW513, &opt, 1, ts::LOSS_SCALE_513, 8)
        .unwrap();
    let full =
        ts::attn_fwd_tc_list(ts::attn0_tc_list(ts::attn_tc_list(l.clone()).unwrap()).unwrap())
            .unwrap();
    let cut = nvidia_ga104::grad_accum::opt_start(&full).unwrap();
    let s = step(&plan, up_mib(acc.end), l, &via);
    let n_in = via.copies_in.len();
    // The OS finds the cut again as the QMD of the first `opt:` launch (P6-366 pasul 4 c).
    let pre_cut = s
        .qmds
        .iter()
        .position(|q| *q == s.init[n_in + cut])
        .unwrap();
    let tail = s.qmds.len() - pre_cut;
    // The weight copies `weights_once` leaves out: the block right after the batch copies.
    let weight_copies = 4;
    let lay = SharedStepLayout {
        n: 8,
        pre_cut,
        batch_copies: n_in,
        weight_copies,
        tail,
    };
    let total = lay.total().unwrap();
    let before_once = SharedStepLayout {
        weight_copies: 0,
        ..lay
    }
    .total()
    .unwrap();
    println!(
        "T549 lantul: {} lansari in lista, taietura la {cut}; {} QMD (din care {n_in} copii ale lotului, {tail} dupa taietura); \
         pasul: {before_once} QMD fara --greutati-o-data, {total} cu ea (MASURAT {MEASURED_QMDS})",
        full.len(),
        s.qmds.len()
    );
    assert_eq!((n_in, via.copies_out.len()), (4, 2));
    assert_eq!((pre_cut, tail), (955, 6));
    assert_eq!((before_once, total), (MEASURED_QMDS + 28, MEASURED_QMDS));
    // Launch 2868 (1-based): micro-batch 3 (the 4th of 8), its 5th QMD = QMD 8 of micro-batch 0's list.
    let spot = lay.spot(STOPPED - 1).unwrap().unwrap();
    println!("T549 lansarea {STOPPED}: {spot:?}");
    let StepSpot::Part {
        micro,
        at: pos,
        list_at,
    } = spot
    else {
        panic!("{spot:?}")
    };
    assert_eq!((micro, pos, list_at), (3, 4, 8));
    // QMDs 0-3: the batch copies (copy program); 4-7: the weight copies (f16_copy, q8_wmax, q8_wscale, q8_wq), left out
    // of micro-batches 1-7; 8: the first launch of the forward pass.
    let progs: Vec<u64> = s
        .qmds
        .iter()
        .map(|q| (prog_of(&s.zone, *q).wrapping_sub(at(0))) / 0x2_0000)
        .collect();
    assert_eq!(
        &progs[..9],
        &[
            120,
            120,
            120,
            120,
            93,
            104,
            105,
            106,
            ts::Prog::EmbFwdK.index() as u64
        ]
    );
    let li = s.init.iter().position(|q| *q == s.qmds[list_at]).unwrap() - n_in;
    let MixedLaunch::Std(x) = &full[li] else {
        panic!()
    };
    assert_eq!((x.tag, x.prog), ("inainte:incorporari", ts::Prog::EmbFwdK));
    // Its arguments (emb_fwd_k cbuf: tok 0x28, emb 0x30): the windows of the plan, the token table = the start of w.
    let rd = |o: usize| u64::from_le_bytes(x.cbuf[o..o + 8].try_into().unwrap());
    assert_eq!((rd(0x28), rd(0x30)), (plan.tok, plan.w));
    // The neighbours: the one before (finished) is the 4th batch copy; micro-batch 2's last two are adunare:acc + losses.
    assert_eq!(
        lay.spot(STOPPED - 2).unwrap(),
        Some(StepSpot::Part {
            micro: 3,
            at: 3,
            list_at: 3
        })
    );
    assert_eq!(
        lay.spot(STOPPED - 6).unwrap(),
        Some(StepSpot::Added {
            micro: 2,
            what: "copia pierderilor"
        })
    );
    // emb_fwd_k (tools/nak/out/emb_fwd_k.sm86.txt, block 6): index = tok * C + col in 32 bits (imad), sign-extended
    // (prmt 0xbbbb), * 4, + emb. A valid id (< 16 384) reaches only [emb, emb + 16 384 * C * 4); an address BELOW emb
    // needs a 32-bit index >= 2^31 (negative after the sign extension), i.e. an id >= ceil((2^31 - 767) / 768).
    let c = 768u64;
    let top = W_BOARD + 16_384 * c * 4;
    let min_bad_id = ((1u64 << 31) - (c - 1)).div_ceil(c);
    for f in FAULTS {
        assert!(f < W_BOARD && !(W_BOARD..top).contains(&f));
        // Below emb by less than 8 GiB: reachable only through the sign extension.
        assert!(W_BOARD - f < 1 << 33);
        println!(
            "T549 defectul {f:#x}: cu {:#x} sub tabelul simbolurilor (emb = w, {W_BOARD:#x}); un simbol bun ajunge doar in \
             [{W_BOARD:#x}, {top:#x}); aici e nevoie de un id >= {min_bad_id} (indicele pe 32 de biti >= 2^31)",
            W_BOARD - f
        );
    }
}

/// MĂSURAT (both rows): "zona de tranzit 20480 B" — the staging of the run's FIRST batch, which the OS also uses as the
/// spacing of the micro-batches' stagings (`a_stage = stage_need.next_multiple_of(4096)`, `gpu_i14.rs` r. 19552).
const STAGE_MEASURED: u64 = 20_480;

/// Windows of the probe's shape whose input patches use exactly `c` distinct ids (the last patch of a text: targets).
fn windows_with(c: usize, b: usize, n: usize, k: usize) -> Vec<u32> {
    let mut w = vec![0u32; b * (n + 1) * k];
    for t in 0..b {
        for i in 0..n * k {
            w[t * (n + 1) * k + i] = ((t * n * k + i) % c) as u32;
        }
    }
    w
}

#[test]
fn t549b_staging_spacing_of_the_micro_batches() {
    let (b, n, k) = (3usize, 128usize, 4usize);
    let w0 = windows_with(700, b, n, k);
    let plan = Plan::new_patches_resident_tiles3(mm::arch(24), b, n, k, &w0, ARENA)
        .unwrap()
        .with_colsum_split()
        .with_fused_back()
        .with_fused_gelu()
        .with_fused_gelu_fwd()
        .with_fused_res_fwd();
    let at = |c: usize| {
        let w = windows_with(c, b, n, k);
        let v = nvidia_ga104::batch_ram::via_ram_patches(&plan.rebatch_patches(&w).unwrap(), &w, 0)
            .unwrap();
        // The windows are the first copy in (offset 0 of the staging); the losses the first copy out.
        assert_eq!((v.copies_in[0].src, v.copies_in[0].dst), (0, plan.tok));
        let loss_end = v.copies_out[0].dst + v.copies_out[0].bytes;
        (v.staging.len() as u64, loss_end)
    };
    // Which first batches give the measured 20 480 B.
    let first: Vec<usize> = (1..=1536).filter(|&c| at(c).0 == STAGE_MEASURED).collect();
    let (lo, hi) = (*first.first().unwrap(), *first.last().unwrap());
    assert_eq!((lo, hi), (705, 767));
    assert!(first.len() == hi - lo + 1);
    let a_stage = STAGE_MEASURED.next_multiple_of(4096);
    assert_eq!(a_stage, STAGE_MEASURED); // no slack at all
    // A later micro-batch j (0 … 6) with more distinct ids: its loss area (written by the board after its part) runs past
    // a_stage, i.e. over the start of micro-batch j + 1's staging = the first ids of its windows.
    let spill = |c: usize| at(c).1.saturating_sub(a_stage);
    let first_spill = (1..=1536).find(|&c| spill(c) > 0).unwrap();
    assert_eq!((first_spill, spill(first_spill)), (769, 256));
    assert_eq!(spill(1536), 6144);
    // The worst batch of the shape and the spacing that never spills.
    let max = nvidia_ga104::batch_ram::staging_len_max(&plan).unwrap();
    let safe = max.next_multiple_of(4096);
    assert_eq!((max, safe), (26_880, 28_672));
    assert!((1..=1536).all(|c| at(c).1 <= safe && at(c).0 <= max));
    println!(
        "T549b tranzitul: primul lot cu {lo}...{hi} simboluri distincte -> {STAGE_MEASURED} B (MASURAT); a_stage = {a_stage} B (fara \
         rezerva); de la {first_spill} distincte pierderile lotului j trec cu {} B ({} id-uri) peste inceputul lotului j + 1; \
         cel mult {} B (1536 distincte); cel mai mare tranzit al formei {max} B -> pasul sigur {safe} B",
        spill(first_spill),
        spill(first_spill) / 4,
        spill(1536)
    );
}
