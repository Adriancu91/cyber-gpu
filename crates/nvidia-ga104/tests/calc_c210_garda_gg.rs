//! C-210, the review's `GARDA-GR-CITIRE.md` §3 — T521 GG-1, GG-2, GG-4, GG-5, PROCESOR (pure host functions, no board
//! model): the places where S enters the OS besides the word and the norm. Predictions written before the test
//! (`docs/C-210_GARDA_GG.md` §3). Nothing here runs on the RTX 3070 Ti.

use gpu_compute::train::Arch;
use nvidia_ga104::grad_accum::Accum;
use nvidia_ga104::nefinit::{self, InvScaleWord, RedoVerdict, ScaleGuard};
use nvidia_ga104::train_step::{Plan, RES_INV_SCALE};

const MINI: Arch = Arch {
    vocab: 16_384,
    ctx: 32,
    n_emb: 64,
    heads: 4,
    layers: 2,
};
const B: usize = 2;
const T: usize = 32;
const N: usize = 4;
const HEAP: u64 = nvidia_ga104::mmu::VA_BASE + 0x100_0000;

fn plan_at(heap: u64) -> Plan {
    let inp: Vec<u32> = (0..(B * T) as u32).map(|i| i * 131 % 16_384).collect();
    Plan::new(MINI, B, T, &inp, heap)
        .unwrap()
        .resident()
        .unwrap()
}

/// The bits of 1/(s·n) as the board would hold them.
fn word_bits(acc: &Accum, s: f32) -> [u8; 4] {
    (1.0 / acc.opt_scale(s).unwrap()).to_bits().to_le_bytes()
}

#[test]
fn t521_gg1_lists_clip_and_word_follow_the_guard() {
    let plan = plan_at(HEAP);
    let acc = Accum::new(&plan, N).unwrap();
    let mut g = ScaleGuard::proposed(16_384.0).unwrap();
    let mut word = InvScaleWord::new();
    assert!(word.to_write(&acc, &plan, g.s).unwrap().is_some());
    word.confirm(&acc, word_bits(&acc, 16_384.0), 16_384.0)
        .unwrap();
    // GG1-a
    g.require_step_scales(&word, 16_384.0, 16_384.0)
        .expect("GG1-a");
    // a redo halves S
    assert_eq!(
        g.after_norm_redo(f32::NAN),
        RedoVerdict::Redo { s: 8_192.0 }
    );
    // GG1-c: lists and clipping at 8 192, the word still confirmed for 16 384
    let c = g.require_step_scales(&word, 8_192.0, 8_192.0);
    assert!(c.is_err(), "GG1-c");
    // the word rewritten and confirmed
    assert!(word.to_write(&acc, &plan, g.s).unwrap().is_some());
    word.confirm(&acc, word_bits(&acc, 8_192.0), 8_192.0)
        .unwrap();
    // GG1-b
    let lists = g.require_step_scales(&word, 16_384.0, 8_192.0);
    let clip = g.require_step_scales(&word, 8_192.0, 16_384.0);
    let all = g.require_step_scales(&word, 8_192.0, 8_192.0);
    let msg = |r: &Result<(), gpu_core::error::GpuError>| format!("{:?}", r);
    assert!(
        msg(&lists).contains("listele"),
        "GG1-b listele: {}",
        msg(&lists)
    );
    assert!(
        msg(&clip).contains("taierii"),
        "GG1-b taierea: {}",
        msg(&clip)
    );
    assert!(all.is_ok(), "GG1-b toate la 8192");
    eprintln!(
        "T521 GG1 (PROCESOR): la 16384 Ok; dupa refacere la 8192: cuvantul vechi {:?}; listele vechi {:?}; taierea veche {:?}; toate la 8192 {:?}",
        c.is_err(),
        lists.is_err(),
        clip.is_err(),
        all.is_ok()
    );
}

#[test]
fn t521_gg2_word_read_back_from_the_optimizer_plan() {
    let plan = plan_at(HEAP);
    let other = plan_at(HEAP + 0x1000_0000);
    assert_ne!(plan.res, other.res);
    let acc = Accum::new(&plan, N).unwrap();
    let mut w = InvScaleWord::new();
    let bits = word_bits(&acc, 16_384.0);
    // GG2-b first: a good word, but read back from another plan's res + 16
    let b = w.confirm_at(&acc, &plan, other.res + RES_INV_SCALE, bits, 16_384.0);
    assert!(b.is_err(), "GG2-b");
    assert_eq!(w.confirmed, None, "GG2-b neconfirmat");
    // GG2-a
    let a = w
        .confirm_at(&acc, &plan, plan.res + RES_INV_SCALE, bits, 16_384.0)
        .expect("GG2-a");
    assert_eq!(a, u32::from_le_bytes(bits));
    assert_eq!(w.confirmed, Some(16_384.0), "GG2-a confirmat");
    eprintln!(
        "T521 GG2 (PROCESOR): alta adresa (0x{:x}) refuzata, neconfirmat; la res + 16 (0x{:x}) 0x{a:08x} confirmat",
        other.res + RES_INV_SCALE,
        plan.res + RES_INV_SCALE
    );
}

#[test]
fn t521_gg4_checkpoint_scale_without_the_guard() {
    let run = 16_384.0;
    assert!(nefinit::scale_key_without_guard(None, run).is_ok());
    assert!(nefinit::scale_key_without_guard(Some("16384"), run).is_ok());
    assert!(nefinit::scale_key_without_guard(Some("8192"), run).is_err());
    assert!(nefinit::scale_key_without_guard(Some("abc"), run).is_err());
    eprintln!(
        "T521 GG4 (PROCESOR): fara garda la 16384: lipsa Ok, 16384 Ok, 8192 refuzat, abc refuzat"
    );
}

#[test]
fn t521_gg5_guard_starts_at_the_probe_scale() {
    assert_eq!(
        nefinit::guard_start(None).unwrap(),
        ScaleGuard::proposed(16_384.0).unwrap()
    );
    let g = nefinit::guard_start(Some(8_192.0)).unwrap();
    assert_eq!((g.s, g.s_max, g.s_min), (8_192.0, 8_192.0, 1_024.0));
    assert!(nefinit::guard_start(Some(3_000.0)).is_err());
    assert!(nefinit::guard_start(Some(32_768.0)).is_err());
    let r = ScaleGuard::resumed(g, None, None, None).unwrap();
    assert_eq!(r.s, 8_192.0);
    eprintln!(
        "T521 GG5 (PROCESOR): fara --scara-513 = proposed(16384); cu 8192: S {} plafon {} podea {}; 3000 si 32768 refuzate; reluat fara chei: S {}",
        g.s, g.s_max, g.s_min, r.s
    );
}
