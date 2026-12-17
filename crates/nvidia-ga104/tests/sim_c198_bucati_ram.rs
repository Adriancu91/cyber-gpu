//! C-198 step 1.9 — T485, SIMULARE: **the patch phase's batch through RAM and on two batch slots**
//! ([`br::via_ram_patches`], [`Plan::with_batch_slots_patches`]), the path the OS asked for (P6-519 step 2), against the
//! path of T425 / T426 (the batch written straight into the arena). Predictions Z1–Z7, written before the code:
//! `docs/C-198_1.9_BUCATI_PRIN_RAM.md`. The model does not tell RAM from VRAM (one address space), and it runs a
//! submission at once, so "in parallel" is the order of the CPU's writes and reads. Z6 (the 8-bit chain) is T485f in
//! `sim_c168_p3_treapta_pe_lansare.rs`. Nothing here runs on the RTX 3070 Ti.

use std::path::{Path, PathBuf};

use gpu_compute::train::{self, AdamW, MIC, Recipe};
use gpu_sim::cmdproc::{
    CommandProcessor, GNORM_NEEDS, LN_BACK_NEEDS, LN_FWD_NEEDS, MM_TRAIN_NEEDS, XENT_NEEDS,
    attn_back_on_cpu, attn_fwd_on_cpu, colsum_on_cpu, copy_b128_on_cpu, emb_back_k_on_cpu,
    emb_back_on_cpu, emb_fwd_k_on_cpu, emb_fwd_on_cpu, gelu_tr_on_cpu, gnorm_on_cpu,
    ln_back_on_cpu, ln_fwd_on_cpu, mm_train_on_cpu, opt_step_on_cpu, vadd_on_cpu, xent_k_on_cpu,
    xent_on_cpu,
};
use nvidia_ga104::batch_ram::{self as br, ViaRam};
use nvidia_ga104::grad_accum::Accum;
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::train_step::{
    self as ts, BatchVas, PROGRAMS, PROGRAMS_PATCH_EXTRA, Plan, Prog, SegVas,
};
use nvidia_ga104::transfer::{self, COPY_B128};
use nvidia_rm570::regs::clc7c0 as c;

const A: train::Arch = MIC;
const B: usize = 2;
const K: usize = 4;
const N: usize = 8;

const VA: u64 = nvidia_ga104::mmu::VA_BASE;
/// The launch zones: one per micro-batch, `ZONE_STEP` apart.
const ZONE: u64 = VA + 0x10_0000;
const ZONE_STEP: u64 = 0x8_0000;
const REC: u64 = VA + 0x30_0000;
const PUSH: u64 = VA + 0x32_0000;
/// The RAM staging areas (one per slot or micro-batch, `STAGE_STEP` apart) and the copy program.
const STAGE: u64 = VA + 0x36_0000;
const STAGE_STEP: u64 = 0x1_0000;
const COPY: u64 = VA + 0x3f_0000;
const PROGS: u64 = VA + 0x40_0000;
const HEAP: u64 = VA + 0x100_0000;

fn prog_va(p: Prog) -> u64 {
    PROGS + 0x1_0000 * p.index() as u64
}

fn date(sub: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../gpu-compute/tests/date")
        .join(sub)
}

fn read_f32(p: &Path) -> Vec<f32> {
    let b = std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn read_i32(p: &Path) -> Vec<u32> {
    let b = std::fs::read(p).unwrap();
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::try_from(i32::from_le_bytes(*c)).unwrap())
        .collect()
}

fn tensors(dir: &Path) -> Vec<Vec<f32>> {
    A.tensors()
        .iter()
        .map(|t| {
            let v = read_f32(&dir.join(format!("{}.f32", t.name)));
            assert_eq!(v.len(), t.elements(), "{}", t.name);
            v
        })
        .collect()
}

fn initial() -> Vec<Vec<f32>> {
    tensors(&date("pas_de_aur_mic/initiale"))
}

fn windows() -> Vec<u32> {
    read_i32(&date("pas_bucati_mic/ferestre.i32"))
}

fn board() -> CommandProcessor {
    ts::check_programs().expect("SHA-256 programe");
    let mut cp = CommandProcessor::new();
    for &p in PROGRAMS.iter().chain(&PROGRAMS_PATCH_EXTRA) {
        let code = p.code();
        match p {
            Prog::MmTrain => cp.register_program_with_needs(code, mm_train_on_cpu, MM_TRAIN_NEEDS),
            Prog::Xent => cp.register_program_with_needs(code, xent_on_cpu, XENT_NEEDS),
            Prog::XentK => cp.register_program_with_needs(code, xent_k_on_cpu, XENT_NEEDS),
            Prog::LnFwd => cp.register_program_with_needs(code, ln_fwd_on_cpu, LN_FWD_NEEDS),
            Prog::LnBack => cp.register_program_with_needs(code, ln_back_on_cpu, LN_BACK_NEEDS),
            Prog::Colsum => cp.register_program(code, colsum_on_cpu),
            Prog::GeluTr => cp.register_program(code, gelu_tr_on_cpu),
            Prog::AttnFwd => cp.register_program(code, attn_fwd_on_cpu),
            Prog::AttnBack => cp.register_program(code, attn_back_on_cpu),
            Prog::EmbFwd => cp.register_program(code, emb_fwd_on_cpu),
            Prog::EmbFwdK => cp.register_program(code, emb_fwd_k_on_cpu),
            Prog::EmbBack => cp.register_program(code, emb_back_on_cpu),
            Prog::EmbBackK => cp.register_program(code, emb_back_k_on_cpu),
            Prog::Gnorm => cp.register_program_with_needs(code, gnorm_on_cpu, GNORM_NEEDS),
            Prog::OptStep => cp.register_program(code, opt_step_on_cpu),
            Prog::Vadd => cp.register_program(code, vadd_on_cpu),
            other => panic!("program neasteptat: {other:?}"),
        };
        cp.mem.write(prog_va(p), code);
    }
    cp.register_program(COPY_B128, copy_b128_on_cpu);
    cp.mem.write(COPY, COPY_B128);
    cp
}

/// One submission of `qmds` (their zones already written).
fn send(cp: &mut CommandProcessor, first: &mut u32, qmds: &[u64]) {
    let n = qmds.len();
    cp.mem.write(REC, &vec![0u8; 16 * (n + 1)]);
    let mut w = vec![0u32; 2 + transfer::sequence_words_fresh(n)];
    let mut pb = PushBuf::new(&mut w);
    pb.inc(1, c::NVC7C0_SET_OBJECT, &[c::AMPERE_COMPUTE_B])
        .unwrap();
    transfer::encode_sequence_fresh(&mut pb, qmds, REC, *first).unwrap();
    let nw = pb.len();
    let bytes: Vec<u8> = w[..nw].iter().flat_map(|x| x.to_le_bytes()).collect();
    assert!(bytes.len() as u64 <= STAGE - PUSH);
    cp.mem.write(PUSH, &bytes);
    let e = push::gpfifo_entry(PUSH, nw as u32, false).unwrap();
    cp.run_gpfifo(&[(e.entry0, e.entry1)]).unwrap();
    *first = first.wrapping_add(n as u32 + 1);
}

/// `list` packed into the launch zone `z` (with the copies of `via` around it, if any) and written; its QMDs.
fn load(
    cp: &mut CommandProcessor,
    z: usize,
    list: &[ts::Launch],
    via: Option<&ViaRam>,
) -> Vec<u64> {
    let va = ZONE + ZONE_STEP * z as u64;
    let (zone, qmds) = match via {
        None => ts::pack(list, prog_va, va).unwrap(),
        Some(v) => br::pack_via_ram(list, prog_va, COPY, va, v).unwrap(),
    };
    assert!(zone.len() as u64 <= ZONE_STEP && va + ZONE_STEP <= REC);
    cp.mem.write(va, &zone);
    qmds
}

fn put(cp: &mut CommandProcessor, set: Vec<(u64, Vec<u8>)>) {
    for (va, bytes) in set {
        cp.mem.write(va, &bytes);
    }
}

fn stage(i: usize) -> u64 {
    STAGE + STAGE_STEP * i as u64
}

/// The staging bytes of `v` written at `stage(i)`.
fn write_stage(cp: &mut CommandProcessor, i: usize, v: &ViaRam) {
    assert!(v.staging.len() as u64 <= STAGE_STEP);
    cp.mem.write(stage(i), &v.staging);
}

/// Losses and norm (bits) read back from the staging area `i`.
fn read_stage(cp: &CommandProcessor, i: usize, v: &ViaRam) -> (Vec<u32>, u32) {
    let mut b = vec![0u8; v.staging.len()];
    cp.mem.read(stage(i), &mut b).unwrap();
    let (rows, norm) = br::results(&b, v).unwrap();
    (rows.iter().map(|x| x.to_bits()).collect(), norm.to_bits())
}

/// Six batches of windows `[B, (N+1)·K]`: T420's, then pseudo-random ones — batch 3 with every input token distinct
/// (the room full), batch 5 with only three distinct tokens.
fn batches() -> Vec<Vec<u32>> {
    let len = B * (N + 1) * K;
    let mut out = vec![windows()];
    let mut x = 0x2545_f491u32;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        x
    };
    for i in 1..6 {
        let w: Vec<u32> = match i {
            3 => (0..len as u32)
                .map(|j| (j * 37 + 11) % A.vocab as u32)
                .collect(),
            5 => (0..len)
                .map(|_| [3u32, 77, 200][(next() % 3) as usize])
                .collect(),
            _ => (0..len).map(|_| next() % A.vocab as u32).collect(),
        };
        out.push(w);
    }
    out
}

fn read_bits(cp: &CommandProcessor, va: u64, n: usize) -> Vec<u32> {
    cp.mem
        .read_f32s(va, n)
        .unwrap()
        .iter()
        .map(|x| x.to_bits())
        .collect()
}

/// A run: per step the losses' bits and the norm's bits, then w, m, v after the last step.
#[derive(Clone, Debug, PartialEq)]
struct Run {
    steps: Vec<(Vec<u32>, u32)>,
    wmv: [Vec<u32>; 3],
}

fn end_state(cp: &CommandProcessor, plan: &Plan) -> [Vec<u32>; 3] {
    [plan.w, plan.m, plan.v].map(|va| read_bits(cp, va, plan.n_params))
}

fn arena_results(cp: &CommandProcessor, plan: &Plan) -> (Vec<u32>, u32) {
    let [(lr, ln), (nr, _)] = plan.step_reads();
    (
        read_bits(cp, lr, (ln / 4) as usize),
        read_bits(cp, nr, 1)[0],
    )
}

fn resident(w: &[u32]) -> Plan {
    Plan::new_patches_resident(A, B, N, K, w, HEAP).unwrap()
}

/// One slot, step by step: the batch straight into the arena (`ram` = false) or through the staging area.
fn step_by_step(bs: &[Vec<u32>], ram: bool) -> Run {
    let plan0 = resident(&bs[0]);
    let mut cp = board();
    let params = initial();
    put(&mut cp, plan0.uploads_patches(&params, &bs[0]).unwrap());
    if ram {
        // The batch areas carry nothing the copies did not bring.
        for (va, b) in plan0.batch_uploads_patches(&bs[0]).unwrap() {
            cp.mem.write(va, &vec![0xffu8; b.len()]);
        }
    }
    let opt = AdamW::recipe_513(&params);
    let mut first = 0x7000u32;
    let mut steps = Vec::new();
    for (s, w) in bs.iter().enumerate() {
        let plan = plan0.rebatch_patches(w).unwrap();
        let list = plan.step(Recipe::AdamW513, &opt, s as u32 + 1).unwrap();
        if ram {
            let v = br::via_ram_patches(&plan, w, stage(0)).unwrap();
            write_stage(&mut cp, 0, &v);
            let q = load(&mut cp, 0, &list, Some(&v));
            assert_eq!(q.len(), list.len() + 6);
            send(&mut cp, &mut first, &q);
            let r = read_stage(&cp, 0, &v);
            assert_eq!(r, arena_results(&cp, &plan), "rezultatele din RAM = arena");
            steps.push(r);
        } else {
            put(&mut cp, plan.batch_uploads_patches(w).unwrap());
            let q = load(&mut cp, 0, &list, None);
            send(&mut cp, &mut first, &q);
            steps.push(arena_results(&cp, &plan));
        }
    }
    Run {
        steps,
        wmv: end_state(&cp, &plan0),
    }
}

#[test]
fn t485a_areas_and_refusals() {
    // Z1.
    let bs = batches();
    let r = resident(&bs[0]);
    let p = r.rebatch_patches(&bs[1]).unwrap();
    let ups = p.batch_uploads_patches(&bs[1]).unwrap();
    let v = br::via_ram_patches(&p, &bs[1], stage(0)).unwrap();
    assert_eq!((v.copies_in.len(), v.copies_out.len()), (4, 2));
    assert_eq!(br::extra_launches(&v), 6);
    for ((dst, bytes), c) in ups.iter().zip(&v.copies_in) {
        let at = (c.src - stage(0)) as usize;
        assert_eq!(c.dst, *dst);
        assert!(c.bytes >= bytes.len() as u64 && c.bytes < bytes.len() as u64 + 16);
        assert_eq!(&v.staging[at..at + bytes.len()], &bytes[..]);
    }
    for ((src, _), c) in p.step_reads().iter().zip(&v.copies_out) {
        assert_eq!(c.src, *src);
    }
    // The refusals.
    assert!(br::via_ram_patches(&p, &bs[1], stage(0) + 16).is_err());
    assert!(br::via_ram_patches(&p, &bs[2], stage(0)).is_err());
    let loose = Plan::new_patches(A, B, N, K, &bs[0], HEAP).unwrap();
    assert!(br::via_ram_patches(&loose, &bs[0], stage(0)).is_err());
    assert!(loose.with_batch_slots_patches().is_err());
    let firsts: Vec<u32> = (0..B * N).map(|i| i as u32).collect();
    let tok = Plan::new(A, B, N, &firsts, HEAP)
        .unwrap()
        .resident()
        .unwrap();
    assert!(br::via_ram_patches(&tok, &bs[0], stage(0)).is_err());
    assert!(tok.with_batch_slots_patches().is_err());
    assert!(
        br::via_ram(&r, &firsts, &firsts, stage(0)).is_err(),
        "via_ram refuza mai departe planul pe bucati"
    );
    // The second slot: after the first arena, its areas apart, everything shared unchanged.
    let two = r.clone().with_batch_slots_patches().unwrap();
    assert_eq!((r.batch_slots(), two.batch_slots()), (1, 2));
    assert_eq!(two.batch_area(), r.batch_area(), "locul 0 = planul vechi");
    let s1 = two.slot(1).unwrap();
    assert_eq!((s1.w, s1.g, s1.m, s1.v), (r.w, r.g, r.m, r.v));
    let b = s1.batch_area();
    assert_eq!(b.tok, b.tgt);
    let sizes = [
        (b.tok, B * (N + 1) * K),
        (b.seg_tok.off, (B * N * K).min(A.vocab) + 1),
        (b.seg_tok.dst, (B * N * K).min(A.vocab)),
        (b.seg_tok.rows, B * N * K),
        (b.loss_rows, B * N),
        (b.res, 64),
    ];
    let mut at = r.end;
    for (va, n) in sizes {
        assert!(va >= at && va % 256 == 0);
        // Room for the copies' rounding to 16 bytes.
        at = va + (4 * n as u64).next_multiple_of(16);
    }
    assert!(at <= two.end);
    assert_eq!(two.clone().with_batch_slots_patches().unwrap().end, two.end);
}

#[test]
fn t485b_through_ram_same_bits() {
    // Z2.
    let bs = batches();
    let (a, b) = (step_by_step(&bs, false), step_by_step(&bs, true));
    assert!(
        a.steps
            .iter()
            .flat_map(|s| &s.0)
            .all(|x| f32::from_bits(*x).is_finite())
    );
    assert_eq!(a, b);
    let means: Vec<f32> = b
        .steps
        .iter()
        .map(|s| {
            ts::Outcome::mean_loss(&s.0.iter().map(|x| f32::from_bits(*x)).collect::<Vec<_>>())
        })
        .collect();
    println!("kt t485b prin RAM = prin fereastra bit cu bit (6 pasi); pierderi {means:?}");
}

/// The parallel order: step k's launches sent in two halves; between them the CPU reads step k − 1's results and
/// writes batch k + 1 **straight into the arena** (so a wrong slot shows). `two` = false: the planted mistake, one slot.
/// With `ram` the next batch goes to its slot's staging area instead and the results come from there.
fn parallel(bs: &[Vec<u32>], two: bool, ram: bool) -> Run {
    let plan0 = resident(&bs[0]).with_batch_slots_patches().unwrap();
    let slot = |k: usize| if two { k % 2 } else { 0 };
    let plan_of = |k: usize| {
        plan0
            .slot(slot(k))
            .unwrap()
            .rebatch_patches(&bs[k])
            .unwrap()
    };
    let via_of = |k: usize| br::via_ram_patches(&plan_of(k), &bs[k], stage(slot(k))).unwrap();
    let mut cp = board();
    let params = initial();
    put(&mut cp, plan0.uploads_patches(&params, &bs[0]).unwrap());
    put(&mut cp, plan0.slot(1).unwrap().slot_uploads());
    if ram {
        write_stage(&mut cp, slot(0), &via_of(0));
    }
    let opt = AdamW::recipe_513(&params);
    let mut first = 0x7000u32;
    let mut steps = Vec::new();
    let results = |cp: &CommandProcessor, k: usize| {
        if ram {
            read_stage(cp, slot(k), &via_of(k))
        } else {
            arena_results(cp, &plan_of(k))
        }
    };
    for k in 0..bs.len() {
        let list = plan_of(k)
            .step(Recipe::AdamW513, &opt, k as u32 + 1)
            .unwrap();
        let via = ram.then(|| via_of(k));
        let q = load(&mut cp, 0, &list, via.as_ref());
        let half = q.len() / 2;
        send(&mut cp, &mut first, &q[..half]);
        if k > 0 {
            steps.push(results(&cp, k - 1));
        }
        if k + 1 < bs.len() {
            if ram {
                write_stage(&mut cp, slot(k + 1), &via_of(k + 1));
            } else {
                put(
                    &mut cp,
                    plan_of(k + 1).batch_uploads_patches(&bs[k + 1]).unwrap(),
                );
            }
        }
        send(&mut cp, &mut first, &q[half..]);
    }
    steps.push(results(&cp, bs.len() - 1));
    Run {
        steps,
        wmv: end_state(&cp, &plan0),
    }
}

#[test]
fn t485c_two_slots_in_parallel() {
    // Z3.
    let bs = batches();
    let want = step_by_step(&bs, false);
    assert_eq!(
        parallel(&bs, true, false),
        want,
        "doua locuri, prin fereastra"
    );
    assert_eq!(parallel(&bs, true, true), want, "doua locuri, prin RAM");
    let one = parallel(&bs, false, false);
    assert_ne!(one.steps, want.steps, "greseala plantata: pierderile");
    assert_ne!(one.wmv[0], want.wmv[0], "greseala plantata: greutatile");
    println!("kt t485c doua locuri = un loc bit cu bit (6 pasi); un singur loc in paralel: prins");
}

/// The OS's micro-batch area: the second slot's layout moved to start at `at`; (the area, its bytes).
fn area_at(plan: &Plan, at: u64) -> (BatchVas, u64) {
    let two = plan.clone().with_batch_slots_patches().unwrap();
    let b = two.slot(1).unwrap().batch_area();
    let m = |x: u64| x - b.tok + at;
    (
        BatchVas {
            tok: m(b.tok),
            tgt: m(b.tgt),
            seg_tok: SegVas {
                off: m(b.seg_tok.off),
                dst: m(b.seg_tok.dst),
                rows: m(b.seg_tok.rows),
                count: b.seg_tok.count,
            },
            loss_rows: m(b.loss_rows),
            res: m(b.res),
        },
        two.end - b.tok,
    )
}

fn on_area(plan: &Plan, b: &BatchVas) -> Plan {
    let mut p = plan.clone();
    (p.tok, p.tgt, p.seg_tok, p.loss_rows, p.res) = (b.tok, b.tgt, b.seg_tok, b.loss_rows, b.res);
    p
}

/// `steps` steps of 4 different micro-batches (`bs[j]`), the state after them and every micro-batch's losses.
/// `ram` = false: T426's path (one area, written through the window, one submission per micro-batch); true: the OS's
/// form — every micro-batch on its own area, staged in RAM, the whole step in one submission.
fn accum4(bs: &[Vec<u32>], steps: u32, ram: bool) -> Run {
    const M: usize = 4;
    let plan0 = resident(&bs[0]);
    let acc = Accum::new(&plan0, M).unwrap();
    let mut cp = board();
    let params = initial();
    put(&mut cp, plan0.uploads_patches(&params, &bs[0]).unwrap());
    put(&mut cp, acc.uploads(&plan0));
    // Micro-batches 0…2 after `acc`, the last one on the plan's own area (as the OS lays them out).
    let mut at = acc.end.next_multiple_of(256);
    let mut bases = Vec::new();
    for _ in 0..M - 1 {
        let (area, bytes) = area_at(&plan0, at);
        at += bytes.next_multiple_of(256);
        let p = on_area(&plan0, &area);
        if ram {
            put(&mut cp, p.slot_uploads());
        }
        bases.push(p);
    }
    bases.push(plan0.clone());
    let opt = AdamW::recipe_513(&params);
    let mut first = 0x7000u32;
    let mut out = Vec::new();
    for s in 1..=steps {
        if ram {
            let (mut qmds, mut vias) = (Vec::new(), Vec::new());
            for j in 0..M {
                let w = &bs[(j + s as usize) % bs.len()];
                let p = bases[j].rebatch_patches(w).unwrap();
                let v = br::via_ram_patches(&p, w, stage(j)).unwrap();
                write_stage(&mut cp, j, &v);
                let list = acc.micro(&p, j, Recipe::AdamW513, &opt, s).unwrap();
                qmds.extend(load(&mut cp, j, &list, Some(&v)));
                vias.push(v);
            }
            send(&mut cp, &mut first, &qmds);
            let mut rows = Vec::new();
            let mut norm = 0;
            for (j, v) in vias.iter().enumerate() {
                let (r, n) = read_stage(&cp, j, v);
                rows.extend(r);
                norm = n;
            }
            out.push((rows, norm));
        } else {
            let mut rows = Vec::new();
            let mut norm = 0;
            for j in 0..M {
                let w = &bs[(j + s as usize) % bs.len()];
                let p = plan0.rebatch_patches(w).unwrap();
                put(&mut cp, p.batch_uploads_patches(w).unwrap());
                let list = acc.micro(&p, j, Recipe::AdamW513, &opt, s).unwrap();
                let q = load(&mut cp, 0, &list, None);
                send(&mut cp, &mut first, &q);
                let (r, n) = arena_results(&cp, &p);
                rows.extend(r);
                norm = n;
            }
            out.push((rows, norm));
        }
    }
    Run {
        steps: out,
        wmv: end_state(&cp, &plan0),
    }
}

#[test]
fn t485d_four_micro_batches_in_one_submission() {
    // Z4.
    let bs = batches();
    let (a, b) = (accum4(&bs, 3, false), accum4(&bs, 3, true));
    assert_eq!(a, b);
    assert_ne!(a.steps[0].0[..B * N], a.steps[0].0[B * N..2 * B * N]);
    println!(
        "kt t485d 4 micro-loturi diferite, zone proprii, prin RAM, o trimitere = pe rand prin fereastra, bit cu bit (3 pasi)"
    );
}

#[test]
fn t485e_513_sizes_calc() {
    // Z5 (CALCUL): #513, lot 6 — the patch phase (n = 128, K = 4) against the token phase (T = 512).
    let a = train::M513;
    let (batch, n, k, t) = (6usize, 128usize, 4usize, 512usize);
    // All tokens distinct: the longest lists of the shape.
    let toks = |len: usize| -> Vec<u32> { (0..len as u32).collect() };
    let w = toks(batch * (n + 1) * k);
    let p = Plan::new_patches_resident_tiles3(a, batch, n, k, &w, HEAP).unwrap();
    let p2 = p.clone().with_batch_slots_patches().unwrap();
    let vp = br::via_ram_patches(&p2.slot(1).unwrap(), &w, stage(0)).unwrap();
    let x = toks(batch * t);
    let q = Plan::new_tiles3(a, batch, t, &x, HEAP)
        .unwrap()
        .resident()
        .unwrap();
    let q2 = q.clone().with_batch_slots().unwrap();
    let vq = br::via_ram(&q2.slot(1).unwrap(), &x, &x, stage(0)).unwrap();
    let (sp, sq) = (p2.end - p.end, q2.end - q.end);
    println!(
        "kt t485e CALCUL #513 lot 6: tranzit pe bucati {} B / pe simboluri {} B; al doilea loc {sp} B / {sq} B; 4 micro-loturi {} B / {} B",
        vp.staging.len(),
        vq.staging.len(),
        3 * vp.staging.len().next_multiple_of(4096) + vp.staging.len(),
        3 * vq.staging.len().next_multiple_of(4096) + vq.staging.len(),
    );
    assert!(vp.staging.len() <= vq.staging.len() && sp <= sq);
}
