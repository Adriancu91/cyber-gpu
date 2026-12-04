//! T393a–f — C-169 §72 (`docs/C-169_PAS_8BITI_PLAN.md`, predictions W1–W6 written before the code, commit `8224a13`):
//! the scales of the int8 copies without the `q8_wscale` launch. (U) `q8_wscale_u`: the same program with 8 loads at
//! once; (F) `q8_wmax_sc` (`q8_wmax.comp` with `-DSCALE`): the last block of each strip makes its scales (tickets).
//! W2, SIMULARE, through our QMDs + pushbuffer in the command processor model:
//! (a) U = `q8_wscale` bit for bit (in the model U's stand-in is `q8_wscale`'s — the program is the same arithmetic;
//!     what is new on the board, the 8 loads at once, is checked on the NAK listing, W1);
//! (b) F = `q8_wmax` + `q8_wscale` bit for bit (scales and the int8 copies `q8_wq` makes from them), blocks forward,
//!     reversed and shuffled, and all counters 0 after the launch;
//! (c) the same counter area for two launches one after the other (the pairs reuse it), still the same bits;
//! (d) a counter left ≠ 0 (a step stopped half way): the strip's scales are made too early, from stale partials (other
//!     numbers), and the counter stays ≠ 0 — why the driver zeroes the area whenever it makes the plan;
//! (e) the refusals (no area, misaligned, wrong header): nothing written;
//! (f) the counter areas of #513 (weights + the largest pair) ≤ 8 KiB.
//! Nothing here runs on the RTX 3070 Ti.

use gpu_core::error::GpuResult;
use gpu_sim::cmdproc::{
    BlockOrder, CommandProcessor, Launch, Needs, Q8_WMAX_NEEDS, Q8_WMAX_SC_NEEDS, Q8_WQ_NEEDS,
    q8_wmax_on_cpu, q8_wmax_sc_in_order, q8_wq_on_cpu, q8_wscale_on_cpu,
};
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::q8_step::{WArgs, WEntry, WMAX, WMAX_SC, WQ, WSCALE, WSCALE_U, WScArgs, WTable};
use nvidia_ga104::qmd::{ComputeQmd, SharedMemory};
use nvidia_rm570::regs::clc7c0 as c;

const P_WMAX: u64 = 0x10_0000;
const P_WSCALE: u64 = 0x11_0000;
const P_WQ: u64 = 0x12_0000;
const P_WMAX_SC: u64 = 0x13_0000;
const P_WSCALE_U: u64 = 0x14_0000;
const CBUF: u64 = 0x20_0000;
const SEM: u64 = 0x30_0000;
const QMD: u64 = 0x31_0000;
const PUSH: u64 = 0x32_0000;
const TAB: u64 = 0x34_0000;
const CNT: u64 = 0x35_0000;
const W: u64 = 0x100_0000;
const OUT: u64 = 0x400_0000;
const PART: u64 = 0x800_0000;
const FILL: u8 = 0xa5;
const MB: u64 = 1 << 20;

fn rng(seed: u64) -> impl FnMut() -> f32 {
    let mut s = seed;
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

/// Values with the edges of f32: ±0, subnormals (flushed by the maxima), huge ones, a whole null row and column.
fn data(seed: u64, rows: usize, cols: usize) -> Vec<f32> {
    let mut r = rng(seed);
    let mut v: Vec<f32> = (0..rows * cols).map(|_| r() * 0.05).collect();
    for row in 0..rows {
        let at = |k: usize| row * cols + k;
        v[at(0)] = if row % 2 == 0 { 0.0 } else { -0.0 };
        v[at(1)] = f32::from_bits(1 + row as u32);
        v[at(2)] = if row % 3 == 0 { 3.0e30 } else { -1.5 };
        v[at(cols - 1)] = -f32::from_bits(0x0070_0000 + row as u32);
    }
    for k in 0..cols {
        v[(rows - 1) * cols + k] = if k % 2 == 0 { 0.0 } else { -f32::from_bits(5) };
    }
    v
}

struct Prog {
    va: u64,
    regs: u32,
    shared: SharedMemory,
    cbuf: Vec<u8>,
    grid: [u32; 3],
}

/// One launch through a QMD and a pushbuffer; true when the semaphore was released (the work ran, nothing refused).
fn submit(cp: &mut CommandProcessor, p: &Prog, n: u32) -> bool {
    cp.mem.write(CBUF, &p.cbuf);
    let q = ComputeQmd {
        program_va: p.va,
        registers: p.regs,
        cbuf0_va: CBUF,
        cbuf0_size: p.cbuf.len() as u32,
        grid: p.grid,
        block: [256, 1, 1],
        release: Some((SEM, n)),
    };
    let qb = if p.shared.bytes == 0 {
        q.to_bytes().unwrap()
    } else {
        q.to_bytes_with_shared(&p.shared).unwrap()
    };
    cp.mem.write(QMD, &qb);
    let mut w = [0u32; 16];
    let mut pb = PushBuf::new(&mut w);
    pb.inc(1, c::NVC7C0_SET_OBJECT, &[c::AMPERE_COMPUTE_B])
        .unwrap();
    pb.inc(1, c::NVC7C0_SEND_PCAS_A, &[(QMD >> 8) as u32])
        .unwrap();
    let action = c::NVC7C0_SEND_SIGNALING_PCAS2_B_PCAS_ACTION_INVALIDATE_COPY_SCHEDULE;
    pb.inc(1, c::NVC7C0_SEND_SIGNALING_PCAS2_B, &[action])
        .unwrap();
    let len = pb.len();
    let bytes: Vec<u8> = w[..len].iter().flat_map(|x| x.to_le_bytes()).collect();
    cp.mem.write(PUSH, &bytes);
    let e = push::gpfifo_entry(PUSH, len as u32, false).unwrap();
    cp.run_gpfifo(&[(e.entry0, e.entry1)]).is_ok() && cp.mem.read_u32(SEM).unwrap() == n
}

fn sc_reverse(l: &mut Launch<'_>) -> GpuResult<()> {
    q8_wmax_sc_in_order(l, BlockOrder::Reverse)
}
fn sc_shuffled(l: &mut Launch<'_>) -> GpuResult<()> {
    q8_wmax_sc_in_order(l, BlockOrder::Shuffled(0x9e37_79b9_7f4a_7c15))
}
fn sc_forward(l: &mut Launch<'_>) -> GpuResult<()> {
    q8_wmax_sc_in_order(l, BlockOrder::Forward)
}

fn board(order: BlockOrder) -> CommandProcessor {
    let mut cp = CommandProcessor::new();
    cp.register_program_with_needs(WMAX.code, q8_wmax_on_cpu, Q8_WMAX_NEEDS);
    cp.register_program_with_needs(WSCALE.code, q8_wscale_on_cpu, Needs::default());
    cp.register_program_with_needs(WQ.code, q8_wq_on_cpu, Q8_WQ_NEEDS);
    // U: the same arithmetic as q8_wscale (the maximum does not depend on the grouping) -> the same stand-in
    cp.register_program_with_needs(WSCALE_U.code, q8_wscale_on_cpu, Needs::default());
    let sc: fn(&mut Launch<'_>) -> GpuResult<()> = match order {
        BlockOrder::Forward => sc_forward,
        BlockOrder::Reverse => sc_reverse,
        BlockOrder::Shuffled(_) => sc_shuffled,
    };
    cp.register_program_with_needs(WMAX_SC.code, sc, Q8_WMAX_SC_NEEDS);
    for (va, code) in [
        (P_WMAX, WMAX.code),
        (P_WSCALE, WSCALE.code),
        (P_WQ, WQ.code),
        (P_WMAX_SC, WMAX_SC.code),
        (P_WSCALE_U, WSCALE_U.code),
    ] {
        cp.mem.write(va, code);
    }
    cp.mem.write_u32(SEM, 0);
    cp
}

/// The shapes of the T368a table plus the edges: one tile per strip (n = 64, k = 128), a tall and a wide one.
const SHAPES: [(u32, u32); 6] = [
    (128, 256),
    (64, 128),
    (192, 384),
    (64, 640),
    (320, 128),
    (256, 512),
];

fn table() -> WTable {
    let mut entries = Vec::new();
    let mut w = W;
    for (i, &(n, k)) in SHAPES.iter().enumerate() {
        let at = OUT + 8 * MB * i as u64;
        entries.push(WEntry {
            w,
            q_rows: at,
            s_rows: at + 2 * MB,
            q_cols: at + 3 * MB,
            s_cols: at + 5 * MB,
            n,
            k,
        });
        w += 4 * u64::from(n * k);
    }
    WTable { entries }
}

fn load(cp: &mut CommandProcessor, t: &WTable, seed: u64) {
    for (i, e) in t.entries.iter().enumerate() {
        cp.mem
            .write_f32s(e.w, &data(seed + i as u64, e.n as usize, e.k as usize));
        cp.mem.write(e.q_rows, &vec![FILL; 8 * MB as usize]);
    }
    cp.mem.write(PART, &vec![FILL; t.part_bytes() as usize]);
    cp.mem.write(TAB, &t.encode().unwrap());
}

/// Everything the programs write that the step reads: scales and both int8 copies of every matrix.
fn outputs(cp: &CommandProcessor, t: &WTable) -> Vec<u8> {
    let mut v = Vec::new();
    for e in &t.entries {
        let (rows, cols) = (e.n as usize, e.k as usize);
        for (va, len) in [
            (e.q_rows, rows * cols),
            (e.s_rows, 4 * rows),
            (e.q_cols, rows * cols),
            (e.s_cols, 4 * cols),
        ] {
            let mut b = vec![0u8; len];
            cp.mem.read(va, &mut b).unwrap();
            v.extend_from_slice(&b);
        }
    }
    v
}

fn wargs(t: &WTable, prog: usize) -> WArgs {
    WArgs {
        tab: TAB,
        part: PART,
        count: t.entries.len() as u32,
        blocks: t.blocks().unwrap()[prog],
    }
}

fn plain(va: u64, regs: u32, shared: SharedMemory, a: WArgs) -> Prog {
    Prog {
        va,
        regs,
        shared,
        cbuf: a.cbuf().unwrap().to_vec(),
        grid: a.grid(),
    }
}

fn shared_of(p: &nvidia_ga104::q8_step::Program) -> SharedMemory {
    p.shared
}

/// Today's path: q8_wmax + (q8_wscale or q8_wscale_u) + q8_wq.
fn run_today(t: &WTable, seed: u64, u: bool) -> Vec<u8> {
    let mut cp = board(BlockOrder::Forward);
    load(&mut cp, t, seed);
    let (sva, sp) = if u {
        (P_WSCALE_U, WSCALE_U)
    } else {
        (P_WSCALE, WSCALE)
    };
    let progs = [
        plain(P_WMAX, WMAX.registers, shared_of(&WMAX), wargs(t, 0)),
        plain(sva, sp.registers, shared_of(&sp), wargs(t, 1)),
        plain(P_WQ, WQ.registers, shared_of(&WQ), wargs(t, 2)),
    ];
    for (i, p) in progs.iter().enumerate() {
        assert!(submit(&mut cp, p, i as u32 + 1), "lansarea {i} refuzata");
    }
    outputs(&cp, t)
}

fn sc_prog(t: &WTable, cnt: u64) -> Prog {
    let a = WScArgs {
        tab: TAB,
        part: PART,
        count: t.entries.len() as u32,
        blocks: t.blocks().unwrap()[0],
        cnt,
    };
    Prog {
        va: P_WMAX_SC,
        regs: WMAX_SC.registers,
        shared: shared_of(&WMAX_SC),
        cbuf: a.cbuf().unwrap().to_vec(),
        grid: a.grid(),
    }
}

/// The new path: q8_wmax_sc + q8_wq. Returns (outputs, the counter area after).
fn run_f(t: &WTable, seed: u64, order: BlockOrder, launches: u32) -> (Vec<u8>, Vec<u8>) {
    let mut cp = board(order);
    let area = t.encode_sc_counters().unwrap();
    cp.mem.write(CNT, &area);
    let mut sem = 0;
    for l in 0..launches {
        load(&mut cp, t, seed + 100 * u64::from(l));
        sem += 1;
        assert!(submit(&mut cp, &sc_prog(t, CNT), sem), "q8_wmax_sc refuzat");
        sem += 1;
        let q = plain(P_WQ, WQ.registers, shared_of(&WQ), wargs(t, 2));
        assert!(submit(&mut cp, &q, sem), "q8_wq refuzat");
    }
    let mut after = vec![0u8; area.len()];
    cp.mem.read(CNT, &mut after).unwrap();
    (outputs(&cp, t), after)
}

#[test]
fn t393a_u_same_bits_as_wscale() {
    let t = table();
    for seed in [1u64, 77] {
        assert_eq!(
            run_today(&t, seed, true),
            run_today(&t, seed, false),
            "seed {seed}"
        );
    }
    assert_eq!(WSCALE_U.shared.bytes, 0);
}

#[test]
fn t393b_f_same_bits_any_order_counters_back_to_zero() {
    let t = table();
    let today = run_today(&t, 5, false);
    let area = t.encode_sc_counters().unwrap();
    for order in [
        BlockOrder::Forward,
        BlockOrder::Reverse,
        BlockOrder::Shuffled(1),
    ] {
        let (out, after) = run_f(&t, 5, order, 1);
        assert!(
            out == today,
            "{order:?}: alte numere decat q8_wmax + q8_wscale"
        );
        assert_eq!(
            after, area,
            "{order:?}: contoarele nu sunt toate 0 (sau antetul s-a schimbat)"
        );
    }
}

#[test]
fn t393c_same_area_two_launches() {
    let t = table();
    let second = run_today(&t, 7 + 100, false);
    let (out, after) = run_f(&t, 7, BlockOrder::Reverse, 2);
    assert!(out == second, "a doua lansare pe aceeasi zona: alte numere");
    assert_eq!(after, t.encode_sc_counters().unwrap());
}

#[test]
fn t393d_dirty_counter_gives_wrong_scales() {
    // matrix 0 (128 x 256, 2 tiles per row strip): row strip 0's counter one ahead, as if a stopped step had left a
    // ticket behind. The first tile of the strip then takes the "last" ticket and makes the scales before the other
    // tile has written its partials (stale ones, FILL here) -> other scales, and the counter does not come back to 0.
    // Why the driver zeroes the whole area every time it makes the plan.
    let t = table();
    let e = t.entries[0];
    let scales = |area: Vec<u8>| {
        let mut cp = board(BlockOrder::Forward);
        load(&mut cp, &t, 9);
        // the row maxima of strip 0 in its second tile (column 200), so a scale made without it is another scale
        for r in 0..64u64 {
            cp.mem
                .write_f32s(e.w + 4 * (r * u64::from(e.k) + 200), &[1.0e3]);
        }
        cp.mem.write(CNT, &area);
        assert!(submit(&mut cp, &sc_prog(&t, CNT), 1));
        let mut s = vec![0u8; 4 * 64];
        cp.mem.read(e.s_rows, &mut s).unwrap();
        let mut after = vec![0u8; area.len()];
        cp.mem.read(CNT, &mut after).unwrap();
        (s, after)
    };
    let clean = t.encode_sc_counters().unwrap();
    let count = t.entries.len();
    let mut dirty = clean.clone();
    dirty[4 * count] = 1;
    let (s_clean, a_clean) = scales(clean.clone());
    let (s_dirty, a_dirty) = scales(dirty);
    assert_eq!(a_clean, clean);
    assert_ne!(
        s_dirty, s_clean,
        "contorul murdar trebuia sa dea alte scari"
    );
    assert_ne!(
        a_dirty, clean,
        "contorul murdar nu trebuia sa revina singur pe 0"
    );
}

#[test]
fn t393e_refusals_write_nothing() {
    let t = table();
    let good = t.encode_sc_counters().unwrap();
    let mut bad_header = good.clone();
    bad_header[4] ^= 1; // cofs[1]
    for (cnt, area) in [
        (0u64, good.clone()),
        (CNT + 2, good.clone()),
        (CNT, bad_header),
    ] {
        let mut cp = board(BlockOrder::Forward);
        load(&mut cp, &t, 3);
        if cnt != 0 {
            cp.mem.write(cnt & !3, &area);
        }
        let a = WScArgs {
            tab: TAB,
            part: PART,
            count: t.entries.len() as u32,
            blocks: t.blocks().unwrap()[0],
            cnt,
        };
        let cbuf = match a.cbuf() {
            Some(b) => b.to_vec(),
            None => {
                // the driver side refuses it already (cnt 0 or misaligned)
                assert!(cnt == 0 || !cnt.is_multiple_of(4));
                let mut raw = WArgs {
                    tab: TAB,
                    part: PART,
                    count: a.count,
                    blocks: a.blocks,
                }
                .cbuf()
                .unwrap()
                .to_vec();
                raw[0x18..0x20].copy_from_slice(&cnt.to_le_bytes());
                raw
            }
        };
        let p = Prog {
            va: P_WMAX_SC,
            regs: WMAX_SC.registers,
            shared: shared_of(&WMAX_SC),
            cbuf,
            grid: a.grid(),
        };
        let before = outputs(&cp, &t);
        let mut pb = vec![0u8; t.part_bytes() as usize];
        assert!(!submit(&mut cp, &p, 1), "cnt {cnt:#x}: trebuia refuzat");
        assert!(outputs(&cp, &t) == before);
        cp.mem.read(PART, &mut pb).unwrap();
        assert!(
            pb.iter().all(|b| *b == FILL),
            "cnt {cnt:#x}: partialele scrise"
        );
    }
}

#[test]
fn t393f_counter_areas_of_513() {
    let t3 = 6 * 512u32;
    let e = |n: u32, k: u32| WEntry {
        w: 0x1000,
        q_rows: 0x1000,
        s_rows: 0x1000,
        q_cols: 0x1000,
        s_cols: 0x1000,
        n,
        k,
    };
    let mut weights = Vec::new();
    for _ in 0..12 {
        for (n, k) in [(2304, 768), (768, 768), (3072, 768), (768, 3072)] {
            weights.push(e(n, k));
        }
    }
    let w = WTable { entries: weights }.sc_counter_words().unwrap();
    assert_eq!(w, 48 + 1_800);
    let pair = [(768u32, 2304u32), (768, 768), (768, 3072), (3072, 768)]
        .iter()
        .map(|&(i, o)| {
            WTable {
                entries: vec![e(t3, o), e(t3, i)],
            }
            .sc_counter_words()
            .unwrap()
        })
        .max()
        .unwrap();
    assert_eq!(pair, 2 + 126);
    assert!(4 * (w + pair) <= 8 * 1024, "{}", 4 * (w + pair));
}
