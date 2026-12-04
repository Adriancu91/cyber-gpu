//! C-173 3a (`docs/C-173_3a_GOLUL_LANSARILOR.md`), T387b–d, SIMULARE: the gap probe end to end on the command
//! processor model — four series of `add64` launches (nothing / all caches / global data only / nothing) in one
//! submission. The model's clock is the test's own (`sim_launch_ns`, `sim_method_ns`), so the numbers prove only that
//! the encoding, the records and their reading agree — nothing about the board.

use gpu_sim::cmdproc::{CommandProcessor, add64_on_cpu};
use nvidia_ga104::launch_cost::{self, Before, GAP_SERIES, RECORD};
use nvidia_ga104::mmu::VA_BASE;
use nvidia_ga104::push::{self, PushBuf};
use nvidia_ga104::qmd::ComputeQmd;
use nvidia_rm570::regs::clc7c0 as c;

const ADD64: &[u8] = include_bytes!("../../../tools/nak/out/add64.sm86.sass");
const PROG: u64 = VA_BASE + 0x10_0000;
const CBUF: u64 = VA_BASE + 0x20_0000;
const REC: u64 = VA_BASE + 0x30_0000;
const A: u64 = VA_BASE + 0x40_0000;
const B: u64 = VA_BASE + 0x40_1000;
const C: u64 = VA_BASE + 0x40_2000;
const QMD: u64 = VA_BASE + 0x50_0000;
const PUSH: u64 = VA_BASE + 0x60_0000;
const FIRST: u32 = 0x700;

fn board(launch_ns: u64, method_ns: u64) -> CommandProcessor {
    let mut cp = CommandProcessor::new();
    cp.register_program(ADD64, add64_on_cpu);
    cp.mem.write(PROG, ADD64);
    let mut cb = vec![0u8; 0x100];
    for (off, va) in [(0x28, A), (0x30, B), (0x38, C)] {
        cb[off..off + 8].copy_from_slice(&va.to_le_bytes());
    }
    cp.mem.write(CBUF, &cb);
    cp.mem.write_f32s(A, &[1.0; 64]);
    cp.mem.write_f32s(B, &[2.0; 64]);
    cp.mem.write_f32s(C, &[0.0; 64]);
    let q = ComputeQmd {
        program_va: PROG,
        registers: 19,
        cbuf0_va: CBUF,
        cbuf0_size: 0x100,
        grid: [1, 1, 1],
        block: [64, 1, 1],
        release: None,
    };
    cp.mem.write(QMD, &q.to_bytes().unwrap());
    cp.sim_launch_ns = launch_ns;
    cp.sim_method_ns = method_ns;
    cp.gpu_time_ns = 1_000_000;
    cp
}

fn encode(n: u32) -> Vec<u32> {
    let mut words = vec![0u32; 2 + launch_cost::gap_probe_words(n as usize)];
    let mut p = PushBuf::new(&mut words);
    p.inc(1, c::NVC7C0_SET_OBJECT, &[c::AMPERE_COMPUTE_B])
        .unwrap();
    launch_cost::encode_gap_probe(&mut p, QMD, REC, n, FIRST).unwrap();
    let len = p.len();
    words.truncate(len);
    words
}

fn run(cp: &mut CommandProcessor, words: &[u32]) -> Result<(), gpu_core::error::GpuError> {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    cp.mem.write(PUSH, &bytes);
    let e = push::gpfifo_entry(PUSH, words.len() as u32, false).unwrap();
    cp.run_gpfifo(&[(e.entry0, e.entry1)])
}

fn records(cp: &CommandProcessor, n: u32) -> Vec<u8> {
    let mut b = vec![0u8; 4 * ((n as u64 + 1) * RECORD) as usize];
    cp.mem.read(REC, &mut b).unwrap();
    b
}

/// T387b: 64 launches per series, 1 000 ns per launch + 10 ns per method in the model. Per launch: 2 launch methods
/// and 5 record methods = 70 ns, plus 10 for the invalidation in G2 / G3. The probe reads exactly that; the model's
/// invalidation count = 1 (start) + 64 + 64; `add64` did its work every time.
#[test]
fn gap_probe_reads_each_series_simulated() {
    let n = 64;
    let mut cp = board(1000, 10);
    cp.mem
        .write(REC, &vec![0u8; 4 * (n as usize + 1) * RECORD as usize]);
    let words = encode(n);
    assert!(words.len() <= 2 + launch_cost::gap_probe_words(n as usize));
    run(&mut cp, &words).unwrap();
    assert_eq!(cp.timestamps.len(), 4 * (n as usize + 1));
    assert_eq!(cp.cache_invalidations, 1 + 2 * n);
    let g = launch_cost::analyze_gap_probe(&records(&cp, n), n, FIRST).unwrap();
    let med: Vec<u64> = g.series.iter().map(|s| s.median_ns).collect();
    assert_eq!(med, [1070, 1080, 1080, 1070]);
    for s in &g.series {
        assert_eq!(s.launches, n);
        assert_eq!(s.min_ns, s.max_ns, "the model's clock is flat");
    }
    assert_eq!(g.extra_ns(), (10, 10));
    let lines = g.lines();
    assert_eq!(lines.len(), 5);
    assert!(lines[1].starts_with(
        "gol G2 invalidare completa (ca pasul): cost lansare: 64 lansari, mediana 1080 ns"
    ));
    assert!(lines[4].contains("G2 - G1 = 10 ns, G3 - G1 = 10 ns"));
    assert_eq!(cp.mem.read_f32s(C, 64).unwrap(), vec![3.0; 64]);
}

/// T387c: the words between two launches differ only by the invalidation: G1 / G4 none, G2 the three bits of
/// `work_queue::invalidate_caches` (the step's word, bit for bit), G3 the global data bit alone.
#[test]
fn gap_probe_series_differ_only_in_the_invalidation() {
    let n = 3;
    let words = encode(n);
    let inv_hdr = {
        let mut w = [0u32; 2];
        let mut p = PushBuf::new(&mut w);
        p.inc(1, c::NVC7C0_INVALIDATE_SHADER_CACHES_NO_WFI, &[0])
            .unwrap();
        w[0]
    };
    let step_word = {
        let mut w = [0u32; 2];
        let mut p = PushBuf::new(&mut w);
        nvidia_ga104::gsp::work_queue::invalidate_caches(&mut p).unwrap();
        w[1]
    };
    let invs: Vec<u32> = words
        .windows(2)
        .filter(|p| p[0] == inv_hdr)
        .map(|p| p[1])
        .collect();
    let global = c::NVC7C0_INVALIDATE_SHADER_CACHES_NO_WFI_GLOBAL_DATA.set(
        0,
        c::NVC7C0_INVALIDATE_SHADER_CACHES_NO_WFI_GLOBAL_DATA_TRUE,
    );
    // start + G2 x3 + G3 x3
    let mut want = vec![step_word; 1 + n as usize];
    want.extend([global; 3]);
    assert_eq!(invs, want);
    assert_eq!(
        GAP_SERIES,
        [
            Before::Nothing,
            Before::AllCaches,
            Before::GlobalData,
            Before::Nothing
        ]
    );
    // Words: 2 + 4 series x (6 + 3 x 10) + 6 invalidations x 2.
    assert_eq!(words.len(), 2 + 2 + 4 * (6 + 3 * 10) + 6 * 2);
}

/// T387d: refusals encode nothing; a series with a launch that never finished gives no number for the whole probe.
#[test]
fn gap_probe_refuses_and_gives_no_guess() {
    let mut w = vec![0u32; launch_cost::gap_probe_words(4)];
    let mut p = PushBuf::new(&mut w);
    assert!(launch_cost::encode_gap_probe(&mut p, QMD, REC, 0, FIRST).is_err());
    assert!(launch_cost::encode_gap_probe(&mut p, QMD, REC, 1001, FIRST).is_err());
    assert!(launch_cost::encode_gap_probe(&mut p, QMD + 0x80, REC, 4, FIRST).is_err());
    assert!(
        launch_cost::encode_gap_probe(&mut p, 0x50_0000, REC, 4, FIRST).is_err(),
        "outside our VA"
    );
    assert!(launch_cost::encode_gap_probe(&mut p, QMD, REC + 8, 4, FIRST).is_err());
    assert!(p.is_empty(), "nothing encoded after a refusal");

    // Program bytes changed: the model refuses the first launch of G1; nothing after it is released.
    let n = 4;
    let mut cp = board(1000, 0);
    cp.mem
        .write(REC, &vec![0u8; 4 * (n as usize + 1) * RECORD as usize]);
    let mut other = ADD64.to_vec();
    other[100] ^= 1;
    cp.mem.write(PROG, &other);
    assert!(run(&mut cp, &encode(n)).is_err());
    assert!(launch_cost::analyze_gap_probe(&records(&cp, n), n, FIRST).is_err());
    // Too few bytes, bad n.
    assert!(launch_cost::analyze_gap_probe(&[0u8; 16], n, FIRST).is_err());
    assert!(launch_cost::analyze_gap_probe(&[], 0, FIRST).is_err());
}
