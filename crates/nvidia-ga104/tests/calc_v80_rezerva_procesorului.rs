//! T564 (hand-over V80-1 of e25-revizie-motor, `N1-RAND1-1944.md` §4; `docs/V80-1_REZERVA_PROCESORULUI.md`). CALCUL
//! only, host arithmetic on MEASURED rows: the `procesorul in pasul` rows of the first run of night 1 (hub file
//! `rezultate/os-automat/2026-12-31/ciclu-auto-20261231-1944-procesorul-513.txt`, sha256 `17ef1e7b…b096`, patch phase,
//! candidate `cc24ac5`), copied verbatim as (step, next step prepared, wait for the parts, next parts sent) in µs.
//! Written AFTER the numbers were seen: it checks the hand-over's claim, it predicts nothing. Nothing here runs on (or
//! simulates) the board.

/// (step, `pasul urmator pregatit`, `asteptarea partilor`, `partile urmatoare trimise`), µs, all 140 rows.
const ROWS: [(u32, u32, u32, u32); 140] = [
    (1, 71271, 15439, 37847),
    (2, 67677, 5795, 28412),
    (3, 60084, 25350, 28417),
    (4, 60214, 24957, 28706),
    (5, 65030, 19659, 28709),
    (6, 59727, 25016, 28751),
    (7, 66768, 18101, 28788),
    (8, 63866, 21151, 28771),
    (9, 64357, 20670, 28569),
    (10, 62722, 22663, 28491),
    (1000, 59771, 25524, 28797),
    (2000, 61571, 24119, 28552),
    (3000, 56958, 28288, 28800),
    (4000, 1, 91237, 0),
    (5000, 59805, 25694, 28495),
    (6000, 59443, 26073, 28532),
    (7000, 64063, 21068, 28799),
    (8000, 1, 91628, 0),
    (9000, 60823, 24449, 28788),
    (10000, 58207, 27011, 28827),
    (11000, 60258, 25058, 28768),
    (12000, 0, 91604, 0),
    (13000, 58105, 27128, 28785),
    (14000, 60742, 24562, 28826),
    (15000, 57984, 27275, 28781),
    (16000, 0, 91551, 0),
    (17000, 60141, 25388, 28507),
    (18000, 54455, 30797, 28809),
    (19000, 51550, 33949, 28770),
    (20000, 0, 91599, 0),
    (21000, 56476, 28768, 28792),
    (22000, 57498, 27781, 28554),
    (23000, 54738, 30487, 28794),
    (24000, 1, 91689, 0),
    (25000, 56210, 28958, 28789),
    (26000, 57446, 28364, 28530),
    (27000, 59202, 26263, 28518),
    (28000, 0, 91303, 0),
    (29000, 60197, 25011, 28781),
    (30000, 53911, 31348, 28837),
    (31000, 58101, 27421, 28542),
    (32000, 1, 91264, 0),
    (33000, 60650, 24869, 28771),
    (34000, 59310, 25889, 28819),
    (35000, 59372, 25823, 28798),
    (36000, 1, 91488, 0),
    (37000, 59980, 25212, 28789),
    (38000, 53419, 32059, 28862),
    (39000, 66376, 18789, 28791),
    (40000, 0, 91391, 0),
    (41000, 55849, 29297, 28779),
    (42000, 59146, 26172, 28517),
    (43000, 61261, 24136, 28501),
    (44000, 0, 87122, 0),
    (45000, 53190, 32403, 28787),
    (46000, 67370, 17826, 28799),
    (47000, 57823, 27668, 28496),
    (48000, 1, 91516, 0),
    (49000, 59856, 25534, 28828),
    (50000, 53662, 31613, 28544),
    (51000, 58809, 26574, 28778),
    (52000, 1, 91995, 0),
    (53000, 53070, 32178, 28804),
    (54000, 61545, 23655, 28831),
    (55000, 55266, 29879, 28790),
    (56000, 1, 91618, 0),
    (57000, 56223, 28915, 28800),
    (58000, 57187, 28201, 28544),
    (59000, 54230, 31473, 28513),
    (60000, 0, 91288, 0),
    (61000, 64075, 21151, 28785),
    (62000, 57265, 28016, 28850),
    (63000, 60733, 24842, 28782),
    (64000, 0, 91595, 0),
    (65000, 60043, 25623, 28776),
    (66000, 58259, 27256, 28555),
    (67000, 58861, 26376, 28784),
    (68000, 0, 91239, 0),
    (69000, 59616, 25998, 28507),
    (70000, 57287, 28186, 28535),
    (71000, 60729, 24410, 28514),
    (72000, 0, 91775, 0),
    (73000, 54936, 30273, 28784),
    (74000, 55261, 29978, 28836),
    (75000, 60094, 25091, 28789),
    (76000, 1, 91347, 0),
    (77000, 59108, 26087, 28524),
    (78000, 51154, 34336, 28546),
    (79000, 59483, 25708, 28498),
    (80000, 0, 91517, 0),
    (81000, 53967, 31283, 28821),
    (82000, 51226, 34441, 28563),
    (83000, 57438, 28036, 28499),
    (84000, 1, 91622, 0),
    (85000, 54497, 30729, 28809),
    (86000, 59306, 26016, 28840),
    (87000, 54251, 30927, 28778),
    (88000, 1, 91393, 0),
    (89000, 64453, 21056, 28510),
    (90000, 54132, 31146, 33382),
    (91000, 56192, 29046, 28788),
    (92000, 1, 91281, 0),
    (93000, 55477, 29791, 28775),
    (94000, 59099, 26172, 28829),
    (95000, 51762, 33747, 28510),
    (96000, 0, 91534, 0),
    (97000, 57261, 28263, 28525),
    (98000, 57411, 28105, 28807),
    (99000, 50090, 35136, 28808),
    (100000, 0, 91657, 0),
    (101000, 60777, 24423, 28798),
    (102000, 55029, 30490, 28571),
    (103000, 55006, 30807, 28491),
    (104000, 0, 91720, 0),
    (105000, 59427, 25947, 28801),
    (106000, 59725, 25827, 28560),
    (107000, 59742, 25937, 28506),
    (108000, 0, 91664, 0),
    (109000, 58748, 26620, 28821),
    (110000, 59850, 25742, 28820),
    (111000, 57067, 28213, 28805),
    (112000, 1, 91554, 0),
    (113000, 63509, 21140, 28863),
    (114000, 58596, 26537, 28840),
    (115000, 58866, 26368, 28799),
    (116000, 0, 91404, 0),
    (117000, 56892, 28675, 28793),
    (118000, 54845, 30431, 28827),
    (119000, 56867, 28430, 28764),
    (120000, 0, 91457, 0),
    (121000, 60845, 24436, 28763),
    (122000, 58411, 26952, 28803),
    (123000, 56985, 23722, 28778),
    (124000, 0, 91491, 0),
    (125000, 55635, 29740, 28821),
    (126000, 57902, 27404, 28816),
    (127000, 55206, 30279, 28765),
    (128000, 0, 91371, 0),
    (129000, 60445, 25036, 28523),
    (129526, 0, 91605, 0),
];

/// `pasul intreg pe pasii 2..129526: ... mediana 114725 us`.
const STEP_MEDIAN_US: u32 = 114_725;
/// `loturile trase pe rand de pe disc (P6-427): 518152 citite, ... media 10268 us pe lot`.
const READS: u64 = 518_152;
const READ_MEAN_US: u32 = 10_268;
const STEPS: u64 = 129_526;
/// The 13:34 run (symbol phase, synthetic batches, step ~349 ms): `pasul urmator pregatit` median of steps 3..10.
const SYNTH_SYMBOL_PREP_US: u32 = 21_600;

/// Steady rows: past the first ten steps and not a checkpoint step (those show prep 0 and a ~91 ms wait).
fn steady() -> Vec<(u32, u32, u32, u32)> {
    ROWS.iter()
        .copied()
        .filter(|r| r.0 > 10 && r.1 > 1_000)
        .collect()
}

fn median(mut v: Vec<u32>) -> u32 {
    v.sort_unstable();
    v[v.len() / 2]
}

#[test]
fn t564_rows_are_the_report() {
    assert_eq!(ROWS.len(), 140, "steps 1-10, every 1000th and the last");
    assert_eq!(ROWS[0].0, 1);
    assert_eq!(ROWS[139].0, 129_526);
    let ck = ROWS.iter().filter(|r| r.0 > 1 && r.1 <= 1_000).count();
    assert_eq!(ck, 33, "33 checkpoints, one every 4000 steps");
    assert_eq!(steady().len(), 97);
}

#[test]
fn t564_board_window_is_constant() {
    // prep + wait = the time the board works while the processor prepares: if it is flat, the board is the
    // critical path of that window on every sampled step.
    let s = steady();
    let pw: Vec<u32> = s.iter().map(|r| r.1 + r.2).collect();
    let (lo, hi) = (*pw.iter().min().unwrap(), *pw.iter().max().unwrap());
    assert!(lo >= 80_000 && hi <= 86_000, "P + W in {lo}..{hi} µs");
    assert!((85_000..=85_600).contains(&median(pw)));
    // The whole step = P + W + S (the sending is not overlapped with the preparation).
    let pws = median(s.iter().map(|r| r.1 + r.2 + r.3).collect());
    assert!(
        STEP_MEDIAN_US.abs_diff(pws) <= 1_500,
        "P+W+S {pws} vs step {STEP_MEDIAN_US}"
    );
}

#[test]
fn t564_processor_reserve() {
    let s = steady();
    let w = median(s.iter().map(|r| r.2).collect());
    let w_min = s.iter().map(|r| r.2).min().unwrap();
    assert!((26_500..=27_500).contains(&w), "median reserve {w} µs");
    assert!(
        (17_000..=18_500).contains(&w_min),
        "smallest reserve {w_min} µs"
    );
    // As a share of the step: ~24 % median, ~16 % worst sampled step; of the board window: ~32 % / ~21 %.
    let share_step = w as f64 / STEP_MEDIAN_US as f64;
    let share_board = w as f64 / 85_300.0;
    assert!((0.22..0.25).contains(&share_step));
    assert!((0.30..0.33).contains(&share_board));
    assert!((0.15..0.17).contains(&(w_min as f64 / STEP_MEDIAN_US as f64)));
}

#[test]
fn t564_disk_reads_explain_the_preparation() {
    assert_eq!(
        READS - 4 * STEPS,
        48,
        "48 extra reads = steps 1-12 read twice (R69-4)"
    );
    let p = median(steady().iter().map(|r| r.1).collect());
    let without_reads = p - 4 * READ_MEAN_US;
    // ~17 ms left once the 4 reads are taken out, vs 21.6 ms on the synthetic symbol phase: the reads explain the
    // gap, but the two phases differ, so this stays CALCUL until a same-phase probe.
    assert!(
        (16_000..=18_500).contains(&without_reads),
        "prep without reads {without_reads} µs"
    );
    assert!(without_reads < SYNTH_SYMBOL_PREP_US);
}

// ---------------------------------------------------------------------------------------------------------------
// T565 (hand-over `V80-RASPUNSURI.md` §1 of e25-revizie-motor, R81-1 / R81-2; `docs/V80-1_REZERVA_PROCESORULUI.md` §4).
// CALCUL only, written AFTER the numbers were seen. Read in the OS code (`gpu_i14.rs` at `40ed9a9`, the two-slot guard
// branch): the step is P (prepare the next step) → W1 (wait for piece 1) → verdict + send piece 2 (no column) → S (send
// the next step's piece 1, queued BEHIND piece 2) → W2 (wait for piece 2); W1 and W2 both land in `asteptarea partilor`.
// So while the processor is in S the board first finishes piece 2 (d2) and then starts the next step's piece 1: x =
// S − d2 of the next piece 1 is already done when the next step's clock starts. On a step that does not prepare (the
// checkpoint steps: P = 0, S = 0) the wait is the whole board step minus that head start: W = board − x.

/// `timpul pe pas (median, 129526 pasi): placa 114109 us`, 19:44 run (patch phase).
const BOARD_PATCH_US: u32 = 114_109;
/// 13:34 run (symbol phase, synthetic batches): `placa 347211 us`, the one no-prep row `asteptarea partilor 324229`.
const BOARD_SYMBOL_US: u32 = 347_211;
const NOPREP_W_SYMBOL_US: u32 = 324_229;
/// `in afara placii (pasul intreg - placa, median): 609 us` (19:44 run).
const OUTSIDE_BOARD_US: u32 = 609;
/// `98022912 parametri` (19:44 run, 16 × 768).
const PARAMS: u64 = 98_022_912;
/// RTX 3070 Ti memory bandwidth, public spec: 19 Gbps × 256 bit = 608 GB/s.
const PEAK_BYTES_PER_S: f64 = 608.0e9;

/// Steps past the first that do not prepare the next one (the 33 checkpoint steps).
fn no_prep() -> Vec<(u32, u32, u32, u32)> {
    ROWS.iter()
        .copied()
        .filter(|r| r.0 > 1 && r.1 <= 1_000)
        .collect()
}

#[test]
fn t565_no_prep_steps_wait_the_board_minus_a_head_start() {
    let c = no_prep();
    assert_eq!(c.len(), 33);
    assert!(
        c.iter().all(|r| r.3 == 0),
        "nothing of the next step is sent"
    );
    let w = median(c.iter().map(|r| r.2).collect());
    assert!((91_000..=92_000).contains(&w), "no-prep wait {w} µs");
    let x = BOARD_PATCH_US - w;
    assert!((22_000..=23_200).contains(&x), "head start x = {x} µs");
    // The symbol phase has the same S (28.8 ms) and the same parameters, hence the same piece 2 and the same x.
    let x_sym = BOARD_SYMBOL_US - NOPREP_W_SYMBOL_US;
    assert!(x.abs_diff(x_sym) <= 1_000, "x {x} vs symbol phase {x_sym}");
}

#[test]
fn t565_piece_two_is_short_and_hidden_under_s() {
    let s = median(steady().iter().map(|r| r.3).collect());
    let w_np = median(no_prep().iter().map(|r| r.2).collect());
    let x = BOARD_PATCH_US - w_np;
    let d2 = s - x;
    assert!((5_000..=7_000).contains(&d2), "piece 2 ≈ {d2} µs");
    // Piece 2 is the Adam step (p, m, v read + written, g read: 7 × 4 B per parameter) plus the copies back. It cannot
    // be faster than the bandwidth allows, and ~6 ms is what 98 M parameters need at ~80 % of the peak.
    let floor_us = (7 * 4 * PARAMS) as f64 / PEAK_BYTES_PER_S * 1e6;
    assert!(
        (4_400.0..4_600.0).contains(&floor_us),
        "Adam floor {floor_us} µs"
    );
    assert!(d2 as f64 >= floor_us);
    // d2 < S: piece 2 ends while the processor is still sending, so W2 ≈ 0 on steady steps (DEDUS) and the
    // reserve W is in practice W1.
    assert!(d2 < s / 3);
}

#[test]
fn t565_board_time_adds_up() {
    // piece 1 = P + W + x (W2 ≈ 0), piece 2 = d2: together the board step, within a millisecond.
    let st = steady();
    let pw = median(st.iter().map(|r| r.1 + r.2).collect());
    let s = median(st.iter().map(|r| r.3).collect());
    let x = BOARD_PATCH_US - median(no_prep().iter().map(|r| r.2).collect());
    let piece1 = pw + x;
    let d2 = s - x;
    assert!(
        (piece1 + d2).abs_diff(BOARD_PATCH_US) <= 1_000,
        "{piece1} + {d2} vs {BOARD_PATCH_US}"
    );
    // R81-2: the board works ~all the step; the only gap is the verdict + sending piece 2 (no column), ~0.6 ms.
    let gap = STEP_MEDIAN_US - median(st.iter().map(|r| r.1 + r.2 + r.3).collect());
    assert!(
        gap.abs_diff(OUTSIDE_BOARD_US) <= 1_000,
        "gap {gap} vs outside {OUTSIDE_BOARD_US}"
    );
    assert!(BOARD_PATCH_US as f64 / STEP_MEDIAN_US as f64 > 0.99);
}
