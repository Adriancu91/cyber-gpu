//! T567 (C-221 D, Adrian's note of 1 Jan 05:47: the RAM -> board path; `docs/C-221_DRUMUL_RAM_PLACA.md`). CALCUL only,
//! host arithmetic on numbers MEASURED on the board by the OS (link speed of session 207, the night-1 reports read by the
//! motor review, `N1-RAND7-0221.md`) and on the shape arithmetic of the 16 x 768 model. Nothing here runs on (or
//! simulates) the board. The asserts check our own paper: how many bytes cross the link per training step, how much of
//! the 349 ms step can be waiting on the link, and what the ideas on the list would cost or save.

/// Kronos shape: E 768, context 512, vocabulary 16 384.
const E: u64 = 768;
const CTX: u64 = 512;
const VOCAB: u64 = 16_384;

/// Weights of a GPT-2-style layer: qkv 3E^2 + 3E, projection E^2 + E, MLP 8E^2 + 5E, two LNs 4E.
fn params(layers: u64) -> u64 {
    layers * (12 * E * E + 13 * E) + VOCAB * E + CTX * E + 2 * E
}

/// MEASURED (session 207, slot x16 gen3): RAM -> VRAM 12.4 GB/s, VRAM -> RAM 13.5 GB/s.
const UP_BPS: f64 = 12.4e9;
const DOWN_BPS: f64 = 13.5e9;

/// MEASURED, night 1 row 7 (token phase, 16 x 768, 6 x 512 x 4): step median, board median, time outside the board.
const STEP_MS: f64 = 349.462;
const BOARD_MS: f64 = 347.633;
const OUTSIDE_MS: f64 = 1.784;
/// MEASURED: P (processor prepares, the board works), the disk read per batch, P with synthetic batches.
const P_DISK_MS: f64 = 62.59;
const P_SYNTH_MS: f64 = 21.9;
const DISK_PER_BATCH_MS: f64 = 10.95;
/// MEASURED: the largest transit of the shape (P6-680) and the 4 micro-batches' bound (T552-4).
const TRANSIT_MAX_B: u64 = 74_240;
const FOUR_MICRO_B: u64 = 307_712;
/// MEASURED: checkpoint 1 447 MiB; 17 checkpoints took 989.4 s out of the clock; clock of the token phase.
const PUNCT_MIB: u64 = 1_447;
const PUNCT_OUT_S: f64 = 989.4;
const PUNCTS_TOK: f64 = 17.0;
const CLOCK_END_S: f64 = 37_500.6;
const CLOCK_TOK_START_S: f64 = 15_001.0;
const STEPS_TOK: f64 = (193_803 - 129_526) as f64;
/// Patch phase: step 114.7 ms median, 33 checkpoints, 129 526 steps, clock 15 001 s.
const STEP_PATCH_MS: f64 = 114.7;
/// MEASURED: free VRAM after the arena at 16 x 768 6 x 4 (the night), and the text (C-221 note): 482.6 M tokens.
const FREE_MIB: u64 = 1_280;
const TEXT_TOKENS: u64 = 482_600_000;
const MIB: u64 = 1 << 20;

#[test]
fn t567_1_shape() {
    // 16 x 768 = the night's shape (126 383 616 weights); 12 x 768 = the 98 032 128 of C-210.
    assert_eq!(params(16), 126_383_616);
    assert_eq!(params(12), 98_032_128);
    // The model file on the stick (505 773 728 B) = 4 B per weight + a small header.
    let header = 505_773_728u64 - 4 * params(16);
    assert!(header < 256 * 1024, "header {header}");
}

#[test]
fn t567_2_link_per_step_is_small() {
    // The batches of one Kronos step (4 micro-batches) cross the link in microseconds.
    let up_ms = FOUR_MICRO_B as f64 / UP_BPS * 1e3;
    assert!(up_ms < 0.03, "{up_ms}");
    const { assert!(4 * TRANSIT_MAX_B <= FOUR_MICRO_B) };
    // Whatever is outside the board is at most 1.784 ms of 349.462 (0.51 %); the board is 99.5 %.
    let outside = OUTSIDE_MS / STEP_MS;
    assert!(outside < 0.0052, "{outside}");
    assert!((STEP_MS - BOARD_MS - 1.829).abs() < 0.01);
    // The disk reads (4 x 10.95 ms) sit inside P, which the board covers: P + W = 318 ms, W >= 152 ms.
    let disk = 4.0 * DISK_PER_BATCH_MS;
    assert!((P_DISK_MS - P_SYNTH_MS - disk).abs() < 6.0);
    const { assert!(P_DISK_MS < BOARD_MS - 152.0) };
}

#[test]
fn t567_3_checkpoint_is_the_disk_not_the_link() {
    let per = PUNCT_OUT_S / PUNCTS_TOK; // 58.2 s on average (the review writes ~56.9 s)
    assert!(per > 55.0 && per < 60.0, "{per}");
    let link_s = (PUNCT_MIB * MIB) as f64 / DOWN_BPS;
    assert!(link_s > 0.10 && link_s < 0.12, "{link_s}");
    assert!(link_s / per < 0.003);
    // Share of the wall time of the token phase spent in checkpoints (the clock excludes them).
    let clock = CLOCK_END_S - CLOCK_TOK_START_S;
    assert!(
        (clock - STEPS_TOK * STEP_MS / 1e3).abs() < 60.0,
        "clock {clock}"
    );
    let share_tok = PUNCT_OUT_S / (clock + PUNCT_OUT_S);
    assert!(share_tok > 0.040 && share_tok < 0.044, "{share_tok}");
    // Patch phase, same checkpoint (DEDUS: 33 x ~56.9 s), one every 4 000 steps of 114.7 ms.
    let share_patch = 56.9 / (4_000.0 * STEP_PATCH_MS / 1e3 + 56.9);
    assert!(share_patch > 0.10 && share_patch < 0.12, "{share_patch}");
    // Checkpoints every 8 000 steps instead of 4 000: half the time.
    let tok8 = 56.9 / (8_000.0 * STEP_MS / 1e3 + 56.9);
    assert!(tok8 > 0.019 && tok8 < 0.021, "{tok8}");
}

#[test]
fn t567_4_optimizer_state_in_ram() {
    let p = params(16);
    let mv = (8 * p) as f64; // m and v, f32
    let f32_ms = mv / UP_BPS * 1e3 + mv / DOWN_BPS * 1e3;
    assert!((f32_ms - 156.4).abs() < 0.5, "{f32_ms}");
    let bf16_ms = f32_ms / 2.0;
    let q8_ms = f32_ms / 4.0;
    // Without overlap: tokens 349.5 -> 505.9 / 427.7 / 388.6 ms (69 % / 82 % / 90 % of today's speed).
    for (extra, lo, hi) in [
        (f32_ms, 0.68, 0.70),
        (bf16_ms, 0.81, 0.83),
        (q8_ms, 0.89, 0.91),
    ] {
        let r = STEP_MS / (STEP_MS + extra);
        assert!(r > lo && r < hi, "{extra} {r}");
    }
    // The size gained on the board by m, v in bf16 without any RAM: 4 B per weight.
    let saved_mib = 4 * p / MIB;
    assert_eq!(saved_mib, 482);
}

#[test]
fn t567_5_text_on_board() {
    let text_mib = 2 * TEXT_TOKENS / MIB; // 16-bit tokens (vocabulary 16 384 < 65 536)
    assert_eq!(text_mib, 920);
    assert!(text_mib < FREE_MIB);
    assert_eq!(FREE_MIB - text_mib, 360);
    // The step would not get faster: the disk reads are under the board; the bound is the time outside the board.
    let best_gain_ms = OUTSIDE_MS;
    assert!(best_gain_ms / STEP_MS < 0.006);
}
