//! C-198 step 2.4 (`PLAN-OS.md` in the hub): the screen stays alive while the board trains — view always, control with
//! today's guards, and the training at most 1 % slower. The Cyber-GPU side, without the board: what the screen shares
//! with the training step (the board's memory, the PCIe link, the processor), the arithmetic of each cost, and the
//! reader of the OS probe that decides it. The analysis, the predictions and the rule E1–E4 were written BEFORE the
//! probe, in `docs/C-198_2.4_ECRAN_IN_ANTRENARE.md`; this file only computes and reads.
//!
//! - [`ScreenLoad`]: the bytes the desktop writes into BAR1 per second and their share of the board's memory traffic;
//!   the length of one burst of writes on the link (CALCUL).
//! - [`delay_per_step_us`]: how long a training step can be held up by those bursts (worst case and expected).
//! - [`parse_blocks`] / [`judge`]: the proposed OS rows (`ecran in antrenare (C-198 2.4): bloc …`), alternate blocks A
//!   (no screen load) and B (screen load), judged by E1 (speed), E2 (screen alive), E3 (the run), E4 (board, informative).
//!
//! Pure text and arithmetic: nothing here touches (or simulates) the board.

use alloc::vec::Vec;

use crate::c197_verdict::Answer;
use crate::c198_lot::parse_run;
use crate::f7_verdict::{Band, Place};

/// MEASURED (the OS's `hw` row on the workstation, os-192 and later): the boot framebuffer, 1920 × 1080, 32 bpp.
pub const FB_WIDTH: u64 = 1920;
/// See [`FB_WIDTH`].
pub const FB_HEIGHT: u64 = 1080;
/// MEASURED: the framebuffer's pitch in bytes (8 192, not 7 680): the screen holds 8 847 360 bytes of BAR1.
pub const FB_PITCH: u64 = 8192;
/// The remote screen's tile edge (`ecran` crate of the OS, C-189): 64 × 64 pixels.
pub const TILE: u64 = 64;
/// The board's memory bandwidth (public NVIDIA specification of the RTX 3070 Ti: 19 Gbps GDDR6X × 256 bits), bytes/s.
pub const VRAM_BYTES_PER_S: u64 = 608_000_000_000;
/// The monitor's refresh (the display engine reads the whole screen this many times a second; already present in every
/// measured step, the monitor was always on).
pub const SCANOUT_HZ: u64 = 60;
/// The limit of `PLAN-OS.md` 2.4: the training at most 1 % slower, per mille.
pub const LIMIT_PER_MILLE: u64 = 10;
/// MEASURED (os-630, 8 Dec): the witness step, whole step, µs.
pub const WITNESS_STEP_US: u64 = 70_334;
/// CALCUL (C-198 1.4, `c198_lot`): the board step at batch 6 × accumulation 4, µs.
pub const KRONOS_SHAPE_STEP_US: u64 = 271_100;
/// The probe's screen load: frames per second, every tile changed in each frame (the worst desktop: a full-screen
/// animation).
pub const PROBE_FPS: u64 = 10;
/// E2: a B block keeps at least this share of the frames asked, per mille.
pub const E2_FRAMES_PER_MILLE: u64 = 900;
/// E2: no gap between two frames longer than this, ms.
pub const E2_GAP_MS: u64 = 1000;
/// The probe's shape: at least this many blocks of each kind, each of at least [`MIN_BLOCK_STEPS`] steps.
pub const MIN_BLOCKS: usize = 4;
/// See [`MIN_BLOCKS`].
pub const MIN_BLOCK_STEPS: u64 = 25;
/// E4 (informative): the board's own time, B over A, per mille (no change expected: 998–1 002).
pub const E4_BOARD_PER_MILLE: Band = Band::new(998, 1002);
/// E1 prediction (written before): the whole step B over A, per mille.
pub const E1_PREDICTED_PER_MILLE: Band = Band::new(1000, 1004);

/// Tiles of [`TILE`] pixels that cover a `w` × `h` screen (partial tiles at the edges count).
pub fn tiles(w: u64, h: u64) -> u64 {
    w.div_ceil(TILE) * h.div_ceil(TILE)
}

/// The screen work the desktop and the remote screen add while the board trains.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScreenLoad {
    /// Frames per second.
    pub fps: u64,
    /// Tiles changed in each frame.
    pub tiles_per_frame: u64,
}

impl ScreenLoad {
    /// The probe's load: [`PROBE_FPS`] frames per second, the whole 1920 × 1080 screen changed in each.
    pub fn probe() -> Self {
        ScreenLoad {
            fps: PROBE_FPS,
            tiles_per_frame: tiles(FB_WIDTH, FB_HEIGHT),
        }
    }

    /// Bytes written into BAR1 for one frame (only the changed tiles' visible pixels, 4 bytes each; the RAM copy of
    /// the screen is written too, but that is not on the board).
    pub fn bytes_per_frame(&self) -> u64 {
        let full = tiles(FB_WIDTH, FB_HEIGHT);
        let visible = FB_WIDTH * FB_HEIGHT * 4;
        // The edge tiles are partly outside the screen: scale the visible bytes by the share of tiles changed.
        visible * self.tiles_per_frame.min(full) / full
    }

    /// Bytes written into BAR1 per second.
    pub fn bar1_bytes_per_s(&self) -> u64 {
        self.bytes_per_frame() * self.fps
    }

    /// The share of the board's memory bandwidth those writes take, parts per million.
    pub fn vram_share_ppm(&self) -> u64 {
        self.bar1_bytes_per_s() * 1_000_000 / VRAM_BYTES_PER_S
    }

    /// One frame's burst of writes on the link, µs, when the processor writes into BAR1 at `write_mb_s` MB/s.
    pub fn burst_us(&self, write_mb_s: u64) -> u64 {
        if write_mb_s == 0 {
            return u64::MAX;
        }
        self.bytes_per_frame().div_ceil(write_mb_s)
    }

    /// The share of time the link is busy with the screen's bursts, per mille.
    pub fn busy_per_mille(&self, write_mb_s: u64) -> u64 {
        (self.burst_us(write_mb_s).saturating_mul(self.fps) / 1000).min(1000)
    }
}

/// The display engine's own reads of the screen (60 times a second), share of the board's memory bandwidth, ppm.
/// Not new for 2.4: it is in every measured step.
pub fn scanout_share_ppm() -> u64 {
    FB_WIDTH * FB_HEIGHT * 4 * SCANOUT_HZ * 1_000_000 / VRAM_BYTES_PER_S
}

/// The 1 % budget of a step, µs.
pub fn budget_us(step_us: u64) -> u64 {
    step_us * LIMIT_PER_MILLE / 1000
}

/// How long the screen's bursts can hold up one training step, µs: (worst case, expected).
///
/// The step's reads over the link (the completion record polled every 100 µs, the records read at the end) cannot pass
/// writes posted before them (PCIe ordering): a read that lands in a burst waits for the rest of it. Worst case: every
/// burst in the step lands on a read that matters, `ceil(step × fps)` bursts × the burst. Expected: only the read that
/// sees the end of the step matters; it waits on average half a burst, and only when a burst is running (busy share).
pub fn delay_per_step_us(step_us: u64, load: &ScreenLoad, write_mb_s: u64) -> (u64, u64) {
    let burst = load.burst_us(write_mb_s);
    let bursts = (step_us * load.fps).div_ceil(1_000_000);
    let worst = bursts.saturating_mul(burst);
    let expected = load.busy_per_mille(write_mb_s) * burst / 2 / 1000;
    (worst, expected)
}

/// The kind of a probe block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// No screen load (the witness).
    A,
    /// The screen load ([`PROBE_FPS`] full frames a second through the remote screen's encoder).
    B,
}

/// One `ecran in antrenare (C-198 2.4): bloc …` row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    pub index: u64,
    pub kind: Kind,
    pub steps: u64,
    /// Median whole step in the block, µs.
    pub whole_median_us: u64,
    /// Median board time in the block, µs.
    pub board_median_us: u64,
    /// Frames made / frames asked.
    pub frames: u64,
    pub frames_asked: u64,
    /// The longest gap between two frames, ms.
    pub longest_gap_ms: u64,
}

const ROW_TAG: &str = "ecran in antrenare (C-198 2.4): bloc ";

fn first_number(s: &str) -> Option<u64> {
    let s = s.trim_start();
    let end = s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());
    s[..end].parse().ok()
}

fn after(s: &str, key: &str) -> Option<u64> {
    s.find(key).and_then(|i| first_number(&s[i + key.len()..]))
}

/// Reads every block row of the report (format: `docs/C-198_2.4_ECRAN_IN_ANTRENARE.md` §5). A row missing a number
/// is skipped.
pub fn parse_blocks(text: &str) -> Vec<Block> {
    let mut out = Vec::new();
    for line in text.lines() {
        let Some(i) = line.find(ROW_TAG) else {
            continue;
        };
        let rest = &line[i + ROW_TAG.len()..];
        let Some(index) = first_number(rest) else {
            continue;
        };
        let after_index = rest
            .trim_start_matches(|c: char| c.is_ascii_digit())
            .trim_start();
        let kind = if after_index.starts_with("A ") || after_index.starts_with("A(") {
            Kind::A
        } else if after_index.starts_with("B ") || after_index.starts_with("B(") {
            Kind::B
        } else {
            continue;
        };
        let steps = rest.find(" pasi,").and_then(|j| {
            let head = &rest[..j];
            let start = head
                .rfind(|c: char| !c.is_ascii_digit())
                .map_or(0, |k| k + 1);
            first_number(&head[start..])
        });
        let (Some(steps), Some(whole), Some(board), Some(frames), Some(asked), Some(gap)) = (
            steps,
            after(rest, "pasul intreg median "),
            after(rest, "placa median "),
            after(rest, "cadre "),
            after(rest, " din "),
            after(rest, "cel mai lung gol intre cadre "),
        ) else {
            continue;
        };
        out.push(Block {
            index,
            kind,
            steps,
            whole_median_us: whole,
            board_median_us: board,
            frames,
            frames_asked: asked,
            longest_gap_ms: gap,
        });
    }
    out
}

fn median(mut v: Vec<u64>) -> Option<u64> {
    if v.is_empty() {
        return None;
    }
    v.sort_unstable();
    let n = v.len();
    Some(if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]).div_ceil(2)
    })
}

/// The verdict of the 2.4 probe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Verdict24 {
    /// E1: the median of the B blocks' whole-step medians over the A blocks', per mille, at most 1 010.
    pub e1_speed: Answer,
    /// That ratio, per mille (rounded up), when there are enough blocks.
    pub whole_per_mille: Option<u64>,
    /// E2: every B block kept ≥ 90 % of the frames asked, no gap over 1 s.
    pub e2_alive: Answer,
    /// E3: the run itself — every step ran, 0 weights that are not numbers, the #513 part `TRECE`.
    pub e3_run: Answer,
    /// E4 (informative): the board's own time, B over A, per mille, against 998–1 002.
    pub e4_board: Option<Place>,
    /// That ratio, per mille.
    pub board_per_mille: Option<u64>,
    /// Step 2.4 passes on the Cyber-GPU side: E1, E2 and E3 all Yes.
    pub passes: bool,
}

fn ratio_per_mille(b: u64, a: u64) -> Option<u64> {
    (a > 0).then(|| (b * 1000).div_ceil(a))
}

/// Judges a report of the 2.4 probe by the rule of `docs/C-198_2.4_ECRAN_IN_ANTRENARE.md` §4 (written before).
pub fn judge(text: &str) -> Verdict24 {
    let blocks = parse_blocks(text);
    let ok = |k: Kind| -> Vec<Block> {
        blocks
            .iter()
            .copied()
            .filter(|b| b.kind == k && b.steps >= MIN_BLOCK_STEPS)
            .collect()
    };
    let (a, b) = (ok(Kind::A), ok(Kind::B));
    let enough = a.len() >= MIN_BLOCKS && b.len() >= MIN_BLOCKS;
    let med = |v: &[Block], f: fn(&Block) -> u64| median(v.iter().map(f).collect());
    let (whole_per_mille, board_per_mille) = if enough {
        (
            med(&b, |x| x.whole_median_us)
                .zip(med(&a, |x| x.whole_median_us))
                .and_then(|(y, x)| ratio_per_mille(y, x)),
            med(&b, |x| x.board_median_us)
                .zip(med(&a, |x| x.board_median_us))
                .and_then(|(y, x)| ratio_per_mille(y, x)),
        )
    } else {
        (None, None)
    };
    let e1 = match whole_per_mille {
        Some(r) if r <= 1000 + LIMIT_PER_MILLE => Answer::Yes,
        Some(_) => Answer::No,
        None => Answer::Undecided,
    };
    let all_b: Vec<Block> = blocks
        .iter()
        .copied()
        .filter(|x| x.kind == Kind::B)
        .collect();
    let e2 = if all_b.is_empty() {
        Answer::Undecided
    } else if all_b.iter().all(|x| {
        x.frames_asked > 0
            && x.frames * 1000 >= x.frames_asked * E2_FRAMES_PER_MILLE
            && x.longest_gap_ms <= E2_GAP_MS
    }) {
        Answer::Yes
    } else {
        Answer::No
    };
    let run = parse_run(text);
    let e3 = if !run.result_line {
        Answer::Undecided
    } else if run.steps.is_some_and(|(r, m)| r == m && m > 0)
        && run.nonfinite_weights == Some(0)
        && run.result_513_passes
        && !run.refused
    {
        Answer::Yes
    } else {
        Answer::No
    };
    Verdict24 {
        e1_speed: e1,
        whole_per_mille,
        e2_alive: e2,
        e3_run: e3,
        e4_board: board_per_mille.map(|r| E4_BOARD_PER_MILLE.place(r as u32)),
        board_per_mille,
        passes: e1 == Answer::Yes && e2 == Answer::Yes && e3 == Answer::Yes,
    }
}
