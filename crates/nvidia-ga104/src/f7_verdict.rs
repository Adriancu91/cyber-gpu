//! C-173 F (FlashAttention F7): the reading of the board rows `--pas-atentie-fa`, with the bands written BEFORE any F7
//! number from the board (os-629 had not run when this was pushed).
//!
//! - [`parse_fa_profile`] reads the OS report line of P6-407 (from os-630 on): `--pas-atentie-fa pe program (mediana pe N
//!   pasi, ms pe pas): attn_fwd_fa A, attn_dsum B, attn_back_kv_fa C, attn_back_tile_tc16_h16_dq D; F7 in total E`;
//! - [`parse_fa_arena_mib`] reads the arena of the P6-405 line (`--pas-atentie-fa: … arena N MiB`);
//! - [`judge_f6`] / [`judge_f7`] place the numbers in the bands of `docs/C-173_ATENTIA_PROPRIE_PLAN.md` §13.4 (F-6 / F-7,
//!   T440 / T444e) and §25 (F-6' / F-7', T454), unchanged, and apply the reading rule of §13.4 (losses first, then the gain
//!   at lot 6: >= 1.0 ms default, 0.3–1.0 ms only for the big lot, below 0.3 ms only lot 12 counts).
//!
//! Pure arithmetic on numbers the caller read from a report: nothing here touches (or simulates) the board.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::train_profile::{FLASH_DQ_PROG, FLASH_DSUM_PROG, FLASH_FWD_PROG, FLASH_KV_PROG};

/// The per-program line of P6-407, in µs per step (median over `steps` steps).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FaProfile {
    pub steps: u32,
    pub fwd_us: u32,
    pub dsum_us: u32,
    pub kv_us: u32,
    pub dq_us: u32,
    /// The OS's own total (sum of the four medians).
    pub total_us: u32,
}

impl FaProfile {
    /// The four programs in launch order, with their names (the same as `train_profile`'s F7 names).
    pub fn programs(&self) -> [(&'static str, u32); 4] {
        [
            (FLASH_FWD_PROG, self.fwd_us),
            (FLASH_DSUM_PROG, self.dsum_us),
            (FLASH_KV_PROG, self.kv_us),
            (FLASH_DQ_PROG, self.dq_us),
        ]
    }
}

/// `"12.345"` (the OS's `{}.{:03}` ms) → 12 345 µs. Refuses anything else (no sign, exactly 3 decimals).
fn ms3_to_us(s: &str) -> Option<u32> {
    let (a, b) = s.trim().split_once('.')?;
    if a.is_empty()
        || b.len() != 3
        || !a.bytes().all(|c| c.is_ascii_digit())
        || !b.bytes().all(|c| c.is_ascii_digit())
    {
        return None;
    }
    a.parse::<u32>()
        .ok()?
        .checked_mul(1000)?
        .checked_add(b.parse::<u32>().ok()?)
}

/// After `name ` in `s`, the value up to the next `,` / `;` / ` ` / `)`.
fn value_after<'a>(s: &'a str, name: &str) -> Option<&'a str> {
    let i = s.find(name)? + name.len();
    let rest = s[i..].strip_prefix(' ')?;
    let end = rest.find([',', ';', ' ', ')']).unwrap_or(rest.len());
    Some(&rest[..end])
}

/// Reads the P6-407 line; the last one in `text` wins. `None` if no line has all six numbers, or if the OS's total is not
/// the sum of the four (±1 µs per program for the rounding to whole µs).
pub fn parse_fa_profile(text: &str) -> Option<FaProfile> {
    let mut last = None;
    for line in text.lines() {
        let Some(rest) = line
            .split("--pas-atentie-fa pe program (mediana pe ")
            .nth(1)
        else {
            continue;
        };
        let Some((n, rest)) = rest.split_once(" pasi") else {
            continue;
        };
        let Ok(steps) = n.trim().parse::<u32>() else {
            continue;
        };
        let get = |name: &str| value_after(rest, name).and_then(ms3_to_us);
        let (Some(fwd_us), Some(dsum_us), Some(kv_us), Some(dq_us), Some(total_us)) = (
            get(FLASH_FWD_PROG),
            get(FLASH_DSUM_PROG),
            get(FLASH_KV_PROG),
            get(FLASH_DQ_PROG),
            get("F7 in total"),
        ) else {
            continue;
        };
        let sum = fwd_us as u64 + dsum_us as u64 + kv_us as u64 + dq_us as u64;
        if sum.abs_diff(total_us as u64) > 4 {
            continue;
        }
        last = Some(FaProfile {
            steps,
            fwd_us,
            dsum_us,
            kv_us,
            dq_us,
            total_us,
        });
    }
    last
}

/// The arena (MiB, `Plan::bytes() >> 20`) of the P6-405 line `--pas-atentie-fa: … arena N MiB`; the last one wins.
pub fn parse_fa_arena_mib(text: &str) -> Option<u32> {
    let mut last = None;
    for line in text.lines() {
        let Some(rest) = line.split("--pas-atentie-fa: ").nth(1) else {
            continue;
        };
        let Some(v) = value_after(rest, "arena").and_then(|v| v.parse::<u32>().ok()) else {
            continue;
        };
        if rest.contains(" MiB") {
            last = Some(v);
        }
    }
    last
}

/// A closed band in µs (or MiB for the arena).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Band {
    pub lo: u32,
    pub hi: u32,
}

/// Where a number fell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// Below the band (faster / smaller than predicted).
    Below,
    In,
    /// Above the band (slower / bigger than predicted).
    Above,
}

impl Band {
    pub const fn new(lo: u32, hi: u32) -> Self {
        Band { lo, hi }
    }
    pub fn place(&self, v: u32) -> Place {
        if v < self.lo {
            Place::Below
        } else if v > self.hi {
            Place::Above
        } else {
            Place::In
        }
    }
}

/// §13.4 F-6 (old, kept): the attention per step at lot 6, µs.
pub const F6_ATTN: Band = Band::new(7_700, 12_200);
/// §13.4 F-6 (old, kept): the whole step at lot 6, µs.
pub const F6_STEP: Band = Band::new(63_500, 68_000);
/// §25 F-6': the attention per step at lot 6, µs.
pub const F6P_ATTN: Band = Band::new(9_400, 13_500);
/// §25 F-6': the whole step at lot 6, µs.
pub const F6P_STEP: Band = Band::new(65_300, 69_400);
/// §25.2 F-6': each program, in launch order (fwd, dsum, kv, dQ), µs per step at lot 6.
pub const F6P_PROGRAMS: [Band; 4] = [
    Band::new(1_990, 2_940),
    Band::new(350, 510),
    Band::new(5_220, 8_090),
    Band::new(1_850, 2_000),
];
/// §25: above this, `attn_back_kv_fa` gets the plan of a <= 128-register variant (2 blocks per SM), µs.
pub const KV_REPLAN_US: u32 = 8_100;
/// F-7a: the arena at lot 6 = 3 826,5 MiB ± 2 (the OS prints `bytes >> 20`, i.e. rounded down).
pub const F7_ARENA_MIB: Band = Band::new(3_824, 3_828);
/// §13.4 F-7 (old, kept): the step at lot 12, µs.
pub const F7_STEP12: Band = Band::new(112_900, 128_700);
/// §25 F-7': the step at lot 12, µs.
pub const F7P_STEP12: Band = Band::new(119_600, 127_900);

/// The reading rule of §13.4, written before.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    /// The 10 losses outside the oracle's tolerance: F does not go in, however fast.
    Out,
    /// Gain >= 1.0 ms at lot 6: F becomes the default under `--pas-q8`.
    Default,
    /// Gain 0.3–1.0 ms: only for the big lot.
    BigLotOnly,
    /// Gain below 0.3 ms (or a loss): only lot 12 against lot 6 counts.
    Lot12Only,
}

/// §13.4 rule from the losses verdict and the two step times of the same start (witness, row with F7), µs.
pub fn rule(losses_ok: bool, witness_us: u32, row_us: u32) -> Rule {
    if !losses_ok {
        return Rule::Out;
    }
    let gain = witness_us as i64 - row_us as i64;
    if gain >= 1_000 {
        Rule::Default
    } else if gain >= 300 {
        Rule::BigLotOnly
    } else {
        Rule::Lot12Only
    }
}

/// The F-6 / F-6' verdict at lot 6.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct F6Verdict {
    /// The attention (sum of the four programs, µs) in F-6 / F-6'.
    pub attn_f6: Place,
    pub attn_f6p: Place,
    /// The step in F-6 / F-6'.
    pub step_f6: Place,
    pub step_f6p: Place,
    /// Each program in its §25.2 band (launch order).
    pub programs: [Place; 4],
    /// F-6'a: exactly one program out of its band and it is `attn_back_kv_fa`, on the slow side.
    pub f6pa: bool,
    /// `attn_back_kv_fa` above 8,1 ms: the <= 128-register variant gets a plan (plan first, §25).
    pub kv_replan: bool,
    /// Witness − row, µs (positive = F7 faster).
    pub gain_us: i64,
    pub rule: Rule,
}

/// Judges the lot-6 row: `p` from [`parse_fa_profile`], the step times of the witness and of the F7 row (same start, µs),
/// and the OS's losses verdict against S141 (`--date-reale`).
pub fn judge_f6(p: &FaProfile, witness_us: u32, row_us: u32, losses_ok: bool) -> F6Verdict {
    let attn = p.fwd_us + p.dsum_us + p.kv_us + p.dq_us;
    let progs = p.programs();
    let mut programs = [Place::In; 4];
    for (i, b) in F6P_PROGRAMS.iter().enumerate() {
        programs[i] = b.place(progs[i].1);
    }
    let out: Vec<usize> = (0..4).filter(|&i| programs[i] != Place::In).collect();
    F6Verdict {
        attn_f6: F6_ATTN.place(attn),
        attn_f6p: F6P_ATTN.place(attn),
        step_f6: F6_STEP.place(row_us),
        step_f6p: F6P_STEP.place(row_us),
        programs,
        f6pa: out.len() == 1 && out[0] == 2 && programs[2] == Place::Above,
        kv_replan: p.kv_us > KV_REPLAN_US,
        gain_us: witness_us as i64 - row_us as i64,
        rule: rule(losses_ok, witness_us, row_us),
    }
}

/// The F-7 / F-7' verdict at lot 12 (and F-7a, the arena at lot 6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct F7Verdict {
    pub arena: Option<Place>,
    pub step_f7: Place,
    pub step_f7p: Place,
    /// Tokens per second of lot 12 against the lot-6 witness, in tenths of a percent (+176 = +17,6 %).
    pub gain_permille: i64,
}

/// `lot12_us` = the lot-12 step, `witness6_us` = the lot-6 witness of the same start, `arena6_mib` = the arena of the
/// lot-6 F7 row (if the report had it).
pub fn judge_f7(lot12_us: u32, witness6_us: u32, arena6_mib: Option<u32>) -> F7Verdict {
    // Lot 12 carries twice the tokens of lot 6: rate ratio = 2 · witness / lot12.
    let gain_permille = if lot12_us == 0 {
        0
    } else {
        (2_000 * witness6_us as i64 + lot12_us as i64 / 2) / lot12_us as i64 - 1_000
    };
    F7Verdict {
        arena: arena6_mib.map(|m| F7_ARENA_MIB.place(m)),
        step_f7: F7_STEP12.place(lot12_us),
        step_f7p: F7P_STEP12.place(lot12_us),
        gain_permille,
    }
}

fn word(p: Place) -> &'static str {
    match p {
        Place::Below => "SUB banda (mai bine)",
        Place::In => "IN banda",
        Place::Above => "PESTE banda (mai rau)",
    }
}

fn ms(us: u32) -> String {
    format!("{},{:03} ms", us / 1000, us % 1000)
}

/// The verdict in words (Romanian, as the comparison notes), one line per check.
pub fn report_f6(p: &FaProfile, v: &F6Verdict) -> Vec<String> {
    let attn = p.fwd_us + p.dsum_us + p.kv_us + p.dq_us;
    let mut out = Vec::new();
    out.push(format!(
        "F-6 (vechi) atentia {}: {}; F-6' {}",
        ms(attn),
        word(v.attn_f6),
        word(v.attn_f6p)
    ));
    for (i, (name, us)) in p.programs().iter().enumerate() {
        let b = F6P_PROGRAMS[i];
        out.push(format!(
            "F-6' {}: {} (banda {}–{}): {}",
            name,
            ms(*us),
            ms(b.lo),
            ms(b.hi),
            word(v.programs[i])
        ));
    }
    out.push(format!(
        "F-6 (vechi) pasul: {}; F-6' {}",
        word(v.step_f6),
        word(v.step_f6p)
    ));
    out.push(format!(
        "F-6'a: {}",
        if v.f6pa {
            "CONFIRMAT (doar kv in afara benzii, pe partea lenta)"
        } else {
            "nu (vezi programele)"
        }
    ));
    if v.kv_replan {
        out.push(String::from("attn_back_kv_fa peste 8,1 ms: urmeaza planul variantei cu <= 128 registre (plan intai)"));
    }
    let sign = if v.gain_us >= 0 { "-" } else { "+" };
    out.push(format!(
        "pasul fata de martor: {}{}; regula §13.4: {}",
        sign,
        ms(v.gain_us.unsigned_abs() as u32),
        match v.rule {
            Rule::Out => "pierderi in afara tolerantei: F NU intra",
            Rule::Default => "castig >= 1,0 ms: F devine IMPLICIT sub --pas-q8",
            Rule::BigLotOnly => "castig 0,3–1,0 ms: F doar pentru lotul mare",
            Rule::Lot12Only => "castig sub 0,3 ms: conteaza doar lot 12 fata de lot 6",
        }
    ));
    out
}

/// §13.4 (1) / F-6: the oracle's relative tolerance on each of the 10 losses, row against the witness of the same start
/// (the band of the mixed step against PyTorch on #513; written before, unchanged).
pub const LOSS_TOL: f64 = 1e-3;

/// One `banc antrenare` line of the OS report (P6 bench line): the step time (`ms pe pas`, µs) and the losses / norms.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BenchRow {
    pub step_us: u32,
    pub losses: Vec<f64>,
    pub norms: Vec<f64>,
}

fn numbers_after(s: &str, name: &str) -> Vec<f64> {
    let Some(i) = s.find(name) else {
        return Vec::new();
    };
    let rest = &s[i + name.len()..];
    let end = rest.find('|').unwrap_or(rest.len());
    rest[..end]
        .split_whitespace()
        .map_while(|w| w.parse::<f64>().ok())
        .collect()
}

/// Reads the `banc antrenare:` line (`| ms pe pas 63.907 | … | pierderea a b … | norma a b …`); the last one wins.
/// `None` if no line has the step time and as many norms as losses (at least one).
pub fn parse_bench_row(text: &str) -> Option<BenchRow> {
    let mut last = None;
    for line in text.lines() {
        let Some(rest) = line.split("banc antrenare: ").nth(1) else {
            continue;
        };
        let Some(step_us) = value_after(rest, "| ms pe pas").and_then(ms3_to_us) else {
            continue;
        };
        let losses = numbers_after(rest, "| pierderea ");
        let norms = numbers_after(rest, "| norma ");
        if losses.is_empty() || losses.len() != norms.len() {
            continue;
        }
        last = Some(BenchRow {
            step_us,
            losses,
            norms,
        });
    }
    last
}

/// The relative deviation of each of `row` against `witness` (same length, witness values non-zero), or `None`.
pub fn rel_devs(witness: &[f64], row: &[f64]) -> Option<Vec<f64>> {
    if witness.is_empty() || witness.len() != row.len() {
        return None;
    }
    let mut out = Vec::with_capacity(row.len());
    for (w, r) in witness.iter().zip(row) {
        if *w == 0.0 || !w.is_finite() || !r.is_finite() {
            return None;
        }
        let d = (r - w) / w;
        out.push(if d < 0.0 { -d } else { d });
    }
    Some(out)
}

/// §13.4 (1): every loss of the row within [`LOSS_TOL`] of the witness. `None` if the rows cannot be compared.
///
/// The OS prints 4 decimals: a deviation is counted as within the tolerance only if it is, whatever the 5th decimal
/// (the printed difference minus 1e-4 absolute, the rounding of both numbers, must still be within) — and as outside
/// only if it is outside even with that allowance; in between is `Unsure`.
pub fn losses_verdict(witness: &[f64], row: &[f64]) -> Option<LossVerdict> {
    let devs = rel_devs(witness, row)?;
    let mut worst = 0usize;
    let mut out_steps = Vec::new();
    let mut unsure_steps = Vec::new();
    for (i, (w, r)) in witness.iter().zip(row).enumerate() {
        if devs[i] > devs[worst] {
            worst = i;
        }
        let d = if r > w { r - w } else { w - r };
        let wa = if *w < 0.0 { -*w } else { *w };
        let lo = (d - 1e-4).max(0.0) / wa;
        let hi = (d + 1e-4) / wa;
        if lo > LOSS_TOL {
            out_steps.push(i + 1);
        } else if hi > LOSS_TOL {
            unsure_steps.push(i + 1);
        }
    }
    Some(LossVerdict {
        max_rel: devs[worst],
        worst_step: worst + 1,
        out_steps,
        unsure_steps,
    })
}

/// The losses against the witness (steps counted from 1).
#[derive(Clone, Debug, PartialEq)]
pub struct LossVerdict {
    pub max_rel: f64,
    pub worst_step: usize,
    /// Steps outside [`LOSS_TOL`] even with the print rounding in their favour.
    pub out_steps: Vec<usize>,
    /// Steps that could be on either side because of the 4 printed decimals.
    pub unsure_steps: Vec<usize>,
}

impl LossVerdict {
    /// §13.4 (1) holds: no step outside and none unsure.
    pub fn ok(&self) -> bool {
        self.out_steps.is_empty() && self.unsure_steps.is_empty()
    }
}
