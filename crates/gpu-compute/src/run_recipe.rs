//! C-183 A0 part 2 — the recipe of a Kronos start package → the loop's [`RunConfig`] (`docs/C-183_A0_PACHET.md` §5).
//!
//! The package's `reteta.json` carries `comanda_windows`: the `laborator_date` command of the Windows run, with only
//! the options that differ from the parser's defaults (Kronos's `pachet_os._argv_din`, read as a specification; this
//! code is ours). [`KronosArgs::from_command`] reads it back with the same defaults, [`RunConfig::from_kronos`] does
//! Kronos's own f64 arithmetic on it (`laborator_trepte.setari_model`, `ModelTrepte.secunde_bucati`,
//! `laborator_date.main`: budget `minute · 60.0`), and the two `check_*` refuse a window list or a start file that
//! belong to another recipe. Pure functions, no I/O, no panics on any input.

use gpu_core::error::{GpuError, GpuResult};

use crate::kfe1::Windows;
use crate::run_loop::{ClockLr, RunConfig};
use crate::train::Arch;

fn bad(why: &'static str) -> GpuError {
    GpuError::InvalidArgument(why)
}

/// The `laborator_date` arguments that shape the loop and the model (names as in `reteta.json` → `argumente`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KronosArgs {
    /// 0 = tokens only, 1 = patch phase first (`--reteta`, required).
    pub reteta: u32,
    pub minute: f64,
    pub k: u64,
    pub minute_bucati: f64,
    pub straturi: u64,
    pub capete: u64,
    pub n_emb: u64,
    pub context: u64,
    pub lot: u64,
    pub adunare: u64,
    pub rata: f64,
    pub incalzire_minute: f64,
    pub racire_minute: f64,
    pub secunde_intre_randuri: f64,
}

/// Options `laborator_date` knows that change neither the loop nor the model's shape: the mixture weights are already
/// in the groups of `ferestre.bin`, the seed in `start_f32.kgr`, the rest is about files and the final exams.
const IGNORED_WITH_VALUE: [&str; 6] = [
    "--iesire",
    "--harta",
    "--amestec",
    "--samanta",
    "--dispozitiv",
    "--memorie-max-gb",
];
const IGNORED_FLAGS: [&str; 3] = ["--martori", "--fara-r1", "--fara-examene"];
/// The clock-dependent mixture: the package refuses it, so do we.
const REFUSED: [&str; 2] = ["--amestec-2", "--minut-schimb"];

fn float(v: Option<&str>) -> GpuResult<f64> {
    let v = v.ok_or(bad("kronos command: option without a value"))?;
    let x: f64 = v.parse().map_err(|_| bad("kronos command: not a number"))?;
    if x.is_finite() {
        Ok(x)
    } else {
        Err(bad("kronos command: number not finite"))
    }
}

fn int(v: Option<&str>) -> GpuResult<u64> {
    v.ok_or(bad("kronos command: option without a value"))?
        .parse()
        .map_err(|_| bad("kronos command: not a whole number"))
}

impl KronosArgs {
    /// The parser's defaults (`laborator_date.parser()`; `--rata` = `laborator_trepte.RATA_VARF`), recipe 0.
    pub const DEFAULT: KronosArgs = KronosArgs {
        reteta: 0,
        minute: 60.0,
        k: 4,
        minute_bucati: 40.0,
        straturi: 12,
        capete: 12,
        n_emb: 768,
        context: 512,
        lot: 12,
        adunare: 8,
        rata: 6e-4,
        incalzire_minute: 3.0,
        racire_minute: 15.0,
        secunde_intre_randuri: 60.0,
    };

    /// Reads a `laborator_date` command: either `comanda_windows` whole (everything up to the word ending in
    /// `laborator_date.py` is skipped) or only its options. Words are separated by spaces, as `_argv_din` joins them
    /// (no quoting, no `--option=value`). Options left out keep their defaults; a repeated option keeps its last value
    /// (as argparse). Refuses: an unknown option, `--amestec-2` / `--minut-schimb`, a missing or unreadable value, no
    /// `--reteta` or one other than 0 / 1, recipe 1 with K < 2 or `minute_bucati` ≤ 0, zero sizes.
    pub fn from_command(text: &str) -> GpuResult<KronosArgs> {
        let words: alloc::vec::Vec<&str> = text.split_whitespace().collect();
        let first = words
            .iter()
            .position(|w| w.ends_with("laborator_date.py"))
            .map_or(0, |i| i + 1);
        let mut a = Self::DEFAULT;
        let mut reteta = None;
        let mut it = words[first..].iter().copied();
        while let Some(w) = it.next() {
            match w {
                "--reteta" => {
                    reteta = Some(match int(it.next())? {
                        0 => 0,
                        1 => 1,
                        _ => return Err(bad("kronos command: --reteta must be 0 or 1")),
                    })
                }
                "--minute" => a.minute = float(it.next())?,
                "--k" => a.k = int(it.next())?,
                "--minute-bucati" => a.minute_bucati = float(it.next())?,
                "--straturi" => a.straturi = int(it.next())?,
                "--capete" => a.capete = int(it.next())?,
                "--n-emb" => a.n_emb = int(it.next())?,
                "--context" => a.context = int(it.next())?,
                "--lot" => a.lot = int(it.next())?,
                "--adunare" => a.adunare = int(it.next())?,
                "--rata" => a.rata = float(it.next())?,
                "--incalzire-minute" => a.incalzire_minute = float(it.next())?,
                "--racire-minute" => a.racire_minute = float(it.next())?,
                "--secunde-intre-randuri" => a.secunde_intre_randuri = float(it.next())?,
                _ if IGNORED_WITH_VALUE.contains(&w) => {
                    it.next()
                        .ok_or(bad("kronos command: option without a value"))?;
                }
                _ if IGNORED_FLAGS.contains(&w) => {}
                _ if REFUSED.contains(&w) => {
                    return Err(bad(
                        "kronos command: a clock-dependent mixture (--amestec-2) is not supported",
                    ));
                }
                _ => return Err(bad("kronos command: unknown word")),
            }
        }
        a.reteta = reteta.ok_or(bad("kronos command: --reteta is required"))?;
        if a.reteta == 1 && (a.k < 2 || a.minute_bucati <= 0.0) {
            return Err(bad(
                "kronos command: recipe 1 needs --k >= 2 and --minute-bucati > 0",
            ));
        }
        if a.straturi == 0
            || a.capete == 0
            || a.n_emb == 0
            || a.context == 0
            || a.lot == 0
            || a.adunare == 0
        {
            return Err(bad("kronos command: a size is 0"));
        }
        if a.minute < 0.0
            || a.minute_bucati < 0.0
            || a.incalzire_minute < 0.0
            || a.racire_minute < 0.0
        {
            return Err(bad("kronos command: negative minutes"));
        }
        Ok(a)
    }

    /// `k_bucata` of `setari_model`: K on recipe 1, 1 on recipe 0.
    pub fn k_bucata(&self) -> u64 {
        if self.reteta == 1 { self.k } else { 1 }
    }

    /// `minute_bucati` of `setari_model`: on recipe 1 only.
    pub fn patch_minutes(&self) -> f64 {
        if self.reteta == 1 {
            self.minute_bucati
        } else {
            0.0
        }
    }

    /// The window list must be this recipe's: accumulation, batch, context and the patch K.
    pub fn check_windows(&self, w: &Windows) -> GpuResult<()> {
        if w.accumulation as u64 != self.adunare {
            return Err(bad("ferestre.bin: accumulation differs from the recipe"));
        }
        if w.batch as u64 != self.lot {
            return Err(bad("ferestre.bin: batch differs from the recipe"));
        }
        if w.context as u64 != self.context {
            return Err(bad("ferestre.bin: context differs from the recipe"));
        }
        if w.k as u64 != self.k_bucata() {
            return Err(bad("ferestre.bin: K differs from the recipe"));
        }
        Ok(())
    }

    /// The start file's shape must be this recipe's (the vocabulary comes from the tokenizer, not from the command).
    pub fn check_arch(&self, a: &Arch) -> GpuResult<()> {
        if a.layers as u64 != self.straturi
            || a.heads as u64 != self.capete
            || a.n_emb as u64 != self.n_emb
            || a.ctx as u64 != self.context
        {
            return Err(bad("start file: shape differs from the recipe"));
        }
        Ok(())
    }
}

impl RunConfig {
    /// The loop's settings from a Kronos recipe, with Kronos's f64 operations (so the same bits): budget
    /// `minute · 60.0`, warm-up / cool-down `· 60.0`, the patch phase [`RunConfig::patch_seconds`] on recipe 1 only;
    /// no step limit (`pasi_max` is not a `laborator_date` option).
    pub fn from_kronos(a: &KronosArgs) -> RunConfig {
        let budget_s = a.minute * 60.0;
        RunConfig {
            budget_s,
            max_steps: 0,
            lr: ClockLr {
                peak: a.rata,
                warmup_s: a.incalzire_minute * 60.0,
                cooldown_s: a.racire_minute * 60.0,
            },
            patch_s: RunConfig::patch_seconds(a.patch_minutes(), a.k_bucata(), budget_s),
            micro: a.adunare,
            batch: a.lot,
            ctx: a.context,
            signal_every_s: a.secunde_intre_randuri,
        }
    }
}
