//! C-209 (Adrian, 22 Dec 23:18, through the command centre): the Cyber-GPU part of the **bigger Kronos model**
//! (16–20 layers × E 768 on the 8 GB board), prepared ahead of time, **SIMULARE / CALCUL only and off by default**
//! (`docs/C-209_MODEL_MARE.md`). Nothing on today's path calls this module; the OS links it only under a new option,
//! off by default, once Kronos signals a learning limit and Adrian says yes.
//!
//! What it gives the OS, before it maps anything for a new shape:
//! - [`check_shape`]: only the Kronos family where **the layer count** changes (vocabulary 16 384, context 512,
//!   E 768, 12 heads, 1 … 24 layers) — there the chain's programs and shapes are today's, launched more times. Any
//!   other shape is refused (not checked by Cyber-GPU);
//! - [`budget`]: the board memory of a shape — the arena from [`Plan::bytes`] (CALCUL, the function the OS uses, which
//!   gave the board's 4 689 MiB at batch 6 to < 1 MiB), `acc` from [`Accum::extra_bytes`], the zones after the arena
//!   and the copies of the chain zones from the board's MEASURED numbers at #513 scaled by what each zone is made of
//!   (DEDUS, as T494 `tests/calc_c205_marime.rs`);
//! - [`preflight`]: with the free VRAM the OS MEASURES before the arena: fits / at the limit / does not fit;
//! - [`may_start`]: fits starts; at the limit only as a short probe; does not fit never;
//! - [`choose`]: of 6 × 4 and 3 × 8 with the shared chain zones (C-205, [`Accum::micro_mixed_shared`]), the first
//!   that fits, with the step DEDUS.
//!
//! No board access, no register, no command. The numbers are estimates; the board's own allocation stays the judge.

use alloc::vec::Vec;

use gpu_compute::train::Arch;
use gpu_core::error::{GpuError, GpuResult};

use crate::grad_accum::Accum;
use crate::train_step::Plan;

fn bad(why: &'static str) -> GpuError {
    GpuError::InvalidArgument(why)
}

const KIB: u64 = 1024;
const MIB: u64 = 1024 * 1024;

/// The context of every Kronos shape checked here.
pub const CTX: usize = 512;
/// Kronos's vocabulary.
pub const VOCAB: usize = 16_384;
/// The width checked here (today's programs and shapes).
pub const E: usize = 768;
/// Heads at E 768 (64 per head).
pub const HEADS: usize = 12;
/// The most layers accepted (24 = #651's shape; it fits in no split, T494).
pub const MAX_LAYERS: usize = 24;
/// The windows of one Kronos step (24 × 512 tokens).
pub const WINDOWS: usize = 24;

/// MEASURED (os-620 and every night since): free VRAM before the arena, MiB — the reference when the OS has no
/// number of its own; the OS passes its own measured value to [`preflight`].
pub const VRAM_FREE_MEASURED_MIB: u64 = 7_474;
/// DECIZII 25 Nov 11:55: the reserve the OS keeps above everything, MiB.
pub const RESERVE_MIB: u64 = 256;
/// C-209, chosen before any number of a new shape: below this margin above the reserve a shape is "at the limit"
/// (the zones are DEDUS ±10 %; the OS's free list is more fragmented at the second training of one boot).
pub const AT_LIMIT_MIB: u64 = 512;

/// Zones after the arena, MEASURED at #513 batch 6 (T439), KiB: q8 int8 weight copies (163 MiB, scale with the
/// layers' weights), the head's f16 copy (28 MiB, vocab × E), the fixed `-cst` part (9.6 MiB, L × E), the launch zone.
const Q8_513_KIB: u64 = 163 * KIB;
const HEAD16_513_KIB: u64 = 28 * KIB;
const CST_FIXED_513_KIB: u64 = 9_830;
const LAUNCH_ZONE_KIB: u64 = 3 * KIB;
/// Per sequence: the head's dY (16 MiB, T × vocab, not the layers) and the layer zones (11.26 MiB, L × T × E).
const HEAD_DY_PER_SEQ_KIB: u64 = 16 * KIB;
const LAYER_ZONES_PER_SEQ_513_KIB: u64 = 11_530;
/// MEASURED: one copy of the chain zones at batch 6 = 381 392 KiB, at batch 2 = 266 208 KiB (`C-198_1.4` §2) →
/// 208 616 fixed + 28 796 per sequence, of which the head dY's 16 MiB per sequence does not grow with the layers.
const COPY_FIXED_513_KIB: u64 = 208_616;
const COPY_PER_SEQ_513_KIB: u64 = 28_796;

/// L·E² of #513 × 12 (the layers' weights), and L·E of #513 (what the activation zones scale with).
const LP_513: u128 = 12 * 768 * 768;
const LE_513: u128 = 12 * 768;

fn scale(kib: u64, num: u128, den: u128) -> u64 {
    ((kib as u128 * num) / den) as u64
}

/// The Kronos shape with `layers` layers (E 768, 12 heads, context 512, vocabulary 16 384).
pub fn arch(layers: usize) -> Arch {
    Arch {
        vocab: VOCAB,
        ctx: CTX,
        n_emb: E,
        heads: HEADS,
        layers,
    }
}

/// Accepts only the Kronos family where the layer count changes (1 … [`MAX_LAYERS`]): there every program and
/// shape of the chain is today's. Anything else is refused: not checked by Cyber-GPU.
pub fn check_shape(a: &Arch) -> GpuResult<()> {
    if a.vocab != VOCAB || a.ctx != CTX || a.n_emb != E || a.heads != HEADS {
        return Err(bad(
            "model mare: doar E 768, 12 capete, context 512, vocabular 16 384 sunt verificate de Cyber-GPU",
        ));
    }
    if a.layers == 0 || a.layers > MAX_LAYERS {
        return Err(bad("model mare: 1 ... 24 de straturi"));
    }
    Ok(())
}

/// Board memory of one shape, bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    /// Layers of the shape.
    pub layers: usize,
    /// Sequences per micro-batch and micro-batches per optimizer step.
    pub batch: usize,
    pub n: usize,
    /// The chain zones used one after the other (C-205) instead of n − 1 copies.
    pub shared: bool,
    /// Weights.
    pub n_params: usize,
    /// [`Plan::bytes`] (CALCUL).
    pub arena: u64,
    /// `acc` ([`Accum::extra_bytes`], exact).
    pub acc: u64,
    /// Zones after the arena (DEDUS).
    pub zones: u64,
    /// One copy of the chain zones (DEDUS).
    pub copy: u64,
    /// Copies actually needed: n − 1, or 0 with the shared zones.
    pub copies: u64,
}

impl Budget {
    /// Everything the shape takes, bytes.
    pub fn total(&self) -> u64 {
        self.arena + self.acc + self.zones + self.copies * self.copy
    }

    /// MiB left above the reserve with `free_mib` free before the arena (negative = does not fit).
    pub fn margin_mib(&self, free_mib: u64) -> i64 {
        free_mib as i64 - RESERVE_MIB as i64 - self.total().div_ceil(MIB) as i64
    }
}

/// The memory of `layers` × E 768 at `batch` sequences × `n` micro-batches (n a power of two up to 8, batch · n at
/// most 24 windows); `shared` = the shared chain zones (needs n > 1).
pub fn budget(a: Arch, batch: usize, n: usize, shared: bool) -> GpuResult<Budget> {
    check_shape(&a)?;
    if batch == 0 || !matches!(n, 1 | 2 | 4 | 8) || batch * n > WINDOWS {
        return Err(bad(
            "model mare: lot 1 ... 24, n = 1, 2, 4 sau 8, lot x n <= 24",
        ));
    }
    if shared && n == 1 {
        return Err(bad("model mare: zonele comune cer n > 1"));
    }
    let inputs: Vec<u32> = (0..batch * CTX)
        .map(|i| ((i * 7_919) % VOCAB) as u32)
        .collect();
    let plan = Plan::new_tiles3(a, batch, CTX, &inputs, crate::mmu::VA_BASE + 0x100_0000)?;
    let acc = Accum::new(&plan, n)?;
    let (l, e, b) = (a.layers as u128, a.n_emb as u128, batch as u64);
    let lp = l * e * e;
    let le = l * e;
    let zones_kib = scale(Q8_513_KIB, lp, LP_513)
        + scale(HEAD16_513_KIB, e, 768)
        + scale(CST_FIXED_513_KIB, le, LE_513)
        + LAUNCH_ZONE_KIB
        + b * (HEAD_DY_PER_SEQ_KIB + scale(LAYER_ZONES_PER_SEQ_513_KIB, le, LE_513));
    let copy_kib = scale(
        COPY_FIXED_513_KIB + b * (COPY_PER_SEQ_513_KIB - HEAD_DY_PER_SEQ_KIB),
        le,
        LE_513,
    ) + b * HEAD_DY_PER_SEQ_KIB;
    Ok(Budget {
        layers: a.layers,
        batch,
        n,
        shared,
        n_params: plan.n_params,
        arena: plan.bytes(),
        acc: acc.extra_bytes(),
        zones: zones_kib * KIB,
        copy: copy_kib * KIB,
        copies: if shared { 0 } else { n as u64 - 1 },
    })
}

/// What [`preflight`] says about a shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fit {
    /// At least [`AT_LIMIT_MIB`] above the reserve.
    Fits { margin_mib: i64 },
    /// 0 … [`AT_LIMIT_MIB`] above the reserve: only a short probe says.
    AtLimit { margin_mib: i64 },
    /// Short of the reserve by `missing_mib`.
    NoFit { missing_mib: i64 },
}

impl Fit {
    /// The word of the OS's report line.
    pub fn word(&self) -> &'static str {
        match self {
            Fit::Fits { .. } => "INCAPE",
            Fit::AtLimit { .. } => "LA LIMITA",
            Fit::NoFit { .. } => "NU INCAPE",
        }
    }
}

/// The verdict of `b` with `free_mib` MEASURED free before the arena.
pub fn preflight(b: &Budget, free_mib: u64) -> Fit {
    let m = b.margin_mib(free_mib);
    if m < 0 {
        Fit::NoFit { missing_mib: -m }
    } else if (m as u64) < AT_LIMIT_MIB {
        Fit::AtLimit { margin_mib: m }
    } else {
        Fit::Fits { margin_mib: m }
    }
}

/// Fits starts; at the limit only as a short probe (`probe` = the OS's probe option); does not fit never.
pub fn may_start(f: Fit, probe: bool) -> bool {
    match f {
        Fit::Fits { .. } => true,
        Fit::AtLimit { .. } => probe,
        Fit::NoFit { .. } => false,
    }
}

/// MEASURED, night 7 (`cand-766a`, 20 Dec): median step at #513, batch 6 × 4, µs; the parts that grow with the
/// weights only (optimizer, q8 copies, f16 copy, os-620 profile); one chain at batch b = 11.17 + 9.88 · b ms (T444).
const STEP_513_US: f64 = 273_295.0;
const STEP_FIXED_513_US: f64 = 5_525.0 + 1_624.0 + 173.0;
const CHAIN_FIXED_US: f64 = 11_170.0;
const CHAIN_PER_SEQ_US: f64 = 9_880.0;
/// DEDUS: the copy `acc = g` on the board, VRAM → VRAM (not measured; the board's band is 608 GB/s), bytes per µs.
const COPY_BYTES_PER_US: f64 = 400_000.0;

fn params(a: &Arch) -> f64 {
    let e = a.n_emb as f64;
    a.layers as f64 * (12.0 * e * e + 13.0 * e) + (a.vocab as f64 + a.ctx as f64) * e + 2.0 * e
}

fn flops_per_token(a: &Arch) -> f64 {
    let e = a.n_emb as f64;
    6.0 * (a.layers as f64 * 12.0 * e * e + a.vocab as f64 * e)
        + 12.0 * a.layers as f64 * a.ctx as f64 * e
}

/// The step of a budget, µs (DEDUS, ±15 %): night 7's step scaled by the arithmetic, the chains by the batch, plus
/// the copy `acc = g` with the shared zones.
pub fn step_us(b: &Budget) -> f64 {
    let a = arch(b.layers);
    let m = arch(12);
    let fixed = STEP_FIXED_513_US * params(&a) / params(&m);
    let whole =
        fixed + (STEP_513_US - STEP_FIXED_513_US) * flops_per_token(&a) / flops_per_token(&m);
    let bf = b.batch as f64;
    let chain =
        (CHAIN_FIXED_US + CHAIN_PER_SEQ_US * bf) / (CHAIN_FIXED_US + CHAIN_PER_SEQ_US * 6.0);
    let rest = (whole - fixed) * chain * b.n as f64 / 4.0;
    let copy = if b.shared {
        2.0 * b.acc as f64 / COPY_BYTES_PER_US
    } else {
        0.0
    };
    fixed + rest + copy
}

/// Of 6 × 4 and 3 × 8 with the shared chain zones, the first shape that [`Fit::Fits`] (6 × 4 is faster), or `None`.
pub fn choose(layers: usize, free_mib: u64) -> GpuResult<Option<Budget>> {
    for (batch, n) in [(6, 4), (3, 8)] {
        let b = budget(arch(layers), batch, n, true)?;
        if matches!(preflight(&b, free_mib), Fit::Fits { .. }) {
            return Ok(Some(b));
        }
    }
    Ok(None)
}
