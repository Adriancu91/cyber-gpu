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
    budget_with(a, batch, n, shared, false)
}

fn budget_with(a: Arch, batch: usize, n: usize, shared: bool, mv_ram: bool) -> GpuResult<Budget> {
    budget_with_p(a, batch, n, shared, mv_ram, false)
}

fn budget_with_p(
    a: Arch,
    batch: usize,
    n: usize,
    shared: bool,
    mv_ram: bool,
    p_only: bool,
) -> GpuResult<Budget> {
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
    let base = crate::mmu::VA_BASE + 0x100_0000;
    let (plan, acc) = match (mv_ram, p_only) {
        (true, false) => {
            let p = Plan::new_tiles3_mv_ram(a, batch, CTX, &inputs, base)?;
            let acc = Accum::new_ram(&p, n)?;
            (p, acc)
        }
        (true, true) => {
            let p = Plan::new_p_only_tiles3_mv_ram(a, batch, CTX, &inputs, base)?;
            let acc = Accum::new_ram(&p, n)?;
            (p, acc)
        }
        (false, false) => {
            let p = Plan::new_tiles3(a, batch, CTX, &inputs, base)?;
            let acc = Accum::new(&p, n)?;
            (p, acc)
        }
        (false, true) => {
            let p = Plan::new_p_only_tiles3(a, batch, CTX, &inputs, base)?;
            let acc = Accum::new(&p, n)?;
            (p, acc)
        }
    };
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

/// The tighter of two verdicts (C-210 A3, P-A: a patch-phase run is judged on its own phase and on the token phase that
/// follows it): [`Fit::NoFit`] before [`Fit::AtLimit`] before [`Fit::Fits`]; within a kind, the smaller margin (or the
/// larger shortfall).
pub fn worst_fit(a: Fit, b: Fit) -> Fit {
    // Signed margin above the reserve: a shortfall is negative.
    let m = |f: Fit| match f {
        Fit::Fits { margin_mib } | Fit::AtLimit { margin_mib } => margin_mib,
        Fit::NoFit { missing_mib } => -missing_mib,
    };
    if m(b) < m(a) { b } else { a }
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

// ------------------------------------------------------------------ C-210 M-1: the training state in host RAM

/// C-210 M-1 (`docs/C-210_M1_STAREA_IN_RAM.md`): with the state in RAM the same family is accepted up to this many
/// layers (26 = the first shape with ≥ 196 M weights, twice today's 98 M); on the board it stays [`MAX_LAYERS`].
pub const MAX_LAYERS_RAM: usize = 28;

/// MEASURED on the board (session 207, slot x16, `docs/C-157_RAM_OFFLOAD.md` §6): host RAM → board and back, bytes
/// per µs (12.4 and 13.5 GB/s).
pub const LINK_UP_BYTES_PER_US: f64 = 12_400.0;
pub const LINK_DOWN_BYTES_PER_US: f64 = 13_500.0;

/// Where AdamW's state lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    /// m and v on the board (today).
    Board,
    /// Only v in host RAM ([`crate::adam_ram::RamV`]), m on the board.
    V,
    /// m and v in host RAM ([`crate::adam_ram::RamMv`]).
    Mv,
}

impl State {
    /// The word of the OS's report line.
    pub fn word(&self) -> &'static str {
        match self {
            State::Board => "starea pe placa",
            State::V => "v in RAM",
            State::Mv => "m, v in RAM",
        }
    }
}

/// [`check_shape`] for `state`: on the board 1 … [`MAX_LAYERS`], with the state in RAM 1 … [`MAX_LAYERS_RAM`];
/// everything else as `check_shape`.
pub fn check_shape_state(a: &Arch, state: State) -> GpuResult<()> {
    if state == State::Board {
        return check_shape(a);
    }
    check_shape(&Arch { layers: 1, ..*a })?;
    if a.layers == 0 || a.layers > MAX_LAYERS_RAM {
        return Err(bad("model mare: cu starea in RAM 1 ... 28 de straturi"));
    }
    Ok(())
}

/// The memory of a shape with AdamW's state in `state`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BudgetState {
    /// The shape's budget: for V and MV the arena without m, v ([`Plan::new_tiles3_mv_ram`]).
    pub base: Budget,
    pub state: State,
    /// Board bytes of the state besides the arena: V = m + v's staging place; MV = the staging place of m and v;
    /// plus the copy engine's records. 0 on the board (m, v are in the arena).
    pub state_board: u64,
    /// Host RAM bytes of the state (DMA memory of the OS).
    pub ram: u64,
    /// Bytes over the link per optimizer step, up and down.
    pub link_up: u64,
    pub link_down: u64,
}

impl BudgetState {
    /// Everything on the board, bytes.
    pub fn total(&self) -> u64 {
        self.base.total() + self.state_board
    }

    /// MiB left above the reserve with `free_mib` free before the arena (negative = does not fit).
    pub fn margin_mib(&self, free_mib: u64) -> i64 {
        free_mib as i64 - RESERVE_MIB as i64 - self.total().div_ceil(MIB) as i64
    }

    /// The same budget as a [`Budget`] for [`preflight`] (the state's board bytes counted in `zones`).
    pub fn as_budget(&self) -> Budget {
        Budget {
            zones: self.base.zones + self.state_board,
            ..self.base
        }
    }
}

/// [`budget`] with AdamW's state in `state` (CALCUL: the arena, `acc`, the staging places; DEDUS: the zones).
pub fn budget_state(
    a: Arch,
    batch: usize,
    n: usize,
    shared: bool,
    state: State,
) -> GpuResult<BudgetState> {
    check_shape_state(&a, state)?;
    budget_state_p(a, batch, n, shared, state, false)
}

fn budget_state_p(
    a: Arch,
    batch: usize,
    n: usize,
    shared: bool,
    state: State,
    p_only: bool,
) -> GpuResult<BudgetState> {
    if state == State::Board {
        let base = budget_with_p(a, batch, n, shared, false, p_only)?;
        return Ok(BudgetState {
            base,
            state,
            state_board: 0,
            ram: 0,
            link_up: 0,
            link_down: 0,
        });
    }
    let base = budget_with_p(a, batch, n, shared, true, p_only)?;
    let inputs: Vec<u32> = (0..batch * CTX)
        .map(|i| ((i * 7_919) % VOCAB) as u32)
        .collect();
    let plan = Plan::new_tiles3_mv_ram(a, batch, CTX, &inputs, crate::mmu::VA_BASE + 0x100_0000)?;
    let pieces = crate::adam_ram::chunks(&plan)?;
    let max = pieces.iter().map(|c| c.n).max().unwrap_or(0) as u64;
    let stage = (4 * max).div_ceil(256) * 256;
    let sync = 2 * pieces.len() as u64 * crate::launch_cost::RECORD;
    let p4 = 4 * plan.n_params as u64;
    let only_v = state == State::V;
    let (up, down) = crate::adam_ram::link_bytes(plan.n_params, only_v);
    Ok(BudgetState {
        base,
        state,
        state_board: if only_v { p4 + stage } else { 2 * stage } + sync,
        ram: if only_v { p4 } else { 2 * p4 },
        link_up: up,
        link_down: down,
    })
}

/// The step of a budget with the state in RAM, µs (DEDUS): [`step_us`] plus the state's trips over the link at the
/// MEASURED speeds, **without overlap** (the copy engine and the optimizer pieces one after the other, as
/// [`crate::adam_ram::encode_step`] sends them).
pub fn step_us_state(b: &BudgetState) -> f64 {
    step_us(&b.base)
        + b.link_up as f64 / LINK_UP_BYTES_PER_US
        + b.link_down as f64 / LINK_DOWN_BYTES_PER_US
}

/// Of the states (board, V, MV) and the splits 6 × 4 and 3 × 8 with the shared chain zones, the [`Fit::Fits`]
/// budget with the shortest step ([`step_us_state`]), or `None`.
pub fn choose_state(layers: usize, free_mib: u64) -> GpuResult<Option<BudgetState>> {
    let mut best: Option<(f64, BudgetState)> = None;
    for state in [State::Board, State::V, State::Mv] {
        if check_shape_state(&arch(layers), state).is_err() {
            continue;
        }
        for (batch, n) in [(6, 4), (3, 8)] {
            let b = budget_state(arch(layers), batch, n, true, state)?;
            if !matches!(preflight(&b.as_budget(), free_mib), Fit::Fits { .. }) {
                continue;
            }
            let t = step_us_state(&b);
            if best.as_ref().is_none_or(|(bt, _)| t < *bt) {
                best = Some((t, b));
            }
        }
    }
    Ok(best.map(|(_, b)| b))
}

// ------------------------------------------------------------------ C-210 nr. 22: the gate of the M-1 probe and M-2

/// C-210 nr. 22 (`docs/C-210_M2_P_COMUN.md`): one form of a probe — a shape, its split, where AdamW's state lives and
/// whether the attention keeps **one shared P** rebuilt on the way back (M-2, [`Plan::new_p_only_tiles3`]: the same
/// bits, `attn_p_tile` re-launched L − 1 times per micro-batch; no new program).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Form {
    pub layers: usize,
    pub batch: usize,
    pub n: usize,
    pub shared: bool,
    pub state: State,
    pub p_only: bool,
}

impl Form {
    /// The words of the OS's report line, e.g. `26 x 768 la 3 x 8, v in RAM, P comun`.
    pub fn words(&self) -> alloc::string::String {
        alloc::format!(
            "{} x {} la {} x {}, {}{}",
            self.layers,
            E,
            self.batch,
            self.n,
            self.state.word(),
            if self.p_only { ", P comun" } else { "" }
        )
    }
}

/// [`budget_state`] for any [`Form`], **without** the 24-layer refusal of the state on the board: every state is
/// counted up to [`MAX_LAYERS_RAM`], so a form too large for the board comes out of [`gate`] as
/// [`Fit::NoFit`] with the MiB missing (point (3) of the centre's 18:40 note), not as an invalid argument. The
/// width, heads, context and vocabulary are still only today's ([`check_shape`]).
pub fn budget_form(f: &Form) -> GpuResult<BudgetState> {
    let a = arch(f.layers);
    check_shape(&Arch { layers: 1, ..a })?;
    if f.layers == 0 || f.layers > MAX_LAYERS_RAM {
        return Err(bad("model mare: 1 ... 28 de straturi"));
    }
    budget_state_p(a, f.batch, f.n, f.shared, f.state, f.p_only)
}

/// The verdict of a form with `free_mib` MEASURED free before the arena (the same thresholds as [`preflight`]).
pub fn gate(f: &Form, free_mib: u64) -> GpuResult<(BudgetState, Fit)> {
    let b = budget_form(f)?;
    let fit = preflight(&b.as_budget(), free_mib);
    Ok((b, fit))
}

/// Why a form of [`admit`] does not run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Skip {
    /// Not enough board memory ([`Fit::NoFit`], or [`Fit::AtLimit`] outside a probe).
    Board(Fit),
    /// Its state needs this many bytes of host RAM and the OS has less (`ram_free` bytes) for it.
    Ram { need: u64, free: u64 },
}

/// One line of [`admit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Admitted {
    pub form: Form,
    pub budget: BudgetState,
    pub fit: Fit,
    /// `None` = runs; otherwise why not.
    pub skip: Option<Skip>,
}

/// Point (2) of the 18:40 note: each form asks **only its own** memory. Every form is judged alone — the board by
/// [`gate`] and [`may_start`] (`probe` = the OS's probe option), host RAM by its own [`BudgetState::ram`] against
/// `ram_free` (what the OS can give the state now) — so a small form runs even when a large one does not fit. A
/// form the library refuses (another width, more than 28 layers) is an error, as before.
pub fn admit(
    forms: &[Form],
    free_mib: u64,
    ram_free: u64,
    probe: bool,
) -> GpuResult<Vec<Admitted>> {
    let mut out = Vec::with_capacity(forms.len());
    for f in forms {
        let (budget, fit) = gate(f, free_mib)?;
        let skip = if !may_start(fit, probe) {
            Some(Skip::Board(fit))
        } else if budget.ram > ram_free {
            Some(Skip::Ram {
                need: budget.ram,
                free: ram_free,
            })
        } else {
            None
        };
        out.push(Admitted {
            form: *f,
            budget,
            fit,
            skip,
        });
    }
    Ok(out)
}

/// M-2: as [`choose_state`] but also with the shared P ([`Form::p_only`]); of everything that [`Fit::Fits`], the
/// shortest step — [`step_us_state`] plus, for the shared P, [`P_ONLY_STEP_FRACTION`] of the step (DEDUS).
pub fn choose_form(layers: usize, free_mib: u64) -> GpuResult<Option<(Form, BudgetState)>> {
    let mut best: Option<(f64, Form, BudgetState)> = None;
    for p_only in [false, true] {
        for state in [State::Board, State::V, State::Mv] {
            if state == State::Board && !p_only && layers > MAX_LAYERS {
                continue;
            }
            for (batch, n) in [(6, 4), (3, 8)] {
                let f = Form {
                    layers,
                    batch,
                    n,
                    shared: true,
                    state,
                    p_only,
                };
                let (b, fit) = gate(&f, free_mib)?;
                if !matches!(fit, Fit::Fits { .. }) {
                    continue;
                }
                let t = step_us_state(&b)
                    * if p_only {
                        1.0 + P_ONLY_STEP_FRACTION
                    } else {
                        1.0
                    };
                if best.as_ref().is_none_or(|(bt, _, _)| t < *bt) {
                    best = Some((t, f, b));
                }
            }
        }
    }
    Ok(best.map(|(_, f, b)| (f, b)))
}

/// DEDUS (not measured; `docs/C-210_M2_P_COMUN.md` §3): what rebuilding P costs, as a fraction of the step — phases
/// A and B of the forward attention, L − 1 times per micro-batch. The middle of the 2–8 % band.
pub const P_ONLY_STEP_FRACTION: f64 = 0.05;

/// M-2, the board probe (the scout's thresholds, `echipa-25/e25-cercetas/fise/M-recalcul-selectiv.md`, written
/// before any number): M2-a the loss after 200 steps at 12 × 768 bit for bit the reference's; M2-b speed ≥ 90 % of
/// the reference; M2-c 26 × 768 at 3 × 8 with the shared P: 200 steps, ≥ 300 MiB free, the loss going down.
pub const M2_SPEED_MIN: f64 = 0.90;
pub const M2_FREE_MIB: u64 = 300;
pub const M2_STEPS: usize = 200;

/// The verdict of the M-2 probe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct POnlyProbe {
    pub m2a: Answer,
    pub m2b: Answer,
    pub m2c: Answer,
    /// All three DA.
    pub passes: Answer,
}

/// The rule M2-a…M2-c read mechanically: `r` = 12 × 768 reference (6 × 4, P per layer), `p` = the same with the
/// shared P, `big` = 26 × 768 at 3 × 8 with the shared P. A missing line is NEDECIS, never DA. "The loss going
/// down" = every loss finite and the mean of steps 151–200 below the mean of steps 1–50.
pub fn judge_p_only_probe(r: &ProbeRun<'_>, p: &ProbeRun<'_>, big: &ProbeRun<'_>) -> POnlyProbe {
    let m2a = match (r.losses.get(M2_STEPS - 1), p.losses.get(M2_STEPS - 1)) {
        _ if p.losses.iter().any(|x| !x.is_finite()) => Answer::No,
        (Some(x), Some(y)) if x.to_bits() == y.to_bits() => Answer::Yes,
        (Some(_), Some(_)) => Answer::No,
        _ => Answer::Undecided,
    };
    let m2b = match (r.step_ms, p.step_ms) {
        (Some(a), Some(b)) if a > 0.0 && b > 0.0 => {
            if a / b >= M2_SPEED_MIN {
                Answer::Yes
            } else {
                Answer::No
            }
        }
        _ => Answer::Undecided,
    };
    let l = big.losses;
    let m2c = if l.iter().any(|x| !x.is_finite()) || big.free_mib.is_some_and(|f| f < M2_FREE_MIB) {
        Answer::No
    } else if l.len() < M2_STEPS || big.free_mib.is_none() {
        Answer::Undecided
    } else if mean(&l[150..M2_STEPS]) < mean(&l[..50]) {
        Answer::Yes
    } else {
        Answer::No
    };
    POnlyProbe {
        m2a,
        m2b,
        m2c,
        passes: and(&[m2a, m2b, m2c]),
    }
}

// ------------------------------------------------------------------ C-210 M-1: the verdict of the board probe

/// M-1 (`studiu/2026-12-23_programul-x10/PROBE-1.md` in the hub, the centre's thresholds, written before the probe):
/// M-1a the loss after 200 steps at 12 × 768 within 0.002 of the reference — our stricter tolerance, written before
/// the probe (`docs/C-210_M1_STAREA_IN_RAM.md` §5), is [`M1A_TOL`]; M-1b speed ≥ 75 % of the reference; M-1c the form
/// of ≥ 196 M weights makes 200 steps with ≥ 300 MiB free and the loss going down.
pub const M1A_TOL: f32 = 1e-5;
/// The centre's own M-1a threshold: beyond it the probe is a bug and stops.
pub const M1A_TOL_CENTRE: f32 = 0.002;
pub const M1B_SPEED_MIN: f64 = 0.75;
pub const M1C_FREE_MIB: u64 = 300;
pub const M1_STEPS: usize = 200;

/// One form of the M-1 probe, as the OS's report gives it (`None` = the line is missing).
#[derive(Clone, Copy, Debug, Default)]
pub struct StateRamRun {
    /// Steps the board finished (a probe cut by the clock gives fewer than [`M1_STEPS`]).
    pub steps_done: usize,
    /// The loss at step 1 and at the last finished step.
    pub loss_first: Option<f32>,
    pub loss_last: Option<f32>,
    /// A non-finite loss or norm was reported.
    pub nonfinite: bool,
    /// MEASURED free board memory after the arena, MiB.
    pub free_mib: Option<u64>,
    /// MEASURED median board step, ms.
    pub step_ms: Option<f64>,
}

/// The verdict of M-1 for one state form in RAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateRamProbe {
    /// M-1a with [`M1A_TOL`].
    pub m1a: Answer,
    /// M-1a beyond [`M1A_TOL_CENTRE`]: the probe has a bug (Yes = stop).
    pub m1a_bug: Answer,
    /// M-1b on the probe's own step (the reference and the form, same probe).
    pub m1b_probe: Answer,
    /// M-1c on the large form (None given = Undecided).
    pub m1c: Answer,
}

/// The rule M-1a…M-1c read mechanically: `r` = 12 × 768 with the state on the board, `x` = 12 × 768 with the state
/// in RAM (V or MV), `big` = the form of ≥ 196 M weights. A missing line or a run cut short is NEDECIS, never DA.
/// "The loss going down" = every reported value finite and the last loss below the first.
pub fn judge_state_ram_probe(
    r: &StateRamRun,
    x: &StateRamRun,
    big: Option<&StateRamRun>,
) -> StateRamProbe {
    let done = |k: &StateRamRun| k.steps_done >= M1_STEPS;
    let delta = match (r.loss_last, x.loss_last) {
        (Some(a), Some(b)) if done(r) && done(x) && a.is_finite() && b.is_finite() => {
            Some((a - b).abs())
        }
        _ => None,
    };
    let (m1a, m1a_bug) = if x.nonfinite {
        (Answer::No, Answer::Yes)
    } else {
        match delta {
            Some(d) => (
                if d <= M1A_TOL {
                    Answer::Yes
                } else {
                    Answer::No
                },
                if d > M1A_TOL_CENTRE {
                    Answer::Yes
                } else {
                    Answer::No
                },
            ),
            None => (Answer::Undecided, Answer::Undecided),
        }
    };
    let m1b_probe = match (r.step_ms, x.step_ms) {
        (Some(a), Some(b)) if a > 0.0 && b > 0.0 => {
            if a / b >= M1B_SPEED_MIN {
                Answer::Yes
            } else {
                Answer::No
            }
        }
        _ => Answer::Undecided,
    };
    let m1c = match big {
        None => Answer::Undecided,
        Some(b) if b.nonfinite || b.free_mib.is_some_and(|f| f < M1C_FREE_MIB) => Answer::No,
        Some(b) if !done(b) || b.free_mib.is_none() => Answer::Undecided,
        Some(b) => match (b.loss_first, b.loss_last) {
            (Some(f), Some(l)) if l < f => Answer::Yes,
            (Some(_), Some(_)) => Answer::No,
            _ => Answer::Undecided,
        },
    };
    StateRamProbe {
        m1a,
        m1a_bug,
        m1b_probe,
        m1c,
    }
}

/// CALCUL (`docs/C-210_M1_VERDICT.md` §3): the speed ratio on another step when the state's link time is added to it
/// with no overlap, as on the board today: `fast_ms / (fast_ms + (x_ms − r_ms))`, where `r_ms` / `x_ms` are the
/// MEASURED steps of the same probe without / with the state in RAM. `None` if the extra time is negative or a time
/// is not positive.
pub fn speed_ratio_on(fast_ms: f64, r_ms: f64, x_ms: f64) -> Option<f64> {
    let extra = x_ms - r_ms;
    (fast_ms > 0.0 && r_ms > 0.0 && extra >= 0.0).then_some(fast_ms / (fast_ms + extra))
}

// ------------------------------------------------------------------ C-210 G-1: growing a trained model

/// C-210 G-1 (`docs/C-210_G1_MARIREA.md`): where the new layers go.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placement {
    /// After the last layer.
    Top,
    /// One after every equal group of old layers (12 → 16: after layers 2, 5, 8, 11); the old count must divide
    /// exactly by the added count.
    Spread,
}

/// What a new layer's tensors start as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NewLayer {
    /// The weights: a copy of the layer below it with its four outputs (`atentie.out_proj.{weight,bias}`,
    /// `mlp.2.{weight,bias}`) at zero, so the layer adds exactly 0 to the residual stream.
    CopyBelow,
    /// AdamW's m and v: zeros.
    Zeros,
}

/// Indices (inside a layer's 12 tensors) of the four outputs that a new layer starts with at zero.
pub const ZERO_OUTPUTS: [usize; 4] = [4, 5, 10, 11];

/// The grown model's layers, in order: `Ok(old)` = old layer `old`, `Err(below)` = a new layer copied from old
/// layer `below`.
pub fn grow_map(
    from_layers: usize,
    to_layers: usize,
    placement: Placement,
) -> GpuResult<Vec<Result<usize, usize>>> {
    if from_layers == 0 || to_layers <= from_layers {
        return Err(bad("marire: mai multe straturi decat azi"));
    }
    let k = to_layers - from_layers;
    let mut out = Vec::with_capacity(to_layers);
    match placement {
        Placement::Top => {
            out.extend((0..from_layers).map(Ok));
            out.extend((0..k).map(|_| Err(from_layers - 1)));
        }
        Placement::Spread => {
            if !from_layers.is_multiple_of(k) {
                return Err(bad("marire: printre cere impartire exacta"));
            }
            let g = from_layers / k;
            for l in 0..from_layers {
                out.push(Ok(l));
                if (l + 1) % g == 0 {
                    out.push(Err(l));
                }
            }
        }
    }
    Ok(out)
}

/// `params` of `from` (the tensors in `named_parameters()` order: the two tables, 12 per layer, the final
/// LayerNorm) grown to `to_layers` layers of the same width: the old tensors unchanged, bit for bit, the new layers
/// where `placement` says, as `init` says. With [`NewLayer::CopyBelow`] the grown model computes exactly the old
/// model's function (T499); use [`NewLayer::Zeros`] for AdamW's m and v. Any shape of the family (not only E 768).
pub fn grow(
    from: &Arch,
    params: &[Vec<f32>],
    to_layers: usize,
    placement: Placement,
    init: NewLayer,
) -> GpuResult<Vec<Vec<f32>>> {
    from.check_params(params)
        .map_err(|_| bad("marire: tensorii modelului vechi"))?;
    let map = grow_map(from.layers, to_layers, placement)?;
    let per = gpu_compute::train::PER_LAYER;
    let layer = |l: usize| &params[2 + per * l..2 + per * (l + 1)];
    let mut out = Vec::with_capacity(2 + per * to_layers + 2);
    out.extend(params[..2].iter().cloned());
    for m in &map {
        match *m {
            Ok(l) => out.extend(layer(l).iter().cloned()),
            Err(below) => {
                for (k, t) in layer(below).iter().enumerate() {
                    out.push(match init {
                        NewLayer::Zeros => alloc::vec![0.0f32; t.len()],
                        NewLayer::CopyBelow if ZERO_OUTPUTS.contains(&k) => {
                            alloc::vec![0.0f32; t.len()]
                        }
                        NewLayer::CopyBelow => t.clone(),
                    });
                }
            }
        }
    }
    out.extend(params[2 + per * from.layers..].iter().cloned());
    Arch {
        layers: to_layers,
        ..*from
    }
    .check_params(&out)?;
    Ok(out)
}

// ------------------------------------------------------------------ C-210: the growth path on the board

/// C-210, the board probe DP (`docs/C-210_DRUMUL_DE_MARIRE_PE_PLACA.md` §3, written before any board number): DP-1
/// tolerance between the grown model at 3 × 8 and the reference at 6 × 4 (only the order of the 24 losses differs).
pub const DP1_TOL: f64 = 1e-5;
/// DP-2: the free board memory after the arena that the grown run must keep (the centre's M-1c threshold).
pub const DP2_FREE_MIB: u64 = 300;
/// DP-3: the mean of steps 151–200 may exceed the mean of steps 1–50 by at most this much.
pub const DP3_SLACK: f64 = 0.05;
/// DP-4 (informative): the DEDUS steps of 16 × 768 at 3 × 8 and at 6 × 4 with the shared zones (T497), ms, ± 15 %.
pub const DP4_STEP_3X8_MS: f64 = 411.0;
pub const DP4_STEP_6X4_MS: f64 = 356.0;
pub const DP4_BAND: f64 = 0.15;
/// DP-3 needs this many steps.
pub const DP_STEPS: usize = 200;

/// One run of the probe, as the OS's report gives it (`None` = the line is missing).
#[derive(Clone, Copy, Debug)]
pub struct ProbeRun<'a> {
    /// The mean loss of each step, from step 1.
    pub losses: &'a [f32],
    /// MEASURED free board memory after the arena, MiB.
    pub free_mib: Option<u64>,
    /// MEASURED median step, ms.
    pub step_ms: Option<f64>,
}

/// The verdict of the probe DP.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GrowProbe {
    /// DP-1 at (a), 3 × 8: |loss₁(a) − loss₁(r)| ≤ [`DP1_TOL`].
    pub dp1_a: Answer,
    /// DP-1 at (b), 6 × 4: loss₁(b) = loss₁(r), bit for bit.
    pub dp1_b: Answer,
    /// DP-2 at (a): free ≥ [`DP2_FREE_MIB`].
    pub dp2: Answer,
    /// DP-3 at (a): every loss finite, mean(151–200) ≤ mean(1–50) + [`DP3_SLACK`].
    pub dp3: Answer,
    /// DP-4 at (a) and (b): the median step in the band (informative only).
    pub dp4_a: Answer,
    pub dp4_b: Answer,
    /// DP-1, DP-2, DP-3 at (a): the growth path works on the board.
    pub path: Answer,
    /// (b) may carry arm B too: DP-1 = 0, DP-3 and free ≥ [`DP2_FREE_MIB`] at (b).
    pub b_usable: Answer,
}

pub use crate::c197_verdict::Answer;

fn and(xs: &[Answer]) -> Answer {
    if xs.contains(&Answer::No) {
        Answer::No
    } else if xs.iter().all(|x| *x == Answer::Yes) {
        Answer::Yes
    } else {
        Answer::Undecided
    }
}

fn mean(xs: &[f32]) -> f64 {
    xs.iter().map(|&x| x as f64).sum::<f64>() / xs.len() as f64
}

fn dp3_of(run: &ProbeRun<'_>) -> Answer {
    let l = run.losses;
    if l.iter().any(|x| !x.is_finite()) {
        return Answer::No;
    }
    if l.len() < DP_STEPS {
        return Answer::Undecided;
    }
    if mean(&l[150..DP_STEPS]) <= mean(&l[..50]) + DP3_SLACK {
        Answer::Yes
    } else {
        Answer::No
    }
}

fn dp4_of(run: Option<&ProbeRun<'_>>, centre_ms: f64) -> Answer {
    match run.and_then(|r| r.step_ms) {
        None => Answer::Undecided,
        Some(ms) if (ms - centre_ms).abs() <= DP4_BAND * centre_ms => Answer::Yes,
        Some(_) => Answer::No,
    }
}

/// The rule DP-1…DP-4 of the board probe, read mechanically: `r` = the reference (12 × 768, 6 × 4, today's path),
/// `a` = grown 16 × 768 at 3 × 8 with the shared zones, `b` = grown at 6 × 4 with the shared zones (optional).
/// A missing line is NEDECIS, never DA. DP-4 never fails the probe.
pub fn judge_grow_probe(r: &ProbeRun<'_>, a: &ProbeRun<'_>, b: Option<&ProbeRun<'_>>) -> GrowProbe {
    let first = |run: &ProbeRun<'_>| run.losses.first().copied().filter(|x| x.is_finite());
    let dp1_a = match (first(r), first(a)) {
        (Some(x), Some(y)) if ((y as f64) - (x as f64)).abs() <= DP1_TOL => Answer::Yes,
        (Some(_), Some(_)) => Answer::No,
        _ if a.losses.first().is_some_and(|x| !x.is_finite()) => Answer::No,
        _ => Answer::Undecided,
    };
    let dp1_b = match (first(r), b.and_then(first)) {
        (Some(x), Some(y)) if x.to_bits() == y.to_bits() => Answer::Yes,
        (Some(_), Some(_)) => Answer::No,
        _ if b.is_none() => Answer::NotApplicable,
        _ if b.is_some_and(|b| b.losses.first().is_some_and(|x| !x.is_finite())) => Answer::No,
        _ => Answer::Undecided,
    };
    let free = |run: &ProbeRun<'_>| match run.free_mib {
        None => Answer::Undecided,
        Some(f) if f >= DP2_FREE_MIB => Answer::Yes,
        Some(_) => Answer::No,
    };
    let dp2 = free(a);
    let dp3 = dp3_of(a);
    let path = and(&[dp1_a, dp2, dp3]);
    let b_usable = match b {
        None => Answer::NotApplicable,
        Some(b) => and(&[dp1_b, free(b), dp3_of(b), path]),
    };
    GrowProbe {
        dp1_a,
        dp1_b,
        dp2,
        dp3,
        dp4_a: dp4_of(Some(a), DP4_STEP_3X8_MS),
        dp4_b: if b.is_none() {
            Answer::NotApplicable
        } else {
            dp4_of(b, DP4_STEP_6X4_MS)
        },
        path,
        b_usable,
    }
}
