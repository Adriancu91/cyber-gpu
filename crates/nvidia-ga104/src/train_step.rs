//! C-160 point 6, second part — **the whole training step as a list of launches the OS can send**: the small golden
//! step (`pas_de_aur_mic`: 2 layers, C 64, 4 heads, vocab 256, batch 2 × 32) on the real board.
//!
//! This is the list T165 ran on the simulated board (`tests/sim_c160_p5_golden.rs`), moved into the library so the OS
//! sends exactly what the simulation checked:
//! - [`Prog`]: the 13 programs of a step (the 10 training programs + `vadd`, which already runs in generation), with
//!   their code, SHA-256, registers, block and shared memory;
//! - [`Plan`]: one arena of board memory — weights, gradients, AdamW's m and v (flat, `named_parameters()` order),
//!   the batch, the `emb_back` segment lists, every activation the backward pass keeps, the scratch — at fixed
//!   offsets from a base address the OS picks; [`Plan::uploads`] = what the CPU writes **once** before step 1;
//! - [`Plan::step`]: the launches of one step, in order (75 at `adamw_513`, 73 at `sgd`), each a [`Launch`] (program,
//!   constant buffer, grid, a tag saying what it computes);
//! - [`pack`]: the control zone of one step (a cbuf + a QMD per launch, 512 bytes each) and the QMD addresses for
//!   `transfer::encode_sequence_fresh` — one submission per step;
//! - [`judge`] → [`Verdict`]: the run (losses, norms, gradient of step 1, weights after step 1 and after the last
//!   step) against PyTorch's numbers (the hub's `pas_de_aur_mic` files), in the hub's tolerances
//!   (`gpu_compute::train::TOL_*`, the same as T151 / T165); `kt pas-aur …` rows, report lines, [`parse_rows`].
//!
//! Tested **only in SIMULARE** (T165 now runs this list; T167, `tests/sim_c160_p6_train_step.rs`); nothing here has
//! run on a board.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use gpu_compute::layer::{EmbSegments, OptScalars};
use gpu_compute::train::{self, AdamW, Arch, Recipe};
use gpu_core::diag::{Event, Journal};
use gpu_core::error::{GpuError, GpuResult};

use crate::occupancy;
use crate::qmd::{ComputeQmd, SharedMemory};
use crate::{
    attn_back as ab, attn_back_tile_2 as abt2, attn_back_tile_3 as abt3,
    attn_back_tile0_2 as abt02, attn_back_tile0_3 as abt03, attn_fwd as af, attn_fwd_tile2 as aft2,
    attn_fwd_tile3 as aft3, attn_p as ap, attn_p_tile as apt, colsum as cs, colsum_part as csp,
    emb_back as eb, emb_back_k as ebk, emb_fwd as ef, emb_fwd_k as efk, gelu_tr as gt, gnorm as gn,
    kronos_layer, ln_back as lb, ln_back_res as lbr, ln_fwd as lf, mm_train as mm,
    mm_train_gelu as mg, mm_train_tile as mtt, mm_train_tile_gelu as mttg,
    mm_train_variants as mtv, opt_step as os, xent as xe, xent_k as xek,
};

fn bad(why: &'static str) -> GpuError {
    GpuError::InvalidArgument(why)
}

/// The learning rate of the `sgd` recipe (`reteta.json`).
pub const SGD_LR: f32 = 0.01;
/// The clipping threshold of the `adamw_513` recipe.
pub const MAX_NORM: f32 = 1.0;
/// Elements per block of the norm's first launch (`gnorm` partial sums).
pub const GNORM_CHUNK: u32 = 4_096;
/// Bytes of one launch in the control zone: the cbuf (0x100) then the QMD (0x100).
pub const SLOT: u64 = 0x200;
/// Order 20:11 step 4 ([`Plan::with_recompute`]): launches of one re-run layer — ln1, qkv, attention, out, residual 1,
/// ln2, fc, GELU (`proj` and residual 2 write `x_out`, which is kept).
pub const RECOMPUTE_PER_LAYER: usize = 8;
/// SHA-256 of `vadd.sm86.sass` (Mesa NAK 25.0.7; the generation's residual addition, unchanged).
pub const VADD_SHA256: &str = "8757ddc1348f2ae034342c24a364639db3bdb85402e70b16a84410cb4e0487f5";

// ------------------------------------------------------------------ the programs

/// One program of the training step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prog {
    MmTrain,
    Xent,
    LnFwd,
    LnBack,
    Colsum,
    GeluTr,
    AttnFwd,
    AttnBack,
    EmbFwd,
    EmbBack,
    Gnorm,
    OptStep,
    Vadd,
    /// C-160 point 7 (`docs/C-160_P7_ATTN_P_IN_PAS.md`): `attn_p`, P without P·V — only in [`PROGRAMS_P_ONLY`], for
    /// the re-launches of [`Plan::new_p_only`]. Not in [`PROGRAMS`] (what the OS loads for the other plans is unchanged).
    AttnP,
    /// C-160 point 7 (`docs/C-160_P7_PLACI_IN_PAS.md`): the forward attention on tiles (`attn_fwd_tile2`), only in
    /// the plans of [`Plan::new_tiles`] / [`Plan::new_p_only_tiles`].
    AttnFwdTile2,
    /// The rows of dS (mode 0) on tiles (`attn_back_tile0_2`), tiled plans only.
    AttnBackTile0_2,
    /// The columns dQ, dK, dV (mode 1) on tiles (`attn_back_tile_2`), tiled plans only.
    AttnBackTile2,
    /// P without P·V on tiles (`attn_p_tile`), the re-launches of [`Plan::new_p_only_tiles`] only.
    AttnPTile,
    /// C-157 point 2 after os-375 (`docs/C-157_P2_ATTN3_IN_PAS.md`): the forward attention on tiles, third generation
    /// (`attn_fwd_tile3`, branch-free loads, the same bits as `attn_fwd_tile2`), only in the plans of
    /// [`Plan::new_tiles3`] / [`Plan::new_p_only_tiles3`]. In [`PROGRAMS_ALL_3`], not in [`PROGRAMS_ALL`].
    AttnFwdTile3,
    /// The rows of dS (mode 0), third generation (`attn_back_tile0_3`), `_3` plans only.
    AttnBackTile0_3,
    /// The columns dQ, dK, dV (mode 1), third generation (`attn_back_tile_3`), `_3` plans only.
    AttnBackTile3,
    /// Order 20:11 step 3 (`docs/C-160_P7_LIPIRE_INAPOI.md`): `ln_back` with the residual addition fused in
    /// (`ln_back_res`), only in plans with [`Plan::with_fused_back`]. In [`PROGRAMS_ALL_FUSED`], not in
    /// [`PROGRAMS_ALL`] / [`PROGRAMS_ALL_3`].
    LnBackRes,
    /// Order 20:11 step 3, second part (`docs/C-160_P7_LIPIRE_GELU.md`): `mm_train` with GELU's backward fused into
    /// the store (`mm_train_gelu`), only in plans with [`Plan::with_fused_gelu`]. In [`PROGRAMS_ALL_FUSED2`] only.
    MmTrainGelu,
    /// C-157 p.2x (`docs/C-157_P2x_MM_TRAIN_TILE.md`): `mm_train` on 64×64 tiles (`mm_train_tile`, the same cbuf and
    /// the same bits), only in plans with [`Plan::with_mm_tile`]. In [`PROGRAMS_ALL_TILE`] only.
    MmTrainTile,
    /// C-157 p.2y (`docs/C-157_P2y_COLSUM_IMPARTIT.md`): pass 1 of the column sum split over rows (`colsum_part`), only
    /// in plans with [`Plan::with_colsum_split`]. In [`PROGRAMS_ALL_SPLIT`] only.
    ColsumPart,
    /// C-165 (`docs/C-165_CURSA_MM.md`): the race variants of `mm_train_tile` (`mm_train_variants::VARIANTS[1..]`, the
    /// same cbuf and the same bits), only in plans with [`Plan::with_mm_choice`]. In [`PROGRAMS_ALL_CHOICE`] only.
    MmTv128x64,
    MmTv64x128,
    MmTv128x128,
    MmTv64x64K8,
    /// C-165 follow-up (`docs/C-165_MM_TILE_GELU.md`): `mm_train_gelu` on `mm_train_tile`'s 64×64 tiles
    /// (`mm_train_tile_gelu`, the same cbuf and the same bits as `mm_train_gelu`), only in plans with
    /// [`Plan::with_mm_tile_gelu`] and [`Plan::with_fused_gelu`]. In [`PROGRAMS_ALL_TILE_GELU`] only.
    MmTrainTileGelu,
    /// C-183 G2 step (b) (`docs/C-183_G2_FAZA_PE_BUCATI.md`): the patch phase's input (`emb_fwd_k`, the mean of K
    /// embeddings + the position), only in plans of [`Plan::new_patches`]. In [`PROGRAMS_PATCH_EXTRA`] only.
    EmbFwdK,
    /// The patch phase's loss with K targets per row (`xent_k`), [`Plan::new_patches`] only.
    XentK,
    /// The patch phase's token-embedding gradient (`emb_back_k` = `emb_back` with the scale 1/K), [`Plan::new_patches`]
    /// only.
    EmbBackK,
}

/// C-183 G2 step (b): the three programs a patch plan ([`Plan::new_patches`]) uses **in addition** to its token plan's
/// list ([`Plan::programs`] + the extras of its options); their [`Prog::index`] comes after the 30 of
/// [`PROGRAMS_ALL_TILE_GELU`] (every older index unchanged).
pub const PROGRAMS_PATCH_EXTRA: [Prog; 3] = [Prog::EmbFwdK, Prog::XentK, Prog::EmbBackK];

/// Every program a step uses (the OS loads all 13 once; `Gnorm` only runs at `adamw_513`).
pub const PROGRAMS: [Prog; 13] = [
    Prog::MmTrain,
    Prog::Xent,
    Prog::LnFwd,
    Prog::LnBack,
    Prog::Colsum,
    Prog::GeluTr,
    Prog::AttnFwd,
    Prog::AttnBack,
    Prog::EmbFwd,
    Prog::EmbBack,
    Prog::Gnorm,
    Prog::OptStep,
    Prog::Vadd,
];

/// Every program any plan may launch: [`PROGRAMS_P_ONLY`] then the four tiled ones, so every older program keeps its
/// [`Prog::index`] (`check_programs` checks all of them).
pub const PROGRAMS_ALL: [Prog; 18] = [
    Prog::MmTrain,
    Prog::Xent,
    Prog::LnFwd,
    Prog::LnBack,
    Prog::Colsum,
    Prog::GeluTr,
    Prog::AttnFwd,
    Prog::AttnBack,
    Prog::EmbFwd,
    Prog::EmbBack,
    Prog::Gnorm,
    Prog::OptStep,
    Prog::Vadd,
    Prog::AttnP,
    Prog::AttnFwdTile2,
    Prog::AttnBackTile0_2,
    Prog::AttnBackTile2,
    Prog::AttnPTile,
];

/// [`PROGRAMS_ALL`] + the three `_3` programs at the end (so all 18 keep their [`Prog::index`]): every program any plan
/// may launch. `PROGRAMS_ALL` itself stays at 18 — the OS's simulated board refuses a program it has no CPU model for
/// (`docs/C-157_P2_ATTN3_IN_PAS.md`). `check_programs` checks all 21.
pub const PROGRAMS_ALL_3: [Prog; 21] = [
    Prog::MmTrain,
    Prog::Xent,
    Prog::LnFwd,
    Prog::LnBack,
    Prog::Colsum,
    Prog::GeluTr,
    Prog::AttnFwd,
    Prog::AttnBack,
    Prog::EmbFwd,
    Prog::EmbBack,
    Prog::Gnorm,
    Prog::OptStep,
    Prog::Vadd,
    Prog::AttnP,
    Prog::AttnFwdTile2,
    Prog::AttnBackTile0_2,
    Prog::AttnBackTile2,
    Prog::AttnPTile,
    Prog::AttnFwdTile3,
    Prog::AttnBackTile0_3,
    Prog::AttnBackTile3,
];

/// [`PROGRAMS_ALL_3`] + [`Prog::LnBackRes`] at the end (all 21 keep their [`Prog::index`]): every program any plan
/// may launch, [`Plan::with_fused_back`] included. `PROGRAMS_ALL` and `PROGRAMS_ALL_3` stay as they were.
/// `check_programs` checks all 22.
pub const PROGRAMS_ALL_FUSED: [Prog; 22] = [
    Prog::MmTrain,
    Prog::Xent,
    Prog::LnFwd,
    Prog::LnBack,
    Prog::Colsum,
    Prog::GeluTr,
    Prog::AttnFwd,
    Prog::AttnBack,
    Prog::EmbFwd,
    Prog::EmbBack,
    Prog::Gnorm,
    Prog::OptStep,
    Prog::Vadd,
    Prog::AttnP,
    Prog::AttnFwdTile2,
    Prog::AttnBackTile0_2,
    Prog::AttnBackTile2,
    Prog::AttnPTile,
    Prog::AttnFwdTile3,
    Prog::AttnBackTile0_3,
    Prog::AttnBackTile3,
    Prog::LnBackRes,
];

/// What a [`Plan::with_fused_back`] plan launches on top of [`Plan::programs`] (load both).
pub const PROGRAMS_FUSED_EXTRA: [Prog; 1] = [Prog::LnBackRes];

/// [`PROGRAMS_ALL_FUSED`] + [`Prog::MmTrainGelu`] at the end (all 22 keep their [`Prog::index`]): every program any
/// plan may launch, [`Plan::with_fused_gelu`] included. `check_programs` checks all 23.
pub const PROGRAMS_ALL_FUSED2: [Prog; 23] = [
    Prog::MmTrain,
    Prog::Xent,
    Prog::LnFwd,
    Prog::LnBack,
    Prog::Colsum,
    Prog::GeluTr,
    Prog::AttnFwd,
    Prog::AttnBack,
    Prog::EmbFwd,
    Prog::EmbBack,
    Prog::Gnorm,
    Prog::OptStep,
    Prog::Vadd,
    Prog::AttnP,
    Prog::AttnFwdTile2,
    Prog::AttnBackTile0_2,
    Prog::AttnBackTile2,
    Prog::AttnPTile,
    Prog::AttnFwdTile3,
    Prog::AttnBackTile0_3,
    Prog::AttnBackTile3,
    Prog::LnBackRes,
    Prog::MmTrainGelu,
];

/// [`PROGRAMS_ALL_FUSED2`] + [`Prog::MmTrainTile`] at the end (all 23 keep their [`Prog::index`]): every program any
/// plan may launch, [`Plan::with_mm_tile`] included. `check_programs` checks all 24. The older lists stay as they were.
pub const PROGRAMS_ALL_TILE: [Prog; 24] = [
    Prog::MmTrain,
    Prog::Xent,
    Prog::LnFwd,
    Prog::LnBack,
    Prog::Colsum,
    Prog::GeluTr,
    Prog::AttnFwd,
    Prog::AttnBack,
    Prog::EmbFwd,
    Prog::EmbBack,
    Prog::Gnorm,
    Prog::OptStep,
    Prog::Vadd,
    Prog::AttnP,
    Prog::AttnFwdTile2,
    Prog::AttnBackTile0_2,
    Prog::AttnBackTile2,
    Prog::AttnPTile,
    Prog::AttnFwdTile3,
    Prog::AttnBackTile0_3,
    Prog::AttnBackTile3,
    Prog::LnBackRes,
    Prog::MmTrainGelu,
    Prog::MmTrainTile,
];

/// [`PROGRAMS_ALL_TILE`] + [`Prog::ColsumPart`] at the end (all 24 keep their [`Prog::index`]): every program any plan
/// may launch, [`Plan::with_colsum_split`] included. `check_programs` checks all 25. The older lists stay as they were.
pub const PROGRAMS_ALL_SPLIT: [Prog; 25] = {
    let mut all = [Prog::ColsumPart; 25];
    let mut i = 0;
    while i < 24 {
        all[i] = PROGRAMS_ALL_TILE[i];
        i += 1;
    }
    all
};

/// [`PROGRAMS_ALL_SPLIT`] + the four race variants of C-165 at the end (all 25 keep their [`Prog::index`]): every
/// program any plan may launch, [`Plan::with_mm_choice`] included. `check_programs` checks all 29. The older lists
/// stay as they were.
pub const PROGRAMS_ALL_CHOICE: [Prog; 29] = {
    let mut all = [Prog::MmTv64x64K8; 29];
    let mut i = 0;
    while i < 25 {
        all[i] = PROGRAMS_ALL_SPLIT[i];
        i += 1;
    }
    all[25] = Prog::MmTv128x64;
    all[26] = Prog::MmTv64x128;
    all[27] = Prog::MmTv128x128;
    all[28] = Prog::MmTv64x64K8;
    all
};

/// [`PROGRAMS_ALL_CHOICE`] + [`Prog::MmTrainTileGelu`] at the end (all 29 keep their [`Prog::index`]): every program
/// any plan may launch, [`Plan::with_mm_tile_gelu`] included. `check_programs` checks all 30. The older lists stay as
/// they were.
pub const PROGRAMS_ALL_TILE_GELU: [Prog; 30] = {
    let mut all = [Prog::MmTrainTileGelu; 30];
    let mut i = 0;
    while i < 29 {
        all[i] = PROGRAMS_ALL_CHOICE[i];
        i += 1;
    }
    all
};

/// What a [`Plan::with_mm_tile_gelu`] plan with [`Plan::with_fused_gelu`] launches on top of the other lists (its
/// "proj-dX+gelu" products, in place of `mm_train_gelu`).
pub const PROGRAMS_MM_TILE_GELU_EXTRA: [Prog; 1] = [Prog::MmTrainTileGelu];

/// What a [`Plan::with_colsum_split`] plan launches on top of [`Plan::programs`], [`Plan::fused_programs`] and
/// [`Plan::mm_tile_programs`].
pub const PROGRAMS_COLSUM_SPLIT_EXTRA: [Prog; 1] = [Prog::ColsumPart];

/// What a [`Plan::with_mm_tile`] plan launches on top of [`Plan::programs`] and [`Plan::fused_programs`].
pub const PROGRAMS_MM_TILE_EXTRA: [Prog; 1] = [Prog::MmTrainTile];

/// What a [`Plan::with_fused_gelu`] plan launches on top of [`Plan::programs`] (without [`Plan::with_fused_back`]).
pub const PROGRAMS_FUSED_GELU_EXTRA: [Prog; 1] = [Prog::MmTrainGelu];

/// What a plan with both [`Plan::with_fused_back`] and [`Plan::with_fused_gelu`] launches on top of
/// [`Plan::programs`].
pub const PROGRAMS_FUSED_BOTH_EXTRA: [Prog; 2] = [Prog::LnBackRes, Prog::MmTrainGelu];

/// What a [`Plan::new_tiles3`] step launches: the 11 programs without attention + the three `_3` attention programs.
pub const PROGRAMS_TILES3: [Prog; 14] = [
    Prog::MmTrain,
    Prog::Xent,
    Prog::LnFwd,
    Prog::LnBack,
    Prog::Colsum,
    Prog::GeluTr,
    Prog::EmbFwd,
    Prog::EmbBack,
    Prog::Gnorm,
    Prog::OptStep,
    Prog::Vadd,
    Prog::AttnFwdTile3,
    Prog::AttnBackTile0_3,
    Prog::AttnBackTile3,
];

/// [`PROGRAMS_TILES3`] + [`Prog::AttnPTile`] (P rebuilt as for `_2`: the same P bits, T186 / T190): what a
/// [`Plan::new_p_only_tiles3`] step launches.
pub const PROGRAMS_TILES3_P_ONLY: [Prog; 15] = [
    Prog::MmTrain,
    Prog::Xent,
    Prog::LnFwd,
    Prog::LnBack,
    Prog::Colsum,
    Prog::GeluTr,
    Prog::EmbFwd,
    Prog::EmbBack,
    Prog::Gnorm,
    Prog::OptStep,
    Prog::Vadd,
    Prog::AttnFwdTile3,
    Prog::AttnBackTile0_3,
    Prog::AttnBackTile3,
    Prog::AttnPTile,
];

/// What a [`Plan::new_tiles`] step launches: the 11 programs without attention + the three tiled attention programs.
pub const PROGRAMS_TILES: [Prog; 14] = [
    Prog::MmTrain,
    Prog::Xent,
    Prog::LnFwd,
    Prog::LnBack,
    Prog::Colsum,
    Prog::GeluTr,
    Prog::EmbFwd,
    Prog::EmbBack,
    Prog::Gnorm,
    Prog::OptStep,
    Prog::Vadd,
    Prog::AttnFwdTile2,
    Prog::AttnBackTile0_2,
    Prog::AttnBackTile2,
];

/// [`PROGRAMS_TILES`] + [`Prog::AttnPTile`]: what a [`Plan::new_p_only_tiles`] step launches.
pub const PROGRAMS_TILES_P_ONLY: [Prog; 15] = [
    Prog::MmTrain,
    Prog::Xent,
    Prog::LnFwd,
    Prog::LnBack,
    Prog::Colsum,
    Prog::GeluTr,
    Prog::EmbFwd,
    Prog::EmbBack,
    Prog::Gnorm,
    Prog::OptStep,
    Prog::Vadd,
    Prog::AttnFwdTile2,
    Prog::AttnBackTile0_2,
    Prog::AttnBackTile2,
    Prog::AttnPTile,
];

/// [`PROGRAMS`] + [`Prog::AttnP`] at the end (so every old program keeps its [`Prog::index`]): what a
/// [`Plan::new_p_only`] step uses (`Plan::programs`).
pub const PROGRAMS_P_ONLY: [Prog; 14] = [
    Prog::MmTrain,
    Prog::Xent,
    Prog::LnFwd,
    Prog::LnBack,
    Prog::Colsum,
    Prog::GeluTr,
    Prog::AttnFwd,
    Prog::AttnBack,
    Prog::EmbFwd,
    Prog::EmbBack,
    Prog::Gnorm,
    Prog::OptStep,
    Prog::Vadd,
    Prog::AttnP,
];

impl Prog {
    pub fn code(self) -> &'static [u8] {
        match self {
            Prog::MmTrain => mm::MM_TRAIN,
            Prog::Xent => xe::XENT,
            Prog::LnFwd => lf::LN_FWD,
            Prog::LnBack => lb::LN_BACK,
            Prog::Colsum => cs::COLSUM,
            Prog::GeluTr => gt::GELU_TR,
            Prog::AttnFwd => af::ATTN_FWD,
            Prog::AttnBack => ab::ATTN_BACK,
            Prog::EmbFwd => ef::EMB_FWD,
            Prog::EmbBack => eb::EMB_BACK,
            Prog::Gnorm => gn::GNORM,
            Prog::OptStep => os::OPT_STEP,
            Prog::Vadd => kronos_layer::VADD,
            Prog::AttnP => ap::ATTN_P,
            Prog::AttnFwdTile2 => aft2::ATTN_FWD_TILE2,
            Prog::AttnBackTile0_2 => abt02::ATTN_BACK_TILE0_2,
            Prog::AttnBackTile2 => abt2::ATTN_BACK_TILE_2,
            Prog::AttnPTile => apt::ATTN_P_TILE,
            Prog::AttnFwdTile3 => aft3::ATTN_FWD_TILE3,
            Prog::AttnBackTile0_3 => abt03::ATTN_BACK_TILE0_3,
            Prog::AttnBackTile3 => abt3::ATTN_BACK_TILE_3,
            Prog::LnBackRes => lbr::LN_BACK_RES,
            Prog::MmTrainGelu => mg::MM_TRAIN_GELU,
            Prog::MmTrainTile => mtt::MM_TRAIN_TILE,
            Prog::ColsumPart => csp::COLSUM_PART,
            Prog::MmTrainTileGelu => mttg::MM_TRAIN_TILE_GELU,
            Prog::EmbFwdK => efk::EMB_FWD_K,
            Prog::XentK => xek::XENT_K,
            Prog::EmbBackK => ebk::EMB_BACK_K,
            p => p.race_variant().code,
        }
    }

    /// The SHA-256 the OS checks before loading (refuse otherwise).
    pub fn sha256(self) -> &'static str {
        match self {
            Prog::MmTrain => mm::MM_TRAIN_SHA256,
            Prog::Xent => xe::XENT_SHA256,
            Prog::LnFwd => lf::LN_FWD_SHA256,
            Prog::LnBack => lb::LN_BACK_SHA256,
            Prog::Colsum => cs::COLSUM_SHA256,
            Prog::GeluTr => gt::GELU_TR_SHA256,
            Prog::AttnFwd => af::ATTN_FWD_SHA256,
            Prog::AttnBack => ab::ATTN_BACK_SHA256,
            Prog::EmbFwd => ef::EMB_FWD_SHA256,
            Prog::EmbBack => eb::EMB_BACK_SHA256,
            Prog::Gnorm => gn::GNORM_SHA256,
            Prog::OptStep => os::OPT_STEP_SHA256,
            Prog::Vadd => VADD_SHA256,
            Prog::AttnP => ap::ATTN_P_SHA256,
            Prog::AttnFwdTile2 => aft2::ATTN_FWD_TILE2_SHA256,
            Prog::AttnBackTile0_2 => abt02::ATTN_BACK_TILE0_2_SHA256,
            Prog::AttnBackTile2 => abt2::ATTN_BACK_TILE_2_SHA256,
            Prog::AttnPTile => apt::ATTN_P_TILE_SHA256,
            Prog::AttnFwdTile3 => aft3::ATTN_FWD_TILE3_SHA256,
            Prog::AttnBackTile0_3 => abt03::ATTN_BACK_TILE0_3_SHA256,
            Prog::AttnBackTile3 => abt3::ATTN_BACK_TILE_3_SHA256,
            Prog::LnBackRes => lbr::LN_BACK_RES_SHA256,
            Prog::MmTrainGelu => mg::MM_TRAIN_GELU_SHA256,
            Prog::MmTrainTile => mtt::MM_TRAIN_TILE_SHA256,
            Prog::ColsumPart => csp::COLSUM_PART_SHA256,
            Prog::MmTrainTileGelu => mttg::MM_TRAIN_TILE_GELU_SHA256,
            Prog::EmbFwdK => efk::EMB_FWD_K_SHA256,
            Prog::XentK => xek::XENT_K_SHA256,
            Prog::EmbBackK => ebk::EMB_BACK_K_SHA256,
            p => p.race_variant().sha256,
        }
    }

    pub fn registers(self) -> u32 {
        match self {
            Prog::MmTrain => mm::REGISTERS,
            Prog::Xent => xe::REGISTERS,
            Prog::LnFwd => lf::REGISTERS,
            Prog::LnBack => lb::REGISTERS,
            Prog::Colsum => cs::REGISTERS,
            Prog::GeluTr => gt::REGISTERS,
            Prog::AttnFwd => af::REGISTERS,
            Prog::AttnBack => ab::REGISTERS,
            Prog::EmbFwd => ef::REGISTERS,
            Prog::EmbBack => eb::REGISTERS,
            Prog::Gnorm => gn::REGISTERS,
            Prog::OptStep => os::REGISTERS,
            Prog::Vadd => kronos_layer::Prog::Vadd.registers(),
            Prog::AttnP => ap::REGISTERS,
            Prog::AttnFwdTile2 => aft2::REGISTERS,
            Prog::AttnBackTile0_2 => abt02::REGISTERS,
            Prog::AttnBackTile2 => abt2::REGISTERS,
            Prog::AttnPTile => apt::REGISTERS,
            Prog::AttnFwdTile3 => aft3::REGISTERS,
            Prog::AttnBackTile0_3 => abt03::REGISTERS,
            Prog::AttnBackTile3 => abt3::REGISTERS,
            Prog::LnBackRes => lbr::REGISTERS,
            Prog::MmTrainGelu => mg::REGISTERS,
            Prog::MmTrainTile => mtt::REGISTERS,
            Prog::ColsumPart => csp::REGISTERS,
            Prog::MmTrainTileGelu => mttg::REGISTERS,
            Prog::EmbFwdK => efk::REGISTERS,
            Prog::XentK => xek::REGISTERS,
            Prog::EmbBackK => ebk::REGISTERS,
            p => p.race_variant().registers,
        }
    }

    pub fn block(self) -> [u32; 3] {
        match self {
            Prog::MmTrain => mm::BLOCK,
            Prog::Xent => xe::BLOCK,
            Prog::LnFwd => lf::BLOCK,
            Prog::LnBack => lb::BLOCK,
            Prog::Colsum => cs::BLOCK,
            Prog::GeluTr => gt::BLOCK,
            Prog::AttnFwd => af::BLOCK,
            Prog::AttnBack => ab::BLOCK,
            Prog::EmbFwd => ef::BLOCK,
            Prog::EmbBack => eb::BLOCK,
            Prog::Gnorm => gn::BLOCK,
            Prog::OptStep => os::BLOCK,
            Prog::Vadd => [kronos_layer::Prog::Vadd.block(), 1, 1],
            Prog::AttnP => ap::BLOCK,
            Prog::AttnFwdTile2 => aft2::BLOCK,
            Prog::AttnBackTile0_2 => abt02::BLOCK,
            Prog::AttnBackTile2 => abt2::BLOCK,
            Prog::AttnPTile => apt::BLOCK,
            Prog::AttnFwdTile3 => aft3::BLOCK,
            Prog::AttnBackTile0_3 => abt03::BLOCK,
            Prog::AttnBackTile3 => abt3::BLOCK,
            Prog::LnBackRes => lbr::BLOCK,
            Prog::MmTrainGelu => mg::BLOCK,
            Prog::MmTrainTile => mtt::BLOCK,
            Prog::ColsumPart => csp::BLOCK,
            Prog::MmTrainTileGelu => mttg::BLOCK,
            Prog::EmbFwdK => efk::BLOCK,
            Prog::XentK => xek::BLOCK,
            Prog::EmbBackK => ebk::BLOCK,
            p => p.race_variant().block(),
        }
    }

    pub fn shared(self) -> Option<SharedMemory> {
        match self {
            Prog::MmTrain => Some(mm::SHARED),
            Prog::Xent => Some(xe::SHARED),
            Prog::LnFwd => Some(lf::SHARED),
            Prog::LnBack => Some(lb::SHARED),
            Prog::Gnorm => Some(gn::SHARED),
            Prog::AttnFwdTile2 => Some(aft2::SHARED),
            Prog::AttnBackTile0_2 => Some(abt02::SHARED),
            Prog::AttnBackTile2 => Some(abt2::SHARED),
            Prog::AttnPTile => Some(apt::SHARED),
            Prog::AttnFwdTile3 => Some(aft3::SHARED),
            Prog::AttnBackTile0_3 => Some(abt03::SHARED),
            Prog::AttnBackTile3 => Some(abt3::SHARED),
            Prog::LnBackRes => Some(lbr::SHARED),
            Prog::MmTrainGelu => Some(mg::SHARED),
            Prog::MmTrainTile => Some(mtt::SHARED),
            Prog::MmTrainTileGelu => Some(mttg::SHARED),
            Prog::XentK => Some(xek::SHARED),
            Prog::MmTv128x64 | Prog::MmTv64x128 | Prog::MmTv128x128 | Prog::MmTv64x64K8 => {
                Some(self.race_variant().shared())
            }
            _ => None,
        }
    }

    /// C-165: the program as the occupancy arithmetic sees it (threads = the block's product, shared memory = 0 for a
    /// program without it).
    pub fn kernel(self) -> occupancy::Kernel {
        let b = self.block();
        occupancy::Kernel {
            name: self.name(),
            threads: b[0] * b[1] * b[2],
            registers: self.registers(),
            shared_bytes: self.shared().map_or(0, |s| s.bytes),
        }
    }

    /// Short name for the report (the `.comp` file's name).
    pub fn name(self) -> &'static str {
        match self {
            Prog::MmTrain => "mm_train",
            Prog::Xent => "xent",
            Prog::LnFwd => "ln_fwd",
            Prog::LnBack => "ln_back",
            Prog::Colsum => "colsum",
            Prog::GeluTr => "gelu_tr",
            Prog::AttnFwd => "attn_fwd",
            Prog::AttnBack => "attn_back",
            Prog::EmbFwd => "emb_fwd",
            Prog::EmbBack => "emb_back",
            Prog::Gnorm => "gnorm",
            Prog::OptStep => "opt_step",
            Prog::Vadd => "vadd",
            Prog::AttnP => "attn_p",
            Prog::AttnFwdTile2 => "attn_fwd_tile2",
            Prog::AttnBackTile0_2 => "attn_back_tile0_2",
            Prog::AttnBackTile2 => "attn_back_tile_2",
            Prog::AttnPTile => "attn_p_tile",
            Prog::AttnFwdTile3 => "attn_fwd_tile3",
            Prog::AttnBackTile0_3 => "attn_back_tile0_3",
            Prog::AttnBackTile3 => "attn_back_tile_3",
            Prog::LnBackRes => "ln_back_res",
            Prog::MmTrainGelu => "mm_train_gelu",
            Prog::MmTrainTile => "mm_train_tile",
            Prog::ColsumPart => "colsum_part",
            Prog::MmTrainTileGelu => "mm_train_tile_gelu",
            Prog::EmbFwdK => "emb_fwd_k",
            Prog::XentK => "xent_k",
            Prog::EmbBackK => "emb_back_k",
            p => p.race_variant().name,
        }
    }

    /// C-165: the index of this program in [`mm_train_variants::VARIANTS`](crate::mm_train_variants::VARIANTS)
    /// (`mm_train_tile` = 0, the four race variants 1–4); `None` for every other program.
    pub fn race_index(self) -> Option<usize> {
        match self {
            Prog::MmTrainTile => Some(0),
            Prog::MmTv128x64 => Some(1),
            Prog::MmTv64x128 => Some(2),
            Prog::MmTv128x128 => Some(3),
            Prog::MmTv64x64K8 => Some(4),
            _ => None,
        }
    }

    /// C-165: the program of [`mm_train_variants::VARIANTS`](crate::mm_train_variants::VARIANTS)`[i]` (0 =
    /// `mm_train_tile`); `None` past the list.
    pub fn of_race_index(i: usize) -> Option<Prog> {
        match i {
            0 => Some(Prog::MmTrainTile),
            1 => Some(Prog::MmTv128x64),
            2 => Some(Prog::MmTv64x128),
            3 => Some(Prog::MmTv128x128),
            4 => Some(Prog::MmTv64x64K8),
            _ => None,
        }
    }

    /// The race variant behind one of the four `MmTv*` programs (called only for them; the witness for any other).
    fn race_variant(self) -> &'static mtv::Variant {
        &mtv::VARIANTS[self.race_index().unwrap_or(0)]
    }

    /// Index in [`PROGRAMS_ALL_TILE_GELU`] (= the index in [`PROGRAMS_ALL_CHOICE`] = the index in [`PROGRAMS_ALL_SPLIT`] = the index in [`PROGRAMS_ALL_TILE`], the index in [`PROGRAMS_ALL_FUSED2`], the index in [`PROGRAMS_ALL_FUSED`], [`PROGRAMS_ALL_3`], [`PROGRAMS_ALL`], [`PROGRAMS`] /
    /// [`PROGRAMS_P_ONLY`] for their programs).
    /// The three patch programs ([`PROGRAMS_PATCH_EXTRA`]) come after them: 30, 31, 32.
    pub fn index(self) -> usize {
        if let Some(i) = PROGRAMS_ALL_TILE_GELU.iter().position(|&p| p == self) {
            return i;
        }
        PROGRAMS_ALL_TILE_GELU.len()
            + PROGRAMS_PATCH_EXTRA
                .iter()
                .position(|&p| p == self)
                .unwrap_or(0)
    }
}

/// Checks every program's bytes against its SHA-256 (what the OS does before loading; refuse on a mismatch).
pub fn check_programs() -> GpuResult<()> {
    for p in PROGRAMS_ALL_TILE_GELU.iter().chain(&PROGRAMS_PATCH_EXTRA) {
        if hex(&crate::sha256::digest(p.code())) != p.sha256() {
            return Err(bad("pas-aur: SHA-256 al unui program nu se potriveste"));
        }
    }
    Ok(())
}

fn hex(d: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in d {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

// ------------------------------------------------------------------ one launch

/// One launch of the step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Launch {
    pub prog: Prog,
    /// Constant buffer 0, 0x100 bytes (the program's arguments at 0x28…, zero after them).
    pub cbuf: [u8; 0x100],
    pub grid: [u32; 3],
    /// What this launch computes (`inainte:…`, `inapoi:…`, `opt:…`) — for the report and the tests.
    pub tag: &'static str,
    /// The layer, if the launch belongs to one.
    pub layer: Option<u16>,
}

impl Launch {
    /// One launch of `prog` with the constant buffer `cb` (≤ 0x100 bytes; `None` = arguments the program refused) —
    /// the same checks as the step's own launches (C-157, `adam_ram`).
    pub fn new(
        prog: Prog,
        cb: Option<&[u8]>,
        grid: [u32; 3],
        tag: &'static str,
        layer: Option<usize>,
    ) -> GpuResult<Self> {
        launch(prog, cb, grid, tag, layer)
    }

    /// The QMD bytes with the program at `prog_va` and this launch's cbuf at `cbuf_va` (both 256-byte aligned).
    pub fn qmd(&self, prog_va: u64, cbuf_va: u64) -> GpuResult<[u8; nvidia_rm570::QMD_SIZE]> {
        let q = ComputeQmd {
            program_va: prog_va,
            registers: self.prog.registers(),
            cbuf0_va: cbuf_va,
            cbuf0_size: 0x100,
            grid: self.grid,
            block: self.prog.block(),
            release: None,
        };
        match self.prog.shared() {
            Some(s) => q.to_bytes_with_shared(&s),
            None => q.to_bytes(),
        }
    }

    /// C-165 (`docs/C-165_TREAPTA_PAS.md`): [`Launch::qmd`] with the SM's shared-memory step set to `step_bytes`
    /// (`MIN = TARGET`, `MAX` 64 KiB). A program without shared memory gets `SHARED_MEMORY_SIZE = 0` and
    /// `BARRIER_COUNT = 0` as with [`Launch::qmd`]; only its three step fields change (0 today).
    pub fn qmd_with_sm_step(
        &self,
        prog_va: u64,
        cbuf_va: u64,
        step_bytes: u32,
    ) -> GpuResult<[u8; nvidia_rm570::QMD_SIZE]> {
        let q = ComputeQmd {
            program_va: prog_va,
            registers: self.prog.registers(),
            cbuf0_va: cbuf_va,
            cbuf0_size: 0x100,
            grid: self.grid,
            block: self.prog.block(),
            release: None,
        };
        let s = self.prog.shared().unwrap_or(SharedMemory {
            bytes: 0,
            max_bytes: crate::qmd::MAX_SHARED_BYTES,
            barriers: 0,
        });
        q.to_bytes_with_sm_config(&s, step_bytes)
    }
}

fn launch(
    prog: Prog,
    cb: Option<&[u8]>,
    grid: [u32; 3],
    tag: &'static str,
    layer: Option<usize>,
) -> GpuResult<Launch> {
    let cb = cb.ok_or(bad("pas-aur: argumentele unei lansari refuzate"))?;
    if cb.len() > 0x100 || grid.contains(&0) {
        return Err(bad("pas-aur: lansare invalida"));
    }
    let mut cbuf = [0u8; 0x100];
    cbuf[..cb.len()].copy_from_slice(cb);
    Ok(Launch {
        prog,
        cbuf,
        grid,
        tag,
        layer: layer.map(|l| l as u16),
    })
}

/// The control zone of one step: launch `k`'s cbuf at `zone_va + k·SLOT`, its QMD at `+ 0x100`. Returns the zone's
/// bytes (write them before the submission) and the QMD addresses, in order, for `transfer::encode_sequence_fresh`.
/// `prog_va(p)` = where the OS loaded program `p`.
pub fn pack(
    launches: &[Launch],
    prog_va: impl Fn(Prog) -> u64,
    zone_va: u64,
) -> GpuResult<(Vec<u8>, Vec<u64>)> {
    pack_inner(launches, prog_va, zone_va, None)
}

/// C-165 (`docs/C-165_TREAPTA_PAS.md`): [`pack`] with **one** shared-memory step of the SM for every launch of the
/// list (`MIN = TARGET = step_bytes`, `MAX` 64 KiB; see [`Launch::qmd_with_sm_step`]); the cbufs, the addresses and
/// every other QMD field are those of [`pack`]. The step is refused (before anything is sent) if it is not 8/16/32/64
/// KiB or is below the shared memory of one program of the list. Pick it with [`step_best_sm_step`]. That the board
/// keeps more blocks per SM with it is DEDUS: the occupancy probe decides whether the OS binds it.
pub fn pack_with_sm_step(
    launches: &[Launch],
    prog_va: impl Fn(Prog) -> u64,
    zone_va: u64,
    step_bytes: u32,
) -> GpuResult<(Vec<u8>, Vec<u64>)> {
    pack_inner(launches, prog_va, zone_va, Some(step_bytes))
}

/// C-165: the programs of `launches` (each once, in the order of their first launch) as the occupancy arithmetic
/// sees them.
pub fn step_kernels(launches: &[Launch]) -> Vec<occupancy::Kernel> {
    let mut seen: Vec<Prog> = Vec::new();
    for l in launches {
        if !seen.contains(&l.prog) {
            seen.push(l.prog);
        }
    }
    seen.into_iter().map(Prog::kernel).collect()
}

/// C-165: [`occupancy::best_step`] over every program of `launches` — the smallest step at which each of them reaches
/// its limit without shared memory (DEDUS: the limits are the public table for capability 8.6).
pub fn step_best_sm_step(launches: &[Launch], r: occupancy::Reserve) -> u32 {
    occupancy::best_step(&occupancy::SM86, &step_kernels(launches), r)
}

fn pack_inner(
    launches: &[Launch],
    prog_va: impl Fn(Prog) -> u64,
    zone_va: u64,
    sm_step: Option<u32>,
) -> GpuResult<(Vec<u8>, Vec<u64>)> {
    if !zone_va.is_multiple_of(256) || launches.is_empty() {
        return Err(bad("pas-aur: zona de control"));
    }
    let mut bytes = alloc::vec![0u8; launches.len() * SLOT as usize];
    let mut qmds = Vec::with_capacity(launches.len());
    for (k, l) in launches.iter().enumerate() {
        let at = k * SLOT as usize;
        let cb_va = zone_va + at as u64;
        let pv = prog_va(l.prog);
        if !pv.is_multiple_of(256) {
            return Err(bad("pas-aur: programul nealiniat"));
        }
        let q = match sm_step {
            None => l.qmd(pv, cb_va)?,
            Some(step) => l.qmd_with_sm_step(pv, cb_va, step)?,
        };
        bytes[at..at + 0x100].copy_from_slice(&l.cbuf);
        bytes[at + 0x100..at + 0x100 + q.len()].copy_from_slice(&q);
        qmds.push(cb_va + 0x100);
    }
    Ok((bytes, qmds))
}

/// The grid of a forward-attention-shaped launch (`attn_fwd::Args`): [⌈T/64⌉, H, B] for the tiled programs, the
/// program's own grid otherwise.
fn attn_fwd_grid(prog: Prog, a: &af::Args) -> [u32; 3] {
    match prog {
        Prog::AttnFwdTile2 => aft2::grid(a),
        Prog::AttnPTile => apt::grid(a),
        Prog::AttnFwdTile3 => aft3::grid(a),
        _ => a.grid(),
    }
}

// ------------------------------------------------------------------ the arena

/// What one LayerNorm keeps for the backward pass: its input, μ and rstd.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LnSaved {
    pub x: u64,
    pub mean: u64,
    pub rstd: u64,
}

/// What one layer keeps for the backward pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerBufs {
    pub ln1: LnSaved,
    pub h1: u64,
    pub qkv: u64,
    pub p: u64,
    pub att: u64,
    pub ln2: LnSaved,
    pub h2: u64,
    pub u: u64,
    pub act: u64,
}

/// One `emb_back` segment list on the board: (off, dst, rows, count).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SegVas {
    pub off: u64,
    pub dst: u64,
    pub rows: u64,
    pub count: usize,
}

/// Order 20:11 step 5 (`docs/C-160_P10_LOT_IN_PARALEL.md`): where one batch lives on the board — what the CPU writes
/// before a step ([`Plan::batch_uploads`]) and reads after it ([`Plan::step_reads`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchVas {
    pub tok: u64,
    pub tgt: u64,
    pub seg_tok: SegVas,
    pub loss_rows: u64,
    /// The 64-byte `res` block (norm, clipping factor, 1/S, c/S).
    pub res: u64,
}

/// C-210 R-3, the "sure" part (`docs/C-210_R3_ZONE_MOARTE.md`, [`Plan::with_dead_zones_out`]): the two arena zones
/// that the night's chain never writes or reads, taken out of the arena. `dlogits` (`rows · v` f32) is still an
/// argument of the error launch (the head rewrites recognise it by this address, and `xent_o16` / `xent_r` /
/// `xent_r3` / `xent_ko16` keep it in their constants without ever loading it); `dwide` (`rows · 4E` f32) is not
/// named at all once GELU's backward is fused ([`Plan::with_fused_gelu`]). Both point into the guard window
/// `[guard, guard + dlogits_bytes + dwide_bytes)`, which the OS leaves **without a page behind it**, so a launch that
/// writes there by mistake faults instead of overwriting a live zone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeadZones {
    /// Start of the guard window (= the plan's `dlogits`).
    pub guard: u64,
    /// Arena bytes `dlogits` took (its 256-byte rounding and gap included).
    pub dlogits_bytes: u64,
    /// Arena bytes `dwide` took (the same way); `dwide` = `guard + dlogits_bytes`.
    pub dwide_bytes: u64,
}

impl DeadZones {
    /// The guard window `(start, bytes)`: nothing may be mapped there.
    pub fn window(&self) -> (u64, u64) {
        (self.guard, self.dlogits_bytes + self.dwide_bytes)
    }

    /// Arena bytes saved (= the window's length).
    pub fn saved(&self) -> u64 {
        self.dlogits_bytes + self.dwide_bytes
    }
}

/// The board memory of the step: every address absolute (`base` + offset), 256-byte aligned.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub arch: Arch,
    pub batch: usize,
    pub len: usize,
    pub base: u64,
    /// Offset (in elements) of every tensor in the flat buffers (`named_parameters()` order).
    pub off: Vec<usize>,
    pub n_params: usize,
    pub w: u64,
    pub g: u64,
    pub m: u64,
    pub v: u64,
    pub tok: u64,
    pub tgt: u64,
    pub seg_tok: SegVas,
    pub seg_pos: SegVas,
    pub layers: Vec<LayerBufs>,
    /// The residual stream: x0, then (x_mid, x_out) per layer.
    pub xs: Vec<u64>,
    pub lnf: LnSaved,
    pub hf: u64,
    pub logits: u64,
    pub dlogits: u64,
    /// The per-row losses (`batch·len` f32), read back after every step.
    pub loss_rows: u64,
    pub dx: [u64; 2],
    pub dtmp: u64,
    pub dwide: u64,
    pub dwide2: u64,
    pub dqkv: u64,
    pub ds: u64,
    /// C-173 F step F-d ([`Plan::with_flash`]): D = Σ dO∘O of the attention backward, B·H·T f32 shared by the layers;
    /// 0 in a plan without `with_flash`.
    pub dsum: u64,
    pub part: u64,
    /// `res[0]` = the gradient norm, `res[1]` = the clipping factor (`sgd`: 1, written once by the CPU).
    pub res: u64,
    /// The segment lists themselves (written by [`Plan::uploads`]).
    segs: [EmbSegments; 2],
    /// The program of the backward pass's P re-launches: `attn_fwd` ([`Plan::new_p_recalc`]) or `attn_p`
    /// ([`Plan::new_p_only`]); never launched by [`Plan::new`].
    p_prog: Prog,
    /// True for [`Plan::new_tiles`] / [`Plan::new_p_only_tiles`]: the attention launches use the tiled programs.
    tiles: bool,
    /// True for the `_3` plans ([`Plan::new_tiles3`], …): the tiled attention launches use the third generation
    /// (`attn_*_3`); the P re-launches stay on `attn_p_tile`. Implies `tiles`.
    tiles3: bool,
    /// True for the `_mv_ram` plans (C-157): AdamW's m and v live in host RAM ([`crate::adam_ram`]); [`Plan::m`] and
    /// [`Plan::v`] are 0 and the arena has no room for them.
    mv_ram: bool,
    /// Order 20:11 step 3 ([`Plan::with_fused_back`]): the backward LayerNorms add the residual path themselves
    /// (`ln_back_res`), no backward `vadd`.
    fused_back: bool,
    /// Order 20:11 step 3, second part ([`Plan::with_fused_gelu`]): "inapoi:proj-dX" writes GELU's backward itself
    /// (`mm_train_gelu`), no backward `gelu_tr`.
    fused_gelu: bool,
    /// C-168 p.5 P5c ([`Plan::with_fused_gelu_fwd`]): in the mixed step "fc" writes GELU's forward itself
    /// ([`MixedLaunch::TcGeluFwd`]), no forward `gelu_tr`.
    fused_gelu_fwd: bool,
    /// C-168 p.5 P5d ([`Plan::with_fused_res_fwd`]): in the mixed step "out" and "proj" add the forward residual
    /// themselves ([`MixedLaunch::TcRes`]), no forward `vadd`.
    fused_res_fwd: bool,
    /// C-157 p.2x ([`Plan::with_mm_tile`]): every `mm_train` launch goes on `mm_train_tile` (same cbuf, same bits).
    mm_tile: bool,
    /// C-165 ([`Plan::with_mm_choice`]): the race's pick per `mm_train` shape (the others stay on `mm_train_tile`).
    mm_choice: Option<mtv::MmChoice>,
    /// C-165 follow-up ([`Plan::with_mm_tile_gelu`]): the `mm_train_gelu` launches go on `mm_train_tile_gelu`.
    mm_tile_gelu: bool,
    /// C-157 p.2y ([`Plan::with_colsum_split`]): every `colsum` launch is split over rows (`colsum_part` + `colsum`),
    /// with the partial sums in [`Plan::colsum_scratch`] after `end`.
    colsum_split: bool,
    /// C-160 P8 ([`Plan::resident`]): room (in distinct tokens) of the token segment lists; 0 = the plan is not
    /// resident (its lists are exactly its batch's).
    tok_cap: usize,
    /// Order 20:11 step 4 ([`Plan::with_recompute`]): one set of layer buffers shared by all layers; the backward pass
    /// re-runs the forward pass of every layer but the last before going back through it.
    recompute: bool,
    /// Order 20:11 step 5 ([`Plan::with_batch_slots`]): the two batch slots (slot 0 = the resident plan's own
    /// addresses); `None` = one slot.
    slots: Option<[BatchVas; 2]>,
    /// C-183 G2 step (b) ([`Plan::new_patches`]): K, the tokens per patch; 0 = a token plan (every plan before).
    patch_k: usize,
    /// C-173 F step F-d ([`Plan::with_flash`]): `layers[l].p` holds the row log-sum-exp (B·H·T f32), not P.
    flash: bool,
    /// C-210 R-3 ([`Plan::with_dead_zones_out`]): `dlogits` and `dwide` out of the arena; `None` = in it, as before.
    dead: Option<DeadZones>,
    /// C-210 R-8 ([`Plan::with_folded_p`]): arena bytes the folded P zones gave back; `None` = P whole, as before.
    folded: Option<u64>,
    /// C-216 (E) b R-4 ([`Plan::with_act_recompute`]): arena bytes the shared `act` zone gave back; `None` = one `act`
    /// zone per layer, as before.
    act_shared: Option<u64>,
    /// C-216 (E) b R-4 step 3 ([`Plan::with_ln_recompute`]): arena bytes the shared `h1` / `h2` zones gave back;
    /// `None` = one `h1` and one `h2` zone per layer, as before.
    ln_shared: Option<u64>,
    /// End of the arena (exclusive).
    pub end: u64,
}

/// C-160 P8 ([`Plan::traffic`]): bytes over the PCIe link (worst batch of the shape for the token lists).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Traffic {
    /// Resident arena, once before step 1: [`Plan::uploads`].
    pub once_up: u64,
    /// Resident arena, before every later step: [`Plan::batch_uploads`].
    pub step_up: u64,
    /// Resident arena, after every step: [`Plan::step_reads`].
    pub step_down: u64,
    /// Resident arena, once at the end (or at a save): weights, m and v (weights only for `_mv_ram`).
    pub final_down: u64,
    /// The path of os-380, every step: at least everything in [`Plan::uploads`] again (os-380 then also wrote m and
    /// v over the zeros: 8 bytes per parameter more).
    pub today_step_up: u64,
    /// The path of os-380, every step: weights, m and v read back, plus the losses and the norm.
    pub today_step_down: u64,
}

struct Bump(u64);

impl Bump {
    /// `n` f32 / u32, 256-byte aligned, 256 bytes of gap after (as on the simulated board, T165).
    fn alloc(&mut self, n: usize) -> u64 {
        let va = self.0;
        self.0 += (4 * n as u64).div_ceil(256) * 256 + 256;
        va
    }
}

impl Plan {
    /// The arena for `arch` with a batch of `batch` texts of `len` tokens (`inputs` = the batch's tokens, for the
    /// `emb_back` segment lists), from `base` (256-byte aligned) on.
    pub fn new(arch: Arch, batch: usize, len: usize, inputs: &[u32], base: u64) -> GpuResult<Self> {
        Self::build(arch, batch, len, inputs, base, false, false)
    }

    /// C-210 M-1 (`docs/C-210_M1_STAREA_IN_RAM.md`): [`Plan::new`] without AdamW's m and v on the board (as
    /// [`Plan::new_tiles_mv_ram`]); the small plan of the SIMULARE tests of the state in RAM.
    pub fn new_mv_ram(
        arch: Arch,
        batch: usize,
        len: usize,
        inputs: &[u32],
        base: u64,
    ) -> GpuResult<Self> {
        Self::build(arch, batch, len, inputs, base, false, true)
    }

    /// C-183 G2 step (b) (`docs/C-183_G2_FAZA_PE_BUCATI.md` §5.5): the arena of one step of the **patch phase**
    /// (Kronos `model_trepte`, K tokens per patch) — [`Plan::new`]'s arena with T = n (the layers, the head, the norm
    /// and the optimizer unchanged), plus the windows `[batch, (n+1)·K]` (inputs **and** targets, uploaded once:
    /// `emb_fwd_k` reads the input patches i < n, `xent_k` the next patch of the same text) and the token lists of
    /// [`EmbSegments::patch_tokens`] (a row once per occurrence). In [`Plan::step`] three launches change program:
    /// `emb_fwd_k` for `emb_fwd`, `xent_k` (scale 1/(batch·n)) for `xent`, `emb_back_k` (scale 1/K) for the token
    /// `emb_back`; the count is the token plan's. The options that rebuild the arena around a token batch
    /// ([`Plan::resident`], [`Plan::with_recompute`], [`Plan::with_batch_slots`]) refuse a patch plan for now.
    /// `K` = 1…4 (`xent_k`'s limit); `n` ≤ the context.
    pub fn new_patches(
        arch: Arch,
        batch: usize,
        n: usize,
        k: usize,
        windows: &[u32],
        base: u64,
    ) -> GpuResult<Self> {
        Self::build_patches(arch, batch, n, k, windows, base, false)
    }

    /// C-183 G2 step (c) (`docs/C-183_G2_FAZA_PE_BUCATI.md` §5.7): the arena of [`Plan::new_patches`] laid out so that
    /// **no address depends on the batch** (the patch counterpart of [`Plan::resident`]): the token part built resident,
    /// the patch token lists with room for the worst batch (`min(batch·n·K, vocab)` segments; the rows are always
    /// `batch·n·K`, one per occurrence). The arena is made once and kept for the whole run: between steps the CPU writes
    /// only [`Plan::batch_uploads_patches`] (for the plan [`Plan::rebatch_patches`] gives) and reads only
    /// [`Plan::step_reads`]. Same launches as [`Plan::new_patches`] on the same windows.
    pub fn new_patches_resident(
        arch: Arch,
        batch: usize,
        n: usize,
        k: usize,
        windows: &[u32],
        base: u64,
    ) -> GpuResult<Self> {
        Self::build_patches(arch, batch, n, k, windows, base, true)
    }

    /// C-183 G2, the `--pas-q8` chain on patches, part 2a (`docs/C-183_G2_FAZA_PE_BUCATI.md` §5.13): the arena of
    /// [`Plan::new_patches`] (every address the same) with the attention of [`Plan::new_tiles3`] — the plan shape the
    /// production chain starts from (then `with_colsum_split`, `with_fused_back`, `with_fused_gelu`,
    /// `with_fused_gelu_fwd`, `with_fused_res_fwd`). Needs d = C / H ≤ 64. Its programs are [`PROGRAMS_TILES3`] plus
    /// [`Plan::patch_programs`].
    pub fn new_patches_tiles3(
        arch: Arch,
        batch: usize,
        n: usize,
        k: usize,
        windows: &[u32],
        base: u64,
    ) -> GpuResult<Self> {
        let mut plan = Self::build_patches(arch, batch, n, k, windows, base, false)?;
        plan.set_tiles(Prog::AttnFwdTile2)?;
        plan.tiles3 = true;
        Ok(plan)
    }

    /// C-183 G2 part 2a: [`Plan::new_patches_resident`] (no address depends on the batch; between steps
    /// [`Plan::rebatch_patches`] + [`Plan::batch_uploads_patches`], which keep the attention and the options) with the
    /// attention of [`Plan::new_tiles3`].
    pub fn new_patches_resident_tiles3(
        arch: Arch,
        batch: usize,
        n: usize,
        k: usize,
        windows: &[u32],
        base: u64,
    ) -> GpuResult<Self> {
        let mut plan = Self::build_patches(arch, batch, n, k, windows, base, true)?;
        plan.set_tiles(Prog::AttnFwdTile2)?;
        plan.tiles3 = true;
        Ok(plan)
    }

    fn build_patches(
        arch: Arch,
        batch: usize,
        n: usize,
        k: usize,
        windows: &[u32],
        base: u64,
        resident: bool,
    ) -> GpuResult<Self> {
        if k == 0
            || k > xek::MAX_K as usize
            || n == 0
            || batch == 0
            || windows.len() != batch * (n + 1) * k
        {
            return Err(bad("pas-bucati: forma ferestrelor"));
        }
        let st = EmbSegments::patch_tokens(windows, batch, k, arch.vocab)
            .ok_or(bad("pas-bucati: simbol in afara vocabularului"))?;
        if !st.check(batch * n, arch.vocab) {
            return Err(bad("pas-bucati: segmentele"));
        }
        // The token arena is laid out for any valid batch of batch·n tokens (its own tok / tgt / token lists stay
        // unused): the first token of every input patch.
        let firsts: Vec<u32> = (0..batch * n)
            .map(|r| windows[((r / n) * (n + 1) + r % n) * k])
            .collect();
        // A resident token part has no address that depends on `firsts`.
        let mut p = Self::build_cap(
            arch, batch, n, &firsts, base, false, false, resident, false, false,
        )?;
        // The patch lists: room for this batch, or (resident) for the worst batch of the shape.
        let cap = if resident {
            (batch * n * k).min(arch.vocab)
        } else {
            st.len()
        };
        let mut b = Bump(p.end);
        p.tok = b.alloc(windows.len());
        p.tgt = p.tok;
        p.seg_tok = SegVas {
            off: b.alloc(cap + 1),
            dst: b.alloc(cap),
            rows: b.alloc(st.rows.len()),
            count: st.len(),
        };
        p.segs[0] = st;
        p.patch_k = k;
        p.tok_cap = if resident { cap } else { 0 };
        p.end = b.0;
        Ok(p)
    }

    /// K of a patch plan ([`Plan::new_patches`]); 0 for a token plan.
    pub fn patch_k(&self) -> usize {
        self.patch_k
    }

    /// The programs a patch plan uses on top of [`Plan::programs`] (and the extras of its options):
    /// [`PROGRAMS_PATCH_EXTRA`]; empty for a token plan.
    pub fn patch_programs(&self) -> &'static [Prog] {
        if self.patch_k > 0 {
            &PROGRAMS_PATCH_EXTRA
        } else {
            &[]
        }
    }

    /// What the CPU writes before step 1 of a patch plan (the counterpart of [`Plan::uploads`]): the weights, the
    /// gradient, m and v zeroed, the windows (inputs and targets at once), the two segment lists, the `res` block.
    /// `windows` must be the plan's own (the same token lists).
    pub fn uploads_patches(
        &self,
        params: &[Vec<f32>],
        windows: &[u32],
    ) -> GpuResult<Vec<(u64, Vec<u8>)>> {
        if self.patch_k == 0 {
            return Err(bad("pas-bucati: planul nu e pe bucati (Plan::new_patches)"));
        }
        self.arch.check_params(params)?;
        if windows.len() != self.batch * (self.len + 1) * self.patch_k
            || EmbSegments::patch_tokens(windows, self.batch, self.patch_k, self.arch.vocab)
                .as_ref()
                != Some(&self.segs[0])
        {
            return Err(bad("pas-bucati: alte ferestre decat cele ale planului"));
        }
        let f =
            |v: &mut dyn Iterator<Item = f32>| v.flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let u = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let zeros = alloc::vec![0u8; 4 * self.n_params];
        let mut out = alloc::vec![
            (self.w, f(&mut params.iter().flatten().copied())),
            (self.g, zeros.clone()),
            (self.m, zeros.clone()),
            (self.v, zeros),
            (self.tok, u(windows)),
        ];
        for (s, vas) in self.segs.iter().zip([self.seg_tok, self.seg_pos]) {
            out.push((vas.off, u(&s.off)));
            out.push((vas.dst, u(&s.dst)));
            out.push((vas.rows, u(&s.rows)));
        }
        out.push((self.res, f(&mut [0.0f32, 1.0].into_iter())));
        Ok(out)
    }

    /// C-183 G2 step (c): the plan of a resident patch arena ([`Plan::new_patches_resident`]) for the next windows
    /// (same shape): **every address the same**, only the patch token lists (and their segment count) new. Refuses a
    /// token plan and a patch plan that is not resident.
    pub fn rebatch_patches(&self, windows: &[u32]) -> GpuResult<Self> {
        let st = self.resident_patch_lists(windows)?;
        let mut p = self.clone();
        p.seg_tok.count = st.len();
        p.segs[0] = st;
        Ok(p)
    }

    /// C-183 G2 step (c): what the CPU writes between the steps of a resident patch arena — the windows (inputs and
    /// targets at once) and the three patch token lists (the position lists do not depend on the batch;
    /// [`Plan::uploads_patches`] wrote them once). `windows` must be this plan's ([`Plan::rebatch_patches`]).
    pub fn batch_uploads_patches(&self, windows: &[u32]) -> GpuResult<Vec<(u64, Vec<u8>)>> {
        let st = self.resident_patch_lists(windows)?;
        if st != self.segs[0] {
            return Err(bad("pas-bucati: alte ferestre decat cele ale planului"));
        }
        let u = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        Ok(alloc::vec![
            (self.tok, u(windows)),
            (self.seg_tok.off, u(&st.off)),
            (self.seg_tok.dst, u(&st.dst)),
            (self.seg_tok.rows, u(&st.rows)),
        ])
    }

    /// The patch token lists of `windows` for this resident patch plan, checked against its room.
    fn resident_patch_lists(&self, windows: &[u32]) -> GpuResult<EmbSegments> {
        if self.patch_k == 0 {
            return Err(bad(
                "pas-bucati: planul nu e pe bucati (Plan::new_patches_resident)",
            ));
        }
        if self.tok_cap == 0 {
            return Err(bad(
                "pas-bucati: lotul nou cere un plan rezident (Plan::new_patches_resident)",
            ));
        }
        if windows.len() != self.batch * (self.len + 1) * self.patch_k {
            return Err(bad("pas-bucati: forma ferestrelor"));
        }
        let st = EmbSegments::patch_tokens(windows, self.batch, self.patch_k, self.arch.vocab)
            .ok_or(bad("pas-bucati: simbol in afara vocabularului"))?;
        if !st.check(self.batch * self.len, self.arch.vocab)
            || st.len() > self.tok_cap
            || st.rows.len() != self.batch * self.len * self.patch_k
        {
            return Err(bad("pas-bucati: segmentele lotului nou"));
        }
        Ok(st)
    }

    /// The refusal of the options a patch plan does not have yet.
    fn token_plan_only(&self, what: &'static str) -> GpuResult<()> {
        if self.patch_k > 0 {
            return Err(bad(what));
        }
        Ok(())
    }

    /// The same arena as [`Plan::new`] but with **one** attention-probability buffer P shared by all layers (C-160
    /// point 7, `docs/C-160_P7_P_RECALCULAT.md`): the backward pass of layer l re-launches `attn_fwd` on the layer's
    /// kept `qkv` to rebuild its P (same program, same inputs, fixed summation order, no atomics → the same bits) when
    /// a later layer overwrote it. Saves (L − 1)·B·H·T² f32; costs [`Plan::p_relaunches`] launches per step.
    pub fn new_p_recalc(
        arch: Arch,
        batch: usize,
        len: usize,
        inputs: &[u32],
        base: u64,
    ) -> GpuResult<Self> {
        Self::build(arch, batch, len, inputs, base, true, false)
    }

    /// The arena of [`Plan::new_p_recalc`] (one shared P), but the backward pass rebuilds a lost P with **`attn_p`**
    /// (P without P·V, ≈ 0,51 of `attn_fwd`, DEDUS) on exactly the forward launch's arguments — the same operations in
    /// the same order, so the same bits (`docs/C-160_P7_ATTN_P_IN_PAS.md`); `att` is not rewritten. Its programs are
    /// [`PROGRAMS_P_ONLY`] (`Plan::programs`).
    pub fn new_p_only(
        arch: Arch,
        batch: usize,
        len: usize,
        inputs: &[u32],
        base: u64,
    ) -> GpuResult<Self> {
        let mut plan = Self::build(arch, batch, len, inputs, base, true, false)?;
        plan.p_prog = Prog::AttnP;
        Ok(plan)
    }

    /// The arena of [`Plan::new`] (P kept per layer), but every attention launch on the **tiled** programs
    /// (`docs/C-160_P7_PLACI_IN_PAS.md`): `attn_fwd_tile2`, then `attn_back_tile0_2` (mode 0) and `attn_back_tile_2`
    /// (mode 1), the same cbufs, the grid [⌈T/64⌉, H, B]. Needs d = C / H ≤ 64. Its programs are [`PROGRAMS_TILES`].
    pub fn new_tiles(
        arch: Arch,
        batch: usize,
        len: usize,
        inputs: &[u32],
        base: u64,
    ) -> GpuResult<Self> {
        let mut plan = Self::build(arch, batch, len, inputs, base, false, false)?;
        plan.set_tiles(Prog::AttnFwdTile2)?;
        Ok(plan)
    }

    /// C-157 (`docs/C-157_ADAM_RAM.md`): [`Plan::new_tiles`] **without** AdamW's m and v on the board (8 bytes per
    /// parameter less): they live in host RAM and come up layer by layer ([`crate::adam_ram::RamMv`]). The AdamW step
    /// of such a plan is [`Plan::step_until_opt`] + [`crate::adam_ram::RamMv::opt_launches`]; [`Plan::step`] refuses it
    /// (the `sgd` recipe, which never touches m and v, still works).
    pub fn new_tiles_mv_ram(
        arch: Arch,
        batch: usize,
        len: usize,
        inputs: &[u32],
        base: u64,
    ) -> GpuResult<Self> {
        let mut plan = Self::build(arch, batch, len, inputs, base, false, true)?;
        plan.set_tiles(Prog::AttnFwdTile2)?;
        Ok(plan)
    }

    /// C-157: [`Plan::new_p_only_tiles`] without m and v on the board (as [`Plan::new_tiles_mv_ram`]).
    pub fn new_p_only_tiles_mv_ram(
        arch: Arch,
        batch: usize,
        len: usize,
        inputs: &[u32],
        base: u64,
    ) -> GpuResult<Self> {
        let mut plan = Self::build(arch, batch, len, inputs, base, true, true)?;
        plan.set_tiles(Prog::AttnPTile)?;
        Ok(plan)
    }

    /// True for the `_mv_ram` plans: m and v are in host RAM, not in the arena.
    pub fn mv_in_ram(&self) -> bool {
        self.mv_ram
    }

    /// The arena of [`Plan::new_p_only`] (one shared P) with the tiled attention of [`Plan::new_tiles`]; a lost P is
    /// rebuilt with **`attn_p_tile`** (phases A and B of `attn_fwd_tile2`, the same P bits, T186). Its programs are
    /// [`PROGRAMS_TILES_P_ONLY`].
    pub fn new_p_only_tiles(
        arch: Arch,
        batch: usize,
        len: usize,
        inputs: &[u32],
        base: u64,
    ) -> GpuResult<Self> {
        let mut plan = Self::build(arch, batch, len, inputs, base, true, false)?;
        plan.set_tiles(Prog::AttnPTile)?;
        Ok(plan)
    }

    /// C-157 point 2 after os-375 (`docs/C-157_P2_ATTN3_IN_PAS.md`): the arena of [`Plan::new_tiles`], every attention
    /// launch on the **third** tiled generation — `attn_fwd_tile3`, `attn_back_tile0_3` (mode 0), `attn_back_tile_3`
    /// (mode 1): the same cbufs and grids, the same bits as `_2` on the board (os-375). Its programs are
    /// [`PROGRAMS_TILES3`].
    pub fn new_tiles3(
        arch: Arch,
        batch: usize,
        len: usize,
        inputs: &[u32],
        base: u64,
    ) -> GpuResult<Self> {
        let mut plan = Self::new_tiles(arch, batch, len, inputs, base)?;
        plan.tiles3 = true;
        Ok(plan)
    }

    /// The arena of [`Plan::new_p_only_tiles`] (one shared P, rebuilt with `attn_p_tile`) with the attention of
    /// [`Plan::new_tiles3`]. Its programs are [`PROGRAMS_TILES3_P_ONLY`].
    pub fn new_p_only_tiles3(
        arch: Arch,
        batch: usize,
        len: usize,
        inputs: &[u32],
        base: u64,
    ) -> GpuResult<Self> {
        let mut plan = Self::new_p_only_tiles(arch, batch, len, inputs, base)?;
        plan.tiles3 = true;
        Ok(plan)
    }

    /// [`Plan::new_tiles3`] without AdamW's m and v on the board (as [`Plan::new_tiles_mv_ram`]).
    pub fn new_tiles3_mv_ram(
        arch: Arch,
        batch: usize,
        len: usize,
        inputs: &[u32],
        base: u64,
    ) -> GpuResult<Self> {
        let mut plan = Self::new_tiles_mv_ram(arch, batch, len, inputs, base)?;
        plan.tiles3 = true;
        Ok(plan)
    }

    /// [`Plan::new_p_only_tiles3`] without AdamW's m and v on the board (as [`Plan::new_p_only_tiles_mv_ram`]).
    pub fn new_p_only_tiles3_mv_ram(
        arch: Arch,
        batch: usize,
        len: usize,
        inputs: &[u32],
        base: u64,
    ) -> GpuResult<Self> {
        let mut plan = Self::new_p_only_tiles_mv_ram(arch, batch, len, inputs, base)?;
        plan.tiles3 = true;
        Ok(plan)
    }

    /// True for the `_3` plans ([`Plan::new_tiles3`], [`Plan::new_p_only_tiles3`] and their `_mv_ram` forms).
    pub fn tiles3(&self) -> bool {
        self.tiles3
    }

    fn set_tiles(&mut self, p_prog: Prog) -> GpuResult<()> {
        let (cc, h) = (self.arch.n_emb, self.arch.heads);
        if cc / h > aft2::MAX_D as usize {
            return Err(bad("pas-aur: atentia pe placi cere d <= 64"));
        }
        self.tiles = true;
        self.p_prog = p_prog;
        Ok(())
    }

    /// True for the tiled plans ([`Plan::new_tiles`], [`Plan::new_p_only_tiles`]).
    pub fn tiles(&self) -> bool {
        self.tiles
    }

    /// The programs this plan's steps launch (load these): [`PROGRAMS_P_ONLY`] for [`Plan::new_p_only`],
    /// [`PROGRAMS_TILES`] / [`PROGRAMS_TILES_P_ONLY`] for the tiled plans, [`PROGRAMS`] otherwise.
    pub fn programs(&self) -> &'static [Prog] {
        match (self.tiles, self.p_prog) {
            (true, Prog::AttnPTile) if self.tiles3 => &PROGRAMS_TILES3_P_ONLY,
            (true, _) if self.tiles3 => &PROGRAMS_TILES3,
            (true, Prog::AttnPTile) => &PROGRAMS_TILES_P_ONLY,
            (true, _) => &PROGRAMS_TILES,
            (false, Prog::AttnP) => &PROGRAMS_P_ONLY,
            _ => &PROGRAMS,
        }
    }

    /// The program of the P re-launches (`attn_fwd` or `attn_p`).
    pub fn p_program(&self) -> Prog {
        self.p_prog
    }

    /// True when the P buffer of layer `l` is overwritten by a later layer's forward pass (then the backward pass
    /// rebuilds it first). Depends only on the addresses: always false for [`Plan::new`].
    pub fn p_rebuilt(&self, l: usize) -> bool {
        self.layers
            .get(l)
            .is_some_and(|wl| self.layers[l + 1..].iter().any(|x| x.p == wl.p))
    }

    /// How many `attn_fwd` re-launches one step has (0 for [`Plan::new`], L − 1 for [`Plan::new_p_recalc`]).
    pub fn p_relaunches(&self) -> usize {
        (0..self.layers.len())
            .filter(|&l| self.p_relaunch_at(l))
            .count()
    }

    /// True when the backward pass of layer `l` re-launches the P program alone: P lost and the layer not re-run whole.
    fn p_relaunch_at(&self, l: usize) -> bool {
        self.p_rebuilt(l) && !self.recomputed(l)
    }

    /// Order 20:11 step 4 (`docs/C-160_P9_RECALCULARE.md`): the same plan (programs, tiles, fusions, m/v placement,
    /// resident or not, base) with **one** set of layer buffers shared by all layers — LayerNorm μ and 1/σ, `h1`,
    /// `qkv`, P, `att`, `x_mid`, `h2`, `u`, `act`; each layer keeps only its output on the residual stream. The
    /// backward pass of every layer but the last first re-runs that layer's forward pass up to GELU (8 launches,
    /// tagged `recalcul:*`: the same programs on the same inputs, fixed summation orders, no atomics → the same
    /// bits), then goes back through it as before. Costs [`Plan::recompute_launches`] launches per step; a P
    /// re-launch is no longer needed. No new GPU program. A plan that already recomputes comes back unchanged.
    pub fn with_recompute(self) -> GpuResult<Self> {
        self.token_plan_only("pas-bucati: recalcularea nu e inca pe bucati")?;
        if self.folded.is_some() {
            return Err(bad("R-8: recalcularea are un P comun; planul e impaturit"));
        }
        if self.recompute {
            return Ok(self);
        }
        if self.act_shared.is_some() {
            return Err(bad(
                "R-4: act e deja comun (with_act_recompute); recalcularea ar pierde locul comun",
            ));
        }
        if self.ln_shared.is_some() {
            return Err(bad(
                "R-4: h1 / h2 sunt deja comune (with_ln_recompute); recalcularea ar pierde locul comun",
            ));
        }
        let shared_p = self.layers.len() > 1 && self.layers[1].p == self.layers[0].p;
        let inputs = self.batch_tokens()?;
        let mut p = Self::build_cap(
            self.arch,
            self.batch,
            self.len,
            &inputs,
            self.base,
            shared_p,
            self.mv_ram,
            self.tok_cap > 0,
            true,
            self.flash,
        )?;
        p.p_prog = self.p_prog;
        p.tiles = self.tiles;
        p.tiles3 = self.tiles3;
        p.fused_back = self.fused_back;
        p.fused_gelu = self.fused_gelu;
        p.fused_gelu_fwd = self.fused_gelu_fwd;
        p.fused_res_fwd = self.fused_res_fwd;
        p.mm_tile = self.mm_tile;
        p.mm_choice = self.mm_choice;
        p.mm_tile_gelu = self.mm_tile_gelu;
        p.colsum_split = self.colsum_split;
        // Order 20:11 step 5: keep the two batch slots (slot 0's view).
        if self.slots.is_some() {
            p = p.with_batch_slots()?;
        }
        Ok(p)
    }

    /// C-173 F step F-d, part 2a (`docs/C-173_ATENTIA_PROPRIE_PLAN.md` §18, predictions A-1…A-5 pushed before this
    /// code, `0864d76`): the same plan (programs, tiles, fusions, m/v placement, resident or not, recompute, the two
    /// batch slots, base) laid out for **FlashAttention F7**: every layer keeps the row log-sum-exp (`layers[l].p`,
    /// B·H·T f32) instead of P (B·H·T² f32), and one buffer [`Plan::dsum`] (D, B·H·T f32) follows dS. dS stays whole
    /// (B·H·T² f32: the f16 half rows of `attn_back_kv_fa` live in it, as D1's). Needs d = C / H = 64 and T a multiple
    /// of 64 (the F7 programs' rule). **No launch list yet** (part 2b): [`Plan::step`] and the mixed list refuse a
    /// flash plan. Only the arena: CALCUL (T448); nothing here has run on a board. A flash plan comes back unchanged.
    pub fn with_flash(self) -> GpuResult<Self> {
        self.token_plan_only("pas-bucati: FlashAttention nu e inca pe bucati")?;
        if self.folded.is_some() {
            return Err(bad("R-8: FlashAttention nu are P; planul e impaturit"));
        }
        if self.flash {
            return Ok(self);
        }
        if self.act_shared.is_some() {
            return Err(bad(
                "R-4: FlashAttention ar reface arena fara locul comun al lui act",
            ));
        }
        if self.ln_shared.is_some() {
            return Err(bad(
                "R-4: FlashAttention ar reface arena fara locurile comune h1 / h2",
            ));
        }
        let (cc, h) = (self.arch.n_emb, self.arch.heads);
        if h == 0 || cc != 64 * h || !self.len.is_multiple_of(64) {
            return Err(bad(
                "pas-flash: FlashAttention cere d = C/H = 64 si T multiplu de 64",
            ));
        }
        let shared_p = self.layers.len() > 1 && self.layers[1].p == self.layers[0].p;
        let inputs = self.batch_tokens()?;
        let mut p = Self::build_cap(
            self.arch,
            self.batch,
            self.len,
            &inputs,
            self.base,
            shared_p,
            self.mv_ram,
            self.tok_cap > 0,
            self.recompute,
            true,
        )?;
        p.p_prog = self.p_prog;
        p.tiles = self.tiles;
        p.tiles3 = self.tiles3;
        p.fused_back = self.fused_back;
        p.fused_gelu = self.fused_gelu;
        p.fused_gelu_fwd = self.fused_gelu_fwd;
        p.fused_res_fwd = self.fused_res_fwd;
        p.mm_tile = self.mm_tile;
        p.mm_choice = self.mm_choice;
        p.mm_tile_gelu = self.mm_tile_gelu;
        p.colsum_split = self.colsum_split;
        if self.slots.is_some() {
            p = p.with_batch_slots()?;
        }
        Ok(p)
    }

    /// True after [`Plan::with_flash`].
    pub fn flash(&self) -> bool {
        self.flash
    }

    /// Bytes of the row log-sum-exp buffer of one layer in a [`Plan::with_flash`] plan (B·H·T·4); 0 otherwise.
    pub fn lse_bytes(&self) -> u64 {
        if self.flash {
            4 * (self.batch * self.arch.heads * self.len) as u64
        } else {
            0
        }
    }

    /// True after [`Plan::with_recompute`].
    pub fn recomputes(&self) -> bool {
        self.recompute
    }

    /// True when the backward pass of layer `l` first re-runs the layer's forward pass (every layer but the last of a
    /// [`Plan::with_recompute`] plan).
    pub fn recomputed(&self, l: usize) -> bool {
        self.recompute && l + 1 < self.layers.len()
    }

    /// The `recalcul:*` launches of one step: 8 per re-run layer, 8·(L − 1) with [`Plan::with_recompute`], else 0.
    pub fn recompute_launches(&self) -> usize {
        RECOMPUTE_PER_LAYER
            * (0..self.layers.len())
                .filter(|&l| self.recomputed(l))
                .count()
    }

    /// The batch's tokens, from the token segment lists (each row written by exactly one segment).
    fn batch_tokens(&self) -> GpuResult<Vec<u32>> {
        let n = self.batch * self.len;
        let s = &self.segs[0];
        let mut inputs = alloc::vec![0u32; n];
        for (k, &d) in s.dst.iter().enumerate() {
            let (a, b) = (s.off[k] as usize, s.off[k + 1] as usize);
            for &r in s.rows.get(a..b).ok_or(bad("pas-aur: segmentele"))? {
                *inputs
                    .get_mut(r as usize)
                    .ok_or(bad("pas-aur: segmentele"))? = d;
            }
        }
        Ok(inputs)
    }

    fn build(
        arch: Arch,
        batch: usize,
        len: usize,
        inputs: &[u32],
        base: u64,
        shared_p: bool,
        mv_ram: bool,
    ) -> GpuResult<Self> {
        Self::build_cap(
            arch, batch, len, inputs, base, shared_p, mv_ram, false, false, false,
        )
    }

    /// [`Plan::build`]; `resident` = the token segment lists get room for the worst batch of this shape
    /// (`min(batch·len, vocab)` distinct tokens), so no address depends on the batch ([`Plan::resident`]).
    #[allow(clippy::too_many_arguments)]
    fn build_cap(
        arch: Arch,
        batch: usize,
        len: usize,
        inputs: &[u32],
        base: u64,
        shared_p: bool,
        mv_ram: bool,
        resident: bool,
        recompute: bool,
        flash: bool,
    ) -> GpuResult<Self> {
        let (cc, v, h) = (arch.n_emb, arch.vocab, arch.heads);
        let n = batch * len;
        if !base.is_multiple_of(256)
            || n == 0
            || inputs.len() != n
            || len > arch.ctx
            || h == 0
            || cc % h != 0
            || arch.layers == 0
        {
            return Err(bad("pas-aur: forma lotului sau baza"));
        }
        let st =
            EmbSegments::tokens(inputs, v).ok_or(bad("pas-aur: simbol in afara vocabularului"))?;
        let sp = EmbSegments::positions(batch, len).ok_or(bad("pas-aur: pozitii"))?;
        if !st.check(n, v) || !sp.check(n, arch.ctx) {
            return Err(bad("pas-aur: segmentele"));
        }
        let f = 4 * cc;
        let mut off = Vec::new();
        let mut at = 0;
        for t in arch.tensors() {
            off.push(at);
            at += t.elements();
        }
        let mut b = Bump(base);
        let (w, g) = (b.alloc(at), b.alloc(at));
        let (m, vv) = if mv_ram {
            (0, 0)
        } else {
            (b.alloc(at), b.alloc(at))
        };
        let (tok, tgt) = (b.alloc(n), b.alloc(n));
        let seg = |b: &mut Bump, s: &EmbSegments| SegVas {
            off: b.alloc(s.off.len()),
            dst: b.alloc(s.dst.len()),
            rows: b.alloc(s.rows.len()),
            count: s.len(),
        };
        // C-160 P8: a resident plan sizes the token lists for the worst batch (every token distinct).
        let tok_cap = if resident { n.min(v) } else { st.len() };
        let seg_tok = SegVas {
            off: b.alloc(tok_cap + 1),
            dst: b.alloc(tok_cap),
            rows: b.alloc(st.rows.len()),
            count: st.len(),
        };
        let seg_pos = seg(&mut b, &sp);
        let mut xs = alloc::vec![b.alloc(n * cc)];
        let mut layers: Vec<LayerBufs> = Vec::new();
        for _ in 0..arch.layers {
            let xin = *xs.last().unwrap_or(&0);
            // Order 20:11 step 4: every layer after the first reuses the first one's buffers (x_mid too); only its
            // output x_out (the next layer's input) gets its own room.
            if let (true, Some(first)) = (recompute, layers.first().copied()) {
                layers.push(LayerBufs {
                    ln1: LnSaved {
                        x: xin,
                        ..first.ln1
                    },
                    ..first
                });
                xs.push(first.ln2.x);
                xs.push(b.alloc(n * cc));
                continue;
            }
            let ln1 = LnSaved {
                x: xin,
                mean: b.alloc(n),
                rstd: b.alloc(n),
            };
            let xmid = b.alloc(n * cc);
            let ln2 = LnSaved {
                x: xmid,
                mean: b.alloc(n),
                rstd: b.alloc(n),
            };
            layers.push(LayerBufs {
                ln1,
                h1: b.alloc(n * cc),
                qkv: b.alloc(n * 3 * cc),
                p: match layers.first() {
                    Some(first) if shared_p => first.p,
                    // C-173 F-d: a flash plan keeps only the row log-sum-exp of each layer
                    _ if flash => b.alloc(batch * h * len),
                    _ => b.alloc(batch * h * len * len),
                },
                att: b.alloc(n * cc),
                ln2,
                h2: b.alloc(n * cc),
                u: b.alloc(n * f),
                act: b.alloc(n * f),
            });
            xs.push(xmid);
            xs.push(b.alloc(n * cc));
        }
        let lnf = LnSaved {
            x: *xs.last().unwrap_or(&0),
            mean: b.alloc(n),
            rstd: b.alloc(n),
        };
        let hf = b.alloc(n * cc);
        let logits = b.alloc(n * v);
        let dlogits = b.alloc(n * v);
        let loss_rows = b.alloc(n);
        let dx = [b.alloc(n * cc), b.alloc(n * cc)];
        let dtmp = b.alloc(n * cc);
        let dwide = b.alloc(n * f);
        let dwide2 = b.alloc(n * f);
        let dqkv = b.alloc(n * 3 * cc);
        let ds = b.alloc(batch * h * len * len);
        // C-173 F-d: D after dS, only in a flash plan (every other plan keeps its addresses)
        let dsum = if flash { b.alloc(batch * h * len) } else { 0 };
        let blocks = (at as u32).div_ceil(GNORM_CHUNK) as usize;
        let part = b.alloc(blocks.max(4096));
        let res = b.alloc(64);
        Ok(Plan {
            arch,
            batch,
            len,
            base,
            off,
            n_params: at,
            w,
            g,
            m,
            v: vv,
            tok,
            tgt,
            seg_tok,
            seg_pos,
            layers,
            xs,
            lnf,
            hf,
            logits,
            dlogits,
            loss_rows,
            dx,
            dtmp,
            dwide,
            dwide2,
            dqkv,
            ds,
            dsum,
            part,
            res,
            segs: [st, sp],
            patch_k: 0,
            p_prog: Prog::AttnFwd,
            tiles: false,
            tiles3: false,
            mv_ram,
            fused_back: false,
            fused_gelu: false,
            fused_gelu_fwd: false,
            fused_res_fwd: false,
            mm_tile: false,
            mm_choice: None,
            mm_tile_gelu: false,
            colsum_split: false,
            tok_cap: if resident { tok_cap } else { 0 },
            recompute,
            slots: None,
            flash,
            dead: None,
            folded: None,
            act_shared: None,
            ln_shared: None,
            end: b.0,
        })
    }

    /// C-210 R-3, the "sure" part (`docs/C-210_R3_ZONE_MOARTE.md`): the same plan without room for `dlogits` and
    /// `dwide` in the arena — 228 MiB less at #513 batch 6 (192 + 36 MiB, the same at any depth). Every zone after
    /// `dlogits` moves down by the bytes taken out before it (order and gaps kept: a pure relocation); `dlogits`
    /// becomes `guard` and `dwide` `guard + dlogits_bytes` ([`DeadZones`]). The launches, their order and their
    /// numbers stay those of the plan before; only addresses change (T517, CALCUL on the night's 487 QMDs).
    ///
    /// Only for a chain on which nothing writes them: GELU's backward fused ([`Plan::with_fused_gelu`], else
    /// refused here) and the error on `xent_o16` / `xent_r` / `xent_r3` / `xent_ko16` (the f16 head). The second
    /// condition is a property of the packed list, not of the plan: the OS must run [`crate::dead_zones::check`] on
    /// the final zone (after every rewrite) before the first step, and leave the guard window without pages. Refused:
    /// already applied, `guard` 0 / not 256-aligned / overflowing, a window that overlaps the arena or its work zone.
    /// Off unless asked for.
    pub fn with_dead_zones_out(self, guard: u64) -> GpuResult<Self> {
        if self.dead.is_some() {
            return Err(bad("R-3: zonele moarte sunt deja scoase"));
        }
        if !self.fused_gelu {
            return Err(bad(
                "R-3: fara with_fused_gelu drumul inapoi scrie dwide; nu se scoate",
            ));
        }
        if guard == 0 || !guard.is_multiple_of(256) {
            return Err(bad("R-3: adresa de paza lipsa sau nealiniata"));
        }
        // The layout of `build_cap`: `loss_rows` right after `dlogits`, `dwide2` right after `dwide`,
        // and the whole `dlogits` zone below `dwide` (`mv` below subtracts `ld` for every address past
        // `dlogits`, so `dwide` must come later; e25-revizie-motor R3-LEGAT-OS §2, the small finding).
        let (dl, dw) = (self.dlogits, self.dwide);
        if !(self.logits < dl
            && dl < self.loss_rows
            && self.loss_rows <= self.dtmp
            && self.dtmp < dw
            && dw < self.dwide2)
        {
            return Err(bad("R-3: arena nu are asezarea asteptata"));
        }
        let (ld, lw) = (self.loss_rows - dl, self.dwide2 - dw);
        let mv = |a: u64| -> u64 {
            if a > dw {
                a - ld - lw
            } else if a > dl {
                a - ld
            } else {
                a
            }
        };
        let seg = |s: SegVas| SegVas {
            off: mv(s.off),
            dst: mv(s.dst),
            rows: mv(s.rows),
            count: s.count,
        };
        let bv = |b: BatchVas| BatchVas {
            tok: mv(b.tok),
            tgt: mv(b.tgt),
            seg_tok: seg(b.seg_tok),
            loss_rows: mv(b.loss_rows),
            res: mv(b.res),
        };
        let ln = |l: LnSaved| LnSaved {
            x: mv(l.x),
            mean: mv(l.mean),
            rstd: mv(l.rstd),
        };
        let mut p = self;
        p.tok = mv(p.tok);
        p.tgt = mv(p.tgt);
        p.seg_tok = seg(p.seg_tok);
        p.seg_pos = seg(p.seg_pos);
        for l in &mut p.layers {
            *l = LayerBufs {
                ln1: ln(l.ln1),
                h1: mv(l.h1),
                qkv: mv(l.qkv),
                p: mv(l.p),
                att: mv(l.att),
                ln2: ln(l.ln2),
                h2: mv(l.h2),
                u: mv(l.u),
                act: mv(l.act),
            };
        }
        for x in &mut p.xs {
            *x = mv(*x);
        }
        p.lnf = ln(p.lnf);
        p.hf = mv(p.hf);
        p.logits = mv(p.logits);
        p.loss_rows = mv(p.loss_rows);
        p.dx = [mv(p.dx[0]), mv(p.dx[1])];
        p.dtmp = mv(p.dtmp);
        p.dwide2 = mv(p.dwide2);
        p.dqkv = mv(p.dqkv);
        p.ds = mv(p.ds);
        p.dsum = mv(p.dsum);
        p.part = mv(p.part);
        p.res = mv(p.res);
        p.slots = p.slots.map(|[a, b]| [bv(a), bv(b)]);
        p.end = mv(p.end);
        let d = DeadZones {
            guard,
            dlogits_bytes: ld,
            dwide_bytes: lw,
        };
        let (g0, gl) = d.window();
        let g1 = g0
            .checked_add(gl)
            .ok_or(bad("R-3: fereastra de paza trece de capatul adreselor"))?;
        let a1 = p.base + p.bytes();
        if g0 < a1 && p.base < g1 {
            return Err(bad("R-3: fereastra de paza cade peste arena"));
        }
        p.dlogits = guard;
        p.dwide = guard + ld;
        p.dead = Some(d);
        Ok(p)
    }

    /// C-210 R-3: the zones [`Plan::with_dead_zones_out`] took out; `None` for every other plan.
    pub fn dead_zones(&self) -> Option<DeadZones> {
        self.dead
    }

    /// C-216 (E) b R-4, step 2 (`docs/C-216_R4_REFAC.md` §3; predictions R4-4…R4-8 pushed before this code,
    /// `1761ff3`): the same plan with **one `act` zone shared by all layers** (layer 0's). The `act` zones of layers
    /// 1 … L − 1 leave the arena; every address past one of them moves down by the bytes taken out below it (order and
    /// gaps kept: a pure relocation, as [`Plan::with_dead_zones_out`] / [`Plan::with_folded_p`]). The backward pass of
    /// every layer but the last first rebuilds the layer's `act` from its kept `u` with `gelu_tr` mode 0 (tag
    /// [`TAG_ACT_RECOMPUTE`], right before `inapoi:proj-dX+gelu`): `gelu_tr` mode 0 is the GELU tail of the forward
    /// "fc" programs operation for operation (T540, CALCUL on the NAK listings), so `act` comes back with the same
    /// bits. The last layer's `act` is still in the shared zone (only `inainte:fc+gelu`, `inainte:proj+rez` and
    /// `inapoi:proj-dW` name an `act` zone: T540 R4-2). Saves (L − 1) zones of `B·T·4C` f32 (+ 256-byte rounding and
    /// gap each); costs [`Plan::act_recompute_launches`] launches per step. No new GPU program.
    ///
    /// Refused: already applied, a recompute plan (it shares `act` already), a patch plan (not yet), a single layer
    /// (nothing to save). Composes with R-3 and R-8 in either order; [`Plan::resident`] applies it again. Off unless
    /// asked for. CALCUL / SIMULARE only (T542); nothing here has run on the board.
    pub fn with_act_recompute(self) -> GpuResult<Self> {
        if self.act_shared.is_some() {
            return Err(bad("R-4: act e deja comun"));
        }
        self.token_plan_only("R-4: act comun nu e inca pe bucati")?;
        if self.recompute {
            return Err(bad("R-4: planul cu recalculare are deja act comun"));
        }
        if self.layers.len() < 2 {
            return Err(bad("R-4: un singur strat, nimic de castigat"));
        }
        let n = 4 * self.arch.n_emb * self.batch * self.len;
        let zone = (4 * n as u64).div_ceil(256) * 256 + 256;
        let mut gone: Vec<u64> = self.layers[1..].iter().map(|l| l.act).collect();
        gone.sort_unstable();
        let (a0, a1) = (self.base, self.end);
        let ok = gone.windows(2).all(|w| w[0] + zone <= w[1])
            && gone.iter().all(|&s| s >= a0 && s + zone <= a1)
            && self.layers[1..].iter().all(|l| l.act != self.layers[0].act);
        if !ok {
            return Err(bad("R-4: zonele act nu au asezarea asteptata"));
        }
        let mv = |a: u64| -> u64 {
            if a < a0 || a > a1 {
                return a;
            }
            a - zone * gone.iter().filter(|&&s| s < a).count() as u64
        };
        let seg = |s: SegVas| SegVas {
            off: mv(s.off),
            dst: mv(s.dst),
            rows: mv(s.rows),
            count: s.count,
        };
        let bv = |b: BatchVas| BatchVas {
            tok: mv(b.tok),
            tgt: mv(b.tgt),
            seg_tok: seg(b.seg_tok),
            loss_rows: mv(b.loss_rows),
            res: mv(b.res),
        };
        let ln = |l: LnSaved| LnSaved {
            x: mv(l.x),
            mean: mv(l.mean),
            rstd: mv(l.rstd),
        };
        let mut p = self;
        let shared = mv(p.layers[0].act);
        p.w = mv(p.w);
        p.g = mv(p.g);
        p.m = mv(p.m);
        p.v = mv(p.v);
        p.tok = mv(p.tok);
        p.tgt = mv(p.tgt);
        p.seg_tok = seg(p.seg_tok);
        p.seg_pos = seg(p.seg_pos);
        for l in &mut p.layers {
            *l = LayerBufs {
                ln1: ln(l.ln1),
                h1: mv(l.h1),
                qkv: mv(l.qkv),
                p: mv(l.p),
                att: mv(l.att),
                ln2: ln(l.ln2),
                h2: mv(l.h2),
                u: mv(l.u),
                act: shared,
            };
        }
        for x in &mut p.xs {
            *x = mv(*x);
        }
        p.lnf = ln(p.lnf);
        p.hf = mv(p.hf);
        p.logits = mv(p.logits);
        if p.dead.is_none() {
            // With R-3 these two point into the guard window (outside the arena): they stay.
            p.dlogits = mv(p.dlogits);
            p.dwide = mv(p.dwide);
        }
        p.loss_rows = mv(p.loss_rows);
        p.dx = [mv(p.dx[0]), mv(p.dx[1])];
        p.dtmp = mv(p.dtmp);
        p.dwide2 = mv(p.dwide2);
        p.dqkv = mv(p.dqkv);
        p.ds = mv(p.ds);
        p.dsum = mv(p.dsum);
        p.part = mv(p.part);
        p.res = mv(p.res);
        p.slots = p.slots.map(|[a, b]| [bv(a), bv(b)]);
        p.end = mv(p.end);
        p.act_shared = Some(zone * gone.len() as u64);
        Ok(p)
    }

    /// C-216 (E) b R-4: arena bytes [`Plan::with_act_recompute`] gave back; `None` for every other plan.
    pub fn act_shared(&self) -> Option<u64> {
        self.act_shared
    }

    /// C-216 (E) b R-4: true when the backward pass of layer `l` first rebuilds `act` (every layer but the last of a
    /// [`Plan::with_act_recompute`] plan).
    pub fn act_recomputed(&self, l: usize) -> bool {
        self.act_shared.is_some() && l + 1 < self.layers.len()
    }

    /// C-216 (E) b R-4: the [`TAG_ACT_RECOMPUTE`] launches of one step (L − 1 with [`Plan::with_act_recompute`], else 0).
    pub fn act_recompute_launches(&self) -> usize {
        (0..self.layers.len())
            .filter(|&l| self.act_recomputed(l))
            .count()
    }

    /// C-216 (E) b R-4, step 3 (`docs/C-216_R4_REFAC.md` §6; predictions R4-9…R4-14 pushed before this code,
    /// `f7dd433`): the same plan with **one `h1` zone shared by all layers** (layer 0's) and **one `h2` zone shared by
    /// all layers** (layer 0's). The `h1` / `h2` zones of layers 1 … L − 1 leave the arena; every address past one of
    /// them moves down by the bytes taken out below it (order and gaps kept: a pure relocation, as
    /// [`Plan::with_act_recompute`]). The backward pass of every layer but the last first rebuilds the layer's `h2`
    /// and `h1` with `ln_fwd` on the kept LayerNorm input (tags [`TAG_LN2_RECOMPUTE`], [`TAG_LN1_RECOMPUTE`]; the
    /// arguments of the layer's forward LayerNorm, only `y` in the shared zone), before anything else of that layer
    /// (before [`TAG_ACT_RECOMPUTE`] when both are on). `ln_fwd` writes μ and 1/σ again, with the same bits (same
    /// program, same input); the forward LayerNorm of the 8-bit chain (`ln_fwd_q8` / `ln_fwd_q8_w`) has the
    /// LayerNorm part of `ln_fwd` operation for operation (C-169 §16 M2, §76 V1–V2). Only `inainte:ln*` (writes),
    /// `inainte:qkv` / `inainte:fc*` and `inapoi:qkv-dW` / `inapoi:fc-dW` name an `h` zone; the LayerNorm backward reads
    /// `x`, μ and 1/σ. Saves 2 · (L − 1) zones of `B·T·C` f32 (+ 256-byte rounding and gap each); costs
    /// [`Plan::ln_recompute_launches`] launches per step. No new GPU program.
    ///
    /// Refused: already applied, a recompute plan (it shares `h1` / `h2` already), a patch plan (not yet), a single
    /// layer (nothing to save). Composes with R-3, R-8 and step 2 in either order; [`Plan::resident`] applies it
    /// again. Off unless asked for. CALCUL / SIMULARE only (T543); nothing here has run on the board.
    pub fn with_ln_recompute(self) -> GpuResult<Self> {
        if self.ln_shared.is_some() {
            return Err(bad("R-4: h1 / h2 sunt deja comune"));
        }
        self.token_plan_only("R-4: h1 / h2 comune nu sunt inca pe bucati")?;
        if self.recompute {
            return Err(bad("R-4: planul cu recalculare are deja h1 / h2 comune"));
        }
        if self.layers.len() < 2 {
            return Err(bad("R-4: un singur strat, nimic de castigat"));
        }
        let n = self.arch.n_emb * self.batch * self.len;
        let zone = (4 * n as u64).div_ceil(256) * 256 + 256;
        let mut gone: Vec<u64> = self.layers[1..].iter().flat_map(|l| [l.h1, l.h2]).collect();
        gone.sort_unstable();
        let (a0, a1) = (self.base, self.end);
        let (s1, s2) = (self.layers[0].h1, self.layers[0].h2);
        let ok = gone.windows(2).all(|w| w[0] + zone <= w[1])
            && gone.iter().all(|&s| s >= a0 && s + zone <= a1)
            && s1 != s2
            && self.layers[1..]
                .iter()
                .all(|l| ![s1, s2].contains(&l.h1) && ![s1, s2].contains(&l.h2));
        if !ok {
            return Err(bad("R-4: zonele h1 / h2 nu au asezarea asteptata"));
        }
        let mv = |a: u64| -> u64 {
            if a < a0 || a > a1 {
                return a;
            }
            a - zone * gone.iter().filter(|&&s| s < a).count() as u64
        };
        let seg = |s: SegVas| SegVas {
            off: mv(s.off),
            dst: mv(s.dst),
            rows: mv(s.rows),
            count: s.count,
        };
        let bv = |b: BatchVas| BatchVas {
            tok: mv(b.tok),
            tgt: mv(b.tgt),
            seg_tok: seg(b.seg_tok),
            loss_rows: mv(b.loss_rows),
            res: mv(b.res),
        };
        let ln = |l: LnSaved| LnSaved {
            x: mv(l.x),
            mean: mv(l.mean),
            rstd: mv(l.rstd),
        };
        let mut p = self;
        let (h1, h2) = (mv(s1), mv(s2));
        p.w = mv(p.w);
        p.g = mv(p.g);
        p.m = mv(p.m);
        p.v = mv(p.v);
        p.tok = mv(p.tok);
        p.tgt = mv(p.tgt);
        p.seg_tok = seg(p.seg_tok);
        p.seg_pos = seg(p.seg_pos);
        for l in &mut p.layers {
            *l = LayerBufs {
                ln1: ln(l.ln1),
                h1,
                qkv: mv(l.qkv),
                p: mv(l.p),
                att: mv(l.att),
                ln2: ln(l.ln2),
                h2,
                u: mv(l.u),
                act: mv(l.act),
            };
        }
        for x in &mut p.xs {
            *x = mv(*x);
        }
        p.lnf = ln(p.lnf);
        p.hf = mv(p.hf);
        p.logits = mv(p.logits);
        if p.dead.is_none() {
            // With R-3 these two point into the guard window (outside the arena): they stay.
            p.dlogits = mv(p.dlogits);
            p.dwide = mv(p.dwide);
        }
        p.loss_rows = mv(p.loss_rows);
        p.dx = [mv(p.dx[0]), mv(p.dx[1])];
        p.dtmp = mv(p.dtmp);
        p.dwide2 = mv(p.dwide2);
        p.dqkv = mv(p.dqkv);
        p.ds = mv(p.ds);
        p.dsum = mv(p.dsum);
        p.part = mv(p.part);
        p.res = mv(p.res);
        p.slots = p.slots.map(|[a, b]| [bv(a), bv(b)]);
        p.end = mv(p.end);
        p.ln_shared = Some(zone * gone.len() as u64);
        Ok(p)
    }

    /// C-216 (E) b R-4 step 3: arena bytes [`Plan::with_ln_recompute`] gave back; `None` for every other plan.
    pub fn ln_shared(&self) -> Option<u64> {
        self.ln_shared
    }

    /// C-216 (E) b R-4 step 3: true when the backward pass of layer `l` first rebuilds `h2` and `h1` (every layer but
    /// the last of a [`Plan::with_ln_recompute`] plan).
    pub fn ln_recomputed(&self, l: usize) -> bool {
        self.ln_shared.is_some() && l + 1 < self.layers.len()
    }

    /// C-216 (E) b R-4 step 3: the [`TAG_LN2_RECOMPUTE`] + [`TAG_LN1_RECOMPUTE`] launches of one step
    /// (2 · (L − 1) with [`Plan::with_ln_recompute`], else 0).
    pub fn ln_recompute_launches(&self) -> usize {
        2 * (0..self.layers.len())
            .filter(|&l| self.ln_recomputed(l))
            .count()
    }

    /// C-210 R-8 step 2, COADA nr. 39 (`docs/C-210_R8_TRIUNGHI.md` §6; predictions R8T-15…R8T-20 pushed before this
    /// code, `11f5e29`): the same plan with **every layer's P zone at its folded size** ([`gpu_compute::p_fold`]:
    /// `B·H·64⌈nt/2⌉·64(nt+1)` f32 instead of `B·H·T·T`; 40.5 instead of 72 MiB per layer at #513 lot 6). Every address
    /// of the arena past a P zone moves down by the bytes taken out of the P zones before it (order and gaps kept: a
    /// pure relocation, as [`Plan::with_dead_zones_out`]); `layers[l].p` keeps pointing at its (smaller) zone. The
    /// launches, their order and their arguments stay those of the plan before, only addresses change.
    ///
    /// Only the three folded programs ([`crate::attn_fold`]) read and write such a zone: after packing (and after every
    /// rewrite) the OS must run [`crate::attn_fold::finish_folded`] on the final zone, which puts them in place of
    /// `attn_fwd_tc`, `attn_back_tile0_tc_v5` and `attn_back_tile_tc16_v4` and refuses a list in which anything else
    /// still names a P zone. Refused: already folded, a patch plan, a plan that is not `_3` (tiles3), FlashAttention, a
    /// P shared between layers or rebuilt in the backward pass (recompute included), d ≠ 64, T not a multiple of 64 or
    /// T = 64 (one tile: the folded zone would be larger). Composes with R-3 in either order. Off unless asked for.
    /// CALCUL / SIMULARE only (T525); nothing here has run on the board.
    pub fn with_folded_p(self) -> GpuResult<Self> {
        if self.folded.is_some() {
            return Err(bad("R-8: P e deja impaturit"));
        }
        self.token_plan_only("R-8: P impaturit nu e inca pe bucati")?;
        if !self.tiles3 || self.flash {
            return Err(bad(
                "R-8: P impaturit cere un plan _3 fara FlashAttention (atentia pe attn_fwd_tc / tile0_tc_v5 / tc16_v4)",
            ));
        }
        let shared = self.layers.len() > 1 && self.layers[1].p == self.layers[0].p;
        if shared || self.recompute || self.p_relaunches() > 0 {
            return Err(bad(
                "R-8: un P comun sau refacut e scris de alte programe; nu se impatureste",
            ));
        }
        let (cc, h, t) = (self.arch.n_emb, self.arch.heads, self.len);
        if h == 0 || cc != 64 * h || !t.is_multiple_of(64) || t < 128 {
            return Err(bad(
                "R-8: forma atentiei (d = 64, T multiplu de 64, T >= 128)",
            ));
        }
        let full = (4 * (self.batch * h * t * t) as u64).div_ceil(256) * 256;
        let zone = gpu_compute::p_fold::zone_bytes(self.batch, h, t)
            .ok_or(bad("R-8: zona impaturita"))?
            .div_ceil(256)
            * 256;
        let cut = full - zone;
        // the P zones, low to high; everything above `ps[i]` moves down by (i + 1) · cut
        let mut ps: Vec<u64> = self.layers.iter().map(|l| l.p).collect();
        ps.sort_unstable();
        ps.dedup();
        if ps.len() != self.layers.len() || ps.windows(2).any(|w| w[1] - w[0] < full) {
            return Err(bad("R-8: arena nu are asezarea asteptata"));
        }
        let (lo, hi) = (self.base, self.end);
        let mv = |a: u64| -> u64 {
            if a < lo || a > hi {
                return a;
            }
            let below = ps.iter().filter(|&&p| p < a).count() as u64;
            a - below * cut
        };
        let seg = |s: SegVas| SegVas {
            off: mv(s.off),
            dst: mv(s.dst),
            rows: mv(s.rows),
            count: s.count,
        };
        let bv = |b: BatchVas| BatchVas {
            tok: mv(b.tok),
            tgt: mv(b.tgt),
            seg_tok: seg(b.seg_tok),
            loss_rows: mv(b.loss_rows),
            res: mv(b.res),
        };
        let ln = |l: LnSaved| LnSaved {
            x: mv(l.x),
            mean: mv(l.mean),
            rstd: mv(l.rstd),
        };
        let mut p = self;
        p.w = mv(p.w);
        p.g = mv(p.g);
        p.m = mv(p.m);
        p.v = mv(p.v);
        p.tok = mv(p.tok);
        p.tgt = mv(p.tgt);
        p.seg_tok = seg(p.seg_tok);
        p.seg_pos = seg(p.seg_pos);
        for l in &mut p.layers {
            *l = LayerBufs {
                ln1: ln(l.ln1),
                h1: mv(l.h1),
                qkv: mv(l.qkv),
                p: mv(l.p),
                att: mv(l.att),
                ln2: ln(l.ln2),
                h2: mv(l.h2),
                u: mv(l.u),
                act: mv(l.act),
            };
        }
        for x in &mut p.xs {
            *x = mv(*x);
        }
        p.lnf = ln(p.lnf);
        p.hf = mv(p.hf);
        p.logits = mv(p.logits);
        // R-3 first: `dlogits` and `dwide` sit in the guard window, outside the arena, and stay there
        if p.dead.is_none() {
            p.dlogits = mv(p.dlogits);
            p.dwide = mv(p.dwide);
        }
        p.loss_rows = mv(p.loss_rows);
        p.dx = [mv(p.dx[0]), mv(p.dx[1])];
        p.dtmp = mv(p.dtmp);
        p.dwide2 = mv(p.dwide2);
        p.dqkv = mv(p.dqkv);
        p.ds = mv(p.ds);
        p.dsum = mv(p.dsum);
        p.part = mv(p.part);
        p.res = mv(p.res);
        p.slots = p.slots.map(|[a, b]| [bv(a), bv(b)]);
        p.end = mv(p.end);
        p.folded = Some(ps.len() as u64 * cut);
        Ok(p)
    }

    /// C-210 R-8: true after [`Plan::with_folded_p`].
    pub fn folded_p(&self) -> bool {
        self.folded.is_some()
    }

    /// C-210 R-8: arena bytes [`Plan::with_folded_p`] gave back (0 for every other plan).
    pub fn folded_p_saved(&self) -> u64 {
        self.folded.unwrap_or(0)
    }

    /// Order 20:11 step 3 (`docs/C-160_P7_LIPIRE_INAPOI.md`): the same plan (same arena, same addresses) whose
    /// backward pass fuses each layer's two residual additions into the LayerNorm backward (`ln_back_res`): 2·L
    /// launches fewer per step, the rest of the list unchanged. Off unless asked for. Load
    /// [`Plan::programs`] + [`Plan::fused_programs`].
    pub fn with_fused_back(mut self) -> Self {
        self.fused_back = true;
        self
    }

    /// True after [`Plan::with_fused_back`].
    pub fn fused_back(&self) -> bool {
        self.fused_back
    }

    /// Order 20:11 step 3, second part (`docs/C-160_P7_LIPIRE_GELU.md`): the same plan (same arena, same addresses)
    /// whose MLP backward writes GELU's backward in the "proj-dX" product itself (`mm_train_gelu`, straight into
    /// `dwide2`): L launches fewer per step (no backward `gelu_tr`), the rest of the list unchanged; `dwide` is no
    /// longer written. Off unless asked for; combines with [`Plan::with_fused_back`]. In the mixed step (session 199)
    /// "proj-dX" goes on `mm_tc_gelu` ([`MixedLaunch::TcGelu`], pack with [`pack_mixed_gelu`]; load `mm_tc_gelu`
    /// besides `mm_tc`). Load [`Plan::programs`] + [`Plan::fused_programs`].
    pub fn with_fused_gelu(mut self) -> Self {
        self.fused_gelu = true;
        self
    }

    /// True after [`Plan::with_fused_gelu`].
    pub fn fused_gelu(&self) -> bool {
        self.fused_gelu
    }

    /// C-168 p.5 P5c (session 293, `docs/C-168_P5_LIPIRE_PLAN.md` §9): the same plan (same arena, same addresses) whose
    /// **mixed** step ([`Plan::step_mixed`]) writes GELU's forward in the "fc" product itself: each "fc" ([`MixedLaunch::Tc`],
    /// writes `u`) and the forward `gelu_tr` right after it (reads `u`, writes `act`) become one
    /// [`MixedLaunch::TcGeluFwd`] (tag `inainte:fc+gelu`, or `recalcul:fc+gelu` in a re-run layer) that writes both `u`
    /// and `act` — one launch fewer per layer (and per re-run layer). Pack with [`pack_mixed_fast_attn12`] /
    /// `batch_ram::pack_mixed_fast_via_ram_attn12` and the `geluf` programs ([`crate::mm_tc_fast_gelu_fwd`]); the other
    /// packers refuse such a list. The F32 step ([`Plan::step`]) is unchanged. Off unless asked for; combines with every
    /// other option. **SIMULARE only** (T310).
    pub fn with_fused_gelu_fwd(mut self) -> Self {
        self.fused_gelu_fwd = true;
        self
    }

    /// True after [`Plan::with_fused_gelu_fwd`].
    pub fn fused_gelu_fwd(&self) -> bool {
        self.fused_gelu_fwd
    }

    /// C-168 p.5 P5d (session 294, `docs/C-168_P5_LIPIRE_PLAN.md` §12): the same plan (same arena, same addresses) whose
    /// **mixed** step ([`Plan::step_mixed`]) adds the forward residuals in the "out" and "proj" products themselves: each
    /// "out" / "proj" ([`MixedLaunch::Tc`], writes `tmp`) and the forward `vadd` right after it (`x' = x + tmp`) become one
    /// [`MixedLaunch::TcRes`] (tags `inainte:out+rez`, `recalcul:out+rez`, `inainte:proj+rez`) that writes `x'` with
    /// `res` = `x` — two launches fewer per layer (one per re-run layer); `tmp` is no longer written there. Pack with
    /// [`pack_mixed_fast_attn13`] / `batch_ram::pack_mixed_fast_via_ram_attn13` and the `_res` programs
    /// ([`crate::mm_tc_fast_res`]); the other packers refuse such a list. The F32 step ([`Plan::step`]) is unchanged.
    /// Off unless asked for; combines with every other option. **SIMULARE only** (T311).
    pub fn with_fused_res_fwd(mut self) -> Self {
        self.fused_res_fwd = true;
        self
    }

    /// True after [`Plan::with_fused_res_fwd`].
    pub fn fused_res_fwd(&self) -> bool {
        self.fused_res_fwd
    }

    /// C-157 p.2x (`docs/C-157_P2x_MM_TRAIN_TILE.md`): the same plan (same arena, same addresses, same launches in the
    /// same order with the same cbufs) whose `mm_train` launches go on `mm_train_tile` — 64×64 pieces of C per block of
    /// 256 threads, the grid [`mm_train_tile::grid`](crate::mm_train_tile::grid). **The same bits** (T214, T215,
    /// SIMULARE). `mm_train_gelu` launches ([`Plan::with_fused_gelu`]) stay as they are; the mixed step
    /// ([`Plan::step_mixed`]) is unchanged (its products go on `mm_tc`). Off unless asked for; combines with every
    /// other option. Load [`Plan::programs`] + [`Plan::fused_programs`] + [`Plan::mm_tile_programs`].
    pub fn with_mm_tile(mut self) -> Self {
        self.mm_tile = true;
        self
    }

    /// True after [`Plan::with_mm_tile`].
    pub fn mm_tile(&self) -> bool {
        self.mm_tile
    }

    /// [`PROGRAMS_MM_TILE_EXTRA`] after [`Plan::with_mm_tile`], none otherwise.
    pub fn mm_tile_programs(&self) -> &'static [Prog] {
        if self.mm_tile {
            &PROGRAMS_MM_TILE_EXTRA
        } else {
            &[]
        }
    }

    /// C-165 (`docs/C-165_CURSA_MM.md`, "Plan::with_mm_choice"): [`Plan::with_mm_tile`] plus the race's pick — every
    /// `mm_train` launch whose shape (M, N, K, flags) is in `choice` goes on the variant chosen for it
    /// ([`mm_train_variants::VARIANTS`](crate::mm_train_variants::VARIANTS), the grid of that variant), every other
    /// one on `mm_train_tile` as before. Same arena, same launches in the same order with the same cbufs: **the same
    /// bits** (every variant is the same `ffma.ftz` chain; T219, SIMULARE). An empty choice = [`Plan::with_mm_tile`]
    /// exactly. Combines with every other option. Load [`Plan::programs`] + [`Plan::fused_programs`] +
    /// [`Plan::mm_tile_programs`] + [`Plan::mm_choice_programs`] + [`Plan::colsum_split_programs`].
    pub fn with_mm_choice(mut self, choice: mtv::MmChoice) -> Self {
        self.mm_tile = true;
        self.mm_choice = Some(choice);
        self
    }

    /// C-165 follow-up (`docs/C-165_MM_TILE_GELU.md`): [`Plan::with_mm_tile`] plus the "proj-dX+gelu" products of a
    /// [`Plan::with_fused_gelu`] plan on `mm_train_tile_gelu` (64×64 pieces, blocks of 256, the grid of
    /// [`mm_train_tile_gelu::grid`](crate::mm_train_tile_gelu::grid)) instead of `mm_train_gelu`. Same arena, same
    /// launches in the same order with the same cbufs: **the same bits** (T220, SIMULARE). Without
    /// [`Plan::with_fused_gelu`] it is [`Plan::with_mm_tile`] exactly. Combines with every other option
    /// ([`Plan::with_mm_choice`] included). Load the lists of [`Plan::with_mm_choice`] + [`Plan::mm_tile_gelu_programs`].
    pub fn with_mm_tile_gelu(mut self) -> Self {
        self.mm_tile = true;
        self.mm_tile_gelu = true;
        self
    }

    /// True after [`Plan::with_mm_tile_gelu`].
    pub fn mm_tile_gelu(&self) -> bool {
        self.mm_tile_gelu
    }

    /// [`PROGRAMS_MM_TILE_GELU_EXTRA`] after [`Plan::with_mm_tile_gelu`] in a [`Plan::with_fused_gelu`] plan, none
    /// otherwise. (`mm_train_gelu` stays in [`Plan::fused_programs`]; such a plan no longer launches it.)
    pub fn mm_tile_gelu_programs(&self) -> &'static [Prog] {
        if self.mm_tile_gelu && self.fused_gelu {
            &PROGRAMS_MM_TILE_GELU_EXTRA
        } else {
            &[]
        }
    }

    /// The pick of [`Plan::with_mm_choice`], if any.
    pub fn mm_choice(&self) -> Option<&mtv::MmChoice> {
        self.mm_choice.as_ref()
    }

    /// The race variants a [`Plan::with_mm_choice`] plan may launch on top of [`Plan::mm_tile_programs`] (each chosen
    /// variant once, in [`PROGRAMS_ALL_CHOICE`] order); none otherwise.
    pub fn mm_choice_programs(&self) -> &[Prog] {
        match &self.mm_choice {
            Some(c) => c.programs(),
            None => &[],
        }
    }

    /// C-157 p.2y (`docs/C-157_P2y_COLSUM_IMPARTIT.md`): the same plan (same arena, same addresses, plus a work zone
    /// after `end`, [`Plan::colsum_scratch`], counted by [`Plan::bytes`]) whose `colsum` launches are split over rows:
    /// each becomes `colsum_part` (chunks of [`colsum_part::default_chunk`](crate::colsum_part::default_chunk) rows into
    /// the partial sums) then `colsum` in bias mode over them (two of them for a LayerNorm: dγ, dβ) — 2 or 3 launches
    /// in place of one, the rest of the list unchanged. **Not the same bits** (another order of the sums); judged
    /// against the f64 oracle as before (T216, SIMULARE). The work zone is reused by every sum (launches run one after
    /// the other). Off unless asked for; combines with every other option. Load [`Plan::programs`] +
    /// [`Plan::fused_programs`] + [`Plan::mm_tile_programs`] + [`Plan::colsum_split_programs`].
    pub fn with_colsum_split(mut self) -> Self {
        self.colsum_split = true;
        self
    }

    /// True after [`Plan::with_colsum_split`].
    pub fn colsum_split(&self) -> bool {
        self.colsum_split
    }

    /// [`PROGRAMS_COLSUM_SPLIT_EXTRA`] after [`Plan::with_colsum_split`], none otherwise.
    pub fn colsum_split_programs(&self) -> &'static [Prog] {
        if self.colsum_split {
            &PROGRAMS_COLSUM_SPLIT_EXTRA
        } else {
            &[]
        }
    }

    /// The work zone of [`Plan::with_colsum_split`]: `(p0, p1, words)` — two regions of `words` f32 each (G × 4E, G =
    /// ⌈rows / chunk⌉ for the batch's rows), right after `end` (256-byte aligned, 256 bytes of gap after each, as
    /// every region of the arena). `None` without the option.
    pub fn colsum_scratch(&self) -> Option<(u64, u64, usize)> {
        if !self.colsum_split {
            return None;
        }
        let rows = (self.batch * self.len) as u32;
        let g = rows.div_ceil(csp::default_chunk(rows)) as usize;
        let words = g * 4 * self.arch.n_emb;
        let mut b = Bump(self.end.div_ceil(256) * 256);
        Some((b.alloc(words), b.alloc(words), words))
    }

    /// Bytes of the work zone ([`Plan::colsum_scratch`]); 0 without the option.
    fn scratch_bytes(&self) -> u64 {
        match self.colsum_scratch() {
            None => 0,
            Some((_, p1, words)) => {
                let mut b = Bump(p1);
                b.alloc(words);
                b.0 - self.end
            }
        }
    }

    /// Launches [`Plan::with_colsum_split`] adds per step: 1 per bias sum, 2 per LayerNorm sum — 4 + 2·2 per layer and 2
    /// for the final LayerNorm.
    fn colsum_split_extra(&self) -> usize {
        if self.colsum_split {
            8 * self.arch.layers + 2
        } else {
            0
        }
    }

    /// [`Plan::with_colsum_split`]: every `colsum` launch of `list` → `colsum_part` + `colsum` (+ `colsum`).
    fn split_colsum(&self, list: Vec<Launch>) -> GpuResult<Vec<Launch>> {
        let Some((p0, p1, words)) = self.colsum_scratch() else {
            return Ok(list);
        };
        let mut out = Vec::with_capacity(list.len() + self.colsum_split_extra());
        for l in list {
            if l.prog != Prog::Colsum {
                out.push(l);
                continue;
            }
            let k = colsum_args_of(&l);
            let chunk = csp::default_chunk(k.rows);
            let plan = csp::Plan {
                part: csp::Args {
                    dy: k.dy,
                    x: k.x,
                    mean: k.mean,
                    rstd: k.rstd,
                    p0,
                    p1: if k.mode == cs::Mode::LayerNorm { p1 } else { 0 },
                    rows: k.rows,
                    c: k.c,
                    mode: k.mode,
                    chunk,
                },
                s0: k.s0,
                s1: k.s1,
            };
            if plan.part.groups() as usize * k.c as usize > words {
                return Err(bad(
                    "pas-aur: zona de lucru a lui colsum impartit e prea mica",
                ));
            }
            let (ls, n) = plan
                .launches()
                .ok_or(bad("pas-aur: colsum impartit: argumente refuzate"))?;
            for x in &ls[..n] {
                out.push(match x {
                    csp::Launch::Part(a) => launch(
                        Prog::ColsumPart,
                        a.cbuf().as_ref().map(|b| &b[..]),
                        a.grid(),
                        l.tag,
                        l.layer.map(usize::from),
                    )?,
                    csp::Launch::Sum(a) => launch(
                        Prog::Colsum,
                        a.cbuf().as_ref().map(|b| &b[..]),
                        a.grid(),
                        l.tag,
                        l.layer.map(usize::from),
                    )?,
                });
            }
        }
        Ok(out)
    }

    /// [`Plan::with_mm_tile`]: every `mm_train` launch of `list` on `mm_train_tile` (cbuf kept, grid recomputed).
    fn tile_mm(&self, list: &mut [Launch]) {
        if !self.mm_tile {
            return;
        }
        for l in list.iter_mut().filter(|l| l.prog == Prog::MmTrain) {
            let a = mm_args_of(l);
            let v = self
                .mm_choice
                .as_ref()
                .map_or(0, |c| c.of(a.m, a.n, a.k, a.flags));
            match Prog::of_race_index(v) {
                Some(p) if v > 0 => {
                    l.grid = mtv::VARIANTS[v].grid(&a);
                    l.prog = p;
                }
                _ => {
                    l.grid = mtt::grid(&a);
                    l.prog = Prog::MmTrainTile;
                }
            }
        }
        if self.mm_tile_gelu {
            for l in list.iter_mut().filter(|l| l.prog == Prog::MmTrainGelu) {
                let a = mm_args_of(l);
                l.grid = mttg::grid(&mg::Args {
                    a: a.a,
                    b: a.b,
                    c: a.c,
                    u: a.bias,
                    m: a.m,
                    n: a.n,
                    k: a.k,
                    flags: a.flags,
                });
                l.prog = Prog::MmTrainTileGelu;
            }
        }
    }

    /// The programs this plan launches on top of [`Plan::programs`]: [`PROGRAMS_FUSED_EXTRA`] with
    /// [`Plan::with_fused_back`], [`PROGRAMS_FUSED_GELU_EXTRA`] with [`Plan::with_fused_gelu`],
    /// [`PROGRAMS_FUSED_BOTH_EXTRA`] with both, none otherwise.
    pub fn fused_programs(&self) -> &'static [Prog] {
        match (self.fused_back, self.fused_gelu) {
            (true, true) => &PROGRAMS_FUSED_BOTH_EXTRA,
            (true, false) => &PROGRAMS_FUSED_EXTRA,
            (false, true) => &PROGRAMS_FUSED_GELU_EXTRA,
            (false, false) => &[],
        }
    }

    /// C-160 P8 (`docs/C-160_P8_ARENA_VRAM.md`): the same plan (programs, fusions, attention, m/v placement, base)
    /// laid out so that **no address depends on the batch**: the token segment lists get room for the worst batch of
    /// this shape (`min(batch·len, vocab)` distinct tokens). Its arena can be made once (in VRAM) and kept for the
    /// whole run: weights, gradient, m and v stay on the board; between steps the CPU writes only
    /// [`Plan::batch_uploads`] (for the plan [`Plan::rebatch`] gives) and reads only [`Plan::step_reads`]. A plan that
    /// is already resident comes back unchanged.
    pub fn resident(self) -> GpuResult<Self> {
        self.token_plan_only("pas-bucati: arena rezidenta nu e inca pe bucati")?;
        if self.tok_cap > 0 {
            return Ok(self);
        }
        let n = self.batch * self.len;
        let s = &self.segs[0];
        let mut inputs = alloc::vec![0u32; n];
        for (k, &d) in s.dst.iter().enumerate() {
            let (a, b) = (s.off[k] as usize, s.off[k + 1] as usize);
            for &r in s.rows.get(a..b).ok_or(bad("pas-aur: segmentele"))? {
                *inputs
                    .get_mut(r as usize)
                    .ok_or(bad("pas-aur: segmentele"))? = d;
            }
        }
        let shared_p = self.layers.len() > 1 && self.layers[1].p == self.layers[0].p;
        let mut p = Self::build_cap(
            self.arch,
            self.batch,
            self.len,
            &inputs,
            self.base,
            shared_p,
            self.mv_ram,
            true,
            self.recompute,
            self.flash,
        )?;
        p.p_prog = self.p_prog;
        p.tiles = self.tiles;
        p.tiles3 = self.tiles3;
        p.fused_back = self.fused_back;
        p.fused_gelu = self.fused_gelu;
        p.fused_gelu_fwd = self.fused_gelu_fwd;
        p.fused_res_fwd = self.fused_res_fwd;
        p.mm_tile = self.mm_tile;
        p.mm_choice = self.mm_choice;
        p.mm_tile_gelu = self.mm_tile_gelu;
        p.colsum_split = self.colsum_split;
        // C-216 (E) b R-4: the rebuilt arena shares `act` again (the three relocations commute).
        if self.act_shared.is_some() {
            p = p.with_act_recompute()?;
        }
        // C-216 (E) b R-4 step 3: and `h1` / `h2` again (a relocation as well; it commutes with the others).
        if self.ln_shared.is_some() {
            p = p.with_ln_recompute()?;
        }
        // C-210 R-8: the rebuilt arena folds its P zones again (before R-3: the two relocations commute).
        if self.folded.is_some() {
            p = p.with_folded_p()?;
        }
        // C-210 R-3: the rebuilt arena takes the two zones out again, with the same guard window.
        match self.dead {
            Some(d) => p.with_dead_zones_out(d.guard),
            None => Ok(p),
        }
    }

    /// True for the plans [`Plan::resident`] gives.
    pub fn is_resident(&self) -> bool {
        self.tok_cap > 0
    }

    /// C-160 P8: the plan of a resident arena for the next batch `inputs` (same shape): **every address the same**,
    /// only the token segment lists (and their count) new. Refuses a plan that is not resident.
    pub fn rebatch(&self, inputs: &[u32]) -> GpuResult<Self> {
        self.token_plan_only("pas-bucati: lotul nou nu e inca pe bucati")?;
        if self.tok_cap == 0 {
            return Err(bad(
                "pas-aur: lotul nou cere un plan rezident (Plan::resident)",
            ));
        }
        let n = self.batch * self.len;
        if inputs.len() != n {
            return Err(bad("pas-aur: lotul nou are alta forma"));
        }
        let st = EmbSegments::tokens(inputs, self.arch.vocab)
            .ok_or(bad("pas-aur: simbol in afara vocabularului"))?;
        if !st.check(n, self.arch.vocab) || st.len() > self.tok_cap {
            return Err(bad("pas-aur: segmentele lotului nou"));
        }
        let mut p = self.clone();
        p.seg_tok.count = st.len();
        p.segs[0] = st;
        Ok(p)
    }

    /// C-160 P8: what the CPU writes between the steps of a resident arena — the batch's inputs and targets and the
    /// three token segment lists (the position lists do not depend on the batch; [`Plan::uploads`] wrote them once).
    /// `inputs` must be this plan's batch ([`Plan::rebatch`]).
    pub fn batch_uploads(&self, inputs: &[u32], targets: &[u32]) -> GpuResult<Vec<(u64, Vec<u8>)>> {
        self.token_plan_only("pas-bucati: urcarile lotului nu sunt inca pe bucati")?;
        if self.tok_cap == 0 {
            return Err(bad(
                "pas-aur: urcarile lotului cer un plan rezident (Plan::resident)",
            ));
        }
        let n = self.batch * self.len;
        if inputs.len() != n
            || targets.len() != n
            || targets.iter().any(|&t| t as usize >= self.arch.vocab)
        {
            return Err(bad("pas-aur: intrarile sau tintele"));
        }
        if EmbSegments::tokens(inputs, self.arch.vocab).as_ref() != Some(&self.segs[0]) {
            return Err(bad("pas-aur: alt lot decat cel al planului"));
        }
        let u = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let s = &self.segs[0];
        Ok(alloc::vec![
            (self.tok, u(inputs)),
            (self.tgt, u(targets)),
            (self.seg_tok.off, u(&s.off)),
            (self.seg_tok.dst, u(&s.dst)),
            (self.seg_tok.rows, u(&s.rows)),
        ])
    }

    /// C-160 P8: what the CPU reads after every step — (address, bytes): the per-row losses and the gradient norm
    /// (`res[0]`). Weights, m and v stay on the board until the run ends (or a save).
    pub fn step_reads(&self) -> [(u64, u64); 2] {
        [
            (self.loss_rows, 4 * (self.batch * self.len) as u64),
            (self.res, 4),
        ]
    }

    /// Order 20:11 step 5 (`docs/C-160_P10_LOT_IN_PARALEL.md`): the batch area this plan uses.
    pub fn batch_area(&self) -> BatchVas {
        BatchVas {
            tok: self.tok,
            tgt: self.tgt,
            seg_tok: self.seg_tok,
            loss_rows: self.loss_rows,
            res: self.res,
        }
    }

    /// Order 20:11 step 5: a **second batch slot** at the end of a resident arena (same sizes as the first: inputs,
    /// targets, token segment lists for the worst batch, per-row losses, `res`). Everything else (weights, gradient,
    /// m, v, activations) stays shared and at the same addresses; slot 0 is the resident plan's own batch area. While
    /// the board runs the step of one slot, the CPU reads the other slot's losses and writes the next batch there.
    /// Refuses a plan that is not resident; a plan that already has two slots comes back unchanged (slot 0's view).
    pub fn with_batch_slots(self) -> GpuResult<Self> {
        self.token_plan_only("pas-bucati: doua locuri de lot nu sunt inca pe bucati")?;
        if self.tok_cap == 0 {
            return Err(bad(
                "pas-aur: doua locuri de lot cer un plan rezident (Plan::resident)",
            ));
        }
        if let Some(s) = self.slots {
            return self.into_slot(s, 0);
        }
        let n = self.batch * self.len;
        let first = self.batch_area();
        let mut b = Bump(self.end);
        let (tok, tgt) = (b.alloc(n), b.alloc(n));
        let seg_tok = SegVas {
            off: b.alloc(self.tok_cap + 1),
            dst: b.alloc(self.tok_cap),
            rows: b.alloc(n),
            count: first.seg_tok.count,
        };
        let second = BatchVas {
            tok,
            tgt,
            seg_tok,
            loss_rows: b.alloc(n),
            res: b.alloc(64),
        };
        let mut p = self;
        p.end = b.0;
        p.slots = Some([first, second]);
        Ok(p)
    }

    /// C-198 step 1.9 (`docs/C-198_1.9_BUCATI_PRIN_RAM.md`): [`Plan::with_batch_slots`] for a resident **patch** plan
    /// ([`Plan::new_patches_resident`], [`Plan::new_patches_resident_tiles3`]) — the second slot holds the windows
    /// (inputs and targets in one area, so `tgt` = `tok`), the patch token lists for the worst batch, the per-row losses
    /// and `res`. Then [`Plan::slot`], [`Plan::rebatch_patches`], [`Plan::slot_uploads`] as usual. Refuses a token plan
    /// and a plan that is not resident; a plan that already has two slots comes back unchanged (slot 0's view).
    /// SIMULARE only (T485).
    pub fn with_batch_slots_patches(self) -> GpuResult<Self> {
        if self.patch_k == 0 || self.tok_cap == 0 {
            return Err(bad(
                "pas-bucati: doua locuri de lot cer un plan rezident pe bucati (Plan::new_patches_resident)",
            ));
        }
        if let Some(s) = self.slots {
            return self.into_slot(s, 0);
        }
        let n = self.batch * self.len;
        let first = self.batch_area();
        let mut b = Bump(self.end);
        let tok = b.alloc(self.batch * (self.len + 1) * self.patch_k);
        let second = BatchVas {
            tok,
            tgt: tok,
            seg_tok: SegVas {
                off: b.alloc(self.tok_cap + 1),
                dst: b.alloc(self.tok_cap),
                rows: b.alloc(n * self.patch_k),
                count: first.seg_tok.count,
            },
            loss_rows: b.alloc(n),
            res: b.alloc(64),
        };
        let mut p = self;
        p.end = b.0;
        p.slots = Some([first, second]);
        Ok(p)
    }

    /// Order 20:11 step 5: how many batch slots the arena has (1, or 2 after [`Plan::with_batch_slots`]).
    pub fn batch_slots(&self) -> usize {
        if self.slots.is_some() { 2 } else { 1 }
    }

    /// Order 20:11 step 5: the plan that uses batch slot `k` (0 or 1) — the same programs and launches, only the batch
    /// addresses differ. Then [`Plan::rebatch`] / [`Plan::batch_uploads`] / [`Plan::step_reads`] as usual.
    pub fn slot(&self, k: usize) -> GpuResult<Self> {
        let s = self
            .slots
            .ok_or(bad("pas-aur: planul are un singur loc de lot"))?;
        self.clone().into_slot(s, k)
    }

    fn into_slot(mut self, s: [BatchVas; 2], k: usize) -> GpuResult<Self> {
        let a = *s.get(k).ok_or(bad("pas-aur: locul de lot e 0 sau 1"))?;
        self.tok = a.tok;
        self.tgt = a.tgt;
        self.seg_tok = SegVas {
            count: self.seg_tok.count,
            ..a.seg_tok
        };
        self.loss_rows = a.loss_rows;
        self.res = a.res;
        Ok(self)
    }

    /// Order 20:11 step 5: what the CPU writes once for a batch slot that [`Plan::uploads`] did not cover (slot 1):
    /// `res = [0, 1]` (for the mixed step add [`Plan::mixed_uploads`] of the same slot's plan).
    pub fn slot_uploads(&self) -> Vec<(u64, Vec<u8>)> {
        let b: Vec<u8> = [0.0f32, 1.0].iter().flat_map(|x| x.to_le_bytes()).collect();
        alloc::vec![(self.res, b)]
    }

    /// C-160 P8: bytes over the PCIe link, for the report — the resident arena against the path of os-380 (a new
    /// plan every step, everything uploaded, weights and m, v read back every step).
    pub fn traffic(&self) -> Traffic {
        let n = (self.batch * self.len) as u64;
        let p = 4 * self.n_params as u64;
        let tensors = if self.mv_ram { 2 } else { 4 };
        let cap = if self.tok_cap > 0 {
            self.tok_cap
        } else {
            self.segs[0].len()
        } as u64;
        // C-183 G2 step (c): a patch plan uploads its windows (inputs and targets at once) and lists a row once per
        // occurrence (K per row).
        let (batch_bytes, list_rows) = if self.patch_k > 0 {
            let k = self.patch_k as u64;
            (4 * self.batch as u64 * (self.len as u64 + 1) * k, n * k)
        } else {
            (8 * n, n)
        };
        let tok_lists = 4 * (cap + 1 + cap + list_rows);
        let pos = &self.segs[1];
        let pos_lists = 4 * (pos.off.len() + pos.dst.len() + pos.rows.len()) as u64;
        let once_up = tensors * p + batch_bytes + tok_lists + pos_lists + 8;
        let step_up = batch_bytes + tok_lists;
        let step_down = 4 * n + 4;
        let read_state = if self.mv_ram { p } else { 3 * p };
        Traffic {
            once_up,
            step_up,
            step_down,
            final_down: read_state,
            today_step_up: once_up,
            today_step_down: read_state + step_down,
        }
    }

    /// Bytes of board memory the arena needs (from `base`).
    pub fn bytes(&self) -> u64 {
        self.end - self.base + self.scratch_bytes()
    }

    /// The board address of tensor `i` of the weights (`base` = [`Plan::w`]) or of the gradients ([`Plan::g`]).
    pub fn t(&self, base: u64, i: usize) -> u64 {
        base + 4 * self.off[i] as u64
    }

    /// Index of tensor `k` of layer `l` (12 per layer, after the two tables).
    pub fn li(l: usize, k: usize) -> usize {
        2 + train::PER_LAYER * l + k
    }

    /// What the CPU writes **once**, before step 1: (address, bytes). The initial weights (flat), zeros for the
    /// gradients (the rows of `emb_pozitie`'s gradient past the text length are never written and must stay 0) and
    /// for m, v, the inputs and targets, the two segment lists, and `res = [0, 1]` (the `sgd` factor).
    pub fn uploads(
        &self,
        params: &[Vec<f32>],
        inputs: &[u32],
        targets: &[u32],
    ) -> GpuResult<Vec<(u64, Vec<u8>)>> {
        self.token_plan_only("pas-bucati: planul pe bucati urca prin Plan::uploads_patches")?;
        self.arch.check_params(params)?;
        let n = self.batch * self.len;
        if inputs.len() != n
            || targets.len() != n
            || targets.iter().any(|&t| t as usize >= self.arch.vocab)
        {
            return Err(bad("pas-aur: intrarile sau tintele"));
        }
        if EmbSegments::tokens(inputs, self.arch.vocab).as_ref() != Some(&self.segs[0]) {
            return Err(bad("pas-aur: alt lot decat cel al planului"));
        }
        let f =
            |v: &mut dyn Iterator<Item = f32>| v.flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let u = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let zeros = alloc::vec![0u8; 4 * self.n_params];
        let mut out = alloc::vec![
            (self.w, f(&mut params.iter().flatten().copied())),
            (self.g, zeros.clone()),
        ];
        // C-157: a `_mv_ram` plan has no m, v on the board (`adam_ram::RamMv::uploads` zeroes them in RAM).
        if !self.mv_ram {
            out.push((self.m, zeros.clone()));
            out.push((self.v, zeros));
        }
        out.push((self.tok, u(inputs)));
        out.push((self.tgt, u(targets)));
        for (s, vas) in self.segs.iter().zip([self.seg_tok, self.seg_pos]) {
            out.push((vas.off, u(&s.off)));
            out.push((vas.dst, u(&s.dst)));
            out.push((vas.rows, u(&s.rows)));
        }
        out.push((self.res, f(&mut [0.0f32, 1.0].into_iter())));
        Ok(out)
    }

    /// The launches of step `step` (1, 2, …) of `recipe`, in order. `opt` = the recipe's AdamW (its scalars for
    /// `step`; unused at `sgd`). Every tensor stays on the board; nothing is read in the middle of a step.
    pub fn step(&self, recipe: Recipe, opt: &AdamW, step: u32) -> GpuResult<Vec<Launch>> {
        if step == 0 {
            return Err(bad("pas-aur: pasii incep de la 1"));
        }
        if self.mv_ram && recipe == Recipe::AdamW513 {
            return Err(bad("pas-aur: m, v sunt in RAM (step_until_opt + adam_ram)"));
        }
        let mut out = Vec::with_capacity(32 * self.arch.layers + 16);
        self.forward_backward(&mut out, 1.0)?;
        self.optimize(&mut out, recipe, opt, step, None)?;
        self.tile_mm(&mut out);
        self.split_colsum(out)
    }

    /// C-157 (`docs/C-157_ADAM_RAM.md`): the launches of step `step` of `adamw_513` **up to** the optimizer step (the
    /// forward and backward passes and the two norm launches: every launch of [`Plan::step`] but the last), and the
    /// optimizer step's arguments over the whole flat buffers with `m`, `v` left 0 — [`crate::adam_ram::RamMv`] splits
    /// them into one launch per layer on its staging buffers. Works on every plan (on one with m, v on the board it is
    /// exactly [`Plan::step`] without its last launch).
    pub fn step_until_opt(&self, opt: &AdamW, step: u32) -> GpuResult<(Vec<Launch>, os::Args)> {
        if step == 0 {
            return Err(bad("pas-aur: pasii incep de la 1"));
        }
        let mut out = Vec::with_capacity(32 * self.arch.layers + 16);
        self.forward_backward(&mut out, 1.0)?;
        let mut a = self.opt_args(&mut out, Recipe::AdamW513, opt, step, None)?;
        a.m = 0;
        a.v = 0;
        self.tile_mm(&mut out);
        Ok((self.split_colsum(out)?, a))
    }

    /// C-170 G3 (b) (`docs/C-170_G3_ADUNAREA_LOTURILOR.md`): the forward and backward launches of [`Plan::step`]
    /// alone — no norm, no optimizer — with d(logits) multiplied by `loss_scale` (1.0 = exactly the first part of
    /// `step`). The gradients land at [`Plan::g`]; [`crate::grad_accum`] points `g` elsewhere for the first micro-batch.
    pub fn grads_only(&self, loss_scale: f32) -> GpuResult<Vec<Launch>> {
        if !loss_scale.is_finite() || loss_scale <= 0.0 {
            return Err(bad("pas-aur: factorul pierderii"));
        }
        let mut out = Vec::with_capacity(32 * self.arch.layers + 16);
        self.forward_backward(&mut out, loss_scale)?;
        self.tile_mm(&mut out);
        self.split_colsum(out)
    }

    /// C-170 G3 (b): the optimizer launches of [`Plan::step`] alone (at `adamw_513` the two norm launches and the
    /// step; at `sgd` the step), on the gradients at [`Plan::g`]. `grads_only(1.0)` followed by this = `step`.
    pub fn opt_only(&self, recipe: Recipe, opt: &AdamW, step: u32) -> GpuResult<Vec<Launch>> {
        if step == 0 {
            return Err(bad("pas-aur: pasii incep de la 1"));
        }
        if self.mv_ram && recipe == Recipe::AdamW513 {
            return Err(bad("pas-aur: m, v sunt in RAM (step_until_opt + adam_ram)"));
        }
        let mut out = Vec::with_capacity(4);
        self.optimize(&mut out, recipe, opt, step, None)?;
        self.tile_mm(&mut out);
        self.split_colsum(out)
    }

    /// C-170 G3 (b): one `vadd` launch, `o[i] = a[i] + b[i]` for `n` f32 (`o` may be `a` or `b`: one thread per
    /// element reads both inputs before it writes).
    pub fn vadd_launch(
        (a, b, o): (u64, u64, u64),
        n: usize,
        tag: &'static str,
    ) -> GpuResult<Launch> {
        if n == 0 || n > u32::MAX as usize || a == 0 || b == 0 || o == 0 {
            return Err(bad("pas-aur: vadd: marimea sau adresele"));
        }
        let mut out = Vec::with_capacity(1);
        Self::vadd(&mut out, (a, b, o), n, tag, None)?;
        out.pop().ok_or(bad("pas-aur: vadd"))
    }

    /// Launches per step: 31 per layer + 13 at `adamw_513` (11 at `sgd`).
    pub fn launches_per_step(&self, recipe: Recipe) -> usize {
        // `with_fused_back`: the two backward `vadd` of each layer are gone; `with_fused_gelu`: the backward
        // `gelu_tr` too.
        (31 - if self.fused_back { 2 } else { 0 } - if self.fused_gelu { 1 } else { 0 })
            * self.arch.layers
            + self.p_relaunches()
            + self.recompute_launches()
            + self.act_recompute_launches()
            + self.ln_recompute_launches()
            + self.colsum_split_extra()
            + if recipe == Recipe::AdamW513 { 13 } else { 11 }
    }

    #[allow(clippy::too_many_arguments)]
    fn mm(
        out: &mut Vec<Launch>,
        (a, b, c, bias): (u64, u64, u64, u64),
        (m, n, k): (usize, usize, usize),
        flags: u32,
        tag: &'static str,
        layer: Option<usize>,
    ) -> GpuResult<()> {
        let x = mm::Args {
            a,
            b,
            c,
            bias,
            m: m as u32,
            n: n as u32,
            k: k as u32,
            flags: flags | if bias != 0 { mm::BIAS } else { 0 },
        };
        out.push(launch(
            Prog::MmTrain,
            x.cbuf().as_ref().map(|b| &b[..]),
            x.grid(),
            tag,
            layer,
        )?);
        Ok(())
    }

    fn vadd(
        out: &mut Vec<Launch>,
        (a, b, o): (u64, u64, u64),
        n: usize,
        tag: &'static str,
        layer: Option<usize>,
    ) -> GpuResult<()> {
        let cb = kronos_layer::cbuf(&[a, b, o], &[n as u32]);
        out.push(launch(
            Prog::Vadd,
            Some(&cb[..0x44]),
            [(n as u32).div_ceil(256), 1, 1],
            tag,
            layer,
        )?);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn ln_fwd(
        out: &mut Vec<Launch>,
        s: &LnSaved,
        gamma: u64,
        beta: u64,
        y: u64,
        rows: usize,
        c: usize,
        tag: &'static str,
        layer: Option<usize>,
    ) -> GpuResult<()> {
        let a = lf::Args {
            x: s.x,
            gamma,
            beta,
            y,
            mean: s.mean,
            rstd: s.rstd,
            rows: rows as u32,
            c: c as u32,
            eps: train::LN_EPS as f32,
        };
        out.push(launch(
            Prog::LnFwd,
            a.cbuf().as_ref().map(|b| &b[..]),
            a.grid(),
            tag,
            layer,
        )?);
        Ok(())
    }

    /// LayerNorm backward: dx (`ln_back`), then dγ, dβ (`colsum`, LayerNorm mode).
    #[allow(clippy::too_many_arguments)]
    fn ln_back(
        out: &mut Vec<Launch>,
        s: &LnSaved,
        (dy, gamma, dx, dg, db): (u64, u64, u64, u64, u64),
        rows: usize,
        c: usize,
        tags: [&'static str; 2],
        layer: Option<usize>,
    ) -> GpuResult<()> {
        let a = lb::Args {
            x: s.x,
            dy,
            gamma,
            mean: s.mean,
            rstd: s.rstd,
            dx,
            rows: rows as u32,
            c: c as u32,
        };
        out.push(launch(
            Prog::LnBack,
            a.cbuf().as_ref().map(|b| &b[..]),
            a.grid(),
            tags[0],
            layer,
        )?);
        let k = cs::Args {
            dy,
            x: s.x,
            mean: s.mean,
            rstd: s.rstd,
            s0: dg,
            s1: db,
            rows: rows as u32,
            c: c as u32,
            mode: cs::Mode::LayerNorm,
        };
        out.push(launch(
            Prog::Colsum,
            k.cbuf().as_ref().map(|b| &b[..]),
            k.grid(),
            tags[1],
            layer,
        )?);
        Ok(())
    }

    /// [`Plan::ln_back`] with the residual path's gradient `dres` added by the same launch (`ln_back_res`), then dγ,
    /// dβ (`colsum`, unchanged: it reads `dy`, not `dx`).
    #[allow(clippy::too_many_arguments)]
    fn ln_back_res(
        out: &mut Vec<Launch>,
        s: &LnSaved,
        (dy, gamma, dx, dg, db, dres): (u64, u64, u64, u64, u64, u64),
        rows: usize,
        c: usize,
        tags: [&'static str; 2],
        layer: Option<usize>,
    ) -> GpuResult<()> {
        let a = lbr::Args {
            x: s.x,
            dy,
            gamma,
            mean: s.mean,
            rstd: s.rstd,
            dx,
            dres,
            rows: rows as u32,
            c: c as u32,
        };
        out.push(launch(
            Prog::LnBackRes,
            a.cbuf().as_ref().map(|b| &b[..]),
            a.grid(),
            tags[0],
            layer,
        )?);
        let k = cs::Args {
            dy,
            x: s.x,
            mean: s.mean,
            rstd: s.rstd,
            s0: dg,
            s1: db,
            rows: rows as u32,
            c: c as u32,
            mode: cs::Mode::LayerNorm,
        };
        out.push(launch(
            Prog::Colsum,
            k.cbuf().as_ref().map(|b| &b[..]),
            k.grid(),
            tags[1],
            layer,
        )?);
        Ok(())
    }

    fn bias_grad(
        out: &mut Vec<Launch>,
        (dy, db): (u64, u64),
        rows: usize,
        c: usize,
        tag: &'static str,
        layer: Option<usize>,
    ) -> GpuResult<()> {
        let k = cs::Args {
            dy,
            x: 0,
            mean: 0,
            rstd: 0,
            s0: db,
            s1: 0,
            rows: rows as u32,
            c: c as u32,
            mode: cs::Mode::Bias,
        };
        out.push(launch(
            Prog::Colsum,
            k.cbuf().as_ref().map(|b| &b[..]),
            k.grid(),
            tag,
            layer,
        )?);
        Ok(())
    }

    fn gelu(
        out: &mut Vec<Launch>,
        (u, g, y): (u64, u64, u64),
        n: usize,
        mode: gt::Mode,
        tag: &'static str,
        layer: Option<usize>,
    ) -> GpuResult<()> {
        let a = gt::Args {
            u,
            g,
            y,
            n: n as u32,
            mode,
        };
        out.push(launch(
            Prog::GeluTr,
            a.cbuf().as_ref().map(|b| &b[..]),
            a.grid(),
            tag,
            layer,
        )?);
        Ok(())
    }

    /// Forward + loss + backward: every gradient ends up in `g` (the same order as T165).
    /// `loss_scale` multiplies d(logits) (1 = plain F32 step; S at the mixed step, see [`Plan::step_mixed`]).
    /// The forward pass of layer `l`; `rc` = the backward pass's re-run (order 20:11 step 4): the same launches, tagged
    /// `recalcul:*`, up to GELU (`proj` and residual 2 write `x_out`, which is kept).
    fn layer_forward(&self, out: &mut Vec<Launch>, l: usize, rc: bool) -> GpuResult<()> {
        let tag = |rc: bool, a: &'static str, b: &'static str| if rc { b } else { a };
        let ar = self.arch;
        let (bsz, tl) = (self.batch, self.len);
        let (cc, h) = (ar.n_emb, ar.heads);
        let n = bsz * tl;
        let f = 4 * cc;
        let scale = ab::Args::scale_for((cc / h) as u32);
        let w = self.w;
        let wt = |k: usize| self.t(w, Self::li(l, k));
        let (xin, xmid, xout) = (self.xs[2 * l], self.xs[2 * l + 1], self.xs[2 * l + 2]);
        let wl = self.layers[l];
        let tmp = self.dtmp;
        let ly = Some(l);
        Self::ln_fwd(
            out,
            &wl.ln1,
            wt(0),
            wt(1),
            wl.h1,
            n,
            cc,
            tag(rc, "inainte:ln1", "recalcul:ln1"),
            ly,
        )?;
        Self::mm(
            out,
            (wl.h1, wt(2), wl.qkv, wt(3)),
            (n, 3 * cc, cc),
            mm::TB,
            tag(rc, "inainte:qkv", "recalcul:qkv"),
            ly,
        )?;
        let a = af::Args {
            qkv: wl.qkv,
            p: wl.p,
            att: wl.att,
            batch: bsz as u32,
            t: tl as u32,
            c: cc as u32,
            heads: h as u32,
            scale,
        };
        let fwd = if self.tiles3 {
            Prog::AttnFwdTile3
        } else if self.tiles {
            Prog::AttnFwdTile2
        } else {
            Prog::AttnFwd
        };
        out.push(launch(
            fwd,
            a.cbuf().as_ref().map(|b| &b[..]),
            attn_fwd_grid(fwd, &a),
            tag(rc, "inainte:atentia", "recalcul:atentia"),
            ly,
        )?);
        Self::mm(
            out,
            (wl.att, wt(4), tmp, wt(5)),
            (n, cc, cc),
            mm::TB,
            tag(rc, "inainte:out", "recalcul:out"),
            ly,
        )?;
        Self::vadd(
            out,
            (xin, tmp, xmid),
            n * cc,
            tag(rc, "inainte:rezidual1", "recalcul:rezidual1"),
            ly,
        )?;
        Self::ln_fwd(
            out,
            &wl.ln2,
            wt(6),
            wt(7),
            wl.h2,
            n,
            cc,
            tag(rc, "inainte:ln2", "recalcul:ln2"),
            ly,
        )?;
        Self::mm(
            out,
            (wl.h2, wt(8), wl.u, wt(9)),
            (n, f, cc),
            mm::TB,
            tag(rc, "inainte:fc", "recalcul:fc"),
            ly,
        )?;
        Self::gelu(
            out,
            (wl.u, 0, wl.act),
            n * f,
            gt::Mode::Forward,
            tag(rc, "inainte:gelu", "recalcul:gelu"),
            ly,
        )?;
        if rc {
            return Ok(());
        }
        Self::mm(
            out,
            (wl.act, wt(10), tmp, wt(11)),
            (n, cc, f),
            mm::TB,
            "inainte:proj",
            ly,
        )?;
        Self::vadd(out, (xmid, tmp, xout), n * cc, "inainte:rezidual2", ly)?;
        Ok(())
    }

    fn forward_backward(&self, out: &mut Vec<Launch>, loss_scale: f32) -> GpuResult<()> {
        if self.flash {
            // C-173 F-d: today's attention would write P [B, H, T, T] into a log-sum-exp buffer [B, H, T]; a flash
            // plan's list comes only from `step_mixed_flash` (its attention rewritten by `flash_step::finish_flash`)
            return Err(bad(
                "pas-flash: planul FlashAttention merge doar prin step_mixed_flash + flash_step::finish_flash",
            ));
        }
        self.forward_backward_any(out, loss_scale)
    }

    /// [`Plan::forward_backward`] without the flash refusal: on a flash plan the attention launches name lse where P
    /// was — only [`Plan::step_mixed_flash`] calls it that way, and it refuses to hand out such a list unless every
    /// attention launch is on the tensor-core programs `flash_step::finish_flash` rewrites.
    fn forward_backward_any(&self, out: &mut Vec<Launch>, loss_scale: f32) -> GpuResult<()> {
        let ar = self.arch;
        let (bsz, tl) = (self.batch, self.len);
        let (cc, v, h) = (ar.n_emb, ar.vocab, ar.heads);
        let n = bsz * tl;
        let f = 4 * cc;
        let scale = ab::Args::scale_for((cc / h) as u32);
        let (w, g) = (self.w, self.g);
        let lnf_i = 2 + train::PER_LAYER * ar.layers;

        // ---- forward
        if self.patch_k > 0 {
            // C-183 G2: the patch phase's input, the mean of the K embeddings of every input patch + the position.
            let a = efk::Args {
                tok: self.tok,
                emb: self.t(w, 0),
                pos: self.t(w, 1),
                x: self.xs[0],
                batch: bsz as u32,
                c: cc as u32,
                n: tl as u32,
                k: self.patch_k as u32,
            };
            out.push(launch(
                Prog::EmbFwdK,
                a.cbuf().as_ref().map(|b| &b[..]),
                a.grid(),
                "inainte:incorporari",
                None,
            )?);
        } else {
            let a = ef::Args {
                tok: self.tok,
                emb: self.t(w, 0),
                pos: self.t(w, 1),
                x: self.xs[0],
                batch: bsz as u32,
                c: cc as u32,
                t: tl as u32,
            };
            out.push(launch(
                Prog::EmbFwd,
                a.cbuf().as_ref().map(|b| &b[..]),
                a.grid(),
                "inainte:incorporari",
                None,
            )?);
        }
        for l in 0..ar.layers {
            self.layer_forward(out, l, false)?;
        }
        let lnf = self.lnf;
        Self::ln_fwd(
            out,
            &lnf,
            self.t(w, lnf_i),
            self.t(w, lnf_i + 1),
            self.hf,
            n,
            cc,
            "inainte:ln-final",
            None,
        )?;
        // The tied head: logits = hf · embᵀ (no bias).
        Self::mm(
            out,
            (self.hf, self.t(w, 0), self.logits, 0),
            (n, v, cc),
            mm::TB,
            "inainte:logit",
            None,
        )?;

        // ---- loss + d(logits) = (softmax − onehot) / N
        if self.patch_k > 0 {
            // C-183 G2: K targets per row (the next patch of the same window): d = (softmax − count/K) / N.
            let a = xek::Args {
                logits: self.logits,
                windows: self.tok,
                dlogits: self.dlogits,
                loss: self.loss_rows,
                batch: bsz as u32,
                n: tl as u32,
                v: v as u32,
                k: self.patch_k as u32,
                scale: loss_scale / n as f32,
            };
            out.push(launch(
                Prog::XentK,
                a.cbuf().as_ref().map(|b| &b[..]),
                a.grid(),
                "eroarea",
                None,
            )?);
        } else {
            let a = xe::Args {
                logits: self.logits,
                targets: self.tgt,
                dlogits: self.dlogits,
                loss: self.loss_rows,
                rows: n as u32,
                v: v as u32,
                scale: loss_scale / n as f32,
            };
            out.push(launch(
                Prog::Xent,
                a.cbuf().as_ref().map(|b| &b[..]),
                a.grid(),
                "eroarea",
                None,
            )?);
        }

        // ---- backward
        // The head's dW = dlogitsᵀ·hf goes straight into emb_token's gradient (emb_back adds the scatter on top).
        Self::mm(
            out,
            (self.dlogits, self.hf, self.t(g, 0), 0),
            (v, cc, n),
            mm::TA,
            "inapoi:cap-dW",
            None,
        )?;
        Self::mm(
            out,
            (self.dlogits, self.t(w, 0), self.dtmp, 0),
            (n, cc, v),
            0,
            "inapoi:cap-dX",
            None,
        )?;
        let cur = 0;
        Self::ln_back(
            out,
            &lnf,
            (
                self.dtmp,
                self.t(w, lnf_i),
                self.dx[cur],
                self.t(g, lnf_i),
                self.t(g, lnf_i + 1),
            ),
            n,
            cc,
            ["inapoi:ln-final-dx", "inapoi:ln-final-dgamma"],
            None,
        )?;
        for l in (0..ar.layers).rev() {
            let wt = |k: usize| self.t(w, Self::li(l, k));
            let gt_ = |k: usize| self.t(g, Self::li(l, k));
            let wl = self.layers[l];
            let (dx, dtmp, dwide, dwide2, dqkv, ds) = (
                self.dx[cur],
                self.dtmp,
                self.dwide,
                self.dwide2,
                self.dqkv,
                self.ds,
            );
            let dx2 = self.dx[1 - cur];
            let ly = Some(l);
            if self.recomputed(l) {
                // A later layer's forward pass overwrote this layer's buffers: re-run its forward pass (same bits).
                self.layer_forward(out, l, true)?;
            }
            if self.ln_recomputed(l) {
                // C-216 (E) b R-4 step 3: a later layer's forward pass overwrote the shared `h2` / `h1`: rebuild this
                // layer's from the kept LayerNorm inputs (`ln_fwd`, the forward arguments; μ, 1/σ rewritten with the
                // same bits).
                Self::ln_fwd(
                    out,
                    &wl.ln2,
                    wt(6),
                    wt(7),
                    wl.h2,
                    n,
                    cc,
                    TAG_LN2_RECOMPUTE,
                    ly,
                )?;
                Self::ln_fwd(
                    out,
                    &wl.ln1,
                    wt(0),
                    wt(1),
                    wl.h1,
                    n,
                    cc,
                    TAG_LN1_RECOMPUTE,
                    ly,
                )?;
            }
            if self.act_recomputed(l) {
                // C-216 (E) b R-4: a later layer's forward pass overwrote the shared `act`: rebuild this layer's from
                // its kept `u` (`gelu_tr` mode 0 = the GELU tail of the forward "fc", same bits: T540 / T542).
                Self::gelu(
                    out,
                    (wl.u, 0, wl.act),
                    n * f,
                    gt::Mode::Forward,
                    TAG_ACT_RECOMPUTE,
                    ly,
                )?;
            }
            // MLP: x = x_mid + proj(gelu(fc(LN2(x_mid))))
            if self.fused_gelu {
                // dwide2 = GELU'(u) ⊙ (dx · W_proj), in one launch (`mm_train_gelu`).
                let a = mg::Args {
                    a: dx,
                    b: wt(10),
                    c: dwide2,
                    u: wl.u,
                    m: n as u32,
                    n: f as u32,
                    k: cc as u32,
                    flags: 0,
                };
                out.push(launch(
                    Prog::MmTrainGelu,
                    a.cbuf().as_ref().map(|b| &b[..]),
                    a.grid(),
                    "inapoi:proj-dX+gelu",
                    ly,
                )?);
            } else {
                Self::mm(
                    out,
                    (dx, wt(10), dwide, 0),
                    (n, f, cc),
                    0,
                    "inapoi:proj-dX",
                    ly,
                )?;
            }
            Self::mm(
                out,
                (dx, wl.act, gt_(10), 0),
                (cc, f, n),
                mm::TA,
                "inapoi:proj-dW",
                ly,
            )?;
            Self::bias_grad(out, (dx, gt_(11)), n, cc, "inapoi:proj-db", ly)?;
            if !self.fused_gelu {
                Self::gelu(
                    out,
                    (wl.u, dwide, dwide2),
                    n * f,
                    gt::Mode::Backward,
                    "inapoi:gelu",
                    ly,
                )?;
            }
            Self::mm(
                out,
                (dwide2, wt(8), dtmp, 0),
                (n, cc, f),
                0,
                "inapoi:fc-dX",
                ly,
            )?;
            Self::mm(
                out,
                (dwide2, wl.h2, gt_(8), 0),
                (f, cc, n),
                mm::TA,
                "inapoi:fc-dW",
                ly,
            )?;
            Self::bias_grad(out, (dwide2, gt_(9)), n, f, "inapoi:fc-db", ly)?;
            if self.fused_back {
                // dx2 = dx + d(x_mid) through LN2, in one launch (`ln_back_res`).
                Self::ln_back_res(
                    out,
                    &wl.ln2,
                    (dtmp, wt(6), dx2, gt_(6), gt_(7), dx),
                    n,
                    cc,
                    ["inapoi:ln2-dx+rezidual", "inapoi:ln2-dgamma"],
                    ly,
                )?;
            } else {
                Self::ln_back(
                    out,
                    &wl.ln2,
                    (dtmp, wt(6), dx2, gt_(6), gt_(7)),
                    n,
                    cc,
                    ["inapoi:ln2-dx", "inapoi:ln2-dgamma"],
                    ly,
                )?;
                Self::vadd(out, (dx, dx2, dx2), n * cc, "inapoi:rezidual-ln2", ly)?; // dx += d(x_mid) through LN2
            }
            // Attention: x_mid = x_in + out(attn(in(LN1(x_in))))
            Self::mm(
                out,
                (dx2, wt(4), dtmp, 0),
                (n, cc, cc),
                0,
                "inapoi:out-dX",
                ly,
            )?;
            Self::mm(
                out,
                (dx2, wl.att, gt_(4), 0),
                (cc, cc, n),
                mm::TA,
                "inapoi:out-dW",
                ly,
            )?;
            Self::bias_grad(out, (dx2, gt_(5)), n, cc, "inapoi:out-db", ly)?;
            if self.p_relaunch_at(l) {
                // A later layer's forward pass overwrote this layer's P: rebuild it, bit for bit (same program, same
                // qkv; att is rewritten with its own bits).
                let a = af::Args {
                    qkv: wl.qkv,
                    p: wl.p,
                    att: wl.att,
                    batch: bsz as u32,
                    t: tl as u32,
                    c: cc as u32,
                    heads: h as u32,
                    scale,
                };
                // `attn_p::Args` = `attn_fwd::Args`: the same cbuf and grid either way.
                out.push(launch(
                    self.p_prog,
                    a.cbuf().as_ref().map(|b| &b[..]),
                    attn_fwd_grid(self.p_prog, &a),
                    "inapoi:atentia-P",
                    ly,
                )?);
            }
            for (mode, tag) in [
                (ab::Mode::Rows, "inapoi:atentia-dS"),
                (ab::Mode::Columns, "inapoi:atentia-dqkv"),
            ] {
                let a = ab::Args {
                    qkv: wl.qkv,
                    p: wl.p,
                    dout: dtmp,
                    ds,
                    dqkv,
                    batch: bsz as u32,
                    t: tl as u32,
                    c: cc as u32,
                    heads: h as u32,
                    scale,
                    mode,
                };
                let (prog, grid) = match (self.tiles, mode) {
                    (false, _) => (Prog::AttnBack, a.grid()),
                    (true, ab::Mode::Rows) if self.tiles3 => {
                        (Prog::AttnBackTile0_3, abt03::grid(&a))
                    }
                    (true, ab::Mode::Columns) if self.tiles3 => {
                        (Prog::AttnBackTile3, abt3::grid(&a))
                    }
                    (true, ab::Mode::Rows) => (Prog::AttnBackTile0_2, abt02::grid(&a)),
                    (true, ab::Mode::Columns) => (Prog::AttnBackTile2, abt2::grid(&a)),
                };
                out.push(launch(
                    prog,
                    a.cbuf().as_ref().map(|b| &b[..]),
                    grid,
                    tag,
                    ly,
                )?);
            }
            Self::mm(
                out,
                (dqkv, wt(2), dtmp, 0),
                (n, cc, 3 * cc),
                0,
                "inapoi:qkv-dX",
                ly,
            )?;
            Self::mm(
                out,
                (dqkv, wl.h1, gt_(2), 0),
                (3 * cc, cc, n),
                mm::TA,
                "inapoi:qkv-dW",
                ly,
            )?;
            Self::bias_grad(out, (dqkv, gt_(3)), n, 3 * cc, "inapoi:qkv-db", ly)?;
            if self.fused_back {
                // dx = dx2 + d(x_in) through LN1, in one launch (`ln_back_res`).
                Self::ln_back_res(
                    out,
                    &wl.ln1,
                    (dtmp, wt(0), dx, gt_(0), gt_(1), dx2),
                    n,
                    cc,
                    ["inapoi:ln1-dx+rezidual", "inapoi:ln1-dgamma"],
                    ly,
                )?;
            } else {
                Self::ln_back(
                    out,
                    &wl.ln1,
                    (dtmp, wt(0), dx, gt_(0), gt_(1)),
                    n,
                    cc,
                    ["inapoi:ln1-dx", "inapoi:ln1-dgamma"],
                    ly,
                )?;
                Self::vadd(out, (dx2, dx, dx), n * cc, "inapoi:rezidual-ln1", ly)?; // dx += d(x_in) through LN1
            }
        }
        // Embeddings: positions (write), then tokens (add onto the head's dW).
        let dx = self.dx[cur];
        for (seg, base, mode, tag) in [
            (
                self.seg_pos,
                self.t(g, 1),
                eb::Mode::Write,
                "inapoi:pozitii",
            ),
            (
                self.seg_tok,
                self.t(g, 0),
                eb::Mode::Add,
                "inapoi:simboluri",
            ),
        ] {
            if self.patch_k > 0 && mode == eb::Mode::Add {
                // C-183 G2: the token lists hold a row once per occurrence; the sum times 1/K.
                let a = ebk::Args {
                    dx,
                    off: seg.off,
                    dst: seg.dst,
                    rows: seg.rows,
                    g: base,
                    segments: seg.count as u32,
                    c: cc as u32,
                    mode,
                    scale: 1.0 / self.patch_k as f32,
                };
                out.push(launch(
                    Prog::EmbBackK,
                    a.cbuf().as_ref().map(|b| &b[..]),
                    a.grid(),
                    tag,
                    None,
                )?);
                continue;
            }
            let a = eb::Args {
                dx,
                off: seg.off,
                dst: seg.dst,
                rows: seg.rows,
                g: base,
                segments: seg.count as u32,
                c: cc as u32,
                mode,
            };
            out.push(launch(
                Prog::EmbBack,
                a.cbuf().as_ref().map(|b| &b[..]),
                a.grid(),
                tag,
                None,
            )?);
        }
        Ok(())
    }

    /// Norm + clipping (`adamw_513`) or the factor 1 (`sgd`, already in `res[1]`), then the optimizer.
    fn optimize(
        &self,
        out: &mut Vec<Launch>,
        recipe: Recipe,
        opt: &AdamW,
        step: u32,
        loss_scale: Option<f32>,
    ) -> GpuResult<()> {
        let a = self.opt_args(out, recipe, opt, step, loss_scale)?;
        out.push(launch(
            Prog::OptStep,
            a.cbuf().as_ref().map(|b| &b[..]),
            a.grid(),
            "opt:pas",
            None,
        )?);
        Ok(())
    }

    /// The launches of the optimizer before its step (the norm, the mixed step's 1/S) pushed to `out`; returns the
    /// step's arguments.
    fn opt_args(
        &self,
        out: &mut Vec<Launch>,
        recipe: Recipe,
        opt: &AdamW,
        step: u32,
        loss_scale: Option<f32>,
    ) -> GpuResult<os::Args> {
        let n = self.n_params as u32;
        // At the mixed step the gradients are S times too big: the norm is compared with S·MAX_NORM (the same factor
        // c, up to the 1e-6 in the denominator) and c is divided by S (one exact 1×1×1 F32 product) before the step.
        let max_norm = MAX_NORM * loss_scale.unwrap_or(1.0);
        let (sc, mode) = match recipe {
            Recipe::Sgd => (OptScalars::sgd(SGD_LR), os::Mode::Sgd),
            Recipe::AdamW513 => {
                let blocks = n.div_ceil(GNORM_CHUNK);
                let a = gn::Args {
                    x: self.g,
                    part: self.part,
                    res: 0,
                    n,
                    chunk: GNORM_CHUNK,
                    mode: gn::Mode::Partial,
                    max_norm,
                };
                out.push(launch(
                    Prog::Gnorm,
                    a.cbuf().as_ref().map(|b| &b[..]),
                    a.grid(),
                    "opt:norma-parti",
                    None,
                )?);
                let fin = gn::Args {
                    x: self.part,
                    part: 0,
                    res: self.res,
                    n: blocks,
                    chunk: blocks.div_ceil(256) * 256,
                    mode: gn::Mode::Finish,
                    max_norm,
                };
                out.push(launch(
                    Prog::Gnorm,
                    fin.cbuf().as_ref().map(|b| &b[..]),
                    fin.grid(),
                    "opt:norma-taiere",
                    None,
                )?);
                (OptScalars::adamw(&opt.scalars(step)), os::Mode::AdamW)
            }
        };
        let coef = match loss_scale {
            None => self.res + 4,
            Some(_) => {
                Self::mm(
                    out,
                    (
                        self.res + 4,
                        self.res + RES_INV_SCALE,
                        self.res + RES_COEF_MIXED,
                        0,
                    ),
                    (1, 1, 1),
                    0,
                    TAG_UNSCALE,
                    None,
                )?;
                self.res + RES_COEF_MIXED
            }
        };
        let a = os::Args {
            g: self.g,
            coef,
            w: self.w,
            m: self.m,
            v: self.v,
            n,
            mode,
            scalars: [
                sc.neg_lr,
                sc.decay,
                sc.w1,
                sc.b2,
                sc.omb2,
                sc.bc2_sqrt,
                sc.neg_step,
                sc.eps,
            ],
        };
        Ok(a)
    }

    /// The flat f32 of the weights or the gradients (read back from [`Plan::w`] / [`Plan::g`], `4·n_params` bytes)
    /// split into tensors.
    pub fn unflat(&self, flat: &[f32]) -> GpuResult<Vec<Vec<f32>>> {
        if flat.len() != self.n_params {
            return Err(bad("pas-aur: marimea citita"));
        }
        Ok(self
            .arch
            .tensors()
            .iter()
            .zip(&self.off)
            .map(|(s, &o)| flat[o..o + s.elements()].to_vec())
            .collect())
    }
}

/// The f32 values of little-endian bytes.
pub fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

// ------------------------------------------------------------------ the verdict

/// What the board produced over `steps` steps (read back by the OS).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Outcome {
    /// Mean of the per-row losses of each step (summed on the CPU, in f64, rounded to f32 — as T165).
    pub losses: Vec<f32>,
    /// `res[0]` after each step (`adamw_513` only).
    pub norms: Vec<f32>,
    pub grad1: Vec<Vec<f32>>,
    pub after1: Vec<Vec<f32>>,
    pub after_last: Vec<Vec<f32>>,
    /// Board time of each step (ns, the records around the submission), if measured.
    pub step_ns: Vec<u64>,
}

impl Outcome {
    /// The mean of one step's per-row losses.
    pub fn mean_loss(rows: &[f32]) -> f32 {
        if rows.is_empty() {
            return f32::NAN;
        }
        (rows.iter().map(|&r| r as f64).sum::<f64>() / rows.len() as f64) as f32
    }
}

/// PyTorch's numbers (the hub's `pas_de_aur_mic`: `reteta.json` `pierderi` / `norme_gradient`, `grad_pas1/`,
/// `dupa_pas1/`, `dupa_pas10/`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Refs {
    pub losses: Vec<f64>,
    /// Empty at `sgd`.
    pub norms: Vec<f64>,
    pub grad1: Vec<Vec<f32>>,
    pub after1: Vec<Vec<f32>>,
    pub after_last: Vec<Vec<f32>>,
}

/// The worst deviation of a set of tensors.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Dev {
    pub abs: f32,
    /// max over tensors of ‖ours − theirs‖ / ‖theirs‖.
    pub rel_norm: f64,
    /// Index of the tensor with the largest `abs`.
    pub at: usize,
    pub finite: bool,
}

/// Compares two lists of tensors (same shapes).
pub fn deviation(ours: &[Vec<f32>], theirs: &[Vec<f32>]) -> Dev {
    let mut d = Dev {
        finite: ours.len() == theirs.len() && !ours.is_empty(),
        ..Dev::default()
    };
    for (i, (o, t)) in ours.iter().zip(theirs).enumerate() {
        if o.len() != t.len() {
            d.finite = false;
            continue;
        }
        let (mut diff2, mut norm2) = (0.0f64, 0.0f64);
        for (&a, &b) in o.iter().zip(t) {
            let e = (a - b).abs();
            if !e.is_finite() {
                d.finite = false;
                continue;
            }
            if e > d.abs {
                d.abs = e;
                d.at = i;
            }
            diff2 += (e as f64) * (e as f64);
            norm2 += (b as f64) * (b as f64);
        }
        if norm2 > 0.0 {
            d.rel_norm = d.rel_norm.max(sqrt(diff2 / norm2));
        }
    }
    d
}

fn sqrt(x: f64) -> f64 {
    if x <= 0.0 || !x.is_finite() {
        return if x == 0.0 { 0.0 } else { f64::NAN };
    }
    let mut y = f64::from_bits((x.to_bits() >> 1) + (1023u64 << 51));
    for _ in 0..8 {
        y = 0.5 * (y + x / y);
    }
    y
}

/// The verdict of a run against PyTorch: every figure as ‰ of its tolerance (≤ 1000 = within; `u32::MAX` = not
/// finite / missing).
#[derive(Clone, Debug, PartialEq)]
pub struct Verdict {
    pub recipe: Recipe,
    pub steps: usize,
    pub launches_per_step: usize,
    /// Worst relative loss over the steps (tolerance `TOL_LOSS_REL`).
    pub loss_permille: u32,
    pub grad_abs_permille: u32,
    pub grad_rel_permille: u32,
    pub w1_permille: u32,
    pub wlast_permille: u32,
    /// Worst relative norm (tolerance 1e-5, as T165); `None` at `sgd`.
    pub norm_permille: Option<u32>,
    pub loss_first: f32,
    pub loss_last: f32,
    pub grad: Dev,
    pub w1: Dev,
    pub wlast: Dev,
    pub median_step_ns: Option<u64>,
}

/// The tolerance of the norms (relative, as T165).
pub const TOL_NORM_REL: f64 = 1e-5;

fn permille(dev: f64, tol: f64, ok: bool) -> u32 {
    if !ok || !dev.is_finite() {
        return u32::MAX;
    }
    let x = dev / tol * 1000.0;
    if x >= (u32::MAX - 1) as f64 {
        return u32::MAX - 1;
    }
    // no_std: no f64::ceil
    let t = x as u32;
    if (t as f64) < x { t + 1 } else { t }
}

/// Judges a run against PyTorch in the hub's tolerances. `out.losses` must have as many steps as `refs.losses` used
/// (the first `out.losses.len()`); the weights after the last step are compared with `refs.after_last` (the hub
/// gives them after step 10).
pub fn judge(recipe: Recipe, launches_per_step: usize, out: &Outcome, refs: &Refs) -> Verdict {
    let steps = out.losses.len();
    let mut lrel = 0.0f64;
    let mut lok = steps > 0 && refs.losses.len() >= steps;
    for (k, &o) in out.losses.iter().enumerate() {
        match refs.losses.get(k) {
            Some(&w) if o.is_finite() && w != 0.0 => {
                lrel = lrel.max((o as f64 - w).abs() / w.abs())
            }
            _ => lok = false,
        }
    }
    let grad = deviation(&out.grad1, &refs.grad1);
    let w1 = deviation(&out.after1, &refs.after1);
    let wlast = deviation(&out.after_last, &refs.after_last);
    let wtol = match recipe {
        Recipe::Sgd => train::TOL_SGD_W_ABS,
        Recipe::AdamW513 => train::TOL_ADAMW_W_ABS,
    } as f64;
    let norm_permille = match recipe {
        Recipe::Sgd => None,
        Recipe::AdamW513 => {
            let mut r = 0.0f64;
            let mut ok = out.norms.len() == steps && refs.norms.len() >= steps;
            for (&a, &b) in out.norms.iter().zip(&refs.norms) {
                if a.is_finite() && b != 0.0 {
                    r = r.max((a as f64 - b).abs() / b);
                } else {
                    ok = false;
                }
            }
            Some(permille(r, TOL_NORM_REL, ok))
        }
    };
    let mut ns = out.step_ns.clone();
    ns.sort_unstable();
    Verdict {
        recipe,
        steps,
        launches_per_step,
        loss_permille: permille(lrel, train::TOL_LOSS_REL, lok),
        grad_abs_permille: permille(grad.abs as f64, train::TOL_GRAD_ABS as f64, grad.finite),
        grad_rel_permille: permille(grad.rel_norm, train::TOL_GRAD_REL_NORM, grad.finite),
        w1_permille: permille(w1.abs as f64, wtol, w1.finite),
        wlast_permille: permille(wlast.abs as f64, wtol, wlast.finite),
        norm_permille,
        loss_first: out.losses.first().copied().unwrap_or(f32::NAN),
        loss_last: out.losses.last().copied().unwrap_or(f32::NAN),
        grad,
        w1,
        wlast,
        median_step_ns: ns.get(ns.len() / 2).copied(),
    }
}

impl Verdict {
    /// The worst figure (‰ of its tolerance).
    pub fn worst_permille(&self) -> u32 {
        [
            self.loss_permille,
            self.grad_abs_permille,
            self.grad_rel_permille,
            self.w1_permille,
            self.wlast_permille,
            self.norm_permille.unwrap_or(0),
        ]
        .into_iter()
        .max()
        .unwrap_or(u32::MAX)
    }

    /// Same numbers as PyTorch: every figure within its tolerance.
    pub fn passes(&self) -> bool {
        self.steps > 0 && self.worst_permille() <= 1000
    }

    /// The `kt pas-aur …` rows (values in the stick journal, read back by [`parse_rows`]).
    pub fn rows(&self) -> Vec<(&'static str, u32)> {
        let mut out = alloc::vec![
            (
                "kt pas-aur reteta (0 sgd, 1 adamw_513)",
                u32::from(self.recipe == Recipe::AdamW513)
            ),
            ("kt pas-aur pasi", self.steps as u32),
            ("kt pas-aur lansari pe pas", self.launches_per_step as u32),
            (
                "kt pas-aur verdict (1 aceleasi numere)",
                u32::from(self.passes())
            ),
            (
                "kt pas-aur cel mai rau (promile din toleranta)",
                self.worst_permille()
            ),
            ("kt pas-aur eroarea (promile)", self.loss_permille),
            (
                "kt pas-aur gradientul pasului 1 abs (promile)",
                self.grad_abs_permille
            ),
            (
                "kt pas-aur gradientul pasului 1 rel (promile)",
                self.grad_rel_permille
            ),
            (
                "kt pas-aur greutatile dupa pasul 1 (promile)",
                self.w1_permille
            ),
            (
                "kt pas-aur greutatile dupa ultimul pas (promile)",
                self.wlast_permille
            ),
            (
                "kt pas-aur eroarea pasului 1 (f32)",
                self.loss_first.to_bits()
            ),
            (
                "kt pas-aur eroarea ultimului pas (f32)",
                self.loss_last.to_bits()
            ),
        ];
        if let Some(p) = self.norm_permille {
            out.push(("kt pas-aur normele (promile)", p));
        }
        if let Some(ns) = self.median_step_ns {
            out.push((
                "kt pas-aur timp median pe pas (us)",
                (ns / 1000).min(u32::MAX as u64) as u32,
            ));
        }
        out
    }

    pub fn journal(&self, j: &mut Journal) {
        for (what, value) in self.rows() {
            j.push(Event::Value { what, value });
        }
    }

    /// Report lines (`label`: "SIMULARE" or "placa").
    pub fn lines(&self, label: &str) -> Vec<String> {
        let name = if self.recipe == Recipe::AdamW513 {
            "adamw_513"
        } else {
            "sgd"
        };
        let p = |v: u32| {
            if v == u32::MAX {
                String::from("NEFINIT")
            } else {
                format!("{v}")
            }
        };
        let mut out = alloc::vec![format!(
            "pas de aur mic {name} ({label}): {} — {} pasi x {} lansari, cel mai rau {} promile din toleranta",
            if self.passes() {
                "ACELEASI NUMERE ca PyTorch"
            } else {
                "NU TRECE"
            },
            self.steps,
            self.launches_per_step,
            p(self.worst_permille())
        )];
        out.push(format!(
            "pas de aur mic {name} ({label}): eroarea {} -> {} ({} promile); gradientul pasului 1 abs {:.2e} ({} promile), rel {:.2e} ({} promile); greutatile dupa pasul 1 {:.2e} ({} promile), dupa ultimul {:.2e} ({} promile){}",
            self.loss_first,
            self.loss_last,
            p(self.loss_permille),
            self.grad.abs,
            p(self.grad_abs_permille),
            self.grad.rel_norm,
            p(self.grad_rel_permille),
            self.w1.abs,
            p(self.w1_permille),
            self.wlast.abs,
            p(self.wlast_permille),
            match self.norm_permille {
                Some(v) => format!("; normele {} promile", p(v)),
                None => String::new(),
            }
        ));
        if let Some(ns) = self.median_step_ns {
            out.push(format!(
                "pas de aur mic {name} ({label}): timpul median al unui pas pe placa {} us",
                ns / 1000
            ));
        }
        out
    }
}

/// Reads the `kt pas-aur …` rows of a stick journal (`gpu: valoare kt pas-aur … = 0x…`), in order. A new
/// `kt pas-aur reteta …` row starts a new run.
pub fn parse_rows(text: &str) -> Vec<Vec<(String, u32)>> {
    let mut runs: Vec<Vec<(String, u32)>> = Vec::new();
    for line in text.lines() {
        let Some(rest) = line.split("valoare kt pas-aur ").nth(1) else {
            continue;
        };
        let Some((name, val)) = rest.rsplit_once(" = 0x") else {
            continue;
        };
        let Ok(v) = u32::from_str_radix(val.trim(), 16) else {
            continue;
        };
        if name.starts_with("reteta") || runs.is_empty() {
            runs.push(Vec::new());
        }
        if let Some(r) = runs.last_mut() {
            r.push((String::from(name), v));
        }
    }
    runs
}

// ------------------------------------------------------------------ C-160 point 7, third part: the mixed step

/// The loss scale of the mixed step (`docs/C-160_P7_PAS_MIXT.md` §0): d(logits) ≈ 6·10⁻⁵ sits on f16's smallest
/// normal number; × 2¹⁰ moves it to ~6·10⁻², far from both ends of f16.
pub const LOSS_SCALE: f32 = 1024.0;
/// C-165 (`docs/C-165_PAS_MIXT_513.md`): the loss scale for #513's batch (2 × 512 = 1 024 symbols on Kronos's 16 384):
/// [`LOSS_SCALE`] would put d(logits) ≈ S / (V · N) right on f16's smallest normal number; 2¹⁴ moves it to ~10⁻³.
pub const LOSS_SCALE_513: f32 = 16384.0;

/// C-165: the smallest power of two S with S / (`vocab` · `tokens`) ≥ 2⁻¹⁰ (the off-target d(logits) of a near-uniform
/// softmax, scaled, stays ~10⁻³: normal in f16 and far below 65 504), clamped to [1, 2²⁴]. `(16 384, 64)` gives
/// [`LOSS_SCALE`] (`antrenare mini`), `(16 384, 1 024)` gives [`LOSS_SCALE_513`].
pub fn loss_scale_for(vocab: usize, tokens: usize) -> f32 {
    let need = (vocab as u64).saturating_mul(tokens as u64).div_ceil(1024);
    let e = need.max(1).next_power_of_two().trailing_zeros().min(24);
    (1u32 << e) as f32
}

/// `res + 16` = 1/S (written once by the CPU, [`Plan::mixed_uploads`]).
pub const RES_INV_SCALE: u64 = 16;
/// `res + 20` = c / S, what `opt_step` reads at the mixed step (inside the existing 64-byte `res`; nothing moves).
pub const RES_COEF_MIXED: u64 = 20;
/// The tag of the 1×1×1 F32 product c · (1/S).
pub const TAG_UNSCALE: &str = "opt:descalare";

/// C-216 (E) b R-4 ([`Plan::with_act_recompute`]): the tag of the backward `gelu_tr` (mode 0) that rebuilds a layer's
/// `act` from its `u` in the shared zone, right before `inapoi:proj-dX+gelu`.
pub const TAG_ACT_RECOMPUTE: &str = "refacere:gelu";

/// C-216 (E) b R-4 step 3 ([`Plan::with_ln_recompute`]): the tags of the backward `ln_fwd` launches that rebuild a
/// layer's `h2` and `h1` in the shared zones, at the start of the layer's backward pass.
pub const TAG_LN2_RECOMPUTE: &str = "refacere:ln2";
pub const TAG_LN1_RECOMPUTE: &str = "refacere:ln1";

/// The mixed step's tolerances against PyTorch F32, written before the first run (`docs/C-160_P7_PAS_MIXT.md` §0).
pub const MIX_TOL_LOSS_REL: f64 = 1e-3;
/// (loss₁ − loss_last) against PyTorch's, relative.
pub const MIX_TOL_DROP_REL: f64 = 2e-2;
/// Step-1 gradient (divided by S), ‖Δ‖/‖g‖ per tensor.
pub const MIX_TOL_GRAD_REL_NORM: f64 = 5e-3;
/// Norms (divided by S), relative (`adamw_513`).
pub const MIX_TOL_NORM_REL: f64 = 2e-3;
/// Weights after the last step, ‖Δ‖/‖w‖ per tensor.
pub const MIX_TOL_W_REL_NORM: f64 = 1e-3;

/// One launch of the mixed step: either a launch of the F32 list unchanged, or a matmul on `mm_tc` (its arguments
/// sit at 0x700, so its cbuf is 0x800 bytes — it does not fit [`Launch`]).
// ~76 launches per step: the 256-byte cbuf of `Std` inline costs nothing worth a Box.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MixedLaunch {
    Std(Launch),
    Tc {
        args: crate::mm_tc::Args,
        tag: &'static str,
        layer: Option<u16>,
    },
    /// C-157 p.2 (session 199, `docs/C-160_P7_LIPIRE_GELU_TC.md`): "inapoi:proj-dX" with GELU's backward fused, on
    /// `mm_tc_gelu` — only in [`Plan::step_mixed`] of a [`Plan::with_fused_gelu`] plan; packed by [`pack_mixed_gelu`].
    TcGelu {
        args: crate::mm_tc_gelu::Args,
        tag: &'static str,
        layer: Option<u16>,
    },
    /// C-157 (session 244, `docs/C-157_ATTN_BACK_TC.md` §5): an `attn_back_tile_3` launch of the list (mode 1: dQ,
    /// dK, dV) moved to `attn_back_tile_tc` (tensor cores, f16 inputs) — the same [`Launch`] (arguments, grid, tag),
    /// packed with its arguments at 0x700 of a 0x800-byte cbuf ([`crate::attn_back_tile_tc::cbuf_from_f32`]). Made only
    /// by [`attn_tc_list`]; packed only by [`pack_mixed_fast_attn`] (the other packers refuse it).
    AttnTc(Launch),
    /// C-157 (session 250, `docs/C-157_ATTN_BACK0_TC_LEGAT.md`): an `attn_back_tile0_3` launch of the list (mode 0:
    /// dS) moved to `attn_back_tile0_tc` (dP on the tensor cores, f16 dO / V; dot and dS F32) — the same [`Launch`]
    /// (arguments, grid, tag), packed with its arguments at 0x700 of a 0x800-byte cbuf
    /// ([`crate::attn_back_tile0_tc::cbuf_from_f32`]). Made only by [`attn0_tc_list`]; packed only by
    /// [`pack_mixed_fast_attn2`] (the other packers refuse it).
    Attn0Tc(Launch),
    /// C-168 p.4 step 4 (session 289, `docs/C-168_ATTN_FWD_TC_PLAN.md` §11): an `attn_fwd_tile3` launch of the list
    /// moved to `attn_fwd_tc` (the attention forward on the tensor cores, f16 products) — the same [`Launch`]
    /// (arguments, tag; its grid's z = the batch), packed with its arguments at 0x700 of a 0x800-byte cbuf
    /// ([`crate::attn_fwd_tc::cbuf_from_f32`]) and the grid **in pairs** ([`crate::attn_fwd_tc::grid`]). Made only by
    /// [`attn_fwd_tc_list`]; packed only by [`pack_mixed_fast_attn9`] with `attn_fwd_va != 0` (the other packers
    /// refuse it). The numbers are NOT the F32 list's (f16 Q, K, V, P in the products): a margin, not the same bits.
    AttnFwdTc(Launch),
    /// C-168 p.5 P5c (session 293, `docs/C-168_P5_LIPIRE_PLAN.md` §9): "fc" (writes `u`) + the forward GELU (writes
    /// `act`) in one launch, on a `geluf` program ([`crate::mm_tc_fast_gelu_fwd`]) — only in [`Plan::step_mixed`] of a
    /// [`Plan::with_fused_gelu_fwd`] plan; packed only by [`pack_mixed_fast_attn12`] with `GeluFwdFast` (the other
    /// packers refuse it). The same bits as the two launches it replaces.
    TcGeluFwd {
        args: crate::mm_tc_fast_gelu_fwd::Args,
        tag: &'static str,
        layer: Option<u16>,
    },
    /// C-168 p.5 P5d (session 294, `docs/C-168_P5_LIPIRE_PLAN.md` §12): "out" / "proj" + the forward `vadd` after it in
    /// one launch, on a `_res` program ([`crate::mm_tc_fast_res`]: C = (op(A)·op(B) + bias) + res) — only in
    /// [`Plan::step_mixed`] of a [`Plan::with_fused_res_fwd`] plan; packed only by [`pack_mixed_fast_attn13`] with
    /// `ResFast` (the other packers refuse it). The same bits as the two launches it replaces.
    TcRes {
        args: crate::mm_tc_fast_res::Args,
        tag: &'static str,
        layer: Option<u16>,
    },
}

/// Bytes of one `mm_tc` launch in the control zone: the cbuf (0x800) then the QMD (0x100).
pub const SLOT_TC: u64 = crate::mm_tc::CBUF_BYTES as u64 + 0x100;

impl MixedLaunch {
    pub fn name(&self) -> &'static str {
        match self {
            MixedLaunch::Std(l) => l.prog.name(),
            MixedLaunch::Tc { .. } => "mm_tc",
            MixedLaunch::TcGelu { .. } => "mm_tc_gelu",
            MixedLaunch::AttnTc(_) => "attn_back_tile_tc",
            MixedLaunch::Attn0Tc(_) => "attn_back_tile0_tc",
            MixedLaunch::AttnFwdTc(_) => "attn_fwd_tc",
            MixedLaunch::TcGeluFwd { .. } => "mm_tc_geluf",
            MixedLaunch::TcRes { .. } => "mm_tc_res",
        }
    }

    pub fn tag(&self) -> &'static str {
        match self {
            MixedLaunch::Std(l)
            | MixedLaunch::AttnTc(l)
            | MixedLaunch::Attn0Tc(l)
            | MixedLaunch::AttnFwdTc(l) => l.tag,
            MixedLaunch::Tc { tag, .. }
            | MixedLaunch::TcGelu { tag, .. }
            | MixedLaunch::TcGeluFwd { tag, .. }
            | MixedLaunch::TcRes { tag, .. } => tag,
        }
    }

    /// Bytes this launch takes in the control zone.
    pub fn slot(&self) -> u64 {
        match self {
            MixedLaunch::Std(_) => SLOT,
            MixedLaunch::Tc { .. }
            | MixedLaunch::TcGelu { .. }
            | MixedLaunch::AttnTc(_)
            | MixedLaunch::Attn0Tc(_)
            | MixedLaunch::AttnFwdTc(_)
            | MixedLaunch::TcGeluFwd { .. }
            | MixedLaunch::TcRes { .. } => SLOT_TC,
        }
    }
}

/// C-157 (session 244, `docs/C-157_ATTN_BACK_TC.md` §5): the mixed list with every `attn_back_tile_3` launch (mode 1:
/// dQ, dK, dV) moved to [`MixedLaunch::AttnTc`] (`attn_back_tile_tc`); everything else unchanged, same order. A
/// launch whose cbuf `attn_back_tile_tc` would refuse (mode ≠ 1, workgroup base ≠ 0) is refused here, before anything
/// is sent. Only `_3` plans ([`Plan::new_tiles3`] …) have `attn_back_tile_3` launches; on other lists this is the
/// identity. The numbers are NOT the F32 list's (f16 inputs): SIMULARE only (`gpu_sim::cmdproc::attn_back_tile_tc_on_cpu`).
pub fn attn_tc_list(list: Vec<MixedLaunch>) -> GpuResult<Vec<MixedLaunch>> {
    list.into_iter()
        .map(|l| match l {
            MixedLaunch::Std(x) if x.prog == Prog::AttnBackTile3 => {
                crate::attn_back_tile_tc::cbuf_from_f32(&x.cbuf).ok_or(bad(
                    "pas-mixt: lansarea attn_back_tile_3 refuzata de attn_back_tile_tc",
                ))?;
                if x.grid.contains(&0) {
                    return Err(bad("pas-mixt: grila attn_back_tile_tc goala"));
                }
                Ok(MixedLaunch::AttnTc(x))
            }
            other => Ok(other),
        })
        .collect()
}

/// C-157 (session 250, `docs/C-157_ATTN_BACK0_TC_LEGAT.md`): the mixed list with every `attn_back_tile0_3` launch
/// (mode 0: dS) moved to [`MixedLaunch::Attn0Tc`] (`attn_back_tile0_tc`); everything else unchanged, same order (it
/// composes with [`attn_tc_list`] in either order). A launch whose cbuf `attn_back_tile0_tc` would refuse (mode ≠ 0,
/// workgroup base ≠ 0) or with an empty grid is refused here, before anything is sent. Only `_3` plans have
/// `attn_back_tile0_3` launches; on other lists this is the identity. The numbers are NOT the F32 list's (f16 dO / V in
/// dP): SIMULARE only (`gpu_sim::cmdproc::attn_back_tile0_tc_on_cpu`).
pub fn attn0_tc_list(list: Vec<MixedLaunch>) -> GpuResult<Vec<MixedLaunch>> {
    list.into_iter()
        .map(|l| match l {
            MixedLaunch::Std(x) if x.prog == Prog::AttnBackTile0_3 => {
                crate::attn_back_tile0_tc::cbuf_from_f32(&x.cbuf).ok_or(bad(
                    "pas-mixt: lansarea attn_back_tile0_3 refuzata de attn_back_tile0_tc",
                ))?;
                if x.grid.contains(&0) {
                    return Err(bad("pas-mixt: grila attn_back_tile0_tc goala"));
                }
                Ok(MixedLaunch::Attn0Tc(x))
            }
            other => Ok(other),
        })
        .collect()
}

/// C-168 p.4 step 4 (session 289, `docs/C-168_ATTN_FWD_TC_PLAN.md` §11): the mixed list with every `attn_fwd_tile3`
/// launch whose shape `attn_fwd_tc` takes ([`crate::attn_fwd_tc::cbuf_from_f32`]: d = 64, T a multiple of 64, the
/// addresses multiples of 16 bytes) moved to [`MixedLaunch::AttnFwdTc`]; an `attn_fwd_tile3` launch it does not take
/// stays where it is (that is the rule of the plan, not an error), everything else unchanged, same order. It composes
/// with [`attn_tc_list`] / [`attn0_tc_list`] in any order. A moved launch whose grid is not `attn_fwd_tile3`'s for its
/// arguments (y = H, z = the batch, both non-zero) is refused here, before anything is sent. The numbers are NOT the
/// F32 list's (f16 products): SIMULARE only (`gpu_sim::cmdproc::attn_fwd_tc_on_cpu`); `attn_fwd_tc` alone gave the
/// margins of `attn_fwd_tile3` on the board in os-504 (5 / 5 sets), the step with it has not run.
pub fn attn_fwd_tc_list(list: Vec<MixedLaunch>) -> GpuResult<Vec<MixedLaunch>> {
    list.into_iter()
        .map(|l| match l {
            MixedLaunch::Std(x) if x.prog == Prog::AttnFwdTile3 => {
                match crate::attn_fwd_tc::cbuf_from_f32(&x.cbuf) {
                    Some(cb) => {
                        let h = u32::from_le_bytes(
                            cb[crate::attn_fwd_tc::PUSH_BASE + 0x20
                                ..crate::attn_fwd_tc::PUSH_BASE + 0x24]
                                .try_into()
                                .unwrap_or([0; 4]),
                        );
                        if x.grid[1] != h || x.grid.contains(&0) {
                            return Err(bad(
                                "pas-mixt: grila attn_fwd_tile3 nepotrivita pentru attn_fwd_tc",
                            ));
                        }
                        Ok(MixedLaunch::AttnFwdTc(x))
                    }
                    None => Ok(MixedLaunch::Std(x)),
                }
            }
            other => Ok(other),
        })
        .collect()
}

/// The pair grid of one [`MixedLaunch::AttnFwdTc`] (`attn_fwd_tc::grid` from the moved cbuf and the batch in the
/// launch's grid z). `None` if the cbuf is refused.
pub(crate) fn attn_fwd_tc_grid(
    x: &Launch,
) -> Option<([u8; crate::attn_fwd_tc::CBUF_BYTES], [u32; 3])> {
    use crate::attn_fwd_tc as af;
    let cb = af::cbuf_from_f32(&x.cbuf)?;
    let u32_at = |o: usize| {
        u32::from_le_bytes(
            cb[af::PUSH_BASE + o..af::PUSH_BASE + o + 4]
                .try_into()
                .unwrap_or([0; 4]),
        )
    };
    let (t, h) = (u32_at(0x18), u32_at(0x20));
    if x.grid[1] != h || x.grid[2] == 0 {
        return None;
    }
    Some((
        cb,
        [t.div_ceil(af::ROWS_PER_TILE).div_ceil(2), h, x.grid[2]],
    ))
}

fn mm_args_of(l: &Launch) -> mm::Args {
    let u64_at = |o: usize| u64::from_le_bytes(l.cbuf[o..o + 8].try_into().unwrap_or([0; 8]));
    let u32_at = |o: usize| u32::from_le_bytes(l.cbuf[o..o + 4].try_into().unwrap_or([0; 4]));
    mm::Args {
        a: u64_at(0x28),
        b: u64_at(0x30),
        c: u64_at(0x38),
        bias: u64_at(0x40),
        m: u32_at(0x48),
        n: u32_at(0x4c),
        k: u32_at(0x50),
        flags: u32_at(0x54),
    }
}

fn colsum_args_of(l: &Launch) -> cs::Args {
    let u64_at = |o: usize| u64::from_le_bytes(l.cbuf[o..o + 8].try_into().unwrap_or([0; 8]));
    let u32_at = |o: usize| u32::from_le_bytes(l.cbuf[o..o + 4].try_into().unwrap_or([0; 4]));
    cs::Args {
        dy: u64_at(0x28),
        x: u64_at(0x30),
        mean: u64_at(0x38),
        rstd: u64_at(0x40),
        s0: u64_at(0x48),
        s1: u64_at(0x50),
        rows: u32_at(0x58),
        c: u32_at(0x5c),
        mode: if u32_at(0x60) != 0 {
            cs::Mode::LayerNorm
        } else {
            cs::Mode::Bias
        },
    }
}

/// S must be a power of two in [1, 2²⁴] (so that dividing by it is exact).
fn check_scale(s: f32) -> GpuResult<()> {
    let b = s.to_bits();
    if !(1.0..=16_777_216.0).contains(&s) || b & 0x007f_ffff != 0 {
        return Err(bad(
            "pas-mixt: scara erorii trebuie sa fie putere a lui 2, 1..2^24",
        ));
    }
    Ok(())
}

impl Plan {
    /// What the CPU writes once more for the mixed step (after [`Plan::uploads`]): 1/S at `res + 16`.
    pub fn mixed_uploads(&self, loss_scale: f32) -> GpuResult<Vec<(u64, Vec<u8>)>> {
        check_scale(loss_scale)?;
        Ok(alloc::vec![(
            self.res + RES_INV_SCALE,
            (1.0 / loss_scale).to_le_bytes().to_vec()
        )])
    }

    /// The **mixed** step (C-160 point 7, third part; SIMULARE only): the same list as [`Plan::step`], but every
    /// matmul of the model (forward and backward) on `mm_tc` (inputs rounded to f16, f32 sums on the tensor cores),
    /// d(logits) multiplied by `loss_scale`, the norm compared with `loss_scale`·[`MAX_NORM`] and, before
    /// `opt_step`, one exact F32 product (`mm_train`, 1×1×1) c·(1/S) at `res + 20`, which `opt_step` reads.
    /// Weights, gradient sums, m and v stay F32. `res[0]` is then S times the norm. With [`Plan::with_fused_gelu`]
    /// (session 199) "proj-dX" + GELU's backward is one [`MixedLaunch::TcGelu`] (`mm_tc_gelu`).
    pub fn step_mixed(
        &self,
        recipe: Recipe,
        opt: &AdamW,
        step: u32,
        loss_scale: f32,
    ) -> GpuResult<Vec<MixedLaunch>> {
        self.step_mixed_scales(recipe, opt, step, loss_scale, loss_scale, false)
    }

    /// C-173 F step F-d, part 2b (`docs/C-173_ATENTIA_PROPRIE_PLAN.md` §19, predictions G-1…G-5 pushed before this
    /// code): the mixed list of a [`Plan::with_flash`] plan — [`Plan::step_mixed`]'s list with the attention already
    /// moved to the tensor cores ([`attn_tc_list`], [`attn0_tc_list`], [`attn_fwd_tc_list`]). Its attention launches
    /// still name today's tensor-core programs, with lse where P was: **pack it, then rewrite the zone with
    /// [`crate::flash_step::finish_flash`]** (which puts the four F7 programs there and adds the D launches). Sending
    /// the packed zone without that rewrite would write P [B, H, T, T] into lse [B, H, T]. Refused: a plan without
    /// `with_flash`, or any attention launch left on an F32 program (a shape the tensor-core programs do not take).
    /// SIMULARE only (T449); nothing here has run on a board.
    pub fn step_mixed_flash(
        &self,
        recipe: Recipe,
        opt: &AdamW,
        step: u32,
        loss_scale: f32,
    ) -> GpuResult<Vec<MixedLaunch>> {
        if !self.flash {
            return Err(bad("pas-flash: step_mixed_flash cere un plan with_flash"));
        }
        let list = self.step_mixed_scales(recipe, opt, step, loss_scale, loss_scale, true)?;
        let list = attn_fwd_tc_list(attn0_tc_list(attn_tc_list(list)?)?)?;
        if list.iter().any(|l| {
            matches!(l, MixedLaunch::Std(x) if matches!(x.prog,
                Prog::AttnFwd | Prog::AttnBack | Prog::AttnP | Prog::AttnPTile
                | Prog::AttnFwdTile2 | Prog::AttnFwdTile3
                | Prog::AttnBackTile0_2 | Prog::AttnBackTile0_3
                | Prog::AttnBackTile2 | Prog::AttnBackTile3))
        }) {
            return Err(bad(
                "pas-flash: o lansare de atentie a ramas pe programele F32 (forma refuzata de nucleele tensoriale)",
            ));
        }
        Ok(list)
    }

    /// C-173 F with accumulation (`docs/C-173_ATENTIA_PROPRIE_PLAN.md` §24, predictions M-1…M-6 pushed before this
    /// code): one micro-batch of an `n`-fold accumulation on a [`Plan::with_flash`] plan — [`Plan::step_mixed_flash`]'s
    /// list with the optimizer on S·`n`, exactly as [`Plan::step_mixed_accum`] is [`Plan::step_mixed`] with the
    /// optimizer on S·`n`. Everything before the first `opt:` launch is `step_mixed_flash`'s; at `n = 1` this is
    /// `step_mixed_flash`. The same rewrite rule holds: pack it, then [`crate::flash_step::finish_flash`] last.
    /// Refused: a plan without `with_flash`, `n` not in 1, 2, 4 … 64. SIMULARE only (T453).
    pub fn step_mixed_flash_accum(
        &self,
        recipe: Recipe,
        opt: &AdamW,
        step: u32,
        loss_scale: f32,
        n: usize,
    ) -> GpuResult<Vec<MixedLaunch>> {
        if !self.flash {
            return Err(bad(
                "pas-flash: step_mixed_flash_accum cere un plan with_flash",
            ));
        }
        if n == 0 || n > 64 || !n.is_power_of_two() {
            return Err(bad("pas-mixt: adunare: n trebuie sa fie 1, 2, 4, … 64"));
        }
        check_scale(loss_scale)?;
        let list =
            self.step_mixed_scales(recipe, opt, step, loss_scale, loss_scale * n as f32, true)?;
        let list = attn_fwd_tc_list(attn0_tc_list(attn_tc_list(list)?)?)?;
        if list.iter().any(|l| {
            matches!(l, MixedLaunch::Std(x) if matches!(x.prog,
                Prog::AttnFwd | Prog::AttnBack | Prog::AttnP | Prog::AttnPTile
                | Prog::AttnFwdTile2 | Prog::AttnFwdTile3
                | Prog::AttnBackTile0_2 | Prog::AttnBackTile0_3
                | Prog::AttnBackTile2 | Prog::AttnBackTile3))
        }) {
            return Err(bad(
                "pas-flash: o lansare de atentie a ramas pe programele F32 (forma refuzata de nucleele tensoriale)",
            ));
        }
        Ok(list)
    }

    /// C-170 G3 (b) step 2 (`docs/C-170_G3_ADUNAREA_LOTURILOR.md` §6): the mixed step of one micro-batch of an
    /// accumulation over `n` micro-batches — exactly [`Plan::step_mixed`]'s list with the backward pass on
    /// `loss_scale` (S, unchanged) and the optimizer on S·`n`: the norm compared with S·n·[`MAX_NORM`] and the
    /// coefficient divided by the `1/(S·n)` the CPU writes at `res + 16` ([`crate::grad_accum::Accum::mixed_uploads`]).
    /// The sum of `n` such gradients is S·n times PyTorch's `Σ gᵢ/n`, exactly (powers of two). `n` = 1, 2, 4 … 64 and
    /// S·n ≤ 2²⁴; at `n = 1` this is `step_mixed`. Everything before the first `opt:` launch is `step_mixed`'s.
    pub fn step_mixed_accum(
        &self,
        recipe: Recipe,
        opt: &AdamW,
        step: u32,
        loss_scale: f32,
        n: usize,
    ) -> GpuResult<Vec<MixedLaunch>> {
        if n == 0 || n > 64 || !n.is_power_of_two() {
            return Err(bad("pas-mixt: adunare: n trebuie sa fie 1, 2, 4, … 64"));
        }
        check_scale(loss_scale)?;
        self.step_mixed_scales(recipe, opt, step, loss_scale, loss_scale * n as f32, false)
    }

    /// C-210 M-1 (`docs/C-210_M1_STAREA_IN_RAM.md`): [`Plan::step_mixed_accum`] at `adamw_513` **without** its last
    /// launch (`opt:pas`, the optimizer step over the whole flat buffers), and that launch's arguments with `m`, `v`
    /// left 0 — [`crate::adam_ram`] splits them into one launch per piece on its staging place (the state in host
    /// RAM). Everything else (the forward and backward pass, the norm, the clipping, the 1/(S·n)) is
    /// `step_mixed_accum`'s, launch for launch. Works on every plan, and on a `_mv_ram` plan (which `step_mixed_accum`
    /// refuses).
    pub fn step_mixed_accum_until_opt(
        &self,
        opt: &AdamW,
        step: u32,
        loss_scale: f32,
        n: usize,
    ) -> GpuResult<(Vec<MixedLaunch>, os::Args)> {
        if n == 0 || n > 64 || !n.is_power_of_two() {
            return Err(bad("pas-mixt: adunare: n trebuie sa fie 1, 2, 4, … 64"));
        }
        check_scale(loss_scale)?;
        let opt_scale = loss_scale * n as f32;
        let list = self.step_mixed_scales_any(
            Recipe::AdamW513,
            opt,
            step,
            loss_scale,
            opt_scale,
            false,
            true,
        )?;
        if list.iter().any(|l| l.tag() == "opt:pas") {
            return Err(bad("pas-mixt: lista are inca opt:pas"));
        }
        let mut scratch = Vec::with_capacity(4);
        let mut a = self.opt_args(&mut scratch, Recipe::AdamW513, opt, step, Some(opt_scale))?;
        a.m = 0;
        a.v = 0;
        Ok((list, a))
    }

    fn step_mixed_scales(
        &self,
        recipe: Recipe,
        opt: &AdamW,
        step: u32,
        loss_scale: f32,
        opt_scale: f32,
        flash_ok: bool,
    ) -> GpuResult<Vec<MixedLaunch>> {
        self.step_mixed_scales_any(recipe, opt, step, loss_scale, opt_scale, flash_ok, false)
    }

    /// [`Plan::step_mixed_scales`]; `ram_ok` = the list stops before the optimizer's step (`opt:pas`), which the
    /// caller sends itself (C-210 M-1), so a plan with m, v in RAM is accepted.
    #[allow(clippy::too_many_arguments)]
    fn step_mixed_scales_any(
        &self,
        recipe: Recipe,
        opt: &AdamW,
        step: u32,
        loss_scale: f32,
        opt_scale: f32,
        flash_ok: bool,
        ram_ok: bool,
    ) -> GpuResult<Vec<MixedLaunch>> {
        check_scale(loss_scale)?;
        check_scale(opt_scale)?;
        if step == 0 {
            return Err(bad("pas-aur: pasii incep de la 1"));
        }
        if self.mv_ram && recipe == Recipe::AdamW513 && !ram_ok {
            return Err(bad("pas-aur: pasul mixt cu m, v in RAM nu e facut"));
        }
        let mut list = Vec::with_capacity(32 * self.arch.layers + 16);
        if flash_ok {
            self.forward_backward_any(&mut list, loss_scale)?;
        } else {
            self.forward_backward(&mut list, loss_scale)?;
        }
        if ram_ok {
            // C-210 M-1: the optimizer's launches before its step only (the norm, the clipping); the caller sends
            // the step itself piece by piece (`adam_ram`).
            self.opt_args(&mut list, recipe, opt, step, Some(opt_scale))?;
        } else {
            self.optimize(&mut list, recipe, opt, step, Some(opt_scale))?;
        }
        let list = self.split_colsum(list)?;
        list.into_iter()
            .map(|l| {
                if l.prog == Prog::MmTrainGelu {
                    // Session 199: `mm_train_gelu`'s cbuf is `mm_train`'s with u at the bias slot.
                    let x = mm_args_of(&l);
                    let args = crate::mm_tc_gelu::Args {
                        a: x.a,
                        b: x.b,
                        c: x.c,
                        u: x.bias,
                        m: x.m,
                        n: x.n,
                        k: x.k,
                        flags: x.flags,
                    };
                    args.cbuf()
                        .ok_or(bad("pas-mixt: argumentele mm_tc_gelu refuzate"))?;
                    return Ok(MixedLaunch::TcGelu {
                        args,
                        tag: l.tag,
                        layer: l.layer,
                    });
                }
                if l.prog != Prog::MmTrain || l.tag == TAG_UNSCALE {
                    return Ok(MixedLaunch::Std(l));
                }
                let x = mm_args_of(&l);
                let args = crate::mm_tc::Args {
                    a: x.a,
                    b: x.b,
                    c: x.c,
                    bias: x.bias,
                    m: x.m,
                    n: x.n,
                    k: x.k,
                    flags: x.flags,
                };
                args.cbuf()
                    .ok_or(bad("pas-mixt: argumentele mm_tc refuzate"))?;
                Ok(MixedLaunch::Tc {
                    args,
                    tag: l.tag,
                    layer: l.layer,
                })
            })
            .collect::<GpuResult<Vec<MixedLaunch>>>()
            .and_then(|l| {
                if self.fused_gelu_fwd {
                    fuse_gelu_fwd(l)
                } else {
                    Ok(l)
                }
            })
            .and_then(|l| {
                if self.fused_res_fwd {
                    fuse_res_fwd(l)
                } else {
                    Ok(l)
                }
            })
    }

    /// Launches per mixed step: one more than [`Plan::launches_per_step`] (the 1×1×1 c/S); with
    /// [`Plan::with_fused_gelu_fwd`] one fewer per layer and per re-run layer; with [`Plan::with_fused_res_fwd`] two
    /// fewer per layer and one fewer per re-run layer.
    pub fn launches_per_step_mixed(&self, recipe: Recipe) -> usize {
        let rerun = (0..self.arch.layers)
            .filter(|&l| self.recomputed(l))
            .count();
        let fused = if self.fused_gelu_fwd {
            self.arch.layers + rerun
        } else {
            0
        };
        let fused_res = if self.fused_res_fwd {
            2 * self.arch.layers + rerun
        } else {
            0
        };
        self.launches_per_step(recipe) + 1 - fused - fused_res
    }
}

/// C-168 p.5 P5c (session 293): every "fc" ([`MixedLaunch::Tc`] tagged `inainte:fc` / `recalcul:fc`) and the forward
/// `gelu_tr` right after it (mode 0, reading that product's C) → one [`MixedLaunch::TcGeluFwd`] (`act` = the
/// `gelu_tr`'s output). Everything else unchanged, in order. An "fc" not followed by its GELU is refused.
fn fuse_gelu_fwd(list: Vec<MixedLaunch>) -> GpuResult<Vec<MixedLaunch>> {
    let rd = |cb: &[u8; 0x100], at: usize| u64::from_le_bytes(cb[at..at + 8].try_into().unwrap());
    let rd32 = |cb: &[u8; 0x100], at: usize| u32::from_le_bytes(cb[at..at + 4].try_into().unwrap());
    let mut out = Vec::with_capacity(list.len());
    let mut it = list.into_iter().peekable();
    while let Some(l) = it.next() {
        let fused_tag = match &l {
            MixedLaunch::Tc {
                tag: "inainte:fc", ..
            } => "inainte:fc+gelu",
            MixedLaunch::Tc {
                tag: "recalcul:fc", ..
            } => "recalcul:fc+gelu",
            _ => {
                out.push(l);
                continue;
            }
        };
        let MixedLaunch::Tc { args, layer, .. } = l else {
            unreachable!()
        };
        // gelu_tr's cbuf: u 0x28, g 0x30, y 0x38, n 0x40, mode 0x44 (crate::gelu_tr::Args::cbuf).
        let act = match it.peek() {
            Some(MixedLaunch::Std(g))
                if g.prog == Prog::GeluTr
                    && g.layer == layer
                    && rd(&g.cbuf, 0x28) == args.c
                    && rd32(&g.cbuf, 0x44) == 0
                    && u64::from(rd32(&g.cbuf, 0x40)) == u64::from(args.m) * u64::from(args.n) =>
            {
                rd(&g.cbuf, 0x38)
            }
            _ => {
                return Err(bad(
                    "pas-mixt: fc fara GELU inainte dupa el (with_fused_gelu_fwd)",
                ));
            }
        };
        it.next();
        let a = crate::mm_tc_fast_gelu_fwd::Args { tc: args, act };
        a.cbuf()
            .ok_or(bad("pas-mixt: argumentele fc+gelu refuzate"))?;
        out.push(MixedLaunch::TcGeluFwd {
            args: a,
            tag: fused_tag,
            layer,
        });
    }
    Ok(out)
}

/// C-168 p.5 P5d (session 294, `docs/C-168_P5_LIPIRE_PLAN.md` §12): every "out" / "proj" ([`MixedLaunch::Tc`] tagged
/// `inainte:out`, `recalcul:out`, `inainte:proj`) and the forward `vadd` right after it (same layer, `b` = that product's
/// C, `n` = m·n) → one [`MixedLaunch::TcRes`]: C = the `vadd`'s output, `res` = its `a`. Everything else unchanged, in
/// order. An "out" / "proj" not followed by its `vadd` is refused.
fn fuse_res_fwd(list: Vec<MixedLaunch>) -> GpuResult<Vec<MixedLaunch>> {
    let rd = |cb: &[u8; 0x100], at: usize| u64::from_le_bytes(cb[at..at + 8].try_into().unwrap());
    let rd32 = |cb: &[u8; 0x100], at: usize| u32::from_le_bytes(cb[at..at + 4].try_into().unwrap());
    let mut out = Vec::with_capacity(list.len());
    let mut it = list.into_iter().peekable();
    while let Some(l) = it.next() {
        let fused_tag = match &l {
            MixedLaunch::Tc {
                tag: "inainte:out", ..
            } => "inainte:out+rez",
            MixedLaunch::Tc {
                tag: "recalcul:out",
                ..
            } => "recalcul:out+rez",
            MixedLaunch::Tc {
                tag: "inainte:proj",
                ..
            } => "inainte:proj+rez",
            _ => {
                out.push(l);
                continue;
            }
        };
        let MixedLaunch::Tc { args, layer, .. } = l else {
            unreachable!()
        };
        // vadd's cbuf (kronos_layer::cbuf): a 0x28, b 0x30, c 0x38, n 0x40.
        let (res, c) = match it.peek() {
            Some(MixedLaunch::Std(v))
                if v.prog == Prog::Vadd
                    && v.layer == layer
                    && rd(&v.cbuf, 0x30) == args.c
                    && u64::from(rd32(&v.cbuf, 0x40)) == u64::from(args.m) * u64::from(args.n) =>
            {
                (rd(&v.cbuf, 0x28), rd(&v.cbuf, 0x38))
            }
            _ => {
                return Err(bad(
                    "pas-mixt: out / proj fara rezidualul dupa el (with_fused_res_fwd)",
                ));
            }
        };
        it.next();
        let a = crate::mm_tc_fast_res::Args {
            tc: crate::mm_tc::Args { c, ..args },
            res,
        };
        a.cbuf()
            .ok_or(bad("pas-mixt: argumentele out / proj + rezidual refuzate"))?;
        out.push(MixedLaunch::TcRes {
            args: a,
            tag: fused_tag,
            layer,
        });
    }
    Ok(out)
}

/// The control zone of one mixed step: launches one after the other (`SLOT` bytes for an F32-list launch,
/// [`SLOT_TC`] for an `mm_tc` one), each cbuf then its QMD. `prog_va(p)` = where program `p` is loaded,
/// `tc_va` = where `mm_tc` is. Returns the zone and the QMD addresses for `transfer::encode_sequence_fresh`.
/// A list with [`MixedLaunch::TcGelu`] (a [`Plan::with_fused_gelu`] plan) is refused here: use [`pack_mixed_gelu`].
pub fn pack_mixed(
    launches: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    tc_va: u64,
    zone_va: u64,
) -> GpuResult<(Vec<u8>, Vec<u64>)> {
    if launches
        .iter()
        .any(|l| matches!(l, MixedLaunch::TcGelu { .. }))
    {
        return Err(bad(
            "pas-mixt: lista are mm_tc_gelu (with_fused_gelu): foloseste pack_mixed_gelu",
        ));
    }
    pack_mixed_gelu(launches, prog_va, tc_va, 0, zone_va)
}

/// [`pack_mixed`] for lists that may hold [`MixedLaunch::TcGelu`] (C-157 p.2, session 199): `tc_gelu_va` = where
/// `mm_tc_gelu` is loaded (256-aligned; may be 0 only when the list has no `TcGelu`).
pub fn pack_mixed_gelu(
    launches: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    tc_va: u64,
    tc_gelu_va: u64,
    zone_va: u64,
) -> GpuResult<(Vec<u8>, Vec<u64>)> {
    use crate::mm_tc as tc;
    use crate::mm_tc_gelu as tg;
    if !zone_va.is_multiple_of(256)
        || !tc_va.is_multiple_of(256)
        || !tc_gelu_va.is_multiple_of(256)
        || launches.is_empty()
    {
        return Err(bad("pas-mixt: zona de control"));
    }
    if tc_gelu_va == 0
        && launches
            .iter()
            .any(|l| matches!(l, MixedLaunch::TcGelu { .. }))
    {
        return Err(bad("pas-mixt: mm_tc_gelu fara adresa"));
    }
    if launches
        .iter()
        .any(|l| matches!(l, MixedLaunch::TcGeluFwd { .. }))
    {
        return Err(bad(
            "pas-mixt: lista are fc+gelu (with_fused_gelu_fwd): foloseste pack_mixed_fast_attn12",
        ));
    }
    if launches
        .iter()
        .any(|l| matches!(l, MixedLaunch::TcRes { .. }))
    {
        return Err(bad(
            "pas-mixt: lista are out / proj + rezidual (with_fused_res_fwd): foloseste pack_mixed_fast_attn13",
        ));
    }
    if launches.iter().any(|l| matches!(l, MixedLaunch::AttnTc(_))) {
        return Err(bad(
            "pas-mixt: lista are attn_back_tile_tc: foloseste pack_mixed_fast_attn",
        ));
    }
    if launches
        .iter()
        .any(|l| matches!(l, MixedLaunch::Attn0Tc(_)))
    {
        return Err(bad(
            "pas-mixt: lista are attn_back_tile0_tc: foloseste pack_mixed_fast_attn2",
        ));
    }
    if launches
        .iter()
        .any(|l| matches!(l, MixedLaunch::AttnFwdTc(_)))
    {
        return Err(bad(
            "pas-mixt: lista are attn_fwd_tc: foloseste pack_mixed_fast_attn9",
        ));
    }
    let total: u64 = launches.iter().map(MixedLaunch::slot).sum();
    let mut bytes = alloc::vec![0u8; total as usize];
    let mut qmds = Vec::with_capacity(launches.len());
    let mut at = 0usize;
    for l in launches {
        let cb_va = zone_va + at as u64;
        match l {
            MixedLaunch::Std(x) => {
                let pv = prog_va(x.prog);
                if !pv.is_multiple_of(256) {
                    return Err(bad("pas-aur: programul nealiniat"));
                }
                let q = x.qmd(pv, cb_va)?;
                bytes[at..at + 0x100].copy_from_slice(&x.cbuf);
                bytes[at + 0x100..at + 0x100 + q.len()].copy_from_slice(&q);
                qmds.push(cb_va + 0x100);
            }
            MixedLaunch::Tc { args, .. } => {
                let cb = args
                    .cbuf()
                    .ok_or(bad("pas-mixt: argumentele mm_tc refuzate"))?;
                let q = ComputeQmd {
                    program_va: tc_va,
                    registers: tc::REGISTERS,
                    cbuf0_va: cb_va,
                    cbuf0_size: tc::CBUF_BYTES as u32,
                    grid: args.grid(),
                    block: tc::BLOCK,
                    release: None,
                }
                .to_bytes_with_shared(&tc::SHARED)?;
                let c = tc::CBUF_BYTES;
                bytes[at..at + c].copy_from_slice(&cb);
                bytes[at + c..at + c + q.len()].copy_from_slice(&q);
                qmds.push(cb_va + c as u64);
            }
            MixedLaunch::AttnTc(_)
            | MixedLaunch::Attn0Tc(_)
            | MixedLaunch::AttnFwdTc(_)
            | MixedLaunch::TcGeluFwd { .. }
            | MixedLaunch::TcRes { .. } => {
                unreachable!()
            }
            MixedLaunch::TcGelu { args, .. } => {
                let cb = args
                    .cbuf()
                    .ok_or(bad("pas-mixt: argumentele mm_tc_gelu refuzate"))?;
                let q = ComputeQmd {
                    program_va: tc_gelu_va,
                    registers: tg::REGISTERS,
                    cbuf0_va: cb_va,
                    cbuf0_size: tg::CBUF_BYTES as u32,
                    grid: args.grid(),
                    block: tg::BLOCK,
                    release: None,
                }
                .to_bytes_with_shared(&tg::SHARED)?;
                let c = tg::CBUF_BYTES;
                bytes[at..at + c].copy_from_slice(&cb);
                bytes[at + c..at + c + q.len()].copy_from_slice(&q);
                qmds.push(cb_va + c as u64);
            }
        }
        at += l.slot() as usize;
    }
    Ok((bytes, qmds))
}

/// C-157 p.2 (session 234, `docs/C-157_P2_PAS_MIXT_RAPID.md`): where the OS loaded each program of the `mm_tc` family,
/// for [`pack_mixed_fast`]. 0 = not loaded (then that program is never picked). All non-zero addresses 256-aligned.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TcPrograms {
    /// `mm_tc` (the fallback; needed only if a launch falls to it).
    pub tc: u64,
    /// `mm_tc_pf` (loads ahead; any product `mm_tc` takes).
    pub pf: u64,
    /// `mm_tc_v4` (128-bit loads; only products that pass [`crate::mm_tc_v4::fits`]).
    pub v4: u64,
    /// `mm_tc_gelu` (needed only if the list holds [`MixedLaunch::TcGelu`]).
    pub gelu: u64,
}

/// Which program of the `mm_tc` family one mixed launch got.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TcPick {
    Tc,
    Pf,
    V4,
    Gelu,
    /// C-157 (session 244): a [`MixedLaunch::AttnTc`] on `attn_back_tile_tc` (32 KiB), only from [`pack_mixed_fast_attn`].
    AttnTc,
    /// C-157 (session 244): a [`MixedLaunch::AttnTc`] on `attn_back_tile_tc16` (16 KiB), only from [`pack_mixed_fast_attn`].
    AttnTc16,
    /// C-157 (session 250): a [`MixedLaunch::Attn0Tc`] on `attn_back_tile0_tc` (33 024 bytes shared), only from
    /// [`pack_mixed_fast_attn2`].
    Attn0Tc,
    /// C-157 (session 252, `docs/C-157_ATTN_BACK0_TC_V4_LEGAT.md`): a [`MixedLaunch::Attn0Tc`] on
    /// `attn_back_tile0_tc_v4` (128-bit loads / stores; only aligned shapes), only from [`pack_mixed_fast_attn3`].
    Attn0TcV4,
    /// C-157 (session 253, `docs/C-157_ATTN_BACK_TC16_V4_LEGAT.md`): a [`MixedLaunch::AttnTc`] on
    /// `attn_back_tile_tc16_v4` (128-bit loads; only aligned shapes), only from [`pack_mixed_fast_attn4`].
    AttnTc16V4,
    /// C-157 (session 253): a [`MixedLaunch::AttnTc`] on `attn_back_tile_tc16_v4pf` (128-bit loads, next tile read
    /// ahead; only aligned shapes), only from [`pack_mixed_fast_attn4`].
    AttnTc16V4pf,
    /// C-157 p.2 after os-476 (`docs/C-157_OS476.md`): a [`MixedLaunch::Tc`] on `mm_tc_v5` (v4's loop, 12 KiB
    /// shared: 4 blocks per SM at 64 KiB; only products [`crate::mm_tc_v5::fits`] takes), only from
    /// [`pack_mixed_fast_attn5`].
    V5,
    /// C-157 p.2 (session 264, `docs/C-157_MM_TC_V6_IN_PAS.md`): a [`MixedLaunch::Tc`] on `mm_tc_v6` (v5 with the f16
    /// stores of the loop paired: one 64-bit store per vector; the same launch, 128 registers, 12 KiB), only from
    /// [`pack_mixed_fast_attn6`].
    V6,
    /// C-157 p.2 (session 275, `docs/C-157_OS490_V7_IN_PAS.md`): a [`MixedLaunch::Tc`] on `mm_tc_v7` (v6 with 16 bytes
    /// of padding on every shared slice row: conflict-free reads; the same launch, 128 registers, 14 336 B shared), only
    /// from [`pack_mixed_fast_attn7`].
    V7,
    /// C-168 p.3 G7 (session 280, `docs/C-168_V8_PLAN.md`): a [`MixedLaunch::Tc`] on `mm_tc_v8` (128×128 blocks of
    /// 256 threads, 128 registers, 24 576 B shared), only from [`pack_mixed_fast_attn8`].
    V8,
    /// C-168 p.3 G7 (session 280): a [`MixedLaunch::Tc`] on `mm_tc_v8n` (128×64 blocks of 128 threads, 144 registers,
    /// 18 432 B shared), only from [`pack_mixed_fast_attn8`].
    V8n,
    /// C-168 p.4 step 4 (session 289, `docs/C-168_ATTN_FWD_TC_PLAN.md` §11): a [`MixedLaunch::AttnFwdTc`] on
    /// `attn_fwd_tc` (120 registers, 27 648 B shared, the grid in pairs), only from [`pack_mixed_fast_attn9`].
    AttnFwdTc,
    /// C-168 p.5 P5b (session 291): a [`MixedLaunch::TcGelu`] on `mm_tc_v7_gelu`, only from [`pack_mixed_fast_attn10`].
    V7Gelu,
    /// C-168 p.5 P5b (session 291): a [`MixedLaunch::TcGelu`] on `mm_tc_v8_gelu`, only from [`pack_mixed_fast_attn10`].
    V8Gelu,
    /// C-168 p.5 P5b (session 291): a [`MixedLaunch::TcGelu`] on `mm_tc_v8n_gelu`, only from [`pack_mixed_fast_attn10`].
    V8nGelu,
    /// C-168 p.3 P3g (session 292, `docs/C-168_V8R.md` §6): a [`MixedLaunch::Tc`] on `mm_tc_v8r` (v8 with fewer register
    /// copies: 120 registers, v8's block, grid and shared memory) where the waves pick v8, only from
    /// [`pack_mixed_fast_attn11`].
    V8r,
    /// C-168 p.5 P5c (session 293): a [`MixedLaunch::TcGeluFwd`] on `mm_tc_v7_geluf`, only from [`pack_mixed_fast_attn12`]
    /// (also what [`tc_pick`] gives such a launch: there is no slow `geluf` program).
    V7GeluF,
    /// C-168 p.5 P5c (session 293): a [`MixedLaunch::TcGeluFwd`] on `mm_tc_v8_geluf`, only from [`pack_mixed_fast_attn12`].
    V8GeluF,
    /// C-168 p.5 P5c (session 293): a [`MixedLaunch::TcGeluFwd`] on `mm_tc_v8n_geluf`, only from [`pack_mixed_fast_attn12`].
    V8nGeluF,
    /// C-168 p.5 P5d (session 294): a [`MixedLaunch::TcRes`] on `mm_tc_v7_res`, only from [`pack_mixed_fast_attn13`]
    /// (also what [`tc_pick`] gives such a launch: there is no slow `_res` program).
    V7Res,
    /// C-168 p.5 P5d (session 294): a [`MixedLaunch::TcRes`] on `mm_tc_v8_res`, only from [`pack_mixed_fast_attn13`].
    V8Res,
    /// C-168 p.5 P5d (session 294): a [`MixedLaunch::TcRes`] on `mm_tc_v8n_res`, only from [`pack_mixed_fast_attn13`].
    V8nRes,
    /// C-168 p.5 P5d (session 294): a [`MixedLaunch::TcRes`] on `mm_tc_v8r_res` (where the waves pick v8 and `mm_tc_v8r`
    /// is loaded), only from [`pack_mixed_fast_attn13`].
    V8rRes,
    /// C-168 p.3 step 3 (session 297, `docs/C-168_P3_V9_IN_PAS.md`): a plain [`MixedLaunch::Tc`] (no TA / TB) the
    /// waves give to `mm_tc_v8` / `mm_tc_v8r`, on `mm_tc_v9_nn` (128×128, 136 registers), only from
    /// [`pack_mixed_fast_attn14`].
    V9Nn,
    /// C-168 p.3 step 3: as [`TcPick::V9Nn`], a TB product on `mm_tc_v9_nt`.
    V9Nt,
    /// C-168 p.3 step 3: as [`TcPick::V9Nn`], a TA product on `mm_tc_v9_tn`.
    V9Tn,
    /// C-168 p.3 step 3: a plain [`MixedLaunch::Tc`] (no TA / TB) the waves give to `mm_tc_v8n`, on `mm_tc_v9n_nn`
    /// (128×64, 168 registers), only from [`pack_mixed_fast_attn14`].
    V9nNn,
    /// C-168 p.3 step 3: as [`TcPick::V9nNn`], a TB product on `mm_tc_v9n_nt`.
    V9nNt,
    /// C-168 p.3 step 3: as [`TcPick::V9nNn`], a TA product on `mm_tc_v9n_tn`.
    V9nTn,
}

/// C-168 p.3 G7 (session 280): where the OS loaded `mm_tc_v8` / `mm_tc_v8n` (both 256-aligned, non-zero), the active
/// SMs and the rates for [`crate::mm_tc_v8::pick`], for [`pack_mixed_fast_attn8`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct V8Programs {
    pub v8: u64,
    pub v8n: u64,
    pub sms: u32,
    pub rates: crate::mm_tc_v8::Rates,
}

/// C-157 (session 253, `docs/C-157_ATTN_BACK_TC16_V4_LEGAT.md`): the fast variant of the second tensor-core attention
/// backward program (dQ, dK, dV) the OS loaded, and where (256-aligned, non-zero), for [`pack_mixed_fast_attn4`]. Only
/// one: the winner of the board probe P2zq. Both do tc16's arithmetic (the same CPU model) with tc16's shared memory,
/// grid, block and cbuf; they differ in registers. Only aligned shapes ([`crate::attn_back_tile_tc16_v4::fits_cbuf`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnTcFast {
    /// `attn_back_tile_tc16_v4` (72 registers) at this address.
    V4(u64),
    /// `attn_back_tile_tc16_v4pf` (104 registers) at this address.
    V4pf(u64),
}

impl AttnTcFast {
    pub fn va(self) -> u64 {
        match self {
            AttnTcFast::V4(v) | AttnTcFast::V4pf(v) => v,
        }
    }

    pub fn registers(self) -> u32 {
        match self {
            AttnTcFast::V4(_) => crate::attn_back_tile_tc16_v4::REGISTERS,
            AttnTcFast::V4pf(_) => crate::attn_back_tile_tc16_v4pf::REGISTERS,
        }
    }

    pub fn shared(self) -> SharedMemory {
        match self {
            AttnTcFast::V4(_) => crate::attn_back_tile_tc16_v4::SHARED,
            AttnTcFast::V4pf(_) => crate::attn_back_tile_tc16_v4pf::SHARED,
        }
    }

    pub fn pick(self) -> TcPick {
        match self {
            AttnTcFast::V4(_) => TcPick::AttnTc16V4,
            AttnTcFast::V4pf(_) => TcPick::AttnTc16V4pf,
        }
    }
}

/// C-157 (session 252, `docs/C-157_ATTN_BACK0_TC_V4_LEGAT.md`): where the OS loaded the two tensor-core dS programs
/// of the attention backward, for [`pack_mixed_fast_attn3`] (256-aligned; 0 = not loaded). An
/// [`MixedLaunch::Attn0Tc`] goes to `v4` when it is loaded and [`crate::attn_back_tile0_tc_v4::fits_cbuf`] says yes,
/// else to `tc`. Both do the same arithmetic (the same CPU model) with the same QMD; only the program address differs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Attn0Programs {
    /// `attn_back_tile0_tc` (any shape `attn_back_tile0_tc` takes).
    pub tc: u64,
    /// `attn_back_tile0_tc_v4` (only aligned shapes).
    pub v4: u64,
}

/// C-157 (session 244, `docs/C-157_ATTN_BACK_TC.md` §5–6): which tensor-core attention program the OS loaded, and
/// where, for [`pack_mixed_fast_attn`]. Both do the same arithmetic (the same CPU model); they differ in shared memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnTcProgram {
    /// `attn_back_tile_tc` (48 registers, 32 768 bytes shared) at this address.
    Tc(u64),
    /// `attn_back_tile_tc16` (48 registers, 16 384 bytes shared) at this address.
    Tc16(u64),
}

impl AttnTcProgram {
    pub fn va(self) -> u64 {
        match self {
            AttnTcProgram::Tc(v) | AttnTcProgram::Tc16(v) => v,
        }
    }

    pub fn registers(self) -> u32 {
        match self {
            AttnTcProgram::Tc(_) => crate::attn_back_tile_tc::REGISTERS,
            AttnTcProgram::Tc16(_) => crate::attn_back_tile_tc16::REGISTERS,
        }
    }

    pub fn shared(self) -> SharedMemory {
        match self {
            AttnTcProgram::Tc(_) => crate::attn_back_tile_tc::SHARED,
            AttnTcProgram::Tc16(_) => crate::attn_back_tile_tc16::SHARED,
        }
    }

    pub fn pick(self) -> TcPick {
        match self {
            AttnTcProgram::Tc(_) => TcPick::AttnTc,
            AttnTcProgram::Tc16(_) => TcPick::AttnTc16,
        }
    }
}

impl TcPick {
    pub fn name(self) -> &'static str {
        match self {
            TcPick::Tc => "mm_tc",
            TcPick::Pf => "mm_tc_pf",
            TcPick::V4 => "mm_tc_v4",
            TcPick::V5 => "mm_tc_v5",
            TcPick::V6 => "mm_tc_v6",
            TcPick::V7 => "mm_tc_v7",
            TcPick::V8 => "mm_tc_v8",
            TcPick::V8n => "mm_tc_v8n",
            TcPick::Gelu => "mm_tc_gelu",
            TcPick::AttnTc => "attn_back_tile_tc",
            TcPick::AttnTc16 => "attn_back_tile_tc16",
            TcPick::Attn0Tc => "attn_back_tile0_tc",
            TcPick::Attn0TcV4 => "attn_back_tile0_tc_v4",
            TcPick::AttnTc16V4 => "attn_back_tile_tc16_v4",
            TcPick::AttnTc16V4pf => "attn_back_tile_tc16_v4pf",
            TcPick::AttnFwdTc => "attn_fwd_tc",
            TcPick::V7Gelu => "mm_tc_v7_gelu",
            TcPick::V8Gelu => "mm_tc_v8_gelu",
            TcPick::V8nGelu => "mm_tc_v8n_gelu",
            TcPick::V8r => "mm_tc_v8r",
            TcPick::V7GeluF => "mm_tc_v7_geluf",
            TcPick::V8GeluF => "mm_tc_v8_geluf",
            TcPick::V8nGeluF => "mm_tc_v8n_geluf",
            TcPick::V7Res => "mm_tc_v7_res",
            TcPick::V8Res => "mm_tc_v8_res",
            TcPick::V8nRes => "mm_tc_v8n_res",
            TcPick::V8rRes => "mm_tc_v8r_res",
            TcPick::V9Nn => "mm_tc_v9_nn",
            TcPick::V9Nt => "mm_tc_v9_nt",
            TcPick::V9Tn => "mm_tc_v9_tn",
            TcPick::V9nNn => "mm_tc_v9n_nn",
            TcPick::V9nNt => "mm_tc_v9n_nt",
            TcPick::V9nTn => "mm_tc_v9n_tn",
        }
    }
}

/// The rule of [`pack_mixed_fast`]: a [`MixedLaunch::Tc`] goes to `mm_tc_v4` if it is loaded and the product fits
/// (aligned 128-bit loads), else to `mm_tc_pf` if loaded, else to `mm_tc`; a [`MixedLaunch::TcGelu`] to `mm_tc_gelu`;
/// an F32 launch gets `None`. The three `mm_tc*` do the same arithmetic (same bits in SIMULARE; on the board proven for
/// `mm_tc_pf` in os-437, `mm_tc_v4` waits for os-438).
pub fn tc_pick(l: &MixedLaunch, progs: &TcPrograms) -> Option<TcPick> {
    match l {
        MixedLaunch::Std(_) => None,
        MixedLaunch::TcGelu { .. } => Some(TcPick::Gelu),
        MixedLaunch::AttnTc(_) => Some(TcPick::AttnTc),
        MixedLaunch::Attn0Tc(_) => Some(TcPick::Attn0Tc),
        MixedLaunch::AttnFwdTc(_) => Some(TcPick::AttnFwdTc),
        MixedLaunch::TcGeluFwd { .. } => Some(TcPick::V7GeluF),
        MixedLaunch::TcRes { .. } => Some(TcPick::V7Res),
        MixedLaunch::Tc { args, .. } => Some(if progs.v4 != 0 && crate::mm_tc_v4::fits(args) {
            TcPick::V4
        } else if progs.pf != 0 {
            TcPick::Pf
        } else {
            TcPick::Tc
        }),
    }
}

/// [`pack_mixed_gelu`] with the **fast** `mm_tc` programs ([`tc_pick`]) and, with `step_bytes = Some(s)`, **one**
/// shared-memory step `s` of the SM for every launch of the list (`MIN = TARGET = s`, as [`pack_with_sm_step`]; refused
/// before anything is sent if `s` is not 8/16/32/64 KiB or is below one program's shared memory). The control zone
/// has the same size and the same cbufs as [`pack_mixed_gelu`]; with `pf = v4 = 0` and `None` it is the same bytes.
/// Returns the zone, the QMD addresses and the pick of every launch (`None` = F32 list launch), for the report rows.
/// SIMULARE only; that more blocks per SM run at 64 KiB is measured for the F32 list (os-431), DEDUS for `mm_tc*`.
#[allow(clippy::type_complexity)]
pub fn pack_mixed_fast(
    launches: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    step_bytes: Option<u32>,
    zone_va: u64,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    pack_mixed_fast_attn(launches, prog_va, progs, None, step_bytes, zone_va)
}

/// C-157 (session 244, `docs/C-157_ATTN_BACK_TC.md` §5): [`pack_mixed_fast`] for a list that may hold
/// [`MixedLaunch::AttnTc`] ([`attn_tc_list`]): `attn` = which tensor-core attention program the OS loaded and where
/// (256-aligned, non-zero; `None` only when the list has no `AttnTc`). An `AttnTc` launch takes [`SLOT_TC`] bytes:
/// its cbuf (0x800, arguments at 0x700) then its QMD (that program's registers and shared memory, 1 barrier, blocks of
/// 256, the same grid); its pick is [`AttnTcProgram::pick`]. With `None` and no `AttnTc` it is [`pack_mixed_fast`]
/// byte for byte.
/// SIMULARE only: nothing of `attn_back_tile_tc` has run on the board. A list with [`MixedLaunch::Attn0Tc`] is
/// refused here: use [`pack_mixed_fast_attn2`].
#[allow(clippy::type_complexity)]
pub fn pack_mixed_fast_attn(
    launches: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    attn: Option<AttnTcProgram>,
    step_bytes: Option<u32>,
    zone_va: u64,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    if launches
        .iter()
        .any(|l| matches!(l, MixedLaunch::Attn0Tc(_)))
    {
        return Err(bad(
            "pas-mixt: lista are attn_back_tile0_tc: foloseste pack_mixed_fast_attn2",
        ));
    }
    pack_mixed_fast_attn2(launches, prog_va, progs, attn, 0, step_bytes, zone_va)
}

/// C-157 (session 250, `docs/C-157_ATTN_BACK0_TC_LEGAT.md`): [`pack_mixed_fast_attn`] for a list that may also hold
/// [`MixedLaunch::Attn0Tc`] ([`attn0_tc_list`]): `attn0_va` = where the OS loaded `attn_back_tile0_tc` (256-aligned;
/// 0 = not loaded, then a list with `Attn0Tc` is refused). An `Attn0Tc` launch takes [`SLOT_TC`] bytes: its cbuf
/// (0x800, arguments at 0x700) then its QMD (56 registers, 33 024 bytes shared, 1 barrier, blocks of 256, the same
/// grid); its pick is [`TcPick::Attn0Tc`]. With `attn0_va = 0` and no `Attn0Tc` it is [`pack_mixed_fast_attn`] byte
/// for byte. SIMULARE only: nothing of `attn_back_tile0_tc` has run on the board.
#[allow(clippy::type_complexity)]
pub fn pack_mixed_fast_attn2(
    launches: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    attn: Option<AttnTcProgram>,
    attn0_va: u64,
    step_bytes: Option<u32>,
    zone_va: u64,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    pack_mixed_fast_attn3(
        launches,
        prog_va,
        progs,
        attn,
        Attn0Programs {
            tc: attn0_va,
            v4: 0,
        },
        step_bytes,
        zone_va,
    )
}

/// The rule of [`pack_mixed_fast_attn3`] for one [`MixedLaunch::Attn0Tc`]: `attn_back_tile0_tc_v4` when it is loaded
/// and the launch's arguments (moved to 0x700) pass [`crate::attn_back_tile0_tc_v4::fits_cbuf`], else
/// `attn_back_tile0_tc`. Arguments `attn_back_tile0_tc` refuses also give [`TcPick::Attn0Tc`] (refused later, as before).
fn attn0_pick(l: &MixedLaunch, attn0: Attn0Programs) -> TcPick {
    match l {
        MixedLaunch::Attn0Tc(x) if attn0.v4 != 0 => {
            match crate::attn_back_tile0_tc::cbuf_from_f32(&x.cbuf) {
                Some(cb) if crate::attn_back_tile0_tc_v4::fits_cbuf(&cb) => TcPick::Attn0TcV4,
                _ => TcPick::Attn0Tc,
            }
        }
        _ => TcPick::Attn0Tc,
    }
}

/// C-157 (session 252, `docs/C-157_ATTN_BACK0_TC_V4_LEGAT.md`): [`pack_mixed_fast_attn2`] with **two** dS programs:
/// every [`MixedLaunch::Attn0Tc`] goes to `attn0.v4` (`attn_back_tile0_tc_v4`, [`TcPick::Attn0TcV4`]) when it is
/// loaded and the shape is aligned ([`crate::attn_back_tile0_tc_v4::fits_cbuf`]), else to `attn0.tc`
/// ([`TcPick::Attn0Tc`]; refused if not loaded). The QMD is the same for both (56 registers, 33 024 bytes shared,
/// 1 barrier, blocks of 256, the same grid and cbuf); only the program address differs. With `attn0.v4 = 0` it is
/// [`pack_mixed_fast_attn2`] byte for byte. SIMULARE only: nothing of `attn_back_tile0_tc*` has run on the board.
#[allow(clippy::type_complexity)]
pub fn pack_mixed_fast_attn3(
    launches: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    attn: Option<AttnTcProgram>,
    attn0: Attn0Programs,
    step_bytes: Option<u32>,
    zone_va: u64,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    pack_mixed_fast_attn4(
        launches, prog_va, progs, attn, None, attn0, step_bytes, zone_va,
    )
}

/// The rule of [`pack_mixed_fast_attn4`] for one [`MixedLaunch::AttnTc`]: the fast variant when it is loaded and the
/// launch's arguments (moved to 0x700) pass [`crate::attn_back_tile_tc16_v4::fits_cbuf`], else `None` (the program of
/// `attn`, as before). Arguments `attn_back_tile_tc` refuses also give `None` (refused later, as before).
fn attn_fast_pick(l: &MixedLaunch, fast: Option<AttnTcFast>) -> Option<TcPick> {
    match (l, fast) {
        (MixedLaunch::AttnTc(x), Some(f)) => match crate::attn_back_tile_tc::cbuf_from_f32(&x.cbuf)
        {
            Some(cb) if crate::attn_back_tile_tc16_v4::fits_cbuf(&cb) => Some(f.pick()),
            _ => None,
        },
        _ => None,
    }
}

/// C-157 (session 253, `docs/C-157_ATTN_BACK_TC16_V4_LEGAT.md`): [`pack_mixed_fast_attn3`] with the **fast variant**
/// of the second attention program: every [`MixedLaunch::AttnTc`] goes to `attn_fast` (`attn_back_tile_tc16_v4` or
/// `_v4pf`, [`TcPick::AttnTc16V4`] / [`TcPick::AttnTc16V4pf`]) when it is loaded and the shape is aligned
/// ([`crate::attn_back_tile_tc16_v4::fits_cbuf`]), else to `attn` (refused if `None`). The fast QMD: that variant's
/// registers, tc16's shared memory (16 KiB, 1 barrier), blocks of 256, the same grid and cbuf; only the program
/// address and the register count differ from a tc16 QMD. With `attn_fast = None` it is [`pack_mixed_fast_attn3`]
/// byte for byte. SIMULARE only: nothing of `attn_back_tile_tc16*` has run on the board.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn pack_mixed_fast_attn4(
    launches: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    attn: Option<AttnTcProgram>,
    attn_fast: Option<AttnTcFast>,
    attn0: Attn0Programs,
    step_bytes: Option<u32>,
    zone_va: u64,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    pack_mixed_fast_attn5(
        launches, prog_va, progs, 0, attn, attn_fast, attn0, step_bytes, zone_va,
    )
}

/// C-157 p.2 after os-476 (`docs/C-157_OS476.md`): [`pack_mixed_fast_attn4`] with **`mm_tc_v5`** as well:
/// `v5_va` = where the OS loaded `mm_tc_v5` (256-aligned; 0 = not loaded). Every [`MixedLaunch::Tc`] whose product
/// passes [`crate::mm_tc_v5::fits`] (= `mm_tc_v4::fits`) goes to `mm_tc_v5` ([`TcPick::V5`]) when it is loaded;
/// otherwise the rule of [`tc_pick`] (v4 → pf → tc) is unchanged. The v5 QMD: 128 registers, **12 KiB** shared
/// (`mm_tc_v5::SHARED`, 1 barrier), `mm_tc`'s block, grid and cbuf; only the program address and the shared size
/// differ from a v4 QMD. With `v5_va = 0` it is [`pack_mixed_fast_attn4`] byte for byte.
/// On the board: `mm_tc_v5` gave the same bits as `mm_tc` in os-476 (5 / 5 aligned sets, qkv-513 ×1,41 over v4 at
/// 64 KiB); the whole step with v5 is SIMULARE only until the OS runs it.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn pack_mixed_fast_attn5(
    launches: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    v5_va: u64,
    attn: Option<AttnTcProgram>,
    attn_fast: Option<AttnTcFast>,
    attn0: Attn0Programs,
    step_bytes: Option<u32>,
    zone_va: u64,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    pack_mixed_fast_attn6(
        launches, prog_va, progs, v5_va, 0, attn, attn_fast, attn0, step_bytes, zone_va,
    )
}

/// C-157 p.2 (session 264, `docs/C-157_MM_TC_V6_IN_PAS.md`): [`pack_mixed_fast_attn5`] with **`mm_tc_v6`** as well:
/// `v6_va` = where the OS loaded `mm_tc_v6` (256-aligned; 0 = not loaded). Every [`MixedLaunch::Tc`] whose product
/// passes [`crate::mm_tc_v6::fits`] (= `mm_tc_v4::fits`) goes to `mm_tc_v6` ([`TcPick::V6`]) when it is loaded, before
/// `mm_tc_v5`; otherwise the rule of [`pack_mixed_fast_attn5`] (v5 → v4 → pf → tc) is unchanged. The v6 QMD = the v5
/// QMD (128 registers, 12 KiB shared, `mm_tc`'s block, grid and cbuf) with only the program address changed. With
/// `v6_va = 0` it is [`pack_mixed_fast_attn5`] byte for byte. `mm_tc_v6` has not run on the board yet (probe P2zzg):
/// the OS should load it in the step only after that probe gives `mm_tc`'s bits. SIMULARE only.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn pack_mixed_fast_attn6(
    launches: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    v5_va: u64,
    v6_va: u64,
    attn: Option<AttnTcProgram>,
    attn_fast: Option<AttnTcFast>,
    attn0: Attn0Programs,
    step_bytes: Option<u32>,
    zone_va: u64,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    pack_mixed_fast_attn7(
        launches, prog_va, progs, v5_va, v6_va, 0, attn, attn_fast, attn0, step_bytes, zone_va,
    )
}

/// C-157 p.2 (session 275, `docs/C-157_OS490_V7_IN_PAS.md`): [`pack_mixed_fast_attn6`] with **`mm_tc_v7`** as well:
/// `v7_va` = where the OS loaded `mm_tc_v7` (256-aligned; 0 = not loaded). Every [`MixedLaunch::Tc`] whose product
/// passes [`crate::mm_tc_v7::fits`] (= `mm_tc_v4::fits`) goes to `mm_tc_v7` ([`TcPick::V7`]) when it is loaded, before
/// `mm_tc_v6`; otherwise the rule of [`pack_mixed_fast_attn6`] (v6 → v5 → v4 → pf → tc) is unchanged. The v7 QMD = the
/// v6 QMD (128 registers, `mm_tc`'s block, grid and cbuf) with the program address and the shared size
/// (`mm_tc_v7::SHARED`, 14 336 B) changed. With `v7_va = 0` it is [`pack_mixed_fast_attn6`] byte for byte.
/// On the board: `mm_tc_v7` gave `mm_tc`'s bits in os-486 / os-490 (7 / 7 aligned sets) and is the fastest at 64 KiB
/// on the forward, dX and dW sets (os-490); the whole step with v7 is SIMULARE only until the OS runs it.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn pack_mixed_fast_attn7(
    launches: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    v5_va: u64,
    v6_va: u64,
    v7_va: u64,
    attn: Option<AttnTcProgram>,
    attn_fast: Option<AttnTcFast>,
    attn0: Attn0Programs,
    step_bytes: Option<u32>,
    zone_va: u64,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    pack_mixed_fast_attn8(
        launches, prog_va, progs, v5_va, v6_va, v7_va, None, attn, attn_fast, attn0, step_bytes,
        zone_va,
    )
}

/// C-168 p.3 G7 (session 280, `docs/C-168_V8_PLAN.md`): [`pack_mixed_fast_attn7`] with **`mm_tc_v8` / `mm_tc_v8n`** as
/// well (`v8`; `None` = not loaded). Every [`MixedLaunch::Tc`] whose product passes [`crate::mm_tc_v8::fits`] (=
/// `mm_tc_v4::fits`) takes the program [`crate::mm_tc_v8::pick`] gives by waves among v7 (only if `v7_va != 0`), v8
/// and v8n; otherwise the rule of [`pack_mixed_fast_attn7`] is unchanged. The v8 / v8n QMD = `mm_tc`'s cbuf (the same 48
/// bytes of arguments) with their own program, registers (128 / 144), block (256 / 128 threads), grid
/// ([`crate::mm_tc_v8::grid`] / [`crate::mm_tc_v8::grid_n`]) and shared memory (24 576 / 18 432 B). With `v8 = None` it is
/// [`pack_mixed_fast_attn7`] byte for byte. **SIMULARE only:** v8 / v8n have not run on the board (proba `--mm-tc-v8`,
/// G4–G6, comes first), and the rates the pick uses ([`crate::mm_tc_v8::RATES_PLAN`]) are DEDUS until it does.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn pack_mixed_fast_attn8(
    launches: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    v5_va: u64,
    v6_va: u64,
    v7_va: u64,
    v8: Option<V8Programs>,
    attn: Option<AttnTcProgram>,
    attn_fast: Option<AttnTcFast>,
    attn0: Attn0Programs,
    step_bytes: Option<u32>,
    zone_va: u64,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    pack_mixed_fast_attn8k(
        launches, prog_va, progs, v5_va, v6_va, v7_va, v8, 0, attn, attn_fast, attn0, step_bytes,
        zone_va,
    )
}

/// C-168 p.3 after os-503 (session 288, `docs/C-168_OS503_G7.md`): [`pack_mixed_fast_attn8`] with the long-sum guard
/// `long_k` ([`crate::mm_tc_v8::pick_long_k`]): an aligned product with `k ≥ long_k` goes to `mm_tc_v7` when it is
/// loaded (`v7_va != 0`) instead of the program the waves pick. In the #513 step that is the head's dX alone (k =
/// 16 384) with [`crate::mm_tc_v8::LONG_K_OS503`]. `long_k = 0` (or `v8 = None`, or `v7_va = 0`) = [`pack_mixed_fast_attn8`]
/// byte for byte. Same bits either way. **SIMULARE only** (T304); the step with the guard has not run on the board.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn pack_mixed_fast_attn8k(
    launches: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    v5_va: u64,
    v6_va: u64,
    v7_va: u64,
    v8: Option<V8Programs>,
    long_k: u32,
    attn: Option<AttnTcProgram>,
    attn_fast: Option<AttnTcFast>,
    attn0: Attn0Programs,
    step_bytes: Option<u32>,
    zone_va: u64,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    pack_mixed_fast_attn9(
        launches, prog_va, progs, v5_va, v6_va, v7_va, v8, long_k, 0, attn, attn_fast, attn0,
        step_bytes, zone_va,
    )
}

/// C-168 p.4 step 4 (session 289, `docs/C-168_ATTN_FWD_TC_PLAN.md` §11): [`pack_mixed_fast_attn8k`] with the
/// **attention forward on the tensor cores** as well: `attn_fwd_va` = where the OS loaded `attn_fwd_tc` (256-aligned;
/// 0 = not loaded, then a list with [`MixedLaunch::AttnFwdTc`] is refused before anything is sent). An `AttnFwdTc`
/// launch ([`attn_fwd_tc_list`]) takes [`SLOT_TC`] bytes: its cbuf (0x800, arguments at 0x700) then its QMD
/// (`attn_fwd_tc::REGISTERS` = 120, `attn_fwd_tc::SHARED` = 27 648 B, 1 barrier, blocks of 256, the grid in pairs);
/// its pick is [`TcPick::AttnFwdTc`]. With `attn_fwd_va = 0` and no `AttnFwdTc` it is [`pack_mixed_fast_attn8k`] byte
/// for byte. **SIMULARE only** for the step (T305); `attn_fwd_tc` alone passed on the board in os-504.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn pack_mixed_fast_attn9(
    launches: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    v5_va: u64,
    v6_va: u64,
    v7_va: u64,
    v8: Option<V8Programs>,
    long_k: u32,
    attn_fwd_va: u64,
    attn: Option<AttnTcProgram>,
    attn_fast: Option<AttnTcFast>,
    attn0: Attn0Programs,
    step_bytes: Option<u32>,
    zone_va: u64,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    pack_mixed_fast_attn10(
        launches,
        prog_va,
        progs,
        v5_va,
        v6_va,
        v7_va,
        v8,
        long_k,
        attn_fwd_va,
        None,
        attn,
        attn_fast,
        attn0,
        step_bytes,
        zone_va,
    )
}

/// C-168 p.5 P5b (session 291, `docs/C-168_P5_LIPIRE_PLAN.md` §7): where the OS loaded the GELU' variants of the fast
/// `mm_tc` programs (`mm_tc_v7_gelu` / `mm_tc_v8_gelu` / `mm_tc_v8n_gelu`, [`crate::mm_tc_fast_gelu`]); 0 = not
/// loaded. All 256-aligned.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GeluFast {
    pub v7: u64,
    pub v8: u64,
    pub v8n: u64,
}

/// C-168 p.5 P5b (session 291, `docs/C-168_P5_LIPIRE_PLAN.md` §7): [`pack_mixed_fast_attn9`] with the **GELU' variants
/// of the fast programs** as well (`gelu_fast`; `None` = not loaded = [`pack_mixed_fast_attn9`] byte for byte). A
/// [`MixedLaunch::TcGelu`] (a [`Plan::with_fused_gelu`] plan: "proj-dX" + GELU's backward) whose product passes
/// [`crate::mm_tc_v8::fits`] takes the GELU' variant of the program the same product would take without GELU
/// ([`crate::mm_tc_v8::pick_long_k`] with `v8`, else `mm_tc_v7` when `v7_va != 0`): [`TcPick::V7Gelu`] /
/// [`TcPick::V8Gelu`] / [`TcPick::V8nGelu`] — that program's block, grid, shared memory, its own registers, the cbuf of
/// `mm_tc_gelu` (u at the bias slot). When that variant is not loaded (0) the list is **refused** before anything is
/// sent (no silent fall to the slow `mm_tc_gelu`). Unaligned `TcGelu` launches stay on `mm_tc_gelu`. Same bits as
/// `mm_tc_gelu` (the same product, the same store). **SIMULARE only** (T307); none of the three has run on the board.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn pack_mixed_fast_attn10(
    launches: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    v5_va: u64,
    v6_va: u64,
    v7_va: u64,
    v8: Option<V8Programs>,
    long_k: u32,
    attn_fwd_va: u64,
    gelu_fast: Option<GeluFast>,
    attn: Option<AttnTcProgram>,
    attn_fast: Option<AttnTcFast>,
    attn0: Attn0Programs,
    step_bytes: Option<u32>,
    zone_va: u64,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    pack_mixed_fast_attn11(
        launches,
        prog_va,
        progs,
        v5_va,
        v6_va,
        v7_va,
        v8,
        long_k,
        attn_fwd_va,
        gelu_fast,
        0,
        attn,
        attn_fast,
        attn0,
        step_bytes,
        zone_va,
    )
}

/// C-168 p.3 P3g (session 292, `docs/C-168_V8R.md` §6): [`pack_mixed_fast_attn10`] with `mm_tc_v8r` as well:
/// `v8r_va` = where the OS loaded it (256-aligned; 0 = not loaded = [`pack_mixed_fast_attn10`] byte for byte). Every
/// [`MixedLaunch::Tc`] the waves give to `mm_tc_v8` ([`crate::mm_tc_v8::pick_long_k`], the same rates, so the v7 / v8 /
/// v8n split does not change) goes to `mm_tc_v8r` instead: [`TcPick::V8r`], v8's grid, block and shared memory,
/// [`crate::mm_tc_v8r::REGISTERS`] (120) in the QMD, the same cbuf. `mm_tc_v8n` and the GELU' variants are not
/// touched. `v8r_va ≠ 0` without `v8` is refused before anything is sent. Same bits as `mm_tc_v8` (= `mm_tc`; on the
/// board v8r gave `mm_tc`'s bits in os-505). **SIMULARE only** (T309) for the step.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn pack_mixed_fast_attn11(
    launches: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    v5_va: u64,
    v6_va: u64,
    v7_va: u64,
    v8: Option<V8Programs>,
    long_k: u32,
    attn_fwd_va: u64,
    gelu_fast: Option<GeluFast>,
    v8r_va: u64,
    attn: Option<AttnTcProgram>,
    attn_fast: Option<AttnTcFast>,
    attn0: Attn0Programs,
    step_bytes: Option<u32>,
    zone_va: u64,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    pack_mixed_fast_attn12(
        launches,
        prog_va,
        progs,
        v5_va,
        v6_va,
        v7_va,
        v8,
        long_k,
        attn_fwd_va,
        gelu_fast,
        v8r_va,
        None,
        attn,
        attn_fast,
        attn0,
        step_bytes,
        zone_va,
    )
}

/// C-168 p.5 P5c (session 293, `docs/C-168_P5_LIPIRE_PLAN.md` §9): where the OS loaded the `geluf` variants of the fast
/// `mm_tc` programs (`mm_tc_v7_geluf` / `mm_tc_v8_geluf` / `mm_tc_v8n_geluf`, [`crate::mm_tc_fast_gelu_fwd`]); 0 = not
/// loaded. All 256-aligned.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GeluFwdFast {
    pub v7: u64,
    pub v8: u64,
    pub v8n: u64,
}

/// C-168 p.5 P5c: the `geluf` variant of the program the same product would take as a plain [`MixedLaunch::Tc`] in
/// [`pack_mixed_fast_attn12`] (the waves with `v8`, else `mm_tc_v7`); `mm_tc_v8r` has no `geluf` variant, so where the
/// waves pick v8 it is `mm_tc_v8_geluf`. `None` = that program has no `geluf` variant (unaligned, or v7 / v8 not given).
fn geluf_pick(
    args: &crate::mm_tc::Args,
    v8: Option<V8Programs>,
    v7_va: u64,
    long_k: u32,
) -> Option<TcPick> {
    use crate::mm_tc_v8 as t8;
    match v8 {
        Some(p8) if t8::fits(args) => Some(
            match t8::pick_long_k(args, p8.sms, p8.rates, v7_va != 0, long_k) {
                t8::Pick::V7 => TcPick::V7GeluF,
                t8::Pick::V8 => TcPick::V8GeluF,
                t8::Pick::V8n => TcPick::V8nGeluF,
            },
        ),
        _ if v7_va != 0 && crate::mm_tc_v7::fits(args) => Some(TcPick::V7GeluF),
        _ => None,
    }
}

/// C-168 p.5 P5c (session 293, `docs/C-168_P5_LIPIRE_PLAN.md` §9): [`pack_mixed_fast_attn11`] with the **`geluf`
/// variants** of the fast programs as well (`gelu_fwd`; `None` = [`pack_mixed_fast_attn11`] byte for byte, and then a
/// list with [`MixedLaunch::TcGeluFwd`] is refused). A `TcGeluFwd` (a [`Plan::with_fused_gelu_fwd`] plan: "fc" + the
/// forward GELU) takes the `geluf` variant of the program the same product takes without GELU ([`geluf_pick`]):
/// [`TcPick::V7GeluF`] / [`TcPick::V8GeluF`] / [`TcPick::V8nGeluF`] — that program's block, grid, shared memory, its
/// own registers, `mm_tc`'s cbuf with `act` at 0x730. A product with no `geluf` variant (unaligned: there is no slow
/// `geluf` program) or a variant not loaded (0) is **refused** before anything is sent. Same bits as "fc" + `gelu_tr`
/// (the same product, `gelu_tr` mode 0 on the value written). **SIMULARE only** (T310); none of the three has run on
/// the board.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn pack_mixed_fast_attn12(
    launches: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    v5_va: u64,
    v6_va: u64,
    v7_va: u64,
    v8: Option<V8Programs>,
    long_k: u32,
    attn_fwd_va: u64,
    gelu_fast: Option<GeluFast>,
    v8r_va: u64,
    gelu_fwd: Option<GeluFwdFast>,
    attn: Option<AttnTcProgram>,
    attn_fast: Option<AttnTcFast>,
    attn0: Attn0Programs,
    step_bytes: Option<u32>,
    zone_va: u64,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    pack_mixed_fast_attn13(
        launches,
        prog_va,
        progs,
        v5_va,
        v6_va,
        v7_va,
        v8,
        long_k,
        attn_fwd_va,
        gelu_fast,
        v8r_va,
        gelu_fwd,
        None,
        attn,
        attn_fast,
        attn0,
        step_bytes,
        zone_va,
    )
}

/// C-168 p.5 P5d (session 294, `docs/C-168_P5_LIPIRE_PLAN.md` §12): where the OS loaded the `_res` variants of the fast
/// `mm_tc` programs (`mm_tc_v7_res` / `mm_tc_v8_res` / `mm_tc_v8n_res` / `mm_tc_v8r_res`, [`crate::mm_tc_fast_res`]);
/// 0 = not loaded. All 256-aligned.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResFast {
    pub v7: u64,
    pub v8: u64,
    pub v8n: u64,
    pub v8r: u64,
}

/// C-168 p.5 P5d: the `_res` variant of the program the same product would take as a plain [`MixedLaunch::Tc`] in
/// [`pack_mixed_fast_attn13`] (the waves with `v8`, else `mm_tc_v7`; v8 → `mm_tc_v8r_res` when `mm_tc_v8r` is loaded,
/// as a plain launch would go to `mm_tc_v8r`). `None` = that program has no `_res` variant (unaligned, or v7 / v8 not
/// given).
fn res_pick(
    args: &crate::mm_tc::Args,
    v8: Option<V8Programs>,
    v7_va: u64,
    long_k: u32,
    v8r_va: u64,
) -> Option<TcPick> {
    use crate::mm_tc_v8 as t8;
    match v8 {
        Some(p8) if t8::fits(args) => Some(
            match t8::pick_long_k(args, p8.sms, p8.rates, v7_va != 0, long_k) {
                t8::Pick::V7 => TcPick::V7Res,
                t8::Pick::V8 if v8r_va != 0 => TcPick::V8rRes,
                t8::Pick::V8 => TcPick::V8Res,
                t8::Pick::V8n => TcPick::V8nRes,
            },
        ),
        _ if v7_va != 0 && crate::mm_tc_v7::fits(args) => Some(TcPick::V7Res),
        _ => None,
    }
}

/// C-168 p.5 P5d (session 294, `docs/C-168_P5_LIPIRE_PLAN.md` §12): [`pack_mixed_fast_attn12`] with the **`_res`
/// variants** of the fast programs as well (`res_fwd`; `None` = [`pack_mixed_fast_attn12`] byte for byte, and then a
/// list with [`MixedLaunch::TcRes`] is refused). A `TcRes` (a [`Plan::with_fused_res_fwd`] plan: "out" / "proj" + the
/// forward residual) takes the `_res` variant of the program the same product takes without it ([`res_pick`]):
/// [`TcPick::V7Res`] / [`TcPick::V8Res`] / [`TcPick::V8nRes`] / [`TcPick::V8rRes`] — that program's block, grid,
/// shared memory, its own registers, `mm_tc`'s cbuf with `res` at 0x730. A product with no `_res` variant or a variant
/// not loaded (0) is **refused** before anything is sent. Same bits as the product + `vadd`. **SIMULARE only** (T311);
/// none of the four has run on the board.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn pack_mixed_fast_attn13(
    launches: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    v5_va: u64,
    v6_va: u64,
    v7_va: u64,
    v8: Option<V8Programs>,
    long_k: u32,
    attn_fwd_va: u64,
    gelu_fast: Option<GeluFast>,
    v8r_va: u64,
    gelu_fwd: Option<GeluFwdFast>,
    res_fwd: Option<ResFast>,
    attn: Option<AttnTcProgram>,
    attn_fast: Option<AttnTcFast>,
    attn0: Attn0Programs,
    step_bytes: Option<u32>,
    zone_va: u64,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    pack_mixed_fast_attn14(
        launches,
        prog_va,
        progs,
        v5_va,
        v6_va,
        v7_va,
        v8,
        long_k,
        attn_fwd_va,
        gelu_fast,
        v8r_va,
        gelu_fwd,
        res_fwd,
        None,
        attn,
        attn_fast,
        attn0,
        step_bytes,
        zone_va,
    )
}

/// C-168 p.3 step 3 (session 297, `docs/C-168_P3_V9_IN_PAS.md`): where the OS loaded the six `mm_tc_v9` programs
/// ([`crate::mm_tc_v9::PROGRAMS`]); 0 = that form is not loaded (its products stay on the program of today). All
/// 256-aligned. `nn` / `nt` / `tn` = the 128×128 programs, `n_*` = the 128×64 ones.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct V9Programs {
    pub nn: u64,
    pub nt: u64,
    pub tn: u64,
    pub n_nn: u64,
    pub n_nt: u64,
    pub n_tn: u64,
}

impl V9Programs {
    /// The six addresses, in the order of [`crate::mm_tc_v9::PROGRAMS`].
    pub fn all(&self) -> [u64; 6] {
        [self.nn, self.nt, self.tn, self.n_nn, self.n_nt, self.n_tn]
    }

    /// Where the program of a v9 pick is loaded (0 for any other pick).
    pub fn va(&self, p: TcPick) -> u64 {
        match v9_index(p) {
            Some(i) => self.all()[i],
            None => 0,
        }
    }
}

/// The index in [`crate::mm_tc_v9::PROGRAMS`] of a v9 pick.
fn v9_index(p: TcPick) -> Option<usize> {
    Some(match p {
        TcPick::V9Nn => 0,
        TcPick::V9Nt => 1,
        TcPick::V9Tn => 2,
        TcPick::V9nNn => 3,
        TcPick::V9nNt => 4,
        TcPick::V9nTn => 5,
        _ => return None,
    })
}

/// C-168 p.3 step 3: the `mm_tc_v9` program of a v9 pick.
pub fn v9_program(p: TcPick) -> Option<crate::mm_tc_v9::Program> {
    v9_index(p).map(|i| crate::mm_tc_v9::PROGRAMS[i])
}

/// C-168 p.3 step 3: the v9 pick for a plain product the waves gave to `today` (`V8` / `V8r` → 128×128, `V8n` →
/// 128×64), if [`crate::mm_tc_v9::pick`] has a program for its TA / TB bits that fits and that program is loaded.
/// `None` = the product stays on `today`.
fn v9_pick(args: &crate::mm_tc::Args, today: TcPick, v9: &V9Programs) -> Option<TcPick> {
    let narrow = match today {
        TcPick::V8 | TcPick::V8r => false,
        TcPick::V8n => true,
        _ => return None,
    };
    let prog = crate::mm_tc_v9::pick(args, narrow)?;
    let i = crate::mm_tc_v9::PROGRAMS.iter().position(|p| *p == prog)?;
    let pick = [
        TcPick::V9Nn,
        TcPick::V9Nt,
        TcPick::V9Tn,
        TcPick::V9nNn,
        TcPick::V9nNt,
        TcPick::V9nTn,
    ][i];
    (v9.all()[i] != 0).then_some(pick)
}

/// C-168 p.3 step 3 (session 297, `docs/C-168_P3_V9_IN_PAS.md`): [`pack_mixed_fast_attn13`] with **`mm_tc_v9`** as
/// well (`v9`; `None` = [`pack_mixed_fast_attn13`] byte for byte). A plain [`MixedLaunch::Tc`] the waves give to
/// `mm_tc_v8` / `mm_tc_v8r` goes to the 128×128 v9 program of its TA / TB bits, one given to `mm_tc_v8n` to the 128×64
/// one ([`crate::mm_tc_v9::pick`]: [`TcPick::V9Nn`] … [`TcPick::V9nTn`]), when that program is loaded (≠ 0) and
/// [`crate::mm_tc_v9::fits`] holds; otherwise it stays where it was. Products on `mm_tc_v7` and the GELU / residual
/// tails are not touched. The v9 QMD: that program's registers, block, grid ([`crate::mm_tc_v9::Program::grid`]) and
/// shared memory, `mm_tc`'s cbuf. Refused before anything is sent: a v9 address not 256-aligned, `v9` without `v8`.
/// Same bits as `mm_tc` (X3, T313). **SIMULARE only** (T314); `mm_tc_v9` has not run on the board — the OS should
/// load it in the step only after the probe `--mm-tc-v9` (X4) gives `mm_tc`'s bits.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn pack_mixed_fast_attn14(
    launches: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    v5_va: u64,
    v6_va: u64,
    v7_va: u64,
    v8: Option<V8Programs>,
    long_k: u32,
    attn_fwd_va: u64,
    gelu_fast: Option<GeluFast>,
    v8r_va: u64,
    gelu_fwd: Option<GeluFwdFast>,
    res_fwd: Option<ResFast>,
    v9: Option<V9Programs>,
    attn: Option<AttnTcProgram>,
    attn_fast: Option<AttnTcFast>,
    attn0: Attn0Programs,
    step_bytes: Option<u32>,
    zone_va: u64,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    if v9.is_some() && v8.is_none() {
        return Err(bad("pas-mixt: mm_tc_v9 fara mm_tc_v8 / mm_tc_v8n"));
    }
    let p9 = v9.unwrap_or_default();
    if p9.all().iter().any(|v| !v.is_multiple_of(256)) {
        return Err(bad("pas-mixt: un program mm_tc_v9 nealiniat"));
    }
    use crate::mm_tc as tc;
    use crate::mm_tc_v8 as t8;
    use crate::mm_tc_v8r as t8r;
    if let Some(p) = v8
        && (p.v8 == 0 || p.v8n == 0 || p.sms == 0 || p.rates.v8_pct == 0 || p.rates.v8n_pct == 0)
    {
        return Err(bad(
            "pas-mixt: mm_tc_v8 / mm_tc_v8n la adresa 0 sau fara SM-uri / viteze",
        ));
    }
    if v8r_va != 0 && v8.is_none() {
        return Err(bad("pas-mixt: mm_tc_v8r fara mm_tc_v8 / mm_tc_v8n"));
    }
    let (v8_va, v8n_va) = v8.map_or((0, 0), |p| (p.v8, p.v8n));
    use crate::mm_tc_fast_gelu as fg;
    use crate::mm_tc_fast_gelu_fwd as ff;
    use crate::mm_tc_gelu as tg;
    let gf = gelu_fast.unwrap_or_default();
    let gff = gelu_fwd.unwrap_or_default();
    use crate::mm_tc_fast_res as fr;
    let rf = res_fwd.unwrap_or_default();
    for l in launches {
        if let MixedLaunch::TcRes { args, .. } = l {
            if res_fwd.is_none() {
                return Err(bad(
                    "pas-mixt: lista are out / proj + rezidual (with_fused_res_fwd): foloseste pack_mixed_fast_attn13 cu ResFast",
                ));
            }
            if res_pick(&args.tc, v8, v7_va, long_k, v8r_va).is_none() {
                return Err(bad(
                    "pas-mixt: out / proj + rezidual fara varianta _res (produs nealiniat sau v7 / v8 lipsa)",
                ));
            }
        }
        if let MixedLaunch::TcGeluFwd { args, .. } = l {
            if gelu_fwd.is_none() {
                return Err(bad(
                    "pas-mixt: lista are fc+gelu (with_fused_gelu_fwd): foloseste pack_mixed_fast_attn12 cu GeluFwdFast",
                ));
            }
            if geluf_pick(&args.tc, v8, v7_va, long_k).is_none() {
                return Err(bad(
                    "pas-mixt: fc+gelu fara varianta geluf (produs nealiniat sau v7 / v8 lipsa)",
                ));
            }
        }
    }
    let attn_tc_va = attn.map_or(0, AttnTcProgram::va);
    if attn.is_some() && attn_tc_va == 0 {
        return Err(bad("pas-mixt: attn_back_tile_tc la adresa 0"));
    }
    let fast_va = attn_fast.map_or(0, AttnTcFast::va);
    if attn_fast.is_some() && fast_va == 0 {
        return Err(bad("pas-mixt: attn_back_tile_tc16_v4 la adresa 0"));
    }
    if !zone_va.is_multiple_of(256)
        || [
            progs.tc,
            progs.pf,
            progs.v4,
            progs.gelu,
            attn_tc_va,
            attn0.tc,
            attn0.v4,
            fast_va,
            v5_va,
            v6_va,
            v7_va,
            v8_va,
            v8n_va,
            attn_fwd_va,
            gf.v7,
            gf.v8,
            gf.v8n,
            v8r_va,
            gff.v7,
            gff.v8,
            gff.v8n,
            rf.v7,
            rf.v8,
            rf.v8n,
            rf.v8r,
        ]
        .iter()
        .any(|v| !v.is_multiple_of(256))
        || launches.is_empty()
    {
        return Err(bad("pas-mixt: zona de control"));
    }
    let picks: Vec<Option<TcPick>> = launches
        .iter()
        .map(|l| match (tc_pick(l, progs), attn) {
            (Some(TcPick::V7GeluF), _) => match l {
                MixedLaunch::TcGeluFwd { args, .. } => geluf_pick(&args.tc, v8, v7_va, long_k),
                _ => unreachable!(),
            },
            (Some(TcPick::V7Res), _) => match l {
                MixedLaunch::TcRes { args, .. } => res_pick(&args.tc, v8, v7_va, long_k, v8r_va),
                _ => unreachable!(),
            },
            (Some(TcPick::AttnTc), a) => attn_fast_pick(l, attn_fast)
                .or(a.map(AttnTcProgram::pick))
                .or(Some(TcPick::AttnTc)),
            (Some(TcPick::Attn0Tc), _) => Some(attn0_pick(l, attn0)),
            (Some(TcPick::Gelu), _) if gelu_fast.is_some() => match l {
                MixedLaunch::TcGelu { args, .. } => {
                    let ta = fg::tc_args(args);
                    if v8.is_some() && t8::fits(&ta) {
                        v8.map(|p8| {
                            match t8::pick_long_k(&ta, p8.sms, p8.rates, v7_va != 0, long_k) {
                                t8::Pick::V7 => TcPick::V7Gelu,
                                t8::Pick::V8 => TcPick::V8Gelu,
                                t8::Pick::V8n => TcPick::V8nGelu,
                            }
                        })
                    } else if v7_va != 0 && crate::mm_tc_v7::fits(&ta) {
                        Some(TcPick::V7Gelu)
                    } else {
                        Some(TcPick::Gelu)
                    }
                }
                _ => Some(TcPick::Gelu),
            },
            (Some(p @ (TcPick::V4 | TcPick::Pf | TcPick::Tc)), _) => match l {
                MixedLaunch::Tc { args, .. } if v8.is_some() && t8::fits(args) => {
                    v8.map(
                        |p8| match t8::pick_long_k(args, p8.sms, p8.rates, v7_va != 0, long_k) {
                            t8::Pick::V7 => TcPick::V7,
                            t8::Pick::V8 if v8r_va != 0 => TcPick::V8r,
                            t8::Pick::V8 => TcPick::V8,
                            t8::Pick::V8n => TcPick::V8n,
                        },
                    )
                }
                MixedLaunch::Tc { args, .. } if v7_va != 0 && crate::mm_tc_v7::fits(args) => {
                    Some(TcPick::V7)
                }
                MixedLaunch::Tc { args, .. } if v6_va != 0 && crate::mm_tc_v6::fits(args) => {
                    Some(TcPick::V6)
                }
                MixedLaunch::Tc { args, .. } if v5_va != 0 && crate::mm_tc_v5::fits(args) => {
                    Some(TcPick::V5)
                }
                _ => Some(p),
            },
            (p, _) => p,
        })
        .collect();
    let picks: Vec<Option<TcPick>> = launches
        .iter()
        .zip(picks)
        .map(|(l, p)| match (l, p) {
            (MixedLaunch::Tc { args, .. }, Some(today)) => {
                Some(v9_pick(args, today, &p9).unwrap_or(today))
            }
            (_, p) => p,
        })
        .collect();
    for p in picks.iter().flatten() {
        let va = match p {
            TcPick::Tc => progs.tc,
            TcPick::Pf => progs.pf,
            TcPick::V4 => progs.v4,
            TcPick::V5 => v5_va,
            TcPick::V6 => v6_va,
            TcPick::V7 => v7_va,
            TcPick::V8 => v8_va,
            TcPick::V8n => v8n_va,
            TcPick::Gelu => progs.gelu,
            TcPick::AttnTc | TcPick::AttnTc16 => attn_tc_va,
            TcPick::Attn0Tc => attn0.tc,
            TcPick::Attn0TcV4 => attn0.v4,
            TcPick::AttnTc16V4 | TcPick::AttnTc16V4pf => fast_va,
            TcPick::AttnFwdTc => attn_fwd_va,
            TcPick::V7Gelu => gf.v7,
            TcPick::V8Gelu => gf.v8,
            TcPick::V8nGelu => gf.v8n,
            TcPick::V8r => v8r_va,
            TcPick::V7GeluF => gff.v7,
            TcPick::V8GeluF => gff.v8,
            TcPick::V8nGeluF => gff.v8n,
            TcPick::V7Res => rf.v7,
            TcPick::V8Res => rf.v8,
            TcPick::V8nRes => rf.v8n,
            TcPick::V8rRes => rf.v8r,
            TcPick::V9Nn
            | TcPick::V9Nt
            | TcPick::V9Tn
            | TcPick::V9nNn
            | TcPick::V9nNt
            | TcPick::V9nTn => p9.va(*p),
        };
        if va == 0 {
            return Err(bad(match p {
                TcPick::AttnTc | TcPick::AttnTc16 if attn_fast.is_some() => {
                    "pas-mixt: forma nealiniata pentru attn_back_tile_tc16_v4 si attn_back_tile_tc nu e incarcat"
                }
                TcPick::AttnTc | TcPick::AttnTc16 => "pas-mixt: attn_back_tile_tc nu e incarcat",
                TcPick::Attn0Tc if attn0.v4 != 0 => {
                    "pas-mixt: forma nealiniata pentru attn_back_tile0_tc_v4 si attn_back_tile0_tc nu e incarcat"
                }
                TcPick::Attn0Tc | TcPick::Attn0TcV4 => "pas-mixt: attn_back_tile0_tc nu e incarcat",
                TcPick::AttnFwdTc => "pas-mixt: attn_fwd_tc nu e incarcat",
                TcPick::V7Gelu | TcPick::V8Gelu | TcPick::V8nGelu => {
                    "pas-mixt: varianta GELU a programului ales (mm_tc_v7_gelu / v8_gelu / v8n_gelu) nu e incarcata"
                }
                TcPick::V7GeluF | TcPick::V8GeluF | TcPick::V8nGeluF => {
                    "pas-mixt: varianta geluf a programului ales (mm_tc_v7_geluf / v8_geluf / v8n_geluf) nu e incarcata"
                }
                TcPick::V7Res | TcPick::V8Res | TcPick::V8nRes | TcPick::V8rRes => {
                    "pas-mixt: varianta _res a programului ales (mm_tc_v7_res / v8_res / v8n_res / v8r_res) nu e incarcata"
                }
                _ => "pas-mixt: programul mm_tc ales nu e incarcat",
            }));
        }
    }
    let total: u64 = launches.iter().map(MixedLaunch::slot).sum();
    let mut bytes = alloc::vec![0u8; total as usize];
    let mut qmds = Vec::with_capacity(launches.len());
    let mut at = 0usize;
    for (l, pick) in launches.iter().zip(&picks) {
        let cb_va = zone_va + at as u64;
        match l {
            MixedLaunch::Std(x) => {
                let pv = prog_va(x.prog);
                if !pv.is_multiple_of(256) {
                    return Err(bad("pas-aur: programul nealiniat"));
                }
                let q = match step_bytes {
                    Some(s) => x.qmd_with_sm_step(pv, cb_va, s)?,
                    None => x.qmd(pv, cb_va)?,
                };
                bytes[at..at + 0x100].copy_from_slice(&x.cbuf);
                bytes[at + 0x100..at + 0x100 + q.len()].copy_from_slice(&q);
                qmds.push(cb_va + 0x100);
            }
            MixedLaunch::AttnTc(x) => {
                use crate::attn_back_tile_tc as at_tc;
                let cb = at_tc::cbuf_from_f32(&x.cbuf)
                    .ok_or(bad("pas-mixt: argumentele attn_back_tile_tc refuzate"))?;
                // (va, registers, shared) of the program picked for this launch.
                let (pva, regs, shared) = match (pick, attn_fast) {
                    (Some(TcPick::AttnTc16V4 | TcPick::AttnTc16V4pf), Some(f)) => {
                        (f.va(), f.registers(), f.shared())
                    }
                    _ => {
                        let a = attn.ok_or(bad("pas-mixt: attn_back_tile_tc nu e incarcat"))?;
                        (a.va(), a.registers(), a.shared())
                    }
                };
                let q = ComputeQmd {
                    program_va: pva,
                    registers: regs,
                    cbuf0_va: cb_va,
                    cbuf0_size: at_tc::CBUF_BYTES as u32,
                    grid: x.grid,
                    block: at_tc::BLOCK,
                    release: None,
                };
                let q = match step_bytes {
                    Some(s) => q.to_bytes_with_sm_config(&shared, s)?,
                    None => q.to_bytes_with_shared(&shared)?,
                };
                let c = at_tc::CBUF_BYTES;
                bytes[at..at + c].copy_from_slice(&cb);
                bytes[at + c..at + c + q.len()].copy_from_slice(&q);
                qmds.push(cb_va + c as u64);
            }
            MixedLaunch::AttnFwdTc(x) => {
                use crate::attn_fwd_tc as af;
                let (cb, grid) =
                    attn_fwd_tc_grid(x).ok_or(bad("pas-mixt: argumentele attn_fwd_tc refuzate"))?;
                let q = ComputeQmd {
                    program_va: attn_fwd_va,
                    registers: af::REGISTERS,
                    cbuf0_va: cb_va,
                    cbuf0_size: af::CBUF_BYTES as u32,
                    grid,
                    block: af::BLOCK,
                    release: None,
                };
                let q = match step_bytes {
                    Some(s) => q.to_bytes_with_sm_config(&af::SHARED, s)?,
                    None => q.to_bytes_with_shared(&af::SHARED)?,
                };
                let c = af::CBUF_BYTES;
                bytes[at..at + c].copy_from_slice(&cb);
                bytes[at + c..at + c + q.len()].copy_from_slice(&q);
                qmds.push(cb_va + c as u64);
            }
            MixedLaunch::Attn0Tc(x) => {
                use crate::attn_back_tile0_tc as a0;
                let cb = a0::cbuf_from_f32(&x.cbuf)
                    .ok_or(bad("pas-mixt: argumentele attn_back_tile0_tc refuzate"))?;
                let q = ComputeQmd {
                    program_va: if *pick == Some(TcPick::Attn0TcV4) {
                        attn0.v4
                    } else {
                        attn0.tc
                    },
                    registers: a0::REGISTERS,
                    cbuf0_va: cb_va,
                    cbuf0_size: a0::CBUF_BYTES as u32,
                    grid: x.grid,
                    block: a0::BLOCK,
                    release: None,
                };
                let q = match step_bytes {
                    Some(s) => q.to_bytes_with_sm_config(&a0::SHARED, s)?,
                    None => q.to_bytes_with_shared(&a0::SHARED)?,
                };
                let c = a0::CBUF_BYTES;
                bytes[at..at + c].copy_from_slice(&cb);
                bytes[at + c..at + c + q.len()].copy_from_slice(&q);
                qmds.push(cb_va + c as u64);
            }
            MixedLaunch::Tc { .. }
            | MixedLaunch::TcGelu { .. }
            | MixedLaunch::TcGeluFwd { .. }
            | MixedLaunch::TcRes { .. } => {
                let (cb, grid, block, shared, va, regs): ([u8; tc::CBUF_BYTES], _, _, _, _, _) =
                    match l {
                        MixedLaunch::TcRes { args, .. } => {
                            let cb = args.cbuf().ok_or(bad(
                                "pas-mixt: argumentele out / proj + rezidual refuzate",
                            ))?;
                            let ta = &args.tc;
                            match pick {
                                Some(TcPick::V8Res) => (
                                    cb,
                                    t8::grid(ta),
                                    t8::BLOCK,
                                    t8::SHARED,
                                    rf.v8,
                                    fr::REGISTERS_V8,
                                ),
                                Some(TcPick::V8rRes) => (
                                    cb,
                                    t8r::grid(ta),
                                    t8r::BLOCK,
                                    t8r::SHARED,
                                    rf.v8r,
                                    fr::REGISTERS_V8R,
                                ),
                                Some(TcPick::V8nRes) => (
                                    cb,
                                    t8::grid_n(ta),
                                    t8::BLOCK_N,
                                    t8::SHARED_N,
                                    rf.v8n,
                                    fr::REGISTERS_V8N,
                                ),
                                _ => (
                                    cb,
                                    ta.grid(),
                                    tc::BLOCK,
                                    crate::mm_tc_v7::SHARED,
                                    rf.v7,
                                    fr::REGISTERS_V7,
                                ),
                            }
                        }
                        MixedLaunch::TcGeluFwd { args, .. } => {
                            let cb = args
                                .cbuf()
                                .ok_or(bad("pas-mixt: argumentele fc+gelu refuzate"))?;
                            let ta = &args.tc;
                            match pick {
                                Some(TcPick::V8GeluF) => (
                                    cb,
                                    t8::grid(ta),
                                    t8::BLOCK,
                                    t8::SHARED,
                                    gff.v8,
                                    ff::REGISTERS_V8,
                                ),
                                Some(TcPick::V8nGeluF) => (
                                    cb,
                                    t8::grid_n(ta),
                                    t8::BLOCK_N,
                                    t8::SHARED_N,
                                    gff.v8n,
                                    ff::REGISTERS_V8N,
                                ),
                                _ => (
                                    cb,
                                    ta.grid(),
                                    tc::BLOCK,
                                    crate::mm_tc_v7::SHARED,
                                    gff.v7,
                                    ff::REGISTERS_V7,
                                ),
                            }
                        }
                        MixedLaunch::Tc { args, .. } => {
                            let cb = args
                                .cbuf()
                                .ok_or(bad("pas-mixt: argumentele mm_tc refuzate"))?;
                            // v8 / v8n: their own block and grid as well (the cbuf is the same).
                            match pick {
                                Some(TcPick::V8) => {
                                    let r = (v8_va, t8::REGISTERS, t8::SHARED);
                                    (cb, t8::grid(args), t8::BLOCK, r.2, r.0, r.1)
                                }
                                Some(TcPick::V8n) => {
                                    let r = (v8n_va, t8::REGISTERS_N, t8::SHARED_N);
                                    (cb, t8::grid_n(args), t8::BLOCK_N, r.2, r.0, r.1)
                                }
                                Some(TcPick::V8r) => {
                                    let r = (v8r_va, t8r::REGISTERS, t8r::SHARED);
                                    (cb, t8r::grid(args), t8r::BLOCK, r.2, r.0, r.1)
                                }
                                Some(
                                    p @ (TcPick::V9Nn
                                    | TcPick::V9Nt
                                    | TcPick::V9Tn
                                    | TcPick::V9nNn
                                    | TcPick::V9nNt
                                    | TcPick::V9nTn),
                                ) => {
                                    let g = v9_program(*p).ok_or(bad("pas-mixt: v9"))?;
                                    (
                                        cb,
                                        g.grid(args),
                                        g.block(),
                                        g.shared(),
                                        p9.va(*p),
                                        g.registers,
                                    )
                                }
                                _ => {
                                    let (va, regs, shared) = match pick {
                                        Some(TcPick::V7) => (
                                            v7_va,
                                            crate::mm_tc_v7::REGISTERS,
                                            crate::mm_tc_v7::SHARED,
                                        ),
                                        Some(TcPick::V6) => (
                                            v6_va,
                                            crate::mm_tc_v6::REGISTERS,
                                            crate::mm_tc_v6::SHARED,
                                        ),
                                        Some(TcPick::V5) => (
                                            v5_va,
                                            crate::mm_tc_v5::REGISTERS,
                                            crate::mm_tc_v5::SHARED,
                                        ),
                                        Some(TcPick::V4) => {
                                            (progs.v4, crate::mm_tc_v4::REGISTERS, tc::SHARED)
                                        }
                                        Some(TcPick::Pf) => {
                                            (progs.pf, crate::mm_tc_pf::REGISTERS, tc::SHARED)
                                        }
                                        _ => (progs.tc, tc::REGISTERS, tc::SHARED),
                                    };
                                    (cb, args.grid(), tc::BLOCK, shared, va, regs)
                                }
                            }
                        }
                        MixedLaunch::TcGelu { args, .. } => {
                            let cb = args
                                .cbuf()
                                .ok_or(bad("pas-mixt: argumentele mm_tc_gelu refuzate"))?;
                            let ta = fg::tc_args(args);
                            match pick {
                                Some(TcPick::V8Gelu) => (
                                    cb,
                                    t8::grid(&ta),
                                    t8::BLOCK,
                                    t8::SHARED,
                                    gf.v8,
                                    fg::REGISTERS_V8,
                                ),
                                Some(TcPick::V8nGelu) => (
                                    cb,
                                    t8::grid_n(&ta),
                                    t8::BLOCK_N,
                                    t8::SHARED_N,
                                    gf.v8n,
                                    fg::REGISTERS_V8N,
                                ),
                                Some(TcPick::V7Gelu) => (
                                    cb,
                                    ta.grid(),
                                    tc::BLOCK,
                                    crate::mm_tc_v7::SHARED,
                                    gf.v7,
                                    fg::REGISTERS_V7,
                                ),
                                _ => (
                                    cb,
                                    args.grid(),
                                    tg::BLOCK,
                                    tg::SHARED,
                                    progs.gelu,
                                    tg::REGISTERS,
                                ),
                            }
                        }
                        MixedLaunch::Std(_)
                        | MixedLaunch::AttnTc(_)
                        | MixedLaunch::Attn0Tc(_)
                        | MixedLaunch::AttnFwdTc(_) => {
                            unreachable!()
                        }
                    };
                let q = ComputeQmd {
                    program_va: va,
                    registers: regs,
                    cbuf0_va: cb_va,
                    cbuf0_size: tc::CBUF_BYTES as u32,
                    grid,
                    block,
                    release: None,
                };
                let q = match step_bytes {
                    Some(s) => q.to_bytes_with_sm_config(&shared, s)?,
                    None => q.to_bytes_with_shared(&shared)?,
                };
                let c = tc::CBUF_BYTES;
                bytes[at..at + c].copy_from_slice(&cb);
                bytes[at + c..at + c + q.len()].copy_from_slice(&q);
                qmds.push(cb_va + c as u64);
            }
        }
        at += l.slot() as usize;
    }
    Ok((bytes, qmds, picks))
}

/// C-168 p.3 Z3 in the step (session 300, `docs/C-168_P3_Z3_IN_PAS.md`): the QMD units of the 64 KiB step every QMD of
/// a zone packed with `Some(64 KiB)` carries in `MIN / TARGET / MAX` (`MAX` = 48 KiB rounded up = 17 as well).
const STEP_64K_UNITS: u32 = 17;

/// C-168 p.3 Z3 in the step: turns a control zone packed at the **64 KiB** step (any `pack*` of this crate with
/// `step_bytes = Some(64 KiB)`; `qmds` = its QMD addresses, `zone_va` = where the zone starts) into the same zone at the
/// **100 KiB** step of GA10x: `MIN = TARGET = MAX = 26` in every QMD, nothing else touched — the same bytes
/// [`ComputeQmd::to_bytes_with_sm_config_ga10x`] gives (Z1: the two steps differ only in those three fields). Every QMD
/// is checked first (inside the zone, exactly `17 / 17 / 17`); on any mismatch the zone is left untouched and an error
/// returned. That the board takes 26 is NOT TESTED (probe P3j, Z4).
pub fn lift_zone_to_sm_step_100k(zone: &mut [u8], qmds: &[u64], zone_va: u64) -> GpuResult<()> {
    use nvidia_rm570::regs::qmd_v03_00 as q;
    let fields = [
        q::NVC6C0_QMDV03_00_MIN_SM_CONFIG_SHARED_MEM_SIZE,
        q::NVC6C0_QMDV03_00_TARGET_SM_CONFIG_SHARED_MEM_SIZE,
        q::NVC6C0_QMDV03_00_MAX_SM_CONFIG_SHARED_MEM_SIZE,
    ];
    let units = crate::qmd::sm_config_units_ga10x(crate::qmd::SM_CONFIG_STEP_100K)
        .ok_or(bad("treapta 100 KiB: unitati necunoscute"))?;
    let n = nvidia_rm570::QMD_SIZE;
    let words = |b: &[u8]| -> [u32; nvidia_rm570::QMD_SIZE / 4] {
        let mut w = [0u32; nvidia_rm570::QMD_SIZE / 4];
        for (i, c) in b.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_le_bytes(*c);
        }
        w
    };
    let mut at = Vec::with_capacity(qmds.len());
    for &va in qmds {
        let off = va
            .checked_sub(zone_va)
            .map(|o| o as usize)
            .filter(|o| o.checked_add(n).is_some_and(|e| e <= zone.len()))
            .ok_or(bad("treapta 100 KiB: un QMD in afara zonei"))?;
        let w = words(&zone[off..off + n]);
        if fields.iter().any(|f| f.get(&w) != STEP_64K_UNITS) {
            return Err(bad(
                "treapta 100 KiB: zona nu e impachetata la treapta de 64 KiB",
            ));
        }
        at.push(off);
    }
    for off in at {
        let mut w = words(&zone[off..off + n]);
        for f in fields {
            f.set(&mut w, units).map_err(GpuError::InvalidArgument)?;
        }
        for (i, x) in w.iter().enumerate() {
            zone[off + 4 * i..off + 4 * i + 4].copy_from_slice(&x.to_le_bytes());
        }
    }
    Ok(())
}

/// C-168 p.3 Z3 in the step: [`pack_with_sm_step`] that also takes the 100 KiB step of GA10x
/// ([`crate::qmd::SM_CONFIG_STEP_100K`]: packed at 64 KiB, then [`lift_zone_to_sm_step_100k`]); any other step is
/// [`pack_with_sm_step`] byte for byte. SIMULARE only.
pub fn pack_with_sm_step_ga10x(
    launches: &[Launch],
    prog_va: impl Fn(Prog) -> u64,
    zone_va: u64,
    step_bytes: u32,
) -> GpuResult<(Vec<u8>, Vec<u64>)> {
    if step_bytes != crate::qmd::SM_CONFIG_STEP_100K {
        return pack_with_sm_step(launches, prog_va, zone_va, step_bytes);
    }
    let (mut zone, qmds) = pack_with_sm_step(launches, prog_va, zone_va, 64 << 10)?;
    lift_zone_to_sm_step_100k(&mut zone, &qmds, zone_va)?;
    Ok((zone, qmds))
}

/// C-168 p.3 Z3 in the step (session 300, `docs/C-168_P3_Z3_IN_PAS.md`): [`pack_mixed_fast_attn14`] that also takes
/// the **100 KiB** step of GA10x for the whole list (`step_bytes = Some(`[`crate::qmd::SM_CONFIG_STEP_100K`]`)`: packed
/// at 64 KiB, then [`lift_zone_to_sm_step_100k`] — one step for every launch, as in C-165). Any other `step_bytes`
/// (`None` included) = [`pack_mixed_fast_attn14`] byte for byte. Same bits as at 64 KiB in SIMULARE (T316); the board
/// has not run it — the OS binds it only after the probe P3j (Z4: the board takes 26, Z5: v9n faster).
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn pack_mixed_fast_attn14_ga10x(
    launches: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    v5_va: u64,
    v6_va: u64,
    v7_va: u64,
    v8: Option<V8Programs>,
    long_k: u32,
    attn_fwd_va: u64,
    gelu_fast: Option<GeluFast>,
    v8r_va: u64,
    gelu_fwd: Option<GeluFwdFast>,
    res_fwd: Option<ResFast>,
    v9: Option<V9Programs>,
    attn: Option<AttnTcProgram>,
    attn_fast: Option<AttnTcFast>,
    attn0: Attn0Programs,
    step_bytes: Option<u32>,
    zone_va: u64,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    let lift = step_bytes == Some(crate::qmd::SM_CONFIG_STEP_100K);
    let (mut zone, qmds, picks) = pack_mixed_fast_attn14(
        launches,
        prog_va,
        progs,
        v5_va,
        v6_va,
        v7_va,
        v8,
        long_k,
        attn_fwd_va,
        gelu_fast,
        v8r_va,
        gelu_fwd,
        res_fwd,
        v9,
        attn,
        attn_fast,
        attn0,
        if lift { Some(64 << 10) } else { step_bytes },
        zone_va,
    )?;
    if lift {
        lift_zone_to_sm_step_100k(&mut zone, &qmds, zone_va)?;
    }
    Ok((zone, qmds, picks))
}

/// C-168 p.3 step per launch (session 302, `docs/C-168_P3_TREAPTA_PE_LANSARE.md`): [`lift_zone_to_sm_step_100k`] for
/// **only** the QMDs with `lift[i] = true` (`lift.len() == qmds.len()`, else refused). Every chosen QMD is checked
/// first (inside the zone, exactly `17 / 17 / 17`); on any mismatch the zone is left untouched and an error returned.
/// The others keep the 64 KiB step. That the board takes neighbouring launches at 17 and 26 in one step is NOT
/// TESTED (W7).
pub fn lift_qmds_to_sm_step_100k(
    zone: &mut [u8],
    qmds: &[u64],
    zone_va: u64,
    lift: &[bool],
) -> GpuResult<()> {
    if lift.len() != qmds.len() {
        return Err(bad(
            "treapta pe lansare: masca de alta lungime decat QMD-urile",
        ));
    }
    let chosen: Vec<u64> = qmds
        .iter()
        .zip(lift)
        .filter(|(_, l)| **l)
        .map(|(q, _)| *q)
        .collect();
    lift_zone_to_sm_step_100k(zone, &chosen, zone_va)
}

/// C-168 p.3 step per launch: `true` exactly for the launches whose pick is one of the six `mm_tc_v9` programs.
pub fn v9_lift_mask(picks: &[Option<TcPick>]) -> Vec<bool> {
    picks
        .iter()
        .map(|p| p.is_some_and(|p| v9_index(p).is_some()))
        .collect()
}

/// Blocks per SM of the 128×128 `_nt` / `_tn` v9 programs at the 100 KiB step (CALCUL,
/// `mm_tc_v9::tests::occupancy_at_100_kib_z2`).
pub const V9_WIDE_BLOCKS_100K: u32 = 2;
/// Blocks per SM of the 128×64 v9 programs at the 100 KiB step (same test).
pub const V9_NARROW_BLOCKS_100K: u32 = 3;
/// Time of one wave of `mm_tc_v9_nt` over one wave of `mm_tc_v9n_nt` at 100 KiB, × 1 000: os-521, qkv-513 (K = 768),
/// 0,834 ms / 9 waves over 0,897 ms / 12 waves = 1,239. DEDUS from **one** measurement.
pub const V9_WIDE_WAVE_PERMILLE: u64 = 1239;

/// C-168 p.3 (session 302): should a `_nt` product at the 100 KiB step run on the wide `mm_tc_v9_nt` (128×128, 2 blocks
/// per SM) instead of `mm_tc_v9n_nt` (128×64, 3 blocks per SM)? Both must fit; then wide iff
/// `1 239 · waves_wide < 1 000 · waves_narrow` on `sms` SMs (waves = blocks rounded up to whole waves). `sms = 0` → no.
pub fn v9_wide_nt_wins(args: &crate::mm_tc::Args, sms: u32) -> bool {
    use crate::mm_tc_v9 as w;
    if sms == 0 || !w::fits(&w::V9_NT, args) || !w::fits(&w::V9N_NT, args) {
        return false;
    }
    let blocks = |p: &w::Program| {
        let g = p.grid(args);
        u64::from(g[0]) * u64::from(g[1])
    };
    let waves_w = blocks(&w::V9_NT).div_ceil(u64::from(V9_WIDE_BLOCKS_100K * sms));
    let waves_n = blocks(&w::V9N_NT).div_ceil(u64::from(V9_NARROW_BLOCKS_100K * sms));
    V9_WIDE_WAVE_PERMILLE * waves_w < 1000 * waves_n
}

/// C-168 p.3 (session 302, `docs/C-168_P3_TREAPTA_PE_LANSARE.md`): in a zone packed at the **64 KiB** step by
/// [`pack_mixed_fast_attn14`] (`qmds` / `picks` = its QMDs and picks, one per launch of `launches`), every plain
/// launch on `mm_tc_v9n_nt` that [`v9_wide_nt_wins`] wants wide gets the QMD of `mm_tc_v9_nt` instead (its program,
/// registers, block, grid and shared memory; the cbuf is the same, `mm_tc`'s) — the bytes `pack_mixed_fast_attn14`
/// writes for a [`TcPick::V9Nt`] — and its pick becomes `V9Nt`. `v9.nt == 0` → nothing changed. Every QMD to rewrite
/// is checked first (inside the zone, at 64 KiB); on a mismatch nothing is changed. Returns how many were widened.
/// Meant to be followed by a lift to 100 KiB (the rule is for that step). SIMULARE only.
#[allow(clippy::too_many_arguments)]
pub fn widen_v9_nt(
    zone: &mut [u8],
    zone_va: u64,
    launches: &[MixedLaunch],
    qmds: &[u64],
    picks: &mut [Option<TcPick>],
    v9: &V9Programs,
    sms: u32,
) -> GpuResult<usize> {
    widen_v9(
        zone,
        zone_va,
        launches,
        qmds,
        picks,
        v9.nt,
        TcPick::V9nNt,
        TcPick::V9Nt,
        &crate::mm_tc_v9::V9_NT,
        |a| v9_wide_nt_wins(a, sms),
    )
}

/// Time of one wave of `mm_tc_v9_tn` over one wave of `mm_tc_v9n_tn` at 100 KiB, × 1 000. **Not measured** (os-521's dW
/// sets fell outside the 1 800 s window): borrowed from [`V9_WIDE_WAVE_PERMILLE`] (`_nt`), DEDUS; to be replaced by
/// `t(v9_tn) / t(v9n_tn)` on qkv-513-dw (2 waves each) from the short dW row (`docs/C-168_P3_TN_LAT.md`, T6).
pub const V9_WIDE_TN_WAVE_PERMILLE: u64 = 1239;

/// C-168 p.3 (session 303, `docs/C-168_P3_TN_LAT.md`): the wave rule of [`v9_wide_nt_wins`] for dW: should a `_tn`
/// product at the 100 KiB step run on the wide `mm_tc_v9_tn` (128×128, 2 blocks per SM) instead of `mm_tc_v9n_tn`
/// (128×64, 3 blocks per SM)? Both must fit; then wide iff `V9_WIDE_TN_WAVE_PERMILLE · waves_wide < 1 000 ·
/// waves_narrow` on `sms` SMs. `sms = 0` → no.
pub fn v9_wide_tn_wins(args: &crate::mm_tc::Args, sms: u32) -> bool {
    use crate::mm_tc_v9 as w;
    if sms == 0 || !w::fits(&w::V9_TN, args) || !w::fits(&w::V9N_TN, args) {
        return false;
    }
    let blocks = |p: &w::Program| {
        let g = p.grid(args);
        u64::from(g[0]) * u64::from(g[1])
    };
    let waves_w = blocks(&w::V9_TN).div_ceil(u64::from(V9_WIDE_BLOCKS_100K * sms));
    let waves_n = blocks(&w::V9N_TN).div_ceil(u64::from(V9_NARROW_BLOCKS_100K * sms));
    V9_WIDE_TN_WAVE_PERMILLE * waves_w < 1000 * waves_n
}

/// C-168 p.3 (session 303): [`widen_v9_nt`] for dW — every plain launch on `mm_tc_v9n_tn` that [`v9_wide_tn_wins`]
/// wants wide gets the QMD of `mm_tc_v9_tn` (the bytes `pack_mixed_fast_attn14` writes for a [`TcPick::V9Tn`]) and
/// its pick becomes `V9Tn`. Same checks and refusals; `v9.tn == 0` → nothing changed. SIMULARE only.
#[allow(clippy::too_many_arguments)]
pub fn widen_v9_tn(
    zone: &mut [u8],
    zone_va: u64,
    launches: &[MixedLaunch],
    qmds: &[u64],
    picks: &mut [Option<TcPick>],
    v9: &V9Programs,
    sms: u32,
) -> GpuResult<usize> {
    widen_v9(
        zone,
        zone_va,
        launches,
        qmds,
        picks,
        v9.tn,
        TcPick::V9nTn,
        TcPick::V9Tn,
        &crate::mm_tc_v9::V9_TN,
        |a| v9_wide_tn_wins(a, sms),
    )
}

/// Time of one **filled** wave of `mm_tc_v9_tn` over one filled wave of `mm_tc_v9n_tn` at 100 KiB, × 1 000: os-523,
/// qkv-513-dw (2 304 × 768 × 6 144), 1,371 ms / (108 / 96 waves) over 1,442 ms / (216 / 144 waves) = 1,268. MĂSURAT,
/// one measurement (`docs/C-157_OS523.md`). The `_nt` counterpart is [`V9_WIDE_WAVE_PERMILLE`] (its waves were full).
pub const V9_WIDE_TN_FILLED_PERMILLE: u64 = 1268;

/// The rule "after filling" (session 304, `docs/C-157_OS523.md` §2): wide iff `permille · blocks_wide / (2 · sms) <
/// 1 000 · blocks_narrow / (3 · sms)`, i.e. time follows the work, a half-empty last wave costs half. Only when the wide
/// grid fills at least one wave (`blocks_wide ≥ 2 · sms`); below that, whole waves (as [`v9_wide_nt_wins`]).
fn v9_wide_wins_filled(
    wide: &crate::mm_tc_v9::Program,
    narrow: &crate::mm_tc_v9::Program,
    permille: u64,
    args: &crate::mm_tc::Args,
    sms: u32,
) -> bool {
    use crate::mm_tc_v9 as w;
    if sms == 0 || !w::fits(wide, args) || !w::fits(narrow, args) {
        return false;
    }
    let blocks = |p: &w::Program| {
        let g = p.grid(args);
        u64::from(g[0]) * u64::from(g[1])
    };
    let (bw, bn) = (blocks(wide), blocks(narrow));
    let (sw, sn) = (
        u64::from(V9_WIDE_BLOCKS_100K * sms),
        u64::from(V9_NARROW_BLOCKS_100K * sms),
    );
    if bw < sw {
        return permille * bw.div_ceil(sw) < 1000 * bn.div_ceil(sn);
    }
    // permille · bw / sw < 1 000 · bn / sn, without division.
    permille * bw * sn < 1000 * bn * sw
}

/// C-168 p.3 (session 304): [`v9_wide_nt_wins`] "after filling" (`docs/C-157_OS523.md` §2), with
/// [`V9_WIDE_WAVE_PERMILLE`].
pub fn v9_wide_nt_wins_filled(args: &crate::mm_tc::Args, sms: u32) -> bool {
    use crate::mm_tc_v9 as w;
    v9_wide_wins_filled(&w::V9_NT, &w::V9N_NT, V9_WIDE_WAVE_PERMILLE, args, sms)
}

/// C-168 p.3 (session 304): [`v9_wide_tn_wins`] "after filling", with [`V9_WIDE_TN_FILLED_PERMILLE`] (os-523).
pub fn v9_wide_tn_wins_filled(args: &crate::mm_tc::Args, sms: u32) -> bool {
    use crate::mm_tc_v9 as w;
    v9_wide_wins_filled(&w::V9_TN, &w::V9N_TN, V9_WIDE_TN_FILLED_PERMILLE, args, sms)
}

/// C-168 p.3 (session 304): [`widen_v9_nt`] with [`v9_wide_nt_wins_filled`]. Same checks and refusals. SIMULARE only.
#[allow(clippy::too_many_arguments)]
pub fn widen_v9_nt_filled(
    zone: &mut [u8],
    zone_va: u64,
    launches: &[MixedLaunch],
    qmds: &[u64],
    picks: &mut [Option<TcPick>],
    v9: &V9Programs,
    sms: u32,
) -> GpuResult<usize> {
    widen_v9(
        zone,
        zone_va,
        launches,
        qmds,
        picks,
        v9.nt,
        TcPick::V9nNt,
        TcPick::V9Nt,
        &crate::mm_tc_v9::V9_NT,
        |a| v9_wide_nt_wins_filled(a, sms),
    )
}

/// C-168 p.3 (session 304): [`widen_v9_tn`] with [`v9_wide_tn_wins_filled`]. Same checks and refusals. SIMULARE only.
#[allow(clippy::too_many_arguments)]
pub fn widen_v9_tn_filled(
    zone: &mut [u8],
    zone_va: u64,
    launches: &[MixedLaunch],
    qmds: &[u64],
    picks: &mut [Option<TcPick>],
    v9: &V9Programs,
    sms: u32,
) -> GpuResult<usize> {
    widen_v9(
        zone,
        zone_va,
        launches,
        qmds,
        picks,
        v9.tn,
        TcPick::V9nTn,
        TcPick::V9Tn,
        &crate::mm_tc_v9::V9_TN,
        |a| v9_wide_tn_wins_filled(a, sms),
    )
}

/// The common body of [`widen_v9_nt`] / [`widen_v9_tn`]: `from` launches that `wins` wants wide get program `g` at
/// `va` (pick `to`), the zone being packed at 64 KiB.
#[allow(clippy::too_many_arguments)]
fn widen_v9(
    zone: &mut [u8],
    zone_va: u64,
    launches: &[MixedLaunch],
    qmds: &[u64],
    picks: &mut [Option<TcPick>],
    va: u64,
    from: TcPick,
    to: TcPick,
    g: &crate::mm_tc_v9::Program,
    wins: impl Fn(&crate::mm_tc::Args) -> bool,
) -> GpuResult<usize> {
    use nvidia_rm570::regs::qmd_v03_00 as q;
    if launches.len() != qmds.len() || picks.len() != qmds.len() {
        return Err(bad("v9 lat: listele de alta lungime"));
    }
    if !va.is_multiple_of(256) {
        return Err(bad("pas-mixt: un program mm_tc_v9 nealiniat"));
    }
    if va == 0 {
        return Ok(0);
    }
    let n = nvidia_rm570::QMD_SIZE;
    let c = crate::mm_tc::CBUF_BYTES;
    let mut todo = Vec::new();
    for (i, (l, p)) in launches.iter().zip(picks.iter()).enumerate() {
        let MixedLaunch::Tc { args, .. } = l else {
            continue;
        };
        if *p != Some(from) || !wins(args) {
            continue;
        }
        let off = qmds[i]
            .checked_sub(zone_va)
            .map(|o| o as usize)
            .filter(|o| *o >= c && o.checked_add(n).is_some_and(|e| e <= zone.len()))
            .ok_or(bad("v9 lat: un QMD in afara zonei"))?;
        let mut w = [0u32; nvidia_rm570::QMD_SIZE / 4];
        for (j, x) in zone[off..off + n].as_chunks::<4>().0.iter().enumerate() {
            w[j] = u32::from_le_bytes(*x);
        }
        if q::NVC6C0_QMDV03_00_TARGET_SM_CONFIG_SHARED_MEM_SIZE.get(&w) != STEP_64K_UNITS {
            return Err(bad("v9 lat: zona nu e impachetata la treapta de 64 KiB"));
        }
        let qb = ComputeQmd {
            program_va: va,
            registers: g.registers,
            cbuf0_va: qmds[i] - c as u64,
            cbuf0_size: c as u32,
            grid: g.grid(args),
            block: g.block(),
            release: None,
        }
        .to_bytes_with_sm_config(&g.shared(), 64 << 10)?;
        todo.push((i, off, qb));
    }
    let done = todo.len();
    for (i, off, qb) in todo {
        zone[off..off + qb.len()].copy_from_slice(&qb);
        picks[i] = Some(to);
    }
    Ok(done)
}

/// C-168 p.3 (session 302): which launches of a step take the 100 KiB step of GA10x.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum V9Step {
    /// Every launch (= [`pack_mixed_fast_attn14_ga10x`] at 100 KiB; nota P3k).
    Whole,
    /// Only the `mm_tc_v9` launches; every other launch (and, on the RAM path, every copy) stays at 64 KiB.
    PerLaunch,
}

/// C-168 p.3 (session 302): the step layout of [`pack_mixed_fast_attn14_tiered`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct V9Tier {
    pub step: V9Step,
    /// [`widen_v9_nt`] before the lift (`v8.sms` SMs).
    pub wide_nt: bool,
}

/// C-168 p.3 (session 302, `docs/C-168_P3_TREAPTA_PE_LANSARE.md`): [`pack_mixed_fast_attn14`] at 64 KiB, then (if
/// `tier.wide_nt`) [`widen_v9_nt`], then the lift to 100 KiB of every QMD ([`V9Step::Whole`]) or only of the v9 ones
/// ([`V9Step::PerLaunch`], [`v9_lift_mask`]). `Whole` without `wide_nt` = [`pack_mixed_fast_attn14_ga10x`] at 100 KiB
/// byte for byte. `wide_nt` without `v8` (no SM count) is refused. SIMULARE only (T318); on the board NOT TESTED.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn pack_mixed_fast_attn14_tiered(
    launches: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    v5_va: u64,
    v6_va: u64,
    v7_va: u64,
    v8: Option<V8Programs>,
    long_k: u32,
    attn_fwd_va: u64,
    gelu_fast: Option<GeluFast>,
    v8r_va: u64,
    gelu_fwd: Option<GeluFwdFast>,
    res_fwd: Option<ResFast>,
    v9: Option<V9Programs>,
    attn: Option<AttnTcProgram>,
    attn_fast: Option<AttnTcFast>,
    attn0: Attn0Programs,
    tier: V9Tier,
    zone_va: u64,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    if tier.wide_nt && v8.is_none() {
        return Err(bad("v9 lat: fara numarul de SM-uri (v8)"));
    }
    let (mut zone, qmds, mut picks) = pack_mixed_fast_attn14(
        launches,
        prog_va,
        progs,
        v5_va,
        v6_va,
        v7_va,
        v8,
        long_k,
        attn_fwd_va,
        gelu_fast,
        v8r_va,
        gelu_fwd,
        res_fwd,
        v9,
        attn,
        attn_fast,
        attn0,
        Some(64 << 10),
        zone_va,
    )?;
    finish_tier(
        &mut zone, zone_va, launches, &qmds, 0, &mut picks, v9, v8, tier,
    )?;
    Ok((zone, qmds, picks))
}

/// The common tail of the `_tiered` packers: `list_qmds` = the QMDs of `launches` inside `qmds` start at `first`
/// (the RAM path puts its copies around them).
#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_tier(
    zone: &mut [u8],
    zone_va: u64,
    launches: &[MixedLaunch],
    qmds: &[u64],
    first: usize,
    picks: &mut [Option<TcPick>],
    v9: Option<V9Programs>,
    v8: Option<V8Programs>,
    tier: V9Tier,
) -> GpuResult<()> {
    finish_tier_wide(
        zone,
        zone_va,
        launches,
        qmds,
        first,
        picks,
        v9,
        v8,
        V9TierWide::from(tier),
    )
}

/// [`finish_tier`] with the dW widening ([`widen_v9_tn`]) after the `_nt` one.
#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_tier_wide(
    zone: &mut [u8],
    zone_va: u64,
    launches: &[MixedLaunch],
    qmds: &[u64],
    first: usize,
    picks: &mut [Option<TcPick>],
    v9: Option<V9Programs>,
    v8: Option<V8Programs>,
    tier: V9TierWide,
) -> GpuResult<()> {
    finish_tier_rule(
        zone, zone_va, launches, qmds, first, picks, v9, v8, tier, false,
    )
}

/// [`finish_tier_wide`] with the widening rule chosen: `filled` = the "after filling" rules (session 304).
#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_tier_rule(
    zone: &mut [u8],
    zone_va: u64,
    launches: &[MixedLaunch],
    qmds: &[u64],
    first: usize,
    picks: &mut [Option<TcPick>],
    v9: Option<V9Programs>,
    v8: Option<V8Programs>,
    tier: V9TierWide,
    filled: bool,
) -> GpuResult<()> {
    finish_tier_rules(
        zone, zone_va, launches, qmds, first, picks, v9, v8, tier, filled, filled,
    )
}

/// [`finish_tier_rule`] with the rule chosen per kind: `nt_filled` / `tn_filled` pick the "after filling" widening
/// for `_nt` / `_tn`, otherwise the whole-wave one (session 307, P3p: `_nt` filled + `_tn` whole waves).
#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_tier_rules(
    zone: &mut [u8],
    zone_va: u64,
    launches: &[MixedLaunch],
    qmds: &[u64],
    first: usize,
    picks: &mut [Option<TcPick>],
    v9: Option<V9Programs>,
    v8: Option<V8Programs>,
    tier: V9TierWide,
    nt_filled: bool,
    tn_filled: bool,
) -> GpuResult<()> {
    let list = qmds
        .get(first..first + launches.len())
        .ok_or(bad("treapta pe lansare: QMD-urile listei lipsesc"))?;
    // Work on copies: on any refusal the caller's zone and picks stay as packed.
    let mut z = zone.to_vec();
    let mut k = picks.to_vec();
    if let (Some(p9), Some(p8)) = (v9, v8) {
        if tier.wide_nt {
            if nt_filled {
                widen_v9_nt_filled(&mut z, zone_va, launches, list, &mut k, &p9, p8.sms)?;
            } else {
                widen_v9_nt(&mut z, zone_va, launches, list, &mut k, &p9, p8.sms)?;
            }
        }
        if tier.wide_tn {
            if tn_filled {
                widen_v9_tn_filled(&mut z, zone_va, launches, list, &mut k, &p9, p8.sms)?;
            } else {
                widen_v9_tn(&mut z, zone_va, launches, list, &mut k, &p9, p8.sms)?;
            }
        }
    }
    match tier.step {
        V9Step::Whole => lift_zone_to_sm_step_100k(&mut z, qmds, zone_va)?,
        V9Step::PerLaunch => {
            let mut mask = alloc::vec![false; qmds.len()];
            mask[first..first + launches.len()].copy_from_slice(&v9_lift_mask(&k));
            lift_qmds_to_sm_step_100k(&mut z, qmds, zone_va, &mask)?;
        }
    }
    zone.copy_from_slice(&z);
    picks.copy_from_slice(&k);
    Ok(())
}

/// C-168 p.3 (session 303, `docs/C-168_P3_TN_LAT.md`): [`V9Tier`] + the dW widening.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct V9TierWide {
    pub step: V9Step,
    /// [`widen_v9_nt`] before the lift (`v8.sms` SMs).
    pub wide_nt: bool,
    /// [`widen_v9_tn`] before the lift (`v8.sms` SMs).
    pub wide_tn: bool,
}

impl From<V9Tier> for V9TierWide {
    fn from(t: V9Tier) -> Self {
        V9TierWide {
            step: t.step,
            wide_nt: t.wide_nt,
            wide_tn: false,
        }
    }
}

/// C-168 p.3 (session 303): [`pack_mixed_fast_attn14_tiered`] with a [`V9TierWide`]; `wide_tn: false` = the
/// `_tiered` packer byte for byte. Any widening without `v8` (no SM count) is refused. SIMULARE only (T319).
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn pack_mixed_fast_attn14_tiered_wide(
    launches: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    v5_va: u64,
    v6_va: u64,
    v7_va: u64,
    v8: Option<V8Programs>,
    long_k: u32,
    attn_fwd_va: u64,
    gelu_fast: Option<GeluFast>,
    v8r_va: u64,
    gelu_fwd: Option<GeluFwdFast>,
    res_fwd: Option<ResFast>,
    v9: Option<V9Programs>,
    attn: Option<AttnTcProgram>,
    attn_fast: Option<AttnTcFast>,
    attn0: Attn0Programs,
    tier: V9TierWide,
    zone_va: u64,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    if (tier.wide_nt || tier.wide_tn) && v8.is_none() {
        return Err(bad("v9 lat: fara numarul de SM-uri (v8)"));
    }
    let (mut zone, qmds, mut picks) = pack_mixed_fast_attn14(
        launches,
        prog_va,
        progs,
        v5_va,
        v6_va,
        v7_va,
        v8,
        long_k,
        attn_fwd_va,
        gelu_fast,
        v8r_va,
        gelu_fwd,
        res_fwd,
        v9,
        attn,
        attn_fast,
        attn0,
        Some(64 << 10),
        zone_va,
    )?;
    finish_tier_wide(
        &mut zone, zone_va, launches, &qmds, 0, &mut picks, v9, v8, tier,
    )?;
    Ok((zone, qmds, picks))
}

/// C-168 p.3 (session 304, `docs/C-157_OS523.md`): [`pack_mixed_fast_attn14_tiered_wide`] with the "after filling"
/// widening rules (`widen_v9_nt_filled` / `widen_v9_tn_filled`); `wide_nt: false, wide_tn: false` = the `_tiered_wide`
/// packer byte for byte. SIMULARE only (T320).
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn pack_mixed_fast_attn14_tiered_filled(
    launches: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    v5_va: u64,
    v6_va: u64,
    v7_va: u64,
    v8: Option<V8Programs>,
    long_k: u32,
    attn_fwd_va: u64,
    gelu_fast: Option<GeluFast>,
    v8r_va: u64,
    gelu_fwd: Option<GeluFwdFast>,
    res_fwd: Option<ResFast>,
    v9: Option<V9Programs>,
    attn: Option<AttnTcProgram>,
    attn_fast: Option<AttnTcFast>,
    attn0: Attn0Programs,
    tier: V9TierWide,
    zone_va: u64,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    if (tier.wide_nt || tier.wide_tn) && v8.is_none() {
        return Err(bad("v9 lat: fara numarul de SM-uri (v8)"));
    }
    let (mut zone, qmds, mut picks) = pack_mixed_fast_attn14(
        launches,
        prog_va,
        progs,
        v5_va,
        v6_va,
        v7_va,
        v8,
        long_k,
        attn_fwd_va,
        gelu_fast,
        v8r_va,
        gelu_fwd,
        res_fwd,
        v9,
        attn,
        attn_fast,
        attn0,
        Some(64 << 10),
        zone_va,
    )?;
    finish_tier_rule(
        &mut zone, zone_va, launches, &qmds, 0, &mut picks, v9, v8, tier, true,
    )?;
    Ok((zone, qmds, picks))
}

/// C-168 p.3 P3p (session 307, `docs/C-157_OS526_P3O.md` §4): `_nt` widened with the "after filling" rule
/// ([`widen_v9_nt_filled`], as P3o) and `_tn` with the whole-wave rule ([`widen_v9_tn`], as P3n: in #513 only the
/// head). os-526: `_tn` filled was +4,4 % slower in the step, `_nt` filled −0,25 ms. `wide_nt: false` = the
/// `_tiered_wide` packer byte for byte. SIMULARE only (T321).
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn pack_mixed_fast_attn14_tiered_nt_filled(
    launches: &[MixedLaunch],
    prog_va: impl Fn(Prog) -> u64,
    progs: &TcPrograms,
    v5_va: u64,
    v6_va: u64,
    v7_va: u64,
    v8: Option<V8Programs>,
    long_k: u32,
    attn_fwd_va: u64,
    gelu_fast: Option<GeluFast>,
    v8r_va: u64,
    gelu_fwd: Option<GeluFwdFast>,
    res_fwd: Option<ResFast>,
    v9: Option<V9Programs>,
    attn: Option<AttnTcProgram>,
    attn_fast: Option<AttnTcFast>,
    attn0: Attn0Programs,
    tier: V9TierWide,
    zone_va: u64,
) -> GpuResult<(Vec<u8>, Vec<u64>, Vec<Option<TcPick>>)> {
    if (tier.wide_nt || tier.wide_tn) && v8.is_none() {
        return Err(bad("v9 lat: fara numarul de SM-uri (v8)"));
    }
    let (mut zone, qmds, mut picks) = pack_mixed_fast_attn14(
        launches,
        prog_va,
        progs,
        v5_va,
        v6_va,
        v7_va,
        v8,
        long_k,
        attn_fwd_va,
        gelu_fast,
        v8r_va,
        gelu_fwd,
        res_fwd,
        v9,
        attn,
        attn_fast,
        attn0,
        Some(64 << 10),
        zone_va,
    )?;
    finish_tier_rules(
        &mut zone, zone_va, launches, &qmds, 0, &mut picks, v9, v8, tier, true, false,
    )?;
    Ok((zone, qmds, picks))
}

/// One figure of the mixed verdict: its name, the deviation, the tolerance written before the run.
#[derive(Clone, Debug, PartialEq)]
pub struct MixedFigure {
    pub name: &'static str,
    pub dev: f64,
    pub tol: f64,
}

impl MixedFigure {
    pub fn passes(&self) -> bool {
        self.dev.is_finite() && self.dev <= self.tol
    }

    pub fn permille(&self) -> u32 {
        permille(self.dev, self.tol, true)
    }
}

/// Judges a mixed run against PyTorch F32 in the tolerances of `docs/C-160_P7_PAS_MIXT.md` §0. `out.norms` are
/// the board's `res[0]` (S times the norm) and `out.grad1` the board's gradient (S times it): both are divided by
/// `loss_scale` here. Returns every figure (pass = all within).
pub fn judge_mixed(
    recipe: Recipe,
    out: &Outcome,
    refs: &Refs,
    loss_scale: f32,
) -> Vec<MixedFigure> {
    let steps = out.losses.len();
    let mut lrel = if steps == 0 || refs.losses.len() < steps {
        f64::NAN
    } else {
        0.0
    };
    for (&o, &w) in out.losses.iter().zip(&refs.losses) {
        let e = if o.is_finite() && w != 0.0 {
            (o as f64 - w).abs() / w.abs()
        } else {
            f64::NAN
        };
        lrel = if e.is_nan() || lrel.is_nan() {
            f64::NAN
        } else {
            lrel.max(e)
        };
    }
    let drop = match (out.losses.first(), out.losses.last()) {
        (Some(&a), Some(&b)) if steps >= 2 && refs.losses.len() >= steps => {
            let theirs = refs.losses[0] - refs.losses[steps - 1];
            let ours = a as f64 - b as f64;
            if theirs != 0.0 {
                (ours - theirs).abs() / theirs.abs()
            } else {
                f64::NAN
            }
        }
        _ => f64::NAN,
    };
    let inv = 1.0 / loss_scale;
    let g: Vec<Vec<f32>> = out
        .grad1
        .iter()
        .map(|t| t.iter().map(|&x| x * inv).collect())
        .collect();
    let grad = deviation(&g, &refs.grad1);
    let wl = deviation(&out.after_last, &refs.after_last);
    let mut f = alloc::vec![
        MixedFigure {
            name: "eroarea",
            dev: lrel,
            tol: MIX_TOL_LOSS_REL
        },
        MixedFigure {
            name: "scaderea",
            dev: drop,
            tol: MIX_TOL_DROP_REL
        },
        MixedFigure {
            name: "gradient",
            dev: if grad.finite { grad.rel_norm } else { f64::NAN },
            tol: MIX_TOL_GRAD_REL_NORM
        },
        MixedFigure {
            name: "greutati",
            dev: if wl.finite { wl.rel_norm } else { f64::NAN },
            tol: MIX_TOL_W_REL_NORM
        },
    ];
    if recipe == Recipe::AdamW513 {
        let mut r = if out.norms.len() == steps && refs.norms.len() >= steps {
            0.0
        } else {
            f64::NAN
        };
        for (&a, &b) in out.norms.iter().zip(&refs.norms) {
            let e = if a.is_finite() && b != 0.0 {
                ((a * inv) as f64 - b).abs() / b
            } else {
                f64::NAN
            };
            r = if e.is_nan() || r.is_nan() {
                f64::NAN
            } else {
                r.max(e)
            };
        }
        f.push(MixedFigure {
            name: "norme",
            dev: r,
            tol: MIX_TOL_NORM_REL,
        });
    }
    f
}
