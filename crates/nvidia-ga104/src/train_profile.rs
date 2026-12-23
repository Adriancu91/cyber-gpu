//! C-157 point 2 after os-392 (`docs/C-157_P2_PROFIL_PAS.md`): **where the board's time goes inside one training
//! step**, split by launch.
//!
//! The OS already writes one timestamp record after every launch of the step and reads all of them on a few steps
//! (`RecordPlan::DIET`). [`StepProfile`] names every launch (its `train_step::Launch::tag` and program), takes the
//! per-launch times of each fully read step (directly, or from the records through `transfer::analyze_sequence`,
//! with the same refusals) and gives the median per step, summed by tag (the layers of one tag added together),
//! by program and by stage (`inainte`, `eroarea`, `inapoi`, `opt`, the batch copies).
//!
//! As in `kronos_perf`, the time between two records also holds whatever the list puts before the launch (an
//! invalidation, if any): the row is "launch + what precedes it", and the rows add up to the board time of the step.
//!
//! Only additions; nothing in [`crate::train_step`] changes. Tested on host arithmetic and SIMULARE only (T210):
//! the numbers in the tests are synthetic and say nothing about the RTX 3070 Ti.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use gpu_core::error::{GpuError, GpuResult};

use crate::train_step::{Launch, MixedLaunch, TcPick};
use crate::transfer;

fn bad(why: &'static str) -> GpuError {
    GpuError::InvalidArgument(why)
}

fn median(v: &mut [u64]) -> u64 {
    if v.is_empty() {
        return 0;
    }
    v.sort_unstable();
    v[v.len() / 2]
}

/// The tag of the copies RAM → arena put in front of the step (the batch through RAM, `batch_ram`).
pub const COPY_UP: &str = "lot:copiere-sus";
/// The tag of the copies arena → RAM put behind the step (losses + norm through RAM, `batch_ram`).
pub const COPY_DOWN: &str = "lot:copiere-jos";
/// The program name of those copies (`transfer::COPY_B128`).
pub const COPY_PROG: &str = "copy_b128";

/// The tag of the `f16_copy` launches `v10_step` puts at the start of the step (own stage `f16`, so their time shows
/// apart from the forward pass).
pub const F16_COPY_TAG: &str = "f16:copie-greutati";
/// Their program name (`f16_copy::F16_COPY`).
pub const F16_COPY_PROG: &str = "f16_copy";
/// C-168 v10 F4c-a: the tag of the `f16_copy` of `dlogits` (after xent, before `cap-dW`).
pub const HEAD_COPY_TAG: &str = "inapoi:cap-dY-f16";

/// C-169 S4b (`docs/C-169_PAS_8BITI_PLAN.md` §20): the tag of the launches `q8_train::finish` puts at the start of the
/// step to remake the kept int8 copies of the weights (own stage `q8`).
pub const Q8_COPY_TAG: &str = "q8:copie-greutati";
/// C-173 (1a) step 2: the tag of the one `colsum_tab` launch (the deferred second pass of the column sums).
pub const CST_TAG: &str = "inapoi:sume-coloane";

/// C-173 F-e: the program names [`StepProfile::with_flash`] gives the four FlashAttention F7 launches.
pub const FLASH_FWD_PROG: &str = "attn_fwd_fa";
/// `attn_dsum` (D = Σ dO∘O, new, one right before each `attn_back_kv_fa`).
pub const FLASH_DSUM_PROG: &str = "attn_dsum";
/// `attn_back_kv_fa` (dK, dV, dS f16; in place of today's dS program).
pub const FLASH_KV_PROG: &str = "attn_back_kv_fa";
/// The dQ pass (in place of today's dQ / dK / dV program).
pub const FLASH_DQ_PROG: &str = "attn_back_tile_tc16_h16_dq";

// The marks of `StepProfile::mark_cst` (program names no real launch has).
const CST_MARK_GONE: &str = "colsum (cst)";
const CST_MARK_GNORM: &str = "gnorm (cst)";
const CST_MARK_CSW: &str = "colsum_part (csw, marcat)";
const CST_MARK_LNS: &str = "colsum_part (lns, marcat)";

fn is_cst_mark(p: &str) -> bool {
    matches!(
        p,
        CST_MARK_GONE | CST_MARK_GNORM | CST_MARK_CSW | CST_MARK_LNS
    )
}

/// The stage of a tag: the text before `:` (`inainte`, `inapoi`, `opt`, `lot`), or the whole tag (`eroarea`).
pub fn stage(tag: &'static str) -> &'static str {
    match tag.find(':') {
        Some(i) => &tag[..i],
        None => tag,
    }
}

/// One group of launches (one tag, one program or one stage).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Group {
    pub name: &'static str,
    /// Launches of this group in one step.
    pub launches: u32,
    /// The group's sum over one step, median over the steps (ns).
    pub median_ns: u64,
    /// That median as a share of the median step total, in thousandths.
    pub permille: u32,
}

/// C-197 note of 14 Dec 07:40 (the night 13→14 in the OS: heap +~75 MiB per 20 000 steps, the step 71 → 379 ms):
/// the most steps a profile keeps by default. Until then every step was kept as its own heap block of `launches × 8`
/// bytes (494 launches = 3 952 bytes, the heap's growth per step), for the whole run. Now the kept steps live in one
/// block reserved at the first step (`PROFILE_KEEP_STEPS × launches × 8` bytes: ~7.7 MiB at 494 launches) and, once
/// it is full, every other kept step leaves and only every 2nd, 4th, … step after that is taken: the medians stay
/// over steps spread evenly over the whole run (the first step always among them). A run of at most this many steps
/// keeps every step, as before. [`StepProfile::with_keep`] changes the bound (0 = keep every step, the old way).
pub const PROFILE_KEEP_STEPS: usize = 2048;

/// The per-launch times of the fully read steps of one training list.
#[derive(Clone, Debug, Default)]
pub struct StepProfile {
    /// (tag, program) of every launch, in list order.
    names: Vec<(&'static str, &'static str)>,
    /// The kept steps one after the other: `launches()` times (ns) per step, same order as `names` (C-197 14 Dec:
    /// one block, no heap block per step).
    steps: Vec<u64>,
    /// Steps added so far (kept or not).
    seen: u64,
    /// Only the steps whose number (from 0) is a multiple of `stride` are kept (1, then 2, 4, … once full).
    stride: u64,
    /// `None` = [`PROFILE_KEEP_STEPS`]; `Some(0)` = every step; `Some(n)` = at most n (even, at least 2).
    keep: Option<usize>,
}

impl StepProfile {
    /// The names of a step's launches, as `Plan::step` gives them.
    pub fn from_launches(list: &[Launch]) -> GpuResult<Self> {
        if list.is_empty() {
            return Err(bad("profil: lista pasului e goala"));
        }
        Ok(StepProfile {
            names: list.iter().map(|l| (l.tag, l.prog.name())).collect(),
            ..StepProfile::default()
        })
    }

    /// C-157 session 241 (`docs/C-157_VALURI_V4.md`): the names of a **mixed** step's launches (`Plan::step_mixed`),
    /// with each `mm_tc` launch named after the program the packer really chose (`picks`, as returned by
    /// `train_step::pack_mixed_fast`: `mm_tc_v4` / `mm_tc_pf` / `mm_tc_gelu`; `None` = the plain `mm_tc`). The
    /// per-launch records are the same as for [`Self::from_launches`]. `picks` of another length is refused.
    pub fn from_mixed(list: &[MixedLaunch], picks: &[Option<TcPick>]) -> GpuResult<Self> {
        if list.is_empty() {
            return Err(bad("profil: lista pasului e goala"));
        }
        if picks.len() != list.len() {
            return Err(bad("profil: alegerile mm_tc nu au cate lansari are lista"));
        }
        let names = list
            .iter()
            .zip(picks)
            .map(|(l, p)| match (l, p) {
                (MixedLaunch::Std(_), _) => (l.tag(), l.name()),
                (_, Some(p)) => (l.tag(), p.name()),
                (_, None) => (l.tag(), l.name()),
            })
            .collect();
        Ok(StepProfile {
            names,
            ..StepProfile::default()
        })
    }

    /// The same list with `up` copies in front and `down` copies behind (the batch through RAM: 5 and 2).
    /// Refused once steps were added (the launch count would change under them).
    pub fn with_copies(mut self, up: usize, down: usize) -> GpuResult<Self> {
        if !self.steps.is_empty() {
            return Err(bad("profil: copierile se adauga inaintea pasilor"));
        }
        let mut names = Vec::with_capacity(self.names.len() + up + down);
        names.extend((0..up).map(|_| (COPY_UP, COPY_PROG)));
        names.extend_from_slice(&self.names);
        names.extend((0..down).map(|_| (COPY_DOWN, COPY_PROG)));
        self.names = names;
        Ok(self)
    }

    /// C-157 point 2 after os-538 (`docs/C-157_OS538_V10.md`): the same profile after `v10_step::finish` rewrote the
    /// step (`kinds` = what `finish` returned, one per QMD sent). Every [`V10Kind::Copy`] becomes a launch
    /// ([`F16_COPY_TAG`], `f16_copy`) at its place; an [`V10Kind::LnH16`] renames an `ln_fwd` to `ln_fwd_h16`; a
    /// [`V10Kind::V10`] renames a `mm_tc_v9_nt` / `mm_tc_v9n_nt` to `mm_tc_v10_nt` / `mm_tc_v10n_nt`. Tags stay. Refused
    /// (nothing guessed) when the counts differ, a rename falls on another program, or steps were already added.
    ///
    /// [`V10Kind::Copy`]: crate::v10_step::V10Kind::Copy
    /// [`V10Kind::LnH16`]: crate::v10_step::V10Kind::LnH16
    /// [`V10Kind::V10`]: crate::v10_step::V10Kind::V10
    pub fn with_v10(mut self, kinds: &[crate::v10_step::V10Kind]) -> GpuResult<Self> {
        use crate::v10_step::V10Kind as K;
        if !self.steps.is_empty() {
            return Err(bad("profil: v10 se adauga inaintea pasilor"));
        }
        let copies = kinds.iter().filter(|k| **k == K::Copy).count();
        if kinds.len() != self.names.len() + copies {
            return Err(bad("profil: v10 cu alt numar de lansari decat profilul"));
        }
        let mut old = self.names.iter();
        let mut names = Vec::with_capacity(kinds.len());
        for k in kinds {
            if *k == K::Copy {
                names.push((F16_COPY_TAG, F16_COPY_PROG));
                continue;
            }
            let (tag, prog) = *old
                .next()
                .ok_or(bad("profil: v10 cu alt numar de lansari decat profilul"))?;
            let prog = match k {
                K::Same => prog,
                K::LnH16 if prog == "ln_fwd" => "ln_fwd_h16",
                K::V10 { narrow } if prog == "mm_tc_v9_nt" || prog == "mm_tc_v9n_nt" => {
                    if *narrow {
                        crate::mm_tc_v10::V10N_NT.name
                    } else {
                        crate::mm_tc_v10::V10_NT.name
                    }
                }
                _ => {
                    return Err(bad(
                        "profil: v10 schimba alt program decat ln_fwd / mm_tc_v9*_nt",
                    ));
                }
            };
            names.push((tag, prog));
        }
        self.names = names;
        Ok(self)
    }

    /// C-168 v10 F4c-a (`docs/C-168_V10_F16_PROPUNERE.md` §20): the same profile after `v10_head::finish` rewrote the
    /// step (`kinds` = what it returned, one per QMD sent). A [`HeadKind::Copy`] becomes a launch ([`HEAD_COPY_TAG`],
    /// `f16_copy`); [`HeadKind::Dw`] renames `mm_tc_v9_tn` to `mm_tc_v10_tn`, [`HeadKind::Dx`] renames `mm_tc_v7` /
    /// `mm_tc_v9*_nn` to `mm_tc_v10n_nn_t2`. Refused when the counts differ or a rename falls on another program.
    ///
    /// [`HeadKind::Copy`]: crate::v10_head::HeadKind::Copy
    /// [`HeadKind::Dw`]: crate::v10_head::HeadKind::Dw
    /// [`HeadKind::Dx`]: crate::v10_head::HeadKind::Dx
    pub fn with_v10_head(mut self, kinds: &[crate::v10_head::HeadKind]) -> GpuResult<Self> {
        use crate::v10_head::HeadKind as K;
        if !self.steps.is_empty() {
            return Err(bad("profil: capul v10 se adauga inaintea pasilor"));
        }
        let copies = kinds.iter().filter(|k| **k == K::Copy).count();
        if kinds.len() != self.names.len() + copies {
            return Err(bad(
                "profil: capul v10 cu alt numar de lansari decat profilul",
            ));
        }
        let mut old = self.names.iter();
        let mut names = Vec::with_capacity(kinds.len());
        for k in kinds {
            if *k == K::Copy {
                names.push((HEAD_COPY_TAG, F16_COPY_PROG));
                continue;
            }
            let (tag, prog) = *old.next().ok_or(bad(
                "profil: capul v10 cu alt numar de lansari decat profilul",
            ))?;
            let prog = match k {
                K::Same => prog,
                K::Dw if prog == "mm_tc_v9_tn" => crate::mm_tc_v10::V10_TN.name,
                K::Dx if matches!(prog, "mm_tc_v7" | "mm_tc_v9_nn" | "mm_tc_v9n_nn") => {
                    crate::mm_tc_v10::V10N_NN.name
                }
                _ => {
                    return Err(bad(
                        "profil: capul v10 schimba alt program decat cel asteptat",
                    ));
                }
            };
            names.push((tag, prog));
        }
        self.names = names;
        Ok(self)
    }

    /// C-168 v10 F3d (`docs/C-168_V10_F16_PROPUNERE.md` §22): the same profile after `v10_opt::finish` (`kinds` = its
    /// `OptLists::kinds`, one per QMD it was given). A [`OptKind::Startup`] must be a copy of the weights
    /// ([`F16_COPY_TAG`], `f16_copy`) and leaves the step; [`OptKind::OptH16`] renames `opt_step` to `opt_step_h16`.
    /// Refused when the counts differ or a kind falls on another launch.
    ///
    /// [`OptKind::Startup`]: crate::v10_opt::OptKind::Startup
    /// [`OptKind::OptH16`]: crate::v10_opt::OptKind::OptH16
    pub fn with_v10_opt(mut self, kinds: &[crate::v10_opt::OptKind]) -> GpuResult<Self> {
        use crate::v10_opt::OptKind as K;
        if !self.steps.is_empty() {
            return Err(bad("profil: opt v10 se adauga inaintea pasilor"));
        }
        if kinds.len() != self.names.len() {
            return Err(bad(
                "profil: opt v10 cu alt numar de lansari decat profilul",
            ));
        }
        let mut names = Vec::with_capacity(kinds.len());
        for (k, (tag, prog)) in kinds.iter().zip(&self.names) {
            match k {
                K::Same => names.push((*tag, *prog)),
                K::Startup if *tag == F16_COPY_TAG && *prog == F16_COPY_PROG => {}
                K::OptH16 if *prog == "opt_step" => names.push((*tag, "opt_step_h16")),
                _ => {
                    return Err(bad(
                        "profil: opt v10 schimba alt program decat cel asteptat",
                    ));
                }
            }
        }
        self.names = names;
        Ok(self)
    }

    /// C-168 v10 F3e (`docs/C-168_V10_F16_PROPUNERE.md` §32): [`Self::with_v10_opt`] after `v10_opt::finish_v2`, the
    /// optimizer named `opt_step_h16_v2`.
    pub fn with_v10_opt_v2(self, kinds: &[crate::v10_opt::OptKind]) -> GpuResult<Self> {
        let mut p = self.with_v10_opt(kinds)?;
        for (_, prog) in p.names.iter_mut() {
            if *prog == "opt_step_h16" {
                *prog = "opt_step_h16_v2";
            }
        }
        Ok(p)
    }

    /// C-168 v10 F4d-b (`docs/C-168_V10_F16_PROPUNERE.md` §24): the same profile after `v10_xent16::finish` rewrote the
    /// step (`kinds` = what it returned, one per QMD of the list it was given, i.e. this profile's launches). The
    /// dropped `f16_copy` of `dlogits` leaves; `eroarea` is renamed `xent` → `xent_h16`.
    pub fn with_v10_xent16(mut self, kinds: &[crate::v10_xent16::XentKind]) -> GpuResult<Self> {
        use crate::v10_xent16::XentKind as K;
        if !self.steps.is_empty() {
            return Err(bad("profil: xent16 se adauga inaintea pasilor"));
        }
        if kinds.len() != self.names.len() {
            return Err(bad("profil: xent16 cu alt numar de lansari decat profilul"));
        }
        let mut names = Vec::with_capacity(kinds.len());
        for (k, (tag, prog)) in kinds.iter().zip(&self.names) {
            match k {
                K::Same => names.push((*tag, *prog)),
                K::Dropped if *tag == HEAD_COPY_TAG && *prog == F16_COPY_PROG => {}
                K::XentH16 if *prog == "xent" => names.push((*tag, "xent_h16")),
                _ => {
                    return Err(bad("profil: xent16 schimba alt program decat cel asteptat"));
                }
            }
        }
        self.names = names;
        Ok(self)
    }

    /// C-168 v10 F4e (`docs/C-168_V10_F16_PROPUNERE.md` §26): the same profile after `v10_xent_o16::finish` rewrote the
    /// step (`kinds` = what it returned, one per launch of this profile): `eroarea` is renamed `xent_h16` → `xent_o16`;
    /// nothing leaves or is added.
    pub fn with_v10_xent_o16(mut self, kinds: &[crate::v10_xent_o16::O16Kind]) -> GpuResult<Self> {
        use crate::v10_xent_o16::O16Kind as K;
        if !self.steps.is_empty() {
            return Err(bad("profil: xent_o16 se adauga inaintea pasilor"));
        }
        if kinds.len() != self.names.len() {
            return Err(bad(
                "profil: xent_o16 cu alt numar de lansari decat profilul",
            ));
        }
        for (k, (_, prog)) in kinds.iter().zip(self.names.iter_mut()) {
            match k {
                K::Same => {}
                K::XentO16 if *prog == "xent_h16" => *prog = "xent_o16",
                _ => {
                    return Err(bad(
                        "profil: xent_o16 schimba alt program decat cel asteptat",
                    ));
                }
            }
        }
        Ok(self)
    }

    /// C-183 G2 part 2b (`docs/C-183_G2_FAZA_PE_BUCATI.md` §5.15): the same profile after `v10_xent_ko16::finish`
    /// rewrote a patch step (`kinds` = what it returned, one per launch of this profile): the dropped `f16_copy` of
    /// `dlogits` leaves; `eroarea` is renamed `xent_k` → `xent_ko16`.
    pub fn with_v10_xent_ko16(mut self, kinds: &[crate::v10_xent_ko16::KoKind]) -> GpuResult<Self> {
        use crate::v10_xent_ko16::KoKind as K;
        if !self.steps.is_empty() {
            return Err(bad("profil: xent_ko16 se adauga inaintea pasilor"));
        }
        if kinds.len() != self.names.len() {
            return Err(bad(
                "profil: xent_ko16 cu alt numar de lansari decat profilul",
            ));
        }
        let mut names = Vec::with_capacity(kinds.len());
        for (k, (tag, prog)) in kinds.iter().zip(&self.names) {
            match k {
                K::Same => names.push((*tag, *prog)),
                K::Dropped if *tag == HEAD_COPY_TAG && *prog == F16_COPY_PROG => {}
                K::XentKo16 if *prog == "xent_k" => names.push((*tag, "xent_ko16")),
                _ => {
                    return Err(bad(
                        "profil: xent_ko16 schimba alt program decat cel asteptat",
                    ));
                }
            }
        }
        self.names = names;
        Ok(self)
    }

    /// C-168 v10 F4f (`docs/C-168_V10_F16_PROPUNERE.md` §30): the same profile after `v10_xent_r::finish` (`kinds` =
    /// what it returned, one per QMD sent): `xent_o16` → `xent_r`. Refused when the counts differ, the rename falls on
    /// another program, or steps were already added.
    pub fn with_v10_xent_r(mut self, kinds: &[crate::v10_xent_r::RKind]) -> GpuResult<Self> {
        use crate::v10_xent_r::RKind as K;
        if !self.steps.is_empty() {
            return Err(bad("profil: xent_r se adauga inaintea pasilor"));
        }
        if kinds.len() != self.names.len() {
            return Err(bad("profil: xent_r cu alt numar de lansari decat profilul"));
        }
        for (k, (_, prog)) in kinds.iter().zip(self.names.iter_mut()) {
            match k {
                K::Same => {}
                K::XentR if *prog == "xent_o16" => *prog = "xent_r",
                _ => {
                    return Err(bad("profil: xent_r schimba alt program decat cel asteptat"));
                }
            }
        }
        Ok(self)
    }

    /// C-168 v10 F4h (`docs/C-168_V10_F16_PROPUNERE.md` §38): the same profile after `v10_xent_r3::finish` (`kinds` =
    /// what it returned, one per QMD sent): `xent_o16` → `xent_r3`. Refused when the counts differ, the rename falls on
    /// another program, or steps were already added.
    pub fn with_v10_xent_r3(mut self, kinds: &[crate::v10_xent_r3::R3Kind]) -> GpuResult<Self> {
        use crate::v10_xent_r3::R3Kind as K;
        if !self.steps.is_empty() {
            return Err(bad("profil: xent_r3 se adauga inaintea pasilor"));
        }
        if kinds.len() != self.names.len() {
            return Err(bad(
                "profil: xent_r3 cu alt numar de lansari decat profilul",
            ));
        }
        for (k, (_, prog)) in kinds.iter().zip(self.names.iter_mut()) {
            match k {
                K::Same => {}
                K::XentR3 if *prog == "xent_o16" => *prog = "xent_r3",
                _ => {
                    return Err(bad(
                        "profil: xent_r3 schimba alt program decat cel asteptat",
                    ));
                }
            }
        }
        Ok(self)
    }

    /// C-169 S4b (`docs/C-169_PAS_8BITI_PLAN.md` §20): the same profile after `q8_train::finish` rewrote the step
    /// (`kinds` = what `finish` returned, one per QMD sent). A [`Q8Kind::Weight`] becomes a launch ([`Q8_COPY_TAG`], its
    /// program); a [`Q8Kind::Round`] becomes a launch with the tag of the product right after it (its time is that
    /// product's); [`Q8Kind::LnQ8`] renames an `ln_fwd` to `ln_fwd_q8`; [`Q8Kind::Product`] renames an `mm_tc*`
    /// program to the 8-bit one. Refused (nothing guessed) when the counts differ, a rename falls on another program,
    /// a rounding is not followed by a product, or steps were already added.
    ///
    /// [`Q8Kind::Weight`]: crate::q8_train::Q8Kind::Weight
    /// [`Q8Kind::Round`]: crate::q8_train::Q8Kind::Round
    /// [`Q8Kind::LnQ8`]: crate::q8_train::Q8Kind::LnQ8
    /// [`Q8Kind::Product`]: crate::q8_train::Q8Kind::Product
    pub fn with_q8(mut self, kinds: &[crate::q8_train::Q8Kind]) -> GpuResult<Self> {
        use crate::q8_train::Q8Kind as K;
        if !self.steps.is_empty() {
            return Err(bad("profil: q8 se adauga inaintea pasilor"));
        }
        let new = kinds
            .iter()
            .filter(|k| matches!(k, K::Weight { .. } | K::Round { .. }))
            .count();
        if kinds.len() != self.names.len() + new {
            return Err(bad("profil: q8 cu alt numar de lansari decat profilul"));
        }
        let mut old = self.names.iter().peekable();
        let mut names = Vec::with_capacity(kinds.len());
        for (i, k) in kinds.iter().enumerate() {
            match k {
                K::Weight { prog } => {
                    names.push((Q8_COPY_TAG, *prog));
                    continue;
                }
                K::Round { prog } => {
                    let next = kinds[i + 1..]
                        .iter()
                        .find(|k| !matches!(k, K::Round { .. }));
                    let (tag, _) = old
                        .peek()
                        .filter(|_| matches!(next, Some(K::Product { .. })))
                        .ok_or(bad("profil: rotunjire fara produs dupa ea"))?;
                    names.push((*tag, *prog));
                    continue;
                }
                _ => {}
            }
            let (tag, prog) = *old
                .next()
                .ok_or(bad("profil: q8 cu alt numar de lansari decat profilul"))?;
            let prog = match k {
                K::Same => prog,
                K::LnQ8 if prog == "ln_fwd" => "ln_fwd_q8",
                K::LnQ8W if prog == "ln_fwd" => "ln_fwd_q8_w",
                K::Product { prog: p } if prog.starts_with("mm_tc") => *p,
                _ => {
                    return Err(bad("profil: q8 schimba alt program decat ln_fwd / mm_tc*"));
                }
            };
            names.push((tag, prog));
        }
        self.names = names;
        Ok(self)
    }

    /// C-173 (1a) step 2 (`docs/C-169_PAS_8BITI_PLAN.md` §59): the names of a list finished with
    /// [`crate::q8_train::finish_cst`] — the second-pass `colsum` launches of `area` gone, `colsum_tab` (tag
    /// [`CST_TAG`]) right before the first `gnorm`. Apply it to [`StepProfile::from_mixed`]'s names, before
    /// [`StepProfile::with_copies`] and [`StepProfile::with_q8`]; refused for another list length or once steps
    /// were added. **Only when no `with_v10*` rewrite follows** (their kinds count the list before `finish_cst`;
    /// os-579 stopped on that): with the v10 head (the default under `--pas-q8`) use [`StepProfile::mark_cst`] +
    /// [`StepProfile::apply_cst_marks`] instead.
    pub fn with_cst(mut self, area: &crate::q8_train::CstArea) -> GpuResult<Self> {
        if !self.steps.is_empty() {
            return Err(bad("profil: sumele se adauga inaintea pasilor"));
        }
        if self.names.len() != area.list_len
            || self.names.get(area.before).map(|n| n.1) != Some("gnorm")
        {
            return Err(bad("profil: zona sumelor e a altei liste"));
        }
        let gone: Vec<usize> = area
            .sums
            .iter()
            .flat_map(|s| s.sums.iter().flatten().copied())
            .collect();
        if gone
            .iter()
            .any(|j| self.names.get(*j).map(|n| n.1) != Some("colsum"))
        {
            return Err(bad("profil: la locul unei sume nu e colsum"));
        }
        let mut names = Vec::with_capacity(self.names.len() + 1 - gone.len());
        for (i, n) in self.names.iter().enumerate() {
            if i == area.before {
                names.push((CST_TAG, "colsum_tab"));
            }
            if !gone.contains(&i) {
                names.push(*n);
            }
        }
        self.names = names;
        Ok(self)
    }

    /// C-169 §65: [`StepProfile::with_cst`] for a list finished with [`crate::q8_train::finish_csw`] after
    /// [`crate::q8_train::finish_cst`] — in addition, the pairs' bias `colsum_part` launches of `csw` are gone. Apply it
    /// in place of `with_cst` (same conditions).
    pub fn with_csw(
        mut self,
        cst: &crate::q8_train::CstArea,
        csw: &crate::q8_train::CswArea,
    ) -> GpuResult<Self> {
        if csw.list_len != cst.list_len
            || csw
                .pairs
                .iter()
                .any(|p| self.names.get(p.part).map(|n| n.1) != Some("colsum_part"))
        {
            return Err(bad(
                "profil: la locul unei sume a perechilor nu e colsum_part",
            ));
        }
        let parts: Vec<usize> = csw.pairs.iter().map(|p| p.part).collect();
        // mark the parts, apply with_cst, then drop the marked names (with_cst keeps the order of the others)
        for i in &parts {
            self.names[*i].1 = "colsum_part (csw)";
        }
        let mut s = self.with_cst(cst)?;
        s.names.retain(|n| n.1 != "colsum_part (csw)");
        Ok(s)
    }

    /// C-169 §67: for a list finished with [`crate::q8_train::finish_lns`] after [`crate::q8_train::finish_cst`] (and
    /// [`crate::q8_train::finish_csw`] when `csw` is given): the `ln_back_res` launches of `lns` are named
    /// `ln_back_res_cs` and the LayerNorm `colsum_part` after each is gone. Apply it in place of `with_cst` /
    /// `with_csw` (same conditions).
    pub fn with_lns(
        mut self,
        cst: &crate::q8_train::CstArea,
        csw: Option<&crate::q8_train::CswArea>,
        lns: &crate::q8_train::LnsArea,
    ) -> GpuResult<Self> {
        if lns.list_len != cst.list_len
            || lns.pairs.iter().any(|p| {
                self.names.get(p.back).map(|n| n.1) != Some("ln_back_res")
                    || self.names.get(p.part).map(|n| n.1) != Some("colsum_part")
            })
        {
            return Err(bad(
                "profil: la locul unui LayerNorm nu e ln_back_res + colsum_part",
            ));
        }
        for p in &lns.pairs {
            self.names[p.back].1 = "ln_back_res_cs";
            self.names[p.part].1 = "colsum_part (lns)";
        }
        let mut s = match csw {
            Some(w) => self.with_csw(cst, w)?,
            None => self.with_cst(cst)?,
        };
        s.names.retain(|n| n.1 != "colsum_part (lns)");
        Ok(s)
    }

    /// C-157 point 2 after os-579 (`docs/C-157_OS579.md` §3): [`StepProfile::with_cst`] / [`StepProfile::with_csw`] /
    /// [`StepProfile::with_lns`] on a profile that still has other `with_*` rewrites to take (`with_v10`,
    /// `with_v10_head`, the `xent` / `opt` ones: their kinds count the list **before** `finish_cst`). Same checks as
    /// those three (applied right after [`StepProfile::from_mixed`]), but nothing leaves the list yet: the launches that
    /// will leave and the first `gnorm` are only marked, so the length stays and the other rewrites line up. Then
    /// [`StepProfile::apply_cst_marks`], after the last of them and before [`StepProfile::with_q8`] (whose kinds come
    /// after `finish_cst`). `ln_back_res_cs` gets its final name here.
    pub fn mark_cst(
        mut self,
        cst: &crate::q8_train::CstArea,
        csw: Option<&crate::q8_train::CswArea>,
        lns: Option<&crate::q8_train::LnsArea>,
    ) -> GpuResult<Self> {
        if !self.steps.is_empty() {
            return Err(bad("profil: sumele se adauga inaintea pasilor"));
        }
        if self.names.iter().any(|n| is_cst_mark(n.1)) {
            return Err(bad("profil: sumele sunt deja marcate"));
        }
        // the same checks as the immediate versions, on a copy (nothing guessed, nothing different)
        let checked = self.clone();
        match (csw, lns) {
            (s, Some(la)) => checked.with_lns(cst, s, la).map(|_| ())?,
            (Some(s), None) => checked.with_csw(cst, s).map(|_| ())?,
            (None, None) => checked.with_cst(cst).map(|_| ())?,
        }
        if let Some(la) = lns {
            for p in &la.pairs {
                self.names[p.back].1 = "ln_back_res_cs";
                self.names[p.part].1 = CST_MARK_LNS;
            }
        }
        if let Some(s) = csw {
            for p in &s.pairs {
                self.names[p.part].1 = CST_MARK_CSW;
            }
        }
        for j in cst.sums.iter().flat_map(|s| s.sums.iter().flatten()) {
            self.names[*j].1 = CST_MARK_GONE;
        }
        self.names[cst.before].1 = CST_MARK_GNORM;
        Ok(self)
    }

    /// The second half of [`StepProfile::mark_cst`]: the marked launches leave, `colsum_tab` (tag [`CST_TAG`]) goes
    /// right before the marked `gnorm`, which is `gnorm` again. Refused without exactly one marked `gnorm` or once
    /// steps were added.
    pub fn apply_cst_marks(mut self) -> GpuResult<Self> {
        if !self.steps.is_empty() {
            return Err(bad("profil: sumele se adauga inaintea pasilor"));
        }
        if self.names.iter().filter(|n| n.1 == CST_MARK_GNORM).count() != 1 {
            return Err(bad("profil: sumele nu sunt marcate (mark_cst lipsa)"));
        }
        let mut names = Vec::with_capacity(self.names.len());
        for n in &self.names {
            match n.1 {
                CST_MARK_GNORM => {
                    names.push((CST_TAG, "colsum_tab"));
                    names.push((n.0, "gnorm"));
                }
                CST_MARK_GONE | CST_MARK_CSW | CST_MARK_LNS => {}
                _ => names.push(*n),
            }
        }
        self.names = names;
        Ok(self)
    }

    /// C-173 F-e, the OS's request of 8 Dec (`stare/cyber-universe.md`, P6-405): the same profile after
    /// `flash_step::finish_flash` (+ `flash_step::splice_dsum`) rewrote the step (`kinds` = what they returned, one per
    /// QMD sent). A [`FlashKind::Dsum`] becomes a launch of its own ([`FLASH_DSUM_PROG`]) with the tag of the
    /// `attn_back_kv_fa` right after it (so `by_tag` keeps the layer's backward attention together while `by_prog`
    /// shows `attn_dsum` apart); [`FlashKind::Fwd`] renames an `attn_fwd*` program to [`FLASH_FWD_PROG`],
    /// [`FlashKind::Kv`] an `attn_back_tile0*` one to [`FLASH_KV_PROG`], [`FlashKind::Dq`] an `attn_back_tile_*` one to
    /// [`FLASH_DQ_PROG`]. Apply it last (after `with_q8` and the others, as `finish_flash` is the last rewrite). Refused
    /// (nothing guessed) when the counts differ, a `Dsum` is not followed by a `Kv`, a rename falls on another program,
    /// there is no `Dsum`, or steps were already added. Only names change: the per-launch times are what the OS reads.
    ///
    /// [`FlashKind::Dsum`]: crate::flash_step::FlashKind::Dsum
    /// [`FlashKind::Fwd`]: crate::flash_step::FlashKind::Fwd
    /// [`FlashKind::Kv`]: crate::flash_step::FlashKind::Kv
    /// [`FlashKind::Dq`]: crate::flash_step::FlashKind::Dq
    pub fn with_flash(mut self, kinds: &[crate::flash_step::FlashKind]) -> GpuResult<Self> {
        use crate::flash_step::FlashKind as K;
        if !self.steps.is_empty() {
            return Err(bad("profil: F7 se adauga inaintea pasilor"));
        }
        let new = kinds.iter().filter(|k| **k == K::Dsum).count();
        if new == 0 {
            return Err(bad("profil: F7 fara attn_dsum"));
        }
        if kinds.len() != self.names.len() + new {
            return Err(bad("profil: F7 cu alt numar de lansari decat profilul"));
        }
        let mut old = self.names.iter().peekable();
        let mut names = Vec::with_capacity(kinds.len());
        for (i, k) in kinds.iter().enumerate() {
            if *k == K::Dsum {
                let (tag, _) = old
                    .peek()
                    .filter(|_| kinds.get(i + 1) == Some(&K::Kv))
                    .ok_or(bad("profil: attn_dsum fara attn_back_kv_fa dupa el"))?;
                names.push((*tag, FLASH_DSUM_PROG));
                continue;
            }
            let (tag, prog) = *old
                .next()
                .ok_or(bad("profil: F7 cu alt numar de lansari decat profilul"))?;
            let prog = match k {
                K::Same => prog,
                K::Fwd if prog.starts_with("attn_fwd") => FLASH_FWD_PROG,
                K::Kv if prog.starts_with("attn_back_tile0") => FLASH_KV_PROG,
                K::Dq if prog.starts_with("attn_back_tile_") => FLASH_DQ_PROG,
                _ => {
                    return Err(bad("profil: F7 schimba alt program decat atentia de azi"));
                }
            };
            names.push((tag, prog));
        }
        self.names = names;
        Ok(self)
    }

    /// e25-revizie-motor VITEZA nr. 4: the tag of every launch, in send order (for
    /// [`crate::grad_accum::weight_copy_mask_tags`]).
    pub fn tags(&self) -> Vec<&'static str> {
        self.names.iter().map(|(t, _)| *t).collect()
    }

    /// Launches per step (copies included).
    pub fn launches(&self) -> usize {
        self.names.len()
    }

    /// Fully read steps kept (the medians are over them): every step added, up to the bound of [`Self::with_keep`]
    /// ([`PROFILE_KEEP_STEPS`] by default); past it, the evenly spread ones kept.
    pub fn steps(&self) -> usize {
        self.steps.len().checked_div(self.names.len()).unwrap_or(0)
    }

    /// C-197 (14 Dec): every fully read step added so far, kept or not.
    pub fn steps_seen(&self) -> u64 {
        self.seen
    }

    /// C-197 (14 Dec): at most `n` kept steps (rounded up to an even number, at least 2); `0` = every step kept, as
    /// before the night 13→14 (memory grows by `launches × 8` bytes per step: only for short runs). Refused once steps
    /// were added.
    pub fn with_keep(mut self, n: usize) -> GpuResult<Self> {
        if self.seen != 0 {
            return Err(bad("profil: limita pasilor se pune inaintea pasilor"));
        }
        self.keep = Some(if n == 0 {
            0
        } else {
            n.max(2).next_multiple_of(2)
        });
        Ok(self)
    }

    /// The bound in force (0 = none).
    pub fn keep(&self) -> usize {
        self.keep.unwrap_or(PROFILE_KEEP_STEPS)
    }

    /// One step's per-launch times (ns), in list order. Another length is refused: nothing is guessed.
    /// C-197 (14 Dec): no heap block per step. With a bound, the room for all kept steps is reserved at the first step
    /// (one allocation for the whole run); when it is full, every other kept step leaves (in place) and the stride
    /// doubles, so the kept steps stay evenly spread over the run.
    pub fn add_step(&mut self, ns: &[u64]) -> GpuResult<()> {
        let l = self.names.len();
        if ns.len() != l || l == 0 {
            return Err(bad("profil: alt numar de timpi decat de lansari"));
        }
        let keep = self.keep();
        if self.seen == 0 {
            self.stride = 1;
            if keep != 0 {
                self.steps.reserve_exact(keep.saturating_mul(l));
            }
        }
        let n = self.seen;
        self.seen += 1;
        if !n.is_multiple_of(self.stride) {
            return Ok(());
        }
        if keep != 0 && self.steps() >= keep {
            let kept = self.steps();
            for (to, from) in (0..kept).step_by(2).enumerate() {
                self.steps.copy_within(from * l..(from + 1) * l, to * l);
            }
            self.steps.truncate(kept.div_ceil(2) * l);
            self.stride = self.stride.saturating_mul(2);
            if !n.is_multiple_of(self.stride) {
                return Ok(());
            }
        }
        self.steps.extend_from_slice(ns);
        Ok(())
    }

    /// The kept steps, one slice each.
    fn kept(&self) -> core::slice::ChunksExact<'_, u64> {
        self.steps.chunks_exact(self.names.len().max(1))
    }

    /// One step from its records (`launches() + 1` records of `launch_cost::RECORD` bytes, payloads from
    /// `first_payload`), through `transfer::analyze_sequence`: a missing record or a clock going back is an error.
    pub fn add_records(&mut self, records: &[u8], first_payload: u32) -> GpuResult<()> {
        let ns = transfer::analyze_sequence(records, self.names.len(), first_payload)?;
        self.add_step(&ns)
    }

    /// The median step total (ns): the board time of the step, first record → last.
    pub fn total_ns(&self) -> u64 {
        let mut t: Vec<u64> = self.kept().map(|s| s.iter().sum()).collect();
        median(&mut t)
    }

    fn grouped(&self, key: impl Fn(&'static str, &'static str) -> &'static str) -> Vec<Group> {
        let mut keys: Vec<&'static str> = Vec::new();
        let mut index = Vec::with_capacity(self.names.len());
        for &(tag, prog) in &self.names {
            let k = key(tag, prog);
            let i = match keys.iter().position(|&x| x == k) {
                Some(i) => i,
                None => {
                    keys.push(k);
                    keys.len() - 1
                }
            };
            index.push(i);
        }
        let total = self.total_ns();
        let mut out: Vec<Group> = keys
            .iter()
            .enumerate()
            .map(|(g, &name)| {
                let mut sums: Vec<u64> = self
                    .kept()
                    .map(|s| {
                        s.iter()
                            .zip(&index)
                            .filter(|&(_, &i)| i == g)
                            .map(|(&t, _)| t)
                            .sum()
                    })
                    .collect();
                let m = median(&mut sums);
                Group {
                    name,
                    launches: index.iter().filter(|&&i| i == g).count() as u32,
                    median_ns: m,
                    permille: m
                        .saturating_mul(1000)
                        .checked_div(total)
                        .unwrap_or(0)
                        .min(u32::MAX as u64) as u32,
                }
            })
            .collect();
        // Largest first; equal times keep the list order (stable sort).
        out.sort_by_key(|g| core::cmp::Reverse(g.median_ns));
        out
    }

    /// By tag (`inapoi:cap-dX`, …): the layers of one tag added together.
    pub fn by_tag(&self) -> Vec<Group> {
        self.grouped(|tag, _| tag)
    }

    /// By program (`mm_train`, `colsum`, …).
    pub fn by_prog(&self) -> Vec<Group> {
        self.grouped(|_, prog| prog)
    }

    /// By stage (`inainte`, `eroarea`, `inapoi`, `opt`, `lot`).
    pub fn by_stage(&self) -> Vec<Group> {
        self.grouped(|tag, _| stage(tag))
    }

    /// The text rows for the OS's report (ASCII, as the rest of its journal): one header, the stages, then the `top`
    /// largest tags and the programs. Empty when no step was added.
    pub fn lines(&self, top: usize) -> Vec<String> {
        if self.steps.is_empty() {
            return Vec::new();
        }
        let row = |g: &Group| {
            format!(
                "  {:<26} {:>6} us ({:>3}.{} %, {} lansari)",
                g.name,
                g.median_ns / 1000,
                g.permille / 10,
                g.permille % 10,
                g.launches
            )
        };
        let mut v = Vec::new();
        // C-197 (14 Dec): when not every step was kept, how many were added and the stride (after "; ", which
        // `parse_profiles` skips).
        let seen = if self.seen > self.steps() as u64 {
            format!(
                "; pasi vazuti {}, pastrat unul din {}",
                self.seen, self.stride
            )
        } else {
            String::new()
        };
        v.push(format!(
            "profilul pasului (placa, median pe {} pasi cititi intregi): {} us, {} lansari{}",
            self.steps(),
            self.total_ns() / 1000,
            self.names.len(),
            seen
        ));
        v.push(String::from(" pe etape:"));
        v.extend(self.by_stage().iter().map(row));
        v.push(format!(" cele mai lungi {top} etichete:"));
        v.extend(self.by_tag().iter().take(top).map(row));
        v.push(String::from(" pe programe:"));
        v.extend(self.by_prog().iter().map(row));
        v
    }
}

/// The header of the profile rows the OS writes ([`StepProfile::lines`]).
pub const PROFILE_HEADER: &str = "profilul pasului (placa, median pe ";

/// One row of a profile read back from a report: a stage, a tag or a program.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedGroup {
    pub name: String,
    /// Microseconds, as printed (the median ns divided by 1 000, cut down).
    pub us: u64,
    pub launches: u32,
}

/// One profile read back from a report's text (C-157 point 2, T224): what [`StepProfile::lines`] wrote, so two board
/// runs can be compared row by row without doing the sums by hand.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ParsedProfile {
    /// The text in front of the header on its line (the OS's prefix, e.g. which list ran).
    pub context: String,
    /// Fully read steps the median is over.
    pub steps: u32,
    /// The median board time of the step (us) and its launches, from the header.
    pub total_us: u64,
    pub launches: u32,
    pub stages: Vec<ParsedGroup>,
    /// Only the largest tags the OS printed (`cele mai lungi N etichete`).
    pub tags: Vec<ParsedGroup>,
    pub programs: Vec<ParsedGroup>,
}

/// One program's change between two profiles (`after - before`); a program missing on one side counts as 0 there.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgDelta {
    pub name: String,
    pub before_us: u64,
    pub after_us: u64,
    pub before_launches: u32,
    pub after_launches: u32,
}

impl ProgDelta {
    pub fn delta_us(&self) -> i64 {
        self.after_us as i64 - self.before_us as i64
    }
}

impl ParsedProfile {
    fn find(v: &[ParsedGroup], name: &str) -> Option<ParsedGroup> {
        v.iter().find(|g| g.name == name).cloned()
    }

    /// A program's row, if the profile has it.
    pub fn program(&self, name: &str) -> Option<ParsedGroup> {
        Self::find(&self.programs, name)
    }

    /// A tag's row, if it was among the printed ones.
    pub fn tag(&self, name: &str) -> Option<ParsedGroup> {
        Self::find(&self.tags, name)
    }

    /// The sum of the program rows (us); equals `total_us` up to one microsecond per row (each row is cut down).
    pub fn programs_us(&self) -> u64 {
        self.programs.iter().map(|g| g.us).sum()
    }

    /// The sum of the named programs' rows (us); missing ones count 0.
    pub fn programs_sum(&self, names: &[&str]) -> u64 {
        self.programs
            .iter()
            .filter(|g| names.contains(&g.name.as_str()))
            .map(|g| g.us)
            .sum()
    }

    /// The step total without the named programs (us), from the header total.
    pub fn total_without(&self, names: &[&str]) -> u64 {
        self.total_us.saturating_sub(self.programs_sum(names))
    }

    /// Every program of either profile, `self` = before, `after` = after; in the order of `self`, then the new ones.
    pub fn diff_programs(&self, after: &ParsedProfile) -> Vec<ProgDelta> {
        let mut out: Vec<ProgDelta> = Vec::new();
        for g in self.programs.iter().chain(after.programs.iter()) {
            if out.iter().any(|d| d.name == g.name) {
                continue;
            }
            let b = self.program(&g.name);
            let a = after.program(&g.name);
            out.push(ProgDelta {
                name: g.name.clone(),
                before_us: b.as_ref().map_or(0, |x| x.us),
                after_us: a.as_ref().map_or(0, |x| x.us),
                before_launches: b.map_or(0, |x| x.launches),
                after_launches: a.map_or(0, |x| x.launches),
            });
        }
        out
    }
}

/// `"  name   1234 us ( 5.6 %, 7 lansari)"` → the row; `None` for anything else.
fn parse_group(rest: &str) -> Option<ParsedGroup> {
    let t: Vec<&str> = rest.split_whitespace().collect();
    if t.len() < 6 || t[2] != "us" || t[t.len() - 1] != "lansari)" {
        return None;
    }
    let us = t[1].parse().ok()?;
    let launches = t[t.len() - 2].parse().ok()?;
    Some(ParsedGroup {
        name: String::from(t[0]),
        us,
        launches,
    })
}

/// `"10 pasi cititi intregi): 463594 us, 483 lansari"` → (steps, us, launches).
fn parse_header(after: &str) -> Option<(u32, u64, u32)> {
    let (steps, rest) = after.split_once(" pasi cititi intregi): ")?;
    let (us, rest) = rest.split_once(" us, ")?;
    // C-197 (14 Dec): a sampled profile adds "; pasi vazuti N, pastrat unul din S" after the launches.
    let rest = rest.split_once(';').map_or(rest, |(a, _)| a);
    let launches = rest.trim().strip_suffix(" lansari")?;
    Some((
        steps.trim().parse().ok()?,
        us.trim().parse().ok()?,
        launches.trim().parse().ok()?,
    ))
}

/// Every profile in a report's text, in order (T224). Each profile's rows are the lines right after its header that
/// carry the same prefix as the header line; a line that is neither a section title nor a row ends the profile.
/// Rows that do not parse are skipped, never guessed.
pub fn parse_profiles(text: &str) -> Vec<ParsedProfile> {
    #[derive(Clone, Copy)]
    enum Sec {
        None,
        Stages,
        Tags,
        Programs,
    }
    let mut out = Vec::new();
    let mut cur: Option<(String, ParsedProfile, Sec)> = None;
    for line in text.lines() {
        if let Some(i) = line.find(PROFILE_HEADER) {
            if let Some((_, p, _)) = cur.take() {
                out.push(p);
            }
            if let Some((steps, total_us, launches)) =
                parse_header(&line[i + PROFILE_HEADER.len()..])
            {
                let prefix = String::from(&line[..i]);
                let p = ParsedProfile {
                    context: String::from(line[..i].trim().trim_end_matches(':').trim()),
                    steps,
                    total_us,
                    launches,
                    ..ParsedProfile::default()
                };
                cur = Some((prefix, p, Sec::None));
            }
            continue;
        }
        let Some((prefix, p, sec)) = cur.as_mut() else {
            continue;
        };
        let Some(rest) = line.strip_prefix(prefix.as_str()) else {
            out.push(cur.take().map(|c| c.1).unwrap_or_default());
            continue;
        };
        let r = rest.trim();
        if r == "pe etape:" {
            *sec = Sec::Stages;
        } else if r.starts_with("cele mai lungi ") && r.ends_with(" etichete:") {
            *sec = Sec::Tags;
        } else if r == "pe programe:" {
            *sec = Sec::Programs;
        } else if let Some(g) = parse_group(rest) {
            match sec {
                Sec::Stages => p.stages.push(g),
                Sec::Tags => p.tags.push(g),
                Sec::Programs => p.programs.push(g),
                Sec::None => {}
            }
        } else {
            out.push(cur.take().map(|c| c.1).unwrap_or_default());
        }
    }
    if let Some((_, p, _)) = cur {
        out.push(p);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// C-197 (14 Dec): the kept steps are steps 0, S, 2S, … (S the stride), never more than the bound, and the
    /// block is never reallocated after the first step.
    #[test]
    fn kept_steps_evenly_spread() {
        let names: Vec<(&'static str, &'static str)> =
            alloc::vec![("inainte:x", "p"), ("opt", "q")];
        let mut pr = StepProfile {
            names,
            ..StepProfile::default()
        }
        .with_keep(6)
        .unwrap();
        let mut cap = 0;
        for n in 0..1000u64 {
            pr.add_step(&[n, 1]).unwrap();
            if n == 0 {
                cap = pr.steps.capacity();
                assert_eq!(cap, 12);
            }
            assert_eq!(pr.steps.capacity(), cap, "realocat la pasul {n}");
            assert!(pr.steps() <= 6);
            let s = pr.stride;
            for (k, row) in pr.kept().enumerate() {
                assert_eq!(row[0], k as u64 * s, "pasul {n}");
            }
        }
        assert_eq!(pr.steps_seen(), 1000);
        assert_eq!(pr.stride, 256);
        assert_eq!(pr.steps(), 4);
    }

    #[test]
    fn stage_of_tags() {
        assert_eq!(stage("inapoi:cap-dX"), "inapoi");
        assert_eq!(stage("eroarea"), "eroarea");
        assert_eq!(stage(COPY_UP), "lot");
    }
}
