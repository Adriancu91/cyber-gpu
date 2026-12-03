//! C-168 v10 phase **F4h** (`docs/C-168_V10_F16_PROPUNERE.md` §38, session 347): the cross-entropy launch of a step
//! finished by [`crate::v10_xent_o16::finish`] (`eroarea` on `xent_o16`) moved to [`crate::xent_r3`] (the row in
//! registers without per-value conditions when v = 16 384, the `xent_o16` loop otherwise). The same loss and the same
//! binary16 copy, bit for bit. Use it **instead of** [`crate::v10_xent_r::finish`], not after it.
//!
//! The same checks as [`crate::v10_xent_r::finish`] (the `eroarea` QMD must be on `xent_o16`, v ≤ 16 384); in the zone
//! only the program address and the register count of that QMD change; the cbuf stays. Tested **only in SIMULARE**
//! (T363); nothing here ran on a board.

use alloc::vec::Vec;

use gpu_core::error::GpuResult;

use crate::train_step::MixedLaunch;
use crate::v10_head::HeadPlan;
use crate::xent_r3 as x3;

/// What one QMD of the list given to [`finish`] runs now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum R3Kind {
    /// Left as it was.
    Same,
    /// `eroarea`, now on `xent_r3`.
    XentR3,
}

/// As [`crate::v10_xent_r::finish`], with `xent_r3` (loaded at `prog`) in place of `xent_r`: rewrites the zone
/// `v10_xent_o16::finish` returned so `eroarea` runs `xent_r3` instead of `xent_o16` (loaded at `from`). Returns what
/// each QMD of `sent` runs now (the list does not change). Every refusal leaves `zone` as it was.
#[allow(clippy::too_many_arguments)]
pub fn finish(
    zone: &mut [u8],
    zone_va: u64,
    list: &[MixedLaunch],
    sent: &[u64],
    first: usize,
    plan: &HeadPlan,
    from: u64,
    prog: u64,
) -> GpuResult<Vec<R3Kind>> {
    let xi = crate::v10_xent_r::move_eroarea(
        zone,
        zone_va,
        list,
        sent,
        first,
        plan,
        from,
        prog,
        x3::REGISTERS,
    )?;
    Ok((0..sent.len())
        .map(|i| {
            if i == xi {
                R3Kind::XentR3
            } else {
                R3Kind::Same
            }
        })
        .collect())
}
