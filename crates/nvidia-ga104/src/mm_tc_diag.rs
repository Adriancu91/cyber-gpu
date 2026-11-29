//! C-168 point 3 (session 301, `docs/C-168_P3_DIAG_TIMP.md`): three **time-only** programs that say where the time of
//! `mm_tc_v9n_nt` goes. All three come from `tools/nak/mm_tc_v9.comp` with `-DV9N -DOPB_T` (as [`V9N_NT`]) plus one
//! diagnostic switch, and keep its K loop instruction for instruction (checked on the NAK listings, T317a); each one only
//! makes one more piece of the loop **inert at run time** (a test or a step the compiler cannot fold):
//!
//! - [`D1_L1`]: the K step is `m / (m + 1)` = 0, so every slice re-reads the first slice's addresses — the loads hit L1,
//!   nothing comes from L2 or the board's memory after the first slice. Same 205 instructions per slice as [`V9N_NT`].
//! - [`D2_NOSTS`]: in addition the next slice is neither converted to f16 nor stored in shared memory (both stages get the
//!   first slice before the loop). 156 instructions per slice run.
//! - [`D3_NOLDG`]: in addition no load is issued. 97 instructions per slice run: 32 `hmma`, 16 `ldsm`, the barrier.
//!
//! Same registers (160 → the same blocks per SM as [`V9N_NT`] at both steps), the same shared memory, block, grid,
//! constant buffer and products ([`crate::mm_tc_v9::fits`] with [`V9N_NT`]). **The result is not `mm_tc`'s**: all three
//! compute the product of the first K slice repeated, `C = A'·B'ᵀ (+ bias)` with `A'[:, 32 j + c] = A[:, c]` and
//! `B'[:, 32 j + c] = B[:, c]` ([`tiled_operands`]) — the same bits for all three, so a board run can show that each
//! loop really ran (`mm_tc` on the tiled operands = the same bits, if the hypothesis of `gpu_sim` holds). The CPU model
//! is `gpu_sim::cmdproc::mm_tc_diag_on_cpu`. Tested **only in SIMULARE**; nothing here has run on a board.

use crate::mm_tc_v9::{Program, V9N_NT};

/// `tools/nak/out2/mm_tc_d1_l1.sm86.sass`: loads from L1 only.
pub const MM_TC_D1_L1: &[u8] = include_bytes!("../../../tools/nak/out2/mm_tc_d1_l1.sm86.sass");
/// `tools/nak/out2/mm_tc_d2_nosts.sm86.sass`: and no conversion / store of the next slice.
pub const MM_TC_D2_NOSTS: &[u8] =
    include_bytes!("../../../tools/nak/out2/mm_tc_d2_nosts.sm86.sass");
/// `tools/nak/out2/mm_tc_d3_noldg.sm86.sass`: and no load.
pub const MM_TC_D3_NOLDG: &[u8] =
    include_bytes!("../../../tools/nak/out2/mm_tc_d3_noldg.sm86.sass");

/// The baseline the three are measured against (`mm_tc_v9n_nt`, unchanged).
pub const BASELINE: Program = V9N_NT;

pub const D1_L1: Program = Program {
    name: "mm_tc_d1_l1",
    code: MM_TC_D1_L1,
    sha256: "bee96034dcfc28f0338ba64461474ba44f43f6fdfd23ab55b3a9566bde4fd47b",
    registers: 160,
    narrow: true,
    trans: crate::mm_tc::TB,
};
pub const D2_NOSTS: Program = Program {
    name: "mm_tc_d2_nosts",
    code: MM_TC_D2_NOSTS,
    sha256: "1b134a37bf11df5704d79e566009ff8de7e44bbe794a478d97fec6d3222bdc8b",
    registers: 160,
    narrow: true,
    trans: crate::mm_tc::TB,
};
pub const D3_NOLDG: Program = Program {
    name: "mm_tc_d3_noldg",
    code: MM_TC_D3_NOLDG,
    sha256: "a540972ff4cb585e9ab12bd70cddd286f4bb28efa671b503cbbd7aa8da0caf00",
    registers: 160,
    narrow: true,
    trans: crate::mm_tc::TB,
};

/// The three, in the order of the probe (each removes one more piece).
pub const PROGRAMS: [Program; 3] = [D1_L1, D2_NOSTS, D3_NOLDG];

/// May the diagnostic programs run this product? Exactly when [`V9N_NT`] may ([`crate::mm_tc_v9::fits`]).
pub fn fits(args: &crate::mm_tc::Args) -> bool {
    crate::mm_tc_v9::fits(&V9N_NT, args)
}

/// What the three programs compute, as ordinary `mm_tc` operands (op(B) = Bᵀ, B stored n × k): the first K slice
/// (columns 0..32 of A, m × k, and of B, n × k) repeated k / 32 times. `None` unless k is a non-zero multiple of 32 and
/// the slices have the sizes m × k and n × k.
pub fn tiled_operands(
    a: &[f32],
    b: &[f32],
    m: usize,
    n: usize,
    k: usize,
) -> Option<(alloc::vec::Vec<f32>, alloc::vec::Vec<f32>)> {
    if k == 0 || !k.is_multiple_of(32) || a.len() < m * k || b.len() < n * k {
        return None;
    }
    let tile = |x: &[f32], rows: usize| {
        let mut out = alloc::vec![0.0f32; rows * k];
        for r in 0..rows {
            for c in 0..k {
                out[r * k + c] = x[r * k + c % 32];
            }
        }
        out
    };
    Some((tile(a, m), tile(b, n)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::occupancy::{Kernel, Reserve, SM86, blocks_per_sm};
    use crate::sha256::digest as sha256;

    #[test]
    fn programs_are_the_compiled_ones() {
        for p in PROGRAMS {
            assert_eq!(p.code.len() % 16, 0, "{}", p.name);
            let hex: alloc::string::String = sha256(p.code)
                .iter()
                .map(|b| alloc::format!("{b:02x}"))
                .collect();
            assert_eq!(hex, p.sha256, "{}", p.name);
            assert_ne!(p.code, BASELINE.code, "{}", p.name);
            assert_eq!(p.shared(), BASELINE.shared(), "{}", p.name);
            assert_eq!(p.block(), BASELINE.block(), "{}", p.name);
        }
        assert_ne!(D1_L1.code, D2_NOSTS.code);
        assert_ne!(D2_NOSTS.code, D3_NOLDG.code);
    }

    /// E0 (occupancy part): the same blocks per SM as the baseline at 64 KiB and at 100 KiB, both readings of the
    /// reserve — so a time difference cannot come from occupancy.
    #[test]
    fn same_occupancy_as_the_baseline() {
        let k = |p: &Program| Kernel {
            name: p.name,
            threads: p.block()[0],
            registers: p.registers,
            shared_bytes: p.shared().bytes,
        };
        for p in PROGRAMS {
            for step in [64 << 10, crate::qmd::SM_CONFIG_STEP_100K] {
                for r in [Reserve::None, Reserve::OneKib] {
                    let got = blocks_per_sm(&SM86, &k(&p), step, r).unwrap().blocks;
                    let want = blocks_per_sm(&SM86, &k(&BASELINE), step, r).unwrap().blocks;
                    assert_eq!(got, want, "{} {step} {r:?}", p.name);
                }
            }
        }
    }

    #[test]
    fn tiled_operands_repeat_the_first_slice() {
        let a: alloc::vec::Vec<f32> = (0..2 * 64).map(|i| i as f32).collect();
        let b: alloc::vec::Vec<f32> = (0..3 * 64).map(|i| -(i as f32)).collect();
        let (ta, tb) = tiled_operands(&a, &b, 2, 3, 64).unwrap();
        assert_eq!(ta[..32], a[..32]);
        assert_eq!(ta[32..64], a[..32]);
        assert_eq!(ta[64 + 40], a[64 + 8]);
        assert_eq!(tb[2 * 64 + 63], b[2 * 64 + 31]);
        assert!(tiled_operands(&a, &b, 2, 3, 48).is_none());
        assert!(tiled_operands(&a, &b, 2, 3, 0).is_none());
        assert!(tiled_operands(&a[..10], &b, 2, 3, 64).is_none());
        // k = 32: the operands themselves
        let (ta, _) = tiled_operands(&a[..64], &b[..96], 2, 3, 32).unwrap();
        assert_eq!(ta, a[..64]);
    }
}
