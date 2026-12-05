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

// ---------------------------------------------------------------------------------------------------------------
// C-180 step 1 (session 378, `docs/C-180_D3H_PLAN.md`): the rate probe with f16 sums. Two more time-only programs
// on top of [`D3_NOLDG`] (`-DACC16` / `-DACC16P`): the same 16 ldsm per slice, the 32 hmma with f16 sums.
// ---------------------------------------------------------------------------------------------------------------

pub use gpu_compute::f16sum::{SumF16, f16_sum_model};

/// `tools/nak/out2/mm_tc_d3h.sm86.sass`: [`D3_NOLDG`] with f16 accumulators for the whole K loop (`-DACC16`).
pub const MM_TC_D3H: &[u8] = include_bytes!("../../../tools/nak/out2/mm_tc_d3h.sm86.sass");
/// `tools/nak/out2/mm_tc_d3p.sm86.sass`: [`D3_NOLDG`] with f16 sums per K slice of 32 promoted into f32 (`-DACC16P`).
pub const MM_TC_D3P: &[u8] = include_bytes!("../../../tools/nak/out2/mm_tc_d3p.sm86.sass");

/// C-180: f16 sums for the whole K loop. 128 registers (the f16 accumulators take half the registers); the same
/// blocks per SM as [`D3_NOLDG`] at 64 and 100 KiB (shared memory decides there, checked in the tests).
pub const D3H: Program = Program {
    name: "mm_tc_d3h",
    code: MM_TC_D3H,
    sha256: "b81c8eaa74caebad87cced97c8434fbb79547dacc16beace7900b96f9e3cfbd4",
    registers: 128,
    narrow: true,
    trans: crate::mm_tc::TB,
};
/// C-180: f16 sums per K slice of 32 promoted into f32 (64 `f2f` + 64 `fadd` more per slice on the listing).
pub const D3P: Program = Program {
    name: "mm_tc_d3p",
    code: MM_TC_D3P,
    sha256: "d572e4843e4a95c3c75557a31805b806e206ccbd89d68ec8f7877e172c9aea21",
    registers: 160,
    narrow: true,
    trans: crate::mm_tc::TB,
};

/// C-180's baseline in the same run: [`D3_NOLDG`] (os-523: 0,539 ms on qkv-513).
pub const C180_BASELINE: Program = D3_NOLDG;
/// C-180's two probe programs and how each sums along K, in the order of the probe.
pub const C180_PROGRAMS: [(Program, SumF16); 2] = [(D3H, SumF16::Whole), (D3P, SumF16::PerSlice32)];

/// `tools/nak/out2/mm_tc_d3q128.sm86.sass`: [`D3_NOLDG`] with f16 sums promoted into f32 once every 128 of K
/// (`-DACC16Q=128`, C-180 step 1b, session 387).
pub const MM_TC_D3Q128: &[u8] = include_bytes!("../../../tools/nak/out2/mm_tc_d3q128.sm86.sass");
/// `tools/nak/out2/mm_tc_d3q256.sm86.sass`: the same with the promotion once every 256 of K (`-DACC16Q=256`).
pub const MM_TC_D3Q256: &[u8] = include_bytes!("../../../tools/nak/out2/mm_tc_d3q256.sm86.sass");

/// C-180 step 1b: f16 sums promoted once every 128 of K. **192 registers** (the f32 sums plus 16 more f16 ones):
/// at 100 KiB only 2 blocks per SM fit, against 3 for [`D3_NOLDG`] (`docs/C-180_OS601.md` §4). Compiled and simulated
/// only; not asked of the board (the rule written before already decides without it, T413d).
pub const D3Q128: Program = Program {
    name: "mm_tc_d3q128",
    code: MM_TC_D3Q128,
    sha256: "41abf3b36df0bc4592a5ab4e92e70ba307594c94eac04182439c6c30617b3138",
    registers: 192,
    narrow: true,
    trans: crate::mm_tc::TB,
};
/// C-180 step 1b: f16 sums promoted once every 256 of K. 192 registers, as [`D3Q128`].
pub const D3Q256: Program = Program {
    name: "mm_tc_d3q256",
    code: MM_TC_D3Q256,
    sha256: "00011d45397dd28636eee35feabb6f8f7ed4d42905a1d11db3ef132fcf03588b",
    registers: 192,
    narrow: true,
    trans: crate::mm_tc::TB,
};
/// C-180 step 1b's two programs and how each sums along K (baseline still [`C180_BASELINE`]).
pub const C180B_PROGRAMS: [(Program, SumF16); 2] = [
    (D3Q128, SumF16::Promoted(128)),
    (D3Q256, SumF16::Promoted(256)),
];

/// The first output element that breaks the bound of [`loop_ran`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Breach {
    pub index: usize,
    pub got: f32,
    pub want: f64,
    pub bound: f64,
}

/// Did the K loop of a C-180 program run whole? `c` = what the program wrote (m × n), `a` / `b` = the operands it
/// read (already tiled, see [`tiled_operands`]). Each element is compared with R = the exact product of the
/// f16-rounded operands (f64, + bias) and must be within `τ = roundings · 2⁻¹⁰ · Σ|terms| + 2⁻¹⁴` (an upper bound for
/// any f16 rounding, nearest or not, written in `docs/C-180_D3H_PLAN.md` before any board number). With the
/// non-negative operands the probe asks for (all in [0, 1]), a loop stopped at half gives ~R / 2, far outside τ.
/// `Err(None)` for invalid sizes. A NaN breaks the bound.
#[allow(clippy::too_many_arguments)]
pub fn loop_ran(
    c: &[f32],
    a: &[f32],
    b: &[f32],
    bias: Option<&[f32]>,
    m: usize,
    n: usize,
    k: usize,
    kind: SumF16,
) -> Result<(), Option<Breach>> {
    use gpu_compute::mm_tc::round_f16;
    if k == 0 || !k.is_multiple_of(32) || a.len() < m * k || b.len() < n * k || c.len() < m * n {
        return Err(None);
    }
    if bias.is_some_and(|x| x.len() < n) {
        return Err(None);
    }
    let rel = kind.roundings(k) as f64 / 1024.0;
    for r in 0..m {
        for col in 0..n {
            let (mut s, mut abs) = (bias.map_or(0.0, |x| x[col] as f64), 0.0f64);
            for q in 0..k {
                let t = round_f16(a[r * k + q]) as f64 * round_f16(b[col * k + q]) as f64;
                s += t;
                abs += t.abs();
            }
            let bound = rel * abs + 1.0 / 16384.0;
            let got = c[r * n + col];
            let within = matches!(
                (got as f64 - s).abs().partial_cmp(&bound),
                Some(core::cmp::Ordering::Less | core::cmp::Ordering::Equal)
            );
            if !within {
                return Err(Some(Breach {
                    index: r * n + col,
                    got,
                    want: s,
                    bound,
                }));
            }
        }
    }
    Ok(())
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

    fn unit(seed: u64) -> impl FnMut() -> f32 {
        let mut s = seed;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 24) as f32
        }
    }

    /// C-180 H0 (part): the compiled programs, the same shared memory / block as `d3`, and the same blocks per SM
    /// as `d3` at 64 and 100 KiB with both readings of the reserve (d3h has fewer registers, shared memory decides).
    #[test]
    fn c180_programs_and_occupancy() {
        let k = |p: &Program| Kernel {
            name: p.name,
            threads: p.block()[0],
            registers: p.registers,
            shared_bytes: p.shared().bytes,
        };
        for (p, _) in C180_PROGRAMS {
            let hex: alloc::string::String = sha256(p.code)
                .iter()
                .map(|b| alloc::format!("{b:02x}"))
                .collect();
            assert_eq!(hex, p.sha256, "{}", p.name);
            assert_ne!(p.code, C180_BASELINE.code, "{}", p.name);
            assert_eq!(p.shared(), C180_BASELINE.shared(), "{}", p.name);
            assert_eq!(p.block(), C180_BASELINE.block(), "{}", p.name);
            for step in [64 << 10, crate::qmd::SM_CONFIG_STEP_100K] {
                for r in [Reserve::None, Reserve::OneKib] {
                    let got = blocks_per_sm(&SM86, &k(&p), step, r).unwrap().blocks;
                    let want = blocks_per_sm(&SM86, &k(&C180_BASELINE), step, r)
                        .unwrap()
                        .blocks;
                    assert_eq!(got, want, "{} {step} {r:?}", p.name);
                }
            }
        }
        assert_ne!(D3H.code, D3P.code);
    }

    /// C-180: the model of both programs passes the bound, a loop stopped at half breaks it, and the bound is not
    /// loose enough to swallow the half loop (with operands in [0, 1], as the probe asks).
    #[test]
    fn c180_model_within_bound_and_half_loop_caught() {
        let (m, n, k) = (8, 8, 768);
        let mut g = unit(0x180);
        let a0: alloc::vec::Vec<f32> = (0..m * k).map(|_| g()).collect();
        let b0: alloc::vec::Vec<f32> = (0..n * k).map(|_| g()).collect();
        let bias: alloc::vec::Vec<f32> = (0..n).map(|_| g()).collect();
        let (a, b) = tiled_operands(&a0, &b0, m, n, k).unwrap();
        for kind in [SumF16::Whole, SumF16::PerSlice32] {
            for bs in [None, Some(&bias[..])] {
                let c = f16_sum_model(&a, &b, bs, m, n, k, kind).unwrap();
                assert_eq!(loop_ran(&c, &a, &b, bs, m, n, k, kind), Ok(()), "{kind:?}");
                // a loop stopped at half (every slice adds the same piece, so half the slices = half the value)
                let half: alloc::vec::Vec<f32> = c.iter().map(|x| x / 2.0).collect();
                let e = loop_ran(&half, &a, &b, bs, m, n, k, kind)
                    .unwrap_err()
                    .unwrap();
                assert!(e.bound < (e.want - e.got as f64).abs(), "{kind:?}");
            }
        }
        // promotion is tighter than the whole-K f16 sum
        assert!(SumF16::PerSlice32.roundings(k) < SumF16::Whole.roundings(k));
        assert_eq!(SumF16::Whole.roundings(k), 48);
        // invalid sizes
        assert_eq!(
            loop_ran(&[], &a, &b, None, m, n, k, SumF16::Whole),
            Err(None)
        );
        assert!(f16_sum_model(&a, &b, None, m, n, 48, SumF16::Whole).is_none());
        assert!(f16_sum_model(&a, &b, Some(&bias[..2]), m, n, k, SumF16::Whole).is_none());
    }

    /// C-180 step 1b (session 387): `Promoted(L)` — `Promoted(32)` is `PerSlice32` bit for bit, the model passes the
    /// bound (L / 16 + 1 roundings: 9 at L = 128, 17 at L = 256), half a loop is caught, a run left over at the end is
    /// promoted (k = 96 with L = 64), and an L that is not a multiple of 32 is refused.
    #[test]
    fn c180b_promoted_model_and_bound() {
        let (m, n, k) = (6, 5, 768);
        let mut g = unit(0x180b);
        let a0: alloc::vec::Vec<f32> = (0..m * k).map(|_| g()).collect();
        let b0: alloc::vec::Vec<f32> = (0..n * k).map(|_| g()).collect();
        let bias: alloc::vec::Vec<f32> = (0..n).map(|_| g()).collect();
        let (a, b) = tiled_operands(&a0, &b0, m, n, k).unwrap();
        let p32 = f16_sum_model(&a, &b, Some(&bias), m, n, k, SumF16::PerSlice32).unwrap();
        let q32 = f16_sum_model(&a, &b, Some(&bias), m, n, k, SumF16::Promoted(32)).unwrap();
        assert_eq!(
            p32.iter()
                .map(|x| x.to_bits())
                .collect::<alloc::vec::Vec<_>>(),
            q32.iter()
                .map(|x| x.to_bits())
                .collect::<alloc::vec::Vec<_>>()
        );
        assert_eq!(
            SumF16::Promoted(32).roundings(k),
            SumF16::PerSlice32.roundings(k)
        );
        assert_eq!(SumF16::Promoted(128).roundings(k), 9);
        assert_eq!(SumF16::Promoted(256).roundings(k), 17);
        assert!(SumF16::Promoted(256).roundings(k) < SumF16::Whole.roundings(k));
        for l in [64, 128, 256] {
            let kind = SumF16::Promoted(l);
            for bs in [None, Some(&bias[..])] {
                let c = f16_sum_model(&a, &b, bs, m, n, k, kind).unwrap();
                assert_eq!(loop_ran(&c, &a, &b, bs, m, n, k, kind), Ok(()), "{kind:?}");
                let half: alloc::vec::Vec<f32> = c.iter().map(|x| x / 2.0).collect();
                assert!(
                    loop_ran(&half, &a, &b, bs, m, n, k, kind).is_err(),
                    "{kind:?}"
                );
            }
            // the longer the f16 run, the further from the f32 sum (on average over the outputs)
            let c = f16_sum_model(&a, &b, None, m, n, k, kind).unwrap();
            assert_ne!(
                c,
                f16_sum_model(&a, &b, None, m, n, k, SumF16::PerSlice32).unwrap()
            );
        }
        // a run left over at the end: k = 96, L = 64 -> runs of 64 and 32, the same as summing the two by hand
        let (k2, l) = (96usize, 64usize);
        let (a2, b2) = tiled_operands(&a0[..m * k2], &b0[..n * k2], m, n, k2).unwrap();
        let c = f16_sum_model(&a2, &b2, None, m, n, k2, SumF16::Promoted(l)).unwrap();
        let cols = |v: &[f32], rows: usize, q0: usize, q1: usize| -> alloc::vec::Vec<f32> {
            (0..rows)
                .flat_map(|r| v[r * k2 + q0..r * k2 + q1].iter().copied())
                .collect()
        };
        // each run is a whole-K f16 sum started at 0 (Whole on its own columns), then added in f32
        let r1 = f16_sum_model(
            &cols(&a2, m, 0, 64),
            &cols(&b2, n, 0, 64),
            None,
            m,
            n,
            64,
            SumF16::Whole,
        )
        .unwrap();
        let r2 = f16_sum_model(
            &cols(&a2, m, 64, 96),
            &cols(&b2, n, 64, 96),
            None,
            m,
            n,
            32,
            SumF16::Whole,
        )
        .unwrap();
        let by_hand: alloc::vec::Vec<f32> = r1.iter().zip(&r2).map(|(x, y)| x + y).collect();
        assert_eq!(c, by_hand);
        assert_eq!(
            loop_ran(&c, &a2, &b2, None, m, n, k2, SumF16::Promoted(l)),
            Ok(())
        );
        for bad in [0usize, 16, 48, 100] {
            assert!(
                f16_sum_model(&a, &b, None, m, n, k, SumF16::Promoted(bad)).is_none(),
                "{bad}"
            );
        }
    }

    /// C-180: on these operands the whole-K f16 sum really loses bits against the f32 sum (so the probe's d3h is
    /// not d3 with another name), while staying inside the bound.
    #[test]
    fn c180_whole_f16_differs_from_f32_sum() {
        let (m, n, k) = (4, 4, 768);
        let mut g = unit(7);
        let a: alloc::vec::Vec<f32> = (0..m * k).map(|_| g()).collect();
        let b: alloc::vec::Vec<f32> = (0..n * k).map(|_| g()).collect();
        let h = f16_sum_model(&a, &b, None, m, n, k, SumF16::Whole).unwrap();
        let p = f16_sum_model(&a, &b, None, m, n, k, SumF16::PerSlice32).unwrap();
        assert_ne!(h, p);
        // every whole-K value is an f16 value
        for x in &h {
            assert_eq!(gpu_compute::mm_tc::round_f16(*x), *x);
        }
    }
}
