//! T568 (C-221 D, the centre's note of 1 Jan 08:03: Adrian's study `idei/2027-01-01-adrian-drumul-ram-placa/STUDIU.md`
//! §4.1, read next to row 3 of our list, `docs/C-221_DRUMUL_RAM_PLACA.md`). CALCUL only: host integer / float arithmetic
//! on the storage codes the study proposes for the AdamW state. Nothing here runs on (or simulates) the board, and no
//! `opt_step` of ours changes: the asserts only check, bit by bit, the claims our answer
//! (`docs/C-221_STUDIUL_ADRIAN.md`) leans on before anyone writes a new optimizer program.
//!
//! The codes, written from the study's description (our code):
//! - "u8.8" for v >= 0: keep f32 bits 30..15 (8 exponent + 8 mantissa bits; the sign is always 0):
//!   `code = (bits + add) >> 15`, `v = code << 15`; `add` = 16 384 rounds to nearest, `add` in 0..32 768 from a fixed
//!   integer hash of (weight index, step) is the "dice" (stochastic rounding);
//! - bf16 keeps bits 31..16 (sign + 8 + 7): `(bits + add) >> 16`, nearest with `add` = 32 768.

/// u8.8: store with `add` (0..=32 767), read back.
fn u88(v: f32, add: u32) -> f32 {
    f32::from_bits(((v.to_bits() + add) >> 15) << 15)
}

/// bf16 (truncating the f32 pattern with `add`, 0..=65 535), read back.
fn bf16(x: f32, add: u32) -> f32 {
    f32::from_bits(((x.to_bits() + add) >> 16) << 16)
}

/// f16 round to nearest (even), read back: a plain software model, enough for the small values checked here.
fn f16_rne(x: f32) -> f32 {
    // Smallest f16 subnormal is 2^-24; every f16 value in [0, 2^-14) is a multiple of it.
    let q = 2f32.powi(-24);
    if x.abs() < 2f32.powi(-14) {
        let n = (x / q).round_ties_even();
        return n * q;
    }
    // Normal f16: 10 mantissa bits.
    let e = x.abs().log2().floor() as i32;
    let step = 2f32.powi(e - 10);
    (x / step).round_ties_even() * step
}

/// A fixed integer hash of (index, step), 15 bits: the same integer ops on the CPU oracle and on the board.
fn dice(i: u32, t: u32) -> u32 {
    let mut x = i.wrapping_mul(0x9e37_79b1) ^ t.wrapping_mul(0x85eb_ca77);
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x & 0x7fff
}

const B2: f32 = 0.999;

/// T568-1: zero stays zero, +inf stays +inf, a NaN stays a NaN, under every `add` (the K2 scan still sees them).
#[test]
fn t568_1_zero_inf_nan_survive() {
    for add in [0u32, 1, 16_384, 32_767] {
        assert_eq!(u88(0.0, add).to_bits(), 0);
        assert_eq!(u88(f32::INFINITY, add), f32::INFINITY);
        assert!(u88(f32::NAN, add).is_nan());
    }
    // The only edge: the largest finite f32 can round up to +inf with the dice. v <= 1 after the clip at norm 1.0
    // (g^2 <= 1), so this is never reached in training; the K2 scan would catch it anyway.
    assert_eq!(u88(f32::MAX, 32_767), f32::INFINITY);
    assert!(u88(1.0, 32_767) < 1.01);
}

/// T568-2: with the dice, the stored value is exactly unbiased: the mean over all 32 768 adds equals v (f64 sum).
#[test]
fn t568_2_dice_is_exactly_unbiased() {
    for &v in &[1.0e-10f32, 3.7e-9, 1.974_951e-10, 0.123_456, 1.999_999] {
        let sum: f64 = (0..32_768u32).map(|a| u88(v, a) as f64).sum();
        let mean = sum / 32_768.0;
        assert!(
            ((mean - v as f64) / v as f64).abs() < 1e-12,
            "v {v}: mean {mean}"
        );
        // Worst single error: one u8.8 step, at most 2^-8 relative (0.39 %).
        for a in [0u32, 32_767] {
            assert!(((u88(v, a) - v) / v).abs() <= 2f32.powi(-8));
        }
    }
}

/// T568-3: why bf16 (and u8.8) without the dice freeze v. With g = 0, v should fall by 0.1 % per step; rounded to
/// nearest, bf16 keeps every one of its 128 values in [1, 2) unchanged, so v can only go up. u8.8 to nearest freezes
/// most of its 256 values too (its step is finer, but its half step still exceeds 0.1 % on most of the octave).
#[test]
fn t568_3_nearest_freezes_decay() {
    let mut bf_frozen = 0;
    for m in 0..128u32 {
        let x = f32::from_bits(0x3f80_0000 | m << 16); // bf16 value in [1, 2)
        if bf16(B2 * x, 0x8000) == x {
            bf_frozen += 1;
        }
    }
    assert_eq!(
        bf_frozen, 128,
        "bf16 to nearest: every value in the octave stays put under v *= 0.999"
    );

    let mut u_frozen = 0;
    for m in 0..256u32 {
        let x = f32::from_bits(0x3f80_0000 | m << 15); // u8.8 value in [1, 2)
        if u88(B2 * x, 16_384) == x {
            u_frozen += 1;
        }
    }
    // Half step 2^-9 against 0.001 x: frozen while x <= 1.953 (the tie included), except 1.0 itself (it falls into the finer octave
    // below): 244 of 256 values.
    assert_eq!(u_frozen, 244, "u8.8 to nearest frozen: {u_frozen}");

    // With the dice, 3 000 steps of pure decay from 1.0: the mean over 2 000 weights lands on 0.999^3000 (unbiased),
    // while one weight alone wanders (the relative rounding errors add up like a random walk in log v when nothing new
    // comes in: ~0.11 % x sqrt(3000) ~ 6 %; with fresh g^2 each step they are damped, the study's +-3.3 %).
    let exact = B2.powi(3_000) as f64; // ~0.0497
    let (mut sum, mut worst) = (0.0f64, 0.0f64);
    for i in 0..2_000u32 {
        let mut v = 1.0f32;
        for t in 1..=3_000u32 {
            v = u88(B2 * v, dice(i, t));
        }
        let r = v as f64 / exact;
        sum += r;
        worst = worst.max((r - 1.0).abs());
    }
    let mean = sum / 2_000.0;
    eprintln!("T568-3: mean ratio {mean:.4}, worst single weight {worst:.3}");
    assert!((mean - 1.0).abs() < 0.01, "mean ratio {mean}");
    assert!(worst < 0.4, "one weight alone: {worst}");
    // To nearest, the same decay stops near the top of the octave below 1.0 (~0.977) and never reaches 0.05.
    let mut w = 1.0f32;
    for _ in 1..=3_000u32 {
        w = u88(B2 * w, 16_384);
    }
    assert!(w > 0.9, "nearest stays stuck high: {w}");
}

/// T568-4: the scale on our shape. 16 x 768 has 126 383 616 weights (T567); with the gradient norm clipped at 1.0 the
/// root-mean-square of one gradient element is at most 1 / sqrt(n) ~ 8.9e-5, so v ~ g^2 sits near 7.9e-9 at most:
/// far below the smallest f16 normal (6.1e-5) and even below the smallest f16 subnormal (6.0e-8) -> plain f16 for v
/// stores zero. m ~ g sits at or below 8.9e-5: much of it in f16's subnormal range (SIM-M16 at 4 x 256 already counted
/// 81 % subnormal), where the relative error grows as the value shrinks; bf16 keeps f32's exponent range.
#[test]
fn t568_4_scale_of_our_state() {
    let n: f64 = 126_383_616.0;
    let g_rms = 1.0 / n.sqrt();
    assert!((g_rms - 8.895e-5).abs() < 1e-8);
    let v_max = (g_rms * g_rms) as f32;
    assert!(
        v_max < 6.0e-8,
        "v of the clipped step below the smallest f16 subnormal"
    );
    assert_eq!(f16_rne(v_max), 0.0);
    assert!(u88(v_max, 16_384) > 0.0);

    // m a tenth of the rms (1e-5 order): relative error f16 vs bf16 to nearest.
    let m = (g_rms / 10.0) as f32 * 1.234_567;
    let e16 = ((f16_rne(m) - m) / m).abs();
    let ebf = ((bf16(m, 0x8000) - m) / m).abs();
    assert!(m < 6.1e-5, "in f16's subnormal range");
    assert!(ebf <= 2f32.powi(-8));
    // f16 keeps 11 bits only above 6.1e-5; here the spacing is 2^-24 ~ 6e-8, i.e. ~0.5 % of m, and 5 % at m ~ 1e-6.
    let m6 = 1.1e-6f32;
    let e16_6 = ((f16_rne(m6) - m6) / m6).abs();
    assert!(e16_6 > 0.01, "f16 at 1e-6: {e16_6}");
    assert!(((bf16(m6, 0x8000) - m6) / m6).abs() <= 2f32.powi(-8));
    let _ = e16;
}

/// T568-5: the byte counts of the study's table for our shapes (m on 16 bits + v on u8.8 = 4 B per weight freed).
#[test]
fn t568_5_freed_bytes() {
    let mib = |w: u64| (w * 4) as f64 / (1u64 << 20) as f64;
    assert!((mib(126_383_616) - 482.2).abs() < 0.1);
    assert!((mib(98_032_128) - 373.96).abs() < 0.01);
    // opt_step traffic per weight today: read w, g, m, v (16 B), write w, m, v (12 B) = 28 B; with m, v on 2 B each:
    // read 12, write 8 = 20 B, i.e. the optimizer reads and writes 29 % fewer bytes (DEDUS: it is memory-bound).
    let today = 16 + 12;
    let short = (4 + 4 + 2 + 2) + (4 + 2 + 2);
    assert_eq!((today, short), (28, 20));
    assert!(((1.0 - short as f64 / today as f64) - 0.2857).abs() < 1e-3);
}
