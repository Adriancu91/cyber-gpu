//! T390 (CALCUL on MEASURED numbers): the split probe of `mm_s8_v9n_nt_rs` on the board (`--mm-s8-desparte`,
//! os-582, `Cyber-hub/rezultate/os-automat/2026-12-04/ciclu-auto-20261204-1543.txt` + `gpu-jurnal-445.txt`), read
//! against the predictions M3-M5 and the reading rule written before the board (`docs/C-169_PAS_8BITI_PLAN.md` §63),
//! and the numbers behind the plan of §70 (the persistent variant). The medians are MEASURED (20 launches each, @100k);
//! everything else is arithmetic.

/// (name, rows of C, columns of C, K, D0 ns, D1 ns, D2 ns) as printed by the OS.
const PROBE: [(&str, u64, u64, u64, u64, u64, u64); 8] = [
    ("inainte-qkv", 3_072, 2_304, 768, 172_896, 79_648, 56_960),
    ("dx-qkv", 3_072, 768, 2_304, 125_696, 29_504, 17_664),
    ("dx-out", 3_072, 768, 768, 59_936, 29_632, 17_600),
    ("dx-fc", 3_072, 768, 3_072, 164_576, 29_440, 17_600),
    ("dw-qkv", 2_304, 768, 3_072, 147_104, 26_784, 16_096),
    ("dw-out", 768, 768, 3_072, 71_488, 9_440, 8_896),
    ("dw-fc", 3_072, 768, 3_072, 163_776, 29_664, 17_536),
    ("dw-proj", 768, 3_072, 3_072, 166_560, 30_016, 17_440),
];
const SLOTS: u64 = 48 * 3;
const STEP_PROFILE_US: f64 = 11_861.0; // os-576, in the step

fn waves(m: u64, n: u64) -> u64 {
    ((m / 128) * (n / 64)).div_ceil(SLOTS)
}

fn sum_x12_us(pick: impl Fn(&(&str, u64, u64, u64, u64, u64, u64)) -> u64) -> f64 {
    PROBE.iter().map(pick).sum::<u64>() as f64 * 12.0 / 1_000.0
}

#[test]
fn t390a_sums_match_the_os_line() {
    // OS: "suma x12: D0 12.864 ms, D1 3.169 ms, D2 2.037 ms, D1 - D2 1.132 ms".
    assert_eq!(sum_x12_us(|f| f.4).round(), 12_864.0);
    assert_eq!(sum_x12_us(|f| f.5).round(), 3_170.0);
    assert_eq!(sum_x12_us(|f| f.6).round(), 2_038.0);
    assert_eq!((sum_x12_us(|f| f.5) - sum_x12_us(|f| f.6)).round(), 1_132.0);
    let w: u64 = PROBE.iter().map(|f| waves(f.1, f.2)).sum();
    assert_eq!(w, 19);
}

#[test]
fn t390b_m3_sum_just_over_band_every_form_within_25_percent() {
    // M3: the sum 11.6-12.6 ms -> 12.864: MISSED by 0.26 ms; +8.5 % over the in-step profile.
    let d0 = sum_x12_us(|f| f.4);
    assert!(d0 > 12_600.0 && d0 < 12_900.0);
    assert_eq!(((d0 / STEP_PROFILE_US - 1.0) * 1000.0).round(), 85.0);
    // The per-form part of M3 (no form more than +-25 % off the §63 model): CONFIRMED, the worst is dw-proj +11 %.
    for f in &PROBE {
        let model = waves(f.1, f.2) as f64 * (16.4 + (f.3 / 64) as f64 * 1.22);
        let dev = f.4 as f64 / 1_000.0 / model - 1.0;
        assert!(dev.abs() < 0.12, "{} {}", f.0, dev);
    }
}

#[test]
fn t390c_refit_from_the_probe() {
    // Same waves, same block count, only K differs: dx-out (12 slices) and dx-fc (48 slices) give the two numbers.
    let ts: f64 = (164_576.0 - 59_936.0) / (36.0 * 2.0) / 1_000.0;
    let e = (59_936.0 / 1_000.0 - 2.0 * 12.0 * ts) / 2.0;
    assert!((ts - 1.453).abs() < 0.001); // us per slice and wave (the §48 fit said 1.22)
    assert!((e - 12.53).abs() < 0.01); // us fixed per wave (the §48 fit said 16.4)
    // The fixed part agrees with D1 on its own (2-wave forms: 13.4-15.0 us per wave = e + one slice).
    for f in PROBE.iter().filter(|f| waves(f.1, f.2) == 2) {
        let d1 = f.5 as f64 / 2_000.0;
        assert!((d1 - (e + ts)).abs() < 1.2, "{} {}", f.0, d1);
    }
    // The loop at 1.453 us: 54 % of the peak at 1.95 GHz (the §63 text said 65 % with 1.22).
    let loop_ops = 3.0 * 128.0 * 64.0 * 64.0 * 2.0 / (ts * 1e-6);
    let peak_sm = 2_048.0 * 1.95e9;
    assert_eq!((loop_ops / peak_sm * 100.0).round(), 54.0);
    // Fixed part of the step: 19 waves x 12 x e = 2.86 ms.
    assert!((19.0 * 12.0 * e / 1_000.0 - 2.856).abs() < 0.001);
}

#[test]
fn t390d_m4_m5_and_the_reading_rule() {
    // M4: D1 x 12 = 3.17 ms in the band 2.6-5.5 (central 4.0): CONFIRMED (low side).
    let d1 = sum_x12_us(|f| f.5);
    assert!((2_600.0..=5_500.0).contains(&d1));
    // M5: D1 - D2 per wave, all 19 waves: 4.97 us -> at the lower edge of 5-13; the 2-wave forms 5.3-6.3, the 6-wave
    // form 3.8, the half wave 0.5. Exposed bytes / time = 900 GB/s > the 608 GB/s of the memory: part of the writing
    // already hides (after the first wave of a launch). M5 MISSED (narrowly, below the band).
    let wr = (sum_x12_us(|f| f.5) - sum_x12_us(|f| f.6)) / 12.0 / 19.0;
    assert!((wr - 4.97).abs() < 0.01);
    let bytes: u64 = PROBE.iter().map(|f| f.1 * f.2 * 4).sum();
    assert_eq!(bytes, 84_934_656);
    let gbs = bytes as f64 / ((sum_x12_us(|f| f.5) - sum_x12_us(|f| f.6)) / 12.0 * 1e-6) / 1e9;
    assert_eq!(gbs.round(), 900.0);
    // The rule of §63, in its order:
    // (1) D1 x 12 >= 3.0 ms AND writing >= 6 us per wave -> 3.17 yes, 4.97 no -> not taken (borderline).
    assert!(d1 >= 3_000.0 && wr < 6.0);
    // (2) D2 >= 8 us per wave -> every form 8.0-9.5 -> TAKEN: the lever is the number of waves (persistent).
    for f in &PROBE {
        let d2 = f.6 as f64 / 1_000.0 / waves(f.1, f.2) as f64;
        assert!((8.0..9.6).contains(&d2), "{} {}", f.0, d2);
    }
    // (3) D1 x 12 < 2.0 ms -> no.
    assert!(d1 >= 2_000.0);
}

#[test]
fn t390e_persistent_ceiling() {
    // Wave changes inside a launch: 19 waves - 8 launches = 11 per layer, 132 per step.
    let changes: u64 = PROBE.iter().map(|f| waves(f.1, f.2) - 1).sum::<u64>() * 12;
    assert_eq!(changes, 132);
    // Ceiling = every change costs only its loop: 132 x (e - Ts) = 1.46 ms (nothing hides the first wave of a launch).
    let (ts, e) = (1.4533_f64, 12.528_f64);
    assert!((changes as f64 * (e - ts) / 1_000.0 - 1.462).abs() < 0.001);
    // Part already hidden today in the 6-wave launch (writing of waves 1-5 under the next wave):
    // 6 x 6.0 us expected - 22.7 us seen = ~13 us over 5 changes.
    let hidden: f64 = 6.0 * 6.0 - (79_648.0 - 56_960.0) / 1_000.0;
    assert!((hidden - 13.3).abs() < 0.1);
}
