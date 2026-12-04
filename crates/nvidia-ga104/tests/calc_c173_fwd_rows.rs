//! T381 (CALCUL, no board): C-173 "pieces left" — the 24 forward `q8_rows` of the 8-bit step (the A of the `out`
//! and `proj` products: the attention output O [t, 768] and the GELU output [t, 3 072]) that stay after `-wqa`.
//! Question: is there a fusion worth a row on the board? Study: `docs/C-169_PAS_8BITI_PLAN.md` §62.
//!
//! `q8_rows` (tools/nak/q8_rows.comp): one block per row, the row read twice inside the block (max, then round) — the
//! second read comes from L1 / L2 (a row is 3 / 12 KiB), so the memory sees one f32 read and one int8 write per value.

const T: u64 = 6 * 512;
const LAYERS: u64 = 12;

/// Bytes the memory moves for one `q8_rows` on x [t, k]: read f32, write int8, write t scales.
fn rows_bytes(k: u64) -> u64 {
    T * k * 4 + T * k + T * 4
}

/// The forward A of `out` (k = 768) and `proj` (k = 3 072).
const K_OUT: u64 = 768;
const K_PROJ: u64 = 3_072;

/// Measured speeds (GB/s = bytes / us / 1e3): 1b's three programs in os-571 (~530) and today's roundings (~419,
/// T377d). The floor of the memory for a copy-like pass on this board is ~560 (DEDUS from os-571).
const GBPS_BEST: f64 = 530.0;
const GBPS_TODAY: f64 = 419.0;

fn us(bytes: u64, gbps: f64) -> f64 {
    bytes as f64 / gbps / 1e3
}

#[test]
fn t381a_bytes_and_time_today() {
    let per_layer = rows_bytes(K_OUT) + rows_bytes(K_PROJ);
    assert_eq!(per_layer, 59_006_976);
    let step = per_layer * LAYERS;
    assert_eq!(step, 708_083_712); // 0.71 GB, = FWD_GB of T377
    let today = us(step, GBPS_TODAY);
    let best = us(step, GBPS_BEST);
    assert!((1_680.0..1_700.0).contains(&today), "{today}");
    assert!((1_330.0..1_345.0).contains(&best), "{best}");
    // The most a better `q8_rows` can give: ~0.35 ms per step.
    assert!((340.0..360.0).contains(&(today - best)));
}

#[test]
fn t381b_rounding_inside_the_producer_is_not_possible_with_the_same_bits() {
    // The scale of a row is max|row| / 127 over the WHOLE row. The producers write the row in pieces from many
    // blocks: the attention output 64 columns per head (12 heads), the GELU tail 128-column tiles (24 tiles).
    // A producer block cannot know the row's maximum before it writes its piece -> it cannot write the int8 copy
    // without a grid-wide step (not in our programs) or a second pass (= today's `q8_rows`).
    assert_eq!(K_OUT / 64, 12);
    assert_eq!(K_PROJ / 128, 24);
}

#[test]
fn t381c_product_reading_f32_a_loses() {
    // The other way: drop `q8_rows`, let the product read A in f32 and round on the fly (scale from per-tile maxima
    // written by the producer). The product reads its A once per 128-column tile of the output: n = 768 -> 6 times.
    let reads = 768 / 128;
    assert_eq!(reads, 6);
    for k in [K_OUT, K_PROJ] {
        let a_i8 = T * k;
        let today = rows_bytes(k) + reads * a_i8;
        // Even with only 2 reads of A (the rest from L2), f32 A already costs more than today.
        for r in [2u64, reads] {
            let f32_way = r * a_i8 * 4;
            let today_r = rows_bytes(k) + r * a_i8;
            assert!(f32_way > today_r, "k {k} reads {r}");
        }
        assert!(today > 0);
    }
}
