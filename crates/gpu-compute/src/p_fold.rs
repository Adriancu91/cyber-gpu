//! C-210 R-8 "the folded triangle", COADA nr. 39 (`docs/C-210_R8_TRIUNGHI.md`; predictions R8T-1…R8T-8 pushed before
//! this code, `0424037`; session 511): the address map of P [B, H, T, T] f32 **folded on 64 × 64 tiles**, the layout
//! `attn_fwd_tc.comp -DFOLD` writes and the two backward programs `-DFOLD` read.
//!
//! Row tile `rt` of a head sits beside row tile `nt − 1 − rt` (`nt = T / 64`, the pair block `x` of `attn_fwd_tc`
//! already does): `x = min(rt, nt − 1 − rt)`; key tile `kt ≤ rt` goes to folded column tile `kt` (if `rt = x`) or
//! `x + 1 + kt` (otherwise). A head has `64·⌈nt/2⌉` folded rows of `W = 64·(nt + 1)` floats. Only the tiles `kt ≤ rt`
//! exist (the diagonal tile whole). For an even `nt` the map is onto (no gaps); for an odd `nt` the middle row tile is
//! alone and ⌈nt/2⌉ tiles per head stay unused.
//!
//! Pure arithmetic (CALCUL); nothing here touches a GPU.

/// The folded P of one head: `(rows, width)` in floats, or `None` if `t` is not a positive multiple of 64.
pub fn head_shape(t: usize) -> Option<(usize, usize)> {
    if t == 0 || !t.is_multiple_of(64) {
        return None;
    }
    let nt = t / 64;
    Some((64 * nt.div_ceil(2), 64 * (nt + 1)))
}

/// Floats of the folded P of one head (`rows · width`).
pub fn head_floats(t: usize) -> Option<usize> {
    head_shape(t).map(|(r, w)| r * w)
}

/// Bytes of the folded P zone for `batch` sequences and `heads` heads (f32).
pub fn zone_bytes(batch: usize, heads: usize, t: usize) -> Option<u64> {
    let per = head_floats(t)? as u64;
    (batch as u64)
        .checked_mul(heads as u64)?
        .checked_mul(per)?
        .checked_mul(4)
}

/// Bytes of today's P zone ([B, H, T, T] f32).
pub fn full_bytes(batch: usize, heads: usize, t: usize) -> u64 {
    batch as u64 * heads as u64 * t as u64 * t as u64 * 4
}

/// The folded row and column tile of tile `(rt, kt)` (`kt ≤ rt < nt`), or `None` above the diagonal.
pub fn fold_tile(nt: usize, rt: usize, kt: usize) -> Option<(usize, usize)> {
    if rt >= nt || kt > rt {
        return None;
    }
    let x = rt.min(nt - 1 - rt);
    let ct = if rt == x { kt } else { x + 1 + kt };
    Some((x, ct))
}

/// The float index of P (b, h, i, j) in the folded zone, or `None` when (i, j) lies in a tile above the diagonal tile
/// (never stored) or out of range. `heads` is H.
pub fn index(t: usize, heads: usize, b: usize, h: usize, i: usize, j: usize) -> Option<usize> {
    let (rows, w) = head_shape(t)?;
    if h >= heads || i >= t || j >= t {
        return None;
    }
    let (x, ct) = fold_tile(t / 64, i / 64, j / 64)?;
    Some(((b * heads + h) * rows + 64 * x + i % 64) * w + 64 * ct + j % 64)
}

/// Folds a whole P [batch, heads, t, t] (row-major) into a zone of [`zone_bytes`] / 4 floats; the unused tiles of an
/// odd `nt` get `gap`. `None` for a bad shape or length.
pub fn fold(
    p: &[f32],
    batch: usize,
    heads: usize,
    t: usize,
    gap: f32,
) -> Option<alloc::vec::Vec<f32>> {
    if p.len() != batch * heads * t * t {
        return None;
    }
    let n = (zone_bytes(batch, heads, t)? / 4) as usize;
    let mut out = alloc::vec![gap; n];
    for b in 0..batch {
        for h in 0..heads {
            for i in 0..t {
                let row = ((b * heads + h) * t + i) * t;
                let jn = 64 * (i / 64 + 1);
                let at = index(t, heads, b, h, i, 0)?;
                out[at..at + jn].copy_from_slice(&p[row..row + jn]);
            }
        }
    }
    Some(out)
}

/// Unfolds a zone back to P [batch, heads, t, t]; every float of a tile above the diagonal tile gets `above`.
pub fn unfold(
    z: &[f32],
    batch: usize,
    heads: usize,
    t: usize,
    above: f32,
) -> Option<alloc::vec::Vec<f32>> {
    if z.len() as u64 * 4 != zone_bytes(batch, heads, t)? {
        return None;
    }
    let mut out = alloc::vec![above; batch * heads * t * t];
    for b in 0..batch {
        for h in 0..heads {
            for i in 0..t {
                let row = ((b * heads + h) * t + i) * t;
                let jn = 64 * (i / 64 + 1);
                let at = index(t, heads, b, h, i, 0)?;
                out[row..row + jn].copy_from_slice(&z[at..at + jn]);
            }
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// R8T-4: a bijection of the tiles kt ≤ rt onto the rectangle (even nt: onto; odd nt: exactly ⌈nt/2⌉ empty tiles
    /// per head), rows at 16 bytes, and the folded columns of a row tile contiguous (a vec4 never crosses a tile).
    #[test]
    fn r8t4_the_map_is_a_bijection() {
        for t in [64usize, 128, 448, 512, 576] {
            let nt = t / 64;
            let (rows, w) = head_shape(t).unwrap();
            assert_eq!((w * 4) % 16, 0);
            let mut hit = alloc::vec![0u8; rows * w];
            for i in 0..t {
                for j in 0..t {
                    let k = index(t, 1, 0, 0, i, j);
                    if j / 64 <= i / 64 {
                        let k = k.unwrap();
                        hit[k] += 1;
                        // the row tile's key tiles are contiguous: (i, j) and (i, 0) are j floats apart
                        assert_eq!(k, index(t, 1, 0, 0, i, 0).unwrap() + j);
                    } else {
                        assert!(k.is_none());
                    }
                }
            }
            assert!(hit.iter().all(|&c| c <= 1), "suprapunere la T = {t}");
            let empty = hit.iter().filter(|&&c| c == 0).count();
            let want = if nt % 2 == 0 {
                0
            } else {
                nt.div_ceil(2) * 64 * 64
            };
            assert_eq!(empty, want, "T = {t}");
        }
        assert_eq!(head_shape(512), Some((256, 576)));
        assert_eq!(head_shape(500), None);
        assert_eq!(index(512, 12, 0, 12, 0, 0), None);
        // heads and batches follow one another without overlap
        assert_eq!(index(512, 12, 1, 0, 0, 0), Some(12 * 256 * 576));
    }

    /// R8T-8 (CALCUL): #513 lot 6 — 72.0 MiB → 40.5 MiB per layer, −31.5 MiB; −378 / −504 / −819 MiB at 12 / 16 / 26.
    #[test]
    fn r8t8_bytes_at_513() {
        let mib = |b: u64| b as f64 / (1u64 << 20) as f64;
        let full = full_bytes(6, 12, 512);
        let z = zone_bytes(6, 12, 512).unwrap();
        assert_eq!(mib(full), 72.0);
        assert_eq!(mib(z), 40.5);
        assert_eq!(mib(full - z), 31.5);
        for (l, want) in [(12u64, 378.0), (16, 504.0), (26, 819.0)] {
            assert_eq!(mib(l * (full - z)), want);
        }
    }

    #[test]
    fn fold_unfold_round_trip() {
        let (b, h, t) = (2usize, 3usize, 192usize);
        let p: alloc::vec::Vec<f32> = (0..b * h * t * t).map(|k| k as f32).collect();
        let z = fold(&p, b, h, t, -1.0).unwrap();
        assert_eq!(z.len() as u64 * 4, zone_bytes(b, h, t).unwrap());
        let u = unfold(&z, b, h, t, f32::NAN).unwrap();
        for bb in 0..b {
            for hh in 0..h {
                for i in 0..t {
                    for j in 0..t {
                        let k = ((bb * h + hh) * t + i) * t + j;
                        if j / 64 <= i / 64 {
                            assert_eq!(u[k].to_bits(), p[k].to_bits());
                        } else {
                            assert!(u[k].is_nan());
                        }
                    }
                }
            }
        }
        // odd nt: the empty tiles keep the gap value
        assert_eq!(
            z.iter().filter(|&&v| v == -1.0).count(),
            b * h * 2 * 64 * 64
        );
    }
}
