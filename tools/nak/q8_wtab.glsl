// C-173 (1b) (docs/C-169_PAS_8BITI_PLAN.md §51-§52): the table shared by q8_wmax / q8_wscale / q8_wq. Entry i (16 words,
// 64 bytes): w, q_rows, s_rows, q_cols, s_cols (u64, as two words each), n, k, the first block of the matrix in q8_wmax,
// in q8_wscale, in q8_wq, and pofs (where its partial maxima start in `part`, in floats: the row partials [n, k/128],
// then the column partials [n/64, k], as q8_colmax writes them). The blocks of one program are numbered matrix after
// matrix, so the entry of block b is the last one whose first block is <= b: a binary search over `count` entries,
// the same for every thread of the block (it depends on the block only).
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Tab { uint v[]; };

uint64_t wt_addr(Tab t, uint e, uint f) {
    return uint64_t(t.v[e * 16u + f]) | (uint64_t(t.v[e * 16u + f + 1u]) << 32);
}

// field: 12 = q8_wmax, 13 = q8_wscale, 14 = q8_wq
uint wt_find(Tab t, uint count, uint field, uint b) {
    uint lo = 0u;
    uint hi = count;
    while (hi - lo > 1u) {
        uint mid = (lo + hi) / 2u;
        if (t.v[mid * 16u + field] <= b) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}
