#!/usr/bin/env python3
"""C-157 p.2 after os-543 (`--q8-s2 --q8-s2-viteza`): the fc / proj launches at full speed vs the DEDUCED numbers of
session 326 (`q8_s2_os542.py`), and the stop rule of plan section 7 recomputed on MEASURED fc / proj.

Usage: python3 tools/buget-antrenare/q8_s2_os543.py <ciclu-auto-20261201-1231.txt>

Input: the cycle log of os-543 (hub `rezultate/os-automat/2026-12-01/`), lines `kt q8 <shape> <role> fused <prog>#<i>: <ns>`
(median of 20 per launch, MEASURED on the RTX 3070 Ti). The speed request was renewed before qkv, fc and proj (3 / 3 accepted).
The `out` Linear (768 x 768) is not in the row: it stays DEDUCED from the qkv fits, as in session 326.
"""
import re
import sys

import q8_s2_os542 as s326

LINE = re.compile(r"kt q8 (qkv|fc|proj) (fwd|dx|dw) fused (\w+)#(\d+): (\d+) ns")


def parse(path):
    got = {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = LINE.search(line)
            if m:
                shape, role, prog, idx, ns = m.groups()
                got[(shape, role, int(idx))] = (prog, int(ns))
    return got


def predicted(shape):
    """per-launch DEDUCED ns, same order as the S2 row (fused ending)."""
    t, k, n = s326.SHAPES[shape]
    x, w, dy = t * k / s326.M, n * k / s326.M, t * n / s326.M
    h = s326.helper_ns
    return {
        ("fwd", 0): h("rows", x), ("fwd", 1): h("rows", w), ("fwd", 2): s326.mm_ns("fwd", t, k, n),
        ("dx", 0): h("rows", dy), ("dx", 1): h("colmax", w), ("dx", 2): h("cols_t", w), ("dx", 3): s326.mm_ns("dx", t, k, n),
        ("dw", 0): h("colmax", dy), ("dw", 1): h("cols_t", dy), ("dw", 2): h("colmax", x), ("dw", 3): h("cols_t", x),
        ("dw", 4): s326.mm_ns("dw", t, k, n),
    }


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    got = parse(sys.argv[1])
    if len(got) != 36:
        print(f"expected 36 fused launches (3 shapes x 12), found {len(got)}")
        sys.exit(1)
    measured_total = {}
    worst = (0.0, "")
    for shape in ("qkv", "fc", "proj"):
        pred = predicted(shape)
        tot_m = tot_p = 0
        print(f"{shape}:")
        for (role, idx), p in pred.items():
            prog, ns = got[(shape, role, idx)]
            tot_m += ns
            tot_p += p
            ratio = ns / p * 1000
            if shape != "qkv" and abs(ratio - 1000) > worst[0]:
                worst = (abs(ratio - 1000), f"{shape} {role} {prog}#{idx} {ratio:.0f} permille")
            print(f"  {role:3s} {prog:18s}#{idx} measured {ns / 1000:7.1f} us  deduced {p / 1000:7.1f} us  {ratio:5.0f} permille")
        measured_total[shape] = tot_m / 1e6
        print(f"  Linear: measured {tot_m / 1e6:.3f} ms, deduced {tot_p / 1e6:.3f} ms ({tot_m / tot_p * 1000:.0f} permille)")
    print(f"largest per-launch miss on fc / proj: {worst[1]}")

    # q8_cols_t effective bandwidth (f32 in + int8 out = 5 B per element), all 3072 x 3072 / 3072 x 768 / 768 x 2304 cases
    print("q8_cols_t vs q8_rows on the same element count (MEASURED, GB/s at 5 B per element):")
    for shape in ("fc", "proj"):
        t, k, n = s326.SHAPES[shape]
        for (role, idx), (prog, ns) in sorted(((key[1:], v) for key, v in got.items() if key[0] == shape)):
            if prog in ("q8_rows", "q8_cols_t") and ns > 100_000:
                print(f"  {shape} {role} {prog}#{idx}: {ns / 1000:6.1f} us -> {t * max(k, n) * 5 / ns:5.0f} GB/s")

    # stop rule on MEASURED qkv / fc / proj (out still DEDUCED)
    s326.MEASURED_TOTAL_MS.update(measured_total)
    print()
    for label, x_in_ln, cols_fast in (("today's programs", False, False), ("+ S3c", True, False),
                                      ("+ S3c + q8_cols_t at q8_rows speed (S2b)", True, True)):
        step8 = stepv10 = helpers = mm = 0.0
        for shape, (t, k, n) in s326.SHAPES.items():
            s326.COLS_T_AT_ROWS_SPEED = cols_fast
            r = s326.linear(t, k, n, x_in_ln=x_in_ln and shape in ("qkv", "fc"))
            s326.COLS_T_AT_ROWS_SPEED = False
            total = r["total"] / 1e6
            if shape in measured_total:
                # replace the deduced total by the measured one; the S3c / S2b savings stay deduced deltas
                base = s326.linear(t, k, n)["total"] / 1e6
                total = measured_total[shape] + (total - base)
            v10 = s326.V10_QKV_MS * (t * k * n) / (3072 * 768 * 2304)
            step8 += 12 * total
            mm += 12 * r["mm"] / 1e6
            helpers += 12 * (total - r["mm"] / 1e6)
            stepv10 += 12 * v10
        gain = stepv10 - mm
        print(f"{label}: 4 Linear x 12 layers 8-bit {step8:6.2f} ms vs v10 {stepv10:6.2f} ms -> net {step8 - stepv10:+6.2f} ms;"
              f" helpers eat {helpers / gain * 1000:4.0f} permille of {gain:5.2f} ms (limit 800)")
    print("step today (os-542, `--pas-v10`): 107.92 ms; with the net above -> the 8-bit step lands near 107.9 + net (DEDUCED)")


if __name__ == "__main__":
    main()
