#!/usr/bin/env python3
"""C-157 p.2 after os-542 (`--q8-s2`): which times are at full speed, and what fc / proj would cost at full speed.

Usage: python3 tools/buget-antrenare/q8_s2_os542.py

Inputs (MEASURED on the RTX 3070 Ti, os-542, cycle 2026-12-01 09:31, `kt q8 ...` lines, median of 20 per launch):
  * qkv (t 3072, k 768, n 2304): every launch INSIDE the 600 s full-speed window (no `IN AFARA` line for it).
  * fc fwd (t 3072, k 768, n 3072): inside the window (its times match qkv scaled by size; see `check_fc_fwd`).
  * fc dX / dW and all of proj: the log says `IN AFARA FERESTREI DE VITEZA` (fc ran 492.6-822.0 s, proj 836.8-1164.6 s,
    the request lasts 600 s) -> NOT at full speed. `mm_tc qkv-513` in the same run (1179.7 s, also outside) took
    91.09 ms, 4.3x its usual 21.15 ms without any speed request -> the board was back at idle clocks (final state P8).
Everything below is DEDUCED from those numbers; nothing here ran on the board.
"""

M = 1_000_000

# ---- MEASURED in window (ns), qkv fused ending + chain mm/rescale, element counts in millions -----------------------
# helper: list of (elements_in_millions, ns)
ROWS = [(2304 * 768 / M, 27_968), (3072 * 768 / M, 35_200), (3072 * 2304 / M, 76_736)]
COLMAX = [(2304 * 768 / M, 28_512), (3072 * 768 / M, 30_400), (3072 * 2304 / M, 64_192)]
COLS_T = [(2304 * 768 / M, 47_104), (3072 * 768 / M, 57_216), (3072 * 2304 / M, 180_192)]
RESCALE = [(3072 * 768 / M, 41_760), (2304 * 768 / M, 32_416), (3072 * 2304 / M, 116_448)]
# mm_s8_v9n_nt_rs (fused) on qkv: fwd [M=t, K=k, N=n], dX [M=t, K=n, N=k], dW [M=n, K=t, N=k]
MM_RS_QKV = {"fwd": 173_280, "dx": 125_664, "dw": 146_464}
MM_NT_QKV = {"fwd": 155_360, "dx": 123_936, "dw": 143_328}
FC_FWD_IN_WINDOW = {"rows_x": 35_296, "rows_w": 34_912, "mm_rs": 230_464, "mm_nt": 211_040, "rescale": 154_208}

# f16 v10 per qkv Linear, MEASURED on the probe form qkv-513 = t 6144 (os-535 fwd 0.684, os-539 dX 0.656 / dW 0.944 ms).
# The S2 row runs t 3072 (lot 6), half the rows: mm_s8 halved exactly between t 6144 (os-531: 0.320 / 0.242 / 0.268 ms)
# and t 3072 (os-542: 0.155 / 0.124 / 0.143 ms), so v10 at t 3072 is taken as half (DEDUCED).
V10_QKV_6144_MS = 0.684 + 0.656 + 0.944
V10_QKV_MS = V10_QKV_6144_MS / 2


# bytes per element moved by each helper: f32 in + int8 out; colmax: f32 in; rescale: int32 in + f32 out
BYTES = {"rows": 5, "colmax": 4, "cols_t": 5, "rescale": 8}


def fit(points):
    """least squares t = a + b * elements."""
    n = len(points)
    sx = sum(p[0] for p in points)
    sy = sum(p[1] for p in points)
    sxx = sum(p[0] ** 2 for p in points)
    sxy = sum(p[0] * p[1] for p in points)
    b = (n * sxy - sx * sy) / (n * sxx - sx * sx)
    a = (sy - b * sx) / n
    return a, b


FITS = {name: fit(p) for name, p in
        [("rows", ROWS), ("colmax", COLMAX), ("cols_t", COLS_T), ("rescale", RESCALE)]}


COLS_T_AT_ROWS_SPEED = False


def helper_ns(name, elements_m):
    if name == "cols_t" and COLS_T_AT_ROWS_SPEED:
        name = "rows"
    a, b = FITS[name]
    return a + b * elements_m


def mm_ns(kind, t, k, n, fused=True):
    """scale the measured qkv product by the operation count, same role (fwd / dX / dW) -> same kernel geometry family."""
    base = (MM_RS_QKV if fused else MM_NT_QKV)[kind]
    return base * (t * k * n) / (3072 * 768 * 2304)


def linear(t, k, n, x_in_ln=False):
    """the 12 fused launches of one Linear (C-169 S2 list), in ns, per product. x_in_ln: S3c, the rounding of X is
    written by ln_fwd_q8 (qkv and fc read a LayerNorm output), counted as 15 % of a q8_rows (plan M7 / N10)."""
    x, w, dy = t * k / M, n * k / M, t * n / M
    rows_x = helper_ns("rows", x) * (0.15 if x_in_ln else 1.0)
    fwd = rows_x + helper_ns("rows", w) + mm_ns("fwd", t, k, n)
    dx = helper_ns("rows", dy) + helper_ns("colmax", w) + helper_ns("cols_t", w) + mm_ns("dx", t, k, n)
    dw = (helper_ns("colmax", dy) + helper_ns("cols_t", dy) + helper_ns("colmax", x) + helper_ns("cols_t", x)
          + mm_ns("dw", t, k, n))
    mm = mm_ns("fwd", t, k, n) + mm_ns("dx", t, k, n) + mm_ns("dw", t, k, n)
    return {"fwd": fwd, "dx": dx, "dw": dw, "total": fwd + dx + dw, "mm": mm, "helpers": fwd + dx + dw - mm}


SHAPES = {"qkv": (3072, 768, 2304), "out": (3072, 768, 768), "fc": (3072, 768, 3072), "proj": (3072, 3072, 768)}
MEASURED_TOTAL_MS = {"qkv": 0.992928, "fc": 16.560352, "proj": 21.185824}


def check_fc_fwd():
    t, k, n = SHAPES["fc"]
    pred = {"rows_x": helper_ns("rows", t * k / M), "rows_w": helper_ns("rows", n * k / M),
            "mm_rs": mm_ns("fwd", t, k, n), "mm_nt": mm_ns("fwd", t, k, n, fused=False),
            "rescale": helper_ns("rescale", t * n / M)}
    print("fc fwd (in window): measured vs fitted from qkv")
    for key, meas in FC_FWD_IN_WINDOW.items():
        print(f"  {key:8s} {meas / 1000:8.1f} us  fitted {pred[key] / 1000:8.1f} us  ({meas / pred[key] * 1000:5.0f} permille)")


def main():
    for name, (a, b) in FITS.items():
        print(f"fit {name:8s}: {a / 1000:6.1f} us + {b / 1000:6.2f} us per million elements"
              f" (~{BYTES[name] * 1e6 / b:4.0f} GB/s)")
    check_fc_fwd()
    print()
    print("one Linear, fused ending, at full speed (DEDUCED), vs f16 v10 at t 3072 (half of qkv-513, rest scaled by FLOPs):")
    step(verbose=True)
    global COLS_T_AT_ROWS_SPEED
    print()
    print("variant S3c (X rounding written by ln_fwd_q8 for qkv and fc):")
    step(x_in_ln=True)
    print()
    print("variant S3c + q8_cols_t at the speed of q8_rows (coalesced writes, S2b):")
    COLS_T_AT_ROWS_SPEED = True
    step(x_in_ln=True)
    COLS_T_AT_ROWS_SPEED = False


def step(verbose=False, x_in_ln=False):
    step8 = stepv10 = step_helpers = step_mm = 0.0
    for name, (t, k, n) in SHAPES.items():
        r = linear(t, k, n, x_in_ln=x_in_ln and name in ("qkv", "fc"))
        v10 = V10_QKV_MS * (t * k * n) / (3072 * 768 * 2304)
        meas = MEASURED_TOTAL_MS.get(name)
        meas_s = f"measured {meas:6.3f} ms" if meas else "not run        "
        if verbose:
            print(f"  {name:5s} 8-bit {r['total'] / 1e6:6.3f} ms (mm {r['mm'] / 1e6:5.3f} + helpers {r['helpers'] / 1e6:5.3f})"
                  f"  {meas_s}  v10 {v10:6.3f} ms  ratio {r['total'] / 1e6 / v10 * 1000:4.0f} permille")
        step8 += 12 * r["total"] / 1e6
        step_helpers += 12 * r["helpers"] / 1e6
        step_mm += 12 * r["mm"] / 1e6
        stepv10 += 12 * v10
    print(f"per step (12 layers x 4 Linear, lot 6): 8-bit {step8:6.2f} ms (mm {step_mm:5.2f}, helpers {step_helpers:5.2f})"
          f" vs v10 {stepv10:6.2f} ms -> net {step8 - stepv10:+6.2f} ms")
    gain = stepv10 - step_mm
    print(f"stop rule (plan section 7): helpers eat {step_helpers / gain * 1000:4.0f} permille of the gross gain"
          f" {gain:5.2f} ms (limit 800); net {step8 - stepv10:+5.2f} ms vs -3.3 ms threshold")


if __name__ == "__main__":
    main()
