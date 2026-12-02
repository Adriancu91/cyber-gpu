#!/usr/bin/env python3
"""os-551 (`--pas-q8`, 2 dec 2026): the board's 8-bit step against Kronos' Q3 oracle (S144) and S141.

CALCUL only: reads the OS cycle logs and the oracle JSON, prints the comparison table and the verdicts of the
predictions Q1-Q8 written before the board run (docs/C-169_PAS_8BITI_PLAN.md, section 26). Standard library only.

Usage:
  python3 q8_os551.py <hub>/rezultate/os-automat/2026-12-02 <hub>/integrare/kronos/ORACOL_Q8/S144_Q3_l2_f32/rezultat.json
"""
import json
import re
import sys
from pathlib import Path

# S141 (F32 step without 8 bits), from integrare/kronos/ORACOL_Q8/ORACOL_Q8.md (table, 6 decimals).
S141 = [1.067867, 0.595912, 1.426418, 0.846728, 1.336231, 2.682398, 2.421172, 1.150661, 1.808648, 1.136150]

STEP = re.compile(r"antrenare #513 pe placa \(arena in VRAM\): pasul (\d+): pierderea ([\d.]+), "
                  r"norma gradientului ([\d.]+); placa (\d+) us")
MEDIAN = re.compile(r"antrenare #513 pe placa \(arena in VRAM\): timpul pe pas \(median, 10 pasi\): placa (\d+) us")
LOT = re.compile(r"antrenare #513 pe placa \(arena in VRAM\) \(placa\): .*?lot (\d+) x 512")
QMD = re.compile(r"(\d+) lansari pe pas cu copiile lotului")
PROG = re.compile(r"antrenare #513 pe placa \(arena in VRAM\):\s+(\S+)\s+(\d+) us \(\s*[\d.]+ %, (\d+) lansari\)")


def read_run(path):
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    lot = LOT.search(text)
    steps = [(int(m[1]), float(m[2]), float(m[3])) for m in STEP.finditer(text)]
    median = MEDIAN.search(text)
    qmd = QMD.search(text)
    progs = {}
    for m in PROG.finditer(text):
        progs.setdefault(m[1], (int(m[2]), int(m[3])))
    return {
        "lot": int(lot[1]) if lot else None,
        "steps": steps,
        "median_us": int(median[1]) if median else None,
        "qmd": int(qmd[1]) if qmd else None,
        "progs": progs,
    }


def main():
    logs, oracle = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    q3 = [(p["pierdere"], p["norma_gradient"]) for p in oracle["pasi"]]
    q8_l2 = read_run(logs / "ciclu-auto-20261202-0558.txt")
    v10_l6 = read_run(logs / "ciclu-auto-20261202-0613.txt")
    q8_l6 = read_run(logs / "ciclu-auto-20261202-0628.txt")
    assert q8_l2["lot"] == 2 and v10_l6["lot"] == 6 and q8_l6["lot"] == 6, "unexpected rows"

    print("lot 2, --pas-q8 vs Q3 (S144) and S141 (board prints 4 decimals: +-5e-5 rounding)")
    print(" pas  placa    Q3        S141      |p-Q3|   rel      |p-S141|  closer  norma   Q3 norma  rel")
    rel_loss, closer_q3 = [], 0
    for (n, loss, norm), (ql, qn), s in zip(q8_l2["steps"], q3, S141):
        dq, ds = abs(loss - ql), abs(loss - s)
        rel_loss.append(dq / ql)
        closer_q3 += dq < ds
        print(f" {n:3d}  {loss:.4f}  {ql:.6f}  {s:.6f}  {dq:.4f}   {dq / ql:.1e}  {ds:.4f}    "
              f"{'Q3' if dq < ds else 'S141':5s}  {norm:.4f}  {qn:.6f}  {(norm - qn) / qn:+.2%}")
    l1, ql1 = q8_l2["steps"][0][1], q3[0][0]
    n1, qn1 = q8_l2["steps"][0][2], q3[0][1]
    ratio = abs(l1 - S141[0]) / abs(l1 - ql1)
    print()
    print(f"Q1 step 1 rel {rel_loss[0]:.2e} (<= 2e-4): {'CONFIRMAT' if rel_loss[0] <= 2e-4 else 'RATAT'}")
    worst = max(rel_loss[1:])
    within = sum(r <= 2e-3 for r in rel_loss[1:])
    print(f"Q2 steps 2-10 worst rel {worst:.2e}, {within}/9 within 2e-3: {'CONFIRMAT' if worst <= 2e-3 else 'RATAT'}")
    print(f"Q3 |p-S141| / |p-Q3| at step 1 = {ratio:.1f} (>= 10): {'CONFIRMAT' if ratio >= 10 else 'RATAT'}; "
          f"closer to Q3 on {closer_q3}/10 steps")
    print(f"Q4 norm step 1 {(n1 - qn1) / qn1:+.2%} (<= 1 %): {'CONFIRMAT' if abs(n1 - qn1) / qn1 <= 0.01 else 'RATAT'}")
    print(f"Q5 launches per step {q8_l2['qmd']} / {q8_l6['qmd']} (820 + 7 batch copies = 827)")
    t8, tv = q8_l6["median_us"] / 1000, v10_l6["median_us"] / 1000
    print(f"Q6 lot 6 step {t8:.2f} ms (96-103): {'CONFIRMAT' if 96 <= t8 <= 103 else 'RATAT'}")
    print(f"Q7 lot 6 vs --pas-v10 same boot {t8 - tv:+.2f} ms (-5...-12): "
          f"{'CONFIRMAT' if -12 <= t8 - tv <= -5 else 'RATAT'}")

    # Where the -21 ms came from: the 48 Linear (all three products + their helpers) on both rows.
    def total(progs, names):
        return sum(progs.get(k, (0, 0))[0] for k in names)

    q8_lin = ["mm_s8_v9n_nt_rs", "mm_s8_v9n_nt_rs_res", "mm_s8_v9n_nt_rs_geluf", "mm_s8_v9n_nt_rs_gelu",
              "q8_cols_t", "q8_rows", "q8_colmax", "ln_fwd_q8"]
    v10_lin = ["mm_tc_v9n_tn", "mm_tc_v9n_nn", "mm_tc_v8n_res", "mm_tc_v8n_geluf", "mm_tc_v8n_gelu",
               "mm_tc_v10n_nt", "ln_fwd", "f16_copy"]
    a, b = total(q8_l6["progs"], q8_lin), total(v10_l6["progs"], v10_lin)
    v7 = v10_l6["progs"].get("mm_tc_v7", (0, 0))[0] - q8_l6["progs"].get("mm_tc_v7", (0, 0))[0]
    print(f"   Linear on 8 bits {a / 1000:.1f} ms; on v10 {b / 1000:.1f} ms + {v7 / 1000:.1f} ms of mm_tc_v7 "
          f"leaving the step -> {(a - b - v7) / 1000:+.1f} ms")
    cols_t = q8_l6["progs"].get("q8_cols_t", (0, 0))
    helpers = total(q8_l6["progs"], ["q8_cols_t", "q8_rows", "q8_colmax"])
    print(f"Q8 q8:copie-greutati group: see log (4-7 ms); q8_cols_t {cols_t[0] / 1000:.1f} ms on {cols_t[1]} launches, "
          f"helpers together {helpers / 1000:.1f} ms = {helpers / q8_l6['median_us']:.0%} of the step")
    l6 = [(a8[1], b10[1]) for a8, b10 in zip(q8_l6["steps"], v10_l6["steps"])]
    print("lot 6 loss, q8 - v10 per step: " + ", ".join(f"{x - y:+.4f}" for x, y in l6))


if __name__ == "__main__":
    main()
