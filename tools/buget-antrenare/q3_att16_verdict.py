#!/usr/bin/env python3
"""C-172 (2 dec 2026): the formal Q3 verdict for `--pas-q8`, read with the band written BEFORE Kronos' S152 answer.

The band (docs/C-169_PAS_8BITI_PLAN.md section 35, written in session 336, before S152 ran):
  * if Q3 with the attention output rounded to f16 (S152, `S144_Q3_l2_f32_att16`) moves step 1 by >= 3e-4 relative,
    the board's deviation is inside the 8-bit noise band and the verdict is given with
      step 1:      |board - Q3| <= 3  x B
      steps 2-10:  |board - Q3| <= 10 x B,     B = |Q3f16 - Q3| at step 1 (absolute loss);
  * if it moves step 1 by < 1e-4, look for a real error on a Linear (`--q8-s2` on the step-1 tensors);
  * in between: inconclusive.

CALCUL only (standard library). Reads the lot-2 `--pas-q8` board logs (os-551: 05:58, repeated 08:08) and both oracle
JSONs. The board prints 4 decimals (+-5e-5); the verdict margins below are far larger than that rounding.

Usage:
  python3 q3_att16_verdict.py <hub>/rezultate/os-automat/2026-12-02 <Q3 rezultat.json> <Q3f16 rezultat.json>
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from q8_os551 import S141, read_run  # noqa: E402

LOT2_RUNS = ["ciclu-auto-20261202-0558.txt", "ciclu-auto-20261202-0808.txt"]


def losses(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [p["pierdere"] for p in data["pasi"]], [p["norma_gradient"] for p in data["pasi"]]


def main():
    logs = Path(sys.argv[1])
    q3, q3n = losses(sys.argv[2])
    qf, qfn = losses(sys.argv[3])

    runs = [read_run(logs / name) for name in LOT2_RUNS]
    for r in runs:
        assert r["lot"] == 2 and len(r["steps"]) == 10, "unexpected row"
    same = all(a[1:] == b[1:] for a, b in zip(runs[0]["steps"], runs[1]["steps"]))
    print(f"lot 2 --pas-q8 board runs: {', '.join(LOT2_RUNS)} -> identical losses and norms: {same}")
    board = [s[1] for s in runs[0]["steps"]]
    bnorm = [s[2] for s in runs[0]["steps"]]

    move1 = abs(qf[0] - q3[0]) / q3[0]
    band = abs(qf[0] - q3[0])
    print(f"S152 step-1 move |Q3f16 - Q3| / Q3 = {move1:.3e}  (>= 3e-4 -> noise band; < 1e-4 -> search)")
    if move1 >= 3e-4:
        regime = "BANDA"
    elif move1 < 1e-4:
        regime = "CAUTARE"
    else:
        regime = "NECONCLUDENT"
    print(f"regime: {regime};  B = {band:.6f}  ->  3B = {3 * band:.6f},  10B = {10 * band:.6f}")
    print()
    print(" pas  placa    Q3        Q3f16     S141      |p-Q3|   limit    ok   |p-Q3f16|  closest   |Q3f16-Q3|")
    ok_all, closer_f16 = True, 0
    for i, (p, a, f, s) in enumerate(zip(board, q3, qf, S141)):
        d = abs(p - a)
        lim = (3 if i == 0 else 10) * band
        ok = d <= lim
        ok_all &= ok
        df = abs(p - f)
        closest = min((d, "Q3"), (df, "Q3f16"), (abs(p - s), "S141"))[1]
        closer_f16 += df < d
        print(f" {i + 1:3d}  {p:.4f}  {a:.6f}  {f:.6f}  {s:.6f}  {d:.4f}   {lim:.4f}   {'da' if ok else 'NU'}   "
              f"{df:.4f}     {closest:7s}   {abs(f - a):.4f}")
    worst = max(abs(p - a) / ((3 if i == 0 else 10) * band) for i, (p, a) in enumerate(zip(board, q3)))
    print()
    print(f"worst use of the band: {worst:.2f} of the limit; board closer to Q3f16 than to Q3 on {closer_f16}/10 steps")
    # Informative only (not part of the rule): the noise between the two CPU oracles, step by step, vs the board.
    span = max(abs(f - a) for f, a in zip(qf, q3))
    dev = max(abs(p - a) for p, a in zip(board, q3))
    print(f"largest |Q3f16 - Q3| over 10 steps {span:.4f}; largest |board - Q3| {dev:.4f} (ratio {dev / span:.2f})")
    print(f"norm step 1: board {bnorm[0]:.4f}, Q3 {q3n[0]:.6f} ({(bnorm[0] - q3n[0]) / q3n[0]:+.2%}), "
          f"Q3f16 {qfn[0]:.6f} ({(bnorm[0] - qfn[0]) / qfn[0]:+.2%})")
    verdict = "ACELEASI NUMERE (in banda pe 8 biti)" if regime == "BANDA" and ok_all else "NU"
    print(f"VERDICT Q3 (--pas-q8, lot 2, 10 steps): {verdict}")


if __name__ == "__main__":
    main()
