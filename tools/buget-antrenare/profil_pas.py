#!/usr/bin/env python3
"""C-157 p.2: compare the per-program profiles of #513 training steps measured by the OS (MEASURED in, CALCULATED out).

Usage: python3 -I tools/buget-antrenare/profil_pas.py BASE.txt OTHER.txt [MORE.txt ...]

Each argument is an OS cycle log (`Cyber-hub/rezultate/os-automat/<day>/ciclu-auto-*.txt`) that ran one #513 step row.
For every file the script reads the median board time per step, the batch, the dashboard clock (read BETWEEN steps, so
it is not the clock under load), and the "pe programe" block (median us per program over 10 steps, launch count).

It prints:
  * the per-program table (us / launches) for all files;
  * for every file after the first: the difference to BASE per program, and two ratios against BASE:
      - compute ratio: sum of the tensor-core / attention programs (mm_tc_*, attn_*) present in both with the same launch count;
      - memory ratio: sum of the programs that only stream memory (opt_step, gnorm, xent, colsum, colsum_part).
    A compute ratio well above the memory ratio, on a row where the programs did not change, means the SM clock under
    load was lower on that row (DEDUCED: memory-bound programs do not scale with the SM clock). It is a hint, not a
    clock reading.

Nothing here talks to a GPU; it only reads text written by the OS.
"""

import re
import sys

COMPUTE_PREFIXES = ("mm_tc_", "attn_")
MEMORY_PROGRAMS = ("opt_step", "gnorm", "xent", "colsum", "colsum_part")

STEP_RE = re.compile(r"#513.*timpul pe pas \(median, 10 pasi\): placa (\d+) us.*\(lot (\d+) x")
CLOCK_RE = re.compile(r"kt tablou pasi-513 ceasul nucleului median MHz (\d+)")
PROG_RE = re.compile(r".*\):\s+(\S+)\s+(\d+) us \(\s*[\d.]+ %, (\d+) lansari\)")


def parse(path):
    """Return {'step', 'batch', 'mhz', 'progs': {name: (us, launches)}} from one OS cycle log."""
    out = {"step": None, "batch": None, "mhz": None, "progs": {}}
    in_block = False
    with open(path, errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            m = STEP_RE.search(line)
            if m:
                out["step"], out["batch"] = int(m.group(1)), int(m.group(2))
            m = CLOCK_RE.search(line)
            if m:
                out["mhz"] = int(m.group(1))
            if "#513" in line and line.rstrip().endswith("pe programe:"):
                in_block = True
                continue
            if in_block:
                m = PROG_RE.match(line)
                if m:
                    out["progs"][m.group(1)] = (int(m.group(2)), int(m.group(3)))
                else:
                    in_block = False
    if out["step"] is None or not out["progs"]:
        raise SystemExit(f"{path}: no #513 step row with a per-program profile")
    return out


def group_ratio(base, other, names):
    """Ratio other/base over the programs in `names` present in both with the same launch count."""
    b = o = 0
    for n in names:
        if n in base["progs"] and n in other["progs"] and base["progs"][n][1] == other["progs"][n][1]:
            b += base["progs"][n][0]
            o += other["progs"][n][0]
    return (o / b) if b else None


def main(paths):
    if len(paths) < 2:
        raise SystemExit(__doc__)
    runs = [(p.rsplit("-", 1)[-1].split(".")[0], parse(p)) for p in paths]
    for label, r in runs:
        print(f"{label}: lot {r['batch']}, step {r['step']} us, dashboard clock {r['mhz']} MHz, {len(r['progs'])} programs")
    base = runs[0][1]
    names = sorted({n for _, r in runs for n in r["progs"]}, key=lambda n: -base["progs"].get(n, (0, 0))[0])
    print(f"\n{'program':26}" + "".join(f"{label:>14}" for label, _ in runs))
    for n in names:
        cells = "".join(f"{('%d/%d' % r['progs'][n]) if n in r['progs'] else '-':>14}" for _, r in runs)
        print(f"{n:26}{cells}")
    for label, r in runs[1:]:
        compute = [n for n in names if n.startswith(COMPUTE_PREFIXES)]
        rc = group_ratio(base, r, compute)
        rm = group_ratio(base, r, MEMORY_PROGRAMS)
        print(f"\n{label} vs {runs[0][0]}: step {r['step'] - base['step']:+d} us; "
              f"compute ratio {rc:.3f}, memory ratio {rm:.3f}" if rc and rm else f"\n{label}: no common programs")
        for n in names:
            bu = base["progs"].get(n, (0, 0))[0]
            ou = r["progs"].get(n, (0, 0))[0]
            if abs(ou - bu) >= 50:
                print(f"  {n:26}{ou - bu:+8d} us")


if __name__ == "__main__":
    main(sys.argv[1:])
