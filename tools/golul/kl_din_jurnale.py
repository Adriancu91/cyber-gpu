#!/usr/bin/env python3
"""T387a (C-173 3a): the `kl` rows (cost of one empty launch, C-69) from the OS journals in the hub.

Usage: kl_din_jurnale.py <hub>/rezultate/os-automat
Prints how many journals carry the rows and the spread of min / median / max (ns). CALCUL on board journals.
"""
import pathlib
import re
import statistics
import sys

ROW = re.compile(r"valoare kl (minim|median|maxim) \(ns\) = 0x([0-9a-f]+)")


def main(root: str) -> None:
    runs = []
    for f in sorted(pathlib.Path(root).rglob("gpu-jurnal-*.txt")):
        cur = {}
        for line in f.read_text(errors="replace").splitlines():
            m = ROW.search(line)
            if m:
                cur[m.group(1)] = int(m.group(2), 16)
                if len(cur) == 3:
                    runs.append(cur)
                    cur = {}
    if not runs:
        sys.exit("no kl rows found")
    # One run had the board still warming its clocks (0x16c0...); keep it visible, judge on the median.
    for k in ("minim", "median", "maxim"):
        v = [r[k] for r in runs]
        print(f"{k:6}: n={len(v)} min={min(v)} median={statistics.median(v)} max={max(v)} ns")
    med = [r["median"] for r in runs]
    print(f"medians <= 1500 ns: {sum(x <= 1500 for x in med)} / {len(med)}")


if __name__ == "__main__":
    main(sys.argv[1])
