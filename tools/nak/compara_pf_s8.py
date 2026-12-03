#!/usr/bin/env python3
"""C-169 S7 (session 349, docs/C-169_PAS_8BITI_PLAN.md §48, prediction G3): compare a `-DPF` NAK listing of a step
program (`mm_s8_v9n_nt_rs{,_res,_geluf,_gelu}_pf`) with the listing of the same program without `-DPF`.

Checks, exit 1 on any failure:
  1. the floating-point work is the same multiset: every f* / mufu / i2f operation with its modifiers and constants,
     counted (the scheduler may interleave independent element chains differently; the per-element arithmetic comes from
     the same source lines);
  2. the same number of C stores (st.global);
  3. the ending's reads are issued ahead: in the plain listing some piece reads global memory AFTER its shared-memory
     round trip (st.shared, st.shared, ld.shared), in the -DPF listing no piece does (reads come before the round trip).

    python3 tools/nak/compara_pf_s8.py tools/nak/out2/mm_s8_v9n_nt_rs_gelu.sm86.txt tools/nak/out2/mm_s8_v9n_nt_rs_gelu_pf.sm86.txt
"""
import collections
import re
import sys

FP = re.compile(r"=\s*((f[a-z0-9]*|mufu|i2f)\S*)(.*)")
REG = re.compile(r"^[\[\-|!]*(r|p|ur|up)\d+")


def body(path):
    return [l.split("//")[0] for l in open(path).read().split("NAK IR after calc_instr_deps")[-1].splitlines()]


def fp_ops(lines):
    c = collections.Counter()
    for l in lines:
        m = FP.search(l)
        if m:
            args = [a for a in m.group(3).split() if not REG.match(a) and a not in ("rZ", "pT", "-rZ")]
            c[m.group(1) + " " + " ".join(args)] += 1
    return c


def events(lines):
    out = []
    for l in lines:
        m = re.search(r"(ld\.global|ld\.shared|st\.global|st\.shared)", l)
        if m:
            out.append({"ld.global": "G", "ld.shared": "s", "st.global": "W", "st.shared": "S"}[m.group(1)])
    return "".join(out)


def ending(ev):
    # after the K loop: the program's last 'SSSSSS' prologue/stage stores are inside the loop; the ending pieces are
    # 'SSs' round trips. Count pieces whose global reads come after their round trip, before the store W.
    return len(re.findall(r"SSsG+W", ev)), len(re.findall(r"SSs", ev))


def main(a, b):
    la, lb = body(a), body(b)
    ok = True
    fa, fb = fp_ops(la), fp_ops(lb)
    if fa != fb:
        print("DIFERENTA: operatiile in virgula mobila:", (fa - fb).most_common(3), (fb - fa).most_common(3))
        ok = False
    ea, eb = events(la), events(lb)
    if ea.count("W") != eb.count("W"):
        print("DIFERENTA: scrieri", ea.count("W"), eb.count("W"))
        ok = False
    late_a, n_a = ending(ea)
    late_b, n_b = ending(eb)
    if late_b != 0:
        print(f"DIFERENTA: cu PF {late_b} bucati citesc dupa drumul prin memoria comuna")
        ok = False
    print(f"{b}: {sum(fb.values())} operatii in virgula mobila, aceeasi multime; {eb.count('W')} scrieri; "
          f"bucati care citesc dupa drumul prin memoria comuna: fara PF {late_a} / {n_a}, cu PF {late_b} / {n_b}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
