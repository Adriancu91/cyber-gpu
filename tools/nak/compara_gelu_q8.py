#!/usr/bin/env python3
"""C-216 (E) b, R-4 step (1), session 538 (docs/C-216_R4_REFAC.md, predictions R4-1 / R4-1b pushed before this tool
ran, `2d6f9f3`): is every `act` value a `geluf` program stores the board's `gelu_tr` mode 0 of the `u` it stores to C,
operation for operation? For the 8-bit programs (`mm_s8_v9n_nt_rs_geluf*`, Mesa 26.3.1), whose epilogues are
interleaved and store 4 values at a time (`st.global ... b128 [rO..+urB..] rV..`), which `compara_gelu_fwd.py` (one
epilogue at a time, one value per store, `act` at 0x730) cannot read.

    python3 tools/nak/compara_gelu_q8.py tools/nak/out/gelu_tr.sm86.txt tools/nak/out2/mm_s8_v9n_nt_rs_geluf_pm.sm86.txt \
        [--c 0x710] [--act 0x740]

Method (CALCUL on the listings, no run): every instruction of the listing, in order, gives its destination an
expression tree. Floating-point operations (and `mov`, `sel`) are built with `compara_gelu_fwd.py`'s exact rules only
(fadd.ftz(-0, X) = X; the sign of fmul.ftz operands moved out; -(-x) = x; |-x| = |x|; `.f32` dropped); every other
instruction makes an opaque leaf (its line). A uniform register loaded by `ldc c[0x0][+S]` remembers S, so each store
is known by its slot: C (`--c`) or act (`--act`). A store at C records, per (offset register version, word), the tree
of u. Each store at act must have, for each of its words, the tree of `gelu_tr` mode 0 (from the reference listing)
with u replaced by the u stored to C at the same offset and word. Exit 0 only if every act word matches and at least
one act store was found. `--plant` changes one constant of the new listing in memory first (the check must fail).
"""
import re
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from compara_gelu_fwd import FLOAT_OP, apply, clean, operand, reference_tree  # noqa: E402


def regs(tok):
    """`r92..96` → [r92, r93, r94, r95]; `r7` → [r7]."""
    m = re.fullmatch(r"(u?r)(\d+)\.\.(\d+)", tok)
    if m:
        return [f"{m.group(1)}{k}" for k in range(int(m.group(2)), int(m.group(3)))]
    return [tok]


def subst(t, u):
    if t == ("in", "U"):
        return u
    if t[0] == "op":
        return ("op", t[1], tuple(subst(x, u) for x in t[2]))
    if t[0] in ("neg", "abs"):
        return (t[0], subst(t[1], u))
    return t


def run(ref_path, new_lines, c_slot, act_slot):
    ref = reference_tree(ref_path)
    env, ubase, version = {}, {}, {}
    c_val = {}
    acts = ok = 0
    bad = []
    for n, raw in enumerate(new_lines):
        l = re.sub(r"\s+", " ", raw).strip()
        if l.startswith("@"):
            l = l.split(" ", 1)[1] if " " in l else ""
        if "st.global" in l:
            m = re.search(r"\[(r\d+)\.\.\d+\+(ur\d+)\.\.\d+\] (\S+)", l)
            if not m:
                continue
            off, ub, data = m.groups()
            slot = ubase.get(ub)
            words = regs(data)
            key = (off, version.get(off, 0))
            if slot == c_slot:
                for w, r in enumerate(words):
                    c_val[(key, w)] = env.get(r, ("in", r))
            elif slot == act_slot:
                acts += 1
                for w, r in enumerate(words):
                    u = c_val.get((key, w))
                    got = env.get(r, ("in", r))
                    if u is not None and got == subst(ref, u):
                        ok += 1
                    else:
                        bad.append((n + 1, w, u is not None))
            continue
        if " = " not in l:
            continue
        dst, _, rhs = l.partition(" = ")
        parts = [p for p in rhs.split() if p not in ("pT", "!pT")]
        if not parts:
            continue
        op = re.sub(r"\.and$", "", parts[0])
        ds = [r for d in dst.split() for r in regs(d)]
        for d in ds:
            version[d] = version.get(d, 0) + 1
        if op == "ldc.b32" and len(ds) == 1 and ds[0].startswith("ur"):
            s = re.search(r"c\[0x0\]\[\+?(0x[0-9a-f]+)\]", rhs)
            ubase[ds[0]] = s.group(1) if s else None
            env[ds[0]] = ("leaf", n)
            continue
        for d in ds:
            if d.startswith("ur"):
                ubase[d] = None
        if FLOAT_OP.search(l) and len(ds) >= 1 and not op.startswith(("hmma", "imma")):
            e = apply(op, [operand(t, env) for t in parts[1:]])
            for d in ds:
                env[d] = e
        else:
            for d in ds:
                env[d] = ("leaf", n)
    return acts, ok, bad


def main():
    args = sys.argv[1:]
    c_slot, act_slot, plant = "0x710", "0x740", False
    pos = []
    k = 0
    while k < len(args):
        if args[k] == "--c":
            c_slot, k = args[k + 1], k + 2
        elif args[k] == "--act":
            act_slot, k = args[k + 1], k + 2
        elif args[k] == "--plant":
            plant, k = True, k + 1
        else:
            pos.append(args[k])
            k += 1
    lines = clean(pos[1])
    if plant:
        i = next(i for i, l in enumerate(lines) if "0x3e827906" in l)
        lines[i] = lines[i].replace("0x3e827906", "0x3e827907")
    acts, ok, bad = run(pos[0], lines, c_slot, act_slot)
    print(f"{pos[1]}: scrieri act {acts}, cuvinte = gelu_tr mod 0 pe u-ul scris in C: {ok}, diferite {len(bad)}"
          + (f" (primele: {bad[:4]})" if bad else "") + (" [PLANTAT]" if plant else ""))
    sys.exit(0 if acts and not bad else 1)


if __name__ == "__main__":
    main()
