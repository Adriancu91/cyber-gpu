#!/usr/bin/env python3
"""C-169 §63 (session 359, docs/C-169_PAS_8BITI_PLAN.md §64, prediction M2): compare the NAK listing of the measuring
program `mm_s8_v9n_nt_rs_ns` (-DNOSTORE) with `mm_s8_v9n_nt_rs`'s.

Checks, exit 1 on any failure:
  1. the same number of registers;
  2. the K loop (the block with the imma) identical instruction for instruction (only its successor label may differ);
  3. the floating-point work the same multiset (opcode with modifiers);
  4. the stores: 16 x st.global b128 in _rs, 64 x st.global b32 behind 64 isetp.eq + bra in _ns, no b128.
Prints the ending's instruction count on the path that writes nothing.

    python3 tools/nak/compara_ns_s8.py tools/nak/out2/mm_s8_v9n_nt_rs.sm86.txt tools/nak/out2/mm_s8_v9n_nt_rs_ns.sm86.txt
"""
import collections
import re
import sys

HEX = re.compile(r"^[0-9a-f]{8}( |$)")


def blocks(path):
    text = open(path).read()
    gprs = int(re.search(r"Num GPRs: (\d+)", text).group(1))
    out = []
    for b in re.split(r"\n(?=block)", text.split("NAK IR after calc_instr_deps")[-1])[1:]:
        lines = [l.split("//")[0].strip() for l in b.splitlines()[1:]]
        lines = [l for l in lines if l and not l.startswith("}") and not HEX.match(l)]
        out.append((b.splitlines()[0], lines))
    return gprs, out


def op(line):
    return re.match(r"(?:[^=]*=\s*)?(@\S+\s+)?(\S+)", line).group(2)


def ops(bl):
    return collections.Counter(op(l) for _, ls in bl for l in ls)


def main(a, b):
    ga, ba = blocks(a)
    gb, bb = blocks(b)
    ok = True
    if ga != gb:
        print("DIFERENTA: registre", ga, gb)
        ok = False
    la = [ls for _, ls in ba if any("imma" in l for l in ls)]
    lb = [ls for _, ls in bb if any("imma" in l for l in ls)]
    if len(la) != 1 or len(lb) != 1 or la[0] != lb[0]:
        print("DIFERENTA: bucla K")
        ok = False
    fa = {k: v for k, v in ops(ba).items() if re.match(r"(f[a-z0-9]|mufu|i2f)", k)}
    fb = {k: v for k, v in ops(bb).items() if re.match(r"(f[a-z0-9]|mufu|i2f)", k)}
    if fa != fb:
        print("DIFERENTA: operatiile in virgula mobila")
        ok = False
    ca, cb = ops(ba), ops(bb)
    st128 = "st.global.a64.strong.gpu.b128"
    st32 = "st.global.a64.strong.gpu.b32"
    if (ca[st128], ca[st32], cb[st128], cb[st32], cb["isetp.eq.i32"] - ca["isetp.eq.i32"]) != (16, 0, 0, 64, 64):
        print("DIFERENTA: scrierile", ca[st128], ca[st32], cb[st128], cb[st32])
        ok = False
    loop_a = next(i for i, (_, ls) in enumerate(ba) if any("imma" in l for l in ls))
    loop_b = next(i for i, (_, ls) in enumerate(bb) if any("imma" in l for l in ls))
    end_a = sum(len(ls) for _, ls in ba[3:loop_a])
    end_b = sum(len(ls) for h, ls in bb[3:loop_b] if h.startswith("block.u"))
    print(f"registre {ga} / {gb}; bucla K {len(la[0])} instructiuni, aceeasi; {sum(fa.values())} operatii in virgula "
          f"mobila, aceeasi multime; scrieri 16 x b128 -> 64 x b32 conditionate; capatul fara scrieri: {end_a} -> "
          f"{end_b} instructiuni pe fir")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
