#!/usr/bin/env python3
"""C-169 leg I (session 312): mark every GLSL.std.450 Fma in a disassembled SPIR-V module NoContraction.

glslang (glslang-tools, Ubuntu 24.04) does not decorate the result of fma() even when it feeds a `precise` variable,
and Mesa 26.3.1 then treats the ffma as inexact and may split it into fmul + fadd (two roundings): seen on the listing
of q8_rows.comp, where the remainder fma(-b, q, a) of the division became fmul + fadd. With the decoration, NAK keeps
FFMA. Usage: spv_fma_exact.py in.dis out.dis   (spirv-dis --raw-id in, spirv-as --preserve-numeric-ids out)."""
import sys

lines = open(sys.argv[1]).read().split("\n")
ids = [l.split()[0] for l in lines if " Fma " in l and "OpExtInst" in l]
# decorations go after the last existing OpDecorate (annotation section)
last = max(i for i, l in enumerate(lines) if l.strip().startswith("OpDecorate") or l.strip().startswith("OpMemberDecorate"))
new = [f"               OpDecorate {i} NoContraction" for i in ids]
open(sys.argv[2], "w").write("\n".join(lines[: last + 1] + new + lines[last + 1 :]))
print(f"spv_fma_exact: {len(ids)} Fma marcate NoContraction", file=sys.stderr)
