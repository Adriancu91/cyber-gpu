#!/usr/bin/env python3
"""C-216 (E) b, R-4 step (3b), session 543 (docs/C-216_R4_REFAC.md §8, predictions LN-1...LN-4 pushed before this tool
ran, `883ad67`): does the LayerNorm the recompute uses (`ln_fwd`, first NAK tool, Mesa 25.0.7) write the same bits as the
LayerNorm of the 8-bit night chain's forward pass (`ln_fwd_q8`, second NAK tool, Mesa 26.3.1, FMA_EXACT=1)?
Asked by the engine review (e25-revizie-motor, session 61, P662-76e9279.md §4): "the same tool as R4-1, for LN".

    python3 tools/nak/compara_ln_fwd.py tools/nak/out/ln_fwd.sm86.txt tools/nak/out2/ln_fwd_q8.sm86.txt \
        [--c 768] [--rows 0,5] [--threads-a 256] [--threads-b 256] [--sass-a F --sass-b F] [--plant a|b|c]

Method (CALCUL on the listings, nothing runs on a board): both NAK IR listings ("after calc_instr_deps") are executed for
one whole block of threads per row, as the board would run them. Integer instructions (addresses, loop counters,
branches, s2r, ldc, lea, prmt, shf, iadd3, imad, isetp, lop3, plop3) are computed exactly on 32-bit values. Every
floating-point instruction builds an expression TREE instead of a number; the leaves are the words loaded from x, γ, β
(by buffer and index) and the constants (1/c, ε, 0). shfl.bfly takes the partner lane's tree, shared memory holds trees,
bar.sync waits for every thread. Trees are hash-consed in ONE table shared by both programs, so equal trees get the same
id. Rewrites are EXACT identities only:
  - fadd(a, b) = fadd(b, a), fmul(a, b) = fmul(b, a), the product of ffma(a, b, c) commutes (IEEE operations commute);
  - fmul(-a, b) = -fmul(a, b) and the sign of ffma's product taken out (round-to-nearest is sign-symmetric);
  - -(-x) = x; (-0) + X = X only when X is already the result of an .ftz operation (or its negation);
  - `.f32` / `.ftz` spelled or not: every float operation of both listings is .ftz (checked: any non-ftz fadd/fmul/ffma
    is kept under its own name, so it cannot match an .ftz one).
Anything else (another operation, constant, order of additions, rounding step) stays a difference. A thread that would
branch on a floating-point predicate or address memory with a tree (only the int8 tail of ln_fwd_q8, after y / mean /
rstd are written) stops there; that is reported and does not hide anything, because every word of y, mean and rstd
of every row must have been stored by both programs, and with the same tree.
`--sass-a/b`: the "Encoded shader" words of each listing must have the SHA-256 of that .sass file (the listing is the
program the board runs). `--plant` changes the second listing in memory first (the check must then fail):
  a = two additions of the first 8-warp sum swapped, b = ε read from 1/c's slot, c = the first y ffma split into
  fmul + fadd. Exit 0 only if everything matches and nothing is planted.
"""
import hashlib
import re
import struct
import sys

M32 = 0xFFFFFFFF

# ---------------------------------------------------------------- trees (one table for both programs)
NODES = {}
KIND = []


def node(*t):
    i = NODES.get(t)
    if i is None:
        i = len(KIND)
        NODES[t] = i
        KIND.append(t)
    return Sym(i)


class Sym:
    __slots__ = ("i",)

    def __init__(self, i):
        self.i = i

    def __eq__(self, o):
        return isinstance(o, Sym) and o.i == self.i

    def __hash__(self):
        return hash(("S", self.i))

    def __repr__(self):
        return f"#{self.i}"


def show(s, depth=3):
    if not isinstance(s, Sym):
        return hex(s)
    t = KIND[s.i]
    if depth == 0:
        return f"{t[0]}…"
    args = ", ".join(show(a, depth - 1) if isinstance(a, Sym) else str(a) for a in t[1:])
    return f"{t[0]}({args})"


CZERO = None
CNEGZERO = None


def const(v):
    return node("c", v & M32)


def neg(a):
    t = KIND[a.i]
    if t[0] == "neg":
        return t[1]
    return node("neg", a)


def is_ftz_result(a):
    t = KIND[a.i]
    if t[0] == "neg":
        t = KIND[t[1].i]
    return t[0] in ("fadd.ftz", "fmul.ftz", "ffma.ftz")


def strip_neg(a):
    t = KIND[a.i]
    if t[0] == "neg":
        return t[1], True
    return a, False


def fop(op, args):
    """A floating-point operation on trees, with the exact identities of the module docstring only."""
    op = re.sub(r"\.f32$", "", op)
    if op == "fadd.ftz":
        a, b = args
        for x, y in ((a, b), (b, a)):
            if x == CNEGZERO and is_ftz_result(y):
                return y
        a, b = sorted((a, b), key=lambda s: s.i)
        return node(op, a, b)
    if op == "fmul.ftz":
        (a, sa), (b, sb) = strip_neg(args[0]), strip_neg(args[1])
        a, b = sorted((a, b), key=lambda s: s.i)
        e = node(op, a, b)
        return neg(e) if sa != sb else e
    if op == "ffma.ftz":
        (a, sa), (b, sb) = strip_neg(args[0]), strip_neg(args[1])
        a, b = sorted((a, b), key=lambda s: s.i)
        return node(op, sa != sb, a, b, args[2])
    return node(op, *args)


# ---------------------------------------------------------------- listing
def clean_lines(path):
    text = open(path, encoding="utf-8").read()
    body = text.split("\nStage:")[0]
    return [l.split("//")[0].rstrip() for l in body.splitlines()]


def encoded_sha(path):
    text = open(path, encoding="utf-8").read()
    words = [int(w, 16) for w in re.findall(r"\b[0-9a-f]{8}\b", text.split("Encoded shader:")[1])]
    return hashlib.sha256(struct.pack(f"<{len(words)}I", *words)).hexdigest()


def parse(lines):
    blocks, labels = [], {}
    cur = None
    for raw in lines:
        l = re.sub(r"\s+", " ", raw).strip()
        m = re.match(r"block(?:\.u)? (\d+) (L\d+) \[.*\] -> \{$", l)
        if m:
            cur = []
            labels[m.group(2)] = len(blocks)
            blocks.append(cur)
            continue
        if l.startswith("}") or cur is None or not l:
            continue
        op = l.split(" = ", 1)[1].split()[0] if " = " in l else l.lstrip("@!pTu0123456789 ").split()[0]
        if re.match(r"(nop|bsync|membar)", op) or re.search(r"= (bclear|bssy)\b", l):
            continue
        cur.append(l)
    return blocks, labels


# ---------------------------------------------------------------- one thread
class Stop(Exception):
    pass


class Thread:
    def __init__(self, tid, ctaid):
        self.tid, self.ctaid = tid, ctaid
        self.r = {}
        self.p = {"pT": True, "pF": False}
        self.blk, self.idx = 0, 0
        self.state = "run"  # run / shfl / bar / exit / stop
        self.why = None


class Prog:
    def __init__(self, name, lines, threads, layout, c, inv_c, eps, nbufs):
        self.name = name
        self.blocks, self.labels = parse(lines)
        self.threads = threads
        self.cb = {}
        base = layout
        for i in range(nbufs):
            va = (i + 1) << 36
            self.cb[base + 8 * i] = va & M32
            self.cb[base + 8 * i + 4] = va >> 32
        self.cb[base + 8 * nbufs] = c
        self.cb[base + 8 * nbufs + 4] = inv_c
        self.cb[base + 8 * nbufs + 8] = eps
        self.cb[0] = 0
        self.stores = {}
        self.overwrites = 0  # a word written again with ANOTHER value
        self.rewrites = 0  # a word written again (ln_fwd_q8_w clamps its index: the same value twice)
        self.stopped = []

    # values -------------------------------------------------------------
    def val(self, th, tok):
        neg_ = tok.startswith("-")
        t = tok[1:] if neg_ else tok
        ab = t.startswith("|") and t.endswith("|")
        if ab:
            t = t[1:-1]
        if t in ("rZ", "urZ"):
            v = 0
        elif re.fullmatch(r"0x[0-9a-f]+", t):
            v = int(t, 16)
        elif re.fullmatch(r"-?\d+", t):
            v = int(t)
        elif t.startswith("c[0x0]["):
            off = int(re.search(r"\[\+?(0x[0-9a-f]+)\]$", t).group(1), 16)
            v = self.cb.get(off, 0)
        elif re.fullmatch(r"u?r\d+", t):
            v = th.r.get(t, 0)
        else:
            raise ValueError(f"{self.name}: operand {tok!r}")
        return v, neg_, ab

    def fval(self, th, tok):
        v, n, ab = self.val(th, tok)
        s = v if isinstance(v, Sym) else const(v)
        if ab:
            s = node("abs", strip_neg(s)[0])
        return neg(s) if n else s

    def ival(self, th, tok):
        v, n, ab = self.val(th, tok)
        if isinstance(v, Sym) or ab:
            return None
        return (-v) & M32 if n else v

    def pred(self, th, tok):
        n = tok.startswith("!")
        t = tok[1:] if n else tok
        v = th.p.get(t, False)
        if isinstance(v, Sym):
            return v
        return (not v) if n else v

    def addr(self, th, inside):
        terms = inside.split("+")
        total = 0
        for k, t in enumerate(terms):
            m = re.fullmatch(r"(u?r)(\d+)\.\.(\d+)", t)
            if m:
                lo = th.r.get(f"{m.group(1)}{m.group(2)}", 0)
                hi = th.r.get(f"{m.group(1)}{int(m.group(2)) + 1}", 0)
                if isinstance(lo, Sym) or isinstance(hi, Sym):
                    raise Stop("adresa simbolica")
                total += (hi << 32) | lo
                continue
            m = re.fullmatch(r"(u?r\d+|rZ)\.x(\d+)", t)
            if m:
                v = self.ival(th, m.group(1))
                if v is None:
                    raise Stop("adresa simbolica")
                total += v * int(m.group(2))
                continue
            v = self.ival(th, t)
            if v is None:
                raise Stop("adresa simbolica")
            total += v
        return total

    # one instruction ----------------------------------------------------
    def step(self, th, shared):
        blk = self.blocks[th.blk]
        if th.idx >= len(blk):
            th.blk, th.idx = th.blk + 1, 0
            return
        l = blk[th.idx]
        guard = True
        m = re.match(r"@(!?u?p\w+) (.*)$", l)
        if m:
            g = self.pred(th, m.group(1))
            if isinstance(g, Sym):
                raise Stop(f"ramificare pe virgulă mobilă: {l}")
            guard, l = g, m.group(2)
        if l.startswith("bra"):
            toks = l.split()[1:]
            take = guard
            for t in toks[:-1]:
                if t in ("pT", "!pF"):
                    continue
                v = self.pred(th, t)
                if isinstance(v, Sym):
                    raise Stop(f"ramificare pe virgulă mobilă: {l}")
                take = take and v
            if take:
                th.blk, th.idx = self.labels[toks[-1]], 0
            else:
                th.idx += 1
            return
        if not guard:
            th.idx += 1
            return
        if l == "exit":
            th.state = "exit"
            return
        if l == "bar.sync":
            th.state = "bar"
            return
        if l.startswith("st."):
            m = re.match(r"(st\.\S+) \[([^\]]+)\] (\S+)$", l)
            kind, inside, data = m.groups()
            a = self.addr(th, inside)
            v = th.r.get(data, 0) if data != "rZ" else 0
            if kind.startswith("st.shared"):
                shared[a] = v
            else:
                key = ((a >> 36) - 1, (a & ((1 << 36) - 1)) // 4)
                if key in self.stores:
                    self.rewrites += 1
                    if self.stores[key] != v:
                        self.overwrites += 1
                self.stores[key] = v
            th.idx += 1
            return
        dst, _, rhs = l.partition(" = ")
        dsts = dst.split()
        parts = [p for p in rhs.replace(",", " ").split()]
        op = parts[0]
        args = [p for p in parts[1:]]
        if op.startswith("ld."):
            inside = re.search(r"\[([^\]]+)\]", rhs).group(1)
            a = self.addr(th, inside)
            m = re.fullmatch(r"(u?r)(\d+)\.\.(\d+)", dsts[0])
            regs = [f"{m.group(1)}{k}" for k in range(int(m.group(2)), int(m.group(3)))] if m else [dsts[0]]
            for w, rg in enumerate(regs):
                if op.startswith("ld.shared"):
                    th.r[rg] = shared.get(a + 4 * w, 0)
                else:
                    aw = a + 4 * w
                    th.r[rg] = node("ld", (aw >> 36) - 1, (aw & ((1 << 36) - 1)) // 4)
            th.idx += 1
            return
        if op == "shfl.bfly":
            th.state = "shfl"
            th.shfl = (dsts[0], args[0], int(args[1], 16))
            return
        res = self.compute(th, op, args, dsts)
        th.idx += 1
        return res

    def compute(self, th, op, args, dsts):
        d = dsts[0]
        if op == "s2r":
            sr = int(re.search(r"sr\[(0x[0-9a-f]+)\]", args[0]).group(1), 16)
            th.r[d] = {0x21: th.tid, 0x25: th.ctaid}[sr]
            return
        if op in ("mov", "ldc.b32", "r2ur"):
            v, n, ab = self.val(th, args[0])
            if isinstance(v, Sym) or n or ab:
                th.r[d] = self.fval(th, args[0]) if (n or ab) else v
            else:
                th.r[d] = v
            return
        if op.startswith(("fadd", "fmul", "ffma", "mufu", "fmnmx", "frnd", "f2i", "fsetp")):
            fa = [self.fval(th, a) if not re.fullmatch(r"!?u?p\w+", a) else a for a in args]
            if op.startswith(("fmnmx", "fsetp")):
                e = node(op, *fa)
            else:
                e = fop(op, fa)
            if op.startswith("fsetp"):
                th.p[d] = e
            else:
                th.r[d] = e
            return
        # integer / predicate instructions on concrete values
        iv = [self.ival(th, a) if not re.fullmatch(r"!?u?p\w+", a) and not a.startswith("LUT") and not a.startswith("[")
              else a for a in args]
        sym = any(v is None for v in iv)
        if sym:
            e = node("int", op, *[a for a in args])
            for x in dsts:
                if re.fullmatch(r"u?p\w+", x):
                    th.p[x] = e
                elif x != "null":
                    th.r[x] = e
            return
        if op.startswith("isetp"):
            m = re.match(r"isetp\.(\w+)\.(\w+)", op)
            cmp_, ty = m.groups()
            a, b = iv[0], iv[1]
            if ty == "i32":
                a = a - (1 << 32) if a >> 31 else a
                b = b - (1 << 32) if b >> 31 else b
            r = {"ne": a != b, "eq": a == b, "ge": a >= b, "lt": a < b, "gt": a > b, "le": a <= b}[cmp_]
            for extra in args[2:]:
                v = self.pred(th, extra)
                if isinstance(v, Sym):
                    raise Stop("predicat simbolic")
                r = r and v
            th.p[d] = r
            return
        if op == "plop3":
            lut = int(re.search(r"LUT\[(0x[0-9a-f]+)\]", args[3]).group(1), 16)
            ps = []
            for t in args[:3]:
                v = self.pred(th, t)
                if isinstance(v, Sym):
                    raise Stop("predicat simbolic")
                ps.append(v)
            idx = (ps[0] << 2) | (ps[1] << 1) | ps[2]
            th.p[d] = bool((lut >> idx) & 1)
            return
        if op == "vote.any":
            v = self.pred(th, args[0])
            if isinstance(v, Sym):
                th.p[d] = v
            else:
                raise Stop("vote pe valoare concretă (nefolosit aici)")
            return
        if op.startswith("iadd3"):
            a, b, c = iv[0], iv[1], iv[2]
            s = a + b + c
            if op == "iadd3.x":
                for t in args[3:5]:
                    s += 1 if self.pred(th, t) is True else 0
            th.r[d] = s & M32
            if len(dsts) > 1:
                th.p[dsts[1]] = s > M32
            return
        if op == "imad":
            th.r[d] = (iv[0] * iv[1] + iv[2]) & M32
            return
        if op == "prmt":
            a, b = iv[0], iv[2]
            sel = int(re.search(r"0x([0-9a-f]+)", args[1]).group(1), 16)
            src = a | (b << 32)
            r = 0
            for i in range(4):
                n = (sel >> (4 * i)) & 0xF
                byte = (src >> (8 * (n & 7))) & 0xFF
                if n & 8:
                    byte = 0xFF if byte & 0x80 else 0
                r |= byte << (8 * i)
            th.r[d] = r
            return
        if op.startswith("shf."):
            lo, hi, s = iv[0], iv[1], iv[2]
            both = (hi << 32) | lo
            if op.startswith("shf.l"):
                res = ((both << s) >> 32) if op.endswith(".hi") else (lo << s)
            else:
                if ".i32" in op or ".i64" in op:
                    sb = both - (1 << 64) if both >> 63 else both
                    res = (sb >> s) >> 32 if op.endswith(".hi") else sb >> s
                else:
                    res = (hi >> s) if op.endswith(".hi") else (both >> s)
            th.r[d] = res & M32
            return
        if op == "lea":
            s = (iv[0] << iv[1]) + iv[2]
            th.r[d] = s & M32
            if len(dsts) > 1:
                th.p[dsts[1]] = s > M32
            return
        if op == "lea.x.hi":
            a, sh, c, b = iv[0], iv[1], iv[2], iv[3]
            s = ((((b << 32) | a) << sh) >> 32) + c + (1 if self.pred(th, args[4]) is True else 0)
            th.r[d] = s & M32
            return
        if op.startswith("lop3"):
            lut = int(re.search(r"LUT\[(0x[0-9a-f]+)\]", op).group(1), 16)
            a, b, c = iv[0], iv[1], iv[2]
            r = 0
            for i in range(8):
                if (lut >> i) & 1:
                    r |= (a if i & 4 else ~a) & (b if i & 2 else ~b) & (c if i & 1 else ~c)
            th.r[d] = r & M32
            return
        if op == "sel":
            p = self.pred(th, args[0])
            if isinstance(p, Sym):
                th.r[d] = node("sel", p, *[a for a in args[1:]])
            else:
                th.r[d] = iv[1] if p else iv[2]
            return
        if op.startswith("i2f.f32.") and op.endswith(".re"):
            a = iv[0]
            if ".i32" in op:
                a = a - (1 << 32) if a >> 31 else a
            th.r[d] = struct.unpack("<I", struct.pack("<f", float(a)))[0]
            return
        if op.startswith("imnmx"):
            a, b = iv[0], iv[1]
            if ".i32" in op:
                a = a - (1 << 32) if a >> 31 else a
                b = b - (1 << 32) if b >> 31 else b
            p = self.pred(th, args[2])
            if isinstance(p, Sym):
                raise Stop("predicat simbolic")
            th.r[d] = (min(a, b) if p else max(a, b)) & M32
            return
        if op == "iabs":
            a = iv[0]
            th.r[d] = ((1 << 32) - a) & M32 if a >> 31 else a
            return
        raise ValueError(f"{self.name}: instrucțiune necunoscută {op} ({args})")

    # one block of threads -----------------------------------------------
    def run_block(self, ctaid):
        ths = [Thread(t, ctaid) for t in range(self.threads)]
        shared = {}
        guard = 0
        while True:
            guard += 1
            if guard > 100000:
                raise RuntimeError("buclă fără sfârșit")
            for th in ths:
                while th.state == "run":
                    try:
                        self.step(th, shared)
                    except Stop as e:
                        th.state, th.why = "stop", str(e)
                        self.stopped.append((ctaid, th.tid, th.why))
            live = [th for th in ths if th.state not in ("exit", "stop")]
            if not live:
                return
            if all(th.state == "bar" for th in live):
                for th in live:
                    th.state = "run"
                    th.idx += 1
                continue
            progressed = False
            for w in range(0, self.threads, 32):
                lanes = ths[w:w + 32]
                if all(th.state == "shfl" for th in lanes):
                    vals = [th.r.get(th.shfl[1], 0) for th in lanes]
                    for k, th in enumerate(lanes):
                        th.r[th.shfl[0]] = vals[k ^ th.shfl[2]]
                        th.state = "run"
                        th.idx += 1
                    progressed = True
                elif any(th.state == "shfl" for th in lanes) and any(th.state == "stop" for th in lanes):
                    for th in lanes:
                        if th.state == "shfl":
                            th.state, th.why = "stop", "partener oprit"
                            self.stopped.append((ctaid, th.tid, th.why))
                    progressed = True
            if not progressed:
                raise RuntimeError(f"{self.name}: blocaj (stări {sorted(set(th.state for th in ths))})")


LAYOUTS = {"ln": (0x28, 6), "q8": (0x700, 8)}
BUFS = {0: "x", 1: "gamma", 2: "beta", 3: "y", 4: "mean", 5: "rstd", 6: "q", 7: "s"}


def run_prog(name, lines, threads, c, rows):
    text = "\n".join(lines)
    lay = LAYOUTS["q8"] if "0x740" in text else LAYOUTS["ln"]
    inv_c = struct.unpack("<I", struct.pack("<f", 1.0 / c))[0]
    eps = struct.unpack("<I", struct.pack("<f", 1e-5))[0]
    p = Prog(name, lines, threads, lay[0], c, inv_c, eps, lay[1])
    for r in rows:
        p.run_block(r)
    return p


PLANTS = {
    # two additions of the first 8-warp sum swapped (the first ld.shared.b128 group): ((p0 + p1) + p3) + p2 ...
    "a": [("r1 = fadd.ftz r1 r6", "r1 = fadd.ftz r1 r7"), ("r1 = fadd.ftz r1 r7", "r1 = fadd.ftz r1 r6")],
    "b": [("r3 = mov c[0x0][0x748]", "r3 = mov c[0x0][0x744]")],
    "c": [("r5 = ffma.ftz r5 r7 r6", "r5 = fmul.ftz r5 r7\nr5 = fadd.ftz r5 r6")],
}


def plant(lines, which):
    out, done = [], [False] * len(PLANTS[which])
    for l in lines:
        n = re.sub(r"\s+", " ", l).strip()
        for k, (old, new) in enumerate(PLANTS[which]):
            if not done[k] and n == old:
                done[k] = True
                out.extend(new.split("\n"))
                break
        else:
            out.append(l)
    if not all(done):
        raise SystemExit(f"--plant {which}: rândul de schimbat nu e în listare")
    return out


def main():
    global CZERO, CNEGZERO
    CZERO = const(0)
    CNEGZERO = neg(CZERO)
    args = sys.argv[1:]
    opt = {"--c": "768", "--rows": "0,5", "--threads-a": "256", "--threads-b": "256"}
    pos, k = [], 0
    while k < len(args):
        if args[k] in ("--c", "--rows", "--threads-a", "--threads-b", "--sass-a", "--sass-b", "--plant"):
            opt[args[k]] = args[k + 1]
            k += 2
        else:
            pos.append(args[k])
            k += 1
    a_path, b_path = pos
    c = int(opt["--c"])
    rows = [int(x) for x in opt["--rows"].split(",")]
    ok = True
    for flag, path in (("--sass-a", a_path), ("--sass-b", b_path)):
        if flag in opt:
            want = hashlib.sha256(open(opt[flag], "rb").read()).hexdigest()
            got = encoded_sha(path)
            print(f"{path}: SHA-256 din listare {got[:16]}… {'=' if got == want else '≠'} {opt[flag]} {want[:16]}…")
            ok &= got == want
    la, lb = clean_lines(a_path), clean_lines(b_path)
    if "--plant" in opt:
        lb = plant(lb, opt["--plant"])
    pa = run_prog(a_path, la, int(opt["--threads-a"]), c, rows)
    pb = run_prog(b_path, lb, int(opt["--threads-b"]), c, rows)
    per = {"y": [0, 0], "mean": [0, 0], "rstd": [0, 0]}
    first = []
    for r in rows:
        keys = [(3, r * c + k, "y") for k in range(c)] + [(4, r, "mean"), (5, r, "rstd")]
        for buf, idx, nm in keys:
            va, vb = pa.stores.get((buf, idx)), pb.stores.get((buf, idx))
            if va is not None and va == vb and isinstance(va, Sym):
                per[nm][0] += 1
            else:
                per[nm][1] += 1
                if len(first) < 2:
                    first.append(f"{nm}[{idx}]: A {show(va) if va is not None else 'nescris'} | B {show(vb) if vb is not None else 'nescris'}")
    extra = [k for k in set(pa.stores) | set(pb.stores) if k[0] in (3, 4, 5) and not (
        (k[0] == 3 and k[1] // c in rows) or (k[0] in (4, 5) and k[1] in rows))]
    same = all(v[1] == 0 for v in per.values()) and not extra and pa.overwrites == pb.overwrites == 0
    ok &= same
    stops = sorted(set(w for _, _, w in pb.stopped + pa.stopped))
    print(f"c = {c}, rândurile {rows}: " + ", ".join(f"{n} {v[0]} la fel / {v[1]} diferite" for n, v in per.items())
          + f"; scrieri în afara rândurilor {len(extra)}; rescrieri cu altă valoare {pa.overwrites} / {pb.overwrites}"
          + f" (cu aceeași {pa.rewrites - pa.overwrites} / {pb.rewrites - pb.overwrites}); noduri {len(KIND)}"
          + (f" [PLANTAT {opt['--plant']}]" if "--plant" in opt else ""))
    if stops:
        print(f"  fire oprite (după y / mean / rstd): A {len(pa.stopped)}, B {len(pb.stopped)} — {stops[:2]}")
    for f in first:
        print("  " + f)
    print("IDENTIC" if ok else "DIFERIT")
    sys.exit(0 if ok and "--plant" not in opt else 1)


if __name__ == "__main__":
    main()
