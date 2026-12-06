#!/usr/bin/env python3
"""C-183 A0 (T432): the small fixtures of the Kronos start package, written by KRONOS'S OWN writer.

    python3 -I tools/c183_a0/genereaza_fixturi.py <cyberspace-checkout> crates/gpu-compute/tests/date/pachet_a0_mic

`start.kgr` and `antrenat.kgr` are written by `cyberspace/unelte/exporta_greutati.scrie` (numpy only, unchanged,
imported from the checkout given; nothing of it is copied here) with the 15 keys of `unelte/kgr1_in_model_pt.chei_kgr1`
(same order). `ferestre_amestec.kfe1` / `ferestre_uniform.kfe1` follow the package's FORMAT.md byte for byte (written
here with `struct`, independently of the Rust writer). The Rust test T432 must read them and write `antrenat.kgr`
again, byte for byte.
"""
import hashlib
import importlib.util
import json
import struct
import sys
from pathlib import Path

import numpy as np

LAYERS, HEADS, EMB, CTX, VOCAB = 1, 2, 8, 8, 16
LAYER = [("ln1.weight", [EMB]), ("ln1.bias", [EMB]), ("atentie.in_proj_weight", [3 * EMB, EMB]),
         ("atentie.in_proj_bias", [3 * EMB]), ("atentie.out_proj.weight", [EMB, EMB]), ("atentie.out_proj.bias", [EMB]),
         ("ln2.weight", [EMB]), ("ln2.bias", [EMB]), ("mlp.0.weight", [4 * EMB, EMB]), ("mlp.0.bias", [4 * EMB]),
         ("mlp.2.weight", [EMB, 4 * EMB]), ("mlp.2.bias", [EMB])]
GRUPE = ["en", "wiki", "web", "carti", "ro_alt", "cod", "numere"]


def tensori(plus: int) -> dict:
    forme = [("emb_token.weight", [VOCAB, EMB]), ("emb_pozitie.weight", [CTX, EMB])]
    for l in range(LAYERS):
        forme += [(f"straturi.{l}.{n}", f) for n, f in LAYER]
    forme += [("ln.weight", [EMB]), ("ln.bias", [EMB])]
    out = {}
    for t, (nume, forma) in enumerate(forme):
        n = int(np.prod(forma))
        i = np.arange(n, dtype=np.int64)
        out[nume] = (((i * 37 + t * 11 + plus) % 101 - 50) / 64.0).astype(np.float32).reshape(forma)
    return out


def chei(sursa: str, ordine: list) -> dict:
    setari = {"n_straturi": LAYERS, "n_capete": HEADS, "n_emb": EMB, "context": CTX, "nume": "încercare ș ț â î ă"}
    return {
        "arhitectura": "kronos_gpt", "fel": "f32", "sursa": sursa,
        "n_straturi": LAYERS, "n_capete": HEADS, "n_emb": EMB, "context": CTX, "vocabular": VOCAB,
        "ln_eps": 1e-5, "cap_legat": 1,
        "tokenizer.bpe": json.dumps({"fuziuni": [["ș", "t"], ["ă", "m"]]}, ensure_ascii=False),
        "kronos.setari": json.dumps(setari, ensure_ascii=False),
        "kronos.vocabular": json.dumps(["a", "ă", "â", "î", "ș", "ț"] + [f"s{i}" for i in range(VOCAB - 6)],
                                       ensure_ascii=False),
        "kronos.ordine": json.dumps(ordine, ensure_ascii=False),
        "kronos.metadata": "",
    }


def ferestre(cale: Path, pasi: int, adunare: int, lot: int, context: int, k: int, uniform: bool) -> None:
    n = pasi * adunare * lot
    i = np.arange(n, dtype=np.int64)
    poz = (i * 7919 + 3) % 1_000_003 + (1 << 33)  # > 2^32: the 64-bit starts are really needed
    grupe = np.full(n, 255, dtype=np.uint8) if uniform else (i * 5 % 7).astype(np.uint8)
    with cale.open("wb") as f:
        f.write(b"KFE1")
        f.write(struct.pack("<IQIIIII", 1, pasi, adunare, lot, context, k, len(GRUPE)))
        for g in GRUPE:
            b = g.encode("utf-8")
            f.write(struct.pack("<I", len(b)))
            f.write(b)
        f.write(poz.astype("<i8").tobytes())
        f.write(grupe.tobytes())


def main() -> None:
    cs, iesire = Path(sys.argv[1]), Path(sys.argv[2])
    spec = importlib.util.spec_from_file_location("exporta_greutati", cs / "unelte" / "exporta_greutati.py")
    eg = importlib.util.module_from_spec(spec)
    sys.modules["exporta_greutati"] = eg  # dataclasses look the module up
    spec.loader.exec_module(eg)
    iesire.mkdir(parents=True, exist_ok=True)
    start, antrenat = tensori(0), tensori(1)
    ordine = list(start.keys())
    ordine.insert(1, "cap.weight")  # in model.pt the tied head is in the state_dict; KGR1 does not write it
    eg.scrie(iesire / "start.kgr", chei("S165 start (fixtura T432)", ordine), start)
    eg.scrie(iesire / "antrenat.kgr", chei("OS: T432", ordine), antrenat)
    ferestre(iesire / "ferestre_amestec.kfe1", 3, 2, 4, 512, 4, uniform=False)
    ferestre(iesire / "ferestre_uniform.kfe1", 3, 2, 4, 512, 4, uniform=True)
    for p in sorted(iesire.glob("*")):
        if p.suffix in (".kgr", ".kfe1"):
            print(hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_size, p.name)


if __name__ == "__main__":
    main()
