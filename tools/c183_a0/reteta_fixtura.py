#!/usr/bin/env python3
"""C-183 A0 part 2 (T433): the recipe blocks of a Kronos start package, written by KRONOS'S OWN code.

    python3 -I tools/c183_a0/reteta_fixtura.py <cyberspace-checkout> crates/gpu-compute/tests/date/reteta_s160

`reteta.json` itself stays on the workstation (only its SHA-256 is in the hub), but the code that writes it is public:
`cyberspace/unelte/pachet_os.py`. This script imports that code UNCHANGED from the checkout given (nothing of it is
copied here) and feeds it the S160_A_t38 command as published in Kronos's report
`docs/rapoarte/2026-12-05_1959_S160_date_d4.md` (§(1) with the §(3) replacements). It writes:

- `reteta_fixtura.json` — the blocks `argumente`, `comanda_windows`, `setari_model`, `faze` built the way
  `pachet_os.main` builds them (`laborator_date.parser`, `pachet_os._argv_din`, `laborator_trepte.setari_model`);
- `asteptat.txt` — `name hex-bits` lines for the Rust test: the f64 settings, plus Kronos's `rata_dupa_ceas` and
  `secunde_bucati` (the `ModelTrepte` methods, called unchanged on these settings) at chosen seconds.

Needs torch (CPU is enough) because the Kronos modules import it; nothing runs on a device.
"""
import json
import struct
import sys
import types
from pathlib import Path

S160_A_T38 = [
    "--reteta", "1", "--k", "4", "--minute", "38", "--minute-bucati", "15.2", "--incalzire-minute", "1.9",
    "--racire-minute", "9.5", "--adunare", "2", "--rata", "6e-4", "--fara-r1", "--samanta", "1163", "--martori",
    "--dispozitiv", "cuda", "--amestec",
    "en=0.410299,wiki=0.130188,web=0.122627,carti=0.042605,ro_alt=0.039309,cod=0.174698,numere=0.080274",
    "--iesire", "lucru/laborator/S160_A_t38",
]


def bits(x: float) -> str:
    return struct.pack(">d", float(x)).hex()


def main() -> int:
    checkout, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    sys.path.insert(0, str(checkout))
    from module.model_trepte import ModelTrepte  # noqa: E402
    from unelte import laborator_date as ld  # noqa: E402
    from unelte import laborator_trepte as lt  # noqa: E402
    from unelte import pachet_os as po  # noqa: E402

    ar = ld.parser().parse_args(S160_A_T38)
    if ar.reteta == 1 and (ar.k < 2 or ar.minute_bucati <= 0):
        raise SystemExit("not a valid recipe-1 run")
    setari = lt.setari_model(ar)
    comanda = "python -X utf8 unelte/laborator_date.py " + " ".join(po._argv_din(ar))
    buget = ar.minute * 60.0
    blocks = {
        "ce_este": "fixtura T433: blocurile din reteta.json scrise de codul Kronos neschimbat (pachet_os.main), "
                   "pentru comanda S160_A_t38 publicata in raportul 2026-12-05_1959; NU e reteta.json reala",
        "argumente": vars(ar),
        "comanda_windows": comanda,
        "setari_model": {**setari, "cale_tokenizer": lt.TOKENIZER, "dispozitiv": ar.dispozitiv},
        "faze": {"buget_secunde": buget, "bucati_secunde": setari["minute_bucati"] * 60.0,
                 "k_bucata": setari["k_bucata"], "lungime_fereastra_bucati": int(setari["context"]) + int(setari["k_bucata"]),
                 "lungime_fereastra_simboluri": int(setari["context"]) + 1},
    }
    # Kronos's own methods on these settings (no network is built: only the attributes they read).
    m = types.SimpleNamespace(incalzire_secunde=float(setari["incalzire_secunde"]),
                              racire_secunde=float(setari["racire_secunde"]), rata_invatare=setari["rata_invatare"],
                              minute_bucati=float(setari["minute_bucati"]), k_bucata=setari["k_bucata"])
    prag = ModelTrepte.secunde_bucati(m, buget)
    lines = [f"buget {bits(buget)}", f"prag_bucati {bits(prag)}",
             f"incalzire {bits(setari['incalzire_secunde'])}", f"racire {bits(setari['racire_secunde'])}",
             f"rata_varf {bits(setari['rata_invatare'])}", f"semnale {bits(ar.secunde_intre_randuri)}",
             f"adunare {ar.adunare}", f"lot {ar.lot}", f"context {ar.context}", f"k {setari['k_bucata']}",
             f"straturi {ar.straturi}", f"capete {ar.capete}", f"n_emb {ar.n_emb}", f"reteta {ar.reteta}"]
    w, r = setari["incalzire_secunde"], setari["racire_secunde"]
    seconds = [0.0, 1e-9, 0.5, 1.0, 57.0, w * 0.5, w - 1e-9, w, w + 1e-9, 300.0, prag - 1e-9, prag, prag + 1e-9,
               1000.0, 1500.0, buget - r - 1e-9, buget - r, buget - r + 1e-9, 2000.0, buget - 1.0, buget - 1e-9,
               buget, buget + 1.0, 1e9]
    for s in seconds:
        rate = ModelTrepte.rata_dupa_ceas(m, s, buget)
        lines.append(f"rata {bits(s)} {bits(rate)} {'bucati' if s < prag else 'simboluri'}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "reteta_fixtura.json").write_text(json.dumps(blocks, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (out / "asteptat.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(comanda)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
