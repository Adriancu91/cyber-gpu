"""C-183 G2 (Cyber-GPU, sesiunea 394): „pasul de aur pe bucăți” — PyTorch pe procesor (F32), cu codul Kronos NECHIMBAT
(`module.model_trepte._GPTTrepte.inainte_bucati` + `pierdere_bucati`), ca oracolul Rust al fazei pe bucăți
(`gpu_compute::train::loss_and_grad_patches`) să aibă cu ce se compara.

Modelul mic al pasului de aur (vocabular 256, 2 straturi, E 64, 4 capete, context 32), greutățile de start din
`pas_de_aur_mic/initiale/` (aceleași ca T151). Rularea: 5 pași pe bucăți (K = 4, 2 ferestre de 36 de simboluri, n = 8),
apoi 5 pași pe simboluri pe lotul pasului de aur (`intrari.i32` / `tinte.i32`), același AdamW (rețeta `adamw_513`:
lr 5e-5, beta 0,9/0,999, eps 1e-8, scăderea greutăților 0,1), tăierea gradientului 1,0 la fiecare pas.

    python3 tools/pas-bucati/pas_bucati.py --kronos <copia repo-ului Kronos> \
        --aur crates/gpu-compute/tests/date/pas_de_aur_mic --iesire crates/gpu-compute/tests/date/pas_bucati_mic

Dosarul `--iesire` nu trebuie să existe. Se scriu: `ferestre.i32` ([2, 36], int32 LE), `reteta.json` (pierderile și
normele celor 10 pași, SHA-256 pentru fiecare fișier, versiunile), `grad_pas1/`, `dupa_pas5/`, `dupa_pas10/`
(`<tensor>.f32`, F32 LE, fără antet).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

SAMANTA_FERESTRE = 1183
MIC = {"vocab": 256, "n_straturi": 2, "n_capete": 4, "n_emb": 64, "context": 32}
K = 4
LOT = 2
PASI_BUCATI = 5
PASI_SIMBOLURI = 5


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kronos", required=True, type=Path)
    ap.add_argument("--aur", required=True, type=Path)
    ap.add_argument("--iesire", required=True, type=Path)
    a = ap.parse_args(argv)
    if a.iesire.exists():
        raise SystemExit(f"{a.iesire} exista deja")
    sys.path.insert(0, str(a.kronos.resolve()))
    import numpy as np
    import torch
    import torch.nn.functional as F
    from module.model_trepte import _GPTTrepte, pierdere_bucati

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    retea = _GPTTrepte(vocab=MIC["vocab"], n_straturi=MIC["n_straturi"], n_capete=MIC["n_capete"],
                       n_emb=MIC["n_emb"], context=MIC["context"], dropout=0.0).float()
    perechi = list(retea.named_parameters())
    with torch.no_grad():
        for nume, p in perechi:
            b = (a.aur / "initiale" / f"{nume}.f32").read_bytes()
            p.copy_(torch.from_numpy(np.frombuffer(b, dtype="<f4").copy()).view_as(p))

    def citeste_i32(nume: str) -> torch.Tensor:
        b = (a.aur / nume).read_bytes()
        return torch.from_numpy(np.frombuffer(b, dtype="<i4").astype("int64")).view(LOT, MIC["context"])

    x_sim, y_sim = citeste_i32("intrari.i32"), citeste_i32("tinte.i32")
    g = torch.Generator().manual_seed(SAMANTA_FERESTRE)
    ferestre = torch.randint(0, MIC["vocab"], (LOT, MIC["context"] + K), generator=g, dtype=torch.int64)
    n = ferestre.size(1) // K - 1
    blocuri = ferestre[:, : (n + 1) * K].reshape(LOT, n + 1, K)

    parametri = [p for _, p in perechi]
    opt = torch.optim.AdamW(parametri, lr=5e-5, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.1, amsgrad=False,
                            foreach=False)
    retea.train()
    pierderi, norme, instantanee = [], [], {}
    for pas in range(1, PASI_BUCATI + PASI_SIMBOLURI + 1):
        opt.zero_grad(set_to_none=True)
        if pas <= PASI_BUCATI:
            loss = pierdere_bucati(retea.inainte_bucati(blocuri[:, :n]), blocuri[:, 1:])
        else:
            logits = retea(x_sim)
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y_sim.reshape(-1))
        loss.backward()
        if pas == 1:
            instantanee["grad_pas1"] = {nm: p.grad.detach().clone() for nm, p in perechi}
        norma = torch.nn.utils.clip_grad_norm_(parametri, 1.0)
        opt.step()
        pierderi.append(float(loss.item()))
        norme.append(float(norma.item()))
        if pas in (PASI_BUCATI, PASI_BUCATI + PASI_SIMBOLURI):
            instantanee[f"dupa_pas{pas}"] = {nm: p.detach().clone() for nm, p in perechi}

    a.iesire.mkdir(parents=True)
    fisiere = {}

    def scrie(rel: str, octeti: bytes) -> None:
        cale = a.iesire / rel
        cale.parent.mkdir(parents=True, exist_ok=True)
        cale.write_bytes(octeti)
        fisiere[rel] = hashlib.sha256(octeti).hexdigest()

    scrie("ferestre.i32", ferestre.to(torch.int32).numpy().astype("<i4").tobytes())
    for dosar, tens in instantanee.items():
        for nm, t in tens.items():
            scrie(f"{dosar}/{nm}.f32", t.contiguous().to(torch.float32).numpy().astype("<f4").tobytes())
    reteta = {
        "ce_este": "C-183 G2: 5 pasi pe bucati (K = 4) + 5 pe simboluri, PyTorch pe procesor, F32, codul Kronos neschimbat",
        "kronos": "module.model_trepte._GPTTrepte.inainte_bucati + pierdere_bucati",
        "arhitectura": MIC,
        "k": K, "lot": LOT, "n": n, "samanta_ferestre": SAMANTA_FERESTRE,
        "pasi_bucati": PASI_BUCATI, "pasi_simboluri": PASI_SIMBOLURI,
        "optimizator": "AdamW lr 5e-5, betas (0.9, 0.999), eps 1e-8, weight_decay 0.1, foreach False; un singur AdamW",
        "taiere": 1.0,
        "pierderi": pierderi, "norme_gradient": norme,
        "versiuni": {"torch": torch.__version__, "python": sys.version.split()[0]},
        "fisiere_sha256": fisiere,
    }
    (a.iesire / "reteta.json").write_text(json.dumps(reteta, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({"pierderi": pierderi, "norme": norme}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
