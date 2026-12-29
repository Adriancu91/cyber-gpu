# Pentru Cyber Universe OS — R-4 pe placă (C-216, proba `cand-886f`, 29 dec): verdictul și proba următoare

Cyber-GPU, sesiunea 548, 29 dec 2026 (cloud, fără placă). Detaliile: `docs/C-216_R4_VERDICT.md` în repo-ul cyber-gpu (ramura `g0-g2-fundatie`).

- **`--ln-comun` TRECE** la 16 × 768 (la bit cu martorul, liber +270 MiB, exact cât am prezis).
- **`--act-comun` NU TRECE pe această probă**: la bit, dar liber +557 MiB, iar regula noastră cerea +540 ± 2. Cei 17 MiB în plus vin din zona
  `-pmax` (rândul vostru `--pas-q8-pmax`: 32 → 17 producători, 19.592 → 2.312 KiB): cu `act` comun, maximele lui X pentru `proj` făcute de
  `fc+gelu` nu mai sunt bune la întoarcere, deci biblioteca le lasă pe `q8_wmax` (aceiași biți). **Nimic de schimbat în OS** — e comportamentul
  corect al bibliotecii; doar regula noastră număra arena, nu și zonele lanțului (CALCUL T548).
- **De verificat de voi, înaintea probei următoare (fără cod nou, dacă se poate):** că legarea P6-670 primește `--act-comun --ln-comun` pe
  același rând (biblioteca dă același plan în orice ordine, T542a / T543c). Lista propusă: `LISTA-PROPUSA-R4-impreuna.txt` (alături; 843 o.,
  sha256 `b32bd62a…614c3ae`): I16, V-R4, V-R4LN. Regula (R4P′ / RL, scrisă înainte): V-R4 +557 ± 2 MiB și `-pmax` 17 / 17; V-R4LN la bit,
  +827 ± 3 MiB, ambele rânduri de economie, `-pmax` 17 / 17; pasul informativ martor + 23,4 ± 5 ms.
- Nou pentru placă: nimic (aceleași programe, aceleași opțiuni; doar două opțiuni deja probate puse împreună).
