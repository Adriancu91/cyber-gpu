# C-210 — proba A4 (`cand-857j`, OS `bdca408`, P6-644 / R45-1): VERDICTUL față de predicție

Sesiunea 533 (28 dec 2026, ~04:35 ora României, cloud, fără placă). Proba pornită de centru în două porniri (`DECIZII.md`,
„PROBA A4”, 02:43 și 04:02): rândul A3 cu 26.000 de pași, tăiat de `ore-max 1`, apoi aceeași listă (345 B, sha256
`9e808dd8…8235`) pe același candidat, care reia de la punct.

**Cifrele de pe placă** (MĂSURAT, RTX 3070 Ti, prin OS; rapoartele trimise automat, citite de noi rând cu rând; banc: OS commit
`bdca4084cc6b…`, biblioteca `cyber-gpu 367721c`):
- pornirea 1: `rezultate/os-automat/2026-12-28/ciclu-auto-20261228-0350.txt` (pașii 1–22.036, oprită de `ore-max`);
- pornirea 2: `rezultate/os-automat/2026-12-28/ciclu-auto-20261228-0425.txt` (reluată, pașii 22.037–26.000).

**Predicția și regula** au fost scrise înainte, în sesiunea 531 (`docs/C-210_R45-1_VERIFICARE.md` §3, copia din hub
`integrare/cyber-gpu/C-210/verificare_C-210_R45-1.md`, commit `2bdb316`), iar A3-5 („confirmat de A4 la reluare, altfel NU”) în 530
(`verdict_C-210_A3.md`). Nimic din ele nu se schimbă aici.

## 1. Verdictul după regula scrisă înainte
| # | Prezis | Măsurat | Verdict |
|---|---|---|---|
| PF-1R | rândul `poarta pe faza pe bucati (R45-1)`; `preflight` = 3.585…3.586 MiB, `-> INCAPE (marja 3.632 ± 40)` la liber 7.474 ± 40; rândul pornește, fără `NU A RULAT` | ambele porniri: `(R45-1): arena planului pe bucati 2657 MiB (R-3 57,0 MiB scos deja)`; `= 3586 MiB (arena 2657, acc 482, zonele 447)`, liber MĂSURAT **7.474**, `-> INCAPE (marja 3631 MiB)`; rândul a pornit și a mers 26.000 / 26.000 | **DA** |
| PF-2 | liber după arenă pe bucăți 4.020 ± 10 MiB | **4.020 MiB** (ambele porniri; rândul R-3 și proba DP) | **DA** |
| PF-4 | la trecere: simboluri INCAPE +1.035 ± 40; fără trecere: NEDECIS | nicio trecere: faza pe bucăți ține 7.296 s de ceas, rândul s-a terminat la 3.018 s | **NEDECIS** |
| PF-3 (inf.) | un rând-probă spune la fel INCAPE, restul ca A3 | rândul A4 e el însuși un rând-probă (26.000 ≤ limita probei): INCAPE; restul ca A3 (114,8 ms, 4.020 MiB, `check: DA`) | DA |
| A3-5 (din 530) | reluarea din `punct-proba.ck` se face doar cu semnătura identică (cheia `marit 12 -> 16 printre`); refuz → A3-5 NU | pornirea 2: `REIAU de la punctul din /disk/antrenare/punct-513/punct-proba.ck (dupa pasul 22036 din 26000, pierderea 4.870519)`, pașii continuă de la 22.037; în plus, pornirea 1 a tipărit semnătura punctului A3 cu textul `marit 12 -> 16 printre` | **DA, acum MĂSURAT** |

**R45-1 TRECE pe placă (PF-1R și PF-2 DA).** PF-4 rămâne NEDECIS (nu s-a ajuns la trecere); P-A pasul 1 nu devine necesar.
**A3-5 rămâne DA**, de data asta văzut, nu doar dedus din cod.

O notă de cinste la PF-1R: textul rândului din predicție avea `2656 MiB` (din socoteala noastră T536 pe arenă); placa scrie `2657`
(rotunjirea la MiB, aceeași ca la 3.585 / 3.586 scris în regulă). Regula judecă suma și marja, amândouă în interval. Partea „rândul
de noapte (> 26.000 de pași) pornește” a fost văzută la 26.000 de pași; pentru un rând mai lung e DEDUS din cod: `may_start(Fits, _)`
= da pentru orice lungime (`model_mare.rs` r. 256–262; OS `gpu_i14.rs` ~16329–16340 pe `bdca408`), iar poarta nu depinde de numărul de pași.

## 2. Ce s-a mai văzut (informativ, MĂSURAT)
- 26.000 / 26.000 de pași, toți numere; greutățile la sfârșit 126.383.616 citite, 0 care nu sunt numere; 0 refaceri ale pazei
  (`garda_refaceri 0`, `garda_creste 250` în toate cele 13 puncte), S rămas 16.384.
- Pierderea: 7,3962 la pasul 1 → 4,8705 la tăiere (22.036) → 4,9230 la 26.000; media ultimului sfert 4,94081.
- Pasul median 114,793 ms (placa 114,178 ms) pe 26.000 de pași — la fel ca A3 (114,7 ms).
- Punctele: 12 în pornirea 1 + 2 în pornirea 2, fiecare 1.446 MiB, recitite; scrierea ~60 s pe punct, scoasă din ceas.
- Ceasul rețetei reluat corect: `reluat la 2559,2 s`, la sfârșit 3.018,1 s din 18.240 s; rata 6e-4 la reluare (ca înainte de tăiere).
- Nimic nou pentru placă (aceleași programe, registre, comenzi); biblioteca neschimbată.

## 3. Ce urmează
- Noaptea pe 16 × 768 pe bucăți nu mai e oprită de poartă (R45-1 trece). Drumul unei nopți (pachet, `punct-nou`, G = 250) e al centrului
  și al lui Adrian.
- PF-4 se judecă la prima rulare care ajunge la trecerea bucăți → simboluri (după 7.296 s de ceas), pe aceeași regulă: simboluri
  `INCAPE (marja 1.035 ± 40)` la liber 7.474 ± 40 (altfel marja = liber − 6.439 ± 5), iar faza pornește. NU → P-A pasul 1.
