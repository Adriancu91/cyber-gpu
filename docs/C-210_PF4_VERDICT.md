# C-210 — proba PF-4 (`cand-857q`, OS `73e5bd8`, P6-657 `--trecere-proba 600`): VERDICTUL față de predicție

Sesiunea 539 (28 dec 2026, ~19:20 ora României, cloud, fără placă). Proba pornită de centru (`DECIZII.md` 18:20, „da 1”-ul lui Adrian
din 14:57); OS-ul a rulat 18:23–19:10. Lista: `echipa-25/e25-revizie-motor/gata/LISTA-PF4-73e5bd8.txt` (670 o., sha256 `0d1ba7a8…8798`):
`ceas 30`, `ore-max 2`, `antrenare punct-513`, rândul de 8.000 de pași de două ori, `antrenare punct-513`.

**Cifrele de pe placă** (MĂSURAT, RTX 3070 Ti, prin OS; rapoartele trimise automat, citite de noi rând cu rând; banc: OS commit
`73e5bd8097789…`, biblioteca `cyber-gpu 367721c`):
- pornirea 1 (bucăți): `rezultate/os-automat/2026-12-28/ciclu-auto-20261228-1845.txt`;
- pornirea 2 (simboluri): `rezultate/os-automat/2026-12-28/ciclu-auto-20261228-1909.txt`;
- rezumatul centrului: `rezultate/2026-12-28-workstation-pf4/REZULTAT.md`.

**Predicția și regula** au fost scrise înainte, în sesiunea 535 (`docs/C-210_PF4_PROBA_TRECERII.md` §2, copia din hub
`integrare/cyber-gpu/C-210/predictie_C-210_PF4_trecerea.md`, commit `a0abccf`). Nimic din ele nu se schimbă aici.
Liberul MĂSURAT înainte de arenă a fost **7.474 MiB** la ambele porniri, adică chiar presupunerea predicției: marjele nu se mută.

## 1. Verdictul după regula scrisă înainte
| # | Prezis | Măsurat | Verdict |
|---|---|---|---|
| PT-1 (proba e bună) | R45-1 `3586 MiB -> INCAPE (marja 3.631 ± 40)`; P-A simboluri `INCAPE (marja 1.035 ± 40)`; `lot 6 x 128 … arena 2713`; liber după arenă 4.020 ± 10; pasul 114,8 ± 3 ms; capătul după pasul K = 5.169 ± 150, punct în `punct-proba.ck`; pași numere | `= 3586 MiB (arena 2657, acc 482, zonele 447) … INCAPE (marja 3631)`; P-A `6182 MiB -> INCAPE (marja 1035)`; `arena 2713 MiB`; liber după arenă **4.020**; pasul median **114,7 ms**; **K = 5.175** (ceasul 600,4 s), punctul 5.175 în `punct-proba.ck`, recitit; 5.175 / 5.175 pași, `check: DA` | **DA** |
| PT-2 (PF-4, memoria la trecere) | `acum: faza pe SIMBOLURI, din punctul fazei pe bucati`; trecerea după pasul K, ceasul ≈ S, primul pas K + 1; poarta `6182 MiB -> INCAPE (marja 1.035 ± 40)`; `lot 6 x 512 … arena 5986`; liber după arenă **1.280 ± 20** | rândul „acum: faza pe SIMBOLURI, din punctul fazei pe bucati”; `faza pe bucati incheiata dupa pasul 5175, ceasul 601.1 s; primul pas pe simboluri 5176`; `6182 MiB (arena 5253, acc 482, zonele 447) … INCAPE (marja 1035)`; `arena 5986 MiB`; liber după arenă **1.280 MiB** | **DA** |
| PT-3 (faza pe simboluri merge) | pașii K + 1 … 8.000 toți numere, `check: DA`, fără `NU A RULAT` / `NU A TERMINAT`; m, v, pasul AdamW, ceasul continuă | `8000 pasi rulati din 8000`, `toate pierderile si normele numere: DA`; R-3 `dead_zones::check: DA`, `check_clip: DA`; 0 `NU A RULAT` / `NU A TERMINAT`; „m, v, pasul AdamW si ceasul merg mai departe”, ceasul `reluat la 601.1 s`; paza: 0 refaceri | **DA** |
| PT-4 (nimic atins) | `punct.ck` (117.064, `20a67755…`) la fel la ambele capete; niciun model; doar `punct-proba.ck` | `punct.ck` pasul 117064, sha256 `20a677559ad9707d…1c8c` la ambele capete (raportul brut, rândurile 12 și 2607, după centru); toate cele 9 puncte (1.000…5.000, 5.175, 6.000, 7.000, 8.000) în `punct-proba.ck` | **DA** |
| PT-5 (informativ) | pasul pe simboluri 350 ± 35 ms; prima pierdere pe simboluri < 9,70; `garda_creste 250` | **349,1 ms** (I16: 349,5); pierderile numere, ultimul sfert 2,3642 (unitățile diferă de bucăți, nu se compară); cheia G `punct 250, rand 250: DA` | în interval |

**PF-4 TRECE pe placă (PT-2, PT-3 și PT-4 DA; PT-1 DA, deci proba e bună).** Trecerea bucăți → simboluri la 16 × 768, lot 6 × 4, cu
zonele comune, R-3, R-8 și paza G = 250, încape cu marja prezisă și merge: ultimul lucru mare nevăzut pe placă înaintea primei nopți
de 16 straturi e acum văzut. P-A (poarta pe ambele faze) a judecat corect simbolurile încă de la pornirea 1.

O notă de cinste: PT-4 „niciun model scris” și „copia 88.000 neatinsă” le luăm din citirea centrului și din lipsa oricărui rând de
scriere a modelului în rapoartele din hub (copiile din hub sunt tăiate la ~250 KB; raportul brut de 670 KB stă pe stație). Partea
„noaptea întreagă (~62.850 de pași pe bucăți, apoi simboluri)” rămâne DEDUSĂ: proba a mutat doar momentul trecerii (S = 600 s în loc
de 7.296 s), cu aceleași programe, aceeași arenă și aceeași poartă; diferă doar rata de la ceasul trecerii (aici 3,95e-4 → 6e-4,
în noapte rata e în racire). Nu vedem nimic care să depindă de asta.

## 2. Ce s-a mai văzut (informativ, MĂSURAT)
- Pornirea 1: pasul 1 pierderea 7,3962 (biții `0x40ecad66`, ca la A3 / A4); media ultimului sfert pe bucăți 5,0115; punctele ~62 s fiecare, scoase din ceas.
- Pornirea 2: `REIAU … dupa pasul 5175 din 8000, pierderea 5.111073`; ultimul sfert pe simboluri (6.001–8.000) 2,3642; ceasul la capăt 1.589,1 s din 18.240.
- `--p-impaturit` pe simboluri: DA, −528.482.304 octeți, rescrise 16 / 16 / 16; R-3 pe simboluri −228,0 MiB (ca prezis în L-3).
- Placa 36–67 °C, cel mult ~280 W (centrul).
- Nimic nou pentru placă (aceleași programe, registre, comenzi); biblioteca neschimbată; interfața publică neschimbată.

## 3. Ce rămâne
- PF-4 se închide. De la noi pentru prima noapte de 16 straturi: nimic nou de cod. Rămân la prima noapte (sau la o probă a centrului):
  CGQ-1 / CGQ-3 (cheia G), R3b (L-3), T47-3, Z4-2; drumul spre 24 × 768: „fără `acc`” la bit, apoi R-4 pasul (2) (COADA nr. 63).
