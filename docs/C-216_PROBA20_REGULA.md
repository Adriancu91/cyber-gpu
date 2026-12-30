# C-216 — proba 20 × 768 la lotul nopții (6 × 4) cu fără `acc` + R-4: regula scrisă înainte și lista propusă

Sesiunea Cyber-GPU 556, 30 dec 2026, 12:05– (ora României), în cloud, **FĂRĂ placă**. Ordinul: nota centrului la C-216 din 30 dec 11:31
(„CYBER-GPU: regula scrisă înainte (marja, pasul, identitatea la bit față de un martor de 20 de straturi fără economii dacă încape,
altfel doar încăperea și mersul) + lista propusă”). Răspunsul OS (12:05): lipsește doar mărirea 16 → 20, un cuvânt nou `--mareste-20`
după modelul lui `--mareste-24`, după candidatul de 5 ianuarie. **Nimic de aici nu trece înaintea candidatului de 5 ianuarie.**

**Etichete:** MĂSURAT / SIMULARE / CALCUL / DEDUS, ca în restul documentelor. Regula de mai jos e scrisă **înaintea** oricărei cifre de
pe placă pentru 20 de straturi; nu se schimbă după ce se văd cifrele.

## 1. Martorul: de ce nu „fără economii”

20 × 768 la 6 × 4 **fără economii nu încape** (−324 MiB, T548b / T550, CALCUL pe cifre MĂSURATE). Deci, după nota centrului, judecata
principală e **încăperea și mersul**. Ca să avem totuși o comparație la bit la 20 de straturi, lista are **două rânduri**:

- **rândul 1 = martorul de 20 de straturi** cu economiile care nu schimbă biții și încap singure: `--adunare-fara-acc --ln-comun`
  (+560 MiB, INCAPE). Ambele au trecut la bit la 16 × 768 (547: fără `acc`; 548: `--ln-comun`).
- **rândul 2 = forma cerută**: `--adunare-fara-acc --act-comun --ln-comun` (+1.265 MiB, INCAPE).

Rândul 2 față de rândul 1 verifică `--act-comun` la 20 de straturi (trecut la bit la 16, 550). Dacă centrul vrea un singur rând, rândul 2
rămâne singur și P20-3 nu se judecă (proba e atunci doar de încăpere și mers).

## 2. Ce am socotit (T556, CALCUL; `crates/nvidia-ga104/tests/calc_c216_proba20.rs`)

Pasul nopții (16 × 768, 6 × 4, drumul prin RAM, `--greutati-o-data`) refăcut cu biblioteca, cu aceeași împachetare ca T549:

| | Biblioteca | MĂSURAT (29 dec) |
|---|---|---|
| 16 × 768 martor / `act` / `act` + `ln` | 2.577 / 2.637 / 2.757 lansări | 2.577 / 2.637 / 2.757 (fără `acc`: −1 → 2.576) |
| octeții pasului `act` / `act` + `ln` | 126.960 / 132.720 | 126.960 / 132.720 |

La 20 × 768 (aceeași socoteală):

| | Lansări | Comenzile unui pas | 128 KiB | 1 MiB (toate cele 255 de tăieturi, 200 de pași) |
|---|---|---|---|---|
| fără economii | 3.201 | 153.648 o. | NU | — |
| rândul 1 (fără `acc` + `ln`) | 3.352 | **161.376 o.**, 15 părți | **NU** (lipsesc 30.304 o.) | INCAPE, fără oprire, nimic amânat |
| rândul 2 (fără `acc` + `act` + `ln`) | 3.428 | **165.024 o.**, 15 părți | **NU** (lipsesc 33.952 o.) | INCAPE, fără oprire, nimic amânat |

- **Pentru OS (important):** la 20 de straturi pasul **nu mai încape în 128 KiB** la niciun rând, nici fără economii. `--mareste-20` trebuie
  să ia zona de 1 MiB ca `--mareste-24` (azi `gpu_i10::push_bytes` o dă doar la `--mareste-24` sau la perechea act + ln). Fără asta,
  rândul 1 se oprește cinstit cu „NU A RULAT: comenzile unui pas nu incap in zona de comenzi (P6-307)”.
- **Tranzitul micro-loturilor (P6-680):** cel mai mare tranzit al formei e **74.240 B** la 16 și la 20 de straturi (depinde de lot, nu de
  adâncime) → `spatiul fiecaruia 77824 B`, ca la noapte.
- **Memoria (T550, pe liberul MĂSURAT):** rândul 1 marja +560, rândul 2 +1.265 (cu `-pmax`). Poarta OS nu socotește `-pmax` și vede 7.473
  cu zona de 1 MiB: rândul 1 **~559**, rândul 2 **~1.243** (−pmax 22.415.616 B = 21,38 MiB). Liber după arenă: rândul 1 **~805**, rândul 2
  **~1.510 MiB** (ca la 16: liber = marja + 245).
- **Pasul (DEDUS, ± 15 %):** rândul 1 ~434 ms, rândul 2 ~449 ms (16 × 768 azi: 348 MĂSURAT).

## 3. Regula probei (DA dacă; scrisă înainte)

| # | Ce | DA dacă | Predicția |
|---|---|---|---|
| P20-0 | mărirea | `--mareste-20`: 16 → 20 straturi, aceeași sumă SHA-256 a greutăților mărite la ambele rânduri | DA, 95 % |
| P20-1 | încăperea, rândul 2 | poarta `INCAPE (marja 1243 ± 6 MiB)` la `VRAM liber 7473 ± 2`; `liber dupa arena` 1.510 ± 6 MiB | DA, 85 % |
| P20-1b | încăperea, rândul 1 | `INCAPE (marja 559 ± 6)`; liber 805 ± 6 MiB | DA, 85 % |
| P20-2 | zona de comenzi | `161376 octeti (3352 lansari …)` (rândul 1) și `165024 octeti (3428 lansari …)` (rândul 2) din 1.024 KiB → INCAPE | DA, 85 % |
| P20-3 | la bit | rândul 2 are aceleași sume RP-1 (pierderi + norme; cu greutățile de la capăt) ca rândul 1 | DA, 90 % |
| P20-4 | mersul | 200 / 200 pași la ambele rânduri; niciun `MMU_FAULT_QUEUED` / `RC_TRIGGERED` / „placa nu a terminat”; paza fără refaceri noi; `spatiul fiecaruia 77824 B`, verificarea pe pas DA | DA, 85 % |
| P20-5 | discul | `punct.ck` neatins (aceeași sumă la ambele capete); cel mult `punct-proba.ck` scris | DA, 95 % |
| P20-6 (inf.) | pasul | rândul 1 ~434 ms, rândul 2 ~449 ms, ± 15 % | informativ |
| P20-7 (inf.) | `-pmax` rândul 2 | `21 / 21` producători (20 + 1, ca 17 / 17 la 16 straturi) | informativ |

**TRECE** (20 × 768 la 6 × 4 încape și merge cu cele trei economii, cu aceiași biți ca martorul de 20) dacă **P20-0, P20-1, P20-2, P20-3,
P20-4, P20-5** sunt DA. Cu un singur rând (doar rândul 2): TRECE pe P20-0, P20-1, P20-2, P20-4, P20-5 („încape și merge”, fără judecată la bit).
O marjă în afara benzii la P20-1 cu restul DA = NEDECIS pe memorie (se explică pe octeți), nu NU pe mers.

## 4. Lista propusă

`integration/cyber-universe/LISTA-PROPUSA-20x768.txt` (copie în hub: `integrare/cyber-gpu/C-216/LISTA-PROPUSA-20x768.txt`): lista R-4 a doua
(`LISTA-PROPUSA-R4-impreuna.txt`), cu `--mareste-16` → `--mareste-20` și `--adunare-fara-acc` pe ambele rânduri; rândul martorului I16 nu mai e
(nu se compară la bit 16 cu 20). 200 de pași, lotul nopții 6 × 4, faza pe simboluri, nimic scris în `punct.ck`.

Ordinea (a centrului): întâi candidatul de 5 ianuarie; apoi OS-ul scrie `--mareste-20` (cu zona de 1 MiB), „sigur” de la revizii pe acel
commit și pe această listă, apoi proba. Antrenarea adevărată peste 16 straturi rămâne cu „da”-ul lui Adrian (~3 ian).

## 5. Îndreptare (sesiunea 557, 30 dec 16:30, înaintea oricărei cifre de pe placă la 20; predarea `e25-revizie-motor` R73-2 / R73-3)

- **Lista de la §4 e ÎNLOCUITĂ**: `--adunare-fara-acc` stătea la mijlocul rândului, iar OS-ul îl primește doar ca ultimul cuvânt → ambele
  rânduri ar fi fost refuzate. Lista bună: `integration/cyber-universe/LISTA-PROPUSA-20x768-v2.txt` (630 o., `29342b8c…76517`), aceleași cuvinte.
- **Mărirea e 12 → 16 → 20**, nu „16 → 20”: pachetul are 12 straturi, iar 12 → 20 „printre” nu merge (T557-1). Calea (a): două măriri
  „printre” (T557-2, T557-3). P20-0…P20-7 rămân cum sunt. Detaliile: `docs/C-216_CANDIDAT_7cfb89d_REGULA.md` §2–§4.
