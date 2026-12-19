# C-198 pasul 3.8: verdictul fiecărei nopți în OS (registrul celor 7)

Un rând pe noapte, cu regula din `C-201_P3_K1_REGULA.md` §3 (15 dec 2026), **neschimbată**. Citirea: `c201_k1::with_rows_file` + `c201_k1::judge`.
Cifrele sunt MĂSURATE pe RTX 3070 Ti prin OS; judecata e CALCUL pe gazdă. Nimic nou pentru placă. Nota la română o judecă centrul, nu regula noastră.

## 1. Registrul

| Noaptea | Ce a rulat | N1 căldura | N2 memoria | N3 erorile | R-S1 heap | R-S2 viteza | R-S3 puterea | Verdict |
|---|---|---|---|---|---|---|---|---|
| 1 (1.7, 17 dec, `cand-739c`) | 66 480 de pași, la buget | DA, 67 °C | DA | DA | DA, +1 MiB | DA, 998 ‰ | DA, ~281 W | **bună** (`C-201_1.7_VERDICT.md`) |
| 2 (18 dec 15:39, `cand-752b`) | 66 474 de pași, la buget | DA, 68 °C | DA | DA | DA, +1 MiB | DA, 997 ‰ | DA, 282 W | **bună** (§2) |
| 3 (18 dec 22:43, `cand-752b`) | 66 544 de pași, la buget | DA, 66 °C | DA | DA | DA, +1 MiB | DA, 998 ‰ | DA, 279 W | **bună** (§4) |
| 4 (19 dec 04:49, `cand-752b`) | 66 472 de pași, la buget | DA, 68 °C | DA | DA | DA, +1 MiB | DA, 1 000 ‰ | DA, 280 W | **bună** (§5) |

**Cu verdict: 4 din 7. Bune: 4.**

## 2. Noaptea 2 (sesiunea 472, T488)

Sursele, din hub `rezultate/os-automat/2026-12-18/`: `raport-20261218-1539.txt` (SHA-256 `4941d140…f708`) și fișierul mic scris singur de OS,
`ciclu-auto-20261218-2115-procesorul-513.txt` (P6-534, SHA-256 `5f651669…b313`). OS `950c6d1`, rev Cyber-GPU `e475dbb`.

| | Primul sfert (11–16 618) | Al doilea | Al treilea | Ultimul sfert (49 857–66 474) |
|---|---|---|---|---|
| pasul întreg, mediana (µs) | 273 736 | 273 595 | 273 246 | **273 095** |
| pregătirea pasului următor (µs) | 53 130 | 53 068 | 53 895 | 54 183 |
| așteptarea plăcii (µs) | 198 324 | 198 390 | 197 284 | 196 774 |

- **R-S2: DA**, 997 ‰ (pragul 1 100). D1–D3: fără obiect.
- **R-S3: DA.** Rularea a pornit la 15:43:30; citirea din hub de la 17:45 nu are puterea, deci prima de după 2 h e cea de la 18:16: 281 990 mW.
- **Raportul e tăiat la mijloc și acum** (80 632 de octeți), dar fișierul mic are toate cele 675 de rânduri. **Predicția „R-S2 iese DA sau NU, nu
  NEDECIS” (95 %, sesiunea 470): împlinită.** Predarea P6-534 se închide.
- E și prima noapte cu rev-ul `e475dbb` pe placă (doar drumul obișnuit; loturile pe bucăți, 1.9, nu au rulat). Față de noaptea 1 pasul e la fel
  (273 095 față de 273 102 µs în ultimul sfert).
- Nota la română, după centru: 1,2678 ≤ 1,2818.

## 3. Predicțiile pentru nopțile 3–7

Scrise pe 19 dec 2026, în sesiunea 472. **Noaptea 3 rula deja** (pornită 18 dec 22:43, `cand-752b`); din ea văzusem doar citirea live de la 23:47:
65,8 °C, 280 W. Niciun pas, nicio viteză. Sunt valabile cât timp lista și rev-ul rămân cele ale nopții 2; regula rămâne cea din §3 a documentului K1.

| | Pentru fiecare noapte |
|---|---|
| N1 DA, cel mult 72 °C | 95 % |
| N2 DA | 95 % |
| N3 DA (la bugetul rețetei, fără blocaj) | 90 % |
| R-S1 DA | 95 % |
| R-S2 DA, între 990 și 1 010 ‰ | 93 % |
| R-S3 DA (dacă există o citire a puterii după 2 h) | 95 % |
| pașii: 66 300–66 650 | 88 % |
| mediana pasului în ultimul sfert: 272 500–274 000 µs | 90 % |

Pentru toate cele cinci la rând „bune”: 55 %. Un NU la oricare = rândul care l-a dat merge la OS și la centru; noaptea are verdict, dar nu e bună.

## 4. Noaptea 3 (sesiunea 473, T489)

Sursele, din hub `rezultate/os-automat/`: `2026-12-18/raport-20261218-2243.txt` (SHA-256 `cc3ee6ba…85a2`) și fișierul mic scris singur de OS,
`2026-12-19/ciclu-auto-20261219-0420-procesorul-513.txt` (SHA-256 `d441a0d2…f24a`, toate cele 676 de rânduri). OS `950c6d1`, rev Cyber-GPU `e475dbb`.

| | Primul sfert (11–16 636) | Al doilea | Al treilea | Ultimul sfert (49 909–66 544) |
|---|---|---|---|---|
| pasul întreg, mediana (µs) | 273 429 | 273 040 | 273 058 | **273 023** |
| pregătirea pasului următor (µs) | 53 421 | 52 031 | 51 486 | 51 242 |
| așteptarea plăcii (µs) | 197 812 | 198 926 | 199 514 | 199 587 |

- **R-S2: DA**, 998 ‰ (pragul 1 100). D1–D3: fără obiect.
- **R-S3: DA.** Rularea a pornit la 22:48:29; prima citire a puterii din hub după 2 h e cea de la 00:50: 279 245 mW.
- **Predicțiile din §3, față de cifre:** toate cele opt împlinite (66 °C ≤ 72; 66 544 în 66 300–66 650; 273 023 µs în 272 500–274 000; 998 ‰ în
  990–1 010). Nu se schimbă nimic la ele; rămân valabile pentru nopțile 4–7.
- **Noaptea 4** (pornită 19 dec 04:48) are lista combinată: întâi nota română a nopții 3 pe procesor, apoi antrenarea. Regula noastră judecă doar
  antrenarea; ora de la care se numără cele 2 h (R-S3) e pornirea antrenării, nu a listei. Nota nopții 3 o judecă centrul.

## 5. Noaptea 4 (sesiunea 474, T490)

Sursele, din hub `rezultate/os-automat/2026-12-19/`: `raport-20261219-0449.txt` (SHA-256 `66ccc041…3d9e`) și fișierul mic scris singur de OS,
`ciclu-auto-20261219-1105-procesorul-513.txt` (SHA-256 `e1f96ea9…974c`, toate cele 675 de rânduri). OS `950c6d1`, rev Cyber-GPU `e475dbb`.

| | Primul sfert (11–16 618) | Al doilea | Al treilea | Ultimul sfert (49 855–66 472) |
|---|---|---|---|---|
| pasul întreg, mediana (µs) | 273 372 | 273 335 | 273 547 | **273 560** |
| pregătirea pasului următor (µs) | 52 316 | 51 270 | 51 578 | 51 691 |
| așteptarea plăcii (µs) | 198 638 | 199 880 | 199 723 | 199 789 |

- **R-S2: DA**, 1 000 ‰ (pragul 1 100). D1–D3: fără obiect.
- **R-S3: DA.** Antrenarea a pornit la 05:29:52 (lista, la 04:49); prima citire a puterii din hub după 2 h de antrenare e cea de la 07:33: 280 067 mW
  (ramura `os/live`, commit `8cd5ab82b`).
- **Prima noapte cu lista combinată** (nota română a nopții 3 pe procesor, ~40 de minute, apoi antrenarea): 7 rânduri rulate, 0 refuzate. Nota dinainte nu
  a schimbat nimic din ce judecăm; heap-ul pornește tot de la 2 400 MiB și ajunge la 353 MiB.
- **Predicțiile din §3, față de cifre:** toate cele opt împlinite (68 °C ≤ 72; 66 472 în 66 300–66 650; 273 560 µs în 272 500–274 000; 1 000 ‰ în
  990–1 010). Nu se schimbă nimic la ele; rămân valabile pentru nopțile 5–7.
- Nota la română a nopții 4 vine la începutul nopții 5 și o judecă centrul (nota nopții 3, după centru: 1,2679 ≤ 1,2818).
