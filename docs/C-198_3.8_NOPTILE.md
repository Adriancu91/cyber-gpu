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
| 5 (19 dec 12:14, `cand-752b`) | 66 458 de pași, la buget | DA, 67 °C | DA | DA | DA, +1 MiB | DA, 998 ‰ | DA, 282 W | **bună** (§6) |
| 6 (19 dec 19:29, `cand-766a`, din coada hub-ului, Q-3) | 66 444 de pași, la buget | DA, 67 °C | DA | DA | DA, +1 MiB | DA, 999 ‰ | DA, 280 W | **bună** (§8) |
| 7 (20 dec 01:54, `cand-766a`, din coada hub-ului, Q-4) | 66 490 de pași, la buget | DA, 67 °C | DA | DA | DA, +1 MiB | DA, 999 ‰ | DA, 279 W | **bună** (§9) |

**Cu verdict: 7 din 7. Bune: 7.** Ținta pasului 3.8 din `PLAN-OS.md` („7 nopți cu verdict”) e atinsă. Nu e poarta 3.10 (7 zile la rând fără Windows).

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

## 6. Noaptea 5 (sesiunea 475, T491)

Sursele, din hub `rezultate/os-automat/2026-12-19/`: `raport-20261219-1214.txt` (SHA-256 `499c9da7…e271`) și fișierul mic scris singur de OS,
`ciclu-auto-20261219-1831-procesorul-513.txt` (SHA-256 `4f62bfe0…9b7e`, toate cele 675 de rânduri). OS `950c6d1`, rev Cyber-GPU `e475dbb`.

| | Primul sfert (11–16 614) | Al doilea | Al treilea | Ultimul sfert (49 845–66 458) |
|---|---|---|---|---|
| pasul întreg, mediana (µs) | 273 630 | 273 605 | 273 615 | **273 108** |
| pregătirea pasului următor (µs) | 53 156 | 52 521 | 52 853 | 52 574 |
| așteptarea plăcii (µs) | 198 199 | 198 895 | 198 356 | 198 361 |

- **R-S2: DA**, 998 ‰ (pragul 1 100). D1–D3: fără obiect.
- **R-S3: DA.** Antrenarea a pornit la 12:55:25 (lista, la 12:14); prima citire a puterii din hub după 2 h de antrenare e cea de la 14:55: 281 674 mW
  (ramura `os/live`, commit `0c14d7ea7`). E la doar câteva secunde peste 2 h; următoarea, de la 15:06 (281 243 mW), dă același răspuns.
- Lista combinată: 7 rânduri rulate, 0 refuzate; heap-ul pornește de la 2 400 MiB și ajunge la 353 MiB, ca la noaptea 4.
- **Predicțiile din §3, față de cifre:** toate cele opt împlinite (67 °C ≤ 72; 66 458 în 66 300–66 650; 273 108 µs în 272 500–274 000; 998 ‰ în
  990–1 010).
- Nota la română a nopții 4, după centru: 1,2666 ≤ 1,2818. Nota nopții 5 vine la începutul nopții 6 și o judecă centrul.

## 7. Nopțile 6 și 7: alt candidat, aceeași regulă

Scris pe 19 dec 2026, în sesiunea 475. Nopțile 6 și 7 merg din coada hub-ului (Q-3, Q-4), pe `cand-766a` (OS `cc2afbf`), nu pe `cand-752b`. Citit în codul
OS: rev-ul Cyber-GPU e același, `e475dbb`. **Noaptea 6 rula deja** (pornită 19:29); din ea văzusem doar starea live de la 20:56: fără erori, fără pas, fără
viteză, fără temperatură. Regula din 15 dec nu se schimbă.

- **Noaptea 6:** predicțiile din §3 rămân toate, cu aceleași benzi.
- **Noaptea 7:** aceleași benzi. E prima dată când două antrenări lungi se fac într-o singură pornire, deci N2, N3 și R-S1 scad la 88 %, 80 % și 90 %.
  Informativ, nu regulă: heap-ul înainte de pași, 2 400 MiB ± 20 (85 %); mai mult ar însemna memorie rămasă de la noaptea 6.
- Cele 2 h din R-S3 se numără și acum de la pornirea antrenării fiecărei nopți, nu de la pornirea cozii.
- O noapte trecută `ESUAT` în coadă nu se numără.

## 8. Noaptea 6 (sesiunea 476, T492)

Prima noapte pornită din coada hub-ului (Q-3), pe `cand-766a` (OS `cc2afbf`, rev Cyber-GPU `e475dbb`). Sursele, din hub `rezultate/os-automat/2026-12-20/`:
- `ciclu-20261220-0148.txt` (raportul listei, SHA-256 `9c26cff2…cc30`): **tăiat la 400 KiB**, pe la pasul 30 300, fără rezumatul căldurii și fără rezultat.
  Din el vin rândurile `pe parcurs` și capătul listei (7 rulate, 0 refuzate);
- `ciclu-auto-20261220-0147.txt` (raportul propriu al probei, SHA-256 `2053590f…a11e`): are tot finalul; de aici vin celelalte rânduri judecate;
- `ciclu-auto-20261220-0147-procesorul-513.txt` (fișierul mic, SHA-256 `20a3a9f6…8ad2`, toate cele 675 de rânduri).

Că cele două rapoarte sunt ale aceleiași rulări se verifică în T492: același ultim pas, același număr de scrieri (5 860 249) și aceeași durată a lanțului.

| | Primul sfert (11–16 611) | Al doilea | Al treilea | Ultimul sfert (49 834–66 444) |
|---|---|---|---|---|
| pasul întreg, mediana (µs) | 273 574 | 273 577 | 273 536 | **273 554** |
| pregătirea pasului următor (µs) | 53 597 | 53 591 | 53 147 | 52 631 |
| așteptarea plăcii (µs) | 197 514 | 197 574 | 198 117 | 198 419 |

- **R-S2: DA**, 999 ‰ (pragul 1 100). D1–D3: fără obiect.
- **R-S3: DA.** Antrenarea a pornit la 20:11:21 (lista, la 19:29); prima citire exactă a puterii din hub după 2 h de antrenare e cea de la 22:20: 280 174 mW
  (ramura `os/live`, commit `9d063782f`).
- Heap-ul pornește de la 2 416 MiB și ajunge la 369 MiB (la nopțile 4–5: 2 400 → 353); în timpul pașilor crește cu 1 MiB, ca înainte.
- **Predicțiile din §3 (păstrate în §7), față de cifre:** toate cele opt împlinite (67 °C ≤ 72; 66 444 în 66 300–66 650; 273 554 µs în 272 500–274 000;
  999 ‰ în 990–1 010).
- Nota la română a nopții 5, după centru: 1,2676 ≤ 1,2818. Nota nopții 6 vine la începutul nopții 7 (Q-4) și o judecă centrul.
- Predicțiile nopții 7 (§7) rămân neschimbate; ea rula deja (Q-4, pornită 20 dec 01:54), fără ca vreo cifră a ei să fie citită aici.

## 9. Noaptea 7 (sesiunea 477, T493)

A doua antrenare lungă la rând în aceeași pornire (Q-4), pe `cand-766a` (OS `cc2afbf`, rev Cyber-GPU `e475dbb`). Sursele, din hub
`rezultate/os-automat/2026-12-20/`, citite ca la noaptea 6:
- `ciclu-20261220-0813.txt` (raportul listei, tăiat la 400 KiB, SHA-256 `7317fe7f…cdd6`): rândurile `pe parcurs` și capătul listei (7 rulate, 0 refuzate);
- `ciclu-auto-20261220-0812.txt` (raportul propriu al probei, SHA-256 `f9a9ac94…319d`): finalul;
- `ciclu-auto-20261220-0812-procesorul-513.txt` (fișierul mic, SHA-256 `8dcb0866…71d1`, toate cele 675 de rânduri).

T493 verifică și aici că rapoartele sunt ale aceleiași rulări (același ultim pas, 5 864 297 de scrieri, aceeași durată a lanțului).

| | Primul sfert (11–16 622) | Al doilea | Al treilea | Ultimul sfert (49 869–66 490) |
|---|---|---|---|---|
| pasul întreg, mediana (µs) | 273 443 | 273 375 | 273 422 | **273 295** |
| pregătirea pasului următor (µs) | 53 007 | 53 802 | 52 443 | 52 003 |
| așteptarea plăcii (µs) | 197 999 | 197 137 | 198 666 | 199 074 |

- **R-S2: DA**, 999 ‰ (pragul 1 100). D1–D3: fără obiect.
- **R-S3: DA.** Antrenarea a pornit la 02:35:59 (lista, la 01:54); prima citire a puterii din hub după 2 h de antrenare e cea de la 04:40: 279 151 mW
  (ramura `os/live`, commit `8ad696c7d`).
- **Predicțiile din §3 și §7, față de cifre:** toate cele opt împlinite (67 °C ≤ 72; 66 490 în 66 300–66 650; 273 295 µs în 272 500–274 000; 999 ‰ în
  990–1 010). Și cea informativă: heap-ul înainte de pași, 2 416 MiB (2 400 ± 20), la fel ca la noaptea 6 → nu a rămas memorie de la ea.
- **Informativ, nu regulă — ce diferă la a doua antrenare din aceeași pornire:** lista liberă a OS-ului e mai fărâmițată: 1 364 de blocuri libere înainte de
  pași (noaptea 6: 32) și cel mult 74 de noduri parcurse pe pas în medie (noaptea 6: cel mult 10). Mediana rămâne 0 noduri pe pas, iar pasul nu e mai lent.
  Cauza nu e căutată. Sunt doar două antrenări măsurate într-o pornire; pentru mai multe la rând, cifra de urmărit e `blocuri libere` din raport.
- Nota la română, după centru: noaptea 6 = 1,2671 ≤ 1,2818. Nota nopții 7 e în raportul Q-5 (`ciclu-20261220-0900.txt`: 1,2683) și o judecă centrul.
