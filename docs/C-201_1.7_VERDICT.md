# C-201 punctul 3 — verdictul pe noaptea K1 (pasul 1.7, 17 dec 2026)

Sesiunea 470 (18 dec 2026, 00:05–, cloud, fără placă). Regula: `C-201_P3_K1_REGULA.md` §3, scrisă pe 15 dec, neschimbată. Citirea:
`c201_k1::judge`, T486 (CALCUL pe rânduri MĂSURATE). Raportul: hub `rezultate/os-automat/2026-12-17/raport-20261217-1703.txt` (SHA-256
`754b2b1d…c0d1`); `cand-739c`, OS `7edb295`, rev `5cfb7fa`. Nimic nou pentru placă. **Completare, sesiunea 471 (§6): rândurile lipsă au venit, R-S2 = DA; toate răspunsurile nopții sunt DA.**

## 1. Verdictul

| Regula | Cifra (MĂSURAT) | Verdict | Predicția (15 dec) |
|---|---|---|---|
| **N1** căldura | cel mult 67 °C, nicio oprire | **DA** | DA 90 %, ≤ 72 °C: împlinită |
| **N2** memoria | arena lot 6; 0 greutăți care nu sunt numere; heap 352 → 353 MiB | **DA** | DA 80 %: împlinită |
| **N3** erorile plăcii | oprită la bugetul rețetei, 66 480 din 66 480, `TRECE`, lanțul întreg trecut | **DA** | DA 75 %: împlinită |
| **R-S1** heap-ul | 2 400 → 353 MiB pe toată rularea (§2); +1 MiB între pașii 2 000 și 66 480 | **DA** | DA 85 %: împlinită |
| **R-S2** viteza | rândurile ultimului sfert lipsesc din raportul din hub (§3) | **NEDECIS** | DA 75 %: nejudecată |
| **R-S3** puterea după 2 h | ~281 W la 19:11, prima citire din hub (pragul 250 W) | **DA** | DA 80 %: împlinită |
| **D1–D3** | se întreabă doar după R-S2 = NU | **NEDECIS** | — |
| pașii în buget | 66 480 | — | 62 000–69 000 (70 %): împlinită |

- **Pentru 3.8:** N1, N2, N3 au fiecare răspuns → **prima noapte care intră în numărătoarea celor 7 (1 din 7)**, și e una bună.
- **Nota la română** (1,2666 ≤ 1,2818) a judecat-o centrul; nu e o regulă a noastră.
- OS-ul a ajuns la `REZULTAT` (predicția din 17 dec, 85 %: împlinită). Blocajul de la capătul lui 1.6 nu s-a repetat.

## 2. R-S1: de ce scrie 2 400 → 353 MiB

Heap-ul de dinainte de pași cuprinde blocuri mari eliberate apoi (ce anume: neștiut din raport), deci rândul acesta nu poate arăta o creștere
mică. De aceea trec alături și rândurile `pe parcurs`, forma în care a fost scrisă întâi regula: +1 MiB în 64 480 de pași (pragul: ~31 MiB).

## 3. R-S2: de ce nu pot spune DA

OS-ul păstrează din ieșirea unui program primii 768 KiB și ultimii 256 KiB. La o noapte întreagă mijlocul lipsește, iar din cele 675 de rânduri
`procesorul in pasul` au rămas doar cele până la pasul **22 100**. Copia separată (`…-2240-randuri-513.txt`) e și ea tăiată în hub, cu
681 866 de octeți lipsă chiar în locul acela. Întreagă e pe stick (1 664 619 octeți).

**Găsit la noi:** citirea automată lua „ultimul sfert” din rândurile rămase (pașii 16 576–22 100) și răspundea **DA**. Era un DA fals ca dovadă,
chiar dacă viteza a fost probabil bună. Reparat: `c197_scurgere::rows_cut` compară ultimul rând cu pașii rulării; dacă lipsesc, R-S2 și D1–D3
sunt NEDECIS. Verdictele vechi nu se schimbă (T467, T468, T470–T472, T474, T476–T484 trec la fel).

**Informativ (nu decide):** pe rândurile `pe parcurs`, pasul mediu e 273 500 µs la a doua fereastră și 273 052 µs la ultima = **998 ‰**; cea mai
lentă dintre ultimele 33 are 273 649 µs. Prima fereastră (306 429 µs) e mai lentă, ca la 1.6. Nimic nu arată o încetinire.

**Predicție scrisă înaintea rândurilor care lipsesc** (primul sfert, pașii 11–16 620, e deja citit: pasul 273 580 µs, pregătirea 52 521 µs):

| | Predicția |
|---|---|
| R-S2 DA | 98 % |
| ultimul sfert: pasul între 272 000 și 275 000 µs | 93 % |
| pregătirea, ultimul sfert ≤ 105 % din primul | 92 % |

## 4. Jurnalul plăcii: o predicție a mea greșită

Am scris pe 17 dec: „6 × 4, orice număr de pași: jurnalul ≤ 2 MB” (90 %). **Are 5 006 480 de octeți: greșit.** Reparația însăși merge (fără ea ar fi
avut ~729 MB, CALCUL), dar jurnalul crește cu **timpul**: la fiecare punct de control (34) și la fiecare cerere de viteză reînnoită (una la
480 s, ~41) se scrie tot ce ținea OS-ul în memorie, ~850 de rânduri, adică ~56 KB de fiecare dată (DEDUS din grupurile de rânduri ale jurnalului
565). Proba de 400 de pași nu avea niciuna. CALCUL: ~0,75 MB pe oră, deci ~9 MB la 608 min. Nu cer nicio schimbare: pe stick ajunge oricum
o copie scurtă (1 310 790 octeți).

## 5. Ce cer

1. **Centrul:** din `D:\raport\ciclu-auto-20261217-2240-randuri-513.txt`, doar rândurile `procesorul in pas`, într-un fișier în `rezultate/`. Comanda
   (PowerShell): `Select-String -Path D:\raport\ciclu-auto-20261217-2240-randuri-513.txt -Pattern 'procesorul in pas' | % Line | Set-Content procesorul-1.7.txt -Encoding utf8`.
   Dau R-S2 fără altă rulare. Fișierul de pe stick să nu se piardă până atunci.
2. **OS-ul:** nota `integration/cyber-universe/C-201_1.7_randurile_taiate.md`, înaintea următoarei nopți.

## 6. Completare (sesiunea 471, 18 dec 2026): R-S2 = DA

Centrul a copiat rândurile de pe stick: hub `rezultate/os-automat/2026-12-17/procesorul-1.7.txt` (SHA-256 `774fb1b2…2180`), toate cele 675 (pașii 1–10,
fiecare al 100-lea și 66 480; niciunul lipsă). Cele care erau deja în raport sunt identice, deci e aceeași rulare. Regula: cea din 15 dec, neschimbată.
Citirea: `c201_k1::with_rows_file` + `judge`, T487 (CALCUL pe rânduri MĂSURATE).

| | Primul sfert (11–16 620) | Al doilea | Al treilea | Ultimul sfert (49 861–66 480) |
|---|---|---|---|---|
| pasul întreg, mediana (µs) | 273 580 | 273 545 | 273 239 | **273 102** |
| pregătirea pasului următor (µs) | 52 521 | 51 823 | 51 279 | 50 663 |
| așteptarea plăcii (µs) | 198 847 | 199 544 | 199 842 | 200 272 |

- **R-S2: DA** — ultimul sfert are **998 ‰** din primul (pragul: 1 100 ‰). Pasul nu s-a lungit deloc în 5 ore.
- **D1–D3: fără obiect** (se întreabă doar după R-S2 = NU). `K1Verdict::good()` = da: N1, N2, N3, R-S1, R-S2, R-S3 toate DA.
- **Predicțiile din §3, toate împlinite:** R-S2 DA (98 %); ultimul sfert între 272 000 și 275 000 µs (93 %); pregătirea ≤ 105 % (92 %; a ieșit 96 %).
  Și cele din 15 dec: R-S2 DA (75 %), D1–D3 fără obiect (75 %).
- **Informativ (nu decide):** cele 33 de puncte de control (la 2 000 de pași) țin în total 1 590 s, ~48 s fiecare. Ceasul rețetei nu le numără, dar
  noaptea se lungește cu ~26 de minute. Durata unei scrieri era știută (~46 s pe 12 dec); nu cer nicio schimbare.

Fișierul de pe stick nu-mi mai trebuie. Pentru nopțile următoare, OS-ul trimite singur rândurile (P6-534, `0a74f25`); verdictul se dă cu aceeași
`with_rows_file`, care refuză un fișier din altă rulare și rămâne NEDECIS dacă și el e tăiat.
