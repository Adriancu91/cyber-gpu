# C-210 — proba ZERO-ACC (`cand-857i`, OS `7ebab60`, P6-639): VERDICTUL față de predicție

Sesiunea 532 (28 dec 2026, ~00:10 ora României, cloud, fără placă). Proba pornită de centru la 27 dec 22:49 (`DECIZII.md`,
„PROBA ZERO-ACC (A2)”), rândul probei GC neschimbat (lista 304 B, sha256 `4325c7b4…299c`). **Martorul** = proba GC
(`cand-857g`, OS `a9819f2`, 27 dec 11:44–12:44).

**Cifrele de pe placă** (MĂSURAT, RTX 3070 Ti, prin OS; raportul trimis automat, citit de noi rând cu rând):
proba `rezultate/os-automat/2026-12-27/ciclu-auto-20261227-2354.txt` (banc: OS commit `7ebab6057b7e…`),
martorul `rezultate/os-automat/2026-12-27/ciclu-auto-20261227-1244.txt` (banc: OS commit `a9819f24b23f…`).
Biblioteca la amândouă: `cyber-gpu 367721c`.

**Predicția și regula** au fost scrise înainte, în sesiunea 525 (`docs/C-210_ZERO_ACC.md`, nota OS
`integration/cyber-universe/C-210_zero_acc.md`, commit `c849731`); reperul ZQ-3 al martorului scris în 528
(`docs/C-210_GC_VERDICT.md` §3), tot înaintea probei. Nimic din ele nu se schimbă aici.

## 1. Verdictul ZQ-1 … ZQ-3 (regula: TRECE doar cu ZQ-1 și ZQ-2 DA; ZQ-3 informativ)

| # | Predicția (prob.) | Ce a ieșit pe placă (rândul din raport) | Verdict |
|---|---|---|---|
| ZQ-1 | pierderile și normele tuturor pașilor la bit cu martorul (95 %) | `compara_pas_lung.py` (martor 1244, proba 2354, `--de-la 88001`): **91 de rânduri comune (88.100…97.100), 91 identice, 0 diferite → `IDENTICE`** (la a șasea zecimală, cum scrie OS-ul). Pasul 90.290: aceleași 3 refaceri 16.384 → 8.192 → 4.096 → 2.048, pierderea `2.7153902` la toate, aceleași locuri nefinite (`straturi.1.atentie.in_proj_bias` 128 NaN / 1 −inf; `straturi.0…` 1.422 NaN, 20 +inf, 18 −inf); urcările după 90.539 / 90.789 / 91.039 la fel; cele 9 rânduri `pasul N: pierderea …, norma …` identice | **DA** |
| ZQ-2 | la pasul 1, `pregatit aici` < 1 s (față de ~66 s) (85 %) | proba: `procesorul in pasul 1 (us): pregatit aici 46001` = **0,046 s**; martorul: `pregatit aici 65934569` = 65,93 s. Pasul 1 e acum ca ceilalți (pașii 2…1.700: 36,9–46,2 ms) | **DA** |
| ZQ-3 (inf.) | `cuvinte VRAM negolite` ≤ 1.000 (80 %) | proba: **`10 la inceputul pasilor`**; martorul: `98032138` | **DA** |

**TRECE: ZQ-1 și ZQ-2 DA; ZQ-3 DA. 3 / 3 DA, 0 NU, 0 NEDECIS.**

Rândul nou din OS (P6-639), cum l-a cerut revizia: `zona acc a adunarii (373 MiB) = 0 din urcarea arenei, fara a doua scriere
prin fereastra VRAM (P6-639, ZERO-ACC)`. Siguranța discului: `--nefinit-unde: puncte de control scrise in aceasta rulare: 0`,
pornire din `deoparte/punct-513-pas88000.ck` (sha256 `e01eb2b4…`, aceeași ca la martor).

## 2. Ce mai spune aceeași rulare (informativ, nu schimbă verdictul)
- **Câștigul se vede în numărul de pași:** în aceeași oră (`ore-max 1`), proba a ajuns la **97.325**, martorul la 97.119:
  **+206 pași**. La ~0,341 s pe pas întreg (rândurile 89.000…91.000: 337–343 ms) înseamnă ~70 s — cât cele ~66 s scoase
  din pasul 1 (+ zgomotul tăieturii orei). CALCUL pe cifre MĂSURATE.
- Pasul în regim: neschimbat (placa ~271,3 ms, 4 trimiteri; nimic nou pentru placă în pas).
- Al doilea `antrenare punct-513` nu a rulat (R40-3, `ore-max` taie rândul) — suma lui `punct.ck` de după probă se citește la
  lista următoare, ca la proba GC.

## 3. Ce înseamnă
Scrierea a doua a zerourilor în `acc` (~66 s la 12 straturi, ~85 s la 16) poate lipsi pe drumul #513 cu adunare: aceleași
numere, pornirea cu ~1 minut mai scurtă. Partea bibliotecii rămâne cea din 525 (nimic de schimbat; cu lungimea < `ctx` fără
`--zone-comune`, `acc` = 0 rămâne necesar — aici zona e 0 din urcarea arenei, verificat de OS). Hotărârea de a o face implicită
e a OS-ului / centrului (un singur lucru nou pe Release).
