# C-216 (E) b — R-4 pe placă: verdictul după R4P / LP și de unde vin cei 17 MiB

Sesiunea Cyber-GPU 548, 29 dec 2026, 18:10– (ora României), în cloud, **FĂRĂ placă**. Ordinul: nota centrului la C-216 din 29 dec 18:00
(proba R-4, `cand-886f` = OS `579ea67`, lista `LISTA-R4-579ea67-rata-pe-pas.txt`, 17:28–17:46; rezultatul în hub
`rezultate/2026-12-29-workstation-r4/REZULTAT.md`; rapoartele `rezultate/os-automat/2026-12-29/ciclu-auto-20261229-1734*.txt` = I16,
`-1739.txt` = V-R4, `-1744.txt` = V-LN, citite de noi rând cu rând). Regula: `docs/C-216_R4_REFAC.md` §5 (R4P) și §7 (LP), scrisă înainte.

**Etichete:** MĂSURAT / SIMULARE / CALCUL / DEDUS, ca în restul documentelor.

## 1. Verdictul după regula scrisă înainte (MĂSURAT; regula nu se schimbă după cifre)

| # | Ce scrie în rapoarte | Regula | Verdict |
|---|---|---|---|
| R4P-1 | sumele RP-1 `b1e75b686157278d` / `e212f0c14e9f9797` la I16 și V-R4 | la bit | **DA** |
| R4P-2 | `liber dupa arena` I16 1.280, V-R4 **1.837 = +557** | martor + 540 ± 2 | **NU** (în afara benzii, în partea bună) |
| R4P-3 | 200 / 200, 0 săriți, 0 refaceri noi ale pazei, `punct.ck` 117.064 `20a67755…` la ambele capete | DA | **DA** |
| R4P-4 (inf.) | pasul median 348,2 → 361,7 ms (+3,9 %) | ≤ +2 % | NU (informativ) |
| LP-1 | sumele RP-1 la V-LN = martorul | la bit | **DA** |
| LP-2 | V-LN **1.550 = +270** | martor + 270 ± 2 | **DA** |
| LP-3 | 200 / 200, 0 săriți, `punct.ck` neatins | DA | **DA** |
| LP-4 (inf.) | 348,2 → 358,1 ms (+2,8 %) | ≤ +2 % | NU (informativ) |

- **`--ln-comun` (LP) TRECE** la 16 × 768 (LP-1, LP-2 DA; LP-3 DA).
- **`--act-comun` (R4P) NU TRECE pe această probă:** R4P-1 DA, dar R4P-2 NU — regula cerea +540 ± 2, placa a dat +557. Banda era strânsă
  tocmai ca să prindă o memorie pe care n-o înțelegem; regula nu se schimbă după cifră, deci verdictul e NU, chiar dacă e în partea bună.
  §2 lămurește de unde vin cei 17 MiB; §4 propune regula unei probe noi, scrisă acum, înaintea ei.

## 2. De unde vin cei 17 MiB — ce scrie în rapoarte și ipoteza (predicțiile, scrise ÎNAINTEA testului T548)

**Ce am găsit în rapoarte (MĂSURAT, rând cu rând):** rândul economiei din V-R4 spune `act comun: DA, -540,0 MiB, refaceri 15 … 566234880 octeti`
(arena, exact cât am prezis), iar „VRAM liber inainte” al zonei pe 8 biți e 1.722 → 2.263 (+541) — deci arena a dat doar +540. Diferența e în
**zonele lanțului**: rândul „zonele comune” are 452.668 KiB la I16 și V-LN, dar **435.388 KiB** la V-R4 (−17.280 KiB = −16,875 MiB). Dintre zone,
singura care se schimbă e **zona `-pmax`** (maximele făcute de producători): I16 **19.592 KiB, 32 de producători / 32 de perechi**; V-R4
**2.312 KiB, 17 / 17**; V-LN 19.592, 32 / 32. Celelalte (q8 235 MiB, `-wq` 10.372, `-wqa` 19.544, `-cst` 34.688, capul f16 96 MiB) sunt la fel.

**Ipoteza (din cod, `q8_train::Plan::producer_of`):** un producător `-pmax` e bun pentru matricea `m` citită de o pereche dX / dW doar dacă e
**ultimul** produs care scrie `m` înaintea perechii și nimeni n-o mai scrie până la ea. Cu `act` comun, `inainte:fc+gelu` al stratului l scrie
`act` (producătorul lui X pentru perechea `proj` a stratului l), dar straturile l + 1 … 15 îl rescriu, iar la întoarcere îl reface `gelu_tr`
(care nu e un produs cu coadă `_pm`). Deci biblioteca, corect, **nu mai mută** pe producător maximele lui X pentru `proj` la straturile 0 … 14:
perechile lor rămân pe `q8_wmax` întreg (calculează maximele din `act`-ul refăcut, aceiași biți). Zona `-pmax` are o regiune pe strat pentru X-ul
lui `proj` (trăiește de la drumul înainte la cel înapoi) și una comună pentru dY-ul lui `fc`: 16 + 1 = 17 regiuni → 1 + 1 = 2 regiuni.
15 regiuni × 1.179.648 B (= 4 · `pm_floats(3.072, 3.072)`) = **17.694.720 B = 17.280 KiB**. Același lucru face și pasul ceva mai lent decât
am socotit: cele 15 perechi `proj` fac iar `q8_wmax` pe tot `act`-ul (36 MiB citiți) — de aici o parte din +3,9 % față de +2,8 % la LN.

**T548 (CALCUL, nou: `crates/nvidia-ga104/tests/calc_c216_r4_verdict.rs`)** — planul de 16 × 768, lot 6, lanțul nopții împachetat ca la T542
(`-wq -wqa -cst -pmax`), fără, cu `act`, cu LN și cu ambele:

| # | Ce | Regula (DA dacă) | Predicția |
|---|---|---|---|
| V-1 | arena | mai mică cu **566.234.880 B** (act), **283.123.200 B** (LN), **849.358.080 B** (ambele) — cifrele rândurilor OS | DA, 95 % |
| V-2 | zona `-pmax`: perechi și regiuni | martor **32 / 17**; act **17 / 2**; LN **32 / 17**; ambele **17 / 2**; `region_bytes` = 1.179.648 la toate | DA, 80 % |
| V-3 | octeții zonei `-pmax` | martor − act = **17.694.720 B** exact (= 19.592 − 2.312 KiB din rapoarte); LN = martor; ambele = act | DA, 80 % |
| V-4 | cine pleacă | producătorii pierduți = exact cele 15 `inainte:fc+gelu` (X-ul lui `proj`) ale straturilor 0 … 14; rămân X-ul lui `proj` al stratului 15 și toți cei 16 producători ai dY-ului lui `fc` | DA, 75 % |
| V-5 | perechile `-wqa` | **64** la toate patru (rândul OS: 64 la I16 și V-R4) | DA, 85 % |

## 3. Rezultatul T548 (după rulare; predicțiile de la §2 neschimbate)

(se completează după rulare)

## 4. Ce urmează pe placă — regula probei noi (scrisă ACUM, înaintea oricărei cifre; nu se schimbă după)

(se completează în aceeași sesiune, înaintea predării, după §3)
