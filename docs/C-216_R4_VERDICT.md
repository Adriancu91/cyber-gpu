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

Testul: `cargo test --release -p nvidia-ga104 --test calc_c216_r4_verdict -- --nocapture` (CALCUL, ~0,01 s; PASS — fixează cifrele de mai jos).

| # | Cifra | Verdict |
|---|---|---|
| V-1 | arena 16 × 768 lot 6: act **−566.234.880 B**, LN **−283.123.200 B**, ambele **−849.358.080 B** (= rândurile OS `566234880` / `283123200 octeti`) | **DA** |
| V-2 | `-pmax`: martor **32 perechi / 17 regiuni**, act **17 / 2**, LN **32 / 17**, ambele **17 / 2**; `region_bytes` 1.179.648 la toate | **DA** |
| V-3 | martor − act = **17.696.512 B** (17.281,75 KiB), nu 17.694.720: pe lângă cele 15 regiuni pleacă și 15 tabele de 128 B ale perechilor (32 → 17 tabele, partea de după ele aliniată la 256: 4.096 → 2.304 B = 1.792 B). Rapoartele: 19.592 − 2.312 = 17.280 KiB (KiB-ii OS-ului ai zonei mapate). LN = martor, ambele = act | **NU** (regula cerea „exact” și n-am numărat tabelele; cauza e aceeași) |
| V-4 | pleacă exact producătorii `inainte:fc+gelu` (X-ul lui `proj`) ai straturilor **0 … 14**; rămân al stratului 15 și toți **16** `inapoi:proj-dX+gelu` (dY-ul lui `fc`); 17 în total, toți dintre cei 32 | **DA** |
| V-5 | perechile `-wqa`: **64** la toate patru (zona lor 20.013.056 B, la fel) | **DA** |

Predicțiile: **4 / 5** (V-3 NU, din socoteala noastră, nu din placă). Pragurile nu s-au schimbat.

**Ce înseamnă (în cuvinte simple):** cei 17 MiB în plus sunt reali și știm de unde vin. Când `act` e într-un singur loc pentru toate straturile,
maximele lui pe care le făcea „din mers” programul `fc+gelu` nu mai sunt bune la întoarcere (între timp locul a fost scris de alte straturi),
așa că biblioteca nu le mai păstrează: 15 zone mici de câte 1,125 MiB rămân libere, iar maximele se fac din nou la întoarcere, din `act`-ul
refăcut — aceiași biți (probat pe placă: sumele egale). E și o parte din de ce `act` costă +3,9 % la pas, față de +2,8 % la LN. Regula probei
noastre număra doar arena, nu și zonele lanțului — greșeala e a noastră; pentru proba următoare le numărăm pe amândouă (§4).

## 4. Ce urmează pe placă — regula probei noi (scrisă ACUM, înaintea oricărei cifre; nu se schimbă după)

**Propunerea (rândul: centrul; nimic nou pentru placă — aceleași programe și opțiuni ca pe `cand-886f`):** aceeași listă ca la 29 dec
(`LISTA-R4-579ea67-rata-pe-pas.txt`), cu rândurile: **I16** (martorul, neschimbat), **V-R4** (`--act-comun`, neschimbat) și **V-R4LN**
(`--act-comun --ln-comun` împreună, rând nou). Lista propusă: `integrare/cyber-gpu/C-216/LISTA-PROPUSA-R4-impreuna.txt` (în hub).
**De verificat de OS înainte:** că legarea P6-670 primește ambele opțiuni pe același rând (biblioteca: aceeași arenă în orice ordine, T542a / T543c).

| # | Ce | DA dacă | Predicția |
|---|---|---|---|
| R4P′-1 | V-R4: cele 200 de pierderi și norme (RP-1) | la bit cu martorul | DA, 90 % |
| R4P′-2 | V-R4: `liber dupa arena` | martor + **557 ± 2 MiB** (566.234.880 + 17.696.512 B = 556,88 MiB) | DA, 85 % |
| R4P′-3 | V-R4: rândul `-pmax` | **17 producători / 17 perechi**, zona **2.312 ± 8 KiB** (martorul: 32 / 32, 19.592 ± 8) | DA, 90 % |
| RL-1 | V-R4LN: RP-1 | la bit cu martorul (`b1e75b68…` / `e212f0c1…` dacă martorul le dă iar) | DA, 85 % |
| RL-2 | V-R4LN: `liber dupa arena` | martor + **827 ± 3 MiB** (849.358.080 + 17.696.512 B = 826,88 MiB) | DA, 80 % |
| RL-3 | V-R4LN: rândurile economiei | `act comun: DA, -540,0 MiB, refaceri 15` **și** `ln comun: DA, -270,0 MiB, refaceri 30`; `-pmax` 17 / 17, 2.312 ± 8 KiB | DA, 85 % |
| R4P′-4 / RL-4 | 200 / 200 numere, paza fără refaceri noi, `punct.ck` neatins | DA | DA, 90 % |
| RL-5 (inf.) | pasul median V-R4LN | martor + 23,4 ± 5 ms (+13,5 act + 9,9 LN, MĂSURATE la 29 dec) | DA, 60 % |

**`--act-comun` trece doar cu R4P′-1, R4P′-2, R4P′-3 DA; perechea împreună doar cu RL-1, RL-2, RL-3 DA.** Un NU la R4P′-4 / RL-4 = alarmă.
`--ln-comun` a trecut deja (§1) și nu se mai judecă pe această probă. Dacă centrul nu vrea o probă nouă: `--act-comun` rămâne NU TRECE
(nu intră în noapte și nu se socotește la 20 × 768); 20 × 768 la 6 × 4 se poate atunci doar cu „fără `acc`” + `--ln-comun` (+560, §5).

## 5. Tabelul cerut de centru: „fără `acc`” + R-4 împreună, cu costul măsurat (T548b, CALCUL pe cifrele MĂSURATE)

Poarta OS-ului pe faza pe simboluri (`model_mare::budget` cu R-8 + R-3 scoase din arenă, ca T539), la liberul MĂSURAT 7.474 MiB, rezerva 256;
„fără `acc`” = `acc` − tabelul simbolurilor (T539, MĂSURAT +434 la 16); R-4 din planurile bibliotecii (L − 1 straturi) + zona `-pmax` (T548).
Pasul: cel măsurat la 16 (348,2 ms) scalat cu modelul porții (DEDUS ± 15 %), plus costurile MĂSURATE la 16 pe strat refăcut și pe lanț
(act **0,225 ms**, LN **0,165 ms**; 15 straturi × 4 lanțuri), scalate cu (L − 1); „fără `acc`” −4,8 ms (MĂSURAT la 16) scalat cu greutățile.

| 6 × 4, faza pe simboluri | azi | fără `acc` | + `ln` | + `act` | + `act` + `ln` | pasul (DEDUS) azi → cu toate |
|---|---|---|---|---|---|---|
| **16 × 768** (noaptea) | +1.035 | +1.469 | +1.739 | +2.026 | **+2.296 INCAPE** | 348 (MĂSURAT) → **367** ms (+5,5 %) |
| **20 × 768** | −324 NU | +218 LA LIMITĂ | **+560 INCAPE** | +923 INCAPE | **+1.265 INCAPE** | 427 → **451** ms (+5,6 %) |
| 24 × 768 | −1.683 NU | −1.033 NU | −619 NU | −179 NU | +235 LA LIMITĂ | 506 → 535 ms |

- La 20 × 768 faza pe bucăți încape oricum (+2.848, T539); doar faza pe simboluri cerea economiile.
- **Ce deschide azi, după probele de pe placă:** „fără `acc`” (TRECE) + `--ln-comun` (TRECE) = **20 × 768 la 6 × 4, +560 MiB, INCAPE** — peste
  pragul de 512, dar la doar +48 de el; poarta socotește zonele DEDUS ± 10 % (~45 MiB la 20 de straturi), deci e o margine mică. Cu
  `--act-comun` (după proba din §4) marja urcă la **+1.265**, cu un pas DEDUS ~451 ms (vs ~427 fără refaceri, ~+5,6 %).
- Costul de viteză al refacerilor la 20 × 768: act ~+17 ms, LN ~+12,5 ms pe pas (DEDUS din cifrele MĂSURATE la 16, liniar în L − 1).
- 24 × 768 la 6 × 4 rămâne doar ca probă (LA LIMITĂ, +235); drumul la 24 e 3 × 8 (+1.483 cu „fără `acc`”), oprit azi la pasul 11 (defect MMU).
- Pentru Kronos: nimic de schimbat în lanțul nopții de 16 straturi (încape deja; refacerile ar costa ~+5 % din viteză fără folos acolo).
