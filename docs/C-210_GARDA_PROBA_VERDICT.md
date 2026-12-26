# C-210 — verdictul probei pazei `--garda-scara` pe placă (`cand-834i`, 26 dec 02:53–03:55) și întrebarea centrului

Sesiunea 514 (26 dec 2026, cloud, fără placă). Nota centrului: `COMENZI.md` C-210, 26 dec 04:02. Sursele, citite rând cu rând:
hub `rezultate/2026-12-26-workstation-garda/REZULTAT.md` și `rezultate/os-automat/2026-12-26/ciclu-auto-20261226-0354.txt`.
Predicțiile și regulile G1–G4 au fost scrise **înainte**, la 25 dec 08:10 (`docs/C-210_NAN_VERDICT_A.md` §5a, commit `935645f`),
și repetate neschimbate în `docs/C-210_NAN_VERDICT_B.md`. Nu le schimb acum.

## 1. Verdictul G1–G4 (MĂSURAT pe placă, citit)
| # | Predicția (25 dec) | Regula | Ce a ieșit | Verdict |
|---|---|---|---|---|
| G1 | 88.001 … 90.289 identici cu reluarea de la 16:03 (95 %) | `compara_pas_lung.py` martor `2026-12-24/ciclu-auto-20261224-1624.txt` → `IDENTICE` | `randuri comune: 22 (88100 … 90200); identice ca text: 22; diferite: 0` → `REZULTAT: IDENTICE` (și față de proba (a), `0737`: tot 22 / 22) | **DA** |
| G2 | la 90.290 **o** refacere, S 16.384 → 8.192, apoi normă număr (65 %) | rândul gărzii: 1 refacere la 90.290, S după = 8.192 | **3 refaceri** la 90.290: 8.192 NaN, 4.096 NaN, 2.048 bun | **NU** |
| G3 | 90.291 … 90.400 toți număr (60 %) | normă și pierdere număr la fiecare | `97297 / 97297 … toate pierderile si normele numere: DA` | **DA** |
| G4 | 0 puncte scrise, punctul 88.000 neatins (99 %) | rândul „puncte scrise: 0” + sha256 `e01eb2b4…` **la capăt** | rândul: `0` DA; sha256 la început `e01eb2b4…` DA; **a doua citire nu a rulat** (`ore-max` a închis lista) | **NEDECIS** (partea „0 puncte” DA; sha256 la capăt se închide la prima citire a probei următoare, L-3 de la 04:05) |

Scor: 2 DA, 1 NU, 1 NEDECIS. Limita lui G1, cinstit: OS-ul scrie `pas-lung` la fiecare 100 de pași și cu 6 zecimale, deci „identic”
înseamnă 22 de rânduri identice la a șasea zecimală, nu fiecare pas la bit.

Ce a picat (G2) e chiar partea pentru care paza există: am pariat că o margine de 2× ajunge la acest pas (ca la proba (b)); n-a ajuns,
iar paza a coborât singură cât trebuia, fără să atingă w / m / v la încercările stricate (rândul `opt_step netrimis` de 3 ori) și cu
cuvântul 1/(S·n) rescris și citit înapoi la fiecare schimbare (7 scrieri, `aceeasi S: DA`). Pierderea pasului 90.290 e aceeași la
toate cele 4 încercări (2,7153902): drumul înainte nu depinde de S, cum trebuie.

## 2. Întrebarea 1: de ce 8.192 n-a ajuns aici, când la proba (b) trecuse?
**Pentru că la (b) greutățile de la pasul 90.290 erau altele.** (DEDUS din rapoarte, nu măsurat separat.)
- La (b) rularea a mers cu S = 8.192 **de la 88.001**: 2.289 de pași cu altă rotunjire f16 a gradientului → alte greutăți la 90.290.
  Se vede în pierderi: la 89.000, (b) 2,5563, aici (S = 16.384, ca A2) 2,5463. Aceleași date, alt punct de plecare.
- Aici greutățile de la 90.290 sunt **exact** ale lui A2 (G1 DA). Asta am scris și la 25 dec: „G2 e proba mai directă”.
- Cât de mare a fost vârful (CALCUL din cele 4 încercări, T526 V3): pasul pică la S dacă vârful × S trece de 65.504 (cel mai mare număr
  f16). A picat la 4.096 și a trecut la 2.048 → vârful (în unități nescalate) e între **16,0 și 32,0**. La S = 16.384 asta înseamnă
  **de 4 până la 8 ori peste** plafonul f16; la (b), pe celelalte greutăți, vârful a fost sub 8,0 (altfel pica și acolo).
- Locul e același ca la (a): `straturi.1.atentie.in_proj_bias` și `straturi.0.atentie.in_proj_bias`, capul 10 al stratului 1, iar
  coloanele `q 64, k 64, v 1` dau forma „dO / intrarea” (`QkvPattern::WithV`). Deci vârful nu e doar în scorurile dS: o coloană v
  e atinsă și ea. Nu schimbă paza; schimbă unde ar trebui pusă o pază țintită (P4), dacă Kronos o vrea vreodată.

## 3. Întrebarea 2: ce podea e sigură?
Răspunsul cinstit are două jumătăți:
1. **Împotriva depășirii nu există o scară fixă dovedit sigură.** Vârful depinde de greutăți și de lot: la (b) a ajuns 8.192, aici a
   trebuit 2.048. O scară fixă la 2.048 toată noaptea ar fi acoperit acest pas, dar nimic nu spune că alt pas din cei 72.703 rămași nu
   cere mai jos. Plasa e paza, nu numărul.
2. **Podeaua pazei (1.024, `S_MIN`) e limita de jos împotriva pierderii valorilor mici**, nu împotriva depășirii. Sub ea, d(logits)
   se apropie de cel mai mic număr f16 normal (6,1·10⁻⁵), iar valorile mici devin zero. Cât costă la calitate pașii la S mic **nu e
   măsurat** (nicio probă nu numără zerourile / subnormalele din g la S mic; e punctul (c) al F7, rămas nemăsurat).
   - Rezerva de azi: de la 2.048 (cât a trebuit) la podea mai e **o** înjumătățire → paza mai acoperă un vârf de până la ~64,0, adică
     de 2× mai mare decât cel de la 90.290 (T526 V2: a cincea refacere la rând → `Stop`, ca azi).
   - Ce propun (pentru regula A / B a lui Kronos, S239; nu e hotărârea noastră): **podeaua rămâne 1.024, plafonul 16.384, creșterea
     după 2.000 de pași buni** (proba arată că urcarea înapoi merge: 4.096 → 8.192 → 16.384, apoi 1.008 pași fără depășire). Nu
     propun o scară fixă mai mică. Dacă paza se oprește la podea (`Stop`), acela e semnul pentru o pază țintită, nu pentru S mai mic.
   - Ce ar lămuri costul la calitate (propunere, nefăcută): un rând „câte valori din g sunt 0 / subnormale” la pașii cu S < 16.384,
     din aceeași citire a lui g pe care o face deja `--nefinit-unde`; nimic nou pentru placă.

## 4. Costul (338,6 ms, +24 %) față de ce scrisesem
La 25 dec (§3 din `C-210_NAN_VERDICT_A.md`) socotisem pentru pază ~0,1–1 ms pe pas (DEDUS), **în forma cu două locuri de lot**. Proba
a rulat în forma de probă a OS-ului, cu **un singur loc** (P6-620 varianta (i): pasul k + 1 trimis abia după verdictul pe pasul k), deci
+65,7 ms vin din pierderea suprapunerii, nu din pază. Cifra pentru noapte e a formei cu două locuri (sesiunea OS); intră la A / B.

## 5. T526 (PROCESOR, funcții pure, `crates/nvidia-ga104/tests/calc_c210_garda_proba.rs`) — predicțiile, scrise înaintea testului
| # | Predicția | Regula | Probabilitate |
|---|---|---|---|
| V1 | `ScaleGuard::proposed(16384)` hrănit cu șirul măsurat (2.289 bune; la 90.290 NaN, NaN, NaN, apoi bun; încă 7.007 bune) dă exact ce a scris OS-ul | `Redo 8192`, `Redo 4096`, `Redo 2048`, `Apply 2048`; S → 4.096 după pasul 92.289, 8.192 după 94.289, 16.384 după 96.289; la capăt rândul `S acum 16384 … pasi sariti 3 (la rand acum 0); 1008 pasi buni` | 99 % |
| V2 | aceeași pază, dacă la 90.290 ar fi venit încă un NaN la 2.048 și încă unul la 1.024 | a patra refacere `Redo 1024`, a cincea `Stop` | 99 % |
| V3 | banda vârfului (CALCUL) | pică la 4.096, trece la 2.048 → vârf în (15,99; 31,98]; la 16.384 între 4× și 8× peste 65.504; podeaua acoperă până la 63,97 | 99 % |

**Ce a ieșit:** vezi §6 (scris după test).

## 6. Ce a ieșit (T526, PROCESOR): 3 / 3 PASS — V1, V2, V3 DA
- V1: `Redo 8192` → `Redo 4096` → `Redo 2048` → `Apply 2048`; schimbările lui S `[(92289, 4096), (94289, 8192), (96289, 16384)]`; rândul de la capăt
  `S acum 16384, plafon 16384, podea 1024; pasi sariti 3 (la rand acum 0); 1008 pasi buni` — **același** cu rândul OS-ului de pe placă.
  Deci OS-ul a legat paza cum e în bibliotecă (pe acest șir).
- V2: a patra refacere `Redo 1024`, a cincea `Stop`.
- V3: vârful în (15,99; 31,98]; la 16.384 între 4× și 8× peste plafonul f16; podeaua acoperă până la 63,97 (de 2× cât a trebuit aici).
- Verificat: `cargo fmt --check`, `clippy -D warnings` pe `nvidia-ga104` (cu testele). Biblioteca neatinsă (doar un fișier de test);
  build-ul `no_std` îl face CI-ul (ținta lipsește în container).


Nou pentru placă: nimic. Nimic din acest document nu a rulat pe RTX 3070 Ti în afară de proba citită în §1.
