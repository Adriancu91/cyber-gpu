# C-216 (E) b — proba a doua R-4 pe placă (`cand-908d`): verdictul și tabelul formelor

Sesiunea Cyber-GPU 550, 29 dec 2026, 22:08– (ora României), în cloud, **FĂRĂ placă**. Ordinul: nota centrului la C-216 din 29 dec 21:59
(proba a doua R-4, `cand-908d` = OS `10e4396`, lista `integrare/cyber-gpu/C-216/LISTA-PROPUSA-R4-impreuna.txt`, 843 o., `b32bd62a…614c3ae`,
21:33–21:55; rezultatul în hub `rezultate/2026-12-29-workstation-r4/REZULTAT-a-doua.md`; rapoartele `rezultate/os-automat/2026-12-29/ciclu-auto-20261229-2144.txt`
= I16, `-2149.txt` = V-R4, `-2154.txt` = V-R4LN, citite de noi rând cu rând). Regula: `docs/C-216_R4_VERDICT.md` §4 (sesiunea 548), scrisă înainte.
Predarea revizorului motorului către noi: `echipa-25/e25-revizie-motor/P677-10e4396.md` §2 (R68-1…R68-3).

**Etichete:** MĂSURAT / SIMULARE / CALCUL / DEDUS, ca în restul documentelor.

## 1. Ce scrie în rapoarte (MĂSURAT, citit rând cu rând)

| | I16 (martor) | V-R4 (`--act-comun`) | V-R4LN (`--act-comun --ln-comun`) |
|---|---|---|---|
| sumele RP-1 (pierderi + norme / cu greutățile) | `b1e75b686157278d` / `e212f0c14e9f9797` | aceleași | aceleași |
| pași, numere | 200 / 200 | 200 / 200 | 200 / 200 |
| `liber dupa arena` | 1.280 MiB | 1.837 (**+557**) | 2.107 (**+827**) |
| arena aleasă | 5.737 MiB | 5.197 (−540) | 4.927 (−810) |
| `VRAM liber` înaintea arenei | 7.474 MiB | 7.474 | **7.473** |
| zona lansărilor | 3.924 KiB | 3.956 | 4.024 |
| `-pmax` | 32 / 32, 19.592 KiB | **17 / 17, 2.312 KiB** | **17 / 17, 2.312 KiB** |
| zona de comenzi | 128 KiB (124.080 o. pe pas) | 128 KiB (126.960 o.) | **1.024 KiB** (132.720 o., rezervă 915.856) |
| pasul întreg, median | 347,9 ms | 361,6 ms (+13,7) | 370,0 ms (+22,1) |
| pierderea pasului 1 / media 151–200 | 11,437006 / 9,724603 | la fel | la fel |

## 2. Verdictul după regula scrisă înainte (548 §4; regula nu se schimbă după cifre)

| # | Regula (DA dacă) | Ieșit | Verdict |
|---|---|---|---|
| R4P′-1 | V-R4 la bit cu martorul | aceleași sume | **DA** |
| R4P′-2 | V-R4 liber = martor + 557 ± 2 MiB | +557 | **DA** |
| R4P′-3 | `-pmax` 17 / 17, 2.312 ± 8 KiB | 17 / 17, 2.312 | **DA** |
| R4P′-4 | 200 / 200 numere, paza fără refaceri noi, `punct.ck` neatins | DA (centrul: `20a67755…` la ambele capete) | **DA** |
| RL-1 | V-R4LN la bit | aceleași sume | **DA** |
| RL-2 | V-R4LN liber = martor + 827 ± 3 MiB | +827 | **DA** |
| RL-3 | `act comun: DA, -540,0 MiB, refaceri 15` și `ln comun: DA, -270,0 MiB, refaceri 30`; `-pmax` 17 / 17 | ambele rânduri, 17 / 17 | **DA** |
| RL-4 | ca R4P′-4 | DA | **DA** |
| RL-5 (inf.) | pasul martor + 23,4 ± 5 ms | +22,1 ms | DA (informativ) |

- **`--act-comun` TRECE la 16 × 768** (R4P′-1…3 DA). **Perechea `--act-comun --ln-comun` TRECE** (RL-1…3 DA). `--ln-comun` trecuse deja (548).
- Predicțiile noastre: 8 / 8 DA (plus RL-5 informativ în bandă). Nimic nu se schimbă în lanțul nopții de 16 straturi fără hotărârea lui Adrian (~3 ian).

## 3. Revizia motorului, R68-1…R68-3 (citite pe rapoarte)

- **R68-1 (zona de 1 MiB luată din VRAM înaintea arenei): DA, văzută.** `VRAM liber` înaintea arenei e 7.473 la V-R4LN, 7.474 la celelalte
  (MĂSURAT): cei 896 KiB în plus ai zonei de comenzi. În `liber dupa arena` nu se mai văd: +827 e chiar valoarea din regulă. Socoteala
  noastră pe octeți (DEDUS, §4) dă +825,9 … +826,9 după cum se rotunjește afișajul în MiB; rapoartele dau MiB întregi, deci la rezoluția lor
  nu se poate despărți ~1 MiB. Nu e o pierdere a economiei (banda ± 3 l-a acoperit).
- **R68-2 (bucata pasului următor nu mai așteaptă locul la 1 MiB): DA.** Rândul V-R4LN nu mai are „(bucata pasului urmator asteapta locul)”,
  I16 și V-R4 îl au (MĂSURAT). Biții sunt aceiași (RL-1). Pasul V-R4LN nu se compară strict cu martor + act + ln (RL-5 rămâne informativ).
- **R68-3 (prima rulare de 200 de pași pe zona de 1 MiB): DA, a mers întreagă.** 200 / 200, fără `MMU_FAULT` / `RC_TRIGGERED`. Asta întărește
  T547 (zona de comenzi nu e cauza opririi de la pasul 11 la 24 × 768); cauza propusă rămâne cea din 549 (tranzitul micro-loturilor, PRE-1).

## 4. Tabelul formelor cu costurile noii probe — predicțiile T550 (scrise ÎNAINTEA testului)

Același calcul ca T548b (poarta OS pe faza pe simboluri, liberul MĂSURAT 7.474, rezerva 256), cu pasul luat acum de pe proba a doua:
martor 347,9, `act` +13,7, `act` + `ln` +22,1 ms (MĂSURAT, 15 straturi × 4 lanțuri), deci act 0,228 ms și act + ln 0,368 ms pe strat și lanț.

| # | Ce | DA dacă | Predicția |
|---|---|---|---|
| T550-1 | memoria pe octeți la 16 × 768: arena + `-pmax` | act 584.931.392 B (556,88 MiB → 557), act + ln 867.054.592 B (826,88 → 827) = rapoartele | DA, 95 % |
| T550-2 | coloanele de memorie ale tabelului 548 | neschimbate: 20 × 768 +560 (fără `acc` + ln), +1.265 (+ act); 24 × 768 +235 LA LIMITĂ | DA, 95 % |
| T550-3 | `ln` peste `act`, pe strat și lanț | 0,14 ± 0,02 ms (mai puțin decât `ln` singur, 0,165: o parte din refacere se suprapune) | DA, 70 % |
| T550-4 | pasul DEDUS la 20 × 768 6 × 4 cu fără `acc` + act + ln | 449 ± 4 ms (548: ~451 cu costurile adunate) | DA, 75 % |

## 5. Rezultatul T550 (după rulare; predicțiile din §4 neschimbate)

Testul: `cargo test --release -p nvidia-ga104 --test calc_c216_r4_verdict -- --nocapture` (CALCUL, ~0,01 s; PASS).

| # | Cifra | Verdict |
|---|---|---|
| T550-1 | act **583.931.392 B** (556,88 MiB → 557), act + ln **867.054.592 B** (826,89 → 827) = rapoartele | **NU pe litera regulii**: în predicție am scris 584.931.392 la `act` (greșeală de adunare a noastră: 566.234.880 + 17.696.512 = 583.931.392); MiB-urile și cifra lui act + ln DA |
| T550-2 | coloanele de memorie neschimbate: 20 × 768 +560 / +1.265, 24 × 768 +235 LA LIMITĂ | **DA** |
| T550-3 | `ln` peste `act` **0,140 ms** pe strat și lanț (act 0,228; act + ln 0,368; `ln` singur 0,165) | **DA** |
| T550-4 | pasul DEDUS la 20 × 768 cu fără `acc` + act + ln: **449 ms** (16 × 768: 365; 24 × 768: 533) | **DA** |

Predicțiile: 3 / 4 (T550-1 NU dintr-o greșeală de adunare în textul nostru, nu din placă sau din bibliotecă). Pragurile nu s-au schimbat.

## 6. Tabelul formelor cerut de centru (6 × 4, faza pe simboluri; memoria CALCUL pe cifre MĂSURATE, pasul DEDUS ± 15 %)

| Forma | azi | fără `acc` | + `ln` | + `act` | + `act` + `ln` | pasul azi → cu toate trei |
|---|---|---|---|---|---|---|
| **16 × 768** (noaptea) | +1.035 | +1.469 | +1.739 | +2.026 | **+2.296 INCAPE** | 348 (MĂSURAT) → ~365 ms |
| **20 × 768** | −324 NU | +218 LA LIMITĂ | **+560 INCAPE** | +923 INCAPE | **+1.265 INCAPE** | ~427 → **~449 ms** (+5,2 %) |
| 24 × 768 | −1.683 NU | −1.033 NU | −619 NU | −179 NU | +235 LA LIMITĂ | ~506 → ~533 ms |

**Pe scurt (în cuvinte simple):** toate cele trei economii de memorie au trecut acum pe placă la 16 straturi, cu aceiași biți.
Împreună, ele fac loc pentru **20 de straturi la 6 × 4 cu o rezervă bună (+1.265 MiB peste ce e nevoie)**, cu un pas cam cu 5 % mai lent
decât fără ele. Fără `act` comun, 20 de straturi încap doar la limită (+560, la 48 MiB peste pragul de 512). 24 de straturi la 6 × 4 rămân
la limită și cu toate trei; drumul la 24 e 3 × 8, oprit acum la pasul 11 (549: tranzitul micro-loturilor, de verificat de OS).
Pentru noaptea de 16 straturi nu e nevoie de niciuna (încape deja); hotărârea e a lui Adrian (~3 ian).

**Ce ar urma pe placă (doar propunere; rândul și „da”-ul: centrul / Adrian):** o probă de încăpere 20 × 768 la 6 × 4 cu
`--adunare-fara-acc --act-comun --ln-comun` (200 de pași, nimic scris pe disc). Regula ei se scrie atunci, înaintea cifrei, cu poarta
`INCAPE (marja 1.265 ± 45)` la liber 7.474 ± 40 și pasul 449 ± 15 % (informativ). Nu e cerută acum — nicio comandă nu o pune în coadă.
