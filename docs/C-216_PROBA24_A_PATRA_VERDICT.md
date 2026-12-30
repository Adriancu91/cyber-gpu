# C-216 — proba-24 a patra (`cand-908e` = OS `e4c4413`, P6-680): verdictul, micro-lotul 6, noaptea de 16 × 768, tabelul formelor

Sesiunea Cyber-GPU 552, 30 dec 2026, 02:07– (ora României), în cloud, **FĂRĂ placă**. Ordinul: nota centrului la C-216 din 30 dec 01:43
(„CYBER-GPU: (1) verdictul; (2) pasul 1, micro-lotul 6 are 20992 B și n-a oprit placa la probele vechi — de ce; (3) R69-2: noaptea de
16 × 768 are micro-loturi peste spațiul vechi? dacă DA, P6-680 trebuie să fie în candidatul de 5 ianuarie (spune-o limpede, cu cifra);
(4) tabelul formelor refăcut cu măsura de azi”). Am citit: `rezultate/2026-12-29-workstation-proba-24/REZULTAT-a-patra.md`,
`rezultate/os-automat/2026-12-30/ciclu-auto-20261230-0050.txt` (r. 282–295) și `…-0124.txt` (rândurile P6-680), rapoartele nopților de
pe 24 dec (`ciclu-auto-20261224-0324.txt` r. 348–349, `…-1624.txt` r. 272–273), OS `e4c4413` (doar citit: `gpu_i14.rs` r. 16728–16757,
19549–19610, 19940–20000). Regula: `docs/C-216_PROBA24_LANSAREA_2868.md` §4 și §6, scrisă înainte.

**Etichete:** MĂSURAT (de pe placă, din rapoarte), CALCUL (aritmetică pe gazdă, cu biblioteca), DEDUS, PRESUPUS.

## 1. Verdictul după regula scrisă înainte (549 §4, 551 §6; regula nu se schimbă după cifre)

| # | Regula | Cifra (MĂSURAT) | Verdict |
|---|---|---|---|
| PRE-1 | primul micro-lot 0…5 peste 20 480 B = pasul 11, micro-lotul 2 (75 %) | pasul 11, micro-lotul 2: 786 distincte, tranzit 20 992 B, capătul pierderilor 20 736 > 20 480; pașii 1–10, micro-loturile 0…5: cel mult 20 480 | **DA** |
| PRE-2 | primul lot 705…767 distincte (95 %) | primul lot (pasul 1, lotul planului = micro-lotul 7): 721 distincte, 20 480 B (= „primul lot 20480 B” din rândul OS) | **DA** |
| PRE-3 (inf.) | pașii 1–10, niciun micro-lot 0…5 peste (80 %) | niciunul | **DA** |
| RP-1 | pasul 11 trece, ≥ 100 de pași fără `MMU_FAULT` / `RC_TRIGGERED` (75 %) | 4.000 / 4.000 pași pe ambele faze, niciun defect | **DA** |
| RP-2 | tranzitul 28 672 B, verificarea pe pas DA (95 %) | `spatiul fiecaruia 28672 B` (bucăți), 40 960 B (simboluri); verificarea DA | **DA** |
| RP-3 | pasul ±1 % de 236,2 ms (85 %) | 237,7 ms (+0,64 %) | **DA** |
| RP-4a | `punct.ck`, copia, modelul, pachetul neatinse (95 %) | `punct.ck` 117.064, `20a67755…1c8c` la ambele capete | **DA** |
| RP-4b (inf.) | `punct-proba.ck` rescris = semn bun | rescris: pasul 4.000 al probei (`b468e68c…b91f`) | semn bun |

**Cauza opririi de la lansarea 2868 e CONFIRMATĂ** (PRE-1 DA și RP-1 DA): micro-loturile erau spațiate la tranzitul primului lot
(20 480 B, rezervă 0); micro-lotul 2 al pasului 11 (786 distincte) și-a scris pierderile peste începutul ferestrelor micro-lotului 3,
iar `emb_fwd_k` al micro-lotului 3 a citit un număr cu virgulă ca simbol. Reparația P6-680 (spațiul = `staging_len_max` al formei) o
închide. **24 × 768 nu mai e „la 10 pași”:** forma rulează pe placă (MĂSURAT, 4.000 de pași; o probă de încăpere și de mers, nu de învățare).
Predicțiile: 7 / 7 DA (cu cele informative).

## 2. De ce micro-lotul 6 (pasul 1, 20 992 B) n-a oprit placa (CALCUL pe codul OS `e4c4413`)

Așezarea din OS, pe jumătatea RAM a locului (`stage_cap = piece / n_slots` = 32 MiB la 2 locuri): **micro-lotul ultim (al planului,
j = n − 1 = 7) la 0**, micro-loturile j = 0…6 la `(j + 1) · a_stage` (r. 19945, 19974). Deci după micro-lotul j stă micro-lotul j + 1
**doar pentru j = 0…5**; după micro-lotul 6 (la 7 · 20 480 = 143 360, până la 163 840) nu mai e nimic: restul celor 32 MiB e nefolosit.
Depășirea lui (512 B, pierderile și norma lui) a căzut în RAM pe care nu-l citește nimeni. De aceea regula noastră (549 §4) a pus
PRE-1 doar pe șirul 0…5. **Răspunsul la întrebarea centrului: da, ultimul micro-lot din șir nu are vecin după el.**

De știut: la fel s-a întâmplat la **pasul 4, micro-lotul 6** (820 distincte, 20 992 B), tot fără urmări. Riscul invers (micro-lotul 7,
la 0, peste 20 480: coada lui sub micro-lotul 0, gradient stricat fără defect) nu s-a întâmplat la pașii 1–12 (rândul OS: „niciunul”;
cel mai mare 20 480). Cu P6-680 toate trei cazurile sunt închise: spațiul e cel mai mare tranzit al formei, iar un micro-lot mai mare
e refuzat pe pas, nu trimis.

## 3. Noaptea de 16 × 768 (R69-2) — predicțiile T552, scrise ÎNAINTEA testului

Forma nopții (rapoartele din 24 dec, MĂSURAT): **4 loturi de 6 × 512** pe pas (`--adunare-loturi-4`), zona de tranzit a primului lot
**59 648 B** (un start) și **60 160 B** (alt start) → spațiul vechi `a_stage` = **61 440 B** la amândouă (rezervă 1 792 / 1 280 B).
Cu 4 micro-loturi, vecinul există doar după micro-loturile 0 și 1 (micro-lotul 2 e ultimul din șir, micro-lotul 3 e la 0). T552 face
pe gazdă, cu biblioteca, tranzitul unui lot cu `c` simboluri distincte și caută pragul.

| # | Ce | DA dacă | Predicția |
|---|---|---|---|
| T552-1 | biblioteca reface tranzitul MĂSURAT azi la 24 × 768 pe simboluri (3 × 512): 469 → 28 928, 762 → 30 976, 820 → 31 488 B | toate trei la octet | DA, 90 % |
| T552-2 | la 6 × 512 (16 straturi), tranzitul 59 648 și 60 160 B există pentru un `c` (cel al primului lot al nopții) | DA, cu `c` între 1.400 și 2.100 | DA, 70 % |
| T552-3 | pragul nopții: cel mai mic `c` cu tranzitul > 61 440 B | între 100 și 300 de distincte peste `c`-ul primului lot de 59 648 B | DA, 65 % |
| T552-4 | `staging_len_max` la 6 × 512 și spațiul nou | > 61 440 (spațiul vechi nu e cel mai mare al formei); 3 × spațiul nou + max ≤ 32 MiB | DA, 95 % |

## 4. Tabelul formelor cu măsura de azi — predicțiile T552 (scrise ÎNAINTEA testului)

Baza MĂSURATĂ azi: 24 × 768 la **3 × 8** pe simboluri, liber după arenă **1.079 MiB**, marja porții 832 (studiul E §5 prezisese
833 ± 40: DA). Economiile se adună peste ea, calculate pe planul 3 × 512 (activațiile sunt pe micro-lot, deci pe jumătate față de 6 × 512).

| # | Ce | DA dacă | Predicția |
|---|---|---|---|
| T552-5 | poarta OS pe simboluri la 24 × 768 3 × 8 | marja 832 ± 40 (refăcută cu liberul MĂSURAT 7.473) | DA, 85 % |
| T552-6 | „fără `acc`” la 24 × 768 | +650 ± 2 MiB (ca studiul E; nu depinde de lot) | DA, 90 % |
| T552-7 | `act` + `ln` + `-pmax` la 24 × 768 3 × 512 | 600…700 MiB | DA, 70 % |
| T552-8 | liberul cu toate trei | 1.079 + T552-6 + T552-7 = 2.330…2.430 MiB | DA, 70 % |
