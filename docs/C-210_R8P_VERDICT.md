# C-210, COADA nr. 42 — verdictul probei R8P („triunghiul împăturit”, R-8) pe placă, 26 dec 05:58–06:11

Sesiunea 516 (26 dec 2026, cloud, fără placă). Ordinul: nota centrului 26 dec 07:06 la C-210 („PROBA R8P … A RULAT și TRECE …
URMEAZĂ (sesiunea OS + Cyber-GPU): R-8 împreună cu R-3 în același rând și pe forma de noapte, apoi rândul de noapte cu economiile ȘI
paza în forma cu două locuri”). Rezultatul: `rezultate/2026-12-26-workstation-r8p/REZULTAT.md` (hub, MĂSURAT de centru); rapoartele brute
`rezultate/os-automat/2026-12-26/ciclu-auto-20261226-0604` (martorul) și `-0610` (rândul cu `--p-impaturit`), citite de noi.

**Etichete:** MĂSURAT = scris de placă (versiunea `cand-834j` = OS `bc5d60d`, biblioteca `b6f38fa`); CITIT = cod OS citit de noi
(`cyber-universe` `8e6c77a`); DEDUS = socoteală din cele două. Nimic de aici nu a rulat din nou.

## 1. Verdictul, pe regulile scrise înainte (nota `C-210_R8_P_impaturit.md`, `b6f38fa`, 26 dec 00:33; predicțiile `11f5e29`, 00:12)

| | Regula | Cifra (MĂSURAT) | Predicția | Verdict |
|---|---|---|---|---|
| R8P-1 | pierderile și normele la bit, aceeași SHA-256 RP-1 | RP-1 200 pași `49ac83a913f43a5e` la ambele; greutățile de la capăt `33b6bf2d358577d0` la ambele; cele 13 rânduri de pas tipărite identice caracter cu caracter (`diff`, noi) | DA, 85 % | **DA** |
| R8P-2 | liberul după arenă +378 ± 4 MiB | 2.024 → 2.402 MiB = **+378** (arena 5.064 → 4.686; `-396361728 octeti` = 12 × (75.497.472 − 42.467.328) = 378,0 MiB exact) | DA, 85 % | **DA** |
| R8P-3 | pasul ± 1 % (informativ) | 269,383 → 269,111 ms = **−0,10 %** | DA, 70 % | **DA** |

**→ R8P TRECE** (regula: trece doar cu R8P-1 și R8P-2 DA). Toate trei predicțiile DA.
Notă la R8P-1: regula numea și `compara_pas_lung 200 / 200`; unealta nu a rulat ca atare, dar suma RP-1 e peste toate cele 200 de pierderi
și norme (și a doua sumă peste greutățile de la capăt): aceeași sumă = aceiași biți. Nu schimb regula; spun doar ce dovadă a stat la bază.
`rescrise 12/12/12`, `592 QMD-uri cercetate`, `800 liste finale` (= 200 de pași × 4 micro-loturi) se potrivesc cu ce am socotit (T525: 36 de
QMD-uri ale atenției pe listă, nimic altceva). Rândul `NU TRECE (vezi randurile de mai sus)` e la ambele, din pragurile vechi ale probei
lungi cu `--rata-pe-pas` (spus și de centru); nu ține de R-8.

**Ce e nou pe placă (MĂSURAT):** cele 3 programe împăturite (`attn_fwd_tc_fold` cu 128 de registre, `attn_back_tile0_tc_v5_fold`,
`attn_back_tile_tc16_v4_fold`) rulează pe RTX 3070 Ti și dau aceiași biți ca programele de azi; cel înainte cu 128 de registre nu costă timp.

## 2. Ce am verificat în codul OS pentru rândul următor (CITIT, `8e6c77a`, `kernel/src/drivers/gpu_i14.rs`)

1. **Ordinea cu paza:** `finish_folded` rulează pe lista finală (r. 19748–19766), iar tăietura pazei `nefinit::opt_split` vine după
   (r. 19903). Cele 36 de QMD-uri ale atenției sunt înaintea lui `opt_step`, deci tăietura nu le atinge. Un pas refăcut de pază
   (`Redo { s }`) schimbă doar cuvântul 1/(S·n) — nicio zonă P. → R-8 + paza nu se încurcă (DEDUS).
2. **Faza pe bucăți:** pe bucăți P rămâne întreg (rândul de la r. 16018); rularea pe simboluri de după trecere îl împăturește. Rândul
   nopții din punctul 88.000 e deja pe simboluri (verdictul R3 / V4a, 25 dec) → acolo R-8 lucrează de la primul pas.
3. **Același neajuns ca la L-3:** rândul `p-impaturit: DA, …, liber dupa arena … MiB` se scrie în rezumat (r. 21906), **după** ieșirea
   la oprire (`if let Some(why) = &stopped`, r. 21661). Dacă rândul de probă se oprește înainte de capăt (NaN fără pază, `Stop` la podea,
   ceasul), cifra VRAM liberă iar nu se vede. Propunerea din nota L-3 (rândul scris după prima listă) trebuie să cuprindă și rândul R-8;
   nota OS `integration/cyber-universe/C-210_R8_rand_dupa_prima_lista.md`. Rândul R-8 de la pornire (r. 16317, `-378,0 MiB din arena`, CALCUL
   din plan) apare oricum.

## 3. Predicția pentru rândul următor (scrisă acum, înaintea oricărei cifre; regula nu se schimbă după)

Rândul: forma de noapte cerută de centru (`--ferestre-pachet --faza-bucati`, din 88.000, rândul cu economiile `--zone-comune
--greutati-o-data --fara-zone-moarte` și paza, nimic scris), **cu și fără `--p-impaturit`**, același start, aceeași lungime.
- **R8N-1** liberul după arenă pe faza pe simboluri: rândul cu `--p-impaturit` = rândul fără el **+378 ± 4 MiB**; față de rândul fără nicio
  economie de memorie R-3 / R-8: **+606 ± 6 MiB** (CALCUL, T525e) — DA, 85 %.
- **R8N-2** pierderile și normele la bit între cele două (aceeași SHA-256 RP-1 pe aceiași pași; dacă paza reface un pas, aceleași refaceri
  la aceleași S) — DA, 85 %.
- **R8N-3** `p-impaturit: DA, rescrise 12/12/12` și niciun `R-8 REFUZAT` (cu paza pe două locuri: fiecare listă finală trece prin
  `finish_folded`) — DA, 90 %.
- **R8N-4** (informativ) pasul ± 1 % între cele două — DA, 75 %.

Trece doar cu R8N-1, R8N-2 și R8N-3 DA. Dacă rândul se oprește înainte de capăt fără schimbarea din §2.3, R8N-1 rămâne NEDECIS (nu NU).
