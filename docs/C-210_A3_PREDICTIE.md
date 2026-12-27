# C-210 · A3: rândul nopții la 16 × 768 pe faza pe bucăți — predicția și regula (ÎNAINTEA probei)

Sesiunea Cyber-GPU 529, 27 dec 2026, 18:20 (ora României; cloud, fără placă). Cererea: `CERERE DE PROBĂ: 2ea6c31` a sesiunii OS
(`stare/cyber-universe.md`, P6-641, PLAN-5-IANUARIE A3): „Predicția și regula: Cyber-GPU (L-2: liberul pe bucăți, R3b-1…3, FS-3, pasul), scrise înainte.”
Citit înainte: cererea, `echipa-25/e25-revizie-motor/A3-2ea6c31.md` (drumul discului, poarta ~360 MiB LA LIMITĂ, lista 344 B `c575006d…`),
rezultatele P626 (`cand-834m`), L-3 (`cand-834i`), I16 (`cand-857e`). **Nicio cifră a probei A3 nu există încă.**
Biblioteca nu se schimbă pentru A3 (`mareste-16` pe bucăți e cod OS, P6-641).

## 1. Ce se compară cu ce
- **Martorul pe bucăți:** P626 cu paza (`cand-834m`, 12 × 768, același rând fără `--mareste-16 --p-impaturit --garda-creste 250`):
  liber după arenă **4.786 MiB**, R-3 −57,0 MiB, `check: 1949 QMD … DA`, pasul 88,401 / 89,305 ms, 0 refaceri, pierderea 3.501–4.000 = 5,0356.
- **Martorul de încăpere la 16 straturi:** I16 (`cand-857e`, pe simboluri): liberul înaintea arenei 7.474 MiB, marja 1.035 MiB, pasul 349,5 ms.
- Ce aduce A3 nou: planul de bucăți la 16 straturi (de la zero, mărit din startul pachetului), poarta mărită pe bucăți, primul punct de 16 straturi
  cu `garda_creste 250` (e25 §5).

## 2. Predicțiile (regula nu se schimbă după ce se văd cifrele)
| # | Ce | Predicția | Încredere |
|---|---|---|---|
| A3-1 | rândul porții `marit: poarta …` | **LA LIMITA**, marja peste rezervă între **+250 și +470 MiB** (socotit ~360: arena porții = cea de la I16 + 228 + 504 − 57) → proba pornește | DA, 75 % |
| A3-2 | **L-2, pe bucăți:** `liber dupa arena` (rândul R-3 de pe faza pe bucăți) | între **3.900 și 4.350 MiB** (P626 4.786 − cele 4 straturi noi: ~28,35 M greutăți × ~21 B ≈ 570 MiB, plus activările lor la T = 128) | DA, 75 % |
| A3-3 | **R3b-3 (partea de pe bucăți):** `R-3 (faza pe bucati): -57,0 MiB (dlogits + dwide)` și `dead_zones::check: DA` pe prima listă | ambele, −57,0 MiB ca la 12 straturi (cele două zone nu depind de straturi) | DA, 90 % |
| A3-4 | pașii | **4.000 / 4.000, toate numere**, niciun `Stop` al pazei; rândul pazei cu `(creste la 250)` | DA, 85 % |
| A3-5 | punctele | două puncte (2.000, 4.000) în `punct-proba.ck`, **1.446 MiB** ± 1, recitite, cu `marit 12 -> 16 printre` și `garda_creste 250` în chei | DA, 85 % |
| A3-6 | `punct.ck` | pasul 117.064, sha256 `20a67755…` la ambele citiri `antrenare punct-513` | DA, 95 % |
| A3-7 (informativ) | `ms pe pas` (median) pe bucăți | **105 – 125 ms** (88,4 ms × ~1,29, aritmetica pe simbol la T = 128) | DA, 70 % |
| A3-8 (informativ) | refacerile pazei pe 4.000 de pași | 0 (P626: 0 la 12 straturi; straturile noi pornesc cu ieșirile la zero) | DA, 70 % |
| A3-9 (informativ) | pierderea medie, pașii 3.501–4.000 | între **4,80 și 5,20** (P626: 5,0356; rata merge după ceas, nu după pași, deci nu e comparație la bit) | DA, 65 % |

**Regula:** A3 **TRECE** doar cu A3-1, A3-2, A3-3, A3-4, A3-5 și A3-6 DA. A3-7 … A3-9 se scriu, nu hotărăsc.
Dacă poarta spune `NU INCAPE` (rândul refuzat înaintea primului pas, nimic scris): A3-1 **NU**, A3-2 … A3-5 **NEDECIS**, A3 **NU TRECE**
(dar nu e o problemă de siguranță: nimic mapat, nimic trimis). Dacă rândul se oprește înainte de rândul `liber dupa arena`: A3-2 / A3-3 NEDECIS, nu NU.

## 3. Ce NU se poate judeca pe A3 (scris acum, ca să nu se citească altfel după)
- **L-2, trecerea bucăți → simboluri: NEDECIS prin construcție.** Trecerea vine la bugetul fazei pe ceas (7.296 s), adică după ~60.000 de pași
  la ~115 ms; o probă are cel mult 26.000. Se vede doar într-un rând care nu e probă (noaptea), sau în QEMU (`-bucati-mareste`, 2 → 4 straturi, trecut 20 / 20).
- **R3b-1** (pierderi și norme la bit cu același rând fără `--fara-zone-moarte`): lista n-are rândul geamăn → **NEDECIS**. Nu cerem un rând în plus
  (un singur lucru nou pe probă; R-3 pe bucăți a trecut deja la 12 straturi, L-3 / P626).
- **R3b-2 / R3b-3 după trecere** (+228 MiB, `check` pe prima listă de simboluri): **NEDECIS** — nu se ajunge la trecere.
- **FS-3** (`--p-impaturit`, `pregatit aici` și pasul pe simboluri): **NEDECIS** — pe bucăți P rămâne întreg (rândul `P ramane intreg`), cele 3 programe nu lucrează.
- Calitatea la 16 straturi: 4.000 de pași nu spun nimic despre ea (e a nopții și a lui Kronos).

## 4. Partea de CALCUL (T534, după acest commit)
Testul `calc_c210_a3_bucati_16` socotește din planurile bibliotecii, pe gazdă (nimic pe placă):
A3-C1 R-3 pe planul de bucăți la 16 straturi = cel de la 12 la octet (DA, 90 %); A3-C2 marja porții (budget 16 × 6 × 4 cu zone comune − R-3 bucăți, la 7.474 MiB)
în banda A3-1 (DA, 80 %); A3-C3 liberul după arenă pe bucăți, socotit din P626 + diferența bibliotecii 12 → 16, în banda A3-2 (DA, 70 %).
Rezultatul se scrie în §5, cu NU-urile lui, fără să schimbe benzile din §2.

## 5. Rezultatul CALCUL — T534 1 / 1 PASS, A3-C1 … A3-C3 DA
`cargo test --release -p nvidia-ga104 --test calc_c210_a3_bucati_16 -- --nocapture` (planurile bibliotecii, pe gazdă; nimic pe placă):

| | Cifra | Verdict |
|---|---|---|
| A3-C1 | R-3 pe planul de bucăți: **−57,0005 MiB la 12 și la 16 straturi** (aceiași octeți: dlogits + dwide nu depind de straturi) | **DA** |
| A3-C2 | poarta pe bucăți la 7.474 MiB: budget 6.915 − R-3 57 = 6.858 MiB → **marja +360 MiB, LA LIMITA** (ca e25 A3 §3, socotit de ei separat) | **DA** |
| A3-C3 | liber după arenă pe bucăți: 4.786 − 782,9 MiB (arena +594,7, `acc` +108,2, zonele +80,0) = **4.003 MiB** | **DA** |

Pasul (pentru A3-7, informativ): aritmetica pe simbol la T = 128 crește de **1,2913** ori → **~114 ms** din 88,4 ms (I16 pe simboluri a crescut 1,285 ×).
**Cât de sigură e C3:** la P626, 7.474 − (arena + `acc` + zonele de la 12) = 4.671, nu 4.786 măsurat: zonele de pe bucăți (sau liberul de dinaintea arenei)
nu sunt exact cele ale porții. De aceea C3 pornește de la cifra măsurată și adaugă doar diferența; dacă zonele de pe bucăți nu cresc deloc, liberul
iese ~4.083 MiB — tot în banda A3-2. Benzile din §2 rămân cum au fost scrise.
