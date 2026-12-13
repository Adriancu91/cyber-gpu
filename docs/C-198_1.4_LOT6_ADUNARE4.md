# C-198 pasul 1.4 — forma lui Kronos (24 de ferestre pe pas) în memoria plăcii: lot 6 × adunare 4

Sesiunea Cyber-GPU 454, 13 dec 2026, 12:10 (cloud, FĂRĂ placă). Comanda: C-198 (`PLAN-OS.md` din hub, pasul 1.4,
„OS + Cyber-GPU”). Partea OS-ului e gata în cod: P6-447, `0253da9` [candidat], cuvântul `--adunare-loturi-4`,
CERERE DE PROBĂ în `stare/cyber-universe.md` (11:50). Partea noastră: socoteala memoriei și a pasului din cifrele MĂSURATE,
predicția și regula scrise **înaintea** probei de 200 de pași, și cititorul mecanic al rândurilor (`nvidia_ga104::c198_lot`,
T465). Etichete: MĂSURAT = cifră de pe placă (din hub); CALCUL / DEDUS = socoteală pe gazdă; nimic de aici n-a rulat pe placă.

## 1. De ce lot 6 × 4 și nu lot 12 × 2

- **MĂSURAT** (os, 11 dec 18:03, `rezultate/os-automat/2026-12-11/ciclu-auto-20261211-1803.txt`, rândul 209): lot 12 NU ÎNCAPE —
  arena 7 883 MiB + zona 1 MiB + rezerva 256 MiB > cea mai lungă bucată liberă 7 474 MiB (lipsesc ~665 MiB).
- La Kronos (Windows): `--lot 12 --adunare 2` = media gradientului pe **24 de ferestre** de 512, apoi tăierea normei la 1,0 și
  un pas AdamW. Lot 6 × adunare 4 = media pe **aceleași 24 de ferestre** (fiecare micro-lot × 1/4, exact, putere a lui 2),
  apoi aceeași tăiere și același pas. Diferă doar ordinea sumelor (rotunjiri, nu rețetă).
- Codul Cyber-GPU: `grad_accum::Accum` știe n = 4 de la sesiunea 389 (T414d / T415c: 4 micro-loturi = oracolul, SIMULARE).
  Memoria în plus față de lot 6 simplu: `acc` = 4 · 98 032 128 B = **374 MiB** (OS-ul afișează 373, rotunjit în jos), **la fel
  la n = 2 și la n = 4**. Ce crește cu n în OS (P6-447): câte o copie a zonelor lanțului pentru fiecare micro-lot în afară de
  ultimul (n − 1 = 3) și câte o zonă de lot mică pe loc de lot și micro-lot.

## 2. Memoria (CALCUL pe cifre MĂSURATE)

| Ce | Cifra | De unde |
|---|---|---|
| VRAM liber înaintea arenei | 7 474 MiB | MĂSURAT os-620 (7 dec) și 11 dec |
| arena lot 6 | 4 689 MiB | MĂSURAT os-620; `Plan::bytes` dă același număr (T439a, T443a) |
| `acc` | 373 MiB | MĂSURAT (rândul `adunarea N = 2`, 7 și 11 dec) |
| o copie a zonelor lanțului **la lot 6** | **381 392 KiB = 372,5 MiB** (7 zone) | MĂSURAT 7 dec 11:05 (`ciclu-auto-20261207-1105.txt`, rândul 232) |
| aceeași copie la lot 2 | 266 208 KiB = 260,0 MiB | MĂSURAT 11 dec 18:03 (rândul 249) |
| VRAM liber înaintea copiilor, lot 6 × 2 | 2 024 MiB | MĂSURAT 7 dec 11:05 (după arenă + `acc` + zonele lanțului G) |

**Corectură la predicția OS-ului (P6-447):** OS-ul a socotit copiile cu 260 MiB — cifra de la **lot 2**. La lot 6 o copie are
372,5 MiB (zonele cresc cu lotul: dY-ul capului, perechile `-wqa`, sumele `-cst`, maximele `-pmax`). Socoteala corectă:

- liber înaintea copiilor la n = 4: 2 024 MiB − 2 zone de lot în plus (sub 1 MiB fiecare) ≈ **2 020 MiB**;
- 3 copii × 372,5 MiB = **1 117 MiB**;
- rămân ≈ **903 MiB** liberi după copii, adică **~647 MiB peste rezerva de 256 MiB** → **ÎNCAPE**;
- folosit în total ≈ 7 474 − 903 = **6 571 MiB ≈ 6,4 GiB** (OS-ul a scris ~6,1 GiB; verdictul „încape” rămâne același).

Marja e de ~647 MiB: o a cincea copie (n = 8 la lot 6) n-ar mai încăpea în rezervă (903 − 4 · 372,5 < 256) — de știut dacă
cineva cere vreodată lot 3 × 8 sau lot 6 × 8; pentru forma lui Kronos (24 de ferestre) nu trebuie.

## 3. Pasul (CALCUL pe cifre MĂSURATE)

- T(1) = 70,254 ms: martorul lot 6 de pe placă din aceeași zi (os-620, 7 dec 10:45).
- T(2) = 137,193 ms: lot 6 × adunare 2 pe placă (7 dec 11:05, mediana pe 10 pași, timpul plăcii).
- Fiecare micro-lot în plus = lanțul lui (înainte + înapoi, fără optimizator) + o adunare `acc = acc + g`:
  Δ = T(2) − T(1) = **66,94 ms**. Deci T(4) = T(2) + 2 · Δ = **271,1 ms pe pas** (24 × 512 = 12 288 de simboluri)
  = **~45 300 simb/s** pe placă.
- Kronos în Windows (39 115 simb/s, reperul din hub) face același pas de 24 de ferestre în 314,2 ms → OS-ul ar fi la
  **~116 %** din Windows. În bugetul de 2 ore al lui K1 (oprirea după ceasul rețetei, P6-435 f): ~26 560 de pași în OS
  față de ~22 920 în Windows (CALCUL; K1 judecă nota, nu pașii).
- Pasul întreg (cu procesorul): pe rularea lungă (două locuri de lot) a fost egal cu placa (11 dec, lot 2 × 2: 1 000 ‰);
  pe proba scurtă din 7 dec (10 pași, lot 6 × 2) 824 ‰. Informativ, nu intră în regulă.

## 4. Predicția și regula (scrise ÎNAINTEA probei; nu se schimbă după cifre)

Proba (rândul OS-ului, neschimbat): `test-placa --baza --pas-q8-adunare-2 --viteza-513 --lot-513 6 --pasi-513 200 --adunare-loturi-4`.
Rândurile citite de `c198_lot::judge` (T465):
- `adunarea N = 4 (--adunare-loturi-4, P6-447): zona acc … MiB in arena + K copii ale zonelor lantului, X KiB fiecare, in VRAM
  (Z zone fiecare, …; VRAM liber inainte F MiB) …`
- `pasii lungi (--pasi-513 200, …): R pasi rulati din 200; …`
- `greutatile la sfarsit: … citite, N care nu sunt numere`
- `timpul pe pas (median, 200 pasi): placa U us = …; pasul intreg W us = …`
- `REZULTAT TEST PLACA: … antrenare #513 pe placa (arena in VRAM): TRECE …`

| Nr. | Ce | Regula (mecanică) | Predicția mea |
|---|---|---|---|
| **R1** | memoria | DA dacă rândul `adunarea N = 4` are 3 copii, fiecare **360–390 MiB**, și F − 3 · copie ≥ **256 MiB**; NU dacă apare `NU INCAPE` / `nu incap` / `NU A RULAT` la #513 sau rămân < 256 MiB; altfel NEDECIS | DA, 90 %; F = 1 990–2 030 MiB, rămân 860–930 MiB |
| **R2** | rularea | DA dacă **200 / 200** de pași, **0** greutăți care nu sunt numere și `antrenare #513 … TRECE` în rândul REZULTAT; NU dacă lipsește oricare dintre ele, dar rândul REZULTAT există; NEDECIS fără rândul REZULTAT | DA, 80 % (prima dată 4 lanțuri într-o trimitere pe placă) |
| **R3** | viteza (doar informativ) | mediana plăcii în **263 000–279 000 µs** (271,1 ms ± 3 %) = ÎN BANDĂ; sub / peste se notează, nu pică nimic | în bandă, 70 % |

**Verdictul pasului 1.4 (partea Cyber-GPU):** „forma lui Kronos încape și merge pe placă” = **R1 DA și R2 DA**. Atunci rândul K1
(1.6) se poate face cu `--adunare-loturi-4`. R3 spune doar câți pași intră în bugetul de 2 ore. Dacă R1 = NU: varianta a doua din
PLAN-OS 1.4 („memorie mai puțină”) — de exemplu zonele lanțurilor A0 … A2 folosite pe rând în loc de 3 copii (cod nou în OS,
plan separat, nu acum). Dacă R2 = NU cu R1 DA: întâi rândurile OS-ului (ce lanț a căzut), nimic nou pentru placă de la noi.

## 5. Ce e nou pentru placă din partea Cyber-GPU

Nimic: niciun program nou, niciun registru nou, nicio comandă nouă. `Accum::micro_mixed` (n = 4) și `Plan::vadd_launch` sunt cele
de la sesiunile 388–389; OS-ul le pune în aceeași trimitere de 4 ori în loc de 2 (singurul lucru nou al probei, al OS-ului).
