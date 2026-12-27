# C-210 — planul până pe 5 ianuarie (partea A): ce e al Cyber-GPU, ce lipsește din listă, ordinea noastră

Sesiunea 527 (27 dec 2026, 12:10 ora României, cloud, fără placă). Pornită de nota centrului C-210 din 27 dec 11:07
(`centru/PLAN-5-IANUARIE.md`, partea A: „spuneți în PREDARE → centru ce lipsește din listă și ordinea voastră”).
Nimic nu a rulat pe placă din partea noastră; fără cod nou. Ce e citit din cod are fișierul și rândul.

## 1. Partea Cyber-GPU din A1–A8

| Punct | Ce e al nostru (biblioteca) | Gata la noi | Verdictul nostru (predicția scrisă înainte) |
|---|---|---|---|
| A1 urcarea pazei (proba GC, rulează acum, `cand-857g`) | `ScaleGuard` cu G, cheia G în punct (`367721c`) | da | GC-1…GC-5 (`predictie_C-210_garda_creste_proba.md`, `1178405`) + CGQ-2′ (`5d25032`), în prima sesiune după `REZULTAT.md` |
| A2 ZERO-ACC | nimic în cod: ce cere `acc` la pornire (T532, `c849731`) | da | ZQ-1…ZQ-3 (`nota-OS_C-210_zero_acc.md`) |
| A3 rândul nopții 16 × 768 | aceleași programe; poarta `model_mare` (16 ≤ 24 straturi) | da | nou, scris când apare CERERE DE PROBĂ a OS-ului (vezi L-2) |
| A4 oprire / reluare la 16 | semnătura punctului, K5, cheia G | da | CGQ-1 și CGQ-3 se pot judeca aici (punct scris cu G 250) |
| A5 notele și modelul pe stick | nimic, dacă notele nu folosesc placa | — | întrebare către OS (L-5) |
| A6 linie nouă de la zero | punctul fără chei ale pazei = la plafon (T531 CG-4); K5 dă „alte date”, pasul 1 | da | nou: paza din primii pași (L-3) |
| A7 ceasul ratei, întrebările reviziilor | ceasul nu e în bibliotecă | — | citim rândurile dacă centrul le pune în hub |
| A8 CI la fiecare candidat | CI-ul nostru verde (`c849731`); OS-ul ia biblioteca `367721c` (în `a9819f2`, după e25-revizie-motor `GC-a9819f2.md`) | da | FS-3 (cercetarea rapidă R-8, `cb9f0e6`) devine judecabil pe primul rând al nopții cu `a9819f2` sau mai nou |

## 2. Ce lipsește din listă (după ce știm din bibliotecă)

- **L-1 Tokenizerul (B5, prima dintre cele patru alegeri) e legat de bibliotecă.** Biblioteca primește azi **doar vocabular 16 384,
  context 512, E 768, 12 capete** (`nvidia-ga104/src/model_mare.rs` r. 93–97, `check_shape` refuză orice altceva, „nu e verificat
  de Cyber-GPU”); pierderea rapidă citește rânduri de **cel mult 16 384** de valori (`xent_r.rs` r. 2 și 38, la fel `xent_r3`);
  scara de pornire vine din vocabular (`train_step.rs` r. 4219, `loss_scale_for`). Un tokenizer cu alt vocabular (mai mare **sau mai
  mic**) e refuzat sigur (nimic scris pe placă), dar cere muncă nouă la noi: programele pierderii, poarta, socoteala I16 (1.280 MiB
  liberi la V 16 384), scara S de pornire, apoi o probă. Asta nu încape până pe 5 ianuarie fără să fie pe listă.
  **Propunerea:** alegerea tokenizerului se face cu V = 16 384 și context 512, sau Kronos ne dă V-ul până pe 29 dec și noi spunem în
  aceeași zi cât costă (CALCUL pentru memorie; programele noi = câteva sesiuni + probă pe placă).
- **L-2 Faza pe bucăți la 16 × 768 nu e măsurată.** I16 (1.280 MiB, 349,5 ms) a fost pe faza pe simboluri, cu loturi sintetice,
  fără ferestrele pachetului (`C-210_I16_VERDICT.md` §3). Proba A3 ar trebui să treacă peste trecerea bucăți → simboluri și să dea
  liberul pe ambele faze; tot ea judecă **R3b-1…3** (R-3 pe faza pe bucăți, NEDECIS din 26 dec) și **FS-3**. Predicția noastră
  (cu regula) o scriem înaintea probei, pe rândul exact din cererea OS-ului.
- **L-3 Paza în primii pași ai unei linii noi.** G = 250 și tot ce știm despre depășiri (1 eveniment în ~111.000 de pași) vin dintr-un
  model deja antrenat, reluat din 88.000. Din greutăți noi nu avem nicio cifră: normele din primii pași pot fi altele. Pentru A6
  propunem ca proba scurtă de la zero să numere refacerile din primii ~2.000 de pași, cu o regulă scrisă înainte (pre-înregistrarea
  Kronos, B1: G-ul și ce înseamnă „prea multe refaceri”). Biblioteca nu se schimbă pentru asta.
- **L-4 ZERO-ACC are o condiție.** Scrierea a doua a zerourilor poate lipsi fără niciun bit schimbat doar cu `--zone-comune` sau cu
  lungimea = `ctx` (ZA-1…3); fără zone comune și cu lungimea < `ctx` e nevoie de 0 (ZA-4). Dacă rândul nopții are mereu
  `--zone-comune`, e sigur; un rând fără ele trebuie fie să păstreze scrierea, fie să fie refuzat (hotărârea OS). De scris în regula A2.
- **L-5 Notele (A5) pe placă?** Dacă `run kronos --note-kronos` folosește placa prin biblioteca noastră, forma 16 × 768 trece poarta
  (`MAX_LAYERS` = 24) și nu e nimic nou la noi; dacă e altă cale, ne spune OS-ul. Întrebare, nu sarcină.

## 3. Ordinea noastră

1. **A1:** verdictul GC-1…5 și CGQ-2′ imediat ce `REZULTAT.md` al probei GC e în hub (regulile scrise înainte, neschimbate).
2. **L-1:** răspunsul lui Kronos despre vocabular (dacă e 16 384, nimic de făcut; altfel, socoteala în aceeași zi).
3. **A2:** ZQ-1…3 pe proba ZERO-ACC.
4. **A3:** predicția și regula pentru rândul de 16 × 768 (liberul pe ambele faze, R3b, FS-3, pasul) înaintea probei, apoi verdictul.
5. **A4:** CGQ-1 / CGQ-3 pe proba de oprire și reluare. **A6:** predicția pazei din primii pași (L-3), apoi verdictul.
6. A5, A7, A8: doar la cerere (citim, nu avem cod de schimbat).

## 4. Ce punem deoparte până după 5 ianuarie (fără lucruri noi în afara listei)

Rămân în tabelul predărilor, dar nu cerem probe și nu lucrăm la ele: K3 și K3-N, M-1 / M-2 (starea în RAM, P comun), VITEZA nr. 5,
C-206 p. 5 (placa în punte), C-209 peste 16 straturi. **Drumul de mărire (DP, G-1)** e nevoie doar dacă linia nouă nu pornește direct
cu 16 straturi (alegerea „16 straturi din prima”); cu pornire de la zero la 16, DP iese din drumul până pe 5 ianuarie.
