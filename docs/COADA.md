# Coada Cyber-GPU (coada unică)

Scrisă la curățenia C-192 (8 dec 2026). Aici intră **doar** ce vine dintr-o comandă a lui Adrian (`COMENZI.md` din hub) sau
dintr-un verdict pe o cifră de pe placă. C-157 („coada permanentă”) e închisă. Un rând care așteaptă o cifră de pe placă nu e
de lucru până nu vine cifra. Semne: `[ ]` liber · `[~]` în lucru · `[x]` gata · `AȘTEAPTĂ:` pe cine.

## Coada (în ordine; PLAN §7.2 din `sedinta/2026-12-08/PLAN.md`, C-192)

1. [x] **Curățenia** (C-192 nr. 1, SG-11): `stare/cyber-gpu.md` ≤ 40 de rânduri, `docs/IMPLEMENTATION_STATUS.md` ≤ 200,
   această coadă; istoria întreagă în `docs/arhiva/2026-12-08/` și în hub `arhiva/2026-12-08/cyber-gpu/`. Sesiunea 446.
2. [x] **Pachetul F7** [SG-1]: (a) proba de cauză — normele gradientului pe grupuri de greutăți la pașii ieșiți din ±5 %
   (§28.4, §30.2): unde pornește abaterea pe drumul înapoi (atenția unui strat sau altceva); (b) verdictul probei lungi (1 000 de pași martor +
   1 000 F7, lot 6, date reale) după regula LL-1…LL-3 (§29.3, scrisă înainte), citit mecanic în cod; (c) dacă se poate, în
   același pachet, măsurătoarea „dO lângă subnormale” (§28.5). Rândurile le face OS-ul (C-191 nr. 2, P6-409).
   Partea fără placă gata (sesiunea 446): regulile și predicțiile §30, citirea în cod `nvidia_ga104::f7_long` (T459), nota OS
   `integration/cyber-universe/C-192_F7_pachet.md`. **Verdict (sesiunea 448, os-647, §31): (b) PICĂ** — LL-1 și LL-2 trec,
   LL-3 pică (61 de pași ieșiți din ±5 %, cel mult 20); **(a) AltGrup** la toți pașii 1–10 → **F7 rămâne oprit**. (c) nemăsurat.
3. [—] **Nu se aplică** (F7 a picat la nr. 2). Rămâne de știut pentru centru: un singur reper Windows în `placa/record.json`.
   Textul vechi: **Dacă F7 trece (a) și (b):** propunerea către Adrian ca F7 să devină implicit, apoi lotul 12; recordul oficial pe date
   reale, la același lot ca reperul Windows; un singur reper Windows, scris de centru în `placa/record.json` (azi apar trei
   valori: 39 115 simb/s în `record.json` și altele în stări). AȘTEAPTĂ: nr. 2.
4. [ ] **Antrenarea în OS** (C-183): G1 / G2 / A0 pe placă, împreună cu OS-ul (O1 pasul 2, apoi P1); ferestre scurte dacă
   intră L3. AȘTEAPTĂ: OS C-191 nr. 7 (date reale de pe disc, după C-188).
5. [~] **Punct stabil nou** [SG-13 b]: un tag stabil nou pe `cyber-gpu` (din cloud nu se poate urca — îl pune centrul, cu
   Adrian); de verificat ce s-a ales de lanțul pe placă P7. Partea din cloud gata (sesiunea 447,
   `docs/C-192_NR5_PUNCT_STABIL_P7.md`): propus `89632df` (driverul din os-630), interfața doar adăugată; tag-ul vechi nu există
   pe GitHub; P7 niciodată început, plafon 1–3,5 % → recomandat nefăcut. AȘTEAPTĂ: centrul pune tag-ul.

6. [x] **C-197 nota 15:30** (centrul, 11 dec): ce înseamnă 0x20 la 60 °C (treapta 3A oprită de ceasul termic). Sesiunea 449,
   `docs/C-197_0X20.md`: 0x20 include temperatura memoriei (NVML), nevăzută în tablou → nu e dovedit fals; propunerea
   `Watch::observe_c197` (oprită implicit, T461). „Da”-ul lui Adrian: 11 dec 21:25. **Verdict 3A bis (sesiunea 450,
   `docs/C-197_3A_BIS_VERDICT.md`): nicio gardă (P3 DA), regula nedeclanșată → C-197 rămâne pentru treapta 4.**
   P1 / P2 nedecise. AȘTEAPTĂ: centrul copiază în hub rândurile C-197 ale raportului (citite cu `c197_verdict`, T462).
   Sesiunea 451: primul rând de rezumat C-197 din hub (P6-442): 1 întindere, 144 ms, 992 ‰, fără oprire; rândul pe întindere
   se pierde în OS → propunerea `integration/cyber-universe/C-197_rand_intindere.md` (`docs/C-197_P6-442_REZUMAT.md`, T463).
   Sesiunea 452: treapta 4 (noaptea 12→13) fără raport final → verdict parțial (`docs/C-197_TREAPTA4_VERDICT.md`, T464):
   regula nedeclanșată, rămâne pentru noaptea repetată; regula pentru `antrenare punct-513` scrisă înainte.
   Sesiunea 453 (nota centrului 13 dec 07:25: punctul de pe disc după pasul 400 000): **predicția 1 = DA** (85 %, împlinită),
   P2 / P3 nedecise, regula nedeclanșată (`docs/C-197_TREAPTA4_VERDICT.md` §5). AȘTEAPTĂ: noaptea repetată 13→14 (`61c14bd`).

7. [x] **C-198 pasul 1.4** (`PLAN-OS.md` din hub): cum încape forma lui Kronos (lot 12 × adunare 2 = 24 de ferestre pe pas) în
   memoria plăcii — lot 12 nu încape (lipsesc ~665 MiB, os 11 dec 18:20) → lot 6 × adunare 4 sau memorie mai puțină; proba:
   200 de pași în forma lui Kronos. Împreună cu OS-ul.
   Sesiunea 454: partea fără placă gata (`docs/C-198_1.4_LOT6_ADUNARE4.md`, `c198_lot`, T465): la lot 6 o copie a zonelor
   lanțului are 372,5 MiB (nu 260, cifra lotului 2) → 3 copii, ~903 MiB rămași, încape; pasul 271,1 ms (CALCUL). Regula R1–R3
   scrisă înainte. **Verdict (sesiunea 465, 16 dec, `docs/C-198_PROBA_16DEC_VERDICT.md`, T476): R1 DA, R2 DA, R3 în bandă → 1.4 TRECE.**
8. [x] **C-198 pasul 1.9, partea Cyber-GPU:** partea „pe bucăți” a rețetei lui Kronos în OS. Sesiunea 469
   (`docs/C-198_1.9_BUCATI_PRIN_RAM.md`, T485a–f): `batch_ram::via_ram_patches` + `Plan::with_batch_slots_patches`, bit cu bit în SIMULARE.
   Predat la OS (P6-519, pasul 2). AȘTEAPTĂ: legarea în OS; pe placă cere „da” separat (4 programe noi).
9. [x] **C-198 pasul 2.4:** ecranul rămâne viu cât antrenează placa (ce se poate fără să atingem calculul; antrenarea cel mult
   1 % mai lentă). Împreună cu OS-ul.
   Sesiunea 455: partea fără placă gata (`docs/C-198_2.4_ECRAN_IN_ANTRENARE.md`, `c198_ecran`, T466): placa nu simte ecranul
   (≤ 0,02 %); riscul e pe procesor (rafalele în BAR1, firele pe procesorul antrenării) → 4 propuneri OS; proba A/B și regula
   E1–E4 scrise înainte. AȘTEAPTĂ: proba OS (după 2.3 / propuneri) → verdictul cu `c198_ecran::judge`.
   Sesiunea 457: notele copiate în hub, `integrare/cyber-gpu/C-198/` (OS-ul programat nu citește repo-ul).
   **Verdict (sesiunea 465, 16 dec, T477): E1 DA, E3 DA, E2 NU (82 din 149 de cadre) → nu trece încă.** Predare → OS: scrierea pe
   ecran (~92 MB/s). **Verdict pe proba repetată (sesiunea 468, 17 dec, `cand-708f`, T482): E1, E2, E3 DA (144 din 144 de cadre) → 2.4 TRECE.**
10. [~] **C-198 pasul 3.8:** verdict după fiecare noapte în OS (căldură, memorie, erori ale plăcii); reîncercarea E10; apoi
   vitezele (după poarta 3.10).
   Sesiunea 456: regula N1–N4 și predicțiile scrise înaintea nopții 13→14 (`docs/C-198_3.8_VERDICT_NOAPTE.md`, `c198_noapte`,
   T467). AȘTEAPTĂ: raportul întreg al fiecărei nopți în hub → un verdict pe noapte; gata la 7 nopți cu verdict.
   **1 din 7: noaptea 1.7 (17 dec), N1–N3 DA (sesiunea 470).** **2 din 7: noaptea din 18 dec, toate DA (sesiunea 472, T488).**
   **3 din 7: noaptea 18→19 dec, toate DA (sesiunea 473, T489).** **4 din 7: 19 dec dimineața, toate DA (sesiunea 474, T490).**
   **5 din 7: 19 dec după-amiaza, toate DA (sesiunea 475, T491).**
   **6 din 7: noaptea 19→20 dec, din coada hub-ului, toate DA (sesiunea 476, T492).**
   **7 din 7: 20 dec, a doua rulare la rând în aceeași pornire, toate DA (sesiunea 477, T493) → partea „7 nopți cu verdict” e gata.**
   Registrul și predicțiile 3–7: `docs/C-198_3.8_NOPTILE.md`; C-203: verdictul în aceeași zi.
   Rămân, nu de lucru acum: N4 (reîncercarea E10; în cele 7 nopți n-a apărut niciun E10) AȘTEAPTĂ: primul E10 pe placă; vitezele AȘTEAPTĂ: poarta 3.10.
   Nota centrului C-197 14 dec 04:50 (puterea mică a nopții 13→14): sesiunea 458, `docs/C-197_NOAPTE_1314_PUTERE_MICA.md`,
   `c197_lent`, T468 — regula D1–D3 scrisă înaintea raportului; verdictul D1–D3 odată cu verdictul nopții.
   Nota centrului 14 dec 07:40 (noaptea 13→14 oprită de mână la pasul ~220 000; pasul 71 → 379 ms, heap +75 MiB / 20 000):
   sesiunea 459, `docs/C-197_SCURGEREA_513.md`: D1–D3 NEDECISE, 3.8 fără verdict (N1 / N3 NEDECIS, N2 NU).
11. [x] **C-197 nota 14 dec 07:40 — scurgerea din bucla #513** (cyber-universe și cyber-gpu): partea Cyber-GPU gata, sesiunea
   459: blocul pe pas era profilul nostru (`StepProfile::add_step`, 3 952 o pe pas) → limitat la 2 048 de pași într-un bloc,
   T469. Predarea → OS (rev nou + vectorii OS rezervați + testul QEMU de 50 000 de pași), regula R-S1…R-S3 scrisă înainte.
   AȘTEAPTĂ: noaptea următoare (cu reparația) → verdictul R-S1…R-S3 + 3.8.
   Sesiunea 460 (`docs/C-197_CAND691C_VERDICT.md`, `c197_scurgere`, T470): proba `cand-691c` (20 000 de pași, MĂSURAT):
   **R-S1 DA, R-S2 DA, R-S3 NEDECIS** (rulare de 25 min) → reparația confirmată pe placă. AȘTEAPTĂ: prima noapte lungă
   (după P6-470) → R-S1…R-S3 pe noapte + 3.8.
   Sesiunea 462 (`docs/C-197_CAND708A_VERDICT.md`, T472 / T473): proba P6-470 (`cand-708a`): **G1 NU, G2 NU, G3 DA**; cauza =
   cererile peste 4 KiB, 457 pe pas la noi → reparat la 53.
   Sesiunea 463 (`docs/C-197_CAND708C_VERDICT.md`, T474 / T475): proba `cand-708c`: **H1 DA, H2 DA, G2 DA, G3 DA, G1 NU**
   (112,1 %); cauza = `AdamW::scalars` al nostru, ~26 ns în plus la fiecare pas → reparat, aceleași numere la bit. AȘTEAPTĂ: 1.6
   (sau 20 000 de pași) cu rev-ul nou → G1.
12. [x] **C-201 p.3 — regula re-înregistrată pentru K1** (noaptea de stabilitate nu se mai repetă; 1.7 ține loc de ea).
   Sesiunea 461 (`docs/C-201_P3_K1_REGULA.md`, `c201_k1`, T471): N1–N3 cu capătul la bugetul rețetei (oprirea de urgență /
   `ore-max` = N3 NU), R-S1…R-S3, D1–D3 pe sferturi doar după R-S2 NU, sfatul înaintea nopții din 1.6 + G1; predicțiile
   scrise înainte. Nicio rulare în plus cerută: 1.6 e rularea minimă. **Găsit:** pachetul de pe stick (S181) e de 152 min →
   pentru 1.7 trebuie pachetul de noapte (întrebare la centru). AȘTEAPTĂ: raportul 1.6 → `c201_k1::judge` + `gate_for_night`.
   Sesiunea 465 (T478): **1.6 din 16 dec n-a făcut niciun pas** (rezerva de RAM a OS-ului prea mică pentru 6 × 4: 73 728 < 89 184
   KiB); nota → OS `integration/cyber-universe/C-198_proba_16dec_ram_si_ecran.md`. 1.6 repetat → `cand-708e`.
   Sesiunea 466 (`docs/C-201_1.6_CAND708E_VERDICT.md`, `c201_taiat`, T479): **1.6 a ajuns la bugetul rețetei (pasul 32 990), dar OS-ul
   s-a blocat înaintea raportului final → R-S3 DA, restul NEDECIS, G1 de necitit din rularea asta; sfatul pentru 1.7: NEDECIS.** Nota OS
   `integration/cyber-universe/C-201_1.6_raport_pierdut.md`. Sesiunea 467 (`docs/C-201_1.6_RAPORTUL_DE_PE_STICK.md`, T480): raportul de pe stick citit, predicțiile informative împlinite, verdictul
   neschimbat; nota OS `C-201_jurnalul_gol.md`.
   Sesiunea 468 (`docs/C-201_PROBE_17DEC_VERDICT.md`, T481–T484): **G1 DA** (100,1 %). Blocajul 1.6: jurnalul de 361 MB (6 × 4 scria fiecare pas
   pe disc, din limita noastră de 64 de rânduri) → `kronos_fast::step_routine`; nota OS `C-201_jurnalul_de_361_MB.md`. Sfatul pentru 1.7: DA doar cu
   reparația. Sesiunea 469: **reparația merge pe placă** (`cand-739c`, 777 707 octeți ≤ 2 000 000).
   **Verdict pe 1.7 (sesiunea 470, `docs/C-201_1.7_VERDICT.md`, T486): N1, N2, N3, R-S1, R-S3 DA; R-S2 NEDECIS** (rândurile ultimului sfert tăiate
   din raport; erau să iasă un DA fals, citirea reparată). **Sesiunea 471 (§6, T487): rândurile au venit → R-S2 DA (998 ‰); tot verdictul 1.7 e DA.**

13. [x] **C-205 p. 2 (partea Cyber-GPU): ce mărime de model încape pe placă și cât ține pasul**, pentru propunerea lui Kronos.
   Sesiunea 478 (`docs/C-205_MARIMEA_PE_PLACA.md`, T494, CALCUL): cu codul de azi doar 12 straturi × E 768 încape (16 straturi: lipsesc
   ~1,1 GiB); cu zonele lanțului pe rând (cod nou OS) 16 straturi la limită; cu 3 × 8 în plus, 20 de straturi. Copie în hub
   `integrare/cyber-gpu/C-205/`. Sesiunea 479 (cererea Kronos 22 dec 08:17: cât cod OS pentru 16 straturi; `docs/C-205_ZONE_COMUNE.md`, T495 SIMULARE):
   `Accum::micro_mixed_shared` + `first_copy` → un singur set de zone ale lanțului; OS ~60–120 de rânduri; pasul ~356 ms. Rămân, nu de lucru acum: C-205 p. 3 / p. 5 (rețete și viteze) AȘTEAPTĂ: o limită de învățare
   semnalată de Kronos / centru; o mărime nouă AȘTEAPTĂ: alegerea lui Adrian (atunci predicția și regula, înaintea probei).

14. [x] **C-206 p. 5 (partea Cyber-GPU): ce poate spune puntea despre placa video, doar citire.** Sesiunea 480
   (`docs/C-206_PLACA_PUNTE.md`, `gsp::card_view`, T496 9/9 SIMULARE): patru stări (LUCREAZA / TABLOU MUT / ODIHNA / LIPSESTE),
   MASURAT doar cu valoarea de cel mult 10 s; nota OS `integration/cyber-universe/C-206_placa_in_punte.md`; P1–P3 scrise înainte.
   AȘTEAPTĂ: legarea în OS (p. 5, după p. 3 și 6), apoi proba → verdictul P1–P3.

15. [x] **C-209 (partea Cyber-GPU): pregătirea din timp pentru modelul mai mare** (16–20 de straturi × E 768 pe 8 GB; zonele comune,
   memoria, verificările), doar SIMULARE și oprit implicit. Sesiunea 481 (`docs/C-209_MODEL_MARE.md`, `model_mare`, T497 6/6): zonele comune
   la bit și la n = 8 și la 8 / 16 straturi; memoria și poarta în bibliotecă; 16 și 20 de straturi încap la 3 × 8 cu zonele comune.
   Nota OS `integration/cyber-universe/C-209_model_mare.md`. AȘTEAPTĂ: limita de învățare semnalată de Kronos + „da”-ul lui Adrian;
   atunci predicția și regula probei scurte, înaintea cifrei.

16. [x] **C-210 M-1 p. 1 (partea Cyber-GPU): starea de antrenare în RAM, ca să încapă un Kronos de ≥ 196 M pe 8 GB** (Adrian 23 dec
   09:06 „Da”; pragurile centrului în `studiu/2026-12-23_programul-x10/PROBE-1.md`). Sesiunea 482 (`docs/C-210_M1_STAREA_IN_RAM.md`, T498 6/6
   SIMULARE): formele V și MV, aceiași biți ca azi; 26 × 768 încape la 3 × 8 (V +523, MV +1 226 MiB). AȘTEAPTĂ: proba scurtă a OS-ului
   (pasul 2) și rândul centrului (pasul 3) → verdictul M-1a/b/c.

17. [x] **C-210 G-1 (partea Cyber-GPU): mărirea 12 → 16 × 768 din modelul antrenat păstrează notele** (nota centrului 23 dec 09:13).
   Sesiunea 482 (`docs/C-210_G1_MARIREA.md`, T499 5/5): `model_mare::grow`, pierderile pe rânduri identice la bit după mărire (SIMULARE).
   AȘTEAPTĂ: proba G-1a (Kronos + OS) și mărirea aprobată (C-205 p. 3, „da”-ul lui Adrian).

18. [x] **C-210 / C-205, nota centrului 10:40: drumul de mărire pe placă** („G-1 și drumul de mărire pe placă devin prioritare după
   ce e în lucru M-1”; Adrian 10:40: 16 × 768 din modelul antrenat). Sesiunea 483 (`docs/C-210_DRUMUL_DE_MARIRE_PE_PLACA.md`, T500 5/5
   SIMULARE): mărirea + zonele comune + 3 × 8 + starea pe placă, la bit; `model_mare::judge_grow_probe` (DP-1…DP-4, scrisă înainte).
   AȘTEAPTĂ: legarea în OS (`integration/cyber-universe/C-210_drumul_marit.md`) și proba DP pusă de centru → verdictul DP.

19. [x] **Predarea `e25-revizie-motor` (hub, 23 dec 17:53; Echipa 25, „da”-ul lui Adrian 16:44): K1 tăierea normei la adunare, K4 copia
   `acc = g`.** Sesiunea 484 (`docs/C-210_K1_TAIEREA_LA_ADUNARE.md`, T501 4/4 SIMULARE): K1 real (OS taie la 0,5 / 0,25), paza `check_clip`,
   `clip_threshold`, `micro_mixed_shared_all`. Nota centrului 18:06 la C-210 („K1 pe partea ta + testul”) acoperită de aceeași lucrare.
   Reparația în OS: P6-593 `36dee32` (`cand-801k`).
   **Verdict (sesiunea 491, `docs/C-210_K1_VERDICT_M-A.md`, T508 3/3, MĂSURAT): noaptea M-A faza întâi (`cand-801k`): R-K1a DA** (tăierea la 1,000,
   `check_clip: DA`, jurnalul x1000 = 1000); **R-K1b NEDECIS** (K-C1 a pornit din alt model, nu e „aceeași rulare fără reparație”).
20. [x] **Nota centrului 18:06 la C-210, restul (în ordine):** K2 (punct de control scris și cu NaN în m, v), K5 (reluarea fără amprenta
   datelor) — rândurile sunt în OS (`gpu_i14.rs`); partea noastră = verificările în bibliotecă (finitudinea w / m / v, amprenta în semnătură)
   + testele, nota OS; apoi K3 (`q8_div.glsl`, NaN prin `clamp` — doar ce se poate fără program nou pe placă, altfel predicție + cerere).
   Sesiunea 485 (`docs/C-210_K2_K5_K3.md`, predicțiile în `fd15b3d`, T502 3/3 SIMULARE / MODEL): `ckpt_guard` (K2 NaN în m / v refuzat la
   reluare, punctul stricat scris alături; K5 amprenta datelor în semnătură, strict) + modelul plăcii pentru `q8_div.glsl` (K3: NaN și ±inf
   → −127, mascate). AȘTEAPTĂ: legarea în OS (`integration/cyber-universe/C-210_K2_K5_K3.md`) și proba K3 cu `q8_rows` neschimbat (cerere).
21. [x] **Nota centrului 18:06, `VITEZA.md` din revizie, cele două fără risc:** greutățile rotunjite o dată pe pas (aceiași biți, −2 %) și
   adunarea în coada produselor (−1,6 %, −374 MiB, ajută M-1); întâi SIMULARE la bit, predicția înainte; restul doar cu măsurare cerută centrului.
   Sesiunea 486 (`docs/C-210_V4_GREUTATI_O_DATA.md`, predicțiile în `9c8a0bc`): **nr. 4 gata în SIMULARE** — `grad_accum::weights_once`
   (+ semnele `weight_copy_mask_q8` / `_tags`, `StepProfile::tags`), T503 la bit, 12 QMD mai puțin pe pasul 6 × 4 (~−5,4 ms DEDUS).
   AȘTEAPTĂ: legarea în OS (`integration/cyber-universe/C-210_V4_greutati_o_data.md`), apoi proba R-V4a/b cerută centrului.
   **Nr. 5 verificat, nu e „fără risc”:** −374 MiB CALCUL confirmat, dar cere ≥ 3 programe noi (NAK) → rândul 21b.
21b. [x] **VITEZA nr. 5, adunarea în coada produselor** (din nr. 21, plan în `docs/C-210_V4_GREUTATI_O_DATA.md` §3): în pași, opriți
   implicit — (1) `colsum_tab` „adună” + SIMULARE la bit; (2) coada dW pe 8 biți; (3) `cap-dW` + regula tabelului de simboluri; (4) planul
   fără `g` separat (−374 MiB), proba pe placă cerută centrului. Predicția fiecărui pas înaintea codului lui. După nr. 22, dacă centrul nu
   schimbă ordinea (nr. 22 = M-1 / M-2, gata în sesiunea 487). **Pasul (1) gata** (sesiunea 488, T505 5/5 SIMULARE, `colsum_tab_add`,
   `docs/C-210_V5_ADUNAREA_IN_COADA.md` §1). **Pasul (2) gata** (sesiunea 489, T506 4/4 SIMULARE / CALCUL, §2): coada dW
   adună în `acc` cu `mm_s8_v9n_nt_rs_res` de azi (`res = C`), **fără program nou**. **Pasul (3) gata** (sesiunea 490, T507 4/4
   SIMULARE / CALCUL, §3): `mm_tc_v10_tn_add` (program nou, `e770b1bb…`); tabelul de simboluri în 2 ulp ale sumei termenilor (la limită), restul la bit;
   varianta A fără program nou (−326 MiB) notată; **Pasul (4a) gata** (sesiunea 492, T509 4/4 CALCUL, §4): **varianta A** aleasă (biți neschimbați, 1 program nou); `g` devine locul sumei, `tab` 48 MiB pentru tabel (−325,96 MiB); harta lui `g` acoperă 100 %; listele dinaintea lui `finish` + 146 de semne. **Pasul (4b) gata** (sesiunea 494, T510 2/2 SIMULARE / CALCUL, §5): `finish_no_g` + paza `check_no_g`; pasul întreg n = 4, 3 pași, 12 loturi, lanțul OS cu capul **la bit** cu azi; #513: 48 dW + `colsum_tab`, 146 de semne. AȘTEAPTĂ: legarea în OS (`integration/cyber-universe/C-210_V5_fara_acc.md`), apoi proba R-V5a…c cerută centrului.
22. [x] **Nota centrului 18:40 la C-210 (proba M-1 NU A RULAT):** partea de motor a punctelor (1)–(3) (starea în RAM fără memoria de sub
   4 GiB; fiecare formă își cere doar memoria ei; „nu încape” în loc de „argument invalid”) — ce e în bibliotecă; apoi **M-2** de la cercetaș
   („P comun refăcut”, `new_p_only_tiles3` / `with_recompute`): verificarea socotelii (+720 MiB la 26 × 768 fără nimic în RAM) și, dacă stă,
   pregătirea cu pragul cercetașului scris înainte (12 × 768: pierderea după 200 de pași la bit, viteza ≥ 90 %; 26 × 768 la 3 × 8: 200 de
   pași cu ≥ 300 MiB liberi, pierderea în scădere).
   **Sesiunea 487 (`docs/C-210_M2_P_COMUN.md`, T504 8/8 SIMULARE / CALCUL):** biblioteca primea deja adrese peste 4 GiB (limita e în OS); `admit` (fiecare
   formă cu memoria ei), `gate` („NU INCAPE”, lipsesc 282 MiB); socoteala cercetașului confirmată (+720 / +618 MiB), P comun = azi la bit, și cu starea în RAM.
   Predat la OS. AȘTEAPTĂ: legarea în OS, apoi proba M-1 reluată și proba M-2 (centrul).
23. [x] **Nota centrului 24 dec 07:44 la C-210 (noaptea 24 → 25):** (a) 16 × 768 la 6 × 4 pe `cand-801m` fără starea în RAM, (b) notarea de ~132 min,
   (c) probele scurte de azi. **Sesiunea 495 (`docs/C-210_B16_6x4.md`, T511 1/1 CALCUL):** pe `cand-801m` NU; cu zonele comune LA LIMITĂ (+201 MiB la 7 372).
   AȘTEAPTĂ: liberul MĂSURAT din proba M-1.
24. [x] **Nota centrului 24 dec 11:42 la C-210:** M-1 pe `cand-801n` (Q-23) oprit de ceas — (1) blocată?, (2) de ce fără `pe parcurs`, (3) ce ceas.
   **Sesiunea 496 (`docs/C-210_M1_CEAS.md`, DEDUS / CALCUL):** nu se vede blocare (lucra la ~42 min); proba nu scrie `pe parcurs` și nu are rutina jurnalului
   (~16,7 ms pe rând, os-386) → ~30–55 min; ceas 120 min sau propunerea OS (45 min); R-C1 / R-C2 scrise înainte. AȘTEAPTĂ: proba M-1 reluată (centrul).
25. [x] **Nota centrului 24 dec 12:57 la C-210 (revizia motorului, `M1-BLOCAT.md`):** centrul nu reia M-1, M-2, V4 până nu sunt în stare rândurile de listă + ceasul.
   **Sesiunea 497 (`docs/C-210_M1_RANDURI_LISTA.md`, CITIT / CALCUL):** drumul A (azi, `cand-801n`): M-1 `ceas 120`, M-2 `ceas 120` doar după verdictul M-1, V4 `ceas 30`;
   drumul B (cu propunerea OS): `ceas 45`; M-2 are aceeași lipsă (CITIT); R-C3 scrisă înainte. AȘTEAPTĂ: centrul pune rândurile.
26. [x] **Nota centrului 24 dec 15:49 la C-210 (A2 oprită la pasul 90.290, norma NaN):** (1) unde apare primul nefinit, (2) paza, (3) `budget_513_line`, (4) coada după 2 ESUAT.
   **Sesiunea 498 (`docs/C-210_NAN_A2.md`):** `nefinit::locate` + `opt_split` / `ScaleGuard` (oprite implicit), T512 2/2 SIMULARE; patch OS pentru (3) și (4) în
   `integration/cyber-universe/C-210_nota1549/`. Reluarea de la 16:03: NaN iar la 90.290, aceeași pierdere (MĂSURAT, determinist). AȘTEAPTĂ: legarea în OS + proba `--nefinit-unde`, Kronos pentru gardă.
27. [x] **Nota centrului 24 dec 18:01 la C-210 (NaN-ul lui A2):** „CERERE DE PROBĂ” cu rândurile de diagnostic, fără scriere peste punctul 88.000.
   **Sesiunea 499 (`docs/C-210_NOTA1801_CERERE.md`, T513 SIMULARE: S1–S3 DA, S4 NU):** (a) = CERERE be9219b (OS); (b) rândul (a) + `--scara-513 8192` (nimic scris);
   `probe_scale`, `check_scale_pair`; patch OS `integration/cyber-universe/C-210_nota1801/`. AȘTEAPTĂ: legarea în OS, apoi proba (centrul).
28. [x] **Nota centrului 24 dec 20:53 la C-210 (M-1 MĂSURATĂ pe `cand-834a`):** verdictele pe regulile noastre și ce înseamnă cele 61,5 ms pentru pasul rapid.
   **Sesiunea 500 (`docs/C-210_M1_VERDICT.md`, T514 3/3):** M-1a DA (V, MV); M-1c NEDECIS (175 / 200, liberul lipsește); M-1b pe pasul rapid CALCUL: V 81,6 % DA, MV 68,8 % NU;
   R4, R5 DA; R-C2 NU. Pasul probei 7,2 s = `mm_tc` vechi (`pack_mixed`, 1,03 TFLOP/s), nu lanțul rapid. AȘTEAPTĂ: rândurile OS (M-1c întreg, M-1b pe drumul #513), centrul.

29. [x] **Notele centrului 24 dec 21:18 și 21:27 la C-210 (ECONOMIA MOTORULUI, ordinul lui Adrian 21:14):** (1) tabelul bugetului la forma nopții
   (memoria zonă cu zonă, cu durata de viață; timpul pe feluri de lansări); (2) R-1: ce mai rămâne după zonele comune; (3) R-3; (4) R-4 la 12 / 16 / 26
   de straturi față de mutarea în RAM; (5) R-5 (generarea); (6) aceeași matrice de vocabular.
   **Sesiunea 501 (`docs/C-210_ECONOMIA_MOTORULUI.md`, T515 2/2 CALCUL; B1, B3, B4 DA; B2, B5, B6 NU la literă):** socoteala centrului bună (1 964 de lansări pe pas,
   nu 853); R-3 nou: ~390 MiB fără niciun număr schimbat (`dlogits` 192 nescris, `dwide` 36 neatins, zonele înapoi în locul lui `logits`); R-4 de 6–9 ori mai ieftin
   pe MiB decât RAM; R-5 deja ținut pe placă (K / V 36 MiB); vocabularul: aceeași matrice. AȘTEAPTĂ: „da”-ul centrului pentru R-3 în bibliotecă (SIMULARE la bit), apoi OS.

30. [x] **Nota centrului 24 dec 22:05 la C-210 (proba V4 + zonele comune pe `cand-834b`, 21:33–21:51):** verdictul nostru; ce cumpărăm cu cei 1 117 MiB
   (16 × 768 și 26 × 768 cu starea pe placă; un lot mai mare cu mai puține adunări).
   **Sesiunea 502 (`docs/C-210_V4_ZONE_COMUNE_VERDICT.md`, T516 1/1 CALCUL, C1–C10 DA):** zonele comune DA, R-V4b DA (−5,7 ms), R-V4a NEDECIS (rata după ceas);
   liberul ≈ 7 454 MiB; 16 × 768 6 × 4 LA LIMITĂ +283 (R-3 → +673); 26 × 768 doar 3 × 8 + P comun; 12 × 2 ~7,7 % pe simbol, nu încape fără P comun + R-3.
   AȘTEAPTĂ: rândurile M / Z / O cu rată fixă (OS); „da”-ul centrului pentru R-3.

31. [x] **Nota centrului 24 dec 22:39 la C-210, punctul (2):** PREDARE → OS pentru R-3, întâi partea sigură (`dlogits` 192 + `dwide` 36 MiB), cu proba și predicția.
   **Sesiunea 503 (`docs/C-210_R3_ZONE_MOARTE.md`, T517: 7 DA, R3-2 NU la literă):** `Plan::with_dead_zones_out` + `dead_zones::check`, −228 MiB (CALCUL), la bit (SIMULARE);
   nota OS `integration/cyber-universe/C-210_R3_zone_moarte.md`. AȘTEAPTĂ: legarea în OS și proba R3a (centrul); apoi partea „probabil” (162 + 9 MiB) și punctul (5) al notei.
32. [x] **Nota centrului 25 dec 07:51 la C-210 (locul NaN-ului găsit pe placă, `cand-834c`):** verdictul față de predicția noastră, pricina, paza
   potrivită cu proba și predicția scrise înainte; dacă proba (b) mai are rost. Sesiunea 504 (`docs/C-210_NAN_VERDICT_A.md`, predicțiile în `935645f`,
   cod în `43c9d92`, T518 2/2 PROCESOR): „mai jos” DA, capul NU, micro-lotul NEDECIS; suma f32 a deplasărilor NU e pricina (e plasa); probabil dS f16;
   paza P3 (`after_norm_redo`) + `qkv_columns`; (b) DA, următoarea. AȘTEAPTĂ: proba (b) (centrul), apoi A / B-ul lui Kronos.
33. [x] **PREDAREA e25-revizie-motor `R3-LEGAT-OS.md` (25 dec 08:50, prin centru → cyber-gpu):** L-1 + §3 + observația mică.
   Sesiunea 505 (`docs/C-210_R3_ZONE_MOARTE.md` §6, T517 2/2 PROCESOR): paza ordinii `dlogits` < `dwide` în `with_dead_zones_out` (refuz nou, drumul bun neschimbat);
   §3 = verdictul nostru; L-1 / L-2 = cod OS (observația în `integration/cyber-universe/C-210_R3_zone_moarte.md`); L-3 (R-3 pe bucăți) AȘTEAPTĂ nota centrului.

34. [x] **Nota centrului 25 dec 10:05 la C-210 (trei predări ale reviziilor, înaintea rândului nopții):** (2) GR-1…GR-3 (+ GR-6, GR-7 / GR-8) legate de paza P3,
   în bibliotecă (`InvScaleWord`, `after_step`, `meta` / `resumed`, `guard_flags_ok`), T519 G1–G6 DA (SIMULARE + PROCESOR); (1) R25-1 / L-1 = cod OS, rândul pazei fără
   `--zone-comune --greutati-o-data --fara-zone-moarte` până la reparație; (3) NEFINIT-A §2–§5 erau în verdictul 504, afară de §5.4. Nota OS: `integration/cyber-universe/C-210_nota1005/README.md`.
35. [x] **NEFINIT-A §5.4 (din aceeași notă, punctul 3):** contorul pe pas al scărilor pe 8 biți căzute la 1,0 de la un maxim nefinit (K3, gunoi finit neprins de pază) — pe placă,
   nu pe gazdă: întâi socoteala cât costă (o adunare în programul scării), apoi cererea către centru. Și **R-8 „Triunghiul împăturit”** (nota 09:56, doar socoteala).
   Gata (sesiunea 508, `docs/C-210_K3_CONTOR_R8_TRIUNGHI.md`, T520 2/2 CALCUL): contorul +0,042 ms (K3C-3 NU), propus K3-N / K3-Z; triunghiul pe plăci −378 MiB la 12 straturi, înaintea „P comun”.
36. [x] **Notele centrului 25 dec 10:37 / 11:54 la C-210 (proba M / Z / O / Z-R3 pe `cand-834e`):** verdictele R-V4a DA, R-V4b DA, R3a-1 DA, R3a-2 DA (+228 MiB) —
   R-3 sigur și VITEZA nr. 4 TREC; răspunsul despre `--faza-bucati` (sigur / probabil). `docs/C-210_R3_V4A_VERDICT.md`, sesiunea 507.
37. [x] **L-3 (nota 10:37: „DA, fă R-3 și pe planurile de bucăți”):** `with_dead_zones_out` pe planul pe bucăți + un test SIMULARE (zone comune + `weights_once` + R-3 pe
   `new_patches_resident_tiles3`, la bit cu martorul), predicțiile scrise înainte. Ordinea centrului: după paza NaN și R25-1 (OS).
   Gata (sesiunea 510, `docs/C-210_L3_R3_PE_BUCATI.md`, T522 3/3): biblioteca merge neschimbată pe bucăți (−57,0005 MiB la #513; L3-1 NU la literă, +512 = golurile),
   L3-2…L3-6 DA (SIMULARE la bit, `check` DA, fereastra fără pagini); nota OS `integration/cyber-universe/C-210_L3_R3_pe_bucati.md`.
39. [x] **Nota centrului 16:11 la C-210: R-8 triunghiul pe plăci 256 × 576** — cele 3 programe + SIMULARE la bit, predicția înainte; apoi predarea către OS
   (după L-3, în ordinea notei).
   Pasul 1 gata (sesiunea 511, `docs/C-210_R8_TRIUNGHI.md`, predicțiile în `0424037`, T523 4/4 SIMULARE): `attn_fwd_tc_pm_fold`, `attn_back_tile_tc16_v4_pm_fold`,
   `attn_back_tile0_tc_v5_fold`; R8T-1, 2, 4–8 DA, **R8T-3 NU** (înainte: 128 de registre, nu ≤ 120). **Pasul 2 (următorul):** `Plan::with_folded_p` (zonele `p`
   împăturite, arena mutată ca la R-3) + înlocuirea celor 3 programe în lista împachetată (QMD-ul de 128 la cel înainte; refuz dacă alt program al atenției atinge P),
   SIMULARE pe pasul întreg la bit; apoi nota OS și PREDAREA.
   Pasul 1b gata (sesiunea 512, §5 al aceluiași document, predicțiile în `e100840`, T524 4/4 SIMULARE): noaptea are `-pmax`, nu `-pmax2` → `attn_fwd_tc_fold`
   și `attn_back_tile_tc16_v4_fold` (fără `-DPMAX`); R8T-9…R8T-14 DA. Pasul 2 se face pe acestea (+ `attn_back_tile0_tc_v5_fold`).
   Pasul 2 gata (sesiunea 513, §6 al aceluiași document, predicțiile în `11f5e29`, T525 6/6 CALCUL + SIMULARE): `Plan::with_folded_p` (−378,0000 MiB la #513)
   + `attn_fold::finish_folded` (36 de QMD-uri pe lista nopții; pasul întreg la bit în SIMULARE); R8T-15…R8T-20 DA. Nota OS `integration/cyber-universe/C-210_R8_P_impaturit.md`, PREDAREA în hub.
38. [x] **PREDAREA e25-revizie-motor `GARDA-GR-CITIRE.md` §3 (GG-1…GG-5) + `PROBA-MZO-R3.md` RP-7 (prin centru → cyber-gpu, `stare/e25-revizie-motor.md`):**
   locurile unde S intră în OS în afară de cuvânt și normă, înaintea legării `--garda-scara`. Sesiunea 509 (`docs/C-210_GARDA_GG.md`, predicțiile în `8a1d617`, T521 4/4 PROCESOR):
   `require_step_scales` (GG-1), `confirm_at` (GG-2), `scale_key_without_guard` (GG-4), `guard_start` (GG-5: paza cu plafonul = S-ul lui `--scara-513`); GG-3 și RP-7 = cod OS,
   în nota `integration/cyber-universe/C-210_nota1005/GG.md`.

40. [x] **Nota centrului 26 dec 04:02 la C-210 (proba pazei `--garda-scara` pe `cand-834i`):** verdictul G1–G4 (scris înainte, 25 dec 08:10) și întrebarea
   „de ce 8.192 n-a ajuns aici, când la (b) trecuse; ce podea e sigură”. Gata (sesiunea 514, `docs/C-210_GARDA_PROBA_VERDICT.md`, T526 3/3 PROCESOR):
   G1 DA, **G2 NU** (3 refaceri, până la 2.048), G3 DA, G4 NEDECIS (sha256 la capăt necitit); la (b) greutățile erau altele; podeaua 1.024 rămâne, nicio scară fixă.

41. [x] **Nota centrului 26 dec 05:06 la C-210 (probele L-3 pe `cand-834i`):** întrebarea „de ce L3-B nu are rândul `check … DA` și `liber dupa arena`” +
   închiderea G4. Gata (sesiunea 515, `docs/C-210_L3_VERDICT.md`): lipsa e firească (rândul se scrie doar la capăt; `check` a rulat pe pasul 88.001 și a trecut);
   G4 DA; nota OS `integration/cyber-universe/C-210_L3_check_la_NaN.md`.

42. [x] **Nota centrului 26 dec 07:06 la C-210 (proba R8P pe `cand-834j`, rezultatul `rezultate/2026-12-26-workstation-r8p/`):** verdictul R8P-1…3
   (scris înainte, `11f5e29` / `b6f38fa`). Gata (sesiunea 516, `docs/C-210_R8P_VERDICT.md`): **TRECE** — R8P-1 DA (RP-1 la bit), R8P-2 DA (+378 MiB), R8P-3 DA (−0,10 %);
   predicția R8N-1…4 pentru rândul de noapte cu R-8 + R-3 + paza; nota OS `integration/cyber-universe/C-210_R8_rand_dupa_prima_lista.md`.

43. [x] **Notele centrului 26 dec 09:15 / 09:25 / 09:31 / 09:44 la C-210 (proba P624; „da”-ul lui Adrian pentru noaptea 2; a doua părere a proiectului de idei):**
   verdictul P624, predicțiile pentru proba scurtă a rândului de noapte și pentru încăperea 16 × 768 cu toate economiile, costul reparației țintite (straturile 0–1 pe 32 de biți).
   Gata (sesiunea 517, `docs/C-210_NOAPTEA2_PREDICTII.md`, predicțiile în `b032239` înaintea testului T527): P624-1 / 2 DA (+0,67 %); R8N neschimbat;
   T527 CALCUL: 16 × 768 6 × 4 ÎNCAPE (+1.015 MiB) cu R-3 + R-8; reparația: +0 MiB, A +1…+5 ms (altă matematică), B +0,1…+0,8 ms (la bit fără depășire).
44. [x] **Nota centrului 26 dec 13:48 la C-210 (probele P626 + P626b pe `cand-834m`):** verdictul R8N pe P626b și întrebarea „de ce R-8
   costă +3 % pe faza a doua”. Sesiunea 519 (`docs/C-210_P626_VERDICT.md`, predicțiile FS `10175bc` înainte; T528): **R8N NEDECIS** (lipsesc
   RP-1 și rândul de capăt; nimic nu contrazice), R8N-4 NU (+3,3 %); costul e pe procesor (`finish_folded` ~11 ms pe pas pe drumul critic al
   rândului nopții, ascuns pe forma de bază) → cercetarea „nimic altceva nu numește P” făcută de ~8× mai iute, la fel ca înainte (FS-1 DA,
   FS-2 DA 0,28 ms pe listă). FS-3 AȘTEAPTĂ: OS ia biblioteca, apoi rândul nopții.
45. [x] **Nota centrului 26 dec 14:36 la C-210 (noaptea 2 a pornit pe `cand-857a`):** predicția pentru noapte (câte refaceri ale pazei, la ce pași),
   scrisă înaintea raportului. Sesiunea 520 (`docs/C-210_NOAPTEA2_REFACERI_PREDICTII.md`): N2-1…N2-6 cu regulile; verdictul după raportul nopții (S248).
46. [x] **Nota centrului 26 dec 17:10 la C-210 (noaptea 2 terminată curat):** verdictul față de predicție, de ce 2.048, urcarea mai scurtă.
   Sesiunea 521 (`docs/C-210_NOAPTEA2_VERDICT.md`, predicțiile T529 în `d4e5eef` înainte): **N2-1…N2-5 DA, N2-6 NEDECIS**; vârful 16–32 (4×–8× peste f16
   la 16.384), izolat (1 pas din ~111.000 la plafon); M = k · G → propus G = 250 (M 750), oprit implicit, nimic nou în bibliotecă; T529 4/4 CALCUL.
   Nota OS `integration/cyber-universe/C-210_garda_urcarea.md`. AȘTEAPTĂ: hotărârea lui Kronos / Adrian pe G.

47. [x] **Nota centrului 26 dec 20:52 la C-210 („da”-ul lui Adrian: urcarea pazei G = 250, oprită implicit, probată întâi pe placă):**
   predicția și regula probei scurte (i) / (ii). Sesiunea 522 (`docs/C-210_GARDA_CRESTE_PROBA.md`, predicțiile în `1178405` înaintea testului T530):
   GC-1…GC-5 (trece doar cu GC-1…3 DA), o singură listă ca `cand-834i` + `--garda-creste 250`; T530 4/4 CALCUL. AȘTEAPTĂ: proba (centrul, după I16).

48. [x] **Predarea e25-revizie-motor `GARDA-CRESTE-71eb14a.md` (26 dec 23:29), sub C-210 20:52 („da” G = 250, oprit implicit):** §1 lista probei GC
   nu pornește din 88.000 pe discul de azi (refuz R10-1, nimic scris) → susținem calea A (cuvânt OS care citește copia `deoparte/`), predicțiile GC
   neschimbate; §4 cheia G în punct. Sesiunea 523 (`docs/C-210_GARDA_CHEIA_G.md`, predicțiile în `1b2a90c` înaintea testului T531): `garda_creste`,
   `meta_with_grow`, `resumed_with_grow`, `grow_key_line`; T531 6/6 CALCUL. Nota OS `integration/cyber-universe/C-210_garda_cheia_g.md`. AȘTEAPTĂ: legarea în OS.

49. [x] **Nota centrului 27 dec 00:39 la C-210 (proba I16 pe `cand-857e`, `rezultate/2026-12-27-workstation-i16/`):** verdictul I16-5…I16-7
   (scris înainte, `C-210_NOAPTEA2_PREDICTII.md` §3): **3 DA** (liber după arenă 1.280 în 1.100–1.450; rândul ține, `rescrise 16/16/16`; pasul 349,5 ms),
   trece; cu I16-1…4 7 / 7 DA. Marja porții la liberul măsurat = cea socotită (1.035), liberul după arenă −11 MiB față de socoteală.
   FS-3 tot NEDECIS (`2e57096` pe `b6f38fa`). Fără cod. Nota `docs/C-210_I16_VERDICT.md`.

50. [x] **Predarea e25-revizie-motor `ZERO-ACC.md` (27 dec 05:31): scrierea a doua a zerourilor în `acc` la pornire (~66 / ~85 s, cod OS).**
   Partea bibliotecii: ce trebuie să fie în `acc` înaintea pasului 1. Sesiunea 525 (`docs/C-210_ZERO_ACC.md`, predicțiile în `f469782` înaintea testului):
   **T532 16/16 SIMULARE, ZA-1…ZA-4 DA** — cu zone comune sau cu lungimea = `ctx`, gunoiul din `acc` nu schimbă niciun bit; doar fără zone comune și
   cu lungimea < `ctx` e nevoie de 0. Biblioteca neschimbată. Nota OS `integration/cyber-universe/C-210_zero_acc.md` (ZQ-1…3). Proba pe `cand-857i`: TRECE (nr. 57).

51. [x] **Predarea e25-revizie-motor `CHEIA-G-84701ee.md` (27 dec 08:30): „noaptea cu G = 250 din 117.064” nu e o reluare pe codul OS de azi.**
   Sesiunea 526 (`docs/C-210_CHEIA_G_ERATA.md`): ERATĂ la CGQ-2 / nota cheii G / verdictul nopții 2 §5 (partea bibliotecii corectă, presupunerea despre OS
   greșită); CGQ-2′ nou, scris înaintea probei (copia 88.000 la proba GC); §4 al reviziei confirmat pe bibliotecă (T531 CG-4). Fără cod. AȘTEAPTĂ: legarea
   cheii G în OS și proba GC; drumul unei nopți cu G = 250 îl aleg Kronos și Adrian.

52. [x] **Nota centrului 27 dec 11:07 la C-210 (`centru/PLAN-5-IANUARIE.md`, partea A): ce lipsește din listă și ordinea Cyber-GPU.**
   Sesiunea 527 (`docs/C-210_PLAN_5_IANUARIE.md`): L-1 tokenizerul legat de V 16 384 / ctx 512 (alt V = muncă nouă), L-2 faza pe bucăți la
   16 × 768 nemăsurată, L-3 paza din primii pași ai liniei noi, L-4 condiția ZERO-ACC, L-5 notele pe placă? Ordinea: A1 → L-1 → A2 → A3 →
   A4 / A6. Fără cod. AȘTEAPTĂ: `REZULTAT.md` al probei GC (A1) și V-ul lui Kronos (L-1).

53. [x] **Nota centrului 27 dec 12:55 la C-210 (proba GC pe `cand-857g`, `rezultate/2026-12-27-workstation-gc/`; PLAN-5-IANUARIE A1):** verdictul GC-1…GC-5
   (scris înainte, `C-210_GARDA_CRESTE_PROBA.md`, `1178405`): **5 / 5 DA → TRECE** (GC-1 25 / 25 la bit, verificat și de noi; GC-2 urcări după 90.539 / 90.789 /
   91.039; GC-3 toate numere, 0 puncte scrise); **CGQ-2′ DA**. T533 1/1 CALCUL: biblioteca dă la caracter rândurile pazei de pe placă. Biblioteca neschimbată.
   Nota `docs/C-210_GC_VERDICT.md`. AȘTEAPTĂ: CGQ-1 / CGQ-3 la prima noapte cu cheia; fixarea lui G = 250 (Kronos / Adrian).
54. [x] **Cererea OS `2ea6c31` (P6-641, PLAN-5-IANUARIE A3; nota centrului 17:10 la C-210): predicția și regula Cyber-GPU pentru A3**, rândul nopții
   la 16 × 768 pe faza pe bucăți (L-2 liberul pe bucăți, R3b, FS-3, pasul), scrise înaintea probei (`146a9b6`): `docs/C-210_A3_PREDICTIE.md`. T534 1/1 CALCUL: A3-C1 R-3 pe bucăți −57,0005 MiB la 16 = la 12; A3-C2 poarta
   +360 MiB LA LIMITA; A3-C3 liber după arenă pe bucăți ~4.003 MiB; pasul ~114 ms. Biblioteca neschimbată. AȘTEAPTĂ: proba A3 (centrul).

55. [x] **Nota centrului 27 dec 19:25 la C-210 (proba A3 pe `cand-857h`, `rezultate/2026-12-27-workstation-a3/`):** verdictul A3 după regula scrisă înainte
   (`C-210_A3_PREDICTIE.md`): **A3-1…A3-6 DA → TRECE** (A3-5: cheia `marit 12 -> 16 printre` DEDUS din cod, A4 o confirmă). **Întrebarea:** azi un rând care nu e
   probă (> 26.000 de pași) e **refuzat** la LA LIMITA; poarta amestecă arena pe simboluri cu economiile planului de bucăți. Propunerea P-A (fiecare fază cu planul ei,
   `worst_fit`), predicțiile PF-C1…PF-3 înainte (`45b439b`); T535 1/1 CALCUL: simboluri +1.035 INCAPE, bucăți +3.631 INCAPE. Biblioteca: `model_mare::worst_fit` (adăugat).
   Nota `docs/C-210_A3_VERDICT.md` + `integration/cyber-universe/C-210_poarta_pe_faze.md`. AȘTEAPTĂ: hotărârea centrului / Adrian și codul OS; PF-1 / PF-2 pe placă.

56. [x] **PREDAREA OS `bdca408` (P6-644, R45-1; răspunsul la nota centrului 19:25 la C-210):** verificarea Cyber-GPU — T536 1/1 CALCUL: formula OS
   prin biblioteca noastră dă bucăți 3.586 MiB INCAPE +3.631 (OS: 3.585 / +3.632, rotunjire), simboluri la trecere INCAPE +1.035 (cât liberul ≥ 6.951 MiB);
   R45-1 corect, echivalent cu P-A la 16 × 768. Predicția pentru A4 (PF-1R, PF-2, PF-4, înainte): `docs/C-210_R45-1_VERIFICARE.md`. Sesiunea 531.
   AȘTEAPTĂ: noaptea A4 pe un candidat cu `bdca408` (centrul).
57. [x] **Proba ZERO-ACC pe `cand-857i` (OS `7ebab60`, P6-639; centrul 27 dec 22:49, raportul OS 23:54):** verdictul pe regula din 525 —
   **ZQ-1 DA** (91 / 91 rânduri identice cu proba GC, aceleași 3 refaceri la 90.290), **ZQ-2 DA** (pasul 1 `pregatit aici` 0,046 s față de 65,93 s),
   **ZQ-3 DA** (`cuvinte VRAM negolite` 10 față de 98.032.138) → **TRECE**; +206 pași în aceeași oră. `docs/C-210_ZERO_ACC_VERDICT.md`. Sesiunea 532.
58. [x] **Proba A4 pe `cand-857j` (OS `bdca408`, P6-644 R45-1; centrul 28 dec 02:43 și 04:02, rapoartele OS 03:50 și 04:25):** verdictul pe regula din 531 —
   **PF-1R DA** (poarta R45-1 3.586 MiB, INCAPE marja 3.631 la liber 7.474), **PF-2 DA** (4.020 MiB), PF-4 NEDECIS (fără trecere) → **R45-1 TRECE**;
   **A3-5 DA, MĂSURAT** (reluarea din `punct-proba.ck` după 22.036, 26.000 / 26.000 numere). `docs/C-210_A4_VERDICT.md`. Sesiunea 533.
59. [x] **Întrebarea lui Adrian (C-210, nota centrului 28 dec 10:38): ce placă după GA104?** Răspuns scris, fără cod: GA102 confirmat (3090 / 3090 Ti / A5000 / A6000),
   A4000 = GA104 (adăugire), ce se schimbă, ~1–1,5 săpt. + ~5 probe (DEDUS), ECC, două plăci, ce nu se cumpără. `docs/C-210_PLACA_NOUA.md`. Sesiunea 534.
60. [x] **Nota centrului 28 dec 14:58 la C-210 / C-205 (după „da”-ul lui Adrian 14:57): proba trecerii bucăți → simboluri (PF-4) la 16 × 768.** Răspunsul:
   (a) probă mai lungă — NU (peste 26.000 de pași nu mai e probă: scrie `punct.ck` și modelul); (c) reluare aproape de trecere — NU (trecerea cere ~62.850 de pași);
   (b) comutator doar de probă care coboară capătul fazei pe bucăți — DA, cu 4 condiții (doar probă, doar `patch_s`, în semnătură, rândul lui). Predicția PT-1…PT-5
   și regula scrise înainte; T537 1/1 CALCUL. `docs/C-210_PF4_PROBA_TRECERII.md`. Sesiunea 535. AȘTEAPTĂ: codul OS + candidatul + proba (centrul).
61. [x] **C-215 (C), STUDIUL „MAI MARE” (Adrian, 28 dec 15:22; doar hârtie):** socoteala noastră față în față cu revizia (`MAI-MARE.md`, e25):
   aceleași cifre la ≤ 2 MiB (T538, CALCUL, predicțiile MC-1…MC-5 înainte, 5 / 5); pe 8 GB cheia e V5 „fără `acc`” (+ Adam pe 16 biți); plafoanele pe 24 / 48 GB;
   lucrurile noastre puse deoparte, cu mărimea de la care ar aduce câștig. `docs/C-215_MAI_MARE.md`. Sesiunea 536. Nimic în cod, nimic pentru 5 ianuarie.
62. [x] **C-216 (E) a + c + d (Adrian, 28 dec 17:45 / 17:46; centrul 17:48): drumul spre 24 de straturi, partea noastră de hârtie.** (a) „fără `acc`” la 16 / 20 / 24
   și la n = 8: harta 100 %, câștigul 434 / 542 / 650 MiB (48 MiB mai puțin decât în C-215: `tab` rămâne), doar pe simboluri, la bit la n = 8 (SIMULARE); regula probei;
   (c) porțile: 20 / 24 × 768 la 3 × 8 INCAPE azi (+1.811 / +833), la 6 × 4 cu fără `acc` + R-4: 20 INCAPE (+1.298), 24 LA LIMITĂ (+263); (d) lanțul la 3 × 8: nimic nou în
   bibliotecă, nerulat pe placă. T539 (CALCUL + SIMULARE), 11 / 11. `docs/C-216_E_ECONOMII_24.md`. Sesiunea 537.
63. [x] **C-216 (E) b: R-4 „refac în loc să țin”** (`act` din `u`, apoi `h1`, `h2` din LN): program + probă în SIMULARE, la bit, oprit implicit; predicția înaintea codului.
   **Pasul (1) [x]** (sesiunea 538, `docs/C-216_R4_REFAC.md`, T540 + `tools/nak/compara_gelu_q8.py`, 4 / 4): `gelu_tr` mod 0 = coada GELU a lui `geluf_pm` (64 / 64,
   listările), `act` citit doar de `proj+rez` și `proj-dW`, câștigul cu loc comun (L − 1) · 36 MiB la lot 6. **Pasul (2) [x]** (sesiunea 541, §3–§4, predicțiile înainte
   `1761ff3`, codul `891ce57`, T542 5 / 5): `Plan::with_act_recompute()` oprit implicit — #513 lot 6 −415.238.912 B, 412 → 423 lansări (`refacere:gelu`), lanțul nopții 487 → 498
   QMD-uri, SIMULARE la bit 5 pași (fără refacere gradientul diferă); pe 8 biți `act` e citit înapoi prin tabelele `dyx` / `pmax`. **Pasul (3) [x]** (sesiunea 542, §6–§7,
   predicțiile înainte `f7dd433`, T543 6 / 6): `Plan::with_ln_recompute()` oprit implicit — `h1` / `h2` comune, `refacere:ln2` + `refacere:ln1` (`ln_fwd`, program cunoscut);
   #513 lot 6 −207.623.680 B (cu `act`: −622.862.592 B), 412 → 434 (445) lansări, 487 → 509 (520) QMD-uri; SIMULARE la bit 5 pași, singur și cu `act`; fără refacere diferă
   exact W-ul `qkv` / `fc` al straturilor 0–1. Regula probei LP-1…LP-4 (§7). AȘTEAPTĂ: legarea în OS + proba (centrul). Pe bucăți: doar la o comandă.

64. [x] **Proba PF-4 pe `cand-857q` (OS `73e5bd8`, P6-657 `--trecere-proba 600`; centrul 28 dec 18:20, rapoartele OS 18:45 și 19:09, nota 19:15):** verdictul pe regula din 535 —
   **PT-1 DA** (K = 5.175, 4.020 MiB, 114,7 ms), **PT-2 DA** (simboluri 6.182 MiB INCAPE marja 1.035, arena 5.986, liber după arenă 1.280), **PT-3 DA** (8.000 / 8.000 numere),
   **PT-4 DA** (`punct.ck` neatins, doar `punct-proba.ck`) → **PF-4 TRECE**; PT-5 349,1 ms. `docs/C-210_PF4_VERDICT.md`. Sesiunea 539.

65. [x] **Pornirea centrului 28 dec 19:17 (C-216 (E), nota 19:15 la C-210): „fără `acc`” pe placă la 16 × 768 — regula la bit și rândul probei.** Martorul = rândul I16
   (simboluri, 200 de pași, doar `punct-proba.ck`) + `--garda-creste 250`; V16 = același + opțiunea OS (propus `--adunare-fara-acc`, încă nelegată în OS); condițiile C-1…C-5
   (opțiunea în semnătura punctului, altfel V16 reia 200 / 200); FA-1 la bit, FA-2 +434 ± 2 MiB, FA-3 paza 0 / 194, FA-4 nimic atins, înainte (`32c16aa`); T541 1/1 CALCUL.
   `docs/C-216_E_FARA_ACC_PROBA.md`. Sesiunea 540. AȘTEAPTĂ: legarea în OS + candidatul + proba (centrul).

66. [x] **C-216 (E) b, R-4 pasul (3b): biții LN-ului refăcut pe lanțul nopții — listările `ln_fwd_q8` (înainte) și `ln_fwd` (refacerea) comparate
   arbore cu arbore** (verdictul `e25-revizie-motor` sesiunea 61, `echipa-25/e25-revizie-motor/P662-76e9279.md` §4: „aceeași unealtă ca la R4-1, pentru LN, înaintea
   probei LP”). Unealta `tools/nak/compara_ln_fwd.py` (CALCUL pe listări, fără rulare); predicțiile LN-1…LN-4 înainte (`docs/C-216_R4_REFAC.md` §8). Sesiunea 543.
   **Rezultat (§9): 3 / 3 DA + LN-4 inf. DA** — aceleași arbori pentru toate cuvintele `y` / `mean` / `rstd` la c = 768 / 1.024 / 512 / 100; martorii (a)(b)(c) prinși.
   Refacerea LN e la bit și pe lanțul nopții (CALCUL pe listări). AȘTEAPTĂ: legarea în OS + proba LP (centrul).
67. [x] **C-217 (D), testul 6 „F7 pe drum lung” (Adrian 29 dec 03:17, centrul 03:20): doar răspuns pe hârtie.** (1) `--pas-atentie-fa` există, dar pe
   rândul nopții NU pornește: refuzat cu R-8 (ambele părți) și R-3 (OS), nu pe bucăți, semnătura punctului îl conține; (2) câștigul la 16 × 768:
   **−9,8 % (banda −7,4 … −9,8 %, CALCUL)** ≥ 5 % → regula nouă **F7N-1…F7N-6** scrisă înaintea oricărei cifre. T544 5 / 5 DA (CALCUL). Sesiunea 544.
   `docs/C-217_F7_RASPUNS.md`. AȘTEAPTĂ: OS (rândul F7 pe forma nopții, punctul de start) + centrul (proba, după 5 ian, „sigur” × 2).
68. [x] **C-216, nota centrului 29 dec 04:11 (proba-24 pe `cand-886b`: ÎNCAPE în VRAM, 0 pași din 4.000 — 367.376 o. de comenzi pe pas față de zona de 128 KiB):**
   cum încap comenzile la 24 × 768 3 × 8, o simulare care prinde oprirea, de ce n-a prins-o scenariul, cele trei lucruri de citit. Sesiunea 545,
   `docs/C-216_ZONA_COMENZI.md`: ZC-1…ZC-4, ZC-7 DA, ZC-5 NU inf. (T545 CALCUL + ZC-7 SIMULARE); propus 1 MiB + rândul în poarta formei; fereastra BAR0
   nu mai e scrisă peste o citire 0xffffffff. AȘTEAPTĂ: OS (zona, rândul, biblioteca) + centrul (proba-24 reluată, ZR-1…ZR-4).
69. [x] **C-216, nota centrului 29 dec 09:32 (proba „fără `acc`” pe `cand-886c`, 08:38–08:50): verdictul după regula 540 și regula reluării.**
   FA-1 **NU** (la bit doar pașii 1–2: ratele după ceasul de perete diferă de la pasul 2, lista noastră din 540 n-avea `--rata-pe-pas`),
   FA-2 **DA** (+434 MiB), FA-3 DA, FA-4 DA → **NU TRECE** pe această probă (opțiunea nu intră în noapte). Reluarea pe lista centrului
   (`LISTA-PROPUSA-rata-pe-pas.txt`), regula FA′-0…FA′-5 scrisă înainte (`099f1de`); T546 1 / 1 CALCUL (ratele 25 dec reproduse exact,
   9 / 9 rânduri cu pierderea împotriva ratei). `docs/C-216_FARA_ACC_VERDICT.md`. Sesiunea 546. AȘTEAPTĂ: „sigur” × 2 + reluarea (centrul).

70. [x] **C-216, nota centrului 29 dec 12:10 („fără `acc`” reluată cu `--rata-pe-pas`, `cand-886c`, 11:49–12:01): verdictul după FA′-0…FA′-5 și ce deschide.**
   FA′-0…FA′-4 **DA** (12 / 12 rânduri de pas identice, RP-1 la fel, +434 MiB) → **„fără `acc`” TRECE la 16 × 768**. Ce deschide (CALCUL, tabelul 537):
   20 × 768 6 × 4 doar +218 LA LIMITĂ (cu R-4 +1.298); 24 × 768 3 × 8 +833 → +1.483. `docs/C-216_FARA_ACC_VERDICT.md` §6. Sesiunea 547.
   AȘTEAPTĂ: hotărârea lui Adrian (~3 ian) pentru noapte; probele R-4 pentru 20 × 768 la 6 × 4.
71. [x] **C-216, nota centrului 29 dec 13:15 (proba-24 reluată, `cand-886d`: 10 pași, oprită la partea 12 a pasului 11): cauza și simularea pe 12–15 pași.**
   Jurnalele: `MMU_FAULT_QUEUED` + `RC_TRIGGERED` la ambele rânduri (defect MMU, canal resetat). T547 (CALCUL) P11-1…P11-4 DA: nu e zona de comenzi
   (aceleași locuri de la pasul 2, cel mult 367.376 o.), nici GPFIFO, nici înregistrările; P11-5 DA (SIMULARE): jurnalul `RC_TRIGGERED` cu Xid și
   adresa defectului. `docs/C-216_PROBA24_PASUL11.md`. Sesiunea 547. AȘTEAPTĂ: OS (biblioteca + rândurile a–c) + centrul (proba, RC-1…RC-4).
72. [x] **C-216, nota centrului 29 dec 18:00 (proba R-4 pe `cand-886f`, 17:28–17:46): verdictul după R4P / LP, de unde vin cei 17 MiB, tabelul cu costul.**
   **LP TRECE** (`--ln-comun`, la bit, +270); **R4P NU TRECE** (`--act-comun` la bit, dar +557 față de +540 ± 2): cei 17 MiB = zona `-pmax` (32 → 17 producători,
   T548 CALCUL, V-3 NU din socoteala noastră). T548b: 20 × 768 6 × 4 +560 (fără `acc` + LN) / +1.265 (+ act), pasul ~451 ms DEDUS. Regula R4P′ / RL scrisă
   înainte. `docs/C-216_R4_VERDICT.md`. Sesiunea 548. AȘTEAPTĂ: centrul (proba R4P′ / RL, lista propusă în hub) + OS (ambele opțiuni pe un rând).

73. [x] **C-216, nota centrului 29 dec 18:30 (proba-24 a treia, `cand-908c`: lansarea 2868 din 7633 a pasului 11, Xid 31, VA sub arenă): ce
   program e, din ce își ia adresa, de ce la pasul 11, cererea următoare.** T549 (CALCUL, pasul refăcut cu biblioteca: 955 QMD pe lanț,
   7661 / **7633 = MĂSURAT**): lansarea 2868 = micro-lotul 3, al 5-lea QMD = `inainte:incorporari` pe `emb_fwd_k`, după cele 4 copii ale
   lotului; adresa (indice pe 32 de biți extins cu semn) cere un „simbol” ≥ 2 796 202 → în ferestre era o valoare care nu e simbol.
   T549b: `a_stage` = tranzitul primului lot (20 480 B MĂSURAT, rezervă 0); un micro-lot cu ≥ 769 distincte își scrie pierderile peste
   ferestrele următorului. `SharedStepLayout`, `staging_len_max`. Regula PRE-1…3 / RP-1…4 scrisă înainte. `docs/C-216_PROBA24_LANSAREA_2868.md`.
   Sesiunea 549. AȘTEAPTĂ: OS (PRE-1 pe procesor + reparația `a_stage`) + centrul (proba-24 a patra, „sigur” × 2).
74. [x] **C-216, nota centrului 29 dec 21:59 (proba a doua R-4, `cand-908d`): verdictul și tabelul formelor (20 × 768 la 6 × 4 cu fără `acc` + R-4).**
   R4P′-1…4 DA → `--act-comun` TRECE; RL-1…4 DA → `--act-comun --ln-comun` TRECE (la bit, +557 / +827). R68-1…3 (revizia motorului) DA.
   T550 (CALCUL, 3 / 4; T550-1 NU dintr-o greșeală de adunare în predicție): 20 × 768 6 × 4 +1.265 INCAPE, pas ~449 ms DEDUS.
   `docs/C-216_R4_A_DOUA_VERDICT.md`. Sesiunea 550. AȘTEAPTĂ: hotărârea lui Adrian pentru noapte (~3 ian); proba 20 × 768 doar la o comandă.
75. [x] **C-216, nota centrului 30 dec 01:43 (proba-24 a patra, `cand-908e`): verdictul, micro-lotul 6, noaptea de 16 × 768 (R69-2), tabelul formelor.**
   PRE-1…3, RP-1…4a DA → cauza confirmată, P6-680 TRECE. Micro-lotul 6 n-are vecin (ultimul micro-lot e la 0). T552 (CALCUL, 7 / 8): pragul nopții
   1.473 distincte (spațiul vechi 61 440 B) → P6-680 în candidatul de 5 ian; 24 × 768 3 × 8 cu fără `acc` + act + ln: liber 2.363 MiB.
   `docs/C-216_PROBA24_A_PATRA_VERDICT.md`. Sesiunea 552. AȘTEAPTĂ: OS (P6-680 în candidatul de 5 ian) + „da”-ul lui Adrian peste 16 straturi.

76. [x] **Predarea `e25-revizie-motor` (hub, `P680-RAPORT.md` §2–§3, 30 dec 02:35): faza pe bucăți a nopții de 16 × 768 (R70-1, R70-3).**
   T553 (CALCUL, 6 / 7): pragul depinde doar de câte distincte are micro-lotul; pe bucăți 1.600 (tranzitul) / 1.601 (pierderile), pe simboluri 1.473
   (T553-5 NU: pierderile pe simboluri abia de la 1.536). Predicția candidatului completată cu N-1b / N-3b. `docs/C-216_R70_BUCATI.md`. Sesiunea 553.
   AȘTEAPTĂ: OS (P6-680 în candidatul de 5 ian) + centrul (partea A pe procesor pe lista nopții, informativ).

## Parcate [SG-8, SG-12] — rămân în cod, nu se lucrează

C-180 (sume f16), „maximele” 2b, a doua coadă de comenzi, `-wsf` / `-wsu`, `--proba-gol-lansari`, Adam bf16, reglorul
automat, scrierile pe GA106 (laptopul TUF, C-116 pasul 3).

77. [x] **C-216, nota centrului 30 dec 06:00 (proba P6-680 pe forma nopții, `cand-908f` = `b976dc1`): verdictul și lămurirea 73 728 / 61 440 B.**
   Sesiunea 554: **N-2 DA, N-3 DA → P6-680 TRECE**; N-3b la noapte (R71-1). T554 (CALCUL, 5 / 5): spațiul vechi = primul lot
   rotunjit la 4 KiB → 73 728 B pe loturile sintetice (~2.800 distincte), 61 440 B pe datele reale ale nopții (~1.300); spațiul nou
   77 824 B e al formei. `docs/C-216_P6-680_NOAPTE_VERDICT.md`.

78. [x] **C-216, predarea `e25-revizie-motor` P683-RAPORT §2 (30 dec 08:29): confirmarea independentă a lui T554.**
   Sesiunea 555: programul lor 48 / 48 pe raportul 0554; T555 (CALCUL, 3 / 3): formula lor închisă = biblioteca pentru orice d = 1…3.072;
   pragurile 3.009 / 1.473 / 1.536 neschimbate. `docs/C-216_P683_CONFIRMARE.md`.

79. [x] **C-216, nota centrului 30 dec 11:31: regula scrisă înainte și lista propusă pentru proba 20 × 768 la 6 × 4 cu fără `acc` + R-4.**
   Sesiunea 556: fără economii nu încape (−324) → judecata = încăperea și mersul, plus martorul de 20 = rândul fără `acc` + `ln`; T556 (CALCUL, 5 / 5):
   biblioteca reface lansările măsurate la 16 (2.577 / 2.637 / 2.757); la 20: 161.376 / 165.024 o. pe pas → **nu încap în 128 KiB, `--mareste-20` cere zona de 1 MiB**;
   tranzitul 74.240 B → 77.824 B; poarta OS ~559 / ~1.243, liber ~805 / ~1.510 MiB. Regula P20-0…P20-7. `docs/C-216_PROBA20_REGULA.md`. Proba: după candidatul de 5 ian.

80. [x] **C-216, nota centrului 30 dec 15:28 („CYBER-GPU: regula pentru proba candidatului”) + predarea `e25-revizie-motor` R73-2…4.**
   Sesiunea 557: regula C7-0…C7-7 pentru proba lui `7cfb89d` (rândul martor I16, scrisă înainte); R73-2 (lista 20 × 768 v2) și R73-3
   (mărirea 12 → 16 → 20) primite; T557 (CALCUL / SIMULARE) 6 / 6. `docs/C-216_CANDIDAT_7cfb89d_REGULA.md`.

81. [x] **C-216, rezultatul centrului 30 dec 17:54 (proba lui `7cfb89d`, `cand-908g`): verdictul după regula C7.**
   Sesiunea 558: **C7-0…C7-5 DA → TRECE** (sumele RP-1 ca martorul, 200 / 200, 77.824 B, liber 1.280, `punct.ck` neatins; cele
   11 scrieri refuzate = paza adaptoarelor OS, ca la martor); C7-6 / C7-7 DA. T558 (CALCUL) pe rândurile MĂSURATE. `docs/C-216_CANDIDAT_7cfb89d_VERDICT.md`.

82. [x] **C-216, nota centrului 30 dec 20:31 (3) + lista OS `LISTA-PROBA-200-PACHET-NOU.txt` („regula o scrie Cyber-GPU înainte”): candidatul nopții 1 = `c00fdea`.**
   Sesiunea 559: regula PN-0…PN-8 a probei de 200 de pași pe pachetul nou (16 straturi din rețetă, fără `--mareste-16`; nimic nou în `drivers/`),
   scrisă înainte; T559 (CALCUL) 3 / 3: aceeași poartă, aceeași arenă, același tranzit ca martorul. `docs/C-216_PROBA_PACHET_NOU_REGULA.md`. Proba: centrul, când pachetul există.

83. [x] **Predarea e25-revizie-motor (`PREDICTIE-PN-08988c7.md`, 30 dec 23:30, scrisă înainte): confruntată cu regula PN.**
   Sesiunea 560: nicio contrazicere; regula §2 neschimbată; §5 nou = unde se citește fiecare PN pe `08988c7` (citit în codul OS):
   capătul „modelul marit de Kronos in Windows”, poarta cu `forma din reteta (L5, P6-605)`, liberul din RP-1, pierderea pasului 1 din rândul „referinta probei DP”. `docs/C-216_PROBA_PACHET_NOU_REGULA.md` §5.

84. [x] **C-216, rezultatul centrului 31 dec 09:54 (proba pe pachetul nou, prima trecere, `cc24ac5` / `cand-908k`): verdictul după regula PN.**
   Sesiunea 561: **NEDECIS pentru placă** (PN-P: `reteta.json` fără `argumente` / `comanda_windows`; placa n-a rulat, nimic trimis; PN-5 DA).
   Startul de pe stick = forma porții (T561 CALCUL DA). PN-0 literal ar cădea pe `cc24ac5` (mouse în `drivers/`): PN-0′ propus înaintea cifrelor, alegerea centrului.
   Predarea e25 `PREDICTIE-PN2-cc24ac5.md` citită: nicio contrazicere. `docs/C-216_PROBA_PACHET_NOU_REGULA.md` §6.
85. [x] **C-216, nota centrului 31 dec 13:44 (1) (proba pe pachetul nou, a doua trecere, `cc24ac5` / `cand-908k`, ciclul 1334): verdictul după regula PN.**
   Sesiunea 562: **TRECE** cu PN-0′ (PN-0 literal NU: mouse / USB în `drivers/`); PN-P, PN-5, PN-6 pe rândurile centrului; PN-1…PN-4 citite de noi.
   T562 (CALCUL): regula aplicată mecanic pe rândurile MĂSURATE. Martorul pachetului nou: RP-1 `77f87f4f…` / `26fefcac…`. `docs/C-216_PROBA_PACHET_NOU_REGULA.md` §7.
86. [x] **Predarea P6-680 (C-216): primul raport al nopții 1 (ciclul 1944, `cc24ac5`, faza pe bucăți, 129.526 / 129.526 pași): N-3b / N-1b.**
   Sesiunea 563: **N-3b DA** (`spatiul fiecaruia 53248 B`, verificarea DA), N-1b DA (max 39.424 B) → **P6-680 TRECE**; N-1 pe simboluri: rândul 7.
   T563 (CALCUL, după cifre): biblioteca 48 / 48 micro-loturi la octet. `docs/C-216_NOAPTEA1_N3B_VERDICT.md`.
87. [x] **Predarea `e25-revizie-motor` V80-1 (`N1-RAND1-1944.md` §4): rezerva procesorului pe faza pe bucăți.**
   Sesiunea 564: rezerva **MĂSURATĂ** (P + W = 85,3 ± 0,5 ms; W 27,1 ms mediana, 17,8 ms cel mai rău); cauza (citirea ferestrelor) CALCUL; nicio regulă deschisă atinsă.
   Regula probei V80P-1…4 scrisă înainte (proba: centrul, nu urgentă). T564 (CALCUL). `docs/V80-1_REZERVA_PROCESORULUI.md`.
88. [x] **Predarea `e25-revizie-motor` `V80-RASPUNSURI.md` §1 (R81-1, R81-2): îndreptările la rezerva procesorului.**
   Sesiunea 565: R81-1 DA (W = W1 + W2, citit în `gpu_i14.rs`; plafonul = margine de sus), R81-2 DA (placa lucrează 114,1 din 114,7 ms; formularea „fereastra plăcii” îndreptată).
   Cele ~23 ms ale pașilor cu punct: bucata 2 (~6,2 ms) e ascunsă sub S, deci W2 ≈ 0 (DEDUS); predicția PW-1…3 scrisă înainte. T565 (CALCUL). `docs/V80-1_REZERVA_PROCESORULUI.md` §4.
89. [x] **Predarea P6-680 (C-216), a doua parte: rândul 7 al nopții 1 (ciclul 0221, faza pe simboluri) + predarea `e25-revizie-motor` `N1-RAND7-0221.md` §2–§4.**
   Sesiunea 566: **N-1 DA** (micro-loturile 0…2 cel mult 60.160 B < 61.440 B; rândul OS „niciunul” × 3), **N-3 DA** pe datele reale (77.824 B, verificarea DA) → P6-680: toate DA.
   T566 (CALCUL, după cifre): biblioteca 48 / 48 micro-loturi la octet. V80-1 susținut de măsurare, R82-1 notat la plafon (`docs/V80-1_REZERVA_PROCESORULUI.md` §5). `docs/C-216_NOAPTEA1_N1_VERDICT.md`.
90. [x] **C-221 (A) + (D), nota centrului 1 ian 05:47 (Adrian: drumul RAM → placă „mai rapid decât banda”): întâi pe hârtie, cu cifre măsurate.**
   Sesiunea 567: la 16 × 768 pe simboluri legătura ia cel mult 1,784 din 349,462 ms (0,51 %; placa 347,6 ms); loturile ~0,3 MB pe pas (~0,025 ms). Câștigul de viteză pe drumul RAM → placă e **mic** azi.
   Cel mai mare timp în afara pașilor: punctul (~58 s, din care legătura ~0,11 s): 4,2 % pe simboluri, ~11 % pe bucăți. Lista (D) cu 7 rânduri și predicțiile PR / PB / PM / PT, scrise înainte; tabelul (A): Windows nu ne mai trebuie.
   Îndreptare la V80-1 §3 (126,4 M, nu 98 M parametri; PW neschimbată). T567 (CALCUL) 5 / 5. `docs/C-221_DRUMUL_RAM_PLACA.md`.
91. [x] **C-221 (D), nota centrului 1 ian 08:03: studiul lui Adrian „drumul RAM → placă” (material de citit, nu ordin): §4.1, §4.2, §4.4, §7.**
   Sesiunea 568: luăm A cu o îndreptare — **v pe u8.8 cu zar** (răspunsul la §7; bf16 la cea mai apropiată treaptă: 128 / 128 valori înțepenite, T568-3), **m pe bf16, nu f16** (la 16 × 768 v ≤ 7,9e-9 și m în subnormalele f16, T568-4).
   B doar dacă starea rămâne în RAM (P-3 înaintea lui P-2); D: P-1 gata la noi, `gpu_pci::payload` (doar citire, predicția P1-a…c scrisă înainte). Nimic pe placă, nimic înaintea antrenării a doua.
   T568 (CALCUL) 5 / 5, `gpu_pci::payload` (SIMULARE) 4 / 4. `docs/C-221_STUDIUL_ADRIAN.md`.
92. [x] **Predarea `e25-revizie-motor` (sesiunea 86, `C221D-CITIRE.md`): §3 copia punctului, §6 regula PB-1.**
   Sesiunea 569: copia punctului VRAM → RAM **~0,87 s MĂSURAT**, nu 0,11 s (plafonul legăturii singure); concluzia rămâne (~1,6 % din punct), PR-2 neschimbată.
   PB-1 rescrisă în pereche, înaintea oricărei cifre: PB-1a |d| ≤ 0,15 % (pică 3 / 3 semințe ale brațului stricat din studiu, trece 7 / 7 bune), PB-1b mediana v_braț / v_f32 în [0,90; 1,10], PB-1c 0 NaN. T569 (CALCUL) 5 / 5. `docs/C-221_CITIREA_REVIZIEI.md`.

## Puncte vii găsite în comenzile vechi (`arhiva/2026-12-08/COMENZI-inchise.md`, verificate la curățenie)

- Comenzile Cyber-GPU închise sunt fie gata, fie depășite (pornirea plăcii I8–I14, nov), fie continuate de C-183 / C-192.
  Nicio sarcină vie nu lipsește din coada de mai sus. De semnalat (nu sunt sarcini fără comandă): suita întreagă de teste a
  lui `nvidia-ga104` (~270 de fișiere) nu mai încape într-o sesiune — o rulează doar CI-ul.
93. [x] **Predarea `e25-revizie-motor` (sesiunea 87, `PB1-569.md`): §1 socotelile, §2 SIM-PB1, §3 martorul pozitiv și punctul de pornire.**
   Sesiunea 570: §1 la fel; §2 refăcut independent (T570-3, SIMULARE: fără zar 1,34 / 1,93, cu zar 0,9995). §3: un rând terminat nu se reia (se rescrie), iar la capătul nopții rata e 0 → montajul nou (start din `punct.ck`, rată fixă 3e-4, cod OS la comanda PB);
   martorul pozitiv C (v u8.8 fără zar) adăugat, proba valabilă doar dacă C pică PB-1b; pragurile neschimbate. T570 3 / 3. `docs/C-221_PB1_MARTOR_POZITIV.md`.
94. [x] **Predarea `e25-revizie-motor` (sesiunea 88, `PB1-570-CITIRE.md`): §1 cifrele 570, R88-1, R88-2 brațul B′, R88-3 saltul ratei.**
   Sesiunea 571: §1 și R88-1 primite (îndreptare la 570 §3 c). B′ luat (zgomot > 0,15 % → PB-1a NEDECIS; B′ trece și PB-1b, PB-1c); încălzire 200 de pași + rândul pazei pe braț (refaceri diferite → NEDECIS);
   regula întreagă în `nvidia_ga104::pb1_verdict::judge`, predicția scrisă înainte; ~97 min pe placă. T571 3 / 3. `docs/C-221_PB1_570_CITIRE.md`.
95. [x] **Predarea `e25-revizie-motor` (sesiunea 89, `N2-RAND2-a51a464f.md`): §5 P-5 și R89-2, predicția PB-1 a reviziei; §6 regula în cod, R89-3.**
   Sesiunea 572: R89-2 refăcut la fel din P-5 (T572-2); predicția reviziei trecută în predare lângă a noastră (a noastră neschimbată); R89-3 luat prin adăugare (M cu nefinite → NEDECIS, pasul 1b în `judge`); pragurile neschimbate. T572 2 / 2. `docs/C-221_PB1_N2_RAND2.md`.
96. [x] **Predarea `e25-revizie-motor` (sesiunea 90, `PB1-572-S271.md` §3): R90-1, R90-2, R90-3 — ce face `judge` când lipsește o cifră.**
   Sesiunea 573: R90-1 C trece drept „văzut” doar cu mediana citită, finită, în afara [0,90; 1,10] (altfel NEDECIS, `Why::ControlUnread`); R90-2 pierderea nefinită la B / B′ → NU (PB-1c), la M NEDECIS, a lui C necitită; R90-3 B / B′ fără v citit → NEDECIS (`Why::VUnread`). Pragurile neschimbate. T573 4 / 4. `docs/C-221_PB1_572_S271.md`.
97. [x] **Predarea `e25-revizie-motor` (sesiunea 91, `S271-NOTE-573.md` §4): R91-1 — brațul oprit de numerele lui și NaN-ul prins de pază.**
   Sesiunea 574: (a) B / B′ oprit de `paza` sau `nefinit` → NU (PB-1c), nu „incomplet”; `ceas` / `lista` și M / C scurte → NEDECIS; motivul față de pași (`Why::StopUnclear`). (b) rândul `pb1 brat …` câmp cu câmp (`FIELD_SOURCES`, `parse_report`); NaN-ul prins de pază se numără doar în `refaceri`. Pragurile și predicțiile neschimbate; `judge_stops` nou, `judge` la fel. T574 4 / 4. `docs/C-221_PB1_R91_1.md`.
98. [x] **Nota centrului C-221, 2 ian 07:03 (1): P-5 citit, pasul următor pe hârtie în stare.**
   Sesiunea 575: P-5 confirmă forma B (m bf16 + v u8.8 cu zar) pe modelul mic și m pe bf16 în loc de f16 (568); zarul rămâne; ordinea P-6 (Kronos) → PB-1 (rândul 3, la comandă) → PB-2. Pragurile și predicțiile PB-1 neschimbate. `docs/C-221_P5_PASUL_URMATOR.md`.
99. [x] **Predarea `e25-revizie-motor` (sesiunea 92, `R91-574.md` §2 R92-1, R92-3; §3): un B stricat lângă un braț scurt.**
   Sesiunea 576: R92-1 luat — B / B′ oprit de pază sau de un nefinit → NU (PB-1c) dacă M a făcut 4.000 de pași curați, înaintea lui C și a celuilalt braț B (E1 / E2 ieșeau NEDECIS); `judge_stops_574` păstrată. R92-3 textul îndreptat. Pragurile și predicțiile neschimbate. T576 (CALCUL) 4 / 4. `docs/C-221_PB1_R92_1.md`.
100. [x] **Predarea `e25-revizie-motor` (sesiunea 93, `R92-576.md` §2 R93-1; §1, §3): un B stricat ajuns la capăt.**
   Sesiunea 577: R93-1 luat — B / B′ `gata` la 4.000 cu PB-1c picat (nefinit sau pierderea nefinită) → NU dacă M a făcut 4.000 de pași curați, înaintea lui C și a celuilalt braț B (F5 / F5b / F6 / F6b ieșeau NEDECIS); `judge_stops_576` păstrată. Pragurile și predicțiile neschimbate. T577 (CALCUL) 4 / 4. `docs/C-221_PB1_R93_1.md`.
