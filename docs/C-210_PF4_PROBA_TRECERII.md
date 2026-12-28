# C-210 / C-205 · PF-4: proba trecerii bucăți → simboluri la 16 × 768 — se poate? + predicția și regula

Cyber-GPU, sesiunea 535, 28 dec 2026 15:03–16:00 (cloud, FĂRĂ placă). Nimic de aici nu e MĂSURAT pe RTX 3070 Ti.
Ordinul: nota centrului din 28 dec 14:58 la C-210 și C-205 („Cyber-GPU: verdictele rămase + predicția pentru (1)”), după „da”-ul
lui Adrian din 28 dec 14:57 (`DECIZII.md`). Codul OS citit (doar citire, proprietarul e Cyber Universe OS): `cyber-universe`
`7b13229` (P6-656), `kernel/src/drivers/gpu_i14.rs` ~15415–15480, ~18485–18680, ~19190–19225, ~23530–23560, ~23700–23726;
`kernel/src/drivers/gpu_tur.rs` ~750–757; `kernel/src/shell/mod.rs` ~1929–1941. Socoteala: **T537**
`crates/nvidia-ga104/tests/calc_c210_pf4_trecerea.rs` (CALCUL, gazdă, 1 / 1).

**Verdictele rămase:** niciunul. De la proba A4 (04:37) nu a venit nicio cifră nouă de pe placă (`rezultate/` neschimbat);
predările deschise (P-A, T51-1, Z4-2, T47-3, cheia G) așteaptă prima noapte.

## 1. Se poate prinde trecerea într-o probă care scrie cel mult `punct-proba.ck`?

Cum lucrează azi (citit în cod): rândul `--faza-bucati` face faza pe bucăți până când ceasul rețetei ajunge la `bucati_secunde`
(`LrClock513::end_s(true)`, ~7.296 s), scrie punctul „faza pe bucati incheiata” și se oprește; **aceeași** rând, pornit încă o dată,
citește punctul și face faza pe simboluri (`row_phase_513`), trecând la pornire prin poarta P6-632. O rulare e „probă” dacă cere cel
mult `TRAIN_513_PROBE_MAX` = `ciclu::TRAIN_513_STEPS_NO_CKPT_MAX` = 26.000 de pași: punctele ei merg în `punct-proba.ck`, fără model
la capăt. Ceasul A4 (MĂSURAT): 3.018,1 s după 26.000 de pași = 0,1161 s pe pas → trecerea reală cade la ~**62.850** de pași (T537).

| Varianta | Răspunsul | De ce |
|---|---|---|
| (a) o probă mai lungă (`ore-max` mai mare) | **NU, așa cum e** | Limita de 26.000 nu e doar pragul „probă”: e aceeași cu „cel mult 30 min fără puncte de control”. Un rând de > 26.000 de pași nu mai e probă: scrie în `punct.ck` (pe rândul pe bucăți, cu T46-2, cere `antrenare punct-nou` = m și v ale punctului 117.064 pierdute) și scrie modelul la capăt. A ridica limita = a schimba sensul unei reguli de siguranță; nu o propunem. |
| (c) reluarea de la un punct de probă aproape de trecere | **NU** | Un rând-probă nu trece niciodată de 26.000 de pași în total (reluarea păstrează N-ul rândului), iar trecerea cere ~62.850. `punct-proba.ck` nu poate ajunge acolo. |
| (b) un comutator doar de probă care mută capătul fazei pe bucăți mai devreme | **DA — o recomandăm** | Aceleași programe, registre, comenzi, aceeași arenă; se schimbă doar **când** se oprește faza pe bucăți. Totul rămâne în `punct-proba.ck`. E cod OS (biblioteca noastră nu se schimbă). |

**Condițiile pentru (b)** (ca să nu atingă nimic; le scrie și le testează sesiunea OS):
1. Merge **doar pe un rând-probă** (≤ 26.000 de pași); pe orice alt rând: `REFUZAT` înainte de primul pas, nimic trimis.
2. Coboară **doar** capătul fazei pe bucăți: `patch_s = min(bucati_secunde din rețetă, S)`. Bugetul și curba ratei (`LrClock513::at`)
   rămân ale rețetei, deci faza pe simboluri ia rata de la ceasul S, ca o noapte care ar avea capătul acolo.
3. Intră în **semnătura punctului** (de ex. `; trecere proba S`): un punct cu trecerea mutată nu e luat niciodată de alt rând, iar
   punctul A4 din `punct-proba.ck` (fără comutator) nu e reluat — rândul pornește de la pasul 1 și scrie peste `punct-proba.ck`,
   care e voie.
4. Un rând în raport, la pornire: capătul fazei pe bucăți mutat la S s (rețeta: ~7.296 s), doar probă.

**Forma propusă** (centrul și sesiunea OS hotărăsc cifrele): același rând ca A4 (16 × 768, lot 6 × 4, `--faza-bucati
--mareste-16`, paza G = 250, zonele comune), cu `--pasi-513 8000`, puncte la 1.000 și **S = 600 s**, scris **de două ori** în aceeași
listă. Pornirea 1: bucăți până la pasul ~5.169 (T537), ~10 min de ceas + pornirea. Pornirea 2: simboluri de la ~5.170 la 8.000
= ~2.830 de pași × ~0,35 s ≈ 16–17 min + pornirea. Cu tot cu pornirile: ~35–40 min. Candidatul: primul `cand-…` cu P6-652 (P-A),
P6-654, P6-656 (T51-1) și comutatorul, verde în `laborator-tuf/teste-os.md`.

## 2. Predicția (scrisă ÎNAINTE de orice cifră; regula nu se schimbă după cifre)
Pentru varianta (b), pe candidatul de mai sus, liberul MĂSURAT înainte de arenă presupus 7.474 ± 40 MiB (A3 / A4); altfel marjele
se mută cu liberul, după formulele din paranteze. K = ultimul pas pe bucăți; la S = 600 s, **K = 5.169 ± 150** (în general
⌈S / 0,1161⌉ ± 3 %).

- **PT-1 (pornirea 1, bucăți — doar că proba e bună):** rândul porții R45-1 `= 3586 MiB` (± 2) `-> INCAPE (marja 3.631 ± 40)`
  (altfel liber − 3.843 ± 5); rândul P-A: simboluri `INCAPE (marja 1.035 ± 40)`, cea mai rea = simbolurile, rândul pornește; T51-1
  `lot 6 x 128 … arena 2713 MiB` (± 1); liber după arenă 4.020 ± 10; pasul 114,8 ± 3 ms; `capatul fazei pe bucati … incheiata dupa
  pasul K`, punctul scris în `punct-proba.ck`; toți pașii numere. (90 %)
- **PT-2 (PF-4, pornirea 2, memoria la trecere):** `acum: faza pe SIMBOLURI, din punctul fazei pe bucati`; `trecerea la simboluri
  (P6-519 pasul 4): faza pe bucati incheiata dupa pasul K, ceasul ≈ S s; primul pas pe simboluri K + 1`; poarta P6-632
  `6182 MiB` (± 2) `-> INCAPE (marja 1.035 ± 40)` (altfel liber − 6.438 ± 5); T51-1 `lot 6 x 512 … arena 5986 MiB` (± 1), încape;
  liber după arenă **1.280 ± 20** (I16 MĂSURAT; altfel liber − 6.194 ± 20). (85 %)
- **PT-3 (faza pe simboluri merge):** pașii K + 1 … 8.000 rulează toți, toți numere, `check: DA`, fără `NU A RULAT` și fără
  `NU A TERMINAT`; m, v, pasul AdamW și ceasul continuă (rândul P6-519 pasul 4). (85 %)
- **PT-4 (nimic atins):** `punct.ck` (pasul 117.064, sha `20a67755…`) la fel la începutul și la capătul listei; niciun model scris;
  copia 88.000 neatinsă; doar `punct-proba.ck` rescris. (95 %)
- **PT-5 (informativ, fără vot):** pasul pe simboluri **350 ± 35 ms** (I16: 349,5 MĂSURAT); prima pierdere pe simboluri un număr sub
  ln 16.384 = 9,70 (salt față de pierderea pe bucăți posibil: unitățile diferă); `garda_creste 250` în punctele pornirii 2.

**Regula:** **PF-4 TRECE doar cu PT-2, PT-3 și PT-4 DA.** PT-1 NU = proba nu e bună (se repetă, nu e verdict). PT-2 NU din
`NU INCAPE` = poarta P-A ar fi trebuit să refuze încă de la pornirea 1 → greșeala e în P-A, se cercetează înaintea nopții.
PT-4 NU = oprire și alarmă la centru, oricare ar fi restul.

## 3. Ce e CALCUL aici (T537, 1 / 1, prin biblioteca noastră)
| Ce | T537 | Pe placă / OS |
|---|---|---|
| Arena pe bucăți înainte de R-3 (T51-1) | 2.713 MiB | OS scrie `2713` (P6-656) |
| Arena pe simboluri înainte de R-3 / R-8 (T51-1) | 5.986 MiB (budget 5.985) | OS scrie `5986` |
| Poarta pe simboluri: arena 5.253 + acc 482 + zone 447 | 6.182 MiB → INCAPE +1.035; pragul liber 6.438 | I16 MĂSURAT 6.182 / +1.035 |
| Liber după arenă pe simboluri | 1.291 (CALCUL) | I16 MĂSURAT 1.280 |
| Capătul fazei: S = 600 s / 7.296 s | pasul ~5.169 / ~62.853 | — |

Nou pentru placă: nimic (aceleași programe, registre, comenzi; doar momentul trecerii). Nu schimbă interfața publică a niciunui crate.
