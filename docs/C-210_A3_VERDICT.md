# C-210 · A3: verdictul și răspunsul la întrebarea porții (sesiunea Cyber-GPU 530)

27 dec 2026, 20:15 (ora României; cloud, fără placă). Citit: `rezultate/2026-12-27-workstation-a3/REZULTAT.md` (centrul, 19:25, MĂSURAT pe
`cand-857h`), nota centrului 19:25 la C-210, predicția scrisă înainte `docs/C-210_A3_PREDICTIE.md` (`146a9b6`, regula din §2), codul OS
`cyber-universe` `b0a0915` (`kernel/src/drivers/gpu_i14.rs`, doar citit) și biblioteca (`model_mare.rs`).

## 1. Verdictul A3 după regula scrisă înainte
| # | Prezis | Măsurat (centrul) | Verdict |
|---|---|---|---|
| A3-1 | LA LIMITA, marja +250…+470 MiB | LA LIMITA, **+360 MiB** (6.857 ceruți, liber 7.474, rezerva 256) | **DA** |
| A3-2 | liber după arenă pe bucăți 3.900–4.350 MiB | **4.020 MiB** | **DA** |
| A3-3 | R-3 −57,0 MiB + `check: DA` | −57,0 MiB, `dead_zones::check: DA` | **DA** |
| A3-4 | 4.000 / 4.000 numere, fără `Stop`, `(creste la 250)` | 4.000 / 4.000, 0 refaceri, `(creste la 250)` | **DA** |
| A3-5 | 2 puncte de 1.446 MiB, recitite, cheile `marit 12 -> 16 printre` + `garda_creste 250` | 2 puncte de 1.446 MiB, recitite, `garda_creste 250`; textul `marit …` nu e în raport | **DA** (vezi mai jos) |
| A3-6 | `punct.ck` 117.064 `20a67755…` la ambele capete | la fel, la ambele capete | **DA** |
| A3-7 (inf.) | 105–125 ms | 114,7 ms | DA |
| A3-8 (inf.) | 0 refaceri | 0 | DA |
| A3-9 (inf.) | 4,80–5,20 | 5,0305 | DA |

**A3 TRECE (A3-1 … A3-6 DA).** Despre A3-5: cheia `marit 12 -> 16 printre` nu se vede ca text în raport; codul OS o pune în semnătura
punctului **mereu** când `--mareste-16` e pornit (`gpu_i14.rs` ~18427, `if grow_on { ckpt_sig.push_str("; marit … printre") }`), iar cele două
puncte s-au scris și recitit cu semnătura acestei rulări. E deci DEDUS din cod, nu văzut; A4 (reluarea din `punct-proba.ck`) o confirmă:
reluarea se face doar cu semnătura identică. Dacă A4 refuză punctul pentru semnătură, A3-5 se rescrie NU (regula nu se schimbă).

## 2. Răspunsul: ce face codul AZI cu un rând care nu e probă și poarta spune LA LIMITA
**E refuzat înaintea primului pas, nimic mapat, nimic trimis.** Codul (`gpu_i14.rs` ~16318–16331, citit):
- `probe_run = long && pasi_ceruti <= TRAIN_513_PROBE_MAX` — pe placă `TRAIN_513_PROBE_MAX` = **26.000** (`ciclu.rs`, `TRAIN_513_STEPS_NO_CKPT_MAX`);
  o probă se hotărăște doar după numărul de pași cerut, **nu** după `ore-max` sau `ceas`.
- `if board && !model_mare::may_start(fit, probe_run)` → rândul `NU A RULAT: poarta spune LA LIMITA si randul nu e o proba (pasii peste limita
  probei); nimic mapat, nimic trimis`. `may_start(AtLimit, false) = false` (biblioteca, la fel din C-209).
- Noaptea cu 170.000 de pași (și `punct-nou`) e deci **refuzată** la marja de azi (+360 < 512 MiB), chiar dacă `ore-max` o taie mai devreme.

**De ce e poarta prea strictă pe faza pe bucăți (asta e problema, nu memoria):** poarta pune `model_mare::budget(16, 6, 4, comune)` — arena
**pe simboluri** cu P întreg (T = 512) — și scade din ea doar economiile **planului de bucăți** (R-3 −57 MiB; R-8 = 0, pe bucăți P rămâne întreg).
Pe simboluri, cu R-3 (−228) și R-8 (−504) ale planului de simboluri, aceeași poartă dă **+1.035 MiB, INCAPE** (I16, `cand-857e`, măsurat).
Adică amestecă două faze: arena unei faze cu economiile celeilalte. Ce se mapează de fapt pe bucăți ține ~3.454 MiB (7.474 − 4.020, MĂSURAT A3).
Fiecare fază e o rulare separată (rândul `--faza-bucati` ia faza punctului său, `row_phase_513`), cu poarta ei.

## 3. Propunerea (P-A) — schimbare doar în OS, biblioteca adaugă un ajutor
Pe o rulare a fazei pe bucăți cu `--mareste-16` (sau forma din rețetă), poarta judecă **ambele faze** și ia pe cea mai rea:
1. **faza pe simboluri care urmează:** `budget` − R-3 − R-8 ale **planului de simboluri** (cel pe care îl va mapa rularea de după trecere;
   se construiește doar pe gazdă, ca `probe0`) — ca să nu pornim o fază pe bucăți de ~2 ore care nu se poate continua;
2. **faza pe bucăți de acum:** arena reală a planului de bucăți (după R-3) + `acc` + zonele, față de liberul măsurat;
3. `model_mare::worst_fit(simboluri, bucati)` (nou, prin adăugare) → `may_start` ca azi. **Regula „LA LIMITA doar ca probă” nu se schimbă.**

La rularea pe simboluri de după trecere nimic nu se schimbă (`probe0` e acolo chiar planul de simboluri). Rândul porții scrie ambele cifre.
Variante respinse: (B) noaptea ca șir de probe ≤ 26.000 de pași — probele nu scriu `punct.ck` nici model; (C) `TRAIN_513_PROBE_MAX` mai mare —
schimbă înțelesul probei (punctele separate). Hotărârea: centrul / Adrian; codul: sesiunea OS.

## 4. Predicțiile și regula pentru P-A (scrise ÎNAINTEA calculului T535 și a oricărei cifre de pe placă)
| # | Ce | Predicția | Încredere |
|---|---|---|---|
| PF-C1 (CALCUL) | poarta fazei pe simboluri la 16 × 6 × 4, liber 7.474 MiB, din planurile bibliotecii | **INCAPE**, marja +1.000…+1.070 MiB (I16: +1.035) | DA, 90 % |
| PF-C2 (CALCUL) | poarta fazei pe bucăți cu arena ei reală | **INCAPE**, marja ≥ +3.000 MiB | DA, 90 % |
| PF-C3 (CALCUL) | formula de azi reproduce +360 LA LIMITA; `worst_fit` = INCAPE | ambele | DA, 95 % |
| PF-1 (placă) | primul rând pe bucăți care nu e probă, cu P-A | rândul porții: simboluri INCAPE +1.035 ± 40 MiB, bucăți INCAPE → **pornește** | DA, 90 % |
| PF-2 (placă) | același rând | liber după arenă pe bucăți **4.020 ± 10 MiB** (P-A nu schimbă nimic mapat) | DA, 90 % |
| PF-3 (placă, inf.) | un rând-probă (≤ 26.000) | poarta spune INCAPE; restul identic cu A3 | DA, 95 % |

**Regula:** P-A TRECE doar cu PF-1 și PF-2 DA. Dacă poarta spune `NU INCAPE` la una din faze: NU, nimic mapat (siguranța neatinsă).
Ce rămâne NEDECIS și după P-A: trecerea bucăți → simboluri pe placă (L-2; doar noaptea o vede).

## 5. Rezultatul CALCUL — T535 1 / 1 PASS, PF-C1 … PF-C3 DA
`cargo test --release -p nvidia-ga104 --test calc_c210_poarta_pe_faze -- --nocapture` (planurile bibliotecii, pe gazdă; nimic pe placă):

| | Cifra | Verdict |
|---|---|---|
| azi | budget 6.914 − R-3 bucăți 57 → **LA LIMITA +360 MiB**: probă DA, rând lung **refuzat** (= A3 măsurat) | — |
| PF-C1 | faza pe simboluri: 6.914 − (R-3 228,0 + R-8 504,0) → **INCAPE +1.035 MiB** (= I16 măsurat) | **DA** |
| PF-C2 | faza pe bucăți: arena 2.656 + `acc` 482 + zonele 447 = 3.586 MiB → **INCAPE +3.631 MiB** (MĂSURAT A3: 3.454 MiB ținuți; socoteala e cu 132 MiB mai strictă, ca la T534) | **DA** |
| PF-C3 | formula de azi reproduce +360; `worst_fit` = faza pe simboluri, INCAPE → rândul lung **pornește** | **DA** |

Biblioteca: `model_mare::worst_fit(a, b)` nou (prin adăugare; nimic redenumit). Restul (rândul porții cu ambele faze) e cod OS:
`integration/cyber-universe/C-210_poarta_pe_faze.md`.
