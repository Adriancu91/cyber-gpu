# C-210 · Predarea OS `bdca408` (R45-1): verificarea Cyber-GPU și predicția pentru noaptea A4

Cyber-GPU, sesiunea 531, 27 dec 2026 22:10–23:00 (cloud, FĂRĂ placă). Nimic de aici nu e MĂSURAT pe RTX 3070 Ti.
Predarea: `stare/cyber-universe.md` (hub), „PREDARE → centru + cyber-gpu: (nota centrului 19:25, întrebarea porții)”.
Codul citit: `cyber-universe` `bdca408` (P6-644), `kernel/src/drivers/gpu_i14.rs` ~16280–16345 (doar citire).
Socoteala: T536 `crates/nvidia-ga104/tests/calc_c210_r45_1.rs` (CALCUL, gazdă).

## 1. Ce face `bdca408`
- Pe placă, pe faza pe bucăți (`patch_k > 0`), arena porții = `probe0.bytes()` (planul pe bucăți, R-3 deja scos); `acc` și zonele
  rămân ale lui `model_mare::budget`; `preflight` judecă pe liberul MĂSURAT; `may_start` neschimbat (LA LIMITA doar ca probă).
- Faza pe simboluri de după trecere e o rulare nouă (`after_k = 4`) și trece la pornirea ei prin poarta P6-632 (budget − R-3 − R-8
  ale planului pe simboluri), dacă rândul are `--mareste-16` (`grow_on`) — punctul de pe bucăți e semnat `marit`, deci rândul îl are.

## 2. Verificarea (T536 1/1 CALCUL, formula OS rulată prin biblioteca noastră, liber 7.474 MiB = A3)
| Ce | T536 | OS (P6-644 / modelul T45) | Verdict |
|---|---|---|---|
| Faza pe bucăți: arena 2.656 + acc 482 + zone 447 | 3.586 MiB → INCAPE +3.631 | 3.585 MiB → INCAPE +3.632 | la fel (1 MiB = rotunjirea la MiB) |
| `acc` din budget = `acc` al planului pe bucăți | da (gradienții nu depind de T) | — | corect |
| Simboluri la trecere (P6-632) | 6.182 MiB → INCAPE +1.035 | I16: INCAPE | la fel |
| `worst_fit` (P-A) față de R45-1 la 16 × 768 | aceeași hotărâre (pornește) | — | echivalente aici |

**Concluzia:** R45-1 e corect și ajunge pentru A4. Diferența față de P-A: P-A refuză din start un rând care n-ar încăpea pe simboluri;
R45-1 află asta abia la trecere (faza pe bucăți se face, punctul ei rămâne pe disc, faza pe simboluri spune `NU A RULAT`, nimic
mapat). La 16 × 768 cu liberul de la A3 asta nu se întâmplă: simbolurile rămân INCAPE cât liberul MĂSURAT ≥ **6.951 MiB**
(523 sub A3); bucățile până la 4.355 MiB. **P-A pasul 1 (verificarea simbolurilor de la pornire) nu mai e necesar pentru A4**;
rămâne o propunere, de luat doar dacă liberul la pornire scade sub ~7.000 MiB sau se schimbă forma.

## 3. Predicția pentru noaptea A4 pe `bdca408` (scrisă ÎNAINTE de orice cifră; regula nu se schimbă după cifre)
PF-1 / PF-2 (sesiunea 530) au fost scrise pentru codul P-A; pe `bdca408` PF-1 se citește ca PF-1R mai jos (rândul porții e altul),
PF-2 rămâne cuvânt cu cuvânt.
- **PF-1R:** rândul porții `poarta pe faza pe bucati (R45-1): arena planului pe bucati 2656 MiB` și rândul `poarta (model_mare::preflight)`
  cu `= 3585 … 3586 MiB` și `-> INCAPE (marja M)`, M = 3.632 ± 40 dacă liberul MĂSURAT e 7.474 ± 40 (altfel M = liber − 3.842 ± 5);
  rândul de noapte (> 26.000 de pași) pornește, fără `NU A RULAT`. (90 %)
- **PF-2:** liber după arenă pe bucăți 4.020 ± 10 MiB (nimic mapat nu se schimbă față de A3). (90 %)
- **PF-4:** dacă noaptea ajunge la trecere: rândul P6-632 al fazei pe simboluri → `INCAPE (marja 1.035 ± 40)` la liber 7.474 ± 40
  (altfel marja = liber − 6.439 ± 5) și faza pornește. Dacă nu ajunge la trecere: NEDECIS. (85 %)
- **PF-3 (inf.):** un rând-probă spune la fel INCAPE, restul ca A3. (95 %)
- **Regula:** **R45-1 trece pe placă doar cu PF-1R și PF-2 DA.** PF-4 NU (simbolurile refuzate la trecere) → P-A pasul 1 devine necesar
  (propunerea din `C-210_poarta_pe_faze.md` rămâne valabilă), fără să schimbe verdictul fazei pe bucăți.

Nou pentru placă: nimic (aceleași programe, registre, comenzi; doar cifra porții). Sursele: codul OS citit (proprietarul e Cyber Universe OS),
biblioteca noastră `model_mare`.
