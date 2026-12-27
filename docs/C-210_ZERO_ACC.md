# C-210 · ZERO-ACC: are nevoie biblioteca de zerourile din `acc` puse la pornire?

Sesiunea Cyber-GPU 525, 27 dec 2026 (cloud, fără placă). Predarea `echipa-25/e25-revizie-motor/ZERO-ACC.md` (27 dec 05:31):
OS-ul scrie zerourile lui `acc` a doua oară, cuvânt cu cuvânt (~66 s la 12 straturi, ~85 s la 16), deși urcarea arenei le-a pus deja.
Codul care scrie e în OS (`gpu_i14.rs`), nu la noi. Partea noastră: **ce cere biblioteca** despre conținutul lui `acc` înaintea pasului 1,
pe fiecare drum al adunării, ca OS-ul să știe ce poate scoate fără să schimbe vreun bit.

## 1. Ce spune codul (citit, nu rulat)
- `Accum::uploads` (biblioteca): „`acc` = 0 înaintea primului pas”, pentru că rândurile gradientului `emb_pozitie` de după lungimea
  textului nu sunt scrise niciodată (nici în `g`, nici în `acc`).
- **Drumul de azi fără zone comune** (`micro` / `micro_mixed`): micro-lotul 0 scrie gradienții **în `acc`** (planul cu `g = acc`),
  cu „=”, nu „+=”; 1 … n−2: `acc = acc + g`; n−1: `g = acc + g`, apoi optimizatorul. Deci ce era în `acc` înainte se pierde, **afară de**
  rândurile pe care micro-lotul 0 nu le scrie (pozițiile ≥ lungimea textului, când lungimea < `ctx`).
- **Drumul cu zone comune** (`micro_mixed_shared` + `first_copy`, `--zone-comune`): după micro-lotul 0, `acc = g` pe **toți** cei
  4 · `n_params` octeți, la fiecare pas. Ce era în `acc` înainte nu se citește niciodată.

## 2. Predicțiile (scrise ÎNAINTEA testului T532; regula nu se schimbă după cifre)
Testul: modelul mic din T495 (2 straturi, E 64), 3 pași, n = 2 și 4, cu și fără fuziuni; `acc` pus la pornire pe **gunoi**
(NaN, ±inf, numere mari, biți la întâmplare) în loc de 0, față de aceeași rulare cu `acc` = 0. Totul SIMULARE (`gpu-sim`).

| | Ce | Predicția | Încredere |
|---|---|---|---|
| ZA-1 | zone comune, lungimea = `ctx` (forma lui Kronos: 512 = 512): pierderi, norme, greutăți, `acc` la capăt | la bit cu rularea cu 0 | 95 % |
| ZA-2 | zone comune, lungimea < `ctx` (32 din 64) | la bit cu rularea cu 0 | 90 % |
| ZA-3 | drumul de azi, lungimea = `ctx` | la bit cu rularea cu 0 (micro-lotul 0 scrie tot `acc`) | 80 % |
| ZA-4 | drumul de azi, lungimea < `ctx` | **diferă** (norma ne-număr sau greutățile altele): aici 0 e necesar | 90 % |

**Regula:** T532 trece doar dacă fiecare rând dă exact ce scrie la „Predicția”. Un rând greșit se scrie aici ca NU, cu cifra, nu se ascunde.

**Ce înseamnă pentru OS (dacă trec):** biblioteca cere `acc` = 0 la pornire doar pe drumul fără zone comune cu textul mai scurt decât `ctx`;
pe rândurile de azi (512 = 512) și pe orice rând cu `--zone-comune` nu cere nimic. Zerourile urcate cu arena (e25 §3, cod OS, necitit de noi)
ajung oricum. A doua scriere se poate scoate fără să se schimbe vreun bit; fiind drumul implicit al pornirii, intră ca **un singur lucru nou** pe o probă.

## 3. Rezultatul
(se completează după test)
