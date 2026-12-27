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

## 3. Rezultatul — T532 16 / 16 PASS (SIMULARE), toate patru predicțiile DA
`cargo test --release -p nvidia-ga104 --test sim_c205_zone_comune t532` (522 s), Plain / Fused × n = 2 / 4:

| | Rezultat | Verdict |
|---|---|---|
| ZA-1 | zone comune, 32 = `ctx`: la bit (pierderi, norme, toate 1.150.720 de greutăți, `acc`), 4 / 4 | **DA** |
| ZA-2 | zone comune, 32 < `ctx` 64: la bit (1.152.768 de greutăți), 4 / 4 | **DA** |
| ZA-3 | drumul de azi, 32 = `ctx`: la bit, 4 / 4 | **DA** |
| ZA-4 | drumul de azi, 32 < `ctx`: norma pasului 1 **NaN**, toate cele 1.152.768 de greutăți ne-numere, SIM-ul refuză `mm_tc` la pasul 2 (intrări f16 nevalide), 4 / 4 | **DA** (diferă) |

**Concluzia (SIMULARE, nimic pe placă):** biblioteca cere `acc` = 0 la pornire **doar** pe drumul fără `--zone-comune` cu textul mai scurt
decât `ctx` — acolo gunoiul din rândurile `emb_pozitie` nescrise ajunge în norma tăierii și strică tot din pasul 1. Pe forma lui Kronos
(lungimea 512 = `ctx` 512) și pe orice rând cu `--zone-comune`, conținutul lui `acc` la pornire nu contează deloc.
Pentru OS: dacă urcarea arenei pune zero în `acc` (e25 §3, cod OS — nu l-am verificat noi), a doua scriere se poate scoate pe toate drumurile;
dacă vreun drum OS nu urcă `acc` cu arena, păstrați zeroul doar acolo **și** doar dacă lungimea < `ctx`. Nota OS:
`integration/cyber-universe/C-210_zero_acc.md`. Biblioteca neschimbată (doar testul T532 adăugat în `tests/sim_c205_zone_comune.rs`).

**Nevăzut:** faza pe bucăți (`--faza-bucati`, planul de bucăți și trecerea la simboluri) și drumul M-1 (`_mv_ram`) nu sunt în T532;
după cod se comportă ca drumul cu `g = acc` la micro-lotul 0 (bucăți) sau ca zonele comune (M-1), dar n-am rulat.
