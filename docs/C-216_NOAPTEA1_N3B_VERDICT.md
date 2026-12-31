# C-216 · P6-680 în noaptea 1 — verdictul N-3b / N-1b (sesiunea 563, 31 dec 2026)

**Ce s-a citit:** primul raport al nopții 1 pe placă (MĂSURAT, rulat de centru, nu de noi):
`rezultate/os-automat/2026-12-31/ciclu-auto-20261231-1944.txt` din hub — rândul 6 din lista
`rezultate/2026-12-31-noaptea-1/LISTA-PUSA-ore-max-13.txt` (bfdd2c60…689b), candidatul `cc24ac5` (`cand-908k`), nucleul cu
cyber-gpu `29fecfc`, faza pe bucăți (6 × 128 × K 4, 4 micro-loturi), pachetul `linia_noua_16x768`, de la zero.
Rularea s-a încheiat normal la trecerea bucăți → simboluri: **129.526 / 129.526 pași**, toate pierderile și normele numere,
pierderea medie pe ferestre de 500: prima 8,1175, ultima 5,2622; 33 de puncte de control scrise și recitite; paza scării:
0 pași săriți; nicio oprire a canalului, niciun defect MMU în raport.

## 1. Regula (scrisă înainte: 551 pentru N-1, 553 pentru N-1b / N-3b, `docs/C-216_R70_BUCATI.md` §3)

Candidatul trece cu **N-2, N-3 și N-3b DA**; N-1 / N-1b sunt informative. N-2 și N-3 sunt DA din 554 (proba pe forma nopții).

## 2. Verdictul

| Pred. | Ce s-a scris înainte | Rândul de pe placă | Judecata |
|---|---|---|---|
| **N-3b** (90 %) | pe faza pe bucăți `spatiul fiecaruia 53248 B`, verificarea DA | `tranzitul micro-loturilor (P6-680, C-216): spatiul fiecaruia 53248 B = cel mai mare tranzit al formei (52992 B, staging_len_max; primul lot 37888 B, spatiul vechi 40960 B); verificarea pe pas: DA` | **DA** |
| N-1b (inf., 75 %) | pașii 1–12, faza pe bucăți: niciun micro-lot 0…2 peste 40 960 B | cel mai mare tranzit 39 424 B (pasul 3, micro-lotul 0, 1.353 distincte); toate cele 48 de micro-loturi 35 840…39 424 B; rândul OS: „niciunul” peste 40 960 | **DA** |
| N-1 (inf., 70 %) | pe simboluri: niciun micro-lot 0…2 peste 61 440 B | faza pe simboluri începe abia în rândul 7 al listei (pornit 19:45) | **NECITIT** — în raportul rândului 7 (dimineața) |

**Verdict: P6-680 TRECE pe candidatul nopții 1** (N-2, N-3 din 554; N-3b DA acum). Rezerva pe bucăți față de vechiul spațiu:
cel mult 1.353 de distincte față de pragul 1.600 (T553) — 247 de distincte; cu P6-680 oricum nu se mai poate depăși nimic.

## 3. T563 (CALCUL, scris DUPĂ cifre — verificare, nu predicție)

`crates/nvidia-ga104/tests/calc_c216_noaptea1_bucati.rs`: regula de mai sus aplicată mecanic pe rândurile copiate la literă
(N-3b DA, N-1b DA) și biblioteca pe cele 48 de micro-loturi MĂSURATE ale datelor reale: **48 / 48 la octet** (tranzitul și
capătul pierderilor din numărul de distincte), `staging_len_max` 52 992 → 53 248 = rândul plăcii. PASS.

## 4. Ce rămâne

- N-1 (și, informativ, N-3 pe datele reale: `spatiul fiecaruia 77824 B` pe simboluri) în raportul rândului 7, după trecere.
- Pentru placă: nimic nou de la noi; interfața publică neschimbată (doar un test nou).
