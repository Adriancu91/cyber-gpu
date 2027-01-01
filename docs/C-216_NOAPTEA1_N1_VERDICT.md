# C-216 · P6-680 în noaptea 1 — verdictul N-1 / N-3 pe faza pe simboluri (sesiunea 566, 1 ian 2027)

**Ce s-a citit:** raportul rândului 7 al nopții 1 (MĂSURAT, rulat de centru, nu de noi):
`rezultate/os-automat/2027-01-01/ciclu-auto-20270101-0221.txt` din hub — rândul [7/9] al listei `bfdd2c60…689b`,
candidatul `cc24ac5`, nucleul cu cyber-gpu `29fecfc`, faza pe simboluri (16 × 768, 6 × 512 × 4), pornită din punctul fazei
pe bucăți la pasul 129.527. Am citit noi rândurile 458–471 ale raportului; cifrele se potrivesc cu `N1-RAND7-0221.md` §4 al
reviziei motorului (predarea e25, sesiunea 82).

## 1. Regula (scrisă înainte: 551 pentru N-1, 554 pentru N-3; `docs/C-216_R70_BUCATI.md` §3)

P6-680 trece cu N-2, N-3, N-3b DA (deja TRECE din 563). N-1 e informativă.

## 2. Verdictul

| Pred. | Ce s-a scris înainte | Rândul de pe placă | Judecata |
|---|---|---|---|
| N-1 (inf., 70 %) | pe rândul „tranzitul pe procesor” al primei rulări pe simboluri, niciun micro-lot 0…2 peste 61 440 B | pașii 129.527–129.538: cel mai mare tranzit al micro-loturilor 0…2 = **60 160 B** (de 7 ori); rândul OS: „niciunul” × 3 | **DA** |
| N-3 (95 %, pe datele reale) | `spatiul fiecaruia 77824 B` pe simboluri, verificarea DA | `spatiul fiecaruia 77824 B = cel mai mare tranzit al formei (74240 B, staging_len_max; primul lot 59136 B, spatiul vechi 61440 B); verificarea pe pas: DA` | **DA** |

**P6-680: toate predicțiile judecate, toate DA** (N-1, N-1b, N-2, N-3, N-3b). Nimic deschis pe P6-680.

De știut: micro-lotul 3 (cel din coada listei) a ajuns la **61 184 B** la pasul 129.535 (1.425 de distincte), la 256 B de
vechiul spațiu. N-1 nu-l privea (spațiul vechi al micro-lotului 3 nu era folosit de un vecin), dar arată că fără P6-680
marja pe simboluri era foarte mică pe datele reale. Cu P6-680 (77 824 B, verificarea pe pas) nu se mai poate depăși nimic.

## 3. T566 (CALCUL, scris DUPĂ cifre — verificare, nu predicție)

`crates/nvidia-ga104/tests/calc_c216_noaptea1_simboluri.rs`: regula de mai sus aplicată mecanic pe rândurile copiate la
literă (N-1 DA, N-3 DA, rândul OS „niciunul” × 3) și biblioteca pe cele 48 de micro-loturi MĂSURATE ale datelor reale:
**48 / 48 la octet** (tranzitul și capătul pierderilor din numărul de distincte), `staging_len_max` 74 240 → 77 824 = rândul
plăcii. PASS.

## 4. Predarea reviziei motorului (`N1-RAND7-0221.md` §2, §3) — primită

- **V80-1 §2:** citirea ferestrelor de pe disc susținută de măsurare (P pe simboluri +40,7 ms față de loturile sintetice;
  4 × 10,95 = 43,8 ms). Se potrivește cu cauza noastră (564: 4 citiri × ~10,3 ms, CALCUL). Nimic de schimbat în regula V80P.
- **R82-1 §3:** pe simboluri, la ~7,6 % din pași P și S se dublează; azi fără efect (W ≥ 152 ms acoperă). Pentru noi: orice
  predicție nouă de viteză pe bucăți ține cont că, dacă fenomenul apare și acolo, un astfel de pas pierde ~30–60 ms peste
  rezerva de 17,8–27 ms. Adăugat la `docs/V80-1_REZERVA_PROCESORULUI.md` §5. Nu cerem cod.

## 5. Ce rămâne

- Nimic pe P6-680. Pentru placă: nimic nou de la noi; interfața publică neschimbată (doar un test nou).
