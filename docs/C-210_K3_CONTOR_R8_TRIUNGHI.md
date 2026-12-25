# COADA nr. 35: NEFINIT-A §5.4 (contorul K3 pe placă) și R-8 „Triunghiul împăturit” — doar socoteala

**Sesiunea Cyber-GPU 508, 25 dec 2026, cloud, FĂRĂ placă.** Totul de aici e **CALCUL** (lista de comenzi a pasului construită pe
gazdă, ca T515) sau **CITIT** (codul programelor din `tools/nak/`). Nimic nu rulează pe placă și nimic nu se simulează. Nicio linie de
bibliotecă nu se schimbă; nu e niciun program nou. Sursele: nota centrului 25 dec 10:05 la C-210, punctul 3 (`NEFINIT-A.md` §5.4 al
reviziei de motor) și nota 09:56 (R-8, fișa `idei/2026-12-25-adrian-tokenizare-cuantizare-fuziune.md` §6, Ideea C; trecută în
`studiu/2026-12-23_programul-x10/ECONOMIA-MOTORULUI.md` §3). Testul: T520 (`crates/nvidia-ga104/tests/calc_c210_bugetul_pasului.rs`).

## 1. Predicțiile (scrise ÎNAINTEA testului T520; regula nu se schimbă după cifre)

| # | Ce | Regula (DA dacă) | Predicția |
|---|---|---|---|
| K3C-1 | Lansările care fac scări pe 8 biți (programele cu `q8_scale`: `q8_rows`, `q8_cols_t*`, `ln_fwd_q8*`, `q8_wmax*`, `q8_wscale*`) în lista de 487 a unui micro-lot | între 60 și 200 | DA, 70 % |
| K3C-2 | Scările făcute pe micro-lot (suma pe lansările de mai sus) | între 100 000 și 2 000 000 | DA, 75 % |
| K3C-3 | Timpul în plus al contorului pe scară (o comparație pe scară, adunarea atomică doar la o scară stricată) | < 0,01 ms pe pas de 4 micro-loturi (socoteala la debitul SM86) | DA, 95 % |
| R8-1 | Zona P pe strat la lot 6 (B · H · T · T f32) | 72,0 MiB; 864 la 12 straturi | DA, 95 % |
| R8-2 | Împăturirea pe plăci de 64 × 64 (rândul de plăci `rt` lipit de `7 − rt`): dreptunghi 256 × 576 | o bijecție a plăcilor de sub diagonală (cu diagonala) pe dreptunghi, fără suprapuneri, fiecare rând la 16 octeți; eliberează 31,5 MiB pe strat = 378 la 12 straturi | DA, 95 % |
| R8-3 | Împăturirea pe câte 4 coloane (rândul i lipit de 511 − i, fiecare rotunjit în sus la 4 valori): dreptunghi 256 × 516 | bijecție a valorilor j ≤ i, fără suprapuneri, rândurile la 16 octeți; eliberează ≥ 425 MiB la 12 straturi | DA, 90 % |
| R8-4 | Forma exactă a fișei (256 × 513) | rândurile NU stau la 16 octeți (513 · 4 = 2 052) → nu se potrivește cu scrierile pe 128 de biți ale lui `attn_fwd_tc` | DA, 95 % |

## 2. K3: rezultatul (T520a, CALCUL pe cele 487 de comenzi ale unui micro-lot, lanțul implicit `--pas-q8 -wq -wqa -cst -pmax`)

| # | Cifrele | Verdict |
|---|---|---|
| K3C-1 | **97 de lansări** pe micro-lot fac scări: `q8_rows` 24, `ln_fwd_q8` 24, `q8_wscale` 25, `q8_wscale_g` 24 (`q8_cols_t` nu e în lanț; `q8_wmax` 49 face doar maximele parțiale, scările le fac cele două `q8_wscale*`) | **DA** |
| K3C-2 | **737 280 de scări** pe micro-lot: 73 728 de rânduri `q8_rows` + 73 728 `ln_fwd_q8` (exact) + cel mult 589 824 în `q8_wscale*` (margine de sus: un fir = o scară) | **DA** |
| K3C-3 | **+0,042 ms pe pas** (margine de sus, la debitul SM86, 3 instrucțiuni pe warp), adică 0,015 % din 273 ms | **NU** — greșeala mea: am socotit pe scară, dar în `q8_rows` / `ln_fwd_q8` toate cele 256 de fire ale blocului fac aceeași scară, deci comparația costă pe warp (1 198 080 de warp-uri pe micro-lot), nu pe scară |

**Ce vede contorul (CITIT, `tools/nak/q8_div.glsl`, `q8_rows.comp`; modelul T502):** scara cade la 1,0 doar când maximul e **±inf** (sau
când tot rândul e NaN). Un **NaN izolat nu schimbă scara** (FMNMX lasă NaN-ul deoparte la maxim), deci contorul pe scară **nu-l vede**: valoarea
lui iese −127 în tăcere. Pentru NaN ar trebui un contor pe valoare (o comparație `isnan` pe fiecare valoare rotunjită): ~283 de milioane de
valori pe micro-lot în `q8_rows` + `ln_fwd_q8` (margine de sus, 73 728 × (3 072 + 768)) → **≤ 0,1 ms pe pas** (CALCUL la debit, margine de sus).

**Ce propun (doar propunere; nimic scris în cod):**
- **K3-N, contorul (observație curată):** varianta `-DK3CNT` a celor 4 programe (fără `-DK3CNT` aceiași octeți, același SHA-256 ca azi): după
  `q8_scale`, `if (fir 0 && !(m <= FLT_MAX)) atomicAdd(cnt, 1)` (la `q8_wscale*`: fiecare fir, scara lui). +8 octeți în argumente (adresa
  cuvântului), **4 octeți** de memorie, un cuvânt citit pe pas odată cu norma (OS-ul ține diferența față de pasul trecut), un rând la 100 de
  pași lângă `pas-lung`. Opțional, în aceeași variantă, contorul pe valoare pentru NaN (al doilea cuvânt). Nu schimbă niciun număr al pasului.
  **Nou pentru placă:** 4 programe noi (variante), niciun registru nou. **Proba propusă (regula scrisă acum, înaintea oricărei cifre):** 6 × 4,
  200 de pași față de martor: K3N-a pierderi + norme la bit (95 %); K3N-b contorul 0 la fiecare pas (90 %); K3N-c pe matricea K3
  (8 × 128, un +inf, un −inf, un NaN în rânduri diferite): contorul pe scară = 2, contorul pe valoare = 1 (75 %); K3N-d pasul ± 0,2 %
  (informativ). Trece doar cu a, b și c DA.
- **K3-Z, „zgomotos” (mai târziu, doar după proba pazei G1–G4):** `q8_scale` întoarce NaN în loc de 1,0 când maximul e nefinit. Rândul nu mai e
  șters în tăcere: produsul iese NaN, norma iese NaN, paza P3 (`after_step`) reface pasul la S / 2. 0 ms, 0 octeți, nicio adresă nouă; pe
  pașii buni aceleași numere; schimbă doar pașii care azi trec stricați. Se sprijină pe P3, deci după verdictul ei.

## 3. R-8 „Triunghiul împăturit”: răspunsurile la nota 09:56 (T520b, CALCUL + CITIT)

| # | Cifrele | Verdict |
|---|---|---|
| R8-1 | P pe strat: 6 × 12 × 512 × 512 f32 = **72,0 MiB** (și în arenă 72,0); 12 straturi = **864,0 MiB** | **DA** |
| R8-2 | pe plăci 64 × 64, 256 × 576: bijecție fără goluri, rândurile la 16 octeți; păstrează 56,25 %; **−31,50 MiB pe strat: −378,0 / −504,0 / −819,0 MiB** la 12 / 16 / 26 de straturi | **DA** |
| R8-3 | pe 4 coloane, 256 × 516: bijecție, 768 de goluri (doar rotunjirea la 4), rândurile la 16 octeți; păstrează 50,39 %; **−35,72 MiB pe strat: −428,6 / −571,5 / −928,7 MiB** | **DA** |
| R8-4 | forma fișei, 256 × 513: rândul are 2 052 de octeți (4 mod 16) → nu se potrivește cu scrierile pe 128 de biți; teoretic −431,2 / −574,9 / −934,2 MiB | **DA** |

**(1) E adevărat că jumătatea de sus e zero și totuși păstrată?** **Păstrată: DA. Zero: doar în parte.** `attn_fwd_tc` (CITIT, antetul
programului) scrie P doar pe plăcile de sub diagonală și pe diagonală; pe plăcile de pe diagonală scrie 0 deasupra ei; **plăcile de deasupra
diagonalei nu sunt scrise deloc** (au ce era acolo). Programele înapoi nu le citesc niciodată (le aruncă printr-o alegere, testat cu NaN
deasupra diagonalei: T188 / T189 / T258 / T261). Deci zona e ținută și nu poartă nicio informație: 130 816 din 262 144 de valori (49,9 %),
**431,2 MiB la 12 straturi** (fișa: 432 — bine).

**(2) Câți MiB peste ce avem și cât costă adresarea.** Forma exactă a fișei nu se poate folosi așa (R8-4). Două forme bune:
- **A, pe plăci (256 × 576): −378 MiB la 12 straturi (−504 la 16, −819 la 26).** Adresa se schimbă o dată pe placă (o comparație, o alegere, o
  adunare); grila lui `attn_fwd_tc` ia deja rândurile de plăci x și nt − 1 − x în același bloc, exact perechea împăturirii. Cost: **PRESUPUS
  ~0 ms** (≤ 0,1 ms pe pas), nemăsurat.
- **B, pe 4 coloane (256 × 516): −428,6 MiB la 12 (−571,5 / −928,7).** +50,6 MiB față de A, dar adresa se socotește pe valoare (un minim, o
  comparație, o adunare), iar pe placa de pe diagonală scrierile trebuie oprite după coloana i rotunjită la 4 (altfel ar călca rândul pereche).
  Cost: **PRESUPUS ≤ 0,5 ms pe pas**, nemăsurat.
- Pentru amândouă: aceleași operații pe alte adrese → **aceleași numere prin construcție** (de arătat în SIMULARE). Programele atinse
  (variante oprite implicit, octeții de azi neschimbați): `attn_fwd_tc` (scrie), cele două programe ale atenției înapoi din lanț (citesc;
  stratul 0 are programul lui) → **3 programe noi**; plus `attn_p_tile` doar dacă și „P comun” e pornit.

**(3) Față de R-4 și „P comun”: care rămâne.** Iau din aceeași zonă doar cu **„P comun” (M-2)**: −792 MiB brut (+618 net, socoteala M-2)
pentru **+13,8 ms** la 12 straturi. Triunghiul A dă −378 pentru ~0 ms. Cu „P comun” pornit rămâne P-ul unui singur strat (72 MiB), deci
triunghiul ar mai adăuga doar 31,5 MiB — **nu se adună**. Cu restul lui R-4 (`act` din `u` −432, `h1` / `h2` −216) **se adună** (alte zone).
**Recomandarea mea: rămâne triunghiul A, ca prim pas pentru P** (0 ms față de 13,8 ms); „P comun” doar dacă tot lipsește memorie după el
(26 × 768). Ordinea propusă pentru memorie: R-3 (0 ms) → **triunghiul A (~0 ms)** → `act` din `u` (+9,1 ms) → `h1`, `h2` → „P comun”.
DEDUS (adunare de socoteli, nemăsurat): 16 × 768 la 6 × 4 cu starea pe placă, azi LA LIMITĂ +283 MiB, cu R-3 +673, **cu R-3 și triunghiul A ~+1 177**.

## 4. Ce urmează (fără placă acum)

- **K3-N:** CERERE către centru (după proba pazei NaN și proba (b)): dacă vrea contorul, îl scriu (4 variante `-DK3CNT`, modelul pe procesor,
  testul la bit în SIMULARE), apoi nota OS cu proba K3N-a…d de la §2.
- **R-8:** dacă centrul alege triunghiul A: modelul pe procesor al celor 3 programe cu adresa împăturită, testul la bit în SIMULARE față de
  forma de azi (predicțiile înainte), apoi nota OS. Paza NaN (P3) și L-3 rămân înaintea lui.
- Pe placă nu s-a încercat nimic; nicio cifră de aici nu e MĂSURATĂ.
