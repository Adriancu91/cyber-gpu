# V80-1 · Rezerva procesorului pe faza pe bucăți — răspunsul Cyber-GPU (sesiunea 564, 31 dec 2026)

**De unde vine:** `PREDARE → cyber-gpu` din `stare/e25-revizie-motor.md` (sesiunea 80), nota
`echipa-25/e25-revizie-motor/N1-RAND1-1944.md` §4. Revizia spune: pe faza pe bucăți, cu ferestrele pachetului,
procesorul are doar ~20–25 ms de rezervă pe pas; o accelerare a plăcii mai mare de ~20 % nu s-ar vedea în pas.

**Ce am citit (MĂSURAT de centru, nu de noi):** `rezultate/os-automat/2026-12-31/ciclu-auto-20261231-1944-procesorul-513.txt`
(sha256 `17ef1e7b…b096`): cele 140 de rânduri `procesorul in pasul` (pașii 1–10, fiecare al 1000-lea, ultimul), rândul
`pasul intreg` și rândul `loturile trase pe rand de pe disc`; pentru comparație, `ciclu-auto-20261231-1334-procesorul-513.txt`.
Socoteala e în testul **T564** (`crates/nvidia-ga104/tests/calc_v80_rezerva_procesorului.rs`, CALCUL pe gazdă, scris DUPĂ ce
am văzut cifrele — verifică, nu prezice).

## 1. Ce iese din cifre

Pe cei 97 de pași „liniștiți” (după pasul 10, fără cei 33 cu punct de control):

| Ce | Mediana | Cel mai mic … cel mai mare |
|---|---|---|
| P = `pasul urmator pregatit` (procesorul pregătește, placa lucrează) | 58,1 ms | 50,1 … 67,7 |
| W = `asteptarea partilor` (procesorul a terminat și așteaptă placa) = **rezerva** | **27,1 ms** | **17,8** … 35,1 |
| S = `partile urmatoare trimise` | 28,8 ms | 28,4 … 33,4 |
| **P + W** (fereastra în care lucrează placa) | **85,3 ms** | 80,7 … 85,8 (abatere 0,5 ms) |
| P + W + S | 114,0 ms | = pasul întreg, mediana 114,7 ms |

1. **Rezerva e MĂSURATĂ, nu doar calculată:** P + W stă fix la 85,3 ms, deși P variază cu 17 ms. Asta înseamnă că pe fiecare
   pas citit placa a fost cea care a hotărât fereastra, iar procesorul a avut timp liber: în mediană 27,1 ms (24 % din pas,
   32 % din fereastra plăcii), în cel mai rău pas citit 17,8 ms (16 % din pas, 21 % din fereastra plăcii).
2. **Pragul reviziei (~20 %) e bun ca margine sigură.** Mai exact: o accelerare a plăcii pe faza pe bucăți se vede întreagă
   în pas doar până la ~18 ms pe pas (cel mai rău pas citit); între ~18 și ~27 ms se vede doar o parte; peste ~27 ms (mediana)
   procesorul ajunge primul la limită. S (28,8 ms) nu se suprapune cu P, deci nu intră în rezervă.
3. **Cauza (citirea de pe disc) e probabilă, dar încă CALCUL:** 518.152 de loturi citite = 4 × 129.526 + 48 (pașii 1–12
   citiți a doua oară, R69-4), media 10,27 ms pe lot, deci ~41,1 ms din P. Fără ele, P ar fi ~17,0 ms. Rularea de la 13:34
   (loturi sintetice) are P = 21,6 ms, dar e pe **faza pe simboluri** (pas ~349 ms, alt plan), nu pe bucăți: cifrele se
   potrivesc, dar nu dovedesc. De aceea revizia are dreptate să ceară proba pe aceeași fază.

## 2. Ce înseamnă pentru predările noastre deschise

Niciuna dintre predicțiile noastre deschise nu promite o accelerare pe faza pe bucăți: F7N-2 (−34 ± 8 ms), FS-3, R-V4b,
R3a-3 și P20 sunt toate pe faza pe simboluri (~349 ms pe pas), unde rezerva procesorului e ~295 ms și nu contează.
**Nicio regulă scrisă nu se schimbă.** De acum, orice predicție nouă de viteză pe faza pe bucăți se scrie cu plafonul de mai
sus: câștigul în pas = min(câștigul plăcii, W), cu W = 27 ms (mediana) / 18 ms (cel mai rău).

## 3. Regula probei propuse de revizie (scrisă ÎNAINTE de cifre; proba o pornește doar centrul)

**Proba V80P:** același rând de 200 de pași pe faza pe bucăți (16 × 768, 6 × 4, aceleași opțiuni ca rândul 6 al nopții 1),
o dată cu ferestrele pachetului (A) și o dată cu loturi sintetice de aceeași formă (B). **Întrebare pentru OS înainte:**
poate rula faza pe bucăți cu loturi sintetice fără cod nou? Dacă nu, proba nu se face acum (nu cerem cod OS doar pentru ea).
Nou pentru placă: nimic (aceleași programe, alte date).

| Pred. | Ce așteptăm (B față de A, mediana pașilor 11–200 fără punct) | Încredere |
|---|---|---|
| **V80P-1** | P scade cu 41 ± 8 ms (de la ~58 la 10…25 ms) | 75 % |
| **V80P-2** | P + W rămâne 85,3 ± 3 ms în ambele (placa nu vede datele) | 85 % |
| **V80P-3** | pasul întreg (mediana) în ±2 % între A și B | 85 % |
| V80P-4 (inf.) | rândul `loturile trase` lipsește sau arată 0 la B | 70 % |

**Judecata:** V80-1 (cauza = citirea de pe disc) **DA** dacă V80P-1 și V80P-2 sunt DA; **NU** dacă P scade cu mai puțin de
15 ms (atunci diferența de ~37 ms vine din altă parte a pregătirii pe bucăți, de căutat în codul OS). V80P-3 doar arată că
azi procesorul nu frânează. Regula nu se schimbă după ce se văd cifrele.

**Părerea noastră:** proba nu e urgentă. Plafonul de la §1 e deja măsurat; proba spune doar ce anume să micșorezi dacă
cineva aduce o accelerare de peste ~20 ms pe faza pe bucăți. Azi nimeni n-are una. Dacă vine, prima mișcare ieftină (cod OS)
ar fi citirea ferestrelor pasului următor mai devreme (din pasul de dinainte) — nu e treaba driverului.
