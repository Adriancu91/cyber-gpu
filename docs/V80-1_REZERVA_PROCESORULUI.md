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

## 4. Îndreptările reviziei (R81-1, R81-2) — sesiunea 565, 1 ian 2027

**De unde vine:** `PREDARE → cyber-gpu` din `stare/e25-revizie-motor.md` (sesiunea 81), `echipa-25/e25-revizie-motor/V80-RASPUNSURI.md` §1.
Revizia a refăcut tabelul de la §1 și îl găsește la fel (V80-1: DA). Ne îndreaptă două formulări. Le-am verificat în codul OS
(`gpu_i14.rs` la `40ed9a9`, ramura pazei pe două locuri, aceeași cu `cc24ac5`): **amândouă sunt corecte.** Socoteala nouă e
în **T565** (același fișier de test ca T564, CALCUL, scris DUPĂ cifre).

1. **R81-1 — DA (citit în cod):** coloana W = `asteptarea partilor` adună două așteptări: W1 (bucata 1 a pasului) și W2
   (bucata 2: `opt_step` + copiile înapoi). Ordinea în pas: P → W1 → verdictul + trimiterea bucății 2 (în nicio coloană) →
   S (bucata 1 a pasului următor, pusă la coadă **după** bucata 2) → W2. Deci „câștigul în pas = min(câștigul plăcii, W)”
   de la §2 e **o margine de sus**, nu valoarea sigură. **Îndreptat:** plafonul pentru predicțiile pe bucăți se scrie de acum
   „cel mult min(câștigul plăcii, W)”.
2. **R81-2 — DA (citit în cifre):** P + W (85,3 ms) **nu** e „fereastra în care lucrează placa”; placa lucrează 114,1 ms din
   pasul de 114,7 (în afara plăcii 0,6 ms = verdictul + trimiterea bucății 2). Formularea de la §1 (tabel, rândul P + W, și
   „32 % / 21 % din fereastra plăcii”) era greșită; cifrele rămân. **Concluzia „S nu intră în rezervă” rămâne**, ca și
   regula V80P (scrisă înainte; P + W fix e tot o cifră bună de urmărit). Nicio regulă nu se schimbă.
3. **Ciudățenia reviziei (pașii fără pregătire: W ≈ 91,5 ms = placa − ~22,6 ms) — o explicație, DEDUS (nu MĂSURAT):**
   pe un pas obișnuit, cât procesorul e în S (28,8 ms), placa termină bucata 2 (d2) și **începe deja bucata 1 a pasului
   următor** (părțile ei sunt trimise chiar atunci, în spatele bucății 2). Pasul următor pornește deci cu x = S − d2 din bucata
   lui 1 deja lucrat. Pe pașii cu punct (33 de pași, P = 0, S = 0) procesorul doar așteaptă tot restul: W = placa − x.
   - Cifrele: x = 114,1 − 91,5 = **22,6 ms**; pe simboluri (13:34) 347,2 − 324,2 = **23,0 ms** — la fel, cum trebuie dacă S
     și bucata 2 sunt aceleași (același model, 98.022.912 parametri, același S de 28,8 ms). Pe simboluri e un singur rând.
   - De aici **bucata 2 ≈ d2 = 28,8 − 22,6 ≈ 6,2 ms.** Verificare de bun-simț: pasul Adam pe 98 M parametri mută 7 × 4 B pe
     parametru = 2,74 GB; la 608 GB/s (maximul plăcii) ar dura cel puțin 4,5 ms; 6,2 ms înseamnă ~73 % din maxim. Plauzibil.
   - Bucata 1 ≈ P + W + x ≈ 107,9 ms; 107,9 + 6,2 = 114,1 ms = timpul plăcii pe pas. Se potrivește.
4. **Ce înseamnă pentru R81-1 (DEDUS):** bucata 2 (~6 ms) se termină cât procesorul e încă în S, deci pe pașii obișnuiți
   **W2 ≈ 0 și practic toată rezerva e W1.** Un câștig al plăcii în bucata 1 se vede până la ~W (27 ms mediana, 18 ms cel mai
   rău). Un câștig doar în bucata 2 se vede prin bucata 1 a pasului următor, care pornește mai devreme — dar numai cât
   procesorul a apucat să-i trimită părțile; acolo S (trimiterea, 28,8 ms) e a doua limită. De aceea plafonul rămâne margine
   de sus, cum spune revizia.

**Predicție, scrisă ÎNAINTE de orice cifră W1 / W2** (azi nu există; doar dacă OS-ul scrie vreodată W1 și W2 separat, cum
propune revizia — nu cerem cod pentru asta):

| Pred. | Ce așteptăm pe faza pe bucăți (16 × 768, 6 × 4, aceeași formă ca rândul 6) | Încredere |
|---|---|---|
| **PW-1** | pe pașii obișnuiți (după pasul 10, fără punct): W2 mediana ≤ 1 ms | 80 % |
| **PW-2** | pe pașii cu punct (P = 0, S = 0): W2 = 6,2 ± 1,5 ms | 70 % |
| PW-3 (inf.) | W1 + W2 = coloana W de azi, ± 0,1 ms (aceeași măsurătoare, doar împărțită) | 95 % |

**Judecata:** explicația de la punctul 3 („bucata 2 ~6 ms, ascunsă sub S; rezerva e W1”) **DA** dacă PW-1 și PW-2 sunt DA;
**NU** dacă W2 mediana pe pașii obișnuiți trece de 5 ms (atunci bucata 2 e mai lungă decât S și cele ~23 ms vin din altă parte).
Regula nu se schimbă după ce se văd cifrele.

## 5. Sesiunea 566 (1 ian 2027): predarea reviziei `N1-RAND7-0221.md` §2–§3

- **Cauza V80-1 e acum MĂSURATĂ** (rândul 7 al nopții 1, pe simboluri): lotul citit de pe disc în 10,95 ms în medie;
  P pe ferestre de pe disc 62,6 ms față de 21,9 ms pe loturi sintetice (+40,7 ms; 4 × 10,95 = 43,8 ms). Socoteala noastră
  din 564 (4 × ~10,3 ms) se potrivește în banda ±6 ms. Regula V80P rămâne cum e scrisă (nu se schimbă după cifre).
- **R82-1 (de știut pentru plafon):** pe simboluri, ~7,6 % din pași au P și S dublate (P 107–136 ms, S 48–59 ms). Azi nu
  contează (W ≥ 152 ms). Pe bucăți n-a apărut în 110 pași citiți. **Pentru orice predicție nouă de viteză pe bucăți:**
  plafonul min(câștigul plăcii, W) e pe pașii obișnuiți; dacă R82-1 ar apărea pe bucăți la o placă mai rapidă, acei pași ar
  pierde ~30–60 ms. La proba V80P (dacă vine) citim și rândurile pe pas pentru asta. Nu cerem cod.

## 6. Îndreptare (sesiunea 567, 1 ian 2027): numărul de parametri de la §3

La §3 am folosit 98.022.912 parametri: e modelul vechi de 12 straturi (cel citit de chat), nu forma nopții. Forma 16 × 768 are
**126.383.616** greutăți (T567-1). Pe ele Adam mută ~3,54 GB: la 608 GB/s cel puțin 5,8 ms, deci bucata 2 de ~6,2 ms ar fi la ~94 %
din maximul plăcii (nu 73 %). Explicația de la §4.3 rămâne DEDUS, mai strânsă; **regula PW-1…3 nu se schimbă.** Detaliile:
`docs/C-221_DRUMUL_RAM_PLACA.md` §4.
