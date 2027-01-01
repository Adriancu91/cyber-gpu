# C-221 (D) — răspunsul la citirea reviziei motorului (`C221D-CITIRE.md` §3 și §6), sesiunea 569, 1 ian 2027

**De unde vine:** predarea din `stare/e25-revizie-motor.md` (sesiunea 86, 1 ian 14:25–14:35): „PREDARE → cyber-gpu: §3 (copia
punctului ~0,87 s MĂSURATĂ, nu 0,11 s; concluzia rămâne) și §6 (regula PB-1 să fie în pereche, cu raportul v)”.
**Doar hârtie și socoteală.** Nimic de aici nu rulează pe placă și nimic nou nu merge la placă înaintea antrenării a doua
(granița C-221). Socotelile: **T569** (`crates/nvidia-ga104/tests/calc_c221_citirea_reviziei.rs`, CALCUL pe gazdă, 5 / 5).

**Scrisă înainte de orice cifră PB-1** (nu există nicio rulare PB pe placă) și **înainte de rezultatul P-5** de pe TUF
(`integrare/laborator-tuf/C-221/P-5.md` are la 16:10 doar predicția laboratorului; nicio notă a brațelor).

## 1. §3 — copia punctului: revizia are dreptate, îndreptăm nota noastră

| Ce am scris (567) | Ce e de fapt | Eticheta |
|---|---|---|
| „Punctul de control … înapoi 1.447 MiB, **~0,11 s**, timpul DEDUS” (`C-221_DRUMUL_RAM_PLACA.md` §1, §2 p. 2, §3 r. 2) | rândul `copia VRAM -> RAM` din 51 de puncte: **852–927 ms, media ~870 ms** | MĂSURAT (revizia, nopțile 1 și 2) |

- Cifra noastră de 0,11 s (T569-1: 1.447 MiB / 13,5 GB/s = **112 ms**) e plafonul **legăturii singure**. Rândul măsurat e de
  **7,7 ori** mai mare: viteza lui efectivă e **1,74 GB/s**, adică ~13 % din legătură.
- De ce (citit în codul OS la `cc24ac5`, `gpu_i14.rs` r. 22336–22355; **sigur** pentru ce e între cele două ceasuri, **probabil**
  pentru împărțirea timpului): între `c_k0` și `c_k1` stau trei lucruri, nu doar legătura:
  1. copia pe bucăți, prin zona de trecere, fiecare bucată așteptată înainte de următoarea (nimic suprapus);
  2. mutarea fiecărei bucăți din zona de trecere într-un `Vec<f32>` nou, pe procesor (încă 1.447 MiB citiți și scriși în RAM);
  3. paza K2 (`ckpt_guard::NonFinite::scan`, codul nostru), care citește toate cele 3 × 126,4 M valori.
  Cât ia fiecare nu știm: rândul le dă împreună. Legătura ia cel puțin 112 ms din cele ~870 (DEDUS).
- **Concluzia noastră rămâne în picioare:** rândul copiei e **~1,6 %** din punct (870 din ~54.460 ms; T569-1). Frâna punctului
  e scrierea și recitirea (~98 %), cum spunea deja nota 567 și cum spune revizia la R86-3 (discul + suma SHA-256).
- **PR-2** („cel mult 3 s scoși din ceas pe punct”, scrisă în 567) **nu se schimbă**. Cele ≤ 0,927 s ale copiei intră în cei 3 s
  și lasă ≥ 2,07 s pentru rest (T569-2). Tot încape, cum a socotit și revizia.
- Dacă OS-ul face vreodată rândul 2 (punctul prin RAM): pasul 2 de mai sus (mutarea în `Vec`) se poate sări, citind direct din zona
  de trecere. E treaba OS-ului; noi doar o notăm. Sunt de acord și cu R86-3: întâi cifra discului (P6-741), apoi rândul 2.

**Îndreptarea în nota 567:** am adăugat la sfârșitul `C-221_DRUMUL_RAM_PLACA.md` o secțiune „Îndreptare (569)” care trimite aici;
textul vechi rămâne neschimbat, ca să se vadă ce am scris atunci.

## 2. §6 — regula lui PB-1: de acord, o scriem acum în pereche, cu raportul v

**Socoteala reviziei, refăcută (T569-3):** brațul știut ca stricat („v pe u8.8 fără zar”) iese față de AdamW pe aceeași sămânță
**+0,465 % / +0,629 % / +0,658 %**. Cu vechea noastră regulă „±0,5 % față de f32”, **o sămânță din trei ar fi trecut**. Regula
veche era prea largă. A fost doar o propunere (567: „regula completă se scrie la comandă, înaintea codului”). Nicio cifră PB-1
nu există, deci o putem strânge acum, cinstit.

### PB-1, forma nouă (înlocuiește „±0,5 %” din `C-221_DRUMUL_RAM_PLACA.md` §3 r. 3; PB-2 rămâne neschimbat)
**Montajul (în pereche):** brațul „m pe bf16 + v pe u8.8 cu zar” și martorul pe f32 pornesc **din același punct** (`punct.ck`
al aceleiași nopți), pe **aceleași ferestre**, **4.000 de pași** pe faza pe simboluri, la forma 16 × 768. Placa e deterministă
(martorul se reface la bit), deci diferența e doar a brațului. Fiecare scrie un punct la capăt.

- **PB-1a, pierderea în pereche:** d = (media pierderii pe ultimii 500 de pași, braț − martor) / aceeași medie a martorului.
  **DA dacă |d| ≤ 0,15 %.**
  - De ce 0,15 % (T569-4): e ~media geometrică dintre cel mai rău braț bun din studiu (**0,046 %**) și cel mai bun braț stricat
    (**0,465 %**), cu o marjă de cel puțin **3 ori** în ambele părți; e ~3 podele „aceeași sămânță” (~0,05 %).
  - Pe tabelul studiului, regula trece toate cele 7 rulări bune și pică toate cele 3 rulări stricate (T569-4).
- **PB-1b, raportul v (măsura directă, propunerea reviziei):** din cele două puncte de la capăt, pe procesor, din fișiere
  (fără cod nou pe placă): mediana lui `v_braț / v_f32` pe toate cele 126.383.616 greutăți (cele cu `v_f32 = 0` se sar și se
  numără). **DA dacă mediana e în [0,90; 1,10].** Plimbarea zarului e ±3,3 % (studiul); v înțepenit iese de 1,5–2,6 ori (T569-5).
- **PB-1c, paza:** nicio valoare infinită sau NaN (K2) în niciun punct al brațului. **DA dacă 0.**
- **Judecata:** **TRECE doar cu PB-1a, PB-1b și PB-1c toate DA.** PB-1a DA cu PB-1b NU = „nu e curat”, nu se adoptă (v a plecat,
  chiar dacă pierderea încă nu arată). PB-1b DA cu PB-1a NU = NU.

**Predicția (scrisă acum, înainte de orice cifră):**
- PB-1a: d în **−0,05 % … +0,10 %** (75 %); |d| ≤ 0,15 % (85 %).
- PB-1b: mediana în **0,98 … 1,02** (75 %); în [0,90; 1,10] (90 %).
- PB-1c: 0 (95 %).
- PB-2 ca în 567: `liber dupa arena` +482 ± 4 MiB.

**Ce nu spune proba:** forma aceasta judecă brațul pe 4.000 de pași, nu pe o noapte întreagă. Ce intră în antrenare hotărăsc
Kronos (A / B-ul lui) și Adrian, prin centru. Rândul 3 rămâne **parcat** (SG-8): nimic nu se scrie în cod înaintea comenzii lui.

### La P-5 (pe TUF, acum)
De acord cu revizia: pragul din nota centrului **nu se schimbă** (e scris înainte). Citirea în pereche e deja în predicția
laboratorului („scriu și diferențele pe aceeași sămânță”). Dacă martorul (2) nu iese mai slab pe fiecare sămânță, P-5 nu spune
nimic despre (1), (3) și (4), nici bine, nici rău. Noi citim rezultatul P-5 față de PB-1a (0,15 % pe pereche) doar ca informație:
modelul de pe TUF e altul (4 × 256, octeți), deci pragul nostru nu se aplică acolo.

## Surse
- `echipa-25/e25-revizie-motor/C221D-CITIRE.md` §3, §6 (hub); `idei/2027-01-01-adrian-drumul-ram-placa/STUDIU.md` §6 (tabelul).
- Codul OS la `cc24ac5`, `kernel/src/drivers/gpu_i14.rs` r. 22336–22355 și 22424–22426 (citit, nescris).
- Ale noastre: `docs/C-221_DRUMUL_RAM_PLACA.md` (567), `docs/C-221_STUDIUL_ADRIAN.md` (568); T567, T568, T569.

## Îndreptare (570)
„Brațul și martorul pornesc din același punct (`punct.ck` al aceleiași nopți)” nu se poate azi fără cod OS nou: un rând terminat
nu se reia, se rescrie (`gpu_i14.rs` r. 24874, 24878 la `956127bd`), iar cu ceasul nopții rata la capăt e exact 0. Montajul nou,
cu rată fixă la vârf și martorul pozitiv C: `docs/C-221_PB1_MARTOR_POZITIV.md` §3–§4. Pragurile PB-1a…c nu se schimbă.
