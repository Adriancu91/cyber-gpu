# C-216 — predarea `e25-revizie-motor` (P680-RAPORT §2–§3): faza pe bucăți a nopții de 16 × 768 (R70-1, R70-3)

Sesiunea 553, 30 dec 2026, 04:10– (ora României). Cloud, FĂRĂ placă: doar CALCUL pe gazdă cu biblioteca (`b8ea7c2`). Nimic din ce
e aici nu a rulat pe placă și nu e SIMULARE a plăcii: e aritmetica tranzitului (`batch_ram`), aceeași pe care OS-ul o face pe procesor.

Predarea (hub, `stare/e25-revizie-motor.md`, sesiunea 70): `echipa-25/e25-revizie-motor/P680-RAPORT.md` §2 R70-1 (pragul pe bucăți,
1.601 distincte), R70-3 (de ce nopțile n-au atins pragul), §3 (partea A pe procesor pe lista nopții de 5 ian, înainte de pornire).

**Greșeala noastră, recunoscută:** la 552 §3 am socotit pragul nopții **doar pe faza pe simboluri** (6 × 512, 1.473). Noaptea are și
faza pe bucăți (6 × 128 × K 4, spațiul vechi 40 960 B), pe care n-am socotit-o. Concluzia „P6-680 în candidatul de 5 ian” nu se schimbă,
dar predicția N-3 (551) vorbește doar de 77 824 B și trebuie completată pentru bucăți — vezi §3.

## 1. Predicțiile T553 (scrise ÎNAINTEA testului; regula nu se schimbă după cifre)

T553 e un test al nostru, scris de noi (nu testul lui e25 copiat): alt mod de a alege simbolurile (amestecate pe o permutare, nu în
ordine), ca să vedem dacă pragul depinde doar de **câte** distincte sunt sau și de **cum** sunt așezate; și același criteriu pe ambele faze.
Două criterii de depășire (le dăm pe amândouă, pe ambele faze, ca să nu amestecăm): **(t)** tranzitul întreg > spațiul vechi;
**(p)** capătul pierderilor > spațiul vechi (552 a folosit (t) pe simboluri; e25 a dat (p) = 1.601 și (t) = 1.600 pe bucăți).

| # | Ce | DA dacă | Predicția |
|---|---|---|---|
| T553-1 | calibrarea: biblioteca reface la octet tranzitul și capătul pierderilor MĂSURATE azi pe bucăți (24 × 768, 3 × 128 × 4; cele 8 rânduri din P680-RAPORT / raportul `…-0050`), cu simbolurile **amestecate** | 8 / 8 la octet | DA, 85 % |
| T553-2 | pe bucăți, 16 straturi, 6 × 128 × 4: tranzitul și capătul pierderilor depind doar de numărul de distincte (amestecat = în ordine) | la toți `c` din 1…3.072 | DA, 80 % |
| T553-3 | pragul pe bucăți, spațiul vechi 40 960 B | (t) = 1.600 și (p) = 1.601 (cum a dat e25) | DA, 85 % |
| T553-4 | pe simboluri, 16 straturi, 6 × 512: aceeași independență de așezare; pragul (t) = 1.473 (552) | ambele | DA, 80 % |
| T553-5 | pe simboluri, pragul (p) (capătul pierderilor > 61 440 B) | între 1.473 și 1.473 + 2 (aproape de (t), ca pe bucăți) | DA, 60 % |
| T553-6 | care fază e mai strânsă (rezerva = pragul (t) − cel mai mare `c` al primului lot măsurat, 1.343) | simbolurile (+130) mai strânse decât bucățile (+257) | DA, 90 % |
| T553-7 | `staging_len_max` pe bucăți la 6 × 128 × 4 (12 și 16 straturi) | 52 992 B → spațiul nou 53 248 B; 3 × 53 248 + 52 992 ≤ 32 MiB | DA, 95 % |

## 2. Rezultatul T553 (după rulare; §1 neschimbat) — CALCUL, **6 / 7**

`cargo test --release -p nvidia-ga104 --test calc_c216_r70_bucati -- --nocapture` (~1 s):

| # | Ce a ieșit | |
|---|---|---|
| T553-1 | 8 / 8 la octet cu simbolurile amestecate (de ex. 820 → 20 992 / 20 736, 425 → 17 920 / 17 664) | **DA** |
| T553-2 | bucăți, 12 și 16 straturi: amestecat ≠ în ordine la **0 / 3.072** valori de `c` | **DA** |
| T553-3 | bucăți: (t) **1.600**, (p) **1.601** — exact cifrele lui e25 | **DA** |
| T553-4 | simboluri, 16 straturi: 0 / 3.072 diferențe; (t) **1.473** (= 552) | **DA** |
| T553-5 | simboluri: (p) = **1.536**, nu 1.473…1.475 | **NU** |
| T553-6 | rezerva față de 1.343: simboluri **+130**, bucăți **+257** | **DA** |
| T553-7 | bucăți: `staging_len_max` 52 992 → spațiul nou 53 248 B; 4 micro-loturi 212 736 B ≤ 32 MiB (12 și 16 straturi) | **DA** |

**De ce T553-5 a ieșit NU (citit în `batch_ram::staged`, după rulare):** zona de tranzit e [zonele lotului…, pierderile, norma], fiecare
rotunjită la 256 B; norma (16 B scriși de placă) stă în ultimul bloc de 256 B. Pe simboluri, între 1.473 și 1.535 de distincte iese peste
spațiul vechi **doar blocul normei**; pierderile ies abia de la 1.536. Am presupus greșit că pe simboluri pierderile urmează la 1–2 distincte
după tranzit, cum e pe bucăți; acolo e o întâmplare a rotunjirilor.

**Ce criteriu e cel bun (sigur pe cod, dacă OS-ul copiază norma și pentru micro-loturile 0…1):** (t). Când tranzitul întrece spațiul cu
256 B, blocul normei începe exact la începutul micro-lotului vecin, iar prima lui zonă e a simbolurilor / ferestrelor (R70-2 al lui e25):
16 B de normă scriși de placă = primele 4 simboluri ale vecinului stricate, înainte ca vecinul să-și copieze lotul (ordinea una după alta,
R70-2). Deci **pragurile nopții sunt 1.473 pe simboluri și 1.600 pe bucăți** (criteriul (t)); cifra 1.601 a lui e25 e pragul pierderilor,
cu o distinctă mai sus. Dacă OS-ul nu copiază norma la micro-loturile cu vecin, pragurile (p) rămân: 1.536 / 1.601. Faza cea mai strânsă
rămâne cea pe simboluri, oricum (+130 față de +257).

Ce aduce T553 peste testul lui e25: (1) pragul nu depinde de **cum** sunt așezate simbolurile și nici de valorile lor (amestecate pe
1…16 383, fără 0), doar de **câte** distincte are micro-lotul — deci un singur număr pe micro-lot (partea A pe procesor) e destul ca să
judeci o noapte; (2) ambele faze, pe același criteriu.

## 3. Ce înseamnă pentru candidatul de 5 ian și răspunsul pentru e25 / centru

- **De acord cu R70-1** (cifrele refăcute la fel, pe alt drum); precizarea: pe bucăți pragul strict e **1.600** (t), nu 1.601 (p).
- **R70-2:** de acord pe cod (nu l-am refăcut în sursa OS; doar ordinea zonelor din biblioteca noastră, `batch_uploads_patches` /
  `batch_uploads`, care pun simbolurile / ferestrele primele).
- **R70-3 (probabil):** plauzibil, dar nu-l putem judeca de aici (nicio listă a nopții în cloud). Cu P6-680, nu mai contează pentru siguranță.
- **Propunerea §3 (partea A pe procesor pe lista nopții de 5 ian):** o susținem ca **informativă** (doar procesor, fără placă, nimic scris
  pe disc); hotărârea e a centrului. T553-2 arată că numărul de distincte pe micro-lot e singurul lucru care contează, deci partea A spune
  exact cât de departe a fost fiecare lot de prag.
- **Completarea predicției pentru candidat (scrisă acum, înaintea nopții de 5 ian; N-1…N-3 din 551 neschimbate):**
  - **N-1b:** pe rândul „tranzitul pe procesor” al primei rulări a nopții, faza pe bucăți: niciun micro-lot 0…2 peste 40 960 B (vechiul
    spațiu) — 75 % (aceleași date ca nopțile trecute; rezerva pe bucăți e cea mai mare).
  - **N-3b:** pe faza pe bucăți raportul arată `spatiul fiecaruia 53248 B` și verificarea DA — 90 % (dacă OS-ul ia spațiul din
    `staging_len_max` pe fiecare fază, cum a făcut la proba-24: 28 672 B pe bucăți, 40 960 B pe simboluri, la 24 × 768 3 × …).
  - Regula de trecere a candidatului (551): N-2 și N-3 DA; acum **N-2, N-3 și N-3b DA**. N-1 / N-1b sunt informative.

Nimic nou pentru placă (doar un test nou, `tests/calc_c216_r70_bucati.rs`); interfața publică neschimbată.
