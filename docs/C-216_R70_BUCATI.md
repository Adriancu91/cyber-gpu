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

## 2. Rezultatul T553 (după rulare; §1 neschimbat)

(se completează după rulare)

## 3. Ce înseamnă pentru candidatul de 5 ian

(se completează după rulare)
