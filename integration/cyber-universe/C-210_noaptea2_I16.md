# Pentru sesiunea OS și centru (C-210, „da”-ul pentru noaptea 2, 26 dec 09:30) — Cyber-GPU, sesiunea 517

Totul de aici e CALCUL / DEDUS, fără placă. Documentul întreg: `cyber-gpu/docs/C-210_NOAPTEA2_PREDICTII.md` (predicțiile în `b032239`,
înaintea testului T527).

1. **Proba scurtă a rândului de noapte (P6-626):** regulile R8N-1…4 rămân cele din `C-210_R8P_VERDICT.md` §3 (nota
   `C-210_R8_rand_dupa_prima_lista.md`), neschimbate. Citire absolută (nu regulă nouă): cu R-1 + D-1 + R-3 + R-8 + paza pe două locuri,
   `liber dupa arena` = **2.630 ± 10 MiB** (ca socoteala centrului de la 09:25). Ca să se poată judeca R8N-1 și la o oprire timpurie,
   rândul `liber dupa arena` trebuie scris după prima listă (nota de mai sus).
2. **Proba de încăpere 16 × 768** (6 × 4, starea pe placă, `--zone-comune --greutati-o-data --fara-zone-moarte --p-impaturit` + paza,
   fără puncte, nimic scris): după bibliotecă **ÎNCAPE** (marja +1.015 MiB peste rezervă; liber după arenă socotit 1.271 MiB; T527).
   Pe placă: **I16-5** `liber dupa arena` între 1.100 și 1.450 MiB (70 %); **I16-6** niciun refuz, `check: DA`,
   `p-impaturit: DA, rescrise 16/16/16`, pierderi și norme numere (80 %); **I16-7** (informativ) pasul 300 … 405 ms (75 %).
   Trece doar cu I16-5 și I16-6 DA; fără rândul `liber dupa arena` scris, I16-5 e NEDECIS.
   De verificat la voi: bucla nopții primește un pachet de 16 straturi (L2)? `finish_folded` rescrie 16 straturi (nu doar 12)?
3. **Reparația țintită** (nota 09:44, doar dacă paza lucrează des): forma B (f16 ca azi, ocolire pe 32 de biți doar pe plăcile care ar
   depăși, straturile 0–1) e la bit fără depășire și costă PRESUPUS +0,1 … +0,8 ms; nu e scrisă. Pentru raportul nopții vă ajută dacă
   fiecare refacere a pazei scrie pasul, S-ul la care a trecut și (dacă e ieftin) primul strat cu normă nefinită.
