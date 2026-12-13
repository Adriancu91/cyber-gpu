# C-198 pasul 3.8: verdictul fiecărei nopți în OS (căldură, memorie, erorile plăcii) și reîncercarea E10

Sesiunea Cyber-GPU 456 (cloud, fără placă), 13 dec 2026, 18:15–19:00. Scris **ÎNAINTEA** nopții repetate 13→14 (`cand-673b`,
`0253da9`, nota centrului 16:50). Regula de mai jos nu se schimbă după ce se văd cifrele; o regulă nouă se scrie doar
pentru nopțile de după, cu data ei. Citirea în cod: `nvidia_ga104::c198_noapte` (`parse_night`, `judge`, `tally`), T467
(`crates/nvidia-ga104/tests/calc_c198_noapte.rs`, CALCUL: rândurile din 11 dec 18:03 MĂSURATE pe placă, restul SINTETICE în
formatul OS-ului). Nimic nou pentru placă.

## 1. Ce înseamnă „gata” la 3.8 (`PLAN-OS.md`)

„7 nopți cu verdict”. O noapte **are verdict** când N1, N2 și N3 au fiecare răspunsul DA sau NU (nu NEDECIS). O noapte e
**bună** când toate trei sunt DA. N4 (E10) se citește separat: nu oprește verdictul nopții. `tally` numără ambele.

Sursa: raportul listei de pe stick (`D:\auto\raport-….txt`), copiat **neschimbat și întreg** de centru în
`rezultate/os-automat/<data>/`. O notă a centrului sau proza agentului de veghe nu decid un răspuns (pot doar susține).

## 2. Regula N1–N4 (rândurile OS citite)

| | Ce întreabă | Rândul OS | DA | NU | NEDECIS |
|---|---|---|---|---|---|
| **N1** căldura | a ținut placa paza 80 / 85 / 70 °C fără oprire | `kw ceas termic rezumat: … temperatura a..b grade C …` | fără `; oprirea ceasului:` și b ≤ 79 °C (80–84 °C = DA cu **atenție**) | `; oprirea ceasului:` sau b ≥ 85 °C | rândul lipsește |
| **N2** memoria | arena, numerele și memoria procesorului au ținut | `arena aleasa A MiB (lot L x 512) …; VRAM liber F MiB`; `greutatile la sfarsit: … K care nu sunt numere`; `rularea lunga (…): n / M pasi, toate pierderile si normele numere: DA`; punctele de control (`ATENTIE: N valori care nu sunt numere`); `pe parcurs … heap U / … MiB` | L = lotul cerut (6), F − A ≥ 256 MiB, K = 0, `numere: DA`, nicio `ATENTIE`, heap-ul crescut ≤ 64 MiB de la primul la ultimul rând `pe parcurs` | oricare din ele încălcat (sau `NU INCAPE` pe un rând #513) | lipsește un rând și nimic nu e încălcat |
| **N3** erorile plăcii | au mers toți pașii, fără eroare a plăcii | `rularea lunga …: n / M`; `REZULTAT TEST PLACA: … rezultat lant: …; antrenare #513 …: TRECE` | n = M, partea #513 `TRECE`, lanțul `toti pasii au trecut` (sau oprit la `tur-dupa`, capătul obișnuit) | raport final, dar n < M, `NU TRECE` sau lanțul oprit în alt loc | `== INTRERUPT` sau fără rândul `REZULTAT` |
| **N4** E10 | reîncercarea P6-413 | `E10 recunoscut`; `(E10 la prima incercare, reincercat o data: …)` | reîncercat o dată și a doua rulare `toti pasii au trecut` | reîncercat și picat, sau recunoscut fără reîncercare | — (NU SE APLICĂ: niciun E10) |

Informativ (nu decide nimic): mediana pașilor medii din rândurile `pe parcurs` (`median_window_step_us`), față de 70,75 ms.

De ce așa: prima noapte (12→13) n-a lăsat rezumatul termic nici raportul final → după această regulă ar fi fost **fără
verdict** (T467c). Asta e intenționat: o noapte se judecă doar pe rândurile OS-ului, nu pe clipele agentului.
Memoria procesorului (heap-ul) e în N2 pentru că tăcerea primei nopți a venit din heap (P6-444).

## 3. Predicțiile pentru noaptea 13→14 (`cand-673b`, lot 6, 400 000 de pași)

- **N1 = DA**, cea mai mare temperatură 62–70 °C: **90 %** (noaptea 12→13: 62–66 °C în 46 de clipe; singurul motiv 0x4).
- **N2 = DA**: **75 %** (arena lot 6 a încăput mereu; reparația heap-ului e dovedită doar în QEMU).
- **N3 = DA**: **70 %** (reparația capătului rulării, P6-444, e dovedită doar în QEMU; prima noapte a tăcut exact acolo).
- **Noaptea are verdict**: **70 %**; **noaptea e bună**: **60 %**.
- **N4: NU SE APLICĂ** (niciun E10): **85 %** — lista are un singur rând pe placă, iar E10 a apărut doar la rândul ≥ 2 după un rând
  reușit (P6-413). Dacă apare totuși: reîncercarea trece **60 %**.
- Informativ: mediana pașilor pe ferestre 70,0–71,5 ms: **75 %**.

## 4. Ce urmează (după fiecare noapte)

1. Centrul copiază raportul întreg în hub; sesiunea Cyber-GPU de dimineață îl citește cu `c198_noapte::judge(…, 6)` și scrie
   verdictul în starea ei (un rând pe noapte: N1 / N2 / N3 / N4, „cu verdict x din 7”, „bune y”).
2. Un NU la N1 sau N3 → notă către OS și centru cu rândul care l-a dat; nu se schimbă nimic din drumul implicit fără regulă nouă.
3. **E10:** prima reîncercare reușită (N4 = DA) e dovada pe care o așteaptă centrul ca să ridice limita SG-2 (martor + 4).
4. „Apoi vitezele” (restul lui 3.8) vine după poarta 3.10, cum scrie planul; până atunci nicio probă de viteză nouă de la mine.
