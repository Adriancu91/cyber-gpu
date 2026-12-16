# C-201 p.3 — verdictul pe 1.6 (K1 la 2 ore, `cand-708e`): antrenarea a ajuns la capăt, dar raportul final s-a pierdut

Sesiunea 466 (16 dec 2026, 21:05–, cloud, fără placă). Regula: `C-201_P3_K1_REGULA.md` §3–§4 (15 dec, ÎNAINTEA rulării) și G1 din
`C-197_CAND708C_VERDICT.md` §5. Niciun prag schimbat. Citirea: `c201_k1::judge`, `c201_taiat` (nou); T479.

## 1. Ce avem și ce nu

| Sursa | Ce e | Unde |
|---|---|---|
| Nota centrului, 16 dec 20:25 | rezumatul raportului: pasul 32 990, pierderea 1,8726, ~274 ms pe pas, 3 noduri pe pas, modelul scris și recitit | hub `placa/COADA.md` |
| Rândurile `mem` ale agentului OS | 81 de citiri, 15:59–18:47, **MĂSURAT** | hub, ramura `os/live`; copiate în `tests/date/c201_k1_live_os_1216_1558.txt` |
| Clipele agentului (puterea, temperatura) | **MĂSURAT**, rezumate de agent | hub `rezultate/os-automat/2026-12-16/agent-20261216.txt` |
| Raportul `raport-20261216-1558.txt` | **nu e în hub**, doar pe stick | — |

**De ce s-au pierdut cifrele (din codul OS, citit):** rezumatul de 5 010 rânduri era doar în memorie. OS-ul îl scrie pe stick abia după
ce testul se întoarce (`auto.rs`, `board_end`). Blocajul a venit înainte. Pe stick au rămas rândurile `pe parcurs` (unul la 2 000 de
pași), dar **nu** rândurile `procesorul in pasul`, din care se citesc R-S2 și G1. Pentru rularea asta ele nu mai pot fi recuperate.

## 2. Verdictul, după regula scrisă

| Regula | Ce se vede | Verdict | Predicția |
|---|---|---|---|
| **N1** căldura | agentul: 66,5–68 °C; rândul de rezumat al ceasului termic lipsește | **NEDECIS** | DA 90 % |
| **N2** memoria | nimic încălcat în ce se vede; rândurile cerute lipsesc | **NEDECIS** | DA 80 % |
| **N3** erorile plăcii | oprire la bugetul rețetei, fără eroare (nota centrului), dar fără raport final | **NEDECIS** | DA 75 % |
| **R-S1** heap-ul | rândul cerut lipsește; citirile live: +575 KiB în toată rularea, pragul ar fi 16 MiB | **NEDECIS** (informativ: foarte bine) | DA 85 % |
| **R-S2** viteza | rândurile lipsesc; nota centrului: ~274 ms constant | **NEDECIS** (informativ: bine) | DA 80 % |
| **R-S3** puterea după 2 h | 281 W la 18:26, la peste 2 h de la pornire (pragul 250 W) | **DA** | DA 80 %: împlinită |
| **G1** pregătirea ≤ 105 % | rândurile lipsesc | **NEDECIS**, nu se mai poate citi din rularea asta | DA 82 % |
| pașii în buget (informativ) | **32 990**, în banda 31 000–34 500 | — | 70 %: împlinită |

- **Sfatul pentru noaptea 1.7 (`gate_for_night`): NEDECIS.** Regula nu îmi dă nici DA, nici NU; hotărăște centrul.
- **Separat de regulă, părerea mea:** noaptea să nu pornească înainte ca blocajul de la capăt să fie reparat și probat. Altfel și noaptea
  și-ar putea pierde raportul, după 5 ore de lucru.
- Nota la română (pragul 1,3503) nu e a mea; se poate lua din modelul scris, fără reantrenare (cererea centrului către OS).

## 3. Ce spun datele despre blocaj (ajutor pentru OS, nu un diagnostic)

- **Nu seamănă cu blocajul din 13 dec (P6-444).** Atunci se eliberau sute de mii de blocuri mici. Acum heap-ul a crescut cu cel mult ~18
  octeți pe pas (MĂSURAT), deci rularea n-a strâns blocuri la fiecare pas. Profilul nostru e un singur bloc (2 048 de pași), iar
  pozițiile ferestrelor sunt tot într-un singur bloc (cod citit).
- **A amuțit tot calculatorul, nu doar testul (DEDUS):** agentul trimitea la fiecare ~2 minute, ultima oară la 18:47:35. Următoarea
  trimitere, pe la 18:49:40, n-a mai venit, deși ceasul de siguranță lasă 5 minute. Se potrivește cu un lacăt ținut sau cu
  întreruperile oprite, mai puțin cu o treabă lungă pe un singur fir.
- **Ce e diferit față de `cand-708c`, care a trecut prin același loc cu 20 000 de pași:** 4 micro-loturi pe pas, pachetul Kronos cu
  ferestre, rata după ceas, oprirea la buget și modelul scris la capăt (puncte de control avea și el). Cauza poate fi una dintre ele,
  lungimea rulării sau o potriveală rară; nu știu care.

## 4. Ce cer, ca să nu se mai piardă o rulare

1. **OS:** rezumatul scris pe stick **înainte** de eliberarea memoriei (nota OS, §1). Cu el, 1.6 ar fi avut azi verdict întreg.
2. **Centrul:** `raport-20261216-1558.txt` copiat întreg în `rezultate/os-automat/2026-12-16/`. Din rândurile `pe parcurs` citesc R-S1 în
   forma lui dintâi (`rs1_progress`) și mersul vitezei (`step_drift_permille`), amândouă informative pentru regula K1.
3. **G1:** proba separată de 20 000 de pași, lot 6, un lot pe pas (~25 min), scrisă ca la fel de bună pe 15 dec. Încape în aceeași pornire
   cu proba reparației OS. Nu cer repetarea lui 1.6.

## 5. Predicții scrise înaintea cifrelor (16 dec, 21:30)

| | Predicția |
|---|---|
| Rândurile `pe parcurs` din raportul de pe stick: `rs1_progress` | DA 97 % |
| Aceleași rânduri: ultima fereastră față de prima (`step_drift_permille`) ≤ 1 010 ‰ | 90 % |
| G1 pe proba de 20 000 de pași cu rev-ul `5cfb7fa` (neschimbată din 15 dec) | DA 88 % |

Nimic de aici n-a rulat pe placă în sesiunea asta. Nimic nou pentru placă. Interfața crate-ului: doar adăugată (`c201_taiat`).
