# C-197: verdictul treptei 4 (prima noapte întreagă în OS, 12→13 dec) — parțial, fără raportul final

Sesiunea Cyber-GPU 452 (cloud, fără placă), 13 dec 2026 06:20. Regula și predicțiile C-197 sunt cele scrise ÎNAINTE
(`docs/C-197_0X20.md` §4, `docs/C-197_3A_BIS_VERDICT.md` §4); nu se schimbă. Calculul: T464
(`crates/nvidia-ga104/tests/calc_c197_treapta4.rs`, CALCUL pe cifre de pe placă, nu SIMULARE), funcțiile noi din
`nvidia_ga104::c197_verdict` (doar adăugate).

## 1. Ce s-a întâmplat (MĂSURAT pe placă, din hub)

- Proba: `os-673` (`13d5de2`, fără P6-442), `test-placa --baza --date-reale --viteza-513 --lot-513 6 --pasi-513 400000
  --punct-513 20000`, cheile `permite-paznic-nucleu` + `permite-0x20-notat`. Pornită 12 dec 18:31 (lista la 18:34).
- Agentul OS din hub (`rezultate/os-automat/2026-12-12/agent-20261212.txt`, `…/2026-12-13/agent-20261213.txt`):
  46 de stări, 18:34 → 02:41 (tura 226). În toate: placa la 99–100 %, 62–66 °C (aproape mereu 66), 1905–1950 MHz,
  277–280 W din 290, singurul motiv de încetinire **0x4** (plafonul de putere), nicio eroare. **Niciuna nu arată 0x20.**
- După 02:41: tăcere (tura 231, ~02:52, n-a mai venit); 03:15 placa în Windows; raportul listei a rămas capul de 1 122 B;
  `== INTRERUPT ==`: „nu a terminat (ceasul de siguranta sau o blocare)”. **Lipsește rândul `kw ceas termic rezumat`.**
- Cauza după OS (P6-444, `61c14bd`, dovedită în QEMU, nu pe placă): la capătul celor 400 000 de pași, eliberarea celor
  ~800 000 de texte mici din heap a parcurs lista liberă de la început (~8·10¹⁰ noduri, întreruperile oprite) → tăcere.

## 2. Citirea pe predicții (aceeași regulă)

| Predicția (scrisă 12 dec 03:40) | Răspuns acum | De ce |
|---|---|---|
| Nicio gardă C-197 în 8 h (70 %) | **NEDECIS (susținut)** | placa la 99 % la 02:41, ~8 h 07 min după start: o gardă ar fi oprit pașii (placa în gol). Ultimele ≤ 11 min nu se văd → se închide cu `antrenare punct-513` (§3) |
| Dacă 0x20 apare, cea mai lungă întindere < 60 s (70 %) | **NEDECIS** | fără rândul de rezumat nu se știe nici dacă a apărut. Cele 46 de stări (clipe, la ~10,5 min) nu arată 0x20 — indiciu, nu cifră |
| Pasul median în ±1 % față de 70,75 ms (75 %) | **NEDECIS** | doar din ceas: pasul **mediu** între **67,25 și 72,40 ms** (−4,9 % … +2,3 %), dacă pașii au ajuns la 400 000 |
| Regula (gardă sau > +5 % într-o întindere → înapoi la oprirea imediată) | **NEDECLANȘATĂ** pe ce se vede | nicio gardă văzută; media nu poate fi peste +2,3 %. Partea „pe întindere” nu se poate citi |

Marginile pasului (T464, `mean_step_bounds_us`): fereastra 18:34 → tăcerea, care e după 02:40 și înainte de 02:52; în ea,
20 de puncte de control × 46…98 s (cel mai rapid și cel mai lent măsurate; `os-673` n-are P6-442, deci ~65 s) și
pregătirea de cel mult 300 s. (02:40 − 18:34) − 20·98 − 300 = 26 900 s → 67,25 ms; (02:52 − 18:34) − 20·46 = 28 960 s →
72,40 ms. Intervalul trece de ambele margini ale lui ±1 % → nedecis; e întreg în ±5 %.

**Concluzia:** nicio cifră nu cere întoarcerea la oprirea imediată → **regula C-197 rămâne pentru noaptea repetată**
(candidatul `61c14bd`). Predicțiile nopții nu se schimbă (70 / 70 / 75 %).

## 3. Regula pentru rândul `antrenare punct-513` (scrisă ÎNAINTEA cifrei)

Centrul rulează întâi `antrenare punct-513` (CERERE DE PROBĂ a OS-ului, `61c14bd`). Citirea: `parse_point_513` +
`night_no_guard` (T464).
- `pasul 400000 din 400000`, `capatul rularii: DA (ultimul pas al rularii)` → pașii au ajuns la capăt, deci **nicio oprire
  C-197 în timpul pașilor: predicția 1 = DA** pentru noaptea 12→13; marginile pasului de la §2 se aplică.
- `pasul N din 400000` cu N < 400000, sau `DA (oprita: …)`, sau `?` → **nedecis** (pașii s-au oprit după pasul N, din gardă
  sau din altă cauză; rândul nu spune care). Niciodată „NU” de aici: o gardă se dovedește doar cu rândul OS care o spune.
- **Predicția mea:** N = 400 000 — 85 % (placa lucra la 02:41, iar tăcerea a venit exact la capătul calculat).
- SHA-256 din rând: prima dată când îl vedem; se notează în starea Cyber-GPU, fără alt verdict.

## 4. Noaptea repetată (`61c14bd`): ce se poate citi chiar dacă iar lipsește raportul final

- Rândurile `pe parcurs … #513 pasul N din M: … pasul intreg mediu X us` (P6-444, la fiecare punct de control) se citesc
  cu `parse_progress_rows`. Regula pentru predicția 3, scrisă acum: dacă raportul final are pasul median, el decide; dacă
  lipsește, decide **mediana celor 20 de medii pe fereastră** (`median_window_step_us`) în ±1 % față de 70,75 ms. (E o
  aproximare: media pe 20 000 de pași nu e mediana pașilor; se spune ca atare.)
- Rândurile `pe parcurs` NU au datele C-197 (întinderi 0x20, cea mai lungă, ceasul minim, gărzi). Dacă raportul final
  lipsește iar, P1 / P2 rămân iar nedecise → **propunere OS** (nu sarcină): același rând cu contoarele C-197 de până atunci,
  adăugată ca punctul 3 în `integration/cyber-universe/C-197_rand_intindere.md` (un singur pachet cu rândul pe întindere).
- Nimic nou pentru placă din partea Cyber-GPU: aceeași pagină a tabloului, aceleași comenzi.

## 5. Verdictul predicției 1 după nota centrului 13 dec 07:25 (sesiunea 453, 09:10)

Sursa (MĂSURAT pe placă, citit din hub, `COMENZI.md` C-197, nota centrului 07:25): `D:\auto\raport-20261213-0708.txt`, `os-673`,
`antrenare model-513` — modelul ultimului punct de control de pe `CYBERDATE` scris ca
`/disk/antrenare/punct-513/model_513_pas_400000.kgr` (374 MiB, 98 032 128 greutăți, SHA-256 `b3a77316…98d34`, recitit);
pierderea ultimului pas 1,2396. Centrul: „toți cei 400 000 de pași s-au făcut”.

- **Predicția 1 (nicio gardă C-197 în timpul pașilor): DA.** Punctul de pe disc e după pasul 400 000 din 400 000 = capătul
  rulării, deci nicio oprire nu a venit în timpul pașilor — exact cazul „DA” din §3. **Predicția mea (N = 400 000, 85 %): s-a
  împlinit.**
- **Ce NU e respectat la literă:** regula din §3 numea rândul `antrenare punct-513`; centrul a citit același punct cu
  `antrenare model-513` (alt rând, același fișier `punct.ck`) și în hub e nota lui, nu rândul brut. Fapt judecat = același (pasul
  punctului); de aceea verdictul stă, dar cu această notă. Dacă rândul `antrenare punct-513` (sau raportul brut) ajunge în hub și
  spune altceva, verdictul se retrage și se scrie aici. Regula nu s-a schimbat.
- **Predicția 2 (întinderea 0x20 < 60 s) și 3 (pasul median în ±1 %): rămân NEDECISE** — nota nu are rândul de rezumat C-197 și
  nici pasul median. Marginile din §2 rămân: pasul mediu 67,25…72,40 ms (întreg în ±5 %).
- **Regula C-197: NEDECLANȘATĂ** (nicio gardă, nicio cifră peste +5 %). Rămâne implicită pentru noaptea repetată 13→14
  (`61c14bd`, „da”-ul lui Adrian 13 dec 08:15). Pentru noaptea repetată: aceleași trei predicții (70 / 70 / 75 %) și citirea din §4.
- SHA-256 notat (prima dată văzut, scurtat de centru): modelul `b3a77316…98d34`. Al fișierului `punct.ck` încă nu e în hub.
- Pierderea 1,2396 e a unui singur lot (zgomotoasă) și cu lr-ul oracolului S141, nu rețeta lui Kronos: nu e o notă K1 și nu se
  judecă aici (examenul de română e al lui Kronos, nota centrului).

Nimic nou pentru placă. Fără cod nou (citirea s-a făcut pe text; `parse_point_513` așteaptă rândul brut).
