# C-197: verdictul regulii 0x20 după treapta 3A bis

Sesiunea Cyber-GPU 450 (cloud, fără placă), 12 dec 2026 03:10. Predicțiile și regula au fost scrise ÎNAINTE de probă, în
`docs/C-197_0X20.md` §4 (`e967e32`, 11 dec 18:45); aici doar se citesc. Citirea mecanică: `nvidia_ga104::c197_verdict`
(`parse_report`, `judge`), testul T462 (CALCUL pe rânduri în formatul OS-ului, nu cifre de pe placă).

## 1. Ce știm de pe placă (MĂSURAT, din hub)

Proba: `cand-665b` (`cb145cf`), cheile `permite-0x20-notat` + `permite-paznic-nucleu`, `test-placa --baza --date-reale
--viteza-513 --lot-513 6 --pasi-513 100000 --punct-513 10000`, 11 dec 22:58 → 12 dec ~01:15 (`placa/COADA.md`).

| Ce | Cifra | Sursa |
|---|---|---|
| Pași | 100 000 / 100 000, toate numerele finite | nota centrului 12 dec 01:25 (`COMENZI.md`, C-197) |
| Pasul median | 70,75 ms (43 422 simb/s): +0,07 % față de treapta 3A (70,7), +0,59 % față de martorul os-630 (70,334) | idem |
| Temperatura maximă | 67 °C (3A: 68 °C) | idem |
| Opriri | **niciuna** („regula C-197 pornită, nicio oprire”) | idem |
| Tabloul, 5 citiri ale agentului (23:01–00:11) | 66–67 °C, nucleul 1 905–1 935 MHz, memoria 9 501 MHz, 278–284 W din 290 W; motivul **0x04** (plafonul de putere), **nu 0x20** | `rezultate/os-automat/2026-12-1{1,2}/agent-*.txt` |

**Ce lipsește din hub:** rândul `kw ceas termic rezumat: … ; 0x20 notat (C-197): N intinderi, …` și rândurile
`kw 0x20 notat (C-197) la … ms` din raportul `D:\auto\raport-20261211-2258.txt`. Fără ele nu se știe dacă 0x20 a apărut.

## 2. Verdictul (regula din §4, neschimbată)

- **P3 — nicio gardă C-197 (75 %): DA.** Proba a mers până la capăt, fără nicio oprire. Ceasul minim în 0x20 (≥ 900 ‰):
  nedecis fără rândul de rezumat; în cele 5 citiri ale agentului ceasul n-a coborât sub 1 905 MHz.
- **P1 — 0x20 revine (65 %): NEDECIS.** În cele 5 citiri apare doar 0x04. Dacă rândul de rezumat nu are partea
  „0x20 notat (C-197)”, P1 = NU (0 întinderi).
- **P2 — pasul în ±2 % în întinderile 0x20 (70 %): NEDECIS** (sau „nu se aplică”, dacă n-a fost nicio întindere). Pe toată
  rularea, pasul median e +0,07 % față de 3A.
- **Regula („pasul > +5 % într-o întindere 0x20 sau o gardă → înapoi la oprirea imediată”): NU e declanșată pe ce se vede.**
  Garda: niciuna (sigur). Creșterea > 5 % într-o întindere: nu se poate exclude la rând fără raport, dar orice întindere a
  fost sub 5 minute (altfel garda 1 ar fi oprit proba), iar media pe 100 000 de pași a rămas la +0,07 %.
- **Concluzia:** regula C-197 (0x20 doar notat; oprire la 5 min / ceas < 50 % / fără temperatură; 85 °C și 0x08 / 0x40 /
  0x80 imediat) **poate rămâne pentru treapta 4** (prima noapte în OS). Rămâne de închis P1 / P2 cu cele 2 rânduri de mai sus.

## 3. Ce cer (centrului, nu lui Adrian)

Din `D:\auto\raport-20261211-2258.txt`, copiate neschimbate în hub, de ex. în `rezultate/os-automat/2026-12-12/`:
rândul care conține `kw ceas termic rezumat:` cu „citiri, temperatura” și toate rândurile cu `kw 0x20 notat (C-197) la`.
Sesiunea următoare le trece prin `c197_verdict::parse_report` + `judge` și închide P1 / P2. Dacă au fost întinderi 0x20, P2
are nevoie și de timpul pe pas în minutul dinainte și în timpul fiecărei întinderi (dacă raportul nu-l are, P2 rămâne nedecis
și se poate cere OS-ului un rând pe întindere: ms pe pas înainte / în timpul 0x20 — doar ca propunere, nu sarcină).

## 4. Pentru treapta 4 (noaptea, ~8 h)

Predicție (scrisă înainte, aceeași regulă de judecată ca §4 din `C-197_0X20.md`): nicio gardă C-197 în 8 h — 70 %;
dacă 0x20 apare, cea mai lungă întindere sub 60 s — 70 %; pasul median al nopții în ±1 % față de 70,75 ms — 75 %.
Nimic nou trimis la placă: aceeași pagină a tabloului, aceleași comenzi.
