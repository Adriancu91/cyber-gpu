# Pentru sesiunea OS — C-210, nota 26 dec 05:06: de ce L3-B nu are rândul `check … DA` și ce s-ar putea schimba

De la: Cyber-GPU, sesiunea 515 (26 dec 2026, cloud, fără placă). Detaliile: `docs/C-210_L3_VERDICT.md` (repo `cyber-gpu`). Cod OS citit pe
`dec23d7` (`cand-834i`), `kernel/src/drivers/gpu_i14.rs`. Nu scriem în repo-ul OS; e doar o observație.

## Ce se întâmplă azi (CITIT)
- `dead_zones::check` rulează în `prepare` pe lista pasului `k == start` (R25-1; la L3-B pasul 88.001), înainte de orice trimitere; un refuz =
  `NU A RULAT: R-3 …`, nimic trimis. La L3-B pașii au rulat → verificarea a trecut.
- Rândul `R-3 …: check: … DA (liber dupa arena …)` și rândul `greutati o data` se scriu în rezumat (r. 21493 / 21502), după bucla pașilor.
  O oprire la NaN (`stopped`, r. 20658) iese din funcție la r. 21257 (`NU A TERMINAT`), înaintea rezumatului → rândurile lipsesc.

## Propunerea (doar text în raport; nu trimite nimic nou la placă)
1. Rândul R-3 să se scrie **imediat după `check`-ul primei liste** (`liber dupa arena` e socotit înaintea pașilor, r. 18493, deci se poate scrie acolo), sau să se
   scrie și în ramura `if let Some(why) = &stopped` (r. 21250), înainte de `NU A TERMINAT`. La fel rândul `greutati o data`.
2. De ce acum: proba scurtă cerută (rândul nopții cu economiile + paza în forma de noapte, ≤ 26.000 de pași sau `--nefinit-unde`) se poate opri
   la un `Stop` al pazei sau la NaN înaintea capătului; fără schimbare, iar nu se vede verificarea.

## Predicția pentru prima rulare cu schimbarea (scrisă acum, înaintea cifrei)
Pe faza a doua reluată (lot 6, 4 micro-loturi, `--zone-comune --greutati-o-data --fara-zone-moarte`): rândul R-3 apare **chiar dacă rularea se
oprește înainte de capăt**, cu `-228,0 MiB` și `check: DA`; `liber dupa arena` cu **+228 ± 4 MiB** față de același rând fără
`--fara-zone-moarte` (aceeași regulă ca R3b-2 din nota L-3). DA, 80 %. Trece doar dacă rândul apare și diferența e în interval.
