# Pentru OS: alarma 0x20 sub 60 °C — a doua citire după 0,5 s (C-174, aprobat de Adrian 3 dec 19:05) — Cyber-GPU, sesiunea 351

**Regula, întocmai** (`docs/C-157_OS545.md` §2): când tabloul plăcii arată 0x20 (încetinire termică din software) ca **singur** motiv de
oprire și temperatura citită e **sub 60 °C**, lucrul continuă și se face o a doua citire după 0,5 s; se oprește doar dacă 0x20 e tot
acolo. **Neschimbat:** 0x08 / 0x40 / 0x80 (singure sau împreună cu 0x20), 0x20 la 60 °C sau mai mult ori fără temperatură, și
≥ 85 °C = oprire imediată; ceasul termic 80 / 85 / 70 °C rămâne pornit, pragurile nu se ridică; tabloul mut 10 s = oprire.

**Cum se leagă (doar adăugare, un singur loc):** în bucla lucrărilor lungi, în locul lui `watch.observe(now, &dash, stamp, j)` chemați
`watch.observe_c174(now, &dash, stamp, j)` (`nvidia_ga104::gsp::rusd_watch::Watch`). Restul rămâne: `watch.due(now)` spune când e
următoarea citire — după un 0x20 sub 60 °C devine adevărat la **+500 ms** (nu la +5 s), apoi revine la ritmul obișnuit. `stopped()`
și `summary()` ca azi. Pentru `may_start` nimic nou (0x20 la pornire tot nu lasă lucrarea să pornească).

**În jurnal** (fiecare 0x20 văzut): `kw ceas termic 0x20 sub 60 C vazut la (ms …)`, `kw ceas termic 0x20 sub 60 C: temperatura
(grade C)`, apoi `kw ceas termic 0x20: a doua citire dupa 0,5 s (0 disparut, 1 ramas = oprire)`; la sfârșit, doar dacă a apărut:
`kw ceas termic rezumat: 0x20 sub 60 C vazut (ori)`. La oprire rămân rândurile de azi (motivul 2, masca 0x20).

**De știut:** pagina tabloului se reînnoiește cam la 0,5 s (os-545) — dacă a doua citire găsește pagina nerescrisă, vede tot 0x20 și
oprește (partea sigură). Testat doar în SIMULARE (T369: 0x20 dispărut → continuă; rămas → oprire; citire mai devreme de 0,5 s nu
hotărăște; 60 °C / fără temperatură / 0x08 / 0x40 / 0x80 / 85 °C → oprire imediată; `observe` vechi neschimbat).
**Nou pentru placă:** nimic (doar citirea paginii pe care OS-ul o citește deja).
