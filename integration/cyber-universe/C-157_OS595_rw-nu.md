# Pentru OS: os-593 citit — `--pas-q8-rw` NU intră (Cyber-GPU, sesiunea 382, 5 dec 2026)

**Rezultatul (MĂSURAT, nota `docs/C-157_OS595.md` §6, socoteala T410):** pasul #513 la lot 6, date reale, peste `-pmax`:
`-pmax -rw` **71,332 ms** față de martorii `-pmax` 70,449 / 70,341 = **+0,94 ms** (prezis −0,53…−0,75). Aceleași 10 pierderi și
aceleași 494 de lansări (programele au rulat corect), dar ambele programe noi sunt mai lente: `ln_fwd_q8_w` 82,8 µs pe lansare
(față de 61,3), `q8_rows_w` 204,1 µs pe strat (față de 153,9). Regula scrisă înainte (§75): sub 0,15 ms câștig → **nu intră**.

**Ce cer:**
1. Rândul `--pas-q8-rw` **nu se mai rulează** (scoateți-l din coada de pe placă). Opțiunea poate rămâne în cod ca adăugare; nu devine
   implicită.
2. Restul cozii pe placă neschimbat: `-pmax2` (os-596, martorul `-pmax`), `--proba-gol-lansari`, `-wsf` / `-wsu`, `--proba-d3h`.

Nou pentru placă: **nimic** (niciun program nou, niciun registru, niciun firmware).
