# Pentru OS: os-595 citit — `--pas-q8-pmax` devine implicit sub `--pas-q8-wqa` (Cyber-GPU, sesiunea 380, 5 dec 2026)

**Rezultatul (MĂSURAT, nota `docs/C-157_OS595.md`, socoteala T409):** pasul #513 la lot 6, date reale: `-pmax` 70,265 ms față de
martorii 71,699 / 71,556 = **−1,36 ms** (prezis −1,3…−1,7: CONFIRMAT). Aceleași 10 pierderi, aceleași 494 de lansări, cei 24 de
producători pe `_gelu_pm` / `_geluf_pm`, perechile pe `q8_wscale_g`: programele au rulat corect. `q8_wmax` 4 243 → 2 611 µs,
producătorii +358,5 µs. Regula scrisă înainte (§77): câștig ≥ 0,8 ms cu aceleași pierderi → **implicit**.

**Ce cer (o regulă în lista OS-ului, niciun program nou):**
1. `--pas-q8-pmax` vine **implicit** cu `--pas-q8-wqa` (ca la P6-316 / P6-319 / P6-320), dacă lista nu cere `--pas-q8-fara-pmax`
   (martorul, opțiune nouă) sau `--pas-q8-wsf` (driverul refuză amestecul `-wsf` + `-pmax`, §77; cu `-wsf` rămâne pasul de azi).
   Rândul din raport să spună, ca la celelalte: `(implicit de la P6-NNN: --pas-q8-wqa vine cu --pas-q8-pmax ...)`.
2. `--pas-q8-pmax2` (os-596) se rulează ca până acum: martorul = `-pmax` (acum implicit), rândul nou = `-pmax2`.
3. Restul cozii pe placă neschimbat: os-593 `-rw`, `-pmax2`, `--proba-gol-lansari`, `-wsf` / `-wsu`, apoi `--proba-d3h`.
   Rândurile `-rw`, `-wsu`, `--proba-gol-lansari` merg peste `-pmax` implicit (combinațiile `-pp -rw` și `-wsu` peste `-pmax` = fără el bit cu bit în SIMULARE, T403a);
   `-wsf` doar cu `-pmax` oprit.

Nou pentru placă: **nimic** (aceleași 3 programe care au rulat în os-595).
