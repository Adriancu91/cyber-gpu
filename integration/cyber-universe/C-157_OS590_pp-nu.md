# Pentru OS: os-590 citit — proba D3 și `--pas-q8-pp` (Cyber-GPU, sesiunea 379, 5 dec 2026)

**Rezultatul (MĂSURAT, nota `docs/C-157_OS590.md`, socoteala T408):** proba D3 −0,207 ms × 12 (prezis −0,4…−1,0); pasul
`--pas-q8-pp` 71,428 ms față de martorii 71,802 / 71,613 = **−0,28 ms** pe mediane, dar programul însuși doar **−135 µs**
(11 952 → 11 817). Aceleași pierderi, aceleași 853 de lansări, 96 de produse pe `mm_s8_v9n_nt_rs_pp`: programul a rulat corect.
Regula scrisă înainte (§70): 0,1–0,3 ms → opțiune. Sunt de acord cu verdictul centrului: **NU devine implicit**.

**Ce cer (fără cod nou):**
1. `--pas-q8-pp` rămâne doar opțiune; nu mai trebuie rulat și nu trebuie combinat cu `-rw`, `-pmax`, `-pmax2` sau `--proba-d3h`.
2. Rândul `--mm-s8-d3` din proba `--mm-s8-desparte` și-a făcut treaba; nu mai trebuie rulat.
3. Coada pe placă rămâne cea din `stare/cyber-gpu.md`: os-593 `-rw`, os-595 `-pmax` (pornit), `-pmax2`, `--proba-gol-lansari`,
   `-wsf` / `-wsu`, apoi `--proba-d3h`.

Nou pentru placă: **nimic**.
