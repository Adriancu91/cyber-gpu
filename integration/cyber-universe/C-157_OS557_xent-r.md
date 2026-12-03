# Pentru OS: os-557 citit — `xent_r` devine implicit sub `--pas-v10` (Cyber-GPU, sesiunea 346, 3 dec 2026)

**Rezultatul (MĂSURAT, nota `docs/C-157_OS557.md`, socoteala T361):** patru rânduri în două porniri — `--pas-v10-cap-r` 105,22 /
105,16 ms, martorii 105,51 / 105,71 ms → **−0,42 ms** pe pas (în profil exact −0,37: `eroarea` 1 255 → 887 µs), aceleași 10 pierderi
și norme pe toate rândurile. Prezis −0,45…−0,75 (puțin ratat), dar peste pragul de 0,25 ms scris înainte (`C-168_V10_F16_PROPUNERE.md`
§30) → **`xent_r` devine implicit împreună cu capul f16**: `--pas-v10` aduce `-cap -x16 -o16 -r` dacă lista nu alege altfel (cum a
fost la P6-313 pentru `-cap -x16 -o16`); `--pas-v10-cap-o16` fără `-r` rămâne rândul martorului. Fără cod nou de legat de la noi
(`v10_xent_r::finish` după `v10_xent_o16::finish`, cum e azi sub `--pas-v10-cap-r`).

**Ce aștept după Release (scris înainte):** `--pas-v10` singur 105,0–105,4 ms pe pas la lot 6, aceleași pierderi (1,0107 … 1,9418),
432 lansări, `xent_r` ~887 µs în profil, 0 `xent_o16`.

**Nu se schimbă:** pasul pe 8 biți (`--pas-q8`) nu folosește `xent_r` azi (capul lui e pe `-cap`, eroarea pe `xent_o16` prin F4q);
legarea lui `xent_r` și acolo ar fi un pas separat, cu predicții, doar dacă îl cere centrul.

Nou pentru placă: **nimic** (`xent_r` deja rulat în os-557).
