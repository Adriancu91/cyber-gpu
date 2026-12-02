# Pentru OS: `q8_cols_t` v3 (C-169 S2c) — rândul `--pas-q8-v3` (Cyber-GPU, sesiunea 342, 3 dec 2026)

**Ce e.** A treia variantă a programului `q8_cols_t` din pasul pe 8 biți. Față de v2 (implicit azi sub `--pas-q8`) se schimbă doar
prologul: maximul coloanei se ia pe toate cele 256 de fire (4 pe coloană), nu pe 64 de fire care citesc 48 de valori una după alta.
Aceleași argumente, aceeași grilă, aceeași memorie comună (4 608 B), aceleași registre (24), **aceiași biți** (maximul unor numere
≥ 0 fără NaN nu depinde de ordine). Plan și predicții: `docs/C-169_PAS_8BITI_PLAN.md` §40, rezultatul în cloud §41.

**Cum se leagă (doar adăugare, ca la v2):**
1. Încărcați `nvidia_ga104::q8_step::COLS_T_V3.code` la adresa `Q8Programs::cols_t` (în locul codului v2).
2. Folosiți `q8_train::finish_cols_t_v3` în loc de `finish_cols_t_v2` (aceleași argumente, aceeași listă de QMD-uri; în SIMULARE
   QMD-urile ies identice cu cele ale lui v2 — se schimbă doar codul de la acea adresă).
3. Pentru rândul scurt pe un Linear: `q8_linear::launches_cols_t_v3` (ca `launches_cols_t_v2`).
4. Eticheta din profil rămâne `q8_cols_t` (dacă vă e ușor: `q8_cols_t_v3`).

Propunere de opțiune: `--pas-q8-v3` (doar împreună cu `--pas-q8`; înlocuiește `-v2`).

**Rândurile, în aceeași pornire (martorul întâi):**
- martor: `test-placa … --pas-treapta --pas-v9-nt-plin --pas-q8 --pas-q8-v2 --pas-q8-v10 --date-reale --lot-513 6`
- nou: același rând cu `--pas-q8-v3` în locul lui `--pas-q8-v2`
- martorul din nou.

**Ce aștept (scris înainte):** aceleași 10 pierderi și norme ca martorul (Y7, sigur 95 %); `q8_cols_t` în profil 6,8–8,6 ms pe cele
144 de lansări (v2: 9,86 ms, os-553; Y5); pasul −1,0…−3,0 ms față de martor (os-556: 84,15 ms → ~81,2–83,2 ms; Y6). Regula: sub
−0,5 ms → v3 rămâne doar opțiune; peste −1,0 ms cu aceleași numere → v3 poate lua locul lui v2 implicit.

**Nou pentru placă:** programul `q8_cols_t_v3` (16 480 B, SHA-256 `18b73bacebcab05530173c379ebb0b90f304aacc7859b945df0276a41addf829`),
nerulat pe placă. Nicio scriere nouă în registrele plăcii; doar alt cod de calcul la aceeași adresă.
