# Pentru OS: rotunjirile lui dY și X din fiecare pereche dX / dW pe programele lui 1b (C-173 1a, pasul 1) — rândul `--pas-q8-wqa` (Cyber-GPU, sesiunea 355, 4 dec 2026)

**Ce e.** În pasul pe 8 biți, fiecare Linear are la întoarcere o pereche: produsul dX, urmat imediat de dW, cu același dY. Azi perechea
are **7 lansări**: `q8_rows(dY)`, dX, `q8_colmax(dY)`, `q8_cols_t(dY)`, `q8_colmax(X)`, `q8_cols_t(X)`, dW. Acum dY și X intră într-un
tabel de 2 intrări citit de cele trei programe ale lui 1b (`q8_wmax`, `q8_wscale`, `q8_wq` — aceiași octeți, deja în OS prin
`--pas-q8-wq`): **5 lansări** — `q8_wmax`, `q8_wscale`, `q8_wq`, dX, dW. La #513: 48 de perechi → **96 de lansări mai puțin**
(687 → 591 cu capul), dY citit de 2 ori în loc de 3 (5,41 → 4,66 GB pe pas). **Aceiași biți** (SIMULARE, T376a: modelul mic 5 pași,
pierderi, gradient, greutăți și copiile int8 bit cu bit). Plan + predicții: `docs/C-169_PAS_8BITI_PLAN.md` §56 (scrise înainte de cod,
commit `948fbb5`), rezultatul §57.

**Cum se leagă (doar adăugare, peste `--pas-q8-wq`):**
1. Ca la `-wq`: `let a = p.wq_area(base_wq, weights, grads)?;` (tabelul lui 1b scris o dată, programele la `wprogs`).
2. `let d = p.dyx_area(base_dyx, weights, grads, &a)?;` — `base_dyx` aliniat la 256, în VRAM, de exemplu imediat după zona lui 1b
   (`a.table + a.bytes` rotunjit la 256). Funcția refuză suprapunerea cu zona pe 8 biți, greutățile, gradientul, zona lui 1b sau un
   buffer al pasului. Zona are `d.bytes` octeți: **~20,0 MB la lot 6** (6,7 MB la lot 2; 142 KB la modelul mic).
3. **O singură dată, înainte de primul pas:** scrieți `d.table_bytes` (6 144 B la #513: 48 × 128 B) la `d.base`. Nu se schimbă între pași.
4. În loc de `finish_wq(...)`: `q8_train::finish_wq_dyx(zone, zone_va, list, qmds, n_in, picks, &p, progs, &a, wprogs, &d, 3)`.
   Capul, `-pf` și restul se leagă ca la `-wq`. `-wqa` cere `-wq` (fără el: refuz în `verifica-rand`); nu se combină cu `-rcm` / `-dy`.
5. SIMULARE în OS: aceleași trei programe ca la `-wq` (nimic nou de înregistrat).
6. Profilul: `with_q8(&kinds)` primește `Q8Kind::Round { prog: "q8_wmax" | "q8_wscale" | "q8_wq" }` — rotunjiri cu eticheta produsului
   dX. Rând nou de jurnal: `kt antrenare-513 perechi dX / dW pe q8_wq = 48`.

**Rândurile, în aceeași pornire, alternate, lot 6, date reale:** martorul `… --pas-q8 --pas-q8-wq …` / același + `--pas-q8-wqa` /
martorul din nou. Dacă `--pas-q8-wq` încă n-a rulat pe placă, rulați întâi rândul lui (un singur lucru nou pe rând).

**Ce aștept (scris înainte, §56):** aceleași 10 pierderi și norme ca martorul `-wq` (L3, sigur 90 %); pasul **−1,0…−3,5 ms** (L4, sigur
40 %; mijlocul socotit ~−1,9 ms); `q8_wscale` ≤ 15 µs pe lansare (L5, 60 %); în profil `q8_colmax` și `q8_cols_t_v3` dispar, `q8_rows`
24 de lansări, `q8_wmax` / `q8_wscale` / `q8_wq` câte 49. Regula: câștig ≥ 0,8 ms cu aceleași numere → implicit sub `--pas-q8-wq`;
0,3–0,8 → opțiune; sub 0,3 → nu intră.

**Nou pentru placă:** niciun program nou (cele trei ale lui 1b, aceiași octeți, pe alte matrici); 48 de tabele de 128 B și ~20 MB de
VRAM. Nicio scriere în registrele plăcii, niciun firmware.
