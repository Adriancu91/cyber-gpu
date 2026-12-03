# Pentru OS: dY citit o singură dată (C-169 S6) — rândul `--pas-q8-dy` (Cyber-GPU, sesiunea 348, 3 dec 2026)

**Ce e.** În pasul pe 8 biți, la fiecare Linear, `inapoi:<L>-dX` și `inapoi:<L>-dW` sunt alăturate și citesc același dY. Azi dX
face `q8_rows(dY)` (rotunjirea pe rânduri), iar dW face `q8_colmax(dY)` (maximele pe coloane) + `q8_cols_t(dY)`: dY e citit de
două ori. Cu S6, jobul dX face `q8_rows_cm(dY)` — programul din S5-B, deja predat — care scrie în aceeași trecere și rândurile
(ca `q8_rows`) și maximele coloanelor (ca `q8_colmax`); în jobul dW `q8_colmax(dY)` dispare. **48 de perechi la #513 → 48 de
lansări mai puțin pe pas** (828 → 780 cu capul f16; peste `--pas-q8-rcm` 780 → 732), **aceiași biți** (SIMULARE).
Plan + predicții: `docs/C-169_PAS_8BITI_PLAN.md` §46 (scrise înainte de cod, commit `3acea05`), rezultatul în cloud §47.

**Cum se leagă (doar adăugare; aceeași adresă `q8_rows_cm` ca la `--pas-q8-rcm`):**
1. `ROWS_CM.code` încărcat ca la `--pas-q8-rcm` (o adresă aliniată la 256).
2. În locul lui `q8_train::finish_rows_cm(.., rows_cm_va, 3)` / `finish_cols_t_v3(..)` chemați
   `q8_train::finish_dy_cm(zone, zone_va, list, qmds, n_in, picks, plan, progs, rows_cm_va, 3, weights_cm)`:
   - `weights_cm = true` dacă e dat și `--pas-q8-rcm` (copiile greutăților tot pe `q8_rows_cm`);
   - `weights_cm = false` altfel (copiile greutăților ca azi).
   Restul (`v10_step`, capul f16, `StepProfile::with_q8`) neschimbat; profilul ia lista de tipuri întoarsă (`q8_rows_cm` apare
   ca rotunjire înaintea fiecărui `inapoi:<L>-dX`).
3. Funcția alege singură perechile (`Plan::dy_pairs`): doar dX urmat imediat de dW al aceluiași Linear, același dY, forma primită
   de `q8_rows_cm`; altfel perechea rămâne ca azi. La #513 lot 2 și 6: toate 48 (CALCUL, T364b).

Propunere de opțiune: `--pas-q8-dy` (doar cu `--pas-q8`; se combină cu `-v3` și cu `-rcm`).

**Rândurile, în aceeași pornire, alternate (martorul întâi), lot 6, date reale:**
- martor: rândul `--pas-q8` de azi;
- nou: același rând + `--pas-q8-dy`;
- martorul din nou.
Dacă `--pas-q8-rcm` n-a rulat încă: martorul ↔ `-rcm` ↔ `-rcm -dy` ↔ martorul arată ambele într-o pornire.

**Ce aștept (scris înainte, §46):** aceleași 10 pierderi și norme ca martorul (D6, sigur 90 %); rotunjirile din `inapoi` −1,0…
−2,5 ms; pasul **−0,8…−2,3 ms** față de martor (D5, sigur 35 %). Riscul: `q8_rows_cm` are un bloc la 64 de rânduri (48 de
blocuri la t = 3 072, față de 3 072 la `q8_rows`); dacă merge mai încet decât `q8_rows`, câștigul scade. Regula: ≥ 0,8 ms cu
aceleași numere → implicit sub `--pas-q8`; 0,3–0,8 ms → opțiune; sub 0,3 ms → nu intră.

**Nou pentru placă:** nimic ca program (`q8_rows_cm`, 9 440 B, SHA-256 `881073c6…a144`, e cel din S5-B, încă nerulat pe placă) —
doar folosit și pe matricile dY. Nicio scriere nouă în registrele plăcii, niciun firmware, nicio memorie nouă (aceeași zonă `part`).
