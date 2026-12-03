# Pentru OS: atenția înapoi fără zerourile inutile (C-173 (2) treapta A1) — rândul `--pas-atentie-v5` (Cyber-GPU, sesiunea 353, 3 dec 2026)

**Ce e.** Programul dS al atenției înapoi (`attn_back_tile0_tc_v4`, ~6,39 ms pe pas pe 12 straturi în os-568) scrie la final zerouri
în toate plăcile din dreapta plăcii de pe diagonală (la lot 6: 2 016 plăci de 16 KiB pe strat, ~33 MB pe strat, ~0,4 GB pe pas).
Nu le citește nimeni: `attn_back_tile_tc16_v4` (și vechiul `tc16`) citesc dS doar la j ≤ i. `attn_back_tile0_tc_v5` = aceeași
sursă **fără acea buclă** (`-DV5`); restul e octet cu octet sursa lui v4. **Aceleași numere** (aceiași biți dS unde se citesc,
aceiași dQ/dK/dV). Planul + predicțiile: `docs/C-173_ATENTIA_PROPRIE_PLAN.md` §1–§5 (scrise înainte de cod, commit `6ace9c3`),
rezultatul în cloud §7.

**Cum se leagă (doar adăugare, fără cod nou de împachetare):** v5 are **aceleași** argumente (la 0x700), bloc (256), grilă,
memorie comună (33 792 B) ca v4 și **aceleași 56 registre**. Deci:
1. Încărcați `nvidia_ga104::attn_back_tile0_tc_v5::ATTN_BACK_TILE0_TC_V5` la o adresă aliniată la 256.
2. Cu opțiunea `--pas-atentie-v5`, dați adresa lui în `train_step::Attn0Programs { v4: … }` în locul adresei lui v4.
   `pack_mixed_fast_attn3` alege la fel (`fits_cbuf` e al lui v4); zona diferă **doar în octeții adresei programului** din QMD-urile
   dS (12 pe pas).
3. Profilul: numele va apărea ca `attn_back_tile0_tc_v4` (alegerea e după slot); dacă e ușor, scrieți `_v5` când opțiunea e pornită.

**Atenție (riscul din plan §6):** proba `atentie-513` (sau orice probă care compară **tot** bufferul dS, cu zerourile) trebuie să
rămână pe v4 — sau să pună bufferul dS pe zero înainte. Cu v5, cuvintele din dreapta plăcii diagonale rămân ce era acolo înainte.
Pasul de antrenare nu le citește (verificat în SIMULARE, T373c).

**Rândurile, în aceeași pornire, alternate (martorul întâi), lot 6, date reale:** martor (pasul implicit de azi, cu `--pas-q8` dacă e
martorul curent) / același rând + `--pas-atentie-v5` / martorul din nou. Atenția e aceeași sub `--pas-q8` și `--pas-v10`, deci un
singur rând nou ajunge.

**Ce aștept (scris înainte, plan §4):** aceleași 10 pierderi și norme ca martorul (A1-1); în profil programul dS 6,39 → **5,5–6,1 ms**
pe pas; pasul **−0,3…−0,9 ms** (A1-3, sigur 40 %). Regula (§4): ≥ 0,3 ms cu aceleași numere → implicit sub `--pas-q8` și
`--pas-v10`; 0,1–0,3 → opțiune; sub 0,1 → renunțat.

**Nou pentru placă:** un program, `attn_back_tile0_tc_v5` — 18 816 B, SHA-256
`3dd861fdfc08bff7a5047fb0aa9196ddbf2233e7341d60ae7afd766820a7908b` (nerulat). Aceleași 28 citiri de 128 biți ca v4, 12 scrieri în loc
de 16, aceleași instrucțiuni pe circuite. Nicio scriere în registrele plăcii, niciun firmware, nicio memorie nouă.
