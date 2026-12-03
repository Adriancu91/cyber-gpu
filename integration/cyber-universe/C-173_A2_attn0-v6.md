# Pentru OS: atenția înapoi fără dP în memorie (C-173 (2) treapta A2) — rândul `--pas-atentie-v6` (Cyber-GPU, sesiunea 354, 4 dec 2026)

**Ce e.** Programul dS al atenției înapoi scrie azi placa dP în memoria plăcii (trecerea 1) și o citește înapoi (trecerea 2): la lot 6
~85 MB pe strat, ~1,02 GB pe pas. `attn_back_tile0_tc_v6` = v5 (fără zerourile inutile, treapta A1) **fără dP în memorie**: trecerea 2
calculează placa dP din nou, cu exact codul trecerii 1, și scrie dS o singură dată. Costul: un produs în plus pe placă. **Aceleași
numere** (în SIMULARE: același dS ca v5 bit cu bit pe tot bufferul, aceiași dQ/dK/dV). Planul + predicțiile:
`docs/C-173_ATENTIA_PROPRIE_PLAN.md` §3–§4 (scrise înainte de cod, `6ace9c3`), rezultatul în cloud §8.

**Cum se leagă (ca v5, doar adăugare):** aceleași argumente (la 0x700), bloc (256), grilă, memorie comună (33 792 B) și **aceleași 56
de registre** ca v4. Deci:
1. Încărcați `nvidia_ga104::attn_back_tile0_tc_v6::ATTN_BACK_TILE0_TC_V6` la o adresă aliniată la 256.
2. Cu opțiunea `--pas-atentie-v6`, dați adresa lui în `train_step::Attn0Programs { v4: … }` în locul lui v4 (sau v5). QMD-urile dS
   diferă doar în octeții adresei programului.
3. Ca la v5: proba `atentie-513` (care compară tot bufferul dS) rămâne pe v4.

**Rândurile, în aceeași pornire, alternate, lot 6, date reale:** după rezultatul lui `--pas-atentie-v5` (A1). Dacă v5 a intrat
(implicit): martor / același rând + `--pas-atentie-v6` / martor. Dacă `--pas-atentie-v5` n-a rulat încă, se pot pune toate trei în
aceeași pornire: martor / `--pas-atentie-v5` / `--pas-atentie-v6` / martor (`-v6` nu cere `-v5`; le alege pe rând același slot).

**Ce aștept (scris înainte, plan §4):** aceleași 10 pierderi și norme ca martorul (dacă nu → v6 nu intră, iar circuitele nu dau aceiași
biți la al doilea calcul — ar fi o descoperire de raportat); programul dS cu **−0,3…−1,3 ms** pe pas față de v5 (A2-3, sigur 30 %).
Regula (§4): ≥ 0,3 ms cu aceleași numere → implicit; 0,1–0,3 → opțiune; sub 0,1 → renunțat, și atunci nici treapta B nu se mai face.

**Nou pentru placă:** un program, `attn_back_tile0_tc_v6` — 19 904 B, SHA-256
`57f30783387c574a1e3a248421dae7b90ca8b700695ffcf8ec27808444a1a919` (nerulat). 24 citiri de 128 biți (v5: 28), 4 scrieri (v5: 12),
de două ori mai multe instrucțiuni pe circuite. Nicio scriere în registrele plăcii, niciun firmware, nicio memorie nouă.
