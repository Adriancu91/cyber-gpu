# Pentru OS: dS scris direct în f16 (C-173 p.3, treapta D1) — rândul `--pas-atentie-h16` (Cyber-GPU, sesiunea 427, 7 dec 2026)

**Ce e.** Azi programul dS (`attn_back_tile0_tc_v5`) scrie dS în f32, iar `attn_back_tile_tc16_v4` îl citește de două ori (pentru dQ și
pentru dK) și îl rotunjește la f16 chiar la citire. D1 = o **pereche** de programe care fac rotunjirea mai devreme, o singură dată:
- `attn_back_tile0_tc_h16` scrie dS deja în f16, în „jumătăți de rând” (cele 64 de numere f16 ale rândului i din placa jt stau în primii
  128 de octeți ai locului f32 al acelui rând de placă; ceilalți 128 păstrează dP din trecerea 1 — nu-i citește nimeni);
- `attn_back_tile_tc16_h16` (și `_h16_pm` pentru `--pas-q8-pmax2`) citește acele jumătăți de rând (4 numere f16 pe citire de 64 biți).
**Aceleași numere** (aceeași rotunjire, aceeași instrucțiune `F2FP.PACK_AB`, aceleași cuvinte în memoria comună, aceiași biți dQ/dK/dV).
Bytes: −21 MB scriși și −42,5 MB citiți pe strat la lot 6 (0,76 GB pe pas). Plan + predicții: `docs/C-173_ATENTIA_PROPRIE_PLAN.md` §10
(scrise înainte de cod, commit `a2479cc`), rezultatul în cloud §12.

**Cum se leagă — AMÂNDOUĂ DEODATĂ (altfel numerele ies greșite):**
1. Încărcați `nvidia_ga104::attn_back_h16::ATTN_BACK_TILE0_TC_H16` și `ATTN_BACK_TILE_TC16_H16` la adrese aliniate la 256.
2. Cu opțiunea `--pas-atentie-h16`: adresa primului în `train_step::Attn0Programs { v4: … }` (în locul lui v5 / v4) și adresa celui de-al
   doilea în `AttnTcFast::V4(…)` (în locul lui `tc16_v4`). Registrele (56 și 64) sunt ≤ cele de azi (56 și 72), memoria comună aceeași →
   QMD-urile de azi sunt valide; zona pasului diferă doar în octeții adreselor din cele 24 de QMD-uri ale atenției înapoi.
3. **Doar dacă T e multiplu de 64** la toate lansările de atenție ale pasului (la #513 T = 512 → da). Verificarea:
   `attn_back_h16::fits_cbuf_ds` / `fits_cbuf_dqkv` pe cbuf-urile lansărilor; dacă una nu trece, opțiunea se refuză (nu se amestecă).
4. Cu `--pas-q8-pmax2`: `ATTN_BACK_TILE_TC16_H16_PM` în locul lui `attn_back_tile_tc16_v4_pm`, la fel.
5. Proba `atentie-513` (care compară bufferul dS) rămâne pe programele de azi.

**Rândurile, în aceeași pornire, alternate (martorul întâi), lot 6, date reale:** martor / același rând + `--pas-atentie-h16` / martorul din
nou. Poate sta în aceeași pornire cu `--pas-atentie-f1` (rânduri separate, câte un lucru nou pe rând).

**Ce aștept (scris înainte, plan §10.3):** aceleași 10 pierderi și norme ca martorul (D1-1); în profil dS + dQKV 11,28 → **10,2–11,0 ms**;
pasul plăcii **−0,3…−1,1 ms** (D1-3, sigur 35 %). Regula: ≥ 0,3 ms cu aceleași numere → implicit; 0,1–0,3 → opțiune; sub 0,1 → renunțat.

**Nou pentru placă:** trei programe, nerulate:
- `attn_back_tile0_tc_h16` — 16416 B, SHA-256 `67af1636e0fe51d6785a025d495aa2e3b5460b85856a0ec5e5a62d0ad11ad440`, 56 registre (o barieră în plus pe placă; 4 scrieri de 128 biți + 4 de 64 biți în loc de 12 de 128);
- `attn_back_tile_tc16_h16` — 17936 B, SHA-256 `958ed4fe62fa3f246fa9a51cff8fda51a34554aece1629ba76e34a2068fc4438`, 64 registre (4 citiri de 64 biți ale lui dS în locul a 4 de 128);
- `attn_back_tile_tc16_h16_pm` — 22912 B, SHA-256 `e316d19a06d4cfc3ed9b0242054f7ac032baac4a1112323a90678cf7618ea912`, 64 registre.
Nicio scriere în registrele plăcii, niciun firmware, nicio memorie nouă (același buffer dS). Verificat **doar în SIMULARE** (T438).

## Rezultat pe placă (os-624, 7 dec 2026 23:08; sesiunea Cyber-GPU 438) — RENUNȚAT
Aceleași 10 pierderi și norme ca martorul (22:35), dar dS **6,357 ms** (+0,50) și dQKV **5,560 ms** (+0,10), pasul **70,886 ms față de
70,338 (+0,55 ms)**. D1-3 RATAT → după regula scrisă înainte, renunțat: **nu-l faceți implicit și nu mai rulați rândul**
`--pas-atentie-h16`. FlashAttention F7 (`--pas-atentie-fa`) NU depinde de opțiunea D1 (are programele lui). Detalii:
`docs/C-173_ATENTIA_PROPRIE_PLAN.md` §23, T452.
