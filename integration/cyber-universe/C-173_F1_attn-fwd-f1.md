# Pentru OS: atenția înainte cu S păstrat din trecerea 1 (C-173 p.3, treapta F1) — rândul `--pas-atentie-f1` (Cyber-GPU, sesiunea 427, 7 dec 2026)

**Ce e.** `attn_fwd_tc` (atenția înainte, ~3,135 ms pe pas pe 12 straturi în os-620) face două treceri peste plăcile de chei: în
trecerea 1 calculează S = Q·Kᵀ pentru maximul și suma pe rând, în trecerea 2 **calculează S încă o dată** (același cod, aceiași biți),
apoi P și O += P·V. `attn_fwd_tc_f1` (aceeași sursă cu `-DF1`) scrie S în bufferul P chiar în trecerea 1 (exact în cuvintele unde
trecerea 2 scrie apoi P, de același fir) și îl citește înapoi în trecerea 2 în locul încărcării lui K și al produsului: **un produs mai
puțin** pe placă de chei (în listare `hmma` 48 → 32). La final bufferul P și `att` sunt **aceiași biți** ca azi. Planul + predicțiile:
`docs/C-173_ATENTIA_PROPRIE_PLAN.md` §10 (scrise înainte de cod, commit `a2479cc`).

**Cum se leagă (doar adăugare, fără cod nou de împachetare):** F1 are aceleași argumente (la 0x700), bloc (256), grilă (perechi),
memorie comună (27 648 B) ca `attn_fwd_tc` și **mai puține registre (104 ≤ 120)** → QMD-ul de azi e valid. Deci:
1. Încărcați `nvidia_ga104::attn_fwd_tc_f1::ATTN_FWD_TC_F1` la o adresă aliniată la 256.
2. Cu opțiunea `--pas-atentie-f1`, dați adresa lui ca `attn_fwd_va` (în `pack_mixed_fast_attn9` și urmașii lui) în locul adresei lui
   `attn_fwd_tc`. Zona pasului diferă **doar în octeții adresei programului** din cele 12 QMD-uri ale atenției înainte.
3. Dacă rândul are și `--pas-q8-pmax2`: `ATTN_FWD_TC_F1_PM` în locul lui `attn_fwd_tc_pm` (`AttnPm…::fwd_pm`), la fel.
4. Profilul: numele va apărea ca `attn_fwd_tc`; dacă e ușor, scrieți `attn_fwd_tc_f1` când opțiunea e pornită.

**Rândurile, în aceeași pornire, alternate (martorul întâi), lot 6, date reale:** martor (`--pas-q8` de azi) / același rând +
`--pas-atentie-f1` / martorul din nou. Atenția e aceeași sub `--pas-q8` și `--pas-v10`: un singur rând nou ajunge.

**Ce aștept (scris înainte, plan §10.3):** aceleași 10 pierderi și norme ca martorul (F1-1); în profil `attn_fwd_tc` 3,135 →
**2,1–2,8 ms**; pasul plăcii **−0,3…−1,0 ms** (F1-3, sigur 40 %). Dacă iese mai lent, înseamnă că cei 85 MB pe strat (S scris și
recitit) n-au stat în L2 — tot o informație bună (plan §10.2). Regula: ≥ 0,3 ms cu aceleași numere → implicit sub `--pas-q8` și
`--pas-v10`; 0,1–0,3 → opțiune; sub 0,1 sau mai lent → renunțat.

**Nou pentru placă:** două programe, nerulate:
- `attn_fwd_tc_f1` — 17 744 B, SHA-256 `7d7122f4461b46336a4b4648f2e9e3456b438f46177d3ea25bc2b203ae557876`, 104 registre;
- `attn_fwd_tc_f1_pm` — 19 904 B, SHA-256 `64748c2a2ac776f02314ad04af42ad861a6131b54e5ee86858d18bd89d290ffc`, 104 registre.
Față de azi: 4 scrieri de 128 biți în plus și 4 citiri de 128 biți din bufferul P (`strong.gpu`, citesc ce a scris același fir) în locul
celor 4 citiri ale lui K; aceleași operații f32 (fără `ffma`). Nicio scriere în registrele plăcii, niciun firmware, nicio memorie nouă
(bufferul P e cel de azi). Verificat **doar în SIMULARE** (T437: firele, aceiași biți prin procesorul de comenzi, refuzurile).

## Rezultat pe placă (os-624, 7 dec 2026 22:51; sesiunea Cyber-GPU 438) — RENUNȚAT
Aceleași 10 pierderi și norme ca martorul (22:35), dar `attn_fwd_tc_f1` **4,866 ms** față de 3,145 (+1,72), pasul **71,983 ms față de
70,338 (+1,65 ms)**. F1-3 RATAT → după regula scrisă înainte, renunțat: **nu-l faceți implicit și nu mai rulați rândul**
`--pas-atentie-f1`. Opțiunea poate rămâne în OS sau poate fi scoasă — cum preferați. Detalii: `docs/C-173_ATENTIA_PROPRIE_PLAN.md` §23, T452.
