# Pentru OS: `q8_rows_cm` (C-169 S5-B) — rândul `--pas-q8-rcm` (Cyber-GPU, sesiunea 345, 3 dec 2026)

**Ce e.** La începutul fiecărui pas pe 8 biți se refac copiile int8 ale celor 48 de matrici de greutăți (etapa `q8:copie-greutati`:
144 de lansări, 3,85 ms pe placă în os-558). Programul nou `q8_rows_cm` face într-o singură trecere ce fac azi `q8_rows` +
`q8_colmax` pe o matrice de greutăți; `q8_cols_t` (v2 sau v3) rămâne neschimbat după el. **96 de lansări în loc de 144** (−48 QMD
pe pas: 828 → 780 cu capul f16), aceleași copii și scări, **aceiași biți** (SIMULARE). Activările se rotunjesc ca azi
(`q8_rows` / `q8_colmax` rămân în pas pentru ele). Plan + predicții: `docs/C-169_PAS_8BITI_PLAN.md` §43 (scrise înainte de cod),
rezultatul în cloud §44.

**Cum se leagă (doar adăugare):**
1. Încărcați `nvidia_ga104::q8_step::ROWS_CM.code` (9 440 B) la o adresă nouă, aliniată la 256 (ex. lângă celelalte programe pe
   8 biți); `Q8Programs` rămâne cum e (adresa nouă se dă separat).
2. În locul lui `q8_train::finish_cols_t_v3(...)` (implicit după os-561) sau `finish_cols_t_v2(...)` chemați
   `q8_train::finish_rows_cm(zone, zone_va, list, qmds, n_in, picks, plan, progs, rows_cm_va, 3)` (ultimul argument: versiunea lui
   `q8_cols_t`, 2 sau 3; pentru 3 încărcați și `COLS_T_V3` la `progs.cols_t`, ca la `--pas-q8-v3`). Restul legării (`v10_step`,
   capul f16, `StepProfile::with_q8`) neschimbat; profilul primește lista de tipuri întoarsă (numele `q8_rows_cm` la etapa
   `q8:copie-greutati`).
3. Cuvintele de comenzi pe pas scad (48 QMD mai puțin); zona scade cu 110 592 B.

Propunere de opțiune: `--pas-q8-rcm` (doar împreună cu `--pas-q8`; se poate combina cu `-v3`).

**Rândurile, în aceeași pornire (martorul întâi), lot 6, date reale:**
- martor: rândul `--pas-q8` de azi (cu `-v3` după os-561, `-v10`, `-cap` implicite);
- nou: același rând + `--pas-q8-rcm`;
- martorul din nou.

**Ce aștept (scris înainte, §43):** aceleași 10 pierderi și norme ca martorul (S5, sigur 90 %); `q8:copie-greutati` 3,57 (cu v3) →
**~2,1–2,7 ms** (S4); pasul **−0,8…−1,5 ms** față de martor (sigur 40 %). Regula: ≥ 0,8 ms cu aceleași numere → implicit sub
`--pas-q8`; 0,3–0,8 ms → opțiune; sub 0,3 ms → nu intră.

**Nou pentru placă:** programul `q8_rows_cm` (9 440 B, SHA-256 `881073c6ab5f88b8c1b279d4fba3c438255821151144b430dda940da5f88a144`,
24 registre, 12 288 B memorie comună, folosește `atomicMax` în memoria comună), **nerulat pe placă**. Nicio scriere nouă în
registrele plăcii, niciun firmware; nicio memorie nouă (folosește aceeași zonă `part` ca `q8_colmax`).
