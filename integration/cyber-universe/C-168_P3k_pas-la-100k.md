# C-168 p.3 — pasul mixt rapid întreg la treapta de 100 KiB (pregătit, testat doar în SIMULARE; se leagă DOAR după P3j)

Sesiunea Cyber-GPU 300, 29 nov 2026, în cloud, fără placă. Planul, predicțiile și rezultatele: `docs/C-168_P3_Z3_IN_PAS.md`
(Z3a–Z3e). Testul: T316 (`crates/nvidia-ga104/tests/sim_c168_p3_z3_in_pas.rs`).

## ACTUALIZARE (sesiunea 301, după os-521): condiția e îndeplinită — rândul se poate rula
P3j a ieșit pe placă (os-521, `docs/C-168_OS521_100K.md`): **Z4 CONFIRMAT** (26 / 26 / 26, aceiași biți peste tot) și **Z5 CONFIRMAT**
(v9n qkv −21 %, dX −16 % la 100 KiB; v9_nt qkv 0,834 ms, v9n_nn dX 0,829 ms — cele mai rapide înmulțiri ale noastre). Deci **v9 se
încarcă** în rândul de mai jos (`V9Programs` ca în nota P3i). Atenție nouă: v8n / v8r pe forma qkv (`TB`) încetinesc ~9 % la 100 KiB
(L1 mai mic) → predicția pasului e revizuită (scrisă înainte de pas): **lot 6 −2…−8 ms** față de pasul cel mai rapid la 64 KiB
(fără v9), 35 %; lot 2 = oracolul (aceleași numere). dW nu e măsurat (în os-521 a ieșit din fereastră).

## Mai întâi: ordinea (scrisă în sesiunea 300)
1. **Proba P3j** (`--mm-tc-100k`, nota `C-168_P3j_treapta-100k.md`) — încă nerulată. Fără ea, nota de față **nu se folosește**.
2. Doar dacă P3j dă Z4 (placa ia 26, aceiași biți) **și** Z5 (v9n mai rapid la 100 KiB), rândul pasului de mai jos.
3. Dacă P3j eșuează sau nu aduce câștig: nimic de făcut cu nota aceasta.

## Ce e nou în crate (doar adăugări; nimic vechi schimbat)
- `nvidia_ga104::train_step::lift_zone_to_sm_step_100k(zone, qmds, zone_va)` — ridică o zonă împachetată la 64 KiB la 100 KiB
  (`MIN = TARGET = MAX = 26` în fiecare QMD, nimic altceva); refuză fără să atingă zona dacă vreun QMD nu e exact la 64 KiB.
- `train_step::pack_mixed_fast_attn14_ga10x(…)` — aceiași parametri ca `pack_mixed_fast_attn14`; cu
  `step_bytes = Some(qmd::SM_CONFIG_STEP_100K)` dă pasul la 100 KiB, cu orice altă treaptă e funcția veche octet cu octet.
- `batch_ram::pack_mixed_fast_via_ram_attn14_ga10x(…)` — la fel, pentru drumul prin RAM (și copiile primesc 26).
- `train_step::pack_with_sm_step_ga10x(…)` — la fel, pentru lista simplă.
Funcțiile vechi (`pack_mixed_fast_attn14`, `pack_with_sm_step`, …) refuză în continuare 100 KiB.

## Rândul pasului (după P3j reușit)
Același pas ca azi (cel mai rapid măsurat: lot 6 cu `--pas-coada-pf --pas-rezidual-inainte-lipit`), dar zona făcută cu
`pack_mixed_fast_via_ram_attn14_ga10x(…, Some(qmd::SM_CONFIG_STEP_100K), …)` în loc de `…attn14(…, Some(64 << 10), …)` — o singură
treaptă pe tot pasul. Cu v9 încărcat doar dacă P3j arată v9 mai rapid decât v8n / v8r la 100 KiB.
Ordinea: **lot 2 cu oracolul întâi** (aceleași numere), apoi lot 6 în același ciclu cu pasul la 64 KiB (martorul).
Predicții (din propunere, scrise înainte): Z6 programele fără memorie comună în ±3 % (L1 scade la 28 KiB), Z7 pasul −5…−13 ms dacă
v9n câștigă 10–25 %.

## Ce e nou pentru placă
Tot doar valoarea **26** din P3j, acum în toate QMD-urile pasului (aceleași trei câmpuri pe care le scriem deja la fiecare lansare).
Nicio scriere în registrele plăcii, niciun firmware, niciun program nou. Nicio schimbare incompatibilă.
