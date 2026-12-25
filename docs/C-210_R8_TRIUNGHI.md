# COADA nr. 39: R-8 „Triunghiul împăturit” pe plăci 256 × 576 — cele 3 programe + SIMULARE la bit

**Sesiunea Cyber-GPU 511, 25 dec 2026, cloud, FĂRĂ placă.** Sursa: nota centrului 16:11 la C-210 („mergi mai departe cu
triunghiul pe plăci 256 × 576 — cele 3 programe + SIMULARE la bit, cu predicția înainte; apoi predarea către sesiunea OS”),
pe socoteala din `docs/C-210_K3_CONTOR_R8_TRIUNGHI.md` §3 (forma A). **Nimic de aici nu rulează pe placă.** Ce e SIMULARE e
modelul pe procesor al programelor (`gpu-sim`), nu placa.

## 1. Ce se face

P (zona `p` a stratului, [B, H, T, T] f32) e scris de `attn_fwd_tc_pm` doar pe plăcile de 64 × 64 de sub diagonală și pe
diagonală; plăcile de deasupra nu le scrie și nu le citește nimeni. **Împăturirea:** rândul de plăci `rt` al unui cap stă lângă
rândul `nt − 1 − rt` (aceeași pereche pe care blocul `x` al lui `attn_fwd_tc` o face deja: `x` și `nt − 1 − x`). Cu `nt = T / 64`:

- `x = min(rt, nt − 1 − rt)`; coloana de plăci împăturită `ct = kt` dacă `rt = x`, altfel `ct = x + 1 + kt`;
- rândul împăturit `64·x + i mod 64`, coloana `64·ct + j mod 64`; lățimea `W = 64·(nt + 1)`, rânduri pe cap `64·⌈nt / 2⌉`;
- indicele în zonă: `((b·H + h)·64·⌈nt/2⌉ + 64·x + i mod 64)·W + 64·ct + j mod 64` (în f32).

La #513 (T = 512, nt = 8): 256 × 576 pe cap, fără goluri (nt par). Pentru nt impar: rândul de mijloc e singur, cu ⌈nt/2⌉ plăci
goale pe cap (nefolosite). Fiecare rând împăturit are `256·(nt + 1)` octeți (multiplu de 16): scrierile și citirile de 128 de
biți rămân aliniate, iar un vec4 nu trece niciodată de marginea unei plăci (4 coloane la rând, aliniate la 4).

**Programele (variante oprite implicit; fără `-DFOLD` aceeași sursă dă aceiași octeți ca azi):**

| Program nou | Sursa | Ce se schimbă |
|---|---|---|
| `attn_fwd_tc_pm_fold` | `attn_fwd_tc.comp -DPMAX -DFOLD` | adresa scrierii lui P (o dată pe rând de plăci + o dată pe placă) |
| `attn_back_tile_tc16_v4_pm_fold` | `attn_back_tile_tc16_v4.comp -DPMAX -DFOLD` | adresa citirii lui P la trecerea 2 (dV); dS rămâne [B, H, T, T] |
| `attn_back_tile0_tc_v5_fold` | `attn_back_tile0_tc_v4.comp -DV5 -DFOLD` | adresa citirilor lui P (trecerea 1 și 2); dP / dS rămân [B, H, T, T] |

Aceleași argumente (aceeași adresă `p`, care arată acum spre zona împăturită), aceeași grilă, același bloc, aceeași memorie
partajată; doar adresa lui P se socotește altfel. Aceleași operații pe alte adrese → aceleași numere (de arătat în SIMULARE).

## 2. Predicțiile (scrise ÎNAINTEA codului și a testelor; regula nu se schimbă după cifre)

| # | Ce | Regula (DA dacă) | Predicția |
|---|---|---|---|
| R8T-1 | Cele 3 surse fără `-DFOLD`, compilate din nou (Mesa 26.3.1, SM 8.6) | aceleași SHA-256 ca azi: `attn_fwd_tc_pm` `8794e57b…`, `attn_back_tile_tc16_v4_pm` `7985df42…`, `attn_back_tile0_tc_v5` `3dd861fd…` | DA, 95 % |
| R8T-2 | Listările celor 3 programe `_fold` față de cele de azi | același număr de `hmma`, `ldsm`, `ffma`, `bar.sync`, citiri și scrieri globale (toate de 128 de biți unde azi sunt de 128); 0 memorie locală, 0 vărsări; aceeași memorie partajată | DA, 85 % |
| R8T-3 | Registrele programelor `_fold` | fiecare ≤ registrele programului de azi (120 / 72 / 56) → QMD-ul de azi e bun pentru ele (legarea = doar altă adresă de program) | DA, 55 % |
| R8T-4 | Harta (CALCUL, pe procesor) la T = 512, 448, 64, 128 | bijecție a plăcilor `kt ≤ rt` pe dreptunghi, fără suprapuneri; la nt par fără goluri, la nt impar exact ⌈nt/2⌉ plăci goale pe cap; fiecare rând la 16 octeți; un vec4 nu trece de placă | DA, 95 % |
| R8T-5 | SIMULARE, înainte: `attn_fwd_tc_pm_fold` față de `attn_fwd_tc_pm` la forma #513 (T 512, C 768, H 12), B = 1 | `att` și maximele `pm` la bit; P împăturit = P de azi pe toate plăcile `kt ≤ rt` (diagonala întreagă, cu zerourile de deasupra ei); niciun octet scris în afara zonei împăturite | DA, 90 % |
| R8T-6 | SIMULARE, înapoi: lanțul `attn_back_tile0_tc_v5_fold` (dS) → `attn_back_tile_tc16_v4_pm_fold` (dqkv), cu P împăturit, față de lanțul de azi cu P întreg | dS (la `j ≤ i` și pe diagonala întreagă), `dqkv` și maximele `pm` la bit | DA, 90 % |
| R8T-7 | Refuzurile modelului `_fold` | T nemultiplu de 64, adrese nealiniate la 16, zona împăturită peste qkv / att / dS / dqkv → refuzat, **nimic scris** | DA, 90 % |
| R8T-8 | CALCUL la #513 lot 6 | P pe strat 72,0 → 40,5 MiB; −31,5 MiB pe strat; **−378 / −504 / −819 MiB** la 12 / 16 / 26 de straturi (socoteala din §3 a notei 508) | DA, 95 % |

R8T-5 și R8T-6 se fac pe modelul `gpu-sim` (SIMULARE); ele arată că **modelul** programelor împăturite dă aceiași biți. Că
programul compilat face exact ce face modelul se sprijină pe R8T-2 (aceleași operații) și pe proba pe placă de mai târziu.

## 3. Ce nu face pasul acesta (pasul 2, tot din nota 16:11)

Memoria se câștigă abia când planul pune zonele `p` mai strâns: `Plan::with_folded_p` (zona fiecărui strat la mărimea împăturită,
restul arenei mutat în jos, ca la R-3) și legarea în OS (cele 3 programe la adresele de azi, dacă R8T-3 e DA). Proba pe placă:
prin centru, cu predicția și regula scrise în nota pentru OS.

## 4. Rezultatul (sesiunea 511; T523 + testele lui `gpu_compute::p_fold` și `nvidia_ga104::attn_fold`)

Mesa 26.3.1 reconstruit în cloud. Sursele: `tools/nak/attn_fwd_tc.comp`, `attn_back_tile_tc16_v4.comp`, `attn_back_tile0_tc_v4.comp` cu `-DFOLD`
(intrările noi în `tools/nak/build2.sh`). Modelul: `gpu_compute::p_fold` (harta), `gpu-sim` (`attn_*_fold_on_cpu`: modelul de azi rulat pe P
desfăcut într-o zonă de lucru a modelului, apoi plăcile copiate în / din zona împăturită; deasupra diagonalei NaN — programele nu-l citesc).
Driverul: `nvidia_ga104::attn_fold` (octeții, SHA-256, registrele, `fits_*` / `cbuf_*` cu mărimea împăturită).

| # | Cifrele | Verdict |
|---|---|---|
| R8T-1 | `attn_fwd_tc_pm` `8794e57b…`, `attn_back_tile_tc16_v4_pm` `7985df42…`, `attn_back_tile0_tc_v5` `3dd861fd…` ies **identice** din sursele noi (și listările); SPIR-V identic și pentru `attn_fwd_tc`, `-DF1 -DPMAX`, `-DH16`, `-DH16 -DDQ_ONLY` | **DA** |
| R8T-2 | aceleași `hmma` (48 / 4 / 16), `ldsm` (56 / 1 / 12), `ffma` (0 / 0 / 8), `bar.sync` (14 / 5 / 6), `mufu` (38 / 0 / 0), citiri (20 / 8 / 28) și scrieri globale (13 / 18 / 12), aceleași `.b128` (41 / 8 / 44); 0 memorie locală, 0 vărsări; aceeași memorie partajată (27 648 / 17 920 / 33 792); argumentele citite doar la 0x700… (T523a) | **DA** |
| R8T-3 | registre: înainte **128** (azi 120), tc16 64 (azi 72), tile0 56 (= azi) | **NU** (doar înainte) — QMD-ul lui `attn_fwd_tc_pm_fold` trebuie să spună 128; tot 2 blocuri pe SM (2 × 256 × 128 = 65 536). Cele două programe înapoi merg cu QMD-ul de azi |
| R8T-4 | T = 64, 128, 448, 512, 576: bijecție, 0 suprapuneri; nt par fără goluri, nt impar exact ⌈nt/2⌉ plăci goale pe cap; rândul `256·(nt + 1)` octeți; coloanele unui rând de plăci la rând | **DA** |
| R8T-5 | SIMULARE, B 1–2, T 64 / 128 / 192 / 256, H 1–2 și **#513 (B 1, T 512, C 768, H 12)**: `att`, maximele `pm` la bit; P împăturit = P de azi pe toate plăcile `kt ≤ rt`; golurile și cele 64 de valori de după zonă neatinse | **DA** |
| R8T-6 | SIMULARE, același set: lanțul înainte → dS (tile0) → dqkv (tc16) împăturit = cel de azi la bit: dS (tot bufferul), `dqkv`, maximele `pm` | **DA** |
| R8T-7 | T 100, zona peste `att`, `p` + 4, zona peste dS → refuzat, **nimic scris** (toate ieșirile rămân santinela); modul celălalt → lansarea se termină, nimic scris; zona de lucru a modelului goală după rulare | **DA** |
| R8T-8 | 72,0 → 40,5 MiB pe strat; −31,5; **−378 / −504 / −819 MiB** la 12 / 16 / 26 | **DA** (aritmetică) |

**Ce înseamnă:** cele trei programe sunt gata, compilate, cu aceleași operații ca azi; modelul lor dă aceiași biți. **Memoria nu e încă
câștigată:** cu zonele de azi programele folosesc doar primele 56,25 % din fiecare zonă `p`. Pasul 2 (tot din nota 16:11): `Plan::with_folded_p`
(zonele `p` la mărimea împăturită, arena mutată în jos ca la R-3) și legarea: înlocuirea celor trei programe în lista împachetată, cu QMD-ul de
128 de registre pentru cel înainte și refuzul dacă vreun alt program al atenției (`attn_fwd_tc`, `attn_back_tile0_tc`, `_v4`, `attn_p*`) mai
atinge P. Abia atunci predarea către OS, cu proba (pierderi + norme la bit 200 de pași; liberul +378 ± 4 MiB la 12 straturi; pasul ± 1 %).
Pe placă nu s-a încercat nimic; nicio cifră de aici nu e MĂSURATĂ.

## 5. Pasul 1b (sesiunea 512): programele lanțului de NOAPTE, nu ale lui `-pmax2` — predicțiile, scrise ÎNAINTEA codului

**Ce am găsit la începutul pasului 2 (citit, sigur):** rândul nopții și martorul rulează `--pas-q8-pmax` (`finish_pmax`, doar produsele), nu
`--pas-q8-pmax2`: în rapoartele de azi (`rezultate/os-automat/2026-12-25/ciclu-auto-*`) atenția apare ca `attn_fwd_tc`,
`attn_back_tile_tc16_v4`, `attn_back_tile0_tc_v5`; niciun `_pm` de atenție. `-pmax2` e închis (os-596). Deci două din cele trei programe ale
pasului 1 (`attn_fwd_tc_pm_fold`, `attn_back_tile_tc16_v4_pm_fold`) sunt variantele lui `-pmax2`, nu ale lanțului implicit — greșeala mea din
511 („programele lanțului implicit”). Al treilea (`attn_back_tile0_tc_v5_fold`) e bun. Ce trebuie pentru lanțul implicit: aceleași surse cu
`-DFOLD` **fără** `-DPMAX`: `attn_fwd_tc_fold` și `attn_back_tile_tc16_v4_fold`. Cele două `_pm_fold` rămân (oprite, pentru `-pmax2`).

| # | Ce | Regula (DA dacă) | Predicția |
|---|---|---|---|
| R8T-9 | `attn_fwd_tc.comp -DFOLD` și `attn_back_tile_tc16_v4.comp -DFOLD` compilate (Mesa 26.3.1, SM 8.6); sursele fără `-DFOLD` | `attn_fwd_tc` `ce2b2f22…` și `attn_back_tile_tc16_v4` `b19c8451…` ies identice din aceleași surse | DA, 95 % |
| R8T-10 | Listările `_fold` față de cele de azi (`attn_fwd_tc`, `attn_back_tile_tc16_v4`) | același număr de `hmma`, `ldsm`, `bar.sync`, `mufu`, citiri și scrieri globale, aceleași `.b128`; 0 memorie locală, 0 vărsări; aceeași memorie partajată | DA, 85 % |
| R8T-11 | Registrele | `attn_fwd_tc_fold` ≤ 128 și tot 2 blocuri pe SM (≤ 128); `attn_back_tile_tc16_v4_fold` ≤ 72 (QMD-ul de azi bun) | DA, 75 % |
| R8T-12 | SIMULARE, înainte: modelul `attn_fwd_tc_fold` față de `attn_fwd_tc`, aceleași forme ca R8T-5 (și #513 B 1, H 12) | `att` la bit; P împăturit = P de azi pe plăcile `kt ≤ rt`; nimic scris în afara zonei împăturite | DA, 90 % |
| R8T-13 | SIMULARE, înapoi: `attn_back_tile0_tc_v5_fold` → `attn_back_tile_tc16_v4_fold` față de `v5` → `tc16_v4` cu P întreg | dS și `dqkv` la bit | DA, 90 % |
| R8T-14 | Refuzurile modelelor noi | T nemultiplu de 64, zona peste qkv / att / dS / dqkv, adrese nealiniate → refuzat, nimic scris | DA, 90 % |

Pasul 2 (planul + legarea în lista împachetată) se face pe aceste programe; legarea pe `-pmax2` doar dacă cineva o cere.

### 5.1 Rezultatul pasului 1b (sesiunea 512; T524, `crates/nvidia-ga104/tests/sim_c210_r8_triunghi_noapte.rs`, 4 / 4 PASS)

| # | Cifrele | Verdict |
|---|---|---|
| R8T-9 | `attn_fwd_tc` `ce2b2f22…` și `attn_back_tile_tc16_v4` `b19c8451…` recompilate din aceleași surse: octeți neschimbați (și `attn_fwd_tc_pm_fold` `62ba1a4c…` iese la fel ca în 511) | **DA** |
| R8T-10 | aceleași `hmma`, `ldsm`, `ffma`, `bar.sync`, `mufu`, citiri / scrieri globale, `.b128`; 0 memorie locală, 0 vărsări; aceeași memorie partajată; argumentele doar la 0x700… (T524a) | **DA** |
| R8T-11 | `attn_fwd_tc_fold` **128** de registre (azi 120; QMD propriu, tot 2 blocuri pe SM), `attn_back_tile_tc16_v4_fold` **64** (azi 72: QMD-ul de azi bun) | **DA** |
| R8T-12 | SIMULARE B 1–2, T 64 / 128 / 192 / 256, H 1–2 și #513 (B 1, T 512, C 768, H 12): `att` la bit; P împăturit = P de azi pe plăcile `kt ≤ rt`; golurile și după zonă neatinse | **DA** |
| R8T-13 | SIMULARE, același set: înainte → dS (`tile0_v5_fold`) → dqkv (`tc16_v4_fold`) = lanțul de azi la bit (dS, `dqkv`) | **DA** |
| R8T-14 | T 100, zona peste `att`, `p` + 4, zona peste dS → refuzat, nimic scris; celălalt mod → lansarea se termină, nimic scris; zona de lucru a modelului goală | **DA** |

Programele: `attn_fwd_tc_fold` `b12b875ddfee8c71…` (19 872 B), `attn_back_tile_tc16_v4_fold` `924589fc8da4fef8…` (16 832 B). Cele trei ale nopții sunt acum:
`attn_fwd_tc_fold`, `attn_back_tile0_tc_v5_fold`, `attn_back_tile_tc16_v4_fold`. Pe placă nu s-a încercat nimic; nicio cifră de aici nu e MĂSURATĂ.

## 6. Pasul 2 (sesiunea 513): planul `Plan::with_folded_p` + legarea în lista nopții — predicțiile, scrise ÎNAINTEA codului

**Ce se face (în cuvinte):** (1) `Plan::with_folded_p()` — același plan, cu zona `p` a fiecărui strat la mărimea împăturită
(`B·H·64⌈nt/2⌉·64(nt+1)` f32 în loc de `B·H·T·T`), iar tot ce e după fiecare zonă `p` mutat în jos cu octeții scoși (ordinea și golurile
păstrate: o mutare curată, ca la R-3). Doar pentru un plan `_3` pe simboluri, fără FlashAttention, fără P refăcut (P comun / recalculare),
cu d = 64 și T multiplu de 64 cu nt ≥ 2 (la nt = 1 zona împăturită ar fi mai mare). (2) `attn_fold::finish_folded` — după ce OS-ul a
împachetat lista (și după toate rescrierile), schimbă în loc, în QMD-urile atenției, **doar adresa programului** (`attn_fwd_tc` →
`attn_fwd_tc_fold`, `attn_back_tile0_tc_v5` → `_v5_fold`, `attn_back_tile_tc16_v4` → `_v4_fold`) și, la cel înainte, numărul de
registre (120 → 128). Refuză, fără să schimbe nimic, dacă vreo altă lansare numește o zonă `p`. Oprit implicit.

| # | Ce | Regula (DA dacă) | Predicția |
|---|---|---|---|
| R8T-15 | CALCUL, #513 lot 6 (planul nopții din T517: `new_tiles3` + `mm_tile` + `colsum_split` + cele 4 lipiri) | `with_folded_p` primită; `bytes()` scade cu **exact 12 × 33 030 144 = 396 361 728 octeți = 378,0000 MiB** (golurile de 256 rămân aceleași: și 72 MiB, și 40,5 MiB sunt multipli de 256); w, g, m, v și tot ce e înaintea primei zone `p` la aceleași adrese | DA, 95 % |
| R8T-16 | CALCUL, lista nopții din T517 (487 de QMD-uri: v10 + cap f16, `-wqa -cst -pmax`) pe planul împăturit față de cea de azi | același număr de QMD-uri; fiecare cuvânt al zonei și al celor 4 tabele = cel de azi sau mutarea lui (harta de adrese), în afară de câmpurile programului și al registrelor din QMD-urile atenției | DA, 85 % |
| R8T-17 | CALCUL, aceeași listă: `finish_folded` | rescrie exact **36** de QMD-uri (12 × înainte, 12 × dS, 12 × dqkv); cele 12 înainte au 128 de registre, celelalte 24 registrele de azi; nicio altă lansare (cbuf în zonă) nu numește vreo zonă `p` împăturită | DA, 90 % |
| R8T-18 | SIMULARE, pasul întreg (lista mixtă, nu lanțul de 8 biți) pe un model mic aliniat (T 128, C 128, H 2, 2 straturi, B 2): azi (`attn_fwd_tc` + `tile0_tc_v5` + `tc16_v4`) față de planul împăturit + `finish_folded`, 5 pași | pierderile, normele și greutățile la bit | DA, 90 % |
| R8T-19 | CALCUL, #513: R-3 și R-8 împreună | `with_folded_p().with_dead_zones_out(G)` = `with_dead_zones_out(G).with_folded_p()` (același plan); economia = 378 + 228 MiB; `resident()` le păstrează pe amândouă | DA, 85 % |
| R8T-20 | Refuzurile | planul: FlashAttention, P comun / recalculare, pe bucăți, ne-`_3`, T = 64 (nt = 1), d ≠ 64, deja împăturit → refuzat; `with_flash` / `with_recompute` după împăturire → refuzat; `finish_folded`: plan neîmpăturit, adresă 0 / nealiniată, o atenție rămasă pe programele F32, alt program al atenției (de ex. `tc16` fără `_v4`), o altă lansare care numește `p` → refuzat, **zona neschimbată** | DA, 90 % |

R8T-18 e SIMULARE pe lista mixtă: rescrierile de 8 biți (`-wqa -cst -pmax`) schimbă doar produsele, nu atenția — asta o arată R8T-16 / R8T-17
(CALCUL) pe lista întreagă a nopții. Proba pe placă (prin centru, după PREDARE): pierderi + norme la bit 200 de pași față de lanțul de azi;
liberul +378 ± 4 MiB la 12 straturi; pasul ± 1 % (predicțiile și regula probei vor sta în nota pentru OS).

### 6.1 Rezultatul pasului 2 (sesiunea 513; T525, `calc_c210_r8_plan_impaturit.rs` 3 / 3 + `sim_c210_r8_pas_intreg.rs` 3 / 3 PASS)

Codul (doar adăugat, oprit implicit): `Plan::with_folded_p`, `Plan::folded_p`, `Plan::folded_p_saved` (`train_step.rs`; `resident()` îl păstrează,
`with_flash` / `with_recompute` îl refuză după împăturire) și `attn_fold::finish_folded` + `FoldPrograms` / `FoldReport` (`attn_fold.rs`).

| # | Cifrele | Verdict |
|---|---|---|
| R8T-15 | #513 lot 6: arena 4 689,95 → 4 311,95 MiB, **−396 361 728 octeți = 378,0000 MiB**; `folded_p_saved` = la fel; w, g, m, v, tok, tgt, listele, `xs[0]` și stratul 0 până la `p` inclusiv la aceleași adrese | **DA** |
| R8T-16 | lista nopții (T517): **487** de QMD-uri la aceleași adrese în ambele planuri; 898 de cuvinte ale zonei și 143 ale tabelelor diferă, toate = mutarea (harta); nimic altceva | **DA** |
| R8T-17 | `finish_folded`: 12 + 12 + 12 = **36** de QMD-uri rescrise, 0 cuvinte schimbate în afara lor; programele de azi 12 / 12 / 12 → 0, cele împăturite 12 / 12 / 12; înainte **128** de registre, cele 24 înapoi cu registrele de azi; 585 de QMD-uri cercetate (lista trimisă + cea în forma listei), niciunul nu mai numește o zonă `p`; și tabelele curate | **DA** |
| R8T-18 | SIMULARE, pasul întreg (lista mixtă), mini T 128 / C 128 / H 2 / 2 straturi / B 2, 5 pași: pierderile pe rânduri (9,727522 … 8,259448 în medie), normele (6 835,007 … 7 195,375) și toate cele 2 510 336 de greutăți **la bit**; arena −131 072 octeți (2 × 65 536) | **DA** |
| R8T-19 | `with_folded_p().with_dead_zones_out(G)` = `with_dead_zones_out(G).with_folded_p()`; economia 606,0005 MiB (378 + 228,0005: golurile lui R-3, ca în 510); `resident()` le păstrează pe amândouă | **DA** |
| R8T-20 | planul: deja împăturit, FlashAttention, recalculare, P comun (`new_p_recalc`), `Plan::new` (fără `_3`), pe bucăți, T = 64, d = 32, `with_flash` / `with_recompute` după → refuzate; `finish_folded`: plan neîmpăturit, adresă 0 / nealiniată / aceeași, `tc16` fără `_v4`, `tile0_tc` în loc de v5, atenție F32 rămasă, lista planului de azi, un tabel spre P, liste de altă lungime → refuzate, **zona neschimbată** | **DA** |

În plus (T525c, SIMULARE): planul împăturit **fără** `finish_folded` (programele de azi pe zonele mici) nu iese la bit — rescrierea e cea care
face pasul corect. Cele 6 predicții DA, regula neschimbată. Pe placă nu s-a încercat nimic; nicio cifră de aici nu e MĂSURATĂ.

**Ce rămâne pentru OS (nota `integration/cyber-universe/C-210_R8_P_impaturit.md`):** încărcarea celor 3 programe, `with_folded_p()` pe planul pe
simboluri, `finish_folded` pe fiecare listă finală, apoi proba (R8P-1…3, scrise în notă înaintea cifrei).
