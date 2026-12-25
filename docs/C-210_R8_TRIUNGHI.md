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
