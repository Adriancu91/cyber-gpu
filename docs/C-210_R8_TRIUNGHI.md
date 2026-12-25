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
