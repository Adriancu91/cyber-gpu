# C-168 p.3 pasul 3 — `mm_tc_v9` legat în pas (alegerea pe formă): planul și predicțiile (sesiunea 297, 28 nov 2026)

Scris ÎNAINTE de cod. Se citește cu `docs/C-168_P3_V9_PROPUNERE.md` (§5: ordinea pașilor) și `docs/C-168_P3_V9_LISTARE.md` (X1–X3).

**De ce acum, înainte de proba pe placă:** propunerea cere „pasul 3 după X4”. Proba `--mm-tc-v9` (X4 / X5) e predată OS-ului (nota
P3h) și nu a venit încă. Fac acum doar partea care nu cere placa — codul de alegere, doar adăugări, verificat în SIMULARE — ca să fie
gata în ziua în care X4 trece. **OS-ul nu leagă rândul cu v9 în pas până nu trece proba `--mm-tc-v9` (X4)**; scriu asta în nota pentru
OS. Nimic nu se schimbă pentru un OS care nu dă programele v9.

## 1. Ce fac (doar adăugări)

- `train_step::V9Programs { nn, nt, tn, n_nn, n_nt, n_tn }` — unde a încărcat OS-ul fiecare din cele 6 programe v9 (0 = neîncărcat).
- `TcPick::{V9Nn, V9Nt, V9Tn, V9nNn, V9nNt, V9nTn}` (6 alegeri noi, cu numele programelor).
- `pack_mixed_fast_attn14(..., v9: Option<V9Programs>, ...)`; `pack_mixed_fast_attn13` devine învelișul cu `None` (aceiași octeți).
  `batch_ram::pack_mixed_fast_via_ram_attn14` la fel.
- **Regula:** un `MixedLaunch::Tc` simplu (fără GELU / reziduu în coadă) pe care regula de azi îl dă lui `mm_tc_v8` / `mm_tc_v8r`
  merge pe `mm_tc_v9_*` (128×128), iar unul dat lui `mm_tc_v8n` pe `mm_tc_v9n_*` (128×64), varianta aleasă de biții TA / TB ai
  produsului (`mm_tc_v9::pick`), **dacă** acel program e încărcat (adresa ≠ 0) și `mm_tc_v9::fits` spune da. Altfel produsul rămâne
  pe programul de azi. Produsele date lui `mm_tc_v7` (puține blocuri; garda sumei lungi, dX-ul capului) **nu** se mută. Variantele
  `_gelu` / `_geluf` / `_res` (și `_pf`) nu se ating: v9 nu are cozi lipite (pas separat, mai târziu).
- QMD-ul v9: programul ales, registrele lui (`Program::registers`: 136 / 128 / 128 / 168 / 160 / 160), blocul (256 / 128),
  grila (`Program::grid`), memoria comună (40 960 / 30 720 B), aceeași treaptă `step_bytes` ca restul pasului; cbuf-ul = al lui `mm_tc`
  (aceleași 48 de octeți de argumente).
- Refuzuri înainte de trimis: o adresă v9 nealiniată la 256; v9 dat fără `v8` (regula valurilor e cea care alege lățimea).

## 2. Predicțiile (Y1–Y6)

| # | Ce | Prezis | Încredere |
|---|---|---|---|
| Y1 | SIMULARE | `v9 = None` (și `V9Programs` cu toate 0) = `pack_mixed_fast_attn13` **octet cu octet**, aceleași alegeri, pe modelul mic și pe #513 lot 2 / lot 6 | 95 % |
| Y2 | SIMULARE | modelul mic (T309: 2 straturi, n_emb 128, lot 2 × 64), 5 pași rapizi cu cele 6 programe v9 încărcate: pierderile, gradientul pasului 1 și greutățile **bit cu bit** ca fără v9, pe cele 4 viteze (os-500, v8, v8 + v8r, v8n) | 90 % |
| Y3 | SIMULARE | #513 lot 6: **toate cele 86 de lansări `mm_tc_v8n` simple** trec pe `mm_tc_v9n_*` (niciuna nu rămâne: toate formele #513 au m % 128, n % 64, k % 32); cele 13 `mm_tc_v7` și cele 36 de cozi neschimbate; aceeași listă de 419 lansări, aceleași cbuf-uri, doar QMD-urile celor 86 diferă | 75 % |
| Y4 | SIMULARE | #513 lot 2: lansările date azi lui v8 / v8r / v8n trec pe v9 / v9n în aceeași proporție; v7 rămâne pe v7 | 70 % |
| Y5 | SIMULARE | o formă neîncărcată (adresa 0) rămâne pe programul de azi (nu e refuzată); o adresă v9 nealiniată și v9 fără `v8` sunt refuzate înainte de trimis; prin RAM (`via_ram_attn14`) aceleași alegeri | 90 % |
| Y6 | placa, DEDUS (doar după X4 / X5) | dacă X5 iese (27–31 TFLOP/s pe qkv / dX / dW), pasul lot 6 ≈ X6 (96–105 ms); dacă X5 iese sub v8n la 64 KiB (1 / 2 blocuri pe SM), v9 se leagă doar pe formele unde proba îl arată mai rapid (`V9Programs` cu restul pe 0) | 35 % |

Ce ar însemna un ratat: Y1 ratat = am stricat calea de azi (se repară înainte de orice altceva); Y2 ratat = modelul pe procesor al
lui v9 sau QMD-ul nu e ce credeam (X3 era doar pe seturi separate); Y3 cu lansări rămase pe v8n = o formă #513 pe care n-am socotit-o.

## 3. Rezultatul (SIMULARE, sesiunea 297)

Testul: T314 = `crates/nvidia-ga104/tests/sim_c168_p3_v9_in_pas.rs` (4 teste, toate trec).

| # | Rezultat | Stare |
|---|---|---|
| Y1 | `v9 = None` și `V9Programs` cu toate 0 = `pack_mixed_fast_attn13` octet cu octet pe #513 lot 2 și lot 6 (zona, QMD-urile, alegerile); prin RAM = `via_ram_attn13` octet cu octet | **CONFIRMAT** (SIMULARE) |
| Y2 | modelul mic, 5 pași P5a–P5d: pierderile, gradientul pasului 1, greutățile **bit cu bit** cu și fără v9, pe toate 4 vitezele; aceleași 82 de lansări. Folosite: os-500 → 2 v9n (nt 1 / tn 1), 17 v7; „v8” și „v8 + v8r” → 18 v9 (nn 6 / nt 3 / tn 9); „v8n” → 18 v9n (nn 6 / nt 3 / tn 9) — **toate cele 6 programe au rulat** în pas | **CONFIRMAT** (SIMULARE) |
| Y3 | #513 lot 6 (412 lansări în listă, fără cele 7 copieri ale lotului): **toate cele 86 `mm_tc_v8n` → `mm_tc_v9n`** (nn 36 / nt 13 / tn 37); cele 13 v7 și cele 36 de cozi neschimbate; cbuf-urile identice; QMD-ul fiecăreia = adresa, registrele (168 / 160 / 160), blocul (128) și grila programului v9n | **CONFIRMAT** (SIMULARE) |
| Y4 | #513 lot 2: cele 50 `mm_tc_v8n` → v9n (nt 13 / tn 37); cele 49 v7 rămân. Azi (vitezele os-500, P5d) nicio lansare #513 nu merge pe v8 / v8r, deci **programele v9 de 128×128 nu sunt folosite în #513** — doar v9n contează | **CONFIRMAT** (SIMULARE) |
| Y5 | cu un singur program încărcat, doar produsele formei lui se mută (lot 6: n_nn 36, n_nt 13, n_tn 37, celelalte 0), restul rămân pe v8n; adresă nealiniată și v9 fără `v8` refuzate înainte de trimis; prin RAM aceleași alegeri | **CONFIRMAT** (SIMULARE) |
| Y6 | cere proba `--mm-tc-v9` (X4 / X5) și apoi rândul în pas | NOT TESTED (placa) |

Aflat, cinstit: (1) În #513 contează doar v9n, adică programele care la treapta de 64 KiB au **2 blocuri pe SM** (v8n are 3). Dacă
proba arată v9n mai lent ca v8n la 64 KiB, motivul probabil e ocuparea, iar leacul e treapta de 100 KiB (nou pentru placă, de propus
separat), nu codul de alegere. (2) Simulatorul folosește pentru v9 același model de calcul ca pentru `mm_tc`; „aceiași biți pe placă”
se vede doar în proba X4 și apoi în oracolul lot 2. (3) Forma `_nn` (dX, 36 la lot 6) are cele mai multe instrucțiuni întregi (6,4 pe
`hmma`, X1); dacă proba o arată mai lentă ca v8n, OS-ul poate încărca doar `n_nt` și `n_tn` (`V9Programs` cu `n_nn = 0`) — S3 arată că
atunci dX-urile rămân pe v8n.

Nota pentru OS: `integration/cyber-universe/C-168_P3i_v9-in-pas.md`. **Rândul în pas se leagă doar după proba `--mm-tc-v9`.**
