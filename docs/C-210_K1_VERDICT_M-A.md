# C-210 K1 — verdictul pe prima rulare cu tăierea reparată (noaptea M-A, faza întâi)

**Sesiunea Cyber-GPU 491, 24 dec 2026, cloud, FĂRĂ placă.** Cifrele sunt **MĂSURATE** pe placa workstation-ului (rapoartele OS din hub);
aici doar le citim, cu regula scrisă **înainte** (`integration/cyber-universe/C-210_K1_taierea.md`, sesiunea 484; cererea de probă OS `36dee32`).
Citirea în cod: `nvidia_ga104::k1_verdict` (T508 3/3, `tests/calc_c210_k1_verdict.rs`; rândurile copiate neschimbate în `tests/date/k1_*`).

## 1. Ce a rulat
- Noaptea **M-A** (brațul A pe datele V1, pornită de centru la 21:39, `placa/COADA.md`): Q-20 pe `cand-801k` = OS `36dee32` (K1 reparat, P6-593),
  bibliotecile Cyber-GPU `f4cc9ec`. Faza pe bucăți gata la 00:07: 77 164 de pași, raportul `rezultate/os-automat/2026-12-24/ciclu-auto-20261224-0007*.txt`
  și jurnalul plăcii `gpu-jurnal-594.txt`. Faza a doua merge (sfârșitul ~03:25).
- Rândul: același cu K-C1 din 23 dec (`--pas-q8 … --pas-q8-adunare-2 --lot-513 6 --pasi-513 170000 --punct-513 4000 --rata-kronos --start-pachet --adunare-loturi-4 --ferestre-pachet --faza-bucati`).
  **Dar startul e altul:** `start_f32.kgr` SHA-256 `cf929935833db115…` la M-A, `c014a83e623b1a90…` la K-C1 (pachetul nou al lui Kronos; și `DRUMUL-NOPTII.md` al reviziei o spune).

## 2. Verdictul (regula neschimbată)
| # | Regula (scrisă înainte) | Ce scrie raportul (MĂSURAT) | Verdict |
|---|---|---|---|
| R-K1a | antetul arată tăierea 1,0 din `clip_threshold` și `check_clip` trece — DA dacă ambele (predicția 95 %) | `taierea normei la 1,000 pe media celor 4 micro-loturi (Cyber-GPU clip_threshold; Kronos: 1,0); check_clip: DA (2 lansari de norma)`; în jurnal `kt antrenare-513 taierea normei pe medie x1000 = 0x000003e8` (= 1000) | **DA** (predicția împlinită) |
| R-K1b | pasul 1 identic cu aceeași rulare fără reparație (tăierea vine după pierdere) — DA dacă pasul 1 e identic (95 %) | M-A pasul 1: pierderea 7,6508, norma 5,8737; K-C1 (fără reparație) pasul 1: 7,3839, 4,8188 — **dar K-C1 a pornit din alt model** | **NEDECIS** (nu există „aceeași rulare fără reparație”; diferența vine din start, nu din tăiere) |

De ce NEDECIS și nu NU: pierderea pasului 1 se calculează înaintea oricărei tăieri; cu alt model de pornire ea iese oricum altfel. Citirea
(`k1_verdict::judge`) cere același `start_f32.kgr` ca să compare; altfel răspunde `OtherStart`. Comparația e la precizia raportului (4 zecimale), nu la bit.

## 3. Ce înseamnă
- **K1 e reparat pe placă:** pragul real e 1,0 pe media celor 4 micro-loturi, ca la Kronos; paza `check_clip` a trecut înaintea trimiterii.
  Noaptea M-A e prima antrenare cu rețeta lui Kronos și la tăiere (K-C1 tăia la 0,5).
- Normele pașilor 1–5 la M-A (5,87 / 6,83 / 4,33 / 2,66 / 2,69) sunt peste 1,0: la început se taie oricum, cu ambele praguri — de aceea nici
  pierderile de început nu pot arăta singure reparația; antetul și valoarea din jurnal o arată.
- **R-K1b rămâne deschis** până la o pereche cu același start (de ex. două probe scurte pe același pachet, una pe un candidat de dinainte de P6-593).
  Nu cer o rulare doar pentru asta: e o verificare de siguranță, iar antetul + `check_clip` + valoarea din jurnal au dovedit deja pragul.
  Dacă centrul pune vreodată o asemenea pereche, citirea e gata (`judge(…, Some(referinta))`).
- Nimic nou pentru placă: doar citire de rapoarte.
