# C-168 p.3 P3i — `mm_tc_v9` legat în pas (alegerea pe formă; gata, testat doar în SIMULARE)

Sesiunea Cyber-GPU 297, 28 nov 2026, în cloud, fără placă. Planul și predicțiile Y1–Y6: `docs/C-168_P3_V9_IN_PAS.md` (scrise
înainte de cod). Testul: T314 (`crates/nvidia-ga104/tests/sim_c168_p3_v9_in_pas.rs`, SIMULARE).

## ATENȚIE: întâi proba
**Nu legați rândul de mai jos până nu trece proba `--mm-tc-v9`** (nota `C-168_P3h_mm-tc-v9.md`: X4 aceiași biți ca `mm_tc`, X5 viteza).
Codul de aici e pregătit ca să nu mai fie de așteptat o sesiune după probă.

## Ce e (Rust, doar adăugări)
- `train_step::V9Programs { nn, nt, tn, n_nn, n_nt, n_tn }`: adresele celor 6 programe din `mm_tc_v9::PROGRAMS` (aliniate la 256;
  **0 = forma aceea neîncărcată, produsele ei rămân pe programul de azi**). `V9Programs::all()`, `V9Programs::va(pick)`.
- `train_step::TcPick::{V9Nn, V9Nt, V9Tn, V9nNn, V9nNt, V9nTn}` (numele = numele programelor) și `train_step::v9_program(pick)`.
- `train_step::pack_mixed_fast_attn14` și `batch_ram::pack_mixed_fast_via_ram_attn14` = variantele `attn13` cu încă un argument,
  **`v9: Option<V9Programs>`**, pus după `res_fwd`. **`None` = exact `attn13`, octet cu octet** (și `attn13` e acum învelișul lui
  `attn14` cu `None`; nimic nu se schimbă pentru un OS care nu-l folosește).
- Regula: un produs simplu pe care regula valurilor îl dă lui v8 / v8r merge pe v9 (128×128), unul dat lui v8n pe v9n (128×64),
  varianta după biții TA / TB, dacă programul e încărcat și `mm_tc_v9::fits` spune da. Produsele pe v7 și cozile `_gelu` / `_geluf` /
  `_res` / `_pf` nu se ating. QMD: registrele programului (`Program::registers`, **diferite pe formă: 168 / 160 / 160 la v9n**),
  blocul (`Program::block`), grila (`Program::grid`), memoria comună (`Program::shared`), același cbuf ca `mm_tc`.
- Refuzat înainte de trimis: o adresă v9 nealiniată; `v9` fără `v8`.

## Ce cerem OS-ului (după proba `--mm-tc-v9`)
1. O opțiune nouă, de ex. `--pas-v9`, peste rândul de azi (os-516 cu `--pas-coada-pf`, sau os-515): încărcați programele v9n
   (SHA-256 în nota P3h) și împachetați cu `pack_mixed_fast_attn14` / `pack_mixed_fast_via_ram_attn14` cu `v9 = Some(V9Programs{..})`.
   La #513 ajung doar cele 3 programe **v9n** (`n_nn`, `n_nt`, `n_tn`); cele de 128×128 nu sunt alese azi (0 lansări v8 / v8r), pot
   rămâne 0. `fast_picks_text` / rândul alegerilor să numere și cele 6 nume noi.
2. Dacă proba arată că o formă e mai lentă ca v8n (de exemplu `_nn` = dX), lăsați-i adresa 0: produsele ei rămân pe v8n.
3. **Întâi lot 2 cu oracolul** (50 de lansări mutate: nt 13 / tn 37), apoi lot 6 (86 mutate: nn 36 / nt 13 / tn 37).

## Așteptat (scris înainte, SIMULARE + DEDUS)
- Y3 / Y4 (SIMULARE, confirmate aici): lot 6 toate cele 86 `mm_tc_v8n` → v9n; lot 2 cele 50 → v9n; v7 neschimbat; aceeași listă.
- Oracolul lot 2: aceleași numere.
- Y6 (placa, DEDUS, 35 %): dacă X5 iese (27–31 TFLOP/s), pasul lot 6 ~96–105 ms (azi 117,4). Dacă v9n iese sub v8n la 64 KiB,
  cauza probabilă e ocuparea (2 blocuri pe SM în loc de 3) — atunci propunem separat treapta de 100 KiB.

## Ce e nou pentru placă
Doar folosirea programelor v9n în pas (după ce au rulat în probă). Nicio scriere în registre, niciun firmware, nicio schimbare la
programele vechi. Nicio schimbare incompatibilă (doar adăugări).
