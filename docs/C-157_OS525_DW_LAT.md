# C-157 p.2 / C-168 p.3 — os-525 pe placă: dW pe v9 în pas (P3n, `--pas-dw-lat`) comparat cu martorul P3m (sesiunea 306, 29 nov 2026)

Sursa: `Cyber-hub/rezultate/os-automat/2026-11-29/ciclu-auto-20261129-1559.txt` (lot 2, `--pas-dw-lat`, testul 1 al pornirii),
`…-1600.txt` (lot 6, `--pas-dw-v9`, testul 2 — **n-a rulat**, §4), `…-1606.txt` (lot 6, `--pas-dw-lat`, testul 3) și martorul P3m în
aceeași pornire `…-1611.txt` (lot 6, `--pas-treapta`, testul 4). OS commit `e719fa5` (cyber-gpu `408c69c`). Toate peste P5e
(`--pas-coada-pf --pas-rezidual-inainte-lipit`) + `--pas-v9 --pas-100k --pas-treapta`. Cifrele sunt MĂSURATE (mediana pe 10 pași,
profilul pe programe al OS-ului); diferențele sunt CALCUL; explicațiile DEDUS. Predicțiile: T5 (nota `C-168_P3n_dw-lat.md`, sesiunea
303) și U5 / U6 (nota `C-168_P3o_dw-dupa-umplere.md`, sesiunea 304), scrise înainte.

Ce a rulat OS-ul: **P3n** (`V9TierWide { step: PerLaunch, wide_nt: true, wide_tn: true }`, regula veche → doar dW-ul capului lat;
celelalte 36 de dW pe `mm_tc_v9n_tn`). **P3o** (`_filled`, toate late) încă n-a rulat.

## 1. Ce a dat placa
- **Lot 6, dW pe v9 (capul lat):** **109 029 µs** = **28 175 simb/s** — cel mai rapid pas măsurat până acum (Windows / PyTorch
  ~39 300 → 72 %). Martorul P3m din aceeași pornire: 112 007 µs (la 14:44: 111 795). **−2 978 µs (−2,7 %)** față de martor. Pasul
  întreg (cu lotul prin RAM): 108 850 µs = 28 222 simb/s.
- Pierderile la lot 6: identice cifră cu cifră cu martorul (9,8716 9,8592 9,8780 …). „NU TRECE” e cel cunoscut (date sintetice,
  lr 1e-3, pierderea crește — la fel la martor).
- **Lot 2:** oracolul pasului mixt **ACELEAȘI NUMERE** (pașii 1–6, pierderea 6,3e-6, norma 6,4e-5) → **TRECE**. Timpul 46 844 µs
  (P3k la 10:04: 47 683) — altă pornire, doar orientativ.

## 2. Unde s-a dus timpul (lot 6, aceeași pornire: P3m testul 4 → P3n testul 3)

| Programe | P3m (dW pe `v8n` @64 KiB) | P3n (dW pe v9 @100 KiB) | Δ |
|---|---|---|---|
| dW, 36 straturi (qkv, fc, proj) | `mm_tc_v8n` (37 cu capul) 27 989 | `mm_tc_v9n_tn` (36) **22 230** | |
| dW-ul capului (16 384 × 768 × 3 072) | (în cele 37 de mai sus) | `mm_tc_v9_tn` lat (1) **3 146** | |
| **dW, total (37 lansări)** | **27 989** | **25 376** | **−2 613 (−9,3 %)** |
| restul programelor (toate celelalte) | | | ≈ −0,37…−0,44 ms (−0,5 %), împrăștiat pe toate |
| **Pasul** | 112 007 | **109 029** | **−2 978** |

Ceasul nucleului (mediana tabloului): P3n 1 950 MHz, P3m 1 920 MHz (+1,6 %); temperatura max 58 / 62 °C; motivul încetinirii 0x4
(plafonul de putere) la amândouă. DEDUS: restul de −0,4 ms (programe pe care P3n nu le atinge) vine din ceas; pe dW, dacă și ele ar
urma ceasul întreg, câștigul curat ar fi **−2,2…−2,6 ms**.

Pe flopi (CALCUL): cele 36 de dW = 478 GFLOP în 22,23 ms = **21,5 TFLOP/s**; capul lat = 77,3 GFLOP în 3,146 ms = **24,6 TFLOP/s**.

## 3. Verdictul
| # | Prezis (scris înainte) | Ieșit | Verdict |
|---|---|---|---|
| lot 2 = oracolul | aceleași numere | aceleași numere | **CONFIRMAT** (placa) |
| v9n_tn în pas (os-523, rândul scurt: −1,5 % față de v8n@64k) | dW cam −0,4 ms | **−2,61 ms (−9,3 %)** pe toate dW-urile | **mult peste** (vezi mai jos) |
| T5 (capul dW lat față de îngust: −0,2…−0,6 ms) | — | rândul îngust (`--pas-dw-v9`) n-a rulat; din cifre: **−0,16…−0,45 ms** (DEDUS) | NOT TESTED direct |
| U5 / U6 (P3o, toate late) | −1,5…−3 ms / −0,1…−0,4 ms față de `_tn = 0` | P3o n-a rulat; P3n singur dă deja −2,98 ms pe pas | NOT TESTED |

T5 din cifre (DEDUS): dacă capul ar fi pe `v9n_tn` cu raportul os-523 (0,951) → 3 308 µs (−0,16 ms); dacă ar merge cu viteza celor 36
(21,5 TFLOP/s) → ~3 600 µs (−0,45 ms). Intervalul cade în T5, dar e o socoteală, nu o măsurătoare.

De ce câștigul din pas e mult mai mare decât rândul scurt (DEDUS, nesigur): (1) în pas k = 3 072 (lot 6), în rândul scurt k = 6 144;
(2) în pas, `v8n` @64 KiB plătea și coada `TB` pe L1 cu vecinii; (3) cele 37 de lansări `v8n` din P3m includeau capul, pe care v8n îl
făcea probabil mai încet (formă cu 16 384 de rânduri). Nu pot despărți (3) fără rândul îngust.

## 4. Rândul care n-a rulat (`--pas-dw-v9`, 16:00, testul 2)
Lanțul s-a oprit la `i7-citit` („argument invalid: I7: Booter ref uzat sau GSP RISC-V oprit”), după resetul din interior (FLR: Bus
Master oprit, FLR, configurația rescrisă, WPR2 coborât — toate ok), în pornirea plăcii, înainte de #513. La fel ca la 14:46 (testul 3
al pornirii de atunci). Nu ține de P3n (aceeași listă de pornire la toate testele).
- **Frecvența (MĂSURAT, din rapoarte):** 2 din 15 teste azi, 0 din 72 în 25–28 nov. Ambele după un test pe placă în aceeași pornire,
  ambele cu resetul din interior, nu cu „gpu recupereaza”.
- **Tiparul (centrul de comandă, 16:40; MĂSURAT):** în ambele porniri (os-524, os-525) a picat **rândul de imediat după lot 2**
  (jurnal identic, 116 368 octeți), iar rândurile următoare au mers. Cercetarea e la OS (cererea E10); din partea noastră, ce arată
  jurnalul 243: pașii resetului FLR (C-151, codul nostru) au trecut toți, I6 (FWSEC, WPR2) a trecut, iar Booter-ul n-a lăsat
  răspunsul în cutia lui (0 / 0) — deci GSP-ul n-a pornit, nu resetul a căzut. DEDUS, nesigur: starea lăsată de rândul lot 2 (cu
  „gpu recupereaza”) nu e curățată complet de FLR pentru Booter.
- Ce propun (fără nimic nou pe placă): rândul de umplutură după lot 2 (cum a hotărât deja centrul) sau `gpu recupereaza` pe rândul
  2. Nu reîncercăm noi nimic și nu schimbăm resetul fără o probă.

## 5. Ce tai și ce urmează
- **P3n devine martorul nou** pentru dW: lot 6 109 029 µs. P3m nu mai trebuie rulat ca martor după P3o.
- **Rândul `--pas-dw-v9` (îngust) se poate tăia**: singurul lucru pe care îl mai spune e T5 (−0,16…−0,45 ms), iar P3o îl
  înlocuiește oricum (lățește tot).
- **Predicție nouă pentru P3o față de P3n (scrisă înainte, DEDUS, 30 %):** cele 36 de dW `v9n_tn` → `v9_tn` lat, cu raportul os-523
  (0,951): **−0,9…−1,3 ms**; plus cele 12 qkv `_nt` late (U6): **−0,1…−0,4 ms**; împreună **−0,6…−1,5 ms** pe pasul lot 6 (dacă
  câștigul din pas e iar mai mare decât rândul scurt, poate ieși peste). Pasul așteptat: ~107,5–108,4 ms = ~28 300–28 600 simb/s.
- Cerere OS: rândul P3o (`--pas-v9-plin` / `_filled`, nota P3o) cu martorul P3n (`--pas-dw-lat`) în **aceeași pornire**, niciunul
  ca testul 1.

## 6. Ce e nou pentru placă
Nimic: comparația nu cere niciun program nou și nicio scriere nouă. Nicio schimbare de cod în crate.
