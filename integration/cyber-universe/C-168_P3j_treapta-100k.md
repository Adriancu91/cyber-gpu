# C-168 p.3 — proba `mm_tc_v9` la treapta de 100 KiB a memoriei comune (gata pentru probă, testat doar în SIMULARE)

Sesiunea Cyber-GPU 299, 29 nov 2026, în cloud, fără placă. De ce: os-517 a arătat `mm_tc_v9` **corect (X4, 6 / 6 programe) dar mai
lent** decât v8n / v8r (×0,80–0,89, X5 RATAT) — comparația și socotelile: `docs/C-168_OS517_V9.md`. Bănuiala (DEDUS): la 64 KiB
toate programele v9 au doar 8 grupuri de 32 de fire pe SM (v8n 12, v8r 16). Propunerea și predicțiile (scrise înainte de os-517):
`docs/C-168_P3_V9_TREAPTA_100K.md` (Z1–Z7). Testele: `qmd::tests::ga10x_steps_z1`, `mm_tc_v9::tests::occupancy_at_100_kib_z2`,
T315 (`crates/nvidia-ga104/tests/sim_c168_v9_os517_100k.rs`).

## Mai întâi: ce NU se rulează
- Rândul `--pas-v9` din nota P3i (v9 legat în pas la 64 KiB): **nu**, ar încetini pasul (X5 / Y6). Pasul rămâne pe v8n / v8r.

## Ce e nou în crate (doar adăugări; nimic vechi schimbat)
- `nvidia_ga104::qmd::SM_CONFIG_STEP_100K` (= 102 400), `SM_CONFIG_STEPS_GA10X` (8/16/32/64/100 KiB), `sm_config_units_ga10x`.
- `ComputeQmd::encode_with_sm_config_ga10x(&shared, step)` / `to_bytes_with_sm_config_ga10x`: la 8–64 KiB **aceiași octeți** ca
  `to_bytes_with_sm_config`; la 100 KiB, `MIN = TARGET = MAX = 26` (0x1a, valoarea pe care tinygrad o scrie pe RTX 30xx — citită doar
  ca specificație). `to_bytes_with_sm_config` rămâne cum era (refuză 100 KiB).
- `gpu_sim` refuză orice treaptă în afara 3/5/9/17/25/26.

## Ce cerem OS-ului (când are placa)
1. Proba ca la os-517, aceleași seturi (qkv-513 → `_nt`, qkv-513-dx → `_nn`, qkv-513-dw → `_tn`), **în același ciclu**:
   - `mm_tc_v8n`, `mm_tc_v8r` și cele 6 `mm_tc_v9*` la **@64k** (ca azi, martorul), și
   - **aceleași 8 programe la @100k**: QMD-ul făcut cu `to_bytes_with_sm_config_ga10x(&program.shared(), qmd::SM_CONFIG_STEP_100K)`
     în loc de `to_bytes_with_sm_config(&…, 64 << 10)`; tot restul (registrele fiecărui program, grila, blocul, cbuf) neschimbat.
   Rândul propus: `test-placa --tablou-viteza --viteza-1800 --mm-tc --mm-tc-v8 --mm-tc-v8r --mm-tc-v9 --mm-tc-64k --mm-tc-100k
   --mm-tc-dxdw --mm-tc-doar-64k` (cu `--mm-tc-100k` = opțiunea nouă, oprită implicit; dacă trece de 1 800 s, în două rânduri).
   **Vă rugăm să scrieți în jurnal timpul median pe fiecare set și pentru dX / dW**, nu doar pentru qkv (la os-517 dX a venit doar
   din raportul de pe stick, iar `_tn` / `v9n_nn` fără timp).
2. **Așteptat (scris înainte de placă):**
   - **Z4 (85 %):** placa primește `26 / 26 / 26` fără eroare și fără blocaj de canal; **aceiași biți** ca la 64 KiB pe toate seturile.
     Dacă o lansare la 100 KiB dă eroare sau se blochează: oprit, raport, nu se reîncearcă (înseamnă că GA104 nu ia valoarea 26 așa).
   - **Z5 (40 %):** v9n la 100 KiB **−10…−25 %** din timpul de la 64 KiB (os-517: v9n_nt 1,135 ms → 0,85–1,02 ms). Sub −3 % =
     ocuparea nu era frâna. v9_nt / v9_tn trec și ele de la 8 la 16 grupuri pe SM: tot câștig așteptat (fără cifră nouă).
   - **Martorii:** v9_nn (1 bloc pe SM și la 100 KiB, din registre) și v8n / v8r (aceleași blocuri la ambele trepte) — dacă se schimbă
     cu mai mult de ±3 %, diferența vine din L1 (28 KiB în loc de 64 KiB), nu din ocupare (Z6).
3. În pas **nu** se pune nimic încă; legarea o pregătim noi după cifre (pasul cu o singură treaptă pe tot pasul, Z6 / Z7).

## Ce e nou pentru placă
**O singură valoare nouă** (26) în trei câmpuri ale QMD-ului pe care le scriem deja la fiecare lansare. Nicio scriere în registrele
plăcii, niciun firmware, niciun program nou (aceleași 6 programe v9 de la os-517 și v8n / v8r). Nicio schimbare incompatibilă.
