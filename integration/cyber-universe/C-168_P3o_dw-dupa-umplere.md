# C-168 p.3 — dW pe v9 în pas + regula „după umplere” (P3o): totul v9 lat la 100 KiB (testat doar în SIMULARE)

Sesiunea Cyber-GPU 304, 29 nov 2026, în cloud, fără placă. Răspunde cererii centrului de comandă din 29 nov 13:05 (os-523: „v9_tn
în pas pe dW + treapta pe lansare din P3m”). Comparația os-523 și predicțiile (scrise înainte de cod): `docs/C-157_OS523.md`.
Testele: T320 (`crates/nvidia-ga104/tests/sim_c168_p3_treapta_pe_lansare.rs`). **Înlocuiește P3n** (regula veche pentru dW
lățea doar capul; pe placă, os-523 a arătat că lat câștigă și unde regula veche zicea „îngust”).

## ACTUALIZARE (sesiunea 306, după os-525 — `docs/C-157_OS525_DW_LAT.md`)
P3n a rulat pe placă: lot 6 **109 029 µs** (−2,98 ms față de P3m), lot 2 = oracolul. **Martorul pentru rândul acesta e acum P3n**
(`--pas-dw-lat`), nu `_tn = 0`. Predicție nouă (scrisă înainte, 30 %): P3o față de P3n **−0,6…−1,5 ms** pe pasul lot 6 (cele 36 de dW
pe `v9_tn` lat −0,9…−1,3 ms + cele 12 qkv `_nt` −0,1…−0,4 ms), adică ~28 300–28 600 simb/s. Rugăminte: P3o și P3n în aceeași pornire,
niciunul ca testul 1.

## Ce a arătat os-523, pe scurt
- dW @100k: `mm_tc_v9_tn` 1,371 ms (−6,4 % față de v8n@64k, −7,2 % față de v8n@100k) → v9 @100k e cel mai rapid pe toate trei
  formele (qkv, dX, dW).
- Programul lat câștigă și pe forme cu același număr de valuri. Timpul urmează lucrul făcut (un val pe jumătate gol costă cam
  jumătate), nu valurile întregi. Așa că în #513 regula nouă lățește **toate** lansările v9 înguste (`_nt` și `_tn`).
- Diagnosticul P3l: frâna rămasă e citirea operanzilor f32 din memoria plăcii, nu circuitele tensoriale (doc §1, punctele 5–9).

## Ce e nou în crate (doar adăugări; nimic vechi schimbat)
- `train_step::{V9_WIDE_TN_FILLED_PERMILLE (1 268, os-523), v9_wide_nt_wins_filled, v9_wide_tn_wins_filled, widen_v9_nt_filled,
  widen_v9_tn_filled, pack_mixed_fast_attn14_tiered_filled}`, `batch_ram::pack_mixed_fast_via_ram_attn14_tiered_filled`.
- Funcțiile `_tiered_filled` au **exact parametrii** variantelor `_tiered_wide` (același `V9TierWide`). Schimbarea în OS e un nume
  de funcție. `_tiered`, `_tiered_wide` și regulile vechi rămân neschimbate.

## Ce cerem OS-ului (când are placa)
1. În pasul mixt rapid (#513): încarcă și programele dW v9 (`V9Programs.tn` = `mm_tc_v9_tn`, `V9Programs.n_tn` = `mm_tc_v9n_tn`; după P3n, azi `_tn = 0` în pas),
   apoi `pack_mixed_fast_attn14_tiered_filled` (sau `batch_ram::pack_mixed_fast_via_ram_attn14_tiered_filled`) cu
   `V9TierWide { step: V9Step::PerLaunch, wide_nt: true, wide_tn: true }`. Opțiune nouă, oprită implicit, de ex. `--pas-v9-plin`.
2. Rândul propus (lot 6, cu martorul în același ciclu): pasul cu `_filled` + `PerLaunch`, față de același pas cu `_tn = 0` (ca azi)
   și treapta pe lansare (P3m). Dacă P3m n-a rulat încă, întâi el (nota `C-168_P3m_treapta-pe-lansare.md`), apoi rândul acesta.
3. **Verificarea:** lot 2 = oracolul (ACELEAȘI NUMERE), ca la os-522; toate seturile în fereastră.
4. **Așteptat (scris înainte):** U5 (30 %): **−1,5…−3 ms** pe pasul lot 6 din dW pe `v9_tn` lat (față de `_tn = 0`); U6 (30 %):
   −0,1…−0,4 ms din cele 12 qkv `_nt` lățite. Dacă iese mai puțin: cozile dW au altă formă (k = 3 072 în pas, 6 144 în probă) sau
   alternarea treptelor costă. Raportul, nu reîncercare.
5. Opțional, ca să verificăm regula pe altă formă: rândul scurt dW și pe forma `fc` (3 072 × 768 × 6 144). Regula nouă prezice
   `v9_tn` / `v9n_tn` ≈ 0,95 (lat −5 %); cea veche ar fi zis îngust.

## Ce e nou pentru placă
Nimic nou ca program sau valoare: `mm_tc_v9_tn` / `mm_tc_v9_nt` sunt deja probate (os-517, os-521, os-523, aceiași biți). Nou e doar
**unde** sunt folosite: 13 + 37 de lansări din #513 pe programele late, la treapta de 100 KiB. Nicio scriere în registrele plăcii,
niciun firmware, nicio schimbare incompatibilă.
