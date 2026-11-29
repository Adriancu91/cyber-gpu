# C-168 p.3 — P3p: `_nt` lat după umplere + dW (`_tn`) după regula veche (testat doar în SIMULARE)

Sesiunea Cyber-GPU 307, 29 nov 2026, în cloud, fără placă. Răspunde cererii centrului de comandă din 29 nov 18:20 (os-526: „dacă
lățirea qkv `_nt` (13) strică ce câștigă dW”). Comparația os-526 și predicțiile V1–V5 (scrise înainte de cod): `docs/C-157_OS526_P3O.md`.
Testele: T321 (`crates/nvidia-ga104/tests/sim_c168_p3_treapta_pe_lansare.rs`). **Înlocuiește P3o** (care se oprește).

## Ce a arătat os-526, pe scurt
- P3o lot 6: 109 888 µs, cu **+0,86 ms mai lent** decât P3n (109 029, recordul). Lot 2 = oracolul.
- Lățirea qkv `_nt` (13 late) **nu strică**: câștigă −0,25 ms. Ce strică e dW-ul lat pe cele 36 de straturi: `v9_tn` lat e în pas cu
  **~4 % mai lent** decât `v9n_tn` îngust (+0,98 ms). Regula „după umplere” pentru `_tn` (măsurată pe o singură formă, k = 6 144) nu
  ține în pas, la k = 3 072.

## Ce e nou în crate (doar adăugări; nimic vechi schimbat)
- `train_step::pack_mixed_fast_attn14_tiered_nt_filled`, `batch_ram::pack_mixed_fast_via_ram_attn14_tiered_nt_filled`.
- Au **exact parametrii** variantelor `_tiered_filled` / `_tiered_wide` (același `V9TierWide`). Schimbarea în OS e un nume de funcție.
- Ce fac: `_nt` cu regula după umplere (ca P3o: 13 `mm_tc_v9_nt`), `_tn` cu regula veche a valurilor întregi (ca P3n: doar capul pe
  `mm_tc_v9_tn`, 36 pe `mm_tc_v9n_tn`). Testat (SIMULARE / CALCUL, T321): QMD cu QMD = P3o pe `_nt` și P3n pe `_tn`; aceeași mască
  a treptei; modelul mic = aceiași biți ca la 64 KiB.

## Ce cerem OS-ului (când are placa)
1. În pasul mixt rapid (#513), opțiune nouă oprită implicit, de ex. `--pas-v9-nt-plin`: `pack_mixed_fast_attn14_tiered_nt_filled`
   (cu `--lot-prin-ram`: `batch_ram::pack_mixed_fast_via_ram_attn14_tiered_nt_filled`) cu
   `V9TierWide { step: V9Step::PerLaunch, wide_nt: true, wide_tn: true }` și aceleași programe v9 ca la `--pas-dw-lat` / `--pas-v9-plin`.
2. Rândul propus: lot 2 (oracolul), apoi lot 6 P3p și martorul **P3n** (`--pas-dw-lat`) **în aceeași pornire**; niciunul ca rândul 2
   (E10).
3. **Așteptat (scris înainte):** V4 lot 2 = oracolul ACELEAȘI NUMERE (90 %); V5 lot 6 față de P3n **−0,1…−0,4 ms** (50 %), pasul
   ~108,6–108,9 ms. Câștigul e mic: dacă placa are rânduri mai importante (C-169 I2), P3p poate aștepta.
4. **P3o (`--pas-v9-plin`) nu mai trebuie rulat.**

## Ce e nou pentru placă
Nimic nou ca program sau valoare: `mm_tc_v9_nt`, `mm_tc_v9_tn`, `mm_tc_v9n_tn` au rulat deja în pas (os-525, os-526). Nou e doar
împărțirea: 13 lansări `_nt` late (ca P3o) + 1 `_tn` lat (ca P3n). Nicio scriere în registrele plăcii, niciun firmware, nicio
schimbare incompatibilă.
