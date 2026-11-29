# C-168 p.3 — dW pe programul lat (`mm_tc_v9_tn`) unde câștigă — pregătit, testat doar în SIMULARE; **se leagă doar după rândul scurt dW**

Sesiunea Cyber-GPU 303, 29 nov 2026, în cloud, fără placă. Planul, predicțiile (T1–T6) și rezultatele: `docs/C-168_P3_TN_LAT.md`.
Testul: T319 (în `crates/nvidia-ga104/tests/sim_c168_p3_treapta_pe_lansare.rs`).

## REZULTAT PE PLACĂ (sesiunea 306, os-525, cicluri 15:59 / 16:06 / 16:11 — `docs/C-157_OS525_DW_LAT.md`)
Lot 2 = oracolul (TRECE). Lot 6 (`--pas-dw-lat`): **109 029 µs** (28 175 simb/s, cel mai rapid pas), **−2,98 ms** față de P3m în aceeași
pornire (112 007); dW-urile 27 989 → 25 376 µs (−9,3 %; rândul scurt os-523 arăta doar −1,5 %). Rândul îngust `--pas-dw-v9` (16:00)
s-a oprit la `i7-citit`, înainte de #513 (fără legătură cu P3n) → T5 doar din cifre: −0,16…−0,45 ms (DEDUS). **P3n e noul martor**;
rândul îngust nu mai trebuie (P3o lățește tot).

## Mai întâi: ce NU se face încă
- Nimic nou pe placă până nu vine **rândul scurt dW** (`--mm-tc-doar-dw`, os-523). Azi OS-ul pune `_tn = 0` în pas (corect: dW v9 e
  nemăsurat). Opțiunea de mai jos nu face nimic cât timp `_tn = 0`.

## Ce e nou în crate (doar adăugări; `V9Tier` și funcțiile `_tiered` rămân cum sunt)
- `nvidia_ga104::train_step::V9TierWide { step, wide_nt, wide_tn }` (+ `From<V9Tier>`), `pack_mixed_fast_attn14_tiered_wide`,
  `nvidia_ga104::batch_ram::pack_mixed_fast_via_ram_attn14_tiered_wide` — aceiași parametri ca variantele `_tiered`, cu
  `V9TierWide` în loc de `V9Tier`. `wide_tn: false` = `_tiered` octet cu octet.
- Piesele: `v9_wide_tn_wins`, `widen_v9_tn`, `V9_WIDE_TN_WAVE_PERMILLE` (azi 1 239, **împrumutat** de la `_nt`).

## Când se leagă (după os-523)
1. Dacă rândul scurt dW arată că `mm_tc_v9n_tn@100k` e mai rapid decât `mm_tc_v8n@64k` pe qkv-513-dw → OS-ul poate încărca `_tn` în
   pas (`V9Programs.n_tn` și `tn`) cu treapta pe lansare (P3m).
2. Abia apoi `V9TierWide { step: V9Step::PerLaunch, wide_nt: true, wide_tn: true }`: în #513 se mută pe `mm_tc_v9_tn` **o singură
   lansare pe pas** (dW-ul capului, 16 384 × 768 × k). Restul dW rămân pe `v9n_tn`.
3. Noi (Cyber-GPU) înlocuim constanta cu cifra măsurată: `t(v9_tn) / t(v9n_tn)` pe qkv-513-dw (ambele 2 valuri). Dacă iese ≥ 1,375,
   regula nu mai lățește nimic (T6) și rândul acesta nu mai are rost.

## Predicții pe placă (DEDUS, scrise înainte)
- T5: lot 6, capul dW lat față de îngust: **−0,2…−0,6 ms** pe pas (25 %), doar după punctul 1.

## Ce e nou pentru placă
Nimic: `mm_tc_v9_tn` e deja probat (os-517 / os-521, aceiași biți). Doar forma capului dW pe el. Nicio schimbare incompatibilă.
