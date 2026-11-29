# C-168 p.3 — treapta pe lansare: 100 KiB doar pe lansările v9 (+ capul pe `v9_nt` lat) — pregătit, testat doar în SIMULARE

Sesiunea Cyber-GPU 302, 29 nov 2026, în cloud, fără placă. Planul, predicțiile (W1–W8) și rezultatele:
`docs/C-168_P3_TREAPTA_PE_LANSARE.md`. Testul: T318 (`crates/nvidia-ga104/tests/sim_c168_p3_treapta_pe_lansare.rs`).

## REZULTAT PE PLACĂ (sesiunea 305, os-524, cicluri 14:39 / 14:44 / 14:51 — `docs/C-157_OS524_P3M.md`)
Lot 2 = oracolul (TRECE). Lot 6: **111 795 µs** (27 478 simb/s), **−3,33 ms** față de P3k în aceeași pornire (115 123). Programele
care nu sunt v9 s-au întors exact la timpii de la 64 KiB (±0,2 %) → schimbarea treptei între lansări nu costă nimic. Capul lat: −0,36 ms.
W7 / W8 RATATE în sus (câștig mai mare). **P3m e noul martor**; rândul `--pas-treapta-ingust` nu mai trebuie (14:46 s-a oprit la
`i7-citit`, înainte de #513, fără legătură cu P3m; despărțirea cap / treaptă e făcută din profil).

## ACTUALIZARE (sesiunea 302, după P3k pe placă — `docs/C-168_P3K_PAS_100K_PLACA.md`)
P3k a rulat (cicluri 10:04 / 10:09): lot 2 = oracolul (aceleași numere), lot 6 **114 940 µs** (−0,96 ms față de 64 KiB). Profilul pe
programe arată că v9 a câștigat ~3,2 ms, dar **lansările care nu sunt v9 au pierdut ~2,0 ms** la 100 KiB (cozile `_res` / `geluf` pe
`TB` +6…9 %, `gelu` +3 %, atenția 0 +4 %, `ln_fwd` +7 %). Exact asta repară rândul de mai jos → **P3k e făcut, rândul P3m se poate rula.**
Cu setul de programe al OS-ului (`v9n_nn`, `v9n_nt`; fără `_tn`) la lot 6 sunt 49 de lansări v9 la 26 (cu `nt` lat încărcat, capul trece
pe `mm_tc_v9_nt`). Martorul: P3k (`Whole`) în același ciclu.

## Ordinea (important)
1. **Întâi pasul P3k** (nota `C-168_P3k_pas-la-100k.md`: tot pasul la 100 KiB, lot 2 cu oracolul, apoi lot 6 lângă pasul la 64 KiB).
2. Abia după P3k, **în același ciclu**: rândul de mai jos (lot 2 cu oracolul, apoi lot 6), ca să avem trei cifre una lângă alta:
   64 KiB / tot pasul la 100 KiB / doar v9 la 100 KiB.

## De ce
os-521: la 100 KiB v9 câștigă (−16…−27 %), dar v8n / v8r pe formele cu B transpus pierd ~9 % (L1 mai mic). În pasul #513 lot 6
sunt 36 de cozi v8n pe asemenea forme (`fc+gelu`, `out+rez`, `proj+rez`). Cu treapta pe lansare ele rămân la 64 KiB.

## Ce e nou în crate (doar adăugări; nimic vechi schimbat)
- `nvidia_ga104::train_step::pack_mixed_fast_attn14_tiered(…, tier, zone_va)` — aceiași parametri ca `pack_mixed_fast_attn14`,
  dar în loc de `step_bytes` ia `tier: V9Tier { step, wide_nt }`:
  - `V9Tier { step: V9Step::PerLaunch, wide_nt: false }` — doar lansările v9 la 100 KiB, restul la 64 KiB;
  - `V9Tier { step: V9Step::PerLaunch, wide_nt: true }` — la fel + produsele `_nt` unde regula valurilor câștigă (în #513: doar
    capul, 3 072 × 16 384 × 768 la lot 6) pe `mm_tc_v9_nt` (programul lat, deja probat pe placă în os-517 / os-521);
  - `V9Tier { step: V9Step::Whole, wide_nt: false }` = `pack_mixed_fast_attn14_ga10x(…, Some(100 KiB), …)` octet cu octet.
- `nvidia_ga104::batch_ram::pack_mixed_fast_via_ram_attn14_tiered(…, tier, copy_va, zone_va, v)` — la fel pentru drumul prin RAM
  (copiile rămân la 64 KiB în `PerLaunch`).
- Piesele: `lift_qmds_to_sm_step_100k`, `v9_lift_mask`, `v9_wide_nt_wins`, `widen_v9_nt`, `V9Step`, `V9Tier`.

## Rândul (după P3k)
Același pas ca P3k, cu zona făcută de `pack_mixed_fast_via_ram_attn14_tiered(…, V9Tier { step: V9Step::PerLaunch, wide_nt: true }, …)`.
Dacă se poate, și varianta cu `wide_nt: false` (despart câștigul capului lat de câștigul treptei pe lansare).

## Predicții (scrise înainte de cod, DEDUS)
- W7: lot 6, pe lansare față de tot pasul la 100 KiB: **−0,5…−2 ms** pe pas (30 %). Necunoscut: cât costă pe placă cele 124 de
  schimbări de treaptă între lansări vecine — dacă e mult, poate ieși **mai lent** (atunci rămânem la P3k).
- W8: capul lat: **−0,1…−0,3 ms** pe pas (30 %).
- Lot 2: aceleași numere ca oracolul (biții în SIMULARE sunt identici cu 64 KiB și cu tot pasul la 100 KiB).

## Ce e nou pentru placă
Doar **alternarea** valorilor 17 / 26 (deja probate fiecare) între lansări vecine ale aceluiași pas, și `mm_tc_v9_nt` pe forma capului
(program deja probat pe placă, aceiași biți ca `mm_tc`). Nicio scriere în registrele plăcii, niciun firmware, niciun program nou.
Nicio schimbare incompatibilă.
