# C-168 p.3 — „treapta pe lansare” (100 KiB doar pe lansările v9) + v9_nt lat unde câștigă: planul și predicțiile

Sesiunea Cyber-GPU 302, 29 nov 2026, în cloud, fără placă. Tot ce e aici e **SIMULARE** (`gpu-sim`) sau CALCUL; nimic nu a rulat pe
placă. Pornește din `docs/C-168_OS521_100K.md` §3, punctele 3 și 4. Scris **înainte de cod**.

## 1. De ce

os-521 (placa) a arătat două lucruri:
- la 100 KiB, v9 câștigă (v9n −16…−21 %, v9_nt −27 %), dar **v8n / v8r pe formele `TB` (B transpus) pierd ~9 %** (L1 scade de la 64
  la 28 KiB);
- pe forma probei qkv-513 (6 144 × 2 304 × 768) programul **lat** `v9_nt` (128×128, 0,834 ms) bate pe cel îngust `v9n_nt` (0,897 ms).

Pasul #513 lot 6 (lista P5d + v8r + v9, numărată în explorare înainte de cod, ca în T316): 412 lansări, din care **86 v9n**
(36 `V9nNn`, 13 `V9nNt`, 37 `V9nTn`) și **36 de cozi v8n pe forme `TB`** (`fc+gelu` 3 072×3 072×768, `out+rez` 3 072×768×768,
`proj+rez` 3 072×768×3 072 — exact felul care a pierdut ~9 % în os-521). Cu o singură treaptă de 100 KiB pe tot pasul (nota P3k),
cozile acestea pierd. Cu treapta **pe lansare** (26 doar în QMD-urile v9, 17 în rest) le păstrăm la 64 KiB.

Al doilea punct: forma qkv **din pas** nu e forma probei. La lot 6, m = 3 072 (nu 6 144). Socoteala valurilor (48 de SM-uri;
la 100 KiB: lat 2 blocuri / SM, îngust 3 — CALCUL, `mm_tc_v9::tests::occupancy_at_100_kib_z2`):

| Produs (lot 6) | lat: blocuri → valuri | îngust: blocuri → valuri | lat × 1,239 față de îngust |
|---|---|---|---|
| qkv 3 072×2 304×768 | 432 → 5 (ultimul pe jumătate) | 864 → 6 | 6,20 > 6 → **rămâne îngust** |
| capul (logits) 3 072×16 384×768 | 3 072 → 32 | 6 144 → 43 (42,7) | 39,6 < 43 → **lat** |
| proba qkv-513 6 144×2 304×768 | 864 → 9 | 1 728 → 12 | 11,2 < 12 → lat (ce a măsurat os-521) |

Factorul 1,239 = timpul unui val lat / timpul unui val îngust, din singura măsurătoare pe care o avem (os-521: 0,834 / 9 față de
0,897 / 12, K = 768) — DEDUS, un singur punct. Regula: **lat dacă 1 239 · valuri_lat < 1 000 · valuri_îngust**, altfel îngust.

## 2. Cum (doar adăugări; nimic vechi schimbat)

- `train_step::lift_qmds_to_sm_step_100k(zone, qmds, zone_va, lift: &[bool])`: ca `lift_zone_to_sm_step_100k`, dar ridică doar
  QMD-urile cu `lift[i] = true`; le verifică întâi pe toate cele alese (în zonă, exact 17 / 17 / 17) — altfel refuză fără să schimbe
  nimic; `lift` de altă lungime decât `qmds` = refuz.
- `train_step::v9_lift_mask(picks)`: `true` exact pentru lansările v9 (cele 6 alegeri `V9*`).
- `train_step::v9_wide_nt_wins(args, sms)`: regula valurilor de mai sus (pentru `_nt`, la 100 KiB, cu `fits` pentru ambele).
- `train_step::widen_v9_nt(zone, zone_va, launches, qmds, picks, v9, sms)`: într-o zonă împachetată la 64 KiB, fiecare lansare
  `V9nNt` pe care regula o vrea lată primește QMD-ul lui `v9_nt` (programul, registrele, blocul de 256, grila, memoria comună; cbuf-ul
  e același — v9 folosește cbuf-ul lui `mm_tc`), construit exact cum l-ar face `pack_mixed_fast_attn14` pentru `V9Nt`; alegerea
  devine `V9Nt`. Dacă `v9.nt == 0`, nu schimbă nimic.
- `train_step::pack_mixed_fast_attn14_tiered(…, tier: V9Tier, zone_va)` și `batch_ram::pack_mixed_fast_via_ram_attn14_tiered(…)`:
  împachetează la 64 KiB (funcțiile de azi), apoi (dacă `tier.wide_nt`) `widen_v9_nt`, apoi ridică doar lansările v9
  (`V9Tier::PerLaunch`) sau toată zona (`V9Tier::Whole`, = `_ga10x` la 100 KiB când `wide_nt` e oprit). Pe drumul prin RAM copiile
  rămân la 64 KiB în `PerLaunch`.

## 3. Predicțiile (scrise înainte de cod)

| | Unde | Ce | Sigur |
|---|---|---|---|
| W1 | CALCUL | #513 lot 2 și lot 6, cu v9, `PerLaunch`: exact QMD-urile v9 (lot 2: 50, lot 6: 86) au 26 / 26 / 26, toate celelalte 17; zona = zona la 64 KiB în afara celor 3 câmpuri ale lansărilor v9; QMD-urile v9 = cele din zona întreagă la 100 KiB, octet cu octet | 95 % |
| W2 | CALCUL | schimbările de treaptă între lansări vecine pe pas (numărate în explorare): lot 2 **100**, lot 6 **124**; fără v9 = 0 (nicio lansare ridicată, zona = cea la 64 KiB) | 95 % |
| W3 | SIMULARE | modelul mic, 5 pași rapizi (planul P5d, ca T316 Z3c), `PerLaunch` = **aceiași biți** ca la 64 KiB și ca la 100 KiB întreg; simulatorul vede `[26, 26, 26]` exact pe lansările v9 și `[17, 17, 17]` în rest | 95 % |
| W4 | CALCUL | regula lată: lot 6 schimbă **o singură** lansare (capul 3 072×16 384×768) din `V9nNt` în `V9Nt`; qkv rămâne îngust; lot 2 la fel (doar capul); forma probei qkv-513 → lat; QMD-ul lățit = cel construit direct pentru `V9Nt` | 90 % |
| W5 | SIMULARE | cu `wide_nt` pe modelul mic (unde regula alege lat, dacă alege): aceiași biți (v9_nt și v9n_nt dau biții lui `mm_tc`) | 90 % |
| W6 | CALCUL | refuzuri: masca de altă lungime; un QMD ales care nu e la 17; zona neatinsă după refuz; `widen_v9_nt` pe o zonă la 100 KiB refuzat; `v9.nt = 0` → nimic schimbat; drumul prin RAM: copiile la 17 în `PerLaunch`, la 26 în `Whole` | 95 % |
| W7 | placa (DEDUS) | lot 6, `PerLaunch` față de `Whole` (P3k): **−0,5…−2 ms** pe pas (cele 36 de cozi `TB` nu mai pierd ~9 % ≈ 1,7 ms; costul celor 124 de schimbări de treaptă necunoscut, presupus ≤ 0,5 ms); dacă schimbarea de treaptă golește SM-urile mai mult decât credem, poate ieși **mai lent** | 30 % |
| W8 | placa (DEDUS) | capul lat la lot 6: **−0,1…−0,3 ms** (32 de valuri late în loc de 43 înguste); un singur punct de calibrare → poate ieși ±0 | 30 % |

Ce **nu** spune nimic din toate acestea: cât costă pe placă schimbarea de treaptă între două lansări (os-521 a alternat programele
64 / 100 fără eroare, dar nu a cronometrat trecerea) — de aceea W7 are 30 %. Nou pentru placă: **alternarea** 17 / 26 între lansări
vecine în același pas (valorile în sine sunt deja probate) și `v9_nt` pe forma capului (programul e deja probat pe placă, aceiași biți).

## 4. Rezultate (T318, `crates/nvidia-ga104/tests/sim_c168_p3_treapta_pe_lansare.rs`)

| | Verdict | Ce a ieșit |
|---|---|---|
| W1 | **CONFIRMAT** (CALCUL) | lot 2: 50 de QMD-uri v9 la 26, 362 la 17; lot 6: 86 la 26, 326 la 17; zona = zona la 64 KiB cu exact QMD-urile v9 luate din zona întreagă la 100 KiB; fiecare QMD v9 = construcția directă la 100 KiB; aceleași adrese și alegeri; `Whole` = `_ga10x` la 100 KiB octet cu octet |
| W2 | **CONFIRMAT** (CALCUL) | 100 (lot 2) și 124 (lot 6) schimbări de treaptă între lansări vecine; fără v9: zona la 64 KiB, 0 schimbări |
| W3 | **CONFIRMAT în SIMULARE** | modelul mic, 5 pași rapizi P5d (82 de lansări pe pas), ratele os-500 (2 lansări v9 pe pas) și v8n + v8r (18): pe lansare = **aceiași biți** ca la 64 KiB și ca tot pasul la 100 KiB; simulatorul a văzut `[26, 26, 26]` exact pe lansările v9, `[17, 17, 17]` pe celelalte |
| W4 | **CONFIRMAT** (CALCUL) | lot 2 și lot 6: o singură lansare lățită, capul (1 024 / 3 072 × 16 384 × 768); qkv în pas rămâne îngust; forma probei qkv-513 → lat; QMD-ul lățit = construcția directă pentru `V9Nt` la 100 KiB; `v9.nt = 0` → nimic lățit |
| W5 | **CONFIRMAT în SIMULARE** | pe modelul mic cu v8n pe 1 SM regula lățește capul (1 lansare `V9Nt` pe pas): aceiași biți |
| W6 | **CONFIRMAT** (CALCUL) | masca de altă lungime, un QMD ales deja la 26, lățirea unei zone la 100 KiB, lat fără v8 → refuzate, zona neatinsă; prin RAM: 89 de QMD-uri, cele 7 copii la 17, 18 v9 la 26, `Whole` = `_ga10x`; lat prin RAM: 1 `V9Nt` |
| W7, W8 | NOT TESTED (placa) | nota pentru OS: `integration/cyber-universe/C-168_P3m_treapta-pe-lansare.md` |

Concluzie: pasul se poate împacheta cu 100 KiB doar pe lansările v9 (și cu capul pe `v9_nt` lat), cu aceiași biți în SIMULARE.
Pe placă: **NOT TESTED** — se rulează doar după pasul P3k (`Whole`), ca martor lângă el.
