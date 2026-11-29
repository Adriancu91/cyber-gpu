# C-168 p.3 — regula valurilor și pentru dW (`_tn`): `mm_tc_v9_tn` lat unde câștigă — planul și predicțiile (scrise ÎNAINTE de cod)

Sesiunea Cyber-GPU 303, 29 nov 2026, ~11:15, în cloud, **fără placă**. Continuă `docs/C-168_P3_TREAPTA_PE_LANSARE.md` (W4: regula
valurilor pentru `_nt`, sesiunea 302).

## 1. De ce
- În sesiunea 302 regula valurilor (`v9_wide_nt_wins`) a mutat pe programul lat `mm_tc_v9_nt` (128×128, 2 blocuri pe SM la 100 KiB)
  produsele `_nt` unde, socotind valurile, el termină înaintea lui `mm_tc_v9n_nt` (128×64, 3 blocuri pe SM). În #513 = doar capul.
- Pentru dW (`_tn`) nu exista nimic asemănător. Socoteala de azi (CALCUL, pe lista #513 cu toate cele 6 programe v9, 48 de SM-uri):

| forma dW (m × n × k) | lansări / pas | valuri lat (`v9_tn`) | valuri îngust (`v9n_tn`) |
|---|---|---|---|
| capul: 16 384 × 768 × (1 024 lot 2 / 3 072 lot 6) | 1 | **8** | **11** |
| 2 304 × 768 × k (qkv) | 12 | 2 | 2 |
| 3 072 × 768 × k (fc) | 12 | 2 | 2 |
| 768 × 3 072 × k (proj) | 12 | 2 | 2 |
| 768 × 768 × k (out) | 12 | — (rămân pe v7 în alegerea de azi) | — |

  Cu același raport pe val ca la `_nt` (1,239, măsurat o singură dată, os-521, pe qkv `_nt`) doar **capul dW** ar trece lat:
  1,239 · 8 = 9,9 < 11. Restul au același număr de valuri → îngust câștigă (val mai scurt).
- **Limita cinstită:** raportul pe val pentru `_tn` **nu e măsurat** (în os-521 toate cele 6 seturi dW au ieșit din fereastra de
  1 800 s). Rândul scurt dW (`--mm-tc-doar-dw`, OS P6-279, Release os-523 în lucru) dă exact cifra: pe qkv-513-dw (2 304 × 768 ×
  6 144) ambele programe au **2 valuri**, deci `t(v9_tn) / t(v9n_tn)` = raportul pe val. De aceea constanta pentru `_tn` e scrisă
  separat (`V9_WIDE_TN_WAVE_PERMILLE`), azi = 1 239 (DEDUS, împrumutat de la `_nt`), de înlocuit cu cifra din os-523.
- Fără folos până când OS-ul încarcă `_tn` în pas (azi `_tn = 0`, pentru că dW v9 nu e încă măsurat). Pregătim acum ca, dacă os-523
  arată că v9n_tn@100k bate v8n@64k pe dW, legarea să fie gata (o singură opțiune).

## 2. Ce se scrie (doar adăugări; nimic vechi schimbat)
- `train_step::V9_WIDE_TN_WAVE_PERMILLE` (1 239, DEDUS), `v9_wide_tn_wins(args, sms)` (oglinda lui `v9_wide_nt_wins`, cu
  `V9_TN` / `V9N_TN`), `widen_v9_tn(zone, zone_va, launches, qmds, picks, v9, sms)` (oglinda lui `widen_v9_nt`: `V9nTn` → `V9Tn`,
  aceleași verificări și refuzuri).
- `V9TierWide { step, wide_nt, wide_tn }` + `pack_mixed_fast_attn14_tiered_wide` și
  `batch_ram::pack_mixed_fast_via_ram_attn14_tiered_wide` (aceiași parametri ca variantele `_tiered`, cu `V9TierWide`).
  `V9Tier` și funcțiile `_tiered` rămân neschimbate (OS-ul le poate folosi deja); `wide_tn: false` = `_tiered` octet cu octet.

## 3. Predicțiile (scrise înainte de cod)
- **T1 (CALCUL, 90 %):** regula `_tn` în #513 (lot 2 și lot 6, 48 SM): **exact 1** lansare lățită — capul dW (16 384 × 768 × k);
  qkv-513-dw (proba, 2 304 × 768 × 6 144) rămâne îngust; `sms = 0` / formă care nu încape → nu.
- **T2 (CALCUL, 90 %):** QMD-ul lățit = construcția directă pentru `V9Tn` la 100 KiB, octet cu octet; masca treptei pe lansare
  neschimbată (lat e tot v9); `wide_tn: false` = `_tiered` octet cu octet; `tn = 0` → nimic lățit.
- **T3 (SIMULARE, 80 %):** modelul mic, 5 pași rapizi, pe lansare + lat `_nt` + lat `_tn` (un SM, ca W5) = **aceiași biți** ca la
  64 KiB; simulatorul vede 26 exact pe lansările v9. (Dacă pe modelul mic regula nu alege nimic lat pe `_tn`, se notează și se
  verifică doar că rămâne identic — nu se forțează.)
- **T4 (CALCUL, 90 %):** refuzurile ca la W6 (zona deja la 100 KiB, liste de alte lungimi, lat fără v8); zona neatinsă după refuz;
  prin RAM copiile rămân la 17.
- **T5 (placa, DEDUS, 25 %; doar după ce `_tn` intră în pas):** capul dW lat la lot 6: **−0,2…−0,6 ms** pe pas față de `v9n_tn`.
- **T6 (regula, după os-523):** dacă `t(v9_tn) / t(v9n_tn)` pe qkv-513-dw iese **≥ 1,375** (= 11 / 8), capul dW nu mai trece lat
  (regula se oprește singură cu constanta nouă); dacă iese sub 1,0, și celelalte 36 de forme dW ar trece lat (atunci de revăzut
  regula, nu doar constanta).

## 4. Ce e nou pentru placă
Nimic nou: `mm_tc_v9_tn` e deja probat pe placă (os-517 / os-521, aceiași biți); doar forma capului dW pe el, și doar dacă OS-ul
alege `wide_tn: true` după os-523.

## 5. Rezultatele (sesiunea 303, după cod; test T319 în `crates/nvidia-ga104/tests/sim_c168_p3_treapta_pe_lansare.rs`)

| Predicție | Ce a ieșit | Stare |
|---|---|---|
| T1 | lot 2: lățit doar `16384x768x1024`, lot 6: doar `16384x768x3072` (36 `V9nTn` rămase pe fiecare lot); qkv-513-dw îngust; `sms = 0` / m nemultiplu de 128 → nu | **CONFIRMAT** (CALCUL) |
| T2 | QMD-ul lățit = construcția directă `V9Tn` la 100 KiB; masca treptei aceeași; `wide_tn: false` = `_tiered` octet cu octet (cu și fără `wide_nt`); `tn = 0` → nimic | **CONFIRMAT** (CALCUL) |
| T3 | modelul mic, 5 pași, pe lansare + lat dW (1 SM; și cu `wide_nt`): **aceiași biți** ca la 64 KiB; 18 lansări / pas la 26, 5 `V9Tn` (regula a ales lat pe modelul mic) | **PASS în SIMULARE** |
| T4 | lățirea pe zona la 100 KiB / liste de altă lungime / fără v8 refuzate, zona și alegerile neatinse; prin RAM copiile la 17, `wide_tn: false` = `_tiered` | **CONFIRMAT** (CALCUL) |
| T5 / T6 | doar pe placă, după rândul scurt dW (os-523) și după ce `_tn` intră în pas | NOT TESTED |

O mică îmbunătățire la `finish_tier` (comună cu `_tiered`): alegerile (`picks`) se schimbă acum doar dacă toată lățirea + ridicarea
reușesc (înainte, la un refuz după lățire, alegerile rămâneau lățite deși zona nu). Pe drumul fără erori: aceiași octeți.
