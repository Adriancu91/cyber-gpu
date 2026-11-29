# C-168 p.3 — treapta de 100 KiB în pasul mixt rapid (Z3 în pas): planul și predicțiile

Sesiunea Cyber-GPU 300, 29 nov 2026, în cloud, fără placă. Tot ce e aici e **SIMULARE** (`gpu-sim`); nimic nu a rulat pe placă.
Propunerea treptei: `docs/C-168_P3_V9_TREAPTA_100K.md` (Z1–Z7). Proba pe placă cerută OS-ului: nota P3j
(`integration/cyber-universe/C-168_P3j_treapta-100k.md`) — **încă nevenită** la ora acestei sesiuni (ultimul jurnal din
`rezultate/os-automat/2026-11-29/` e lanțul C-54, nu proba `--mm-tc-100k`).

## 1. De ce

Z3 era confirmat doar la nivel de program (T315c: cele 6 programe v9, câte o lansare). Pasul #513 se împachetează azi cu
`pack_mixed_fast_attn14(…, step_bytes, …)`, care trece treapta mai departe la `to_bytes_with_sm_config` — iar aceea **refuză
100 KiB** (și trebuie să rămână așa: e interfața veche). Dacă proba P3j iese (Z4 + Z5), OS-ul are nevoie de pasul întreg la 100 KiB
(o singură treaptă pe tot pasul, riscul (a) din propunere) fără să aștepte încă o sesiune. Pregătim legarea acum, doar adăugări.

## 2. Cum (doar adăugări, nimic vechi schimbat)

O QMD la 100 KiB diferă de una la 64 KiB **doar** prin cele 3 câmpuri `MIN / TARGET / MAX_SM_CONFIG_SHARED_MEM_SIZE`
(Z1, `qmd::tests::ga10x_steps_z1`: 64 KiB = 17 / 17 / 17, 100 KiB = 26 / 26 / 26). Deci, în loc să atingem cele ~15 locuri din
împachetări care fac QMD-uri:
- `train_step::lift_zone_to_sm_step_100k(zone, qmds, zone_va)`: pentru fiecare QMD din zonă verifică întâi că are exact treapta
  de 64 KiB (17 / 17 / 17) — altfel refuză **fără să schimbe nimic** — apoi scrie 26 în cele trei câmpuri;
- `train_step::pack_mixed_fast_attn14_ga10x(…, step_bytes, …)`: cu `Some(SM_CONFIG_STEP_100K)` = `pack_mixed_fast_attn14` la
  64 KiB + ridicarea; cu orice altă treaptă (sau `None`) = `pack_mixed_fast_attn14` octet cu octet;
- `batch_ram::pack_mixed_fast_via_ram_attn14_ga10x`: la fel, pentru drumul prin RAM (copiile au și ele treapta pasului);
- `train_step::pack_with_sm_step_ga10x`: la fel, pentru lista simplă (`pack_with_sm_step`).

## 3. Predicțiile (scrise înainte de cod)

| | Unde | Ce | Sigur |
|---|---|---|---|
| Z3a | CALCUL | #513 lot 2 și lot 6 (lista P5d, v8r, cu și fără v9): zona la 100 KiB = zona la 64 KiB în afară de **exact 3 câmpuri pe fiecare QMD** (același număr de lansări, aceleași adrese, aceleași cbuf-uri, aceleași alegeri) | 95 % |
| Z3b | CALCUL | fiecare QMD ridicat al unei lansări simple sau v9 = QMD-ul făcut direct cu `to_bytes_with_sm_config_ga10x(…, 100 KiB)` | 95 % |
| Z3c | SIMULARE | modelul mic, 5 pași rapizi (planul P5d), la 100 KiB = **aceiași biți** ca la 64 KiB (pierderile, gradientul pasului 1, greutățile), cu și fără v9; simulatorul notează `[26, 26, 26]` la fiecare lansare cu treaptă | 95 % |
| Z3d | SIMULARE | drumul prin RAM (`…via_ram…_ga10x`) la 100 KiB = aceiași biți ca la 64 KiB; copiile au și ele 26 | 90 % |
| Z3e | CALCUL | refuzuri: o zonă fără treaptă (`None`) sau la 32 KiB nu se ridică (zona neatinsă); 80 KiB rămâne refuzat; `pack_mixed_fast_attn14` vechi refuză în continuare 100 KiB | 95 % |

Ce **nu** spune nimic din toate acestea: dacă placa ia valoarea 26 (Z4) și dacă e mai rapid (Z5, Z6, Z7) — doar proba P3j și apoi
pasul pe placă.

## 4. Pentru OS (după cifrele P3j, nu înainte)

Dacă Z4 trece și Z5 dă câștig: același rând ca pasul de azi, dar împachetat cu `pack_mixed_fast_via_ram_attn14_ga10x(…,
Some(qmd::SM_CONFIG_STEP_100K), …)` (o singură treaptă pe tot pasul). Ce e nou pentru placă: tot doar valoarea 26 din P3j, acum pe
toate lansările pasului (Z6: L1 scade la 28 KiB pentru programele care nu folosesc memorie comună — de aceea întâi lot 2 cu oracolul,
apoi lot 6 lângă pasul la 64 KiB).

## 5. Rezultate

(se completează după teste)
