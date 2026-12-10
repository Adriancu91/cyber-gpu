# C-173 (2) — programul propriu pentru atenție: planul și predicțiile (scrise ÎNAINTE de cod)

Sesiunea Cyber-GPU 352, 3 dec 2026, în cloud, FĂRĂ placă. Comanda: C-173 punctul 2 (Adrian, 3 dec 13:21: „Da la toate”) —
„programul propriu pentru atenție (cel mai mare câștig rămas) — planul întâi în `cyber-gpu/docs/`, cu predicții, apoi pe placă”.
Socotelile: testul **T372** (`crates/nvidia-ga104/tests/calc_c173_2_atentia_plan.rs`). Cifrele plăcii = MĂSURAT (os-568, rândul
martor `ciclu-auto-20261203-2054.txt`, `--pas-q8`, lot 6); octeții = CALCUL din sursele programelor; timpii stadiilor = DEDUS.

## 1. Ce spun cifrele de azi

| Programul (12 straturi, pe pas) | µs | ce face | produse 64×64×64 pe placă de atenție |
|---|---|---|---|
| `attn_fwd_tc` (înainte, două treceri) | 3 156 | S, softmax, P scris o dată, O = P·V | 3 |
| `attn_back_tile0_tc_v4` (dS) | **6 389** | dP = dO·Vᵀ, `dot` pe rând, dS = P·(dP − dot)·scale | **1** |
| `attn_back_tile_tc16_v4` (dQ, dK, dV) | 5 471 | trei treceri: dS·K, dSᵀ·Q, Pᵀ·dO | 3 |
| atenția întreagă | **15 016** = 19,2 % din pasul de 78,19 ms | | 7 |

**Unde se duce timpul (CALCUL pe surse, T372a/b):** matricile [B, H, T, T] (P, dP, dS) se mută prin memoria plăcii, pe strat, în
plăci de 16 KiB (2 592 de plăci sub diagonală, 2 016 deasupra):

| Programul | citiri / scrieri de plăci [B,H,T,T] pe strat | MB pe strat |
|---|---|---|
| înainte | P scris (sub diagonală) | 42,5 |
| dS | trecerea 1: P citit, **dP scris**; trecerea 2: **dP citit**, P citit, dS scris; **zerouri scrise deasupra diagonalei** | **245,4** |
| dQ/dK/dV | dS citit de două ori, P o dată | 127,4 |

- Programul dS face **un singur produs** și mută 245 MB pe strat: 2,94 GB pe pas în 6,39 ms = **461 GB/s = 76 % din viteza memoriei**
  (608 GB/s). E un program de mutat octeți, nu de calculat (T372b).
- Podeaua din produse: 7 produse × 1,36 GFLOP × 12 straturi la 17,2 TFLOP/s (`mm_tc_v6` măsurat) = **6,6 ms** (T372c). Azi 15,0.
- Zerourile de deasupra diagonalei nu le citește nimeni: `tc16_v4` alege doar `j ≤ i` (și citește vectorul 0 în rest), iar
  `attn_fwd_tc` nu mai scrie deja nimic deasupra diagonalei în P (testat cu NaN acolo: T188 / T189 / T258 / T261).

## 2. Alegerea: „aceiași biți” la fiecare treaptă, fără adunări atomice

Regula proiectului e **aceleași numere** ca martorul. De aici trei limite cinstite:
- Ordinea sumei `dot` (lanțul pe 64 de fire, `fma` în ordinea coloanelor) rămâne exact cea de azi; „D = rândul lui dO∘O” din
  FlashAttention-2 e egal doar matematic (alți biți) → **nu-l folosesc**.
- dQ nu se adună cu `atomicAdd` între blocuri (ordinea ar depinde de placă la fiecare rulare) → fiecare bloc își face rândurile lui,
  ca azi; unde un rezultat trebuie în două locuri, **se recalculează** (produsul pe circuite e determinist: aceleași intrări f16,
  aceeași ordine a pașilor de 16 → aceiași biți).
- dP recalculat = dP de azi bit cu bit doar dacă folosește **aceeași așezare** (aceleași warp-uri pe aceleași 16×16, aceeași ordine
  `kk`), deci codul trecerii 1 din `tile0_tc_v4`, copiat în program, nu rescris altfel.

## 3. Treptele (fiecare = un singur lucru nou, cu martor în aceeași pornire)

| Treapta | Ce se schimbă | Octeți [B,H,T,T] pe pas | Produse în plus | Programe noi |
|---|---|---|---|---|
| **A1** | `tile0_tc_v5` = v4 **fără zerourile de deasupra diagonalei** (ultima buclă scoasă) | −0,40 GB (−33 MB/strat) | 0 | 1 |
| **A2** | `tile0_tc_v6` = v5 cu **dP nescris**: trecerea 2 recalculează placa dP (dO, V citite din nou) | −1,02 GB (−85 MB/strat) | +1 | 1 |
| **B** | **dS nu mai există în memorie**: `attn_dot` (doar trecerea 1 → `dot` pe rând, 147 KB) + `tc16_v5` (în trecerile 0 și 1 placa dS se face pe loc din dP recalculat, P și `dot`, aritmetica trecerii 2 de azi) | încă −1,02 GB; arena −75,5 MB | +1 față de A2 (2 în total) | 2 |
| C | P nici el în memorie (FlashAttention-2): P recalculat din Q, K, maximul și suma pe rând | −2,6 GB | +4 | 3 |

Socoteala octeților la rata de azi a programului dS (461 GB/s, T372d): A1 **−0,86 ms**, A2 −2,21 ms, B încă −2,21 ms, C −5,5 ms.
Un produs în plus pe toate straturile costă 0,95 ms la 17,2 TFLOP/s și până la ~1,9 ms la jumătate din rată (programul vechi, un bloc
pe SM). **C nu e planificat:** +4 produse (+3,8…7,6 ms) față de −5,5 ms de octeți — pe placa asta nu iese sigur; îl redeschid doar
dacă B arată produsele mult mai ieftine decât socotesc.

## 4. Predicțiile (scrise ÎNAINTE de cod)

| # | Ce | Prezis | Încredere |
|---|---|---|---|
| A1-1 | SIMULARE: dS sub diagonală = v4 bit cu bit pe toate formele aliniate; deasupra diagonalei bufferul **neatins** (martorul negativ: NaN pus înainte rămâne NaN); `tc16_v4` dă aceiași biți dQ/dK/dV | da | 90 % |
| A1-2 | listare NAK: aceleași registre ca v4 (±4), aceeași memorie comună, 0 memorie locală | da | 80 % |
| A1-3 | placa: programul dS 6,39 → **5,5–6,1 ms** pe pas; pasul **−0,3…−0,9 ms**; aceleași 10 pierderi și norme | da | 40 % |
| A2-1 | SIMULARE: placa dP recalculată = cea scrisă azi bit cu bit; dS final = v5 bit cu bit | da | 85 % |
| A2-2 | listare: ≤ 128 registre, memoria comună ≤ 34 KiB (aceleași zone `sm` + `cs`), 0 memorie locală | da | 60 % |
| A2-3 | placa: programul dS (după A1) **−0,3…−1,3 ms** pe pas; aceleași numere | da | 30 % |
| B-1 | SIMULARE: `attn_dot` dă `dot` = lanțul de azi bit cu bit; `tc16_v5` dă dQ/dK/dV = `tc16_v4` bit cu bit (cu dS din memorie) pe toate formele aliniate | da | 80 % |
| B-2 | listare `tc16_v5`: ≤ 168 registre (2 blocuri pe SM la treapta de 100 KiB), memoria comună ≤ 50 KiB | da | 45 % |
| B-3 | placa: `attn_dot` + `tc16_v5` față de `tile0_tc_v6` + `tc16_v4`: **−0,3…−1,3 ms** pe pas; aceleași numere; VRAM −75,5 MB la lot 6 | da | 25 % |
| Σ | A1 + A2 + B: atenția 15,0 → **11,5–14,1 ms** (−0,9…−3,5); pasul pe 8 biți ~78,2 → **~74,7–77,3 ms** | da | 25 % |

**Regula de citire (scrisă acum, ca la celelalte):** la fiecare treaptă, aceleași numere (cuvintele dS sau dQ/dK/dV în proba
`atentie-513` pe placă și cele 10 pierderi și norme ale pasului) — altfel treapta nu intră; câștig ≥ 0,3 ms → implicit sub
`--pas-q8` și `--pas-v10` (atenția e aceeași în ambele); 0,1–0,3 ms → opțiune; sub 0,1 → renunțat. Dacă A2-3 iese **sub 0,1 ms**
(produsul recalculat costă cât octeții salvați), **B nu se mai face** (B se sprijină pe același schimb: octeți contra produs).

## 5. Ordinea și ce e nou pentru placă

1. **A1** — programul `attn_back_tile0_tc_v5` (o buclă scoasă). Nou pentru placă: un program (aceleași citiri, mai puține scrieri);
   fără registre ale plăcii, fără firmware. Nota pentru OS și rândul `--pas-atentie-v5` cu martorul.
2. **A2** — după rezultatul A1 (sau în aceeași pornire, pe rândul lui, dacă OS-ul vrea).
3. **B** — doar după A2 pe placă (regula de mai sus).

Fiecare treaptă: codul și compilarea cu NAK 26.3.1 (unealta trebuie refăcută în cloud la sesiunea care scrie codul), modelul pe
procesor în `gpu-sim` care urmează **firele** (nu doar rezultatul), proba pe forme aliniate și nealiniate (refuz fără scriere),
nota pentru OS. Nimic din plan nu atinge registrele plăcii sau firmware-ul.

## 6. Riscuri

- A1: un consumator al lui dS pe care nu-l văd (o probă care compară bufferul întreg, cu zerouri) → păstrez `tile0_tc_v4` pentru
  probe; doar pasul trece pe v5.
- A2: produsul recalculat poate costa mai mult decât octeții (un bloc pe SM, `coopMatLoad` vechi) — tocmai asta măsoară A2-3.
- B: `tc16_v5` crește memoria comună (placa dP f32 + plăcile f16) → mai puține blocuri pe SM; programul face și aritmetica trecerii
  2 (diferența și înmulțirile cu P și `scale`, în ordinea de azi, fără contracție `fma` — `precise`).
- Lecția os-566 / os-568 (predicțiile de timp au ratat de două ori azi): benzile de mai sus sunt largi și încrederile mici.

Sursele ideilor (citite ca specificație, nimic copiat): FlashAttention / FlashAttention-2 (arXiv 2205.14135, 2307.08691) — plăcile
în memoria comună, recalcularea în loc de memorare. Programele noastre de azi sunt punctul de plecare.

## 7. Treapta A1 făcută în cloud (sesiunea 353, 3 dec 2026, ~22:12–23:00, FĂRĂ placă)

Planul și predicțiile de mai sus au fost urcate înainte de cod (`6ace9c3`). Unealta NAK a doua (Mesa 26.3.1) refăcută în cloud;
**`attn_back_tile0_tc_v4` recompilat = aceiași octeți** (SHA-256 `0bbe619e…d277d2ff`), deci sursa fără `-DV5` e neatinsă.

**Codul:** `tools/nak/attn_back_tile0_tc_v4.comp` cu `-DV5` (bucla zerourilor pusă sub `#ifndef V5`, nimic altceva), `sh
tools/nak/build2.sh attn_back_tile0_tc_v5`; modulul `nvidia_ga104::attn_back_tile0_tc_v5` (doar adăugare: `ATTN_BACK_TILE0_TC_V5`,
`REGISTERS`, `fits` / `cbuf` / `grid` = cele ale lui v4, `bytes_not_written`); modelul `gpu_sim::cmdproc::attn_back_tile0_tc_v5_on_cpu`
(doar adăugare: modelul lui v4, cu cuvintele de la dreapta plăcii diagonale păstrate cum erau). Testul **T373**
(`crates/nvidia-ga104/tests/sim_c173_attn0_tc_v5.rs`) + testele din modul.

| # | Rezultat | Stare |
|---|---|---|
| A1-1 (SIMULARE) dS la j ≤ i = v4 bit cu bit; la dreapta plăcii diagonale bufferul neatins; `tc16_v4` aceiași biți | firele GLSL scrise în Rust: v5 scrie exact rândurile blocului la j < min(T, 64·(bx+1)), fiecare cuvânt un singur fir (291 088 cuvinte față de 444 688 la v4, 6 forme); prin procesorul de comenzi: aceleași 291 088 cuvinte = v4 bit cu bit, cele 153 600 de la dreapta păstrează NaN-ul pus înainte (aceiași biți); `tc16_v4` dă aceiași biți dQ/dK/dV din dS-ul lui v5 ca din al lui v4 (6 forme); un NaN pus la j ≤ i e prins; formele nealiniate refuzate fără scriere | **CONFIRMAT** (SIMULARE) |
| A1-2 listare: registre ca v4 (±4), aceeași memorie comună, 0 memorie locală | **56 registre (= v4)**, 33 792 B memorie comună, 0 memorie locală, 0 vărsări; aceleași `hmma` / `ldsm` / `ffma.ftz` / bariere ca v4; 28 citiri de 128 biți (= v4), **12 scrieri** de 128 biți (v4: 16); 18 816 B de cod (v4: 20 240) | **CONFIRMAT** |
| A1-3 placa: programul dS 6,39 → 5,5–6,1 ms; pasul −0,3…−0,9 ms; aceleași numere | — | **NOT TESTED** (de rulat) |

**Diferența dintre predicția A1-1 și ce face programul (spusă cinstit):** „neatins deasupra diagonalei” e adevărat pentru **plăcile din
dreapta plăcii diagonale** (cele 2 016 plăci de 16 KiB pe strat ale socotelii T372). Pe placa diagonală însăși v5 scrie ca v4: dP
întreg, apoi 0 deasupra diagonalei (aceleași cuvinte ca azi).

**Socoteala octeților (CALCUL, `bytes_not_written`):** la #513 lot 6, 33 030 144 B pe strat nescriși (2 016 plăci) = 0,396 GB pe pas.

**Legarea (cea mai simplă):** v5 are aceleași argumente, bloc, grilă, memorie comună ca v4 și registre ≤ v4 → OS-ul încarcă v5 și dă
adresa lui în `train_step::Attn0Programs::v4`; QMD-ul lui v4 e valid. Nota: `integration/cyber-universe/C-173_A1_attn0-v5.md`.
**Riscul §6 rămâne:** o probă care compară tot bufferul dS (ex. `atentie-513`) păstrează v4 sau pune bufferul pe zero înainte.

**Nou pentru placă:** un program, `attn_back_tile0_tc_v5` (18 816 B, SHA-256 `3dd861fd…20a7908b`), aceleași citiri ca v4, mai puține
scrieri. Fără registre ale plăcii, fără firmware, fără memorie nouă. Nimic nu a rulat pe placă.

## 8. Treapta A2 făcută în cloud (sesiunea 354, 4 dec 2026, ~01:10–02:00, FĂRĂ placă)

Predicțiile A2-1…A2-3 erau scrise înainte de cod (§4, `6ace9c3`). Unealta NAK (Mesa 26.3.1) refăcută în cloud; **v4 și v5
recompilate = aceiași octeți** (sursa fără `-DV6` neatinsă).

**Codul:** aceeași sursă `tools/nak/attn_back_tile0_tc_v4.comp` cu `-DV6` (`-DV6` aduce și `V5`): în trecerea 1 scrierea dP stă sub
`#ifndef V6` (rămâne doar lanțul `dot`); trecerea 2 a lui v6 încarcă placa dO **o dată** (aceleași cuvinte f16 pe care trecerea 1 le
punea la fiecare jt), apoi pentru fiecare jt ≤ bx: placa V (codul trecerii 1), produsul (codul trecerii 1: aceleași warp-uri pe
aceleași 16×16, aceeași ordine `kk`) în `cs`, și aritmetica trecerii 2 a lui v4 cu dP luat din `cs` în loc de memoria plăcii (plăcile
din stânga și cea diagonală într-o singură buclă: în stânga toate selecțiile păstrează valoarea). dS se scrie o dată și nu se mai citește.
`sh tools/nak/build2.sh attn_back_tile0_tc_v6`; modulul `nvidia_ga104::attn_back_tile0_tc_v6` (doar adăugare); modelul
`gpu_sim::cmdproc::attn_back_tile0_tc_v6_on_cpu` și `gpu_compute::attn_tc::back0_model_recompute` (doar adăugări: modelul în ordinea
programului, fiecare placă dP calculată de două ori, nimic păstrat între treceri). Testul **T374**
(`crates/nvidia-ga104/tests/sim_c173_attn0_tc_v6.rs`) + 4 teste în modul.

| # | Rezultat | Stare |
|---|---|---|
| A2-1 (SIMULARE) placa dP recalculată = cea scrisă azi; dS final = v5 bit cu bit | firele GLSL scrise în Rust: la fiecare din cele 31 de plăci (6 forme) produsul trecerii 2 citește **exact** cele 4 096 de cuvinte din memoria comună pe care le citea produsul trecerii 1 (martorul negativ — V luat din blocul de rânduri — e prins); v6 scrie 291 088 cuvinte **o singură dată** fiecare (v5: 582 176 scrieri — dP, apoi dS), același fir ca ultima scriere a lui v5; sursa sub `V6` nu citește dS; modelul în ordinea lui v6 = modelul de azi bit cu bit; prin procesorul de comenzi v6 = v5 pe **tot** bufferul (NaN-ul de la dreapta plăcii diagonale rămâne) = v4 unde scrie v5; `tc16_v4` aceiași dQ/dK/dV; nealiniat refuzat fără scriere | **CONFIRMAT** (SIMULARE) |
| A2-2 listare: ≤ 128 registre, memoria comună ≤ 34 KiB, 0 locală | **56 registre (= v4, = v5)**, 33 792 B, 0 memorie locală, 0 vărsări; `hmma` 32 (v5: 16 — un produs în plus), `ldsm` 24 (v5: 12); 24 citiri de 128 biți (v5: 28), **4 scrieri** de 128 biți (v5: 12); 10 bariere (v5: 6); 19 904 B de cod | **CONFIRMAT** |
| A2-3 placa: programul dS −0,3…−1,3 ms pe pas (după A1); aceleași numere | — | **NOT TESTED** (de rulat) |

**Ce rămâne presupunere (spus cinstit):** că circuitele plăcii dau aceiași biți de două ori pentru aceleași cuvinte f16 în aceeași
ordine. Modelul nu poate dovedi asta; proba e rândul de pe placă (aceleași 10 pierderi și norme ca martorul).

**Socoteala octeților (CALCUL, `dp_bytes_not_moved` / `extra_bytes_read`):** la #513 lot 6, pe strat: **84 934 656 B** de dP nici
scriși, nici citiți înapoi (1,02 GB pe pas = planul); în plus se citesc din nou plăcile V (36 pe cap) și dO (8 pe cap): 51,9 MB pe strat
(0,62 GB pe pas) — o placă V a unui cap are 128 KiB, deci probabil vin din L2, nu din memorie (NECUNOSCUT până la placă). Plus 1 produs
pe placă (socotit în plan: +0,95…1,9 ms pe pas). Predicția A2-3 rămâne cum era scrisă.

**Legarea (ca la v5):** aceleași argumente, bloc, grilă, memorie comună, **aceleași 56 de registre** → OS-ul dă adresa lui v6 în
`train_step::Attn0Programs::v4`; QMD-ul lui v4 e valid. Nota: `integration/cyber-universe/C-173_A2_attn0-v6.md`.

**Nou pentru placă:** un program, `attn_back_tile0_tc_v6` (19 904 B, SHA-256 `57f30783…44a1a919`), aceleași intrări ca v5, de două ori
mai multe produse, de trei ori mai puține scrieri. Fără registre ale plăcii, fără firmware, fără memorie nouă. Nimic nu a rulat pe placă.

## 9. Rezultatul de pe placă: os-576 (sesiunea 357, 4 dec 2026) — A1 intră, A2 și B renunțate

Trei rânduri în aceeași pornire (martor v4 / `--pas-atentie-v5` / `--pas-atentie-v6`, lot 6, date reale; nota `docs/C-157_OS576.md`,
socoteala T380). Aceleași 10 pierderi și norme pe toate trei rândurile.

| # | Predicția (§4) | Rezultat (MĂSURAT / CALCUL) | Stare |
|---|---|---|---|
| A1-3 | dS 6,39 → 5,5–6,1 ms; pasul −0,3…−0,9 ms | dS 6,363 → **5,851 ms**; pasul 77,689 → **77,380 ms (−0,31)** | **CONFIRMAT** |
| A2-3 | dS −0,3…−1,3 ms față de v5 | dS **6,987 ms = +1,14 ms** față de v5; pasul 78,545 ms | **RATAT** (în rău) |
| Σ | atenția 15,0 → 11,5–14,1 ms | doar A1: atenția înapoi 11,79 → 11,32 ms | parțial |

**Hotărârea (regula §4):** v5 implicit sub `--pas-q8` și `--pas-v10`; v6 renunțat; **B nu se mai face**. Costul produsului în plus a
ieșit cât l-a socotit §8 (+0,95…1,9 ms; măsurat +1,14); octeții nemutați n-au adus aproape nimic — probabil (DEDUS) placa dP scrisă și
recitită imediat de același bloc stătea deja în L2. Lecția pentru planurile următoare: octeții care se întorc în același bloc la scurt
timp nu se socotesc ca trafic de memorie.

## 10. Partea a doua (centrul, 7 dec 11:35: „Adrian găsește 112 % puțin — întâi programul propriu pentru atenție”) — plan și predicții scrise ÎNAINTE de cod

Sesiunea Cyber-GPU 427, 7 dec 2026, în cloud, FĂRĂ placă. Socotelile: testul **T436**
(`crates/nvidia-ga104/tests/calc_c173_3_atentia_partea2.rs`). Cifrele plăcii = MĂSURAT (os-620, rândul martor
`ciclu-auto-20261207-1045.txt`, `--pas-q8`, lot 6; și os-576 pentru lecția A2); octeții = CALCUL din surse; timpii = DEDUS.

### 10.1 Ce spun cifrele de azi

| Programul (12 straturi, pe pas) | µs (os-620) | produse |
|---|---|---|
| `attn_fwd_tc` (înainte) | 3 135 | 3 (S, S din nou, P·V) |
| `attn_back_tile0_tc_v5` (dS; în profil apare `_v4`) | 5 856 | 1 |
| `attn_back_tile_tc16_v4` (dQ, dK, dV) | 5 428 | 3 |
| atenția întreagă | **14 419 = 20,5 %** din pasul plăcii de 70,25 ms (pe 3 dec era 19,2 %: restul s-a grăbit, atenția nu) | 7 |

- Programul înainte ajunge la **15,6 TFLOP/s** cu cele 3 produse: e limitat de calcul, un produs al lui costă ~1,05 ms pe pas (T436a).
- **Lecția A2** (os-576, T436b): A2 a scos 85 MB pe strat (dP scris în trecerea 1 și recitit în trecerea 2 **de același bloc**) și a pus un
  produs: +1,14 ms. Dacă produsul costă cât în programul înainte (1,05 ms), octeții scoși au valorat ~0 ms — au stat (în mare parte) în L2.
  Asta deschide oglinda lui A2, mai jos (F1).

### 10.2 Variantele, socotite

| Varianta | Ce | Biții | Socoteala (DEDUS) | Hotărârea |
|---|---|---|---|---|
| **F1** | `attn_fwd_tc` scrie S (f32, cum îl dă acumulatorul) în trecerea 1 exact unde trecerea 2 scrie P; trecerea 2 îl citește înapoi (același fir, aceeași adresă) în loc să încarce K și să refacă produsul | **aceiași** (S recalculat azi cu același cod = aceleași valori f32; scrierea / citirea f32 e exactă) | −1 produs (−1,05 ms), +85 MB pe strat scriși și reciți de același bloc (ca dP la A2): după lecția A2 +0…0,3 ms; fără ajutorul L2 +1,68 ms → între **−1,05 și +0,63 ms**; banda prezisă −0,3…−1,0 | **se face întâi** (un singur program, o opțiune `-DF1`) |
| **D1** | programul dS scrie dS deja rotunjit în f16 (aceeași rotunjire `float16_t` pe care `tc16_v4` o face azi la citire); `tc16` citește 8 numere pe citire de 128 biți în trecerile 0 și 1 | **aceiași** (o singură rotunjire, făcută mai devreme) | −21 MB scriși + −42,5 MB citiți pe strat = 0,76 GB pe pas (1,26 ms la viteza întreagă; `tc16` așteaptă mai mult latența decât banda, os-457) → **−0,3…−1,1 ms**; bufferul dS 75,5 → 37,7 MB | **a doua** (două programe: dS `-DH16`, `tc16_v5`) |
| **F** | FlashAttention-2 întreg: înainte cu maximul „din mers” (2 produse) + două programe înapoi fără adunări atomice (dK dV: 4 produse; dQ: 3) = 9 produse; termenul D = suma pe rând a lui dO∘O în locul lanțului `dot` de azi; P și dS nu mai există în memorie | **ALȚII** (alt drum al rotunjirilor: pierderile nu mai sunt aceleași cifre, doar apropiate) | 9 × 16,3 GFLOP la 11…15,6 TFLOP/s = 9,4–13,4 ms față de 14,4 → **−1,1…−5,0 ms** pe pas; eliberează **~0,98 GB** de VRAM la lot 6 (P al fiecărui strat 906 MB + dS 75,5 MB), dublu la lot 12 — se leagă cu punctul 2 al centrului (lotul mai mare) | **cere „da”-ul lui Adrian** (regula C-173 p.4: „aceleași numere sau nu intră”); 3 programe noi, ~4–6 sesiuni |
| F-exact | FlashAttention cu **aceiași** biți: înainte în două treceri (3), o trecere pentru `dot` în ordinea de azi (S, dP: 2), dK dV (4), dQ (3) = 12 produse | aceiași | 12,5–17,8 ms față de 14,4: cel mult −1,9 ms, probabil mai lent | **nu se face** |

### 10.3 Predicțiile (scrise ÎNAINTE de cod)

| # | Ce | Prezis | Încredere |
|---|---|---|---|
| F1-1 | SIMULARE: P scris = cel de azi bit cu bit pe toate formele aliniate (inclusiv placa diagonală); `att` = azi bit cu bit; între treceri bufferul P ține S exact (modelul firelor: fiecare fir citește în trecerea 2 doar cuvintele scrise de el în trecerea 1) | da | 85 % |
| F1-2 | listare NAK: registre ≤ cele de azi + 8, memoria comună ≤ cea de azi (27 648 B), 0 memorie locală; `hmma` pe placă de cheie: 2/3 din azi | da | 70 % |
| F1-3 | placa: `attn_fwd_tc` 3,135 → **2,1–2,8 ms**; pasul **−0,3…−1,0 ms**; aceleași 10 pierderi și norme ca martorul | da | 40 % |
| D1-1 | SIMULARE: cuvintele f16 ale lui dS = `float16_t` al dS-ului f32 de azi bit cu bit; `tc16_v5` dă dQ / dK / dV = `tc16_v4` bit cu bit pe toate formele aliniate (T multiplu de 8) | da | 85 % |
| D1-2 | listare: `tc16_v5` ≤ registrele lui `tc16_v4` + 8, programul dS `-DH16` ≤ 56 + 8 registre, 0 memorie locală | da | 65 % |
| D1-3 | placa: dS + dQKV 11,28 → **10,2–11,0 ms**; pasul **−0,3…−1,1 ms**; aceleași numere | da | 35 % |
| Σ | F1 + D1: atenția 14,42 → **12,3–13,8 ms**; pasul plăcii 70,25 → **~68,2–69,7 ms** (+0,9…+3,0 % simb/s) | da | 30 % |

**Regula de citire (scrisă acum, ca la celelalte):** aceleași numere (cele 10 pierderi și norme ale pasului) — altfel nu intră; câștig
≥ 0,3 ms → implicit sub `--pas-q8` și `--pas-v10`; 0,1–0,3 ms → opțiune; sub 0,1 → renunțat. F1 și D1 sunt independente (programe
diferite): pot sta în aceeași pornire pe rânduri separate, fiecare cu martorul lui.

### 10.4 Spus cinstit, pentru Adrian

Cu regula „aceleași numere” mai sunt în atenție **~1–3 ms** (F1 + D1). Câștigul mare (FlashAttention întreg, F) schimbă puțin
cifrele antrenării (ca la stările lui Adam în bf16): fără „da”-ul lui nu-l încep. Dacă spune „da”, comparația lui F se face față de
PyTorch pe Windows cu toleranțele oracolului mixt (1e-3 / 2e-3), nu bit cu bit, iar memoria eliberată (~1 GB la lot 6) se folosește
la punctul 2 (lotul mai mare). Sursele ideilor (citite ca specificație, nimic copiat): FlashAttention / FlashAttention-2 (arXiv
2205.14135, 2307.08691).

**Ordinea:** F1 (cod în sesiunea următoare: unealta NAK 26.3.1 refăcută în cloud, `attn_fwd_tc.comp -DF1`, modelul firelor în `gpu-sim`,
proba, nota pentru OS, rândul `--pas-atentie-f1`), apoi D1, apoi punctul 2 al centrului (lotul mai mare pe 8 biți, plan + predicții).
Nou pentru placă în acest pas: **nimic** (doar plan și socoteli).

## 11. Treapta F1 făcută în cloud (sesiunea 427, 7 dec 2026, ~12:20–12:35, FĂRĂ placă)

Planul și predicțiile §10 au fost urcate înainte de cod (`a2479cc`). Unealta NAK a doua (Mesa 26.3.1) refăcută în cloud;
**`attn_fwd_tc` și `attn_fwd_tc_pm` recompilate = aceiași octeți** (SHA-256 `ce2b2f22…7e929257`, `8794e57b…66acd3fe`), deci sursa fără
`-DF1` e neatinsă.

**Codul:** `tools/nak/attn_fwd_tc.comp` cu `-DF1`: în trecerea 1, după citirea lui S din memoria comună, fiecare fir scrie acel `vec4`
în `p` la cuvântul unde trecerea 2 scrie P; trecerea 2 (sub `#ifdef F1`) încarcă V, citește S înapoi (`Rw4`, o vedere citire-scriere a
lui `p`), o barieră, aritmetica P a zilei de azi, P în `p` și în memoria comună, Vᵀ, o barieră, O += P·V. `sh tools/nak/build2.sh
attn_fwd_tc_f1` / `attn_fwd_tc_f1_pm`; modulul `nvidia_ga104::attn_fwd_tc_f1` (doar adăugare). Modelul pe procesor rămâne
`attn_fwd_tc_on_cpu`: el păstra deja S din trecerea 1 (`fwd_tile_with`), deci descrie exact F1. Testul **T437**
(`crates/nvidia-ga104/tests/sim_c173_attn_fwd_f1.rs`) + 3 teste în modul.

| # | Rezultat | Stare |
|---|---|---|
| F1-1 (SIMULARE) P și att = azi bit cu bit; între treceri fiecare fir citește doar ce a scris | din formulele GLSL: fiecare fir scrie S în trecerea 1, îl citește în trecerea 2 și scrie P în **aceleași** 4 cuvinte; niciun cuvânt cu doi scriitori, toată placa acoperită (martorul negativ q ↔ m prins); sursa folosește o singură expresie de index; prin procesorul de comenzi `_f1` = `attn_fwd_tc` și `_f1_pm` = `attn_fwd_tc_pm` bit cu bit pe P, att și maximele parțiale (4 forme, NaN-ul de deasupra plăcii diagonale rămâne NaN); p nealiniat și d ≠ 64 refuzate fără scriere | **CONFIRMAT** (SIMULARE) |
| F1-2 listare: registre ≤ azi + 8, aceeași memorie comună, 0 locală; `hmma` 2/3 | **104 registre** (azi 120), 27 648 B, 0 memorie locală, 0 vărsări; `hmma` 48 → **32**; `fmul` / `fadd` / `mufu` aceleași (90 / 56 / 38), 0 `ffma`; scrieri de 128 biți 8 → 12; cele 4 citiri noi `strong.gpu` (nu calea constantă); bariere 13 → 9; 17 744 B de cod (azi 19 952) | **CONFIRMAT** |
| F1-3 placa: `attn_fwd_tc` 3,135 → 2,1–2,8 ms; pasul −0,3…−1,0 ms; aceleași numere | os-624 (7 dec 22:51): aceleași numere, dar `attn_fwd_tc` 3,145 → **4,866 ms**, pasul **+1,65 ms** (§23) | **RATAT** → renunțat |

**Ce rămâne presupunere (spus cinstit):** că S scris și recitit de același bloc stă (mai ales) în L2, ca dP la A2. Dacă nu, F1 poate ieși
mai lent (până la +0,6 ms, T436c) — atunci nu intră. Biții nu depind de asta.

**Nou pentru placă:** două programe (`attn_fwd_tc_f1` 17 744 B, SHA-256 `7d7122f4…ae557876`; `attn_fwd_tc_f1_pm` 19 904 B),
aceleași intrări ca azi, un produs mai puțin pe placă de chei. Fără registre ale plăcii, fără firmware, fără memorie nouă. Nimic nu a
rulat pe placă. Nota pentru OS: `integration/cyber-universe/C-173_F1_attn-fwd-f1.md` (rândul `--pas-atentie-f1`).

## 12. Treapta D1 făcută în cloud (sesiunea 427, 7 dec 2026, ~12:35–12:45, FĂRĂ placă)

Predicțiile D1-1…D1-3 erau scrise înainte de cod (§10.3, `a2479cc`). **v4, v5, v6, `tc16_v4`, `tc16_v4_pm` recompilate = aceiași octeți**
(sursele fără `-DH16` neatinse).

**Așezarea aleasă („jumătăți de rând”, fără memorie nouă):** cele 64 de numere f16 ale rândului i din placa jt stau la octeții
`4 (base + i·T + 64·jt) + 2·c` — primii 128 de octeți ai locului f32 al aceluiași rând de placă. Un fir scrie peste cuvinte f32 încărcate de
alte fire (T438a: 60 din 64 de jumătăți ale fiecărui rând, ~94 %), deci trecerea 2 a programului dS are o barieră pe placă de chei care ordonează și memoria
bufferului (`controlBarrier` cu `gl_StorageSemanticsBuffer`; în listare `membar` lângă fiecare `bar.sync`): toate firele își încarcă dP
înainte ca cineva să suprascrie. Ceilalți 128 de octeți păstrează dP; nimeni nu-i citește (T438c: NaN pus acolo → aceiași dQ/dK/dV).
Varianta cu buffer separat (37,7 MB) ar fi cerut OS-ului o zonă nouă și un argument nou — evitată.

**Codul:** `attn_back_tile0_tc_v4.comp -DH16` (aduce V5; trecerea 2 într-o buclă peste jt ≤ bx — în stânga selecțiile diagonalei sunt
toate adevărate, deci aceleași valori), `attn_back_tile_tc16_v4.comp -DH16` (trecerile 0 și 1 citesc 4 numere f16 pe citire de 64 biți și
le lărgesc exact la f32; rotunjirea de azi le dă înapoi aceleași), `_h16_pm` cu `-DPMAX`. Modulul `nvidia_ga104::attn_back_h16` (doar
adăugare); modelele `gpu_sim::cmdproc::attn_back_tile0_tc_h16_on_cpu`, `attn_back_tile_tc16_h16_on_cpu`, `_h16_pm_on_cpu` (adăugări; în
interior `attn_back_tile_tc_on_cpu` și `_tc16_v4_pm_on_cpu` au primit câte un ajutor comun, comportament neschimbat). Testul **T438**
(`crates/nvidia-ga104/tests/sim_c173_attn_h16.rs`) + 3 teste în modul.

| # | Rezultat | Stare |
|---|---|---|
| D1-1 (SIMULARE) jumătățile = f16 al dS de azi; dQ/dK/dV = azi bit cu bit | prin procesorul de comenzi, câte două lansări: (v5 → `tc16_v4`) și (`h16` → `tc16_h16`) dau **aceiași biți dQ/dK/dV** pe 4 forme (T = 64…256, B, H = 1–2), `_pm` și aceleași maxime parțiale; fiecare jumătate = `f32_to_f16` al dS-ului de azi la j ≤ i, 0 deasupra; plăcile din dreapta diagonalei neatinse (NaN); firele: fiecare jumătate scrisă o dată, citită exact de încărcătorul dQKV; T = 68 și dS nealiniat refuzate fără scriere | **CONFIRMAT** (SIMULARE) |
| D1-2 listare: registre ≤ azi + 8, 0 memorie locală | dS: **56** (= v5), 33 792 B, aceleași `hmma` / `ffma` (lanțul `dot`), 4 scrieri de 128 + 4 de 64 biți (v5: 12 de 128), o barieră în plus; dQKV: **64** (azi 72), 16 KiB, aceleași `hmma` și `f2fp.pack_ab`, 4 citiri de 64 biți + 16 `f2f.f32.f16` (lărgirea exactă); `_pm` la fel; 0 memorie locală, 0 vărsări | **CONFIRMAT** |
| D1-3 placa: dS + dQKV 11,28 → 10,2–11,0 ms; pasul −0,3…−1,1 ms; aceleași numere | os-624 (7 dec 23:08): aceleași numere, dar dS + dQKV 11,315 → **11,917 ms**, pasul **+0,55 ms** (§23) | **RATAT** → renunțat |

**Ce rămâne presupunere:** că `F2FP.PACK_AB` rotunjește la fel în ambele programe (aceeași instrucțiune — așa crede și modelul de azi) și
că bariera ordonează memoria bufferului pe placă (scrisă cu semantica cerută de Vulkan; NAK pune `membar`). Proba: rândul de pe placă.

**Nou pentru placă:** trei programe (dS 16416 B `67af1636…`, dQKV 17936 B `958ed4fe…`, dQKV `_pm` 22912 B `e316d19a…`), aceleași intrări,
fără registre ale plăcii, fără firmware, fără memorie nouă. Nimic nu a rulat pe placă. Nota pentru OS:
`integration/cyber-universe/C-173_D1_attn-ds-f16.md` (rândul `--pas-atentie-h16`, **amândouă programele deodată**).

## 13. FlashAttention întreg (F) — aprobat de Adrian: planul și predicțiile (scrise ÎNAINTE de cod)

**Sesiunea 429, 7 dec 2026, ~14:15 (ora României), în cloud, FĂRĂ placă.** Comanda: hub `COMENZI.md`, centrul 13:15 — Adrian „Da
flash” (și `DECIZII.md` 13:15): F se face; cifrele atenției pot ieși puțin diferite, dar **în toleranțele oracolului** (comparat cu
PyTorch pe Windows), ca la bf16 pentru Adam; F1 + D1 se leagă întâi, F după, cu predicția scrisă înainte și rândul de test pentru OS;
lotul mai mare folosește memoria eliberată. Socotelile: testul **T440** (`crates/nvidia-ga104/tests/calc_c173_f_flash.rs`, CALCUL;
timpii = profilul MĂSURAT os-620 și costul unui produs din T436a; mărimile arenei din `Plan::bytes`; efectele = DEDUS).

### 13.1 Ce se schimbă față de azi

Azi atenția ține în memoria plăcii, pe fiecare strat, matricea P [B, H, T, T] în f32 (de la dus până la întoarcere) și dS f32 (un
buffer comun). FlashAttention (FA-2) nu mai păstrează P: la dus ține pe fiecare rând doar **log-sum-exp** (un număr pe rând), iar la
întoarcere refăcea P din Q, K și acel număr. Pentru „suma pe rând” a întoarcerii folosește **D = Σ dO∘O** (egal matematic cu lanțul
`dot` de azi, alți biți). De aici „alte cifre”: P refăcut la întoarcere nu are exact biții de la dus (maximul „din mers” la dus,
log-sum-exp-ul final la întoarcere), iar D adună alți termeni. Diferențele sunt de ordinul rotunjirilor f32 (≪ rotunjirea f16 a
produselor), deci mult sub toleranța oracolului — asta e predicția F-1 de mai jos.

### 13.2 Varianta aleasă: F7 (7 produse), nu FA-2 „ca în carte” (F9)

| Varianta | Programele | Produse | Memorie [B,H,T,T] | Atenția pe pas (lot 6, T440a) |
|---|---|---|---|---|
| azi (os-620) | `attn_fwd_tc` (3) + dS v5 (1) + dQKV `tc16_v4` (3) | 7 | P f32 pe strat (906 MB) + dS f32 (75,5 MB) | **14,42 ms** (MĂSURAT) |
| F9 (FA-2 din articol) | înainte (2) + dK dV pe placă de chei (4) + dQ pe placă de rânduri (3: S, dP, dS·K refăcute) | 9 | nimic | 9,4–13,3 ms |
| **F7 (aleasă)** | înainte (2) + dK dV pe placă de chei (4, scrie și dS în f16) + dQ = dS·K (1, citește dS f16) + D (mic) | **7** | doar dS f16, buffer comun (37,7 MB la lot 6) | **7,7–12,2 ms** |

F7 bate F9 la ambele capete: cele două produse în plus ale lui F9 (~2,1–3,0 ms) costă mai mult decât dus-întorsul lui dS f16 (doar
plăcile sub diagonală: 21 MB scriși + 21 MB citiți pe strat = **0,84 ms** pe pas la viteza întreagă a memoriei). Fără adunări atomice
(ordinea sumelor nu depinde de placă de la o rulare la alta): fiecare bloc își scrie rândurile lui, ca azi.

**Programele (toate noi, scrise de noi; ideile din FA-2 citite ca specificație):**
1. `attn_fwd_fa` (+ `_pm` pentru `-pmax`) — un bloc pe placă de 64 de rânduri, o singură trecere peste plăcile de chei kt ≤ rt:
   S = Q·Kᵀ, maximul și suma „din mers” (O se reîntinde când crește maximul), O += P·V; la sfârșit `att` = O / l și
   **lse** (log-sum-exp în baza 2, un f32 pe rând). P nu se scrie. Aceleași argumente ca `attn_fwd_tc` + adresa lui lse.
2. `attn_dsum` — D[b, h, t] = Σ_e dO·O pe cele 64 de coloane ale capului (un fir pe rând, ordinea coloanelor 0…63).
3. `attn_back_kv_fa` — un bloc pe placă de 64 de **chei**, peste plăcile de rânduri qt ≥ kt: S din nou, P = ex2(S·scale·log2e − lse),
   dV += Pᵀ·dO, dP = dO·Vᵀ, dS = P·(dP − D)·scale, dK += dSᵀ·Q; dS scris în f16 („jumătățile de rând” ale lui D1, aceeași așezare).
4. dQ = dS·K — trecerea 0 a lui `attn_back_tile_tc16_v4.comp -DH16` (D1), sub o opțiune nouă `-DDQ_ONLY` (fără trecerile dK, dV).
   Codul de citire a jumătăților f16 există deja și e probat (T438).

### 13.3 Memoria (T440b) — lotul 12 fără „P refăcut”

Pe secvență arena scade de la **532,05 MiB la ~382,3 MiB** (−144 MiB P, −6 MiB jumătatea lui dS, +0,3 MiB lse și D). La lot 6 se
eliberează **~0,88 GiB** (arena 4 689 → 3 790 MiB). În cei 7 474 MiB liberi ai plăcii: **lot 12 încape cu ~600 MiB liberi, lot 13 cu
~190 MiB, lot 14 nu** (lipsesc ~220 MiB). Deci F **înlocuiește** pasul 2 din `C-173_LOT_MARE_PLAN.md` §5 („P refăcut”): nu-l mai fac.

### 13.4 Predicțiile (scrise ÎNAINTE de cod)

| # | Ce | Prezis | Încredere |
|---|---|---|---|
| F-1 | PROCESOR (oracolul F7 în `gpu_compute`, aceleași rotunjiri f16 ale produselor ca programele): față de atenția în f64, eroarea lui F7 pe `att`, dQ, dK, dV **nu e mai mare de 1,5 ×** decât eroarea modelului de azi (`attn_fwd_tc` + dS + `tc16`) pe aceleași date; F7 față de azi: abatere relativă (normă) ≤ **2e-3** pe `att` și pe dqkv | da | 80 % |
| F-2 | PROCESOR: lse = log2(Σ ex2(…)) al rândului cu ≤ 4 ulp față de f64; D = lanțul `dot` de azi cu abatere relativă ≤ 1e-5 | da | 80 % |
| F-3 | SIMULARE: fiecare program pe modelul firelor = oracolul F7 **bit cu bit** (aceeași ordine a sumelor); forme nealiniate refuzate fără scriere; martorul negativ (o greșeală pusă intenționat) prins | da | 75 % |
| F-4 | listare NAK: `attn_fwd_fa` ≤ 128 registre, `attn_back_kv_fa` ≤ **168** (2 blocuri pe SM nu sunt garantate: 4 acumulatori 16 × 64 pe warp), 0 memorie locală, 0 vărsări | da | 50 % |
| F-5 | SIMULARE, pasul întreg #513 (modelul mic și M513 scurt): cu F7 pierderile și normele **în toleranțele oracolului mixt** (1e-3 relativ pe pierdere, 2e-3 pe normă) față de pasul de azi, pe 10 pași | da | 70 % |
| F-6 | placa: atenția 14,42 → **7,7–12,2 ms** (−2,2…−6,7 ms); pasul lot 6 70,25 → **63,5–68,0 ms** (+3,3…+10,6 % simb/s, 115–124 % din Windows); cele 10 pierderi în toleranța oracolului față de martor | da | 35 % |
| F-7 | placa: arena la lot 6 = 3 790 MiB (±2); **lot 12** urcă, pasul **112,9–128,7 ms**, **+9,2…+24,5 %** simb/s față de martorul lot 6 (122–139 % din Windows) | da | 35 % |

Benzile de timp sunt largi cu bună știință (lecțiile os-566 / os-568 / os-576): cel mai incert e programul dK dV (4 produse, mulți
acumulatori — poate merge cu un singur bloc pe SM, capătul lent al benzii).

**Regula de citire (scrisă acum):** (1) numerele: dacă F-5 sau pierderile de pe placă ies **în afara toleranțelor oracolului**, F nu
intră, oricât de rapid ar fi. (2) timpul: câștig ≥ 1,0 ms pe pas la lot 6 → F devine implicit sub `--pas-q8` / `--pas-v10` (după „da”-ul
lui Adrian, care e dat); 0,3–1,0 ms → intră doar pentru lotul mare (memoria); sub 0,3 ms → doar memoria contează: lot 12 față de
adunarea lot 6 × 2 decide. (3) F1 și D1 rămân valabile pentru drumul „aceleași numere” (probe, martori).

### 13.5 Pașii (≈ 4–6 sesiuni) și ce e nou pentru placă

| Pas | Ce | Unde | Nou pentru placă |
|---|---|---|---|
| **F-a** | oracolul F7 pe procesor (`gpu_compute::attn_flash`): înainte (lse), D, dK dV + dS f16, dQ — în ordinea programelor; proba F-1, F-2 | sesiunea 429 | nimic |
| F-b | unealta NAK 26.3.1 refăcută în cloud; `attn_fwd_fa` (+ `_pm`), modelul firelor în `gpu-sim`, F-3 / F-4 pentru el | următoarea | 1–2 programe |
| F-c | `attn_dsum` + `attn_back_kv_fa`, modelul firelor, F-3 / F-4 | | 2 programe |
| F-d | dQ (`tc16_v4 -DH16 -DDQ_ONLY`), `Plan::with_flash` (fără P pe strat, dS f16, zonele lse și D), pasul întreg în SIMULARE (F-5), arena (T440b pe `Plan::bytes`) | | 1 program |
| F-e | nota pentru OS: rândurile `--pas-atentie-fa` (lot 6, cu martor) și `--lot-513 12 --pas-atentie-fa` | | — |

Nimic din F nu atinge registrele plăcii sau firmware-ul; doar programe noi de calcul și altă împărțire a arenei. Sursele ideilor
(citite ca specificație, nimic copiat): FlashAttention / FlashAttention-2 (arXiv 2205.14135, 2307.08691) — recalcularea lui P din
log-sum-exp, D = rowsum(dO∘O), bucla peste plăcile de chei la dK dV. Codul nostru pornește de la programele noastre de azi.

## 14. Pasul F-a făcut: oracolul F7 pe procesor (sesiunea 429, 7 dec 2026, ~14:15–14:25, FĂRĂ placă)

Planul și predicțiile §13 au fost urcate înainte de cod (`2ffebeb`). **Codul:** modulul `gpu_compute::attn_flash` (doar adăugare):
`fwd` (o trecere, maximul și suma „din mers”, O reîntins, `att` și **lse** în baza 2), `dsum` (D = Σ f16(dO)·O, lanț `ffma` pe
e = 0…63), `back` (pe placă de chei: S din nou, P = ex2(x·log2e − lse), dV += Pᵀ·dO, dP = dO·Vᵀ, dS = (P·(dP − D))·scale, dK += dSᵀ·Q,
dS scris în f16; apoi dQ = Σ dS·K din dS-ul f16). Produsele: operanzii rotunjiți la f16, sumele f32 pe pași de 16 cu sumatorul
potrivit în os-335 (ca modelele de azi). Variante cu greșeli puse intenționat (`no_rescale`, `no_diag_mask_back`). Testul **T441**
(`crates/gpu-compute/tests/c173_f_flash_oracle.rs`), comparat cu atenția în f64 pe aceleași intrări rotunjite la f16 și cu lanțul
modelelor de azi (`attn_fwd_tc` → dS → `tc16`), 4 forme (T = 64…256, B = 1–2, H = 1–2; două cu cheile crescând de-a lungul rândului,
ca maximul să crească și reîntinderea lui O să lucreze).

| # | Rezultat (PROCESOR) | Stare |
|---|---|---|
| F-1 | eroarea față de f64 (normă relativă), azi → F7: `att` 1,8–2,0e-4 → **1,35–1,47e-4** (mai bun: P nu mai trece prin f32 → f16 de două ori), dQ 2,05–2,25e-4 → 2,06–2,47e-4, dK 1,97–2,14e-4 → 2,02–2,30e-4, dV la fel (aceleași P f16 · dO); cel mai rău raport F7 / azi **1,10** (≤ 1,5 prezis); F7 față de azi ≤ **2,5e-4** (≤ 2e-3 prezis) | **CONFIRMAT** |
| F-2 | lse față de f64: cel mult **7 ulp** (prezis ≤ 4); D față de lanțul `dot` de azi **1,4e-4** (prezis ≤ 1e-5) | **RATAT** (benzi prea strânse) |
| greșelile puse | fără reîntinderea lui O sau fără masca diagonalei la întoarcere: eroarea > 1e-2 (prinse); dS f16 = 0 deasupra diagonalei; valori în afara f16 refuzate | PASS |

**De ce F-2 a ratat (spus cinstit):** lse urmează erorile sumelor f32 ale lui S (câteva ulp, amplificate de log). D folosește O, în
care P a trecut prin f16 — asta e schimbul cunoscut al lui FlashAttention; `dot`-ul de azi folosește P în f32. Față de valoarea exactă
D e la 1,4e-4, `dot`-ul de azi la 4e-7. Am încercat o singură schimbare, înainte de orice program: D cu dO rotunjit la f16 (cum îl văd
produsele) — a coborât abaterea lui D de la 2,5e-4 la 1,4e-4 și a adus dQ / dK de la 1,17 × la 1,10 × eroarea de azi; rămâne așa în
plan (`attn_dsum` rotunjește dO). Ce contează pentru Adrian (F-1) ține: gradientele ies la fel de aproape de f64 ca azi.

**Nou pentru placă:** nimic (doar oracolul pe procesor). **Următorul pas (F-b):** unealta NAK 26.3.1 refăcută în cloud (~20 min +
pachetele), `attn_fwd_fa.comp` (+ `_pm`), modelul firelor în `gpu-sim` = oracolul `attn_flash::fwd` bit cu bit (F-3), listarea (F-4).

## 15. Pasul F-b făcut: `attn_fwd_fa` (+ `_pm`) în SIMULARE (sesiunea 430, 7 dec 2026, ~15:11–15:35, FĂRĂ placă)

**Unealta:** Mesa 26.3.1 (NVK + NAK) refăcută în cloud cu `sh tools/nak/build2.sh mesa` (~17 min); `attn_fwd_tc` recompilat a ieșit
**identic** (aceeași sumă `ce2b2f22…`), deci unealta e aceeași. **Programul** `tools/nak/attn_fwd_fa.comp` (scris de noi, pornind
de la `attn_fwd_tc.comp`): o singură trecere peste plăcile de chei; pe fiecare placă S = Q·Kᵀ, maximul rândului (4 fire, `shuffle`),
corecția corr = ex2((m − mn)·log2e), sumele pe sferturi de rând, P în f16 în memoria partajată, **O·corr** și O += P·V. Problema
cunoscută (rândul unui element de acumulator nu e definit în `GL_KHR_cooperative_matrix`) e ocolită așa: corecția fiecărui rând se
scrie într-un tabel mic (64 de rânduri × 8 cuvinte), iar acumulatorii se înmulțesc element cu element cu un acumulator **încărcat** din
acel tabel — încărcarea pune factorul fiecărui rând exact unde sunt elementele acelui rând, oricum le-ar așeza placa. La sfârșit
att = O·(1/L) (același tabel) și lse = m·log2e + log2(L), scris de firul q = 0. **Argumentele** = cele 44 de octeți ai lui
`attn_fwd_tc`, a doua adresă e **lse** (în locul lui p); P nu se scrie nicăieri.

**Oracolul** (`gpu_compute::attn_flash`) a primit forma programului: suma rândului ținută ca **4 sume pe sferturi** (firul q adună
coloanele 4q + 16m + i), unite o dată la sfârșit, și pașii de zerouri de după diagonală săriți la P·V (`fwd_tile`, pe care îl
cheamă și modelul din `gpu-sim`). T441 rerulat: aceleași verdicte (F-1 confirmat, aceleași cifre la a treia zecimală).

| # | Rezultat | Stare |
|---|---|---|
| F-3 (pentru `attn_fwd_fa`) | prin QMD + pushbuffer, modelul `attn_fwd_fa_on_cpu` = oracolul **bit cu bit** pe att și lse, 5 forme (T = 64…256, B 1–2, H 1–2, două cu cheile crescând, ca O să fie reîntins); nimic scris în afara lui att și lse; `_pm` = aceleași + maximele parțiale; greșeala pusă (fără reîntinderea lui O) dă > 1e-2 și e prinsă; lse nealiniat / peste att / d ≠ 64 refuzate fără scriere (T442a–e) | **CONFIRMAT (SIMULARE)** |
| F-4 (pentru `attn_fwd_fa`) | prima compilare: **144 de registre** (un singur bloc pe SM) — ratat; mutând citirea lui V după S și citirea lui K următor în timpul lui P·V: **128 registre** (2 blocuri pe SM, exact la limită), 0 memorie locală, 0 vărsări, 29 696 B partajată; 32 `hmma` pe placă de chei (2 produse; `attn_fwd_tc` 48), 17 `mufu.exp2` + `log2` + `rcp`, 0 `ffma`, 4 scrieri globale de 128 biți (doar att) | **CONFIRMAT** (după o schimbare) |

**Spus cinstit:** „modelul = oracolul bit cu bit” e adevărat prin construcție (modelul cheamă aceeași funcție); testul dovedește drumul
lansării (argumentele, perechile de plăci, ce se scrie și unde), iar potrivirea program ↔ model e verificată pe sursă și pe listare
(ordinea sumelor pe sferturi, tabelul, numărul de produse și de `mufu`), nu rulând programul. Ce face placa se vede doar pe placă.
Varianta fără citiri înainte (104 registre) rămâne de rezervă dacă 128 se dovedește prea strâns.

**Nou pentru placă (când se va lega, la F-e):** 2 programe (`attn_fwd_fa` 14 720 B, SHA-256 `5dffa543…2769616c`; `attn_fwd_fa_pm`
17 008 B, `0a9edd50…f39d20d6`), memorie partajată 29 696 B (+2 KiB față de azi), niciun registru al plăcii. **Nimic de legat încă:**
singur, programul înainte nu ajută (întoarcerea de azi citește P). **Următorul pas (F-c):** `attn_dsum` + `attn_back_kv_fa`, modelul,
F-3 / F-4 pentru ele.

## 16. Pasul F-c făcut: `attn_dsum` + `attn_back_kv_fa` în SIMULARE (sesiunea 432, 7 dec 2026, ~17:15–17:45, FĂRĂ placă)

**Unealta:** Mesa 26.3.1 refăcută în cloud (`sh tools/nak/build2.sh mesa`, cu pachetele din capul scriptului); `attn_fwd_fa`
recompilat a ieșit **identic** (`5dffa543…`), deci unealta e aceeași.

**`attn_dsum`** (`tools/nak/attn_dsum.comp`, scris de noi): un bloc de 256 pe (placă de 64 de rânduri, cap, secvență); dO
(rotunjit la f16) și O urcă în memoria partajată în rânduri cu un cuvânt în plus (33 / 65: fără conflicte de bănci), apoi firele
0…63 merg pe rândul lor: D = Σ_e f16(dO)·O, e crescător. NAK a făcut din primul `fma(a, b, 0)` un `fmul.ftz` (aceeași valoare,
în afară de semnul unui zero exact) — **oracolul a fost potrivit la fel** (primul pas = înmulțire), T441 rerulat: aceleași verdicte.
Listarea: **48 registre**, 0 memorie locală, 0 vărsări, 25 088 B partajată, 1 `fmul` + 63 `ffma`, 8 citiri de 128 biți, o scriere.
SHA-256 `7ce94da4…126883b5`.

**`attn_back_kv_fa`** (`tools/nak/attn_back_kv_fa.comp`, scris de noi, pornind de la `attn_fwd_fa.comp`): un bloc pe pereche de
plăci de chei (kt și nt − 1 − kt, ca perechile lui `attn_fwd_fa`: fiecare bloc face nt + 1 plăci de rânduri). K și V trec o dată
prin memoria partajată în **registre** (fiecare warp își ține cele 16 fragmente Kᵀ și 16 Vᵀ ale celor 32 de coloane de chei ale
lui); apoi, pe fiecare placă de rânduri qt ≥ kt, în ordine: Q și dO (citite din timp) → partajată f16; S = Q·Kᵀ și dP = dO·Vᵀ;
S, apoi dP, trec pe rând prin aceeași zonă f32 ca fiecare fir să-și ia cele 16 valori ale rândului; x = S·scale,
P = ex2(x·log2e − lse), dS = (P·(dP − D))·scale (j ≤ i pe placa diagonalei, 0 deasupra), P și dS în f16; dS scris și în
memorie, în **jumătățile de rând ale lui D1** (citite deja de trecerea dQ `tc16_v4 -DH16`); dV += Pᵀ·dO, dK += dSᵀ·Q (toate cele
4 trepte de 16 ale plăcii de rânduri, zerourile incluse, ca oracolul). La sfârșit dV și dK ies prin zona f32 cu scrieri de 128 biți.
Argumentele: 64 de octeți la 0x700 (qkv, dout, lse, dsum, ds, dqkv, t, c, heads, scale).

**Memoria partajată:** prima formă (K, V, Q, dO, S, dP toate în partajată) cerea 71 680 B — peste limita de 48 KiB pe bloc a lui
NVK, pe care o respectă codificarea noastră a QMD. Forma finală: **45 056 B** (K / V în registre, S și dP pe rând prin aceeași zonă).

| # | Rezultat | Stare |
|---|---|---|
| F-3 `attn_dsum` (T445a–d) | modelul = oracolul **bit cu bit**, 5 forme (T 64…512, B 1–2, H 1–3); nimic scris în afara lui D; greșeala pusă (dO nerotunjit la f16) prinsă; refuzurile (D nealiniat, d ≠ 64, D peste O, grila prea mare) fără scriere | **CONFIRMAT (SIMULARE)** |
| F-3 `attn_back_kv_fa` (T446a–d) | modelul = oracolul `back` **bit cu bit** pe coloanele dK, dV și pe dS f16 (fiecare placă kt ≤ qt), 5 forme (T 64…256, nt impar inclus, B 1–2, H 1–2, cu și fără chei crescătoare); coloanele dQ, a doua jumătate a fiecărui segment al lui dS și plăcile de deasupra diagonalei neatinse; greșeala pusă (fără masca diagonalei) prinsă; refuzurile fără scriere | **CONFIRMAT (SIMULARE)** |
| F-4 `attn_back_kv_fa` (prezis ≤ 168 registre) | **255 registre**, 0 memorie locală, 0 vărsări, 45 056 B partajată, 64 `hmma` pe placă de rânduri (4 produse), 0 `ffma`, 16 `mufu` | **RATAT** — un singur bloc pe SM |

**Spus cinstit:** (1) ca la F-b, „modelul = oracolul bit cu bit” e adevărat prin construcție; testul dovedește drumul lansării
(argumentele, perechile, ce se scrie și unde), iar potrivirea program ↔ oracol e verificată pe sursă și pe listare (ordinea
sumelor, numărul de produse și de `mufu`, `fmul`-ul de la D), nu rulând programul. (2) **F-4 ratat:** 255 de registre (fragmentele
K / V ținute, 64 de registre, și dK / dV, 32) → un bloc de 256 de fire pe SM, adică 8 warp-uri pe SM. Am încercat o singură
schimbare: fără citirea din timp a lui Q / dO → 224 de registre, tot un bloc pe SM, deci citirea din timp rămâne. Asta e capătul
lent al benzii F-6 (scris înainte ca risc). Dacă placa arată că programul așteaptă, varianta următoare e 128 de fire pe bloc cu
fragmentele pe jumătate. (3) **Memoria lui dS:** jumătățile de rând ale lui D1 stau într-un buffer de mărimea f32 (B·H·T²·4), nu
de jumătate cum am socotit în T440b; la F-d fie păstrez bufferul întreg (+6 MiB pe secvență: lot 12 tot încape, ~530 MiB liberi în
loc de ~600), fie strâng așezarea (cere o schimbare în trecerea dQ). Hotărăsc la F-d, cu socoteala pe `Plan::bytes`.

**Nou pentru placă (când se va lega, la F-e):** 2 programe — `attn_dsum` 5 776 B (SHA-256 `7ce94da4…126883b5`) și
`attn_back_kv_fa` 17 856 B (`88de7a4c…5d1ff2cf`); niciun registru al plăcii. **Nimic de legat încă:** fără dQ și fără `Plan::with_flash` drumul nu e întreg. **Următorul pas (F-d):**
dQ (`tc16_v4 -DH16 -DDQ_ONLY`), `Plan::with_flash` (fără P pe strat, lse, D, dS), pasul întreg în SIMULARE (F-5), arena.

## 17. Pasul F-d, partea 1 făcută: trecerea dQ (`attn_back_tile_tc16_h16_dq`) și toată atenția F7 în SIMULARE (sesiunea 433, 7 dec 2026, ~18:11–18:30, FĂRĂ placă)

**Unealta:** Mesa 26.3.1 refăcută în cloud (`sh tools/nak/build2.sh mesa`, pachetele din capul scriptului, ~10 min); cinci programe
existente recompilate (`attn_back_tile_tc16_h16`, `_h16_pm`, `tc16_v4`, `tc16_v4_pm`, `attn_fwd_fa`) au ieșit **identice** (git nu vede
nicio schimbare în `tools/nak/out2/`), deci unealta e aceeași și noile rânduri din sursă nu schimbă programele de azi.

**Programul:** `tools/nak/attn_back_tile_tc16_v4.comp` a primit opțiunea `-DDQ_ONLY` (doar împreună cu `-DH16`, fără `-DPMAX` —
amândouă verificate de preprocesor): bucla trecerilor rulează doar trecerea 0, **dQ = dS·K** din jumătățile de rând f16 scrise de
`attn_back_kv_fa`. p și dout nu se citesc, coloanele dK / dV ale lui dqkv nu se scriu. Argumentele, grila și QMD-ul = ale lui D1
(`tc16_v4::cbuf`, modul 1). `sh tools/nak/build2.sh attn_back_tile_tc16_h16_dq` → 17 344 B, SHA-256 `5351d850…5ca44c`.
Listarea: **64 registre** (ca D1), 0 memorie locală, 0 vărsări, 16 384 B partajată, aceleași citiri / produse / conversii f16 pe placă
ca D1 (corpul buclei e același cod; NAK păstrează ramurile trecerilor 1 / 2, care nu se mai iau — de aici doar −592 B).

**Modelul:** `gpu_sim::cmdproc::attn_back_tile_tc16_h16_dq_on_cpu` = trecerea 0 a modelului D1 (dS citit din jumătățile de rând, dQ
din `gpu_compute::attn_tc::model` cu P și dO zero), scrie doar coloanele dQ ale plăcilor de rânduri din grilă.

| # | Rezultat (T447, `crates/nvidia-ga104/tests/sim_c173_attn_flash_dq.rs`) | Stare |
|---|---|---|
| T447a | sursa (gărzile, o trecere), scriptul, listarea = D1 la registre / partajată / instrucțiuni, programul diferit de D1 și de `tc16_v4` | PASS |
| T447b (F-3 pentru dQ) | `attn_back_kv_fa` apoi trecerea dQ, prin QMD + pushbuffer: **tot dqkv = oracolul `attn_flash::back` bit cu bit**, 5 forme (T 64…256, nt impar, B 1–2, H 1–2, cu și fără chei crescătoare); bufferul P / dO plantat cu NaN rămâne neatins | **CONFIRMAT (SIMULARE)** |
| T447c | **toată atenția F7, 4 lansări** (`attn_fwd_fa` → `attn_dsum` → `attn_back_kv_fa` → dQ): att, lse, D și dqkv = lanțul oracolului bit cu bit, 5 forme | **CONFIRMAT (SIMULARE)** |
| T447d | greșelile puse: grila dQ cu o placă de rânduri lipsă (placa rămâne nescrisă, prinsă); oracolul fără masca diagonalei → dQ la > 1e-2 | PASS |
| T447e | refuzurile fără scriere: T = 96, dS nealiniat, grila peste T / 64 sau peste H | PASS |

**Spus cinstit:** ca la F-b / F-c, „modelul = oracolul bit cu bit” vine din construcție (modelul D1 al trecerii 0 și oracolul F7 fac
aceeași sumă `prod_into` din aceleași jumătăți f16) — testul dovedește drumul lansărilor (argumentele, ce se citește și ce se scrie,
ordinea celor 4 programe) și că cele două modele de dQ, scrise separat, dau aceiași biți. Ce face placa se vede doar pe placă.

**Nou pentru placă (când se va lega, la F-e):** 1 program — `attn_back_tile_tc16_h16_dq` 17 344 B (SHA-256 `5351d850…5ca44c`).
Cu el, atenția F7 are toate cele 4 programe (`attn_fwd_fa` / `_pm`, `attn_dsum`, `attn_back_kv_fa`, `attn_back_tile_tc16_h16_dq`).
Niciun registru al plăcii. **Nimic de legat încă:** lipsește punerea în pas. **Următorul pas (F-d, partea 2):** `Plan::with_flash`
(fără P pe strat; zonele lse și D; bufferul dS — hotărârea §16 (3): întreg, de mărime f32, sau strâns), pasul întreg #513 în
SIMULARE pe 10 pași (F-5) și arena pe `Plan::bytes` (T440b refăcut). Notă: `attn_back_kv_fa` nu are formă `_pm`; sub `-pmax`
maximele parțiale ale lui dqkv (perechea qkv) trebuie făcute altfel sau `-pmax` rămâne doar pe partea înainte — de hotărât la F-d 2.

## 18. Pasul F-d, partea 2a: arena `Plan::with_flash` — plan și predicții (scrise ÎNAINTE de cod, sesiunea 433, ~18:35)

**Hotărârea §16 (3):** bufferul dS rămâne **întreg, de mărimea f32** (B·H·T²·4, comun tuturor straturilor), cu jumătățile de rând ale
lui D1 în el — fără nicio schimbare în trecerea dQ (deja probată în T438 / T447). Costul: +6 MiB pe secvență față de T440b.

**Ce face `Plan::with_flash`** (doar adăugare; planurile fără ea au aceleași adrese, octet cu octet): același plan (programe, plăci,
lipiri, m / v, rezident sau nu, recalculare, cele două locuri ale lotului) refăcut cu `layers[l].p` = **lse** al stratului
(B·H·T f32 în loc de B·H·T² f32) și o zonă nouă **`dsum`** (D, B·H·T f32, comună), așezată după dS. Cere d = C / H = 64 și T multiplu
de 64 (regula programelor F7). **Lista de lansări încă nu există** (partea 2b): până atunci `step` / lista mixtă **refuză** un plan
flash, cu mesaj — nimic nu poate scrie P de azi într-un buffer de mărimea lui lse.

| # | Ce (CALCUL pe `Plan::bytes`, M513, T = 512, testul T448) | Prezis |
|---|---|---|
| A-1 | pe secvență: 532,05 → **388,3–388,4 MiB** (−144 P, +0,28 lse, +0,02 D) | da |
| A-2 | lot 6: arena 4 688,7 → **~3 824 MiB** (−864,6…−865 MiB) | da |
| A-3 | în cei 7 474 MiB MĂSURAȚI liberi (aceleași zone și rezervă ca T440b): lot 12 încape cu **~520–535 MiB**, lot 13 cu **~100–125 MiB**, lot 14 **nu** încape | da |
| A-4 | planurile fără `with_flash` (lot 2 / 6 / 9, cu și fără recalculare / rezident): `bytes()` și adresele neschimbate | da |
| A-5 | un plan flash cere lista: refuzat cu mesaj (nicio listă parțială) | da |

### 18.1 Rezultatul (sesiunea 433, ~18:40–19:00, CALCUL pe `Plan::bytes`, testul T448 `crates/nvidia-ga104/tests/calc_c173_flash_arena.rs`)

**Codul** (`train_step.rs`, doar adăugare): `Plan::with_flash`, `Plan::flash`, `Plan::lse_bytes`, câmpul public `Plan::dsum` (0 în
planurile fără flash); `build_cap` are un parametru nou `flash` (fals la toți apelanții de azi; `with_recompute` / `resident` îl
păstrează). Un plan flash e **refuzat** de `forward_backward` (deci de `step`, `step_mixed` și lista mixtă) cu mesajul „planul
FlashAttention nu are inca lista de lansari (F-d partea 2b)”.

| # | Prezis | Ieșit | Stare |
|---|---|---|---|
| A-1 | pe secvență 388,3–388,4 MiB | **388,42 MiB** (azi 532,11); diferența = exact P − lse − D | CONFIRMAT la limită (+0,02 MiB peste bandă) |
| A-2 | lot 6 ~3 824 MiB, −864,6…−865 | **3 826,5 MiB, −862,2 MiB** | **RATAT** (mic: am socotit greșit de mână; diferența exactă de mai sus e corectă) |
| A-3 | lot 12 520–535 MiB liberi, lot 13 100–125, lot 14 nu | **530,3 / 114,6 / −301** MiB | CONFIRMAT |
| A-4 | planurile de azi neschimbate | lot 2 / 6 / 9: `dsum` = 0, adresele până la primul P identice; toate testele bibliotecii și cele vechi de arenă (T440, T443) trec neschimbate | CONFIRMAT |
| A-5 | lista refuzată | `step` pe planul flash → eroare; pe planul de azi → merge | CONFIRMAT |

**Pentru Adrian:** cu FlashAttention, lotul 12 încape pe placă cu ~0,5 GB liberi (azi nu încape deloc), lotul 13 la limită. Nimic
din asta n-a rulat pe placă: e socoteala adreselor. **Următorul pas (F-d, partea 2b):** lista de lansări a pasului cu cele 4 programe
F7 (înainte: `attn_fwd_fa` cu lse; înapoi: `attn_dsum`, `attn_back_kv_fa`, trecerea dQ), apoi pasul întreg în SIMULARE pe 10 pași
(F-5). De hotărât acolo: `-pmax` pe dqkv (perechea qkv) — `attn_back_kv_fa` nu scrie maximele parțiale.

### 18.2 Schița părții 2b (lista pasului F7) — de urmat în sesiunea următoare (predicțiile se scriu acolo, înainte de cod)

Ce am găsit în cod (sesiunea 433): lista rapidă de azi se face în trepte — `Plan::step_mixed` (lista F32), apoi `attn_fwd_tc_list` /
`attn0_tc_list` / `attn_tc_list` mută atenția pe `MixedLaunch::AttnFwdTc` / `Attn0Tc` / `AttnTc`, apoi `pack_mixed_fast_attnN` alege
adresele programelor. Pe un plan flash lista F32 nu se poate rula (programul F32 al atenției scrie P în bufferul lse) — de aceea
`forward_backward` refuză acum planul flash.

Propunerea (doar adăugare): (1) o intrare nouă `Plan::step_mixed_flash` care construiește intern lista ca azi (fără refuz) și o
**convertește imediat**: fiecare `AttnFwdTc` → `MixedLaunch::AttnFwdFa` (aceleași argumente: adresa „p” a planului flash e deja lse,
fiindcă `with_flash` pune lse acolo unde era P); fiecare `Attn0Tc` → **două** lansări, `AttnDsum` (dO = dtmp, O = att al stratului,
D = `Plan::dsum`) și `AttnKvFa` (qkv, dO, lse, D, dS = `Plan::ds`, dqkv); fiecare `AttnTc` → `AttnDq` (cbuf-ul lui `tc16_v4`, modul 1).
`step` / `step_mixed` rămân cu refuzul. (2) variante noi în `MixedLaunch` (OS-ul folosește doar `matches!`, nu `match` exhaustiv —
verificat în `cyber-universe/kernel/src/drivers/gpu_i14.rs`, deci adăugarea nu-l strică) și un `FlashPrograms { fwd, fwd_pm, dsum, kv,
dq }` pentru împachetare. (3) testul F-5: pasul #513 mic în SIMULARE, 10 pași, planul flash față de planul de azi, pierderile și
normele în toleranțele oracolului mixt (1e-3 / 2e-3). (4) `-pmax`: `attn_fwd_fa_pm` există pentru att; pentru dqkv (perechea qkv)
`attn_back_kv_fa` nu scrie maximele parțiale — varianta cea mai simplă: perechea qkv trece la drumul fără `-pmax` (q8_wmax citește
dqkv), de măsurat cât costă.

## 19. Pasul F-d, partea 2b: lista pasului F7 — plan și predicții (scrise ÎNAINTE de cod, sesiunea 434, 7 dec 2026, ~20:15, FĂRĂ placă)

**Hotărârea (schimbă propunerea §18.2 (2)):** nu adaug variante noi în `MixedLaunch`. În `train_step.rs` sunt ~20 de potriviri
exhaustive pe `MixedLaunch` (și încă trei în `q8_train.rs` / `v10_xent_o16.rs`), iar fiecare împachetator ar trebui atins. Fac ca
drumul pe 8 biți (`q8_train::finish*`): **rescriu zona de control în loc, după împachetator**. Doar adăugări:
1. `Plan::step_mixed_flash` — lista mixtă a unui plan flash (doar planurile `with_flash`; refuz altfel), cu atenția deja mutată pe
   nucleele tensoriale (`attn_tc_list` → `attn0_tc_list` → `attn_fwd_tc_list`) și **refuzată** dacă vreo lansare de atenție a rămas
   pe programele F32 (acelea ar scrie P în bufferul lse). `step` / `step_mixed` rămân cu refuzul de azi.
2. Modulul nou `flash_step` cu `finish_flash(zone, zone_va, list, qmds, n_in, plan, FlashPrograms { fwd, dsum, kv, dq })`:
   - fiecare `AttnFwdTc` (și relansarea „inapoi:atentia-P” a planurilor cu P comun) → `attn_fwd_fa` pe loc: cbuf-ul e chiar al lui
     `attn_fwd_tc` (lse stă unde era P), QMD-ul refăcut (128 registre, 29 696 B);
   - fiecare `Attn0Tc` (dS) → `attn_back_kv_fa` pe loc (qkv, dO, lse = `p` al stratului, D = `Plan::dsum`, dS = `Plan::ds`, dqkv);
     **înaintea lui** o lansare `attn_dsum` nouă (dO, O = `att` al stratului, D), cu cbuf + QMD într-o zonă adăugată la capătul zonei
     (aliniată la 256, `SLOT_TC` fiecare) și adresa QMD-ului ei pusă în lista de trimis chiar înaintea lui kv;
   - fiecare `AttnTc` (dqkv) → trecerea dQ (`attn_back_tile_tc16_h16_dq`) pe loc, același cbuf `tc16_v4`.
   Pasul de memorie comună al QMD-ului vechi (17 = 64 KiB sau 100 KiB) se păstrează; alt pas → refuz. Totul se verifică înainte să
   se atingă zona; la refuz zona rămâne cum era.
3. `-pmax` (întrebarea §17/§18): **nu acum**. `finish_flash` refuză o atenție deja pe programele `_pm`; drumul flash merge, deocamdată,
   doar fără `-pmax` (perechile qkv / out rămân pe calea fără maxime parțiale). Costul se măsoară după F-6.

| # | Ce | Prezis | Încredere |
|---|---|---|---|
| G-1 | CALCUL, lista #513 lot 6 (`new_tiles3` + `with_mm_tile` + `with_colsum_split` + `with_flash`, împachetată cu `pack_mixed_fast_attn9`): pe fiecare din cele 12 straturi 1 `attn_fwd_fa`, 1 `attn_dsum`, 1 `attn_back_kv_fa`, 1 dQ; **+12 lansări** față de lista împachetată; zona crește cu 12 × 0x900 B (+ cel mult 255 B de aliniere) | da | 85 % |
| G-2 | în afara celor 36 de locuri de atenție rescrise și a zonei adăugate, zona = octet cu octet cea a împachetatorului | da | 90 % |
| G-3 | SIMULARE, pasul 1 al modelului mic aliniat (d = 64, T = 128, 2 straturi): `att` și `lse` ale ultimului strat = oracolul `attn_flash::fwd` pe `qkv`-ul acelui strat **bit cu bit**; D din `Plan::dsum` = `attn_flash::dsum` al primului strat (ultimul scris) bit cu bit | da | 75 % |
| G-4 = **F-5** | SIMULARE, 10 pași, planul flash față de pasul de azi (`attn_fwd_tc` + dS + `tc16_v4`): la fiecare pas pierderea medie ≤ **1e-3** relativ, norma ≤ **2e-3** relativ; greutățile după 10 pași ≤ **1e-3** (‖Δ‖/‖w‖) | da | 70 % |
| G-5 | refuzurile lasă zona neschimbată: un program lipsă / nealiniat, planul fără `with_flash`, o atenție pe `_pm`, lista cu o atenție rămasă F32, un QMD în afara zonei | da | 85 % |

Ce NU arată nimic de aici: că placa dă acești biți sau acest timp (F-6 / F-7, doar pe placă). Nimic nu atinge registrele plăcii.

### 19.1 Rezultatul (sesiunea 434, ~20:15–20:50, testul T449 `crates/nvidia-ga104/tests/sim_c173_flash_step.rs`)

**Codul** (doar adăugare): `Plan::step_mixed_flash` (în `train_step.rs`; `step` / `step_mixed` refuză în continuare un plan flash, cu
mesajul nou „merge doar prin step_mixed_flash + flash_step::finish_flash”) și modulul nou `flash_step` (`finish_flash`,
`FlashPrograms { fwd, dsum, kv, dq }`, `FlashKind`). Nicio variantă nouă în `MixedLaunch`, niciun împachetator atins.

| # | Prezis | Ieșit | Stare |
|---|---|---|---|
| G-1 | #513 lot 6: 12 × (fa, dsum, kv, dQ), +12 lansări, zona +12 × 0x900 (+≤ 255 B) | 484 → **496** lansări trimise; zona 575 744 → 603 392 B (**+27 648 = 12 × 0x900**, fără aliniere în plus); fiecare `attn_dsum` chiar înaintea lui kv; QMD-urile numesc programele F7 | **CONFIRMAT** (CALCUL) |
| G-2 | în afara celor 36 de locuri rescrise, zona = a împachetatorului | octet cu octet | **CONFIRMAT** |
| G-3 | att, lse ale straturilor = `attn_flash::fwd` bit cu bit; D al stratului 0 = `attn_flash::dsum` bit cu bit | ambele straturi, bit cu bit (modelul mic d = 64, T = 128, B = 2) | **CONFIRMAT** (SIMULARE) |
| G-4 = F-5 | 10 pași față de pasul de azi: pierderea ≤ 1e-3, norma ≤ 2e-3, greutățile ≤ 1e-3 | pierderea: cel mult **5,6e-5** ✔; norma: **1,9e-5** la pasul 1, dar **1,2e-2** la pașii 7 și 9 ✘; greutățile: 0,9–1,7e-3 pe matrici, 2–4,1e-3 pe biasuri ✘ (treimea K a lui `in_proj_bias`, al cărei gradient exact e 0, 1,2–1,4 — doar zgomot, ca la T305) | **RATAT** |
| G-5 | refuzurile lasă zona neschimbată | program lipsă / nealiniat, plan fără flash, listă cu atenția F32, cbuf schimbat (ca un `_pm`), QMD în afara zonei, liste de altă lungime: toate refuzate, zona neatinsă | **CONFIRMAT** |

**De ce a ratat G-4 (diagnostic scris DUPĂ, T449f, ignorat implicit — 8 min, nu verifică nimic):** am pus aceleași benzi între **două
pasuri de azi, ambele legitime** — atenția pe nucleele tensoriale și atenția pe programele F32 `_3` — pe același model mic: norma se
depărtează și acolo până la **6,3e-3** (pasul 9), greutățile până la **2,9e-3** pe biasuri (0,42 pe treimea K). Deci benzile de 10 pași
(1e-3 / 2e-3, luate de la comparația cu PyTorch pe #513) sunt prea strânse pentru modelul mic cu lr 1e-3: Adam amplifică orice
diferență de rotunjire. F7 stă în aceeași familie (pierderea ca a celorlalte, greutățile pe matrici la fel, biasurile ~1,4 ×), dar
norma lui se depărtează de ~2 × mai mult decât perechea legitimă. **Nu schimb benzile acum.** Testul verifică doar ce s-a prezis și ține
(pierderea la toți pașii, norma la pasul 1, nimic infinit); restul e scris aici ca RATAT.

**Următorul pas (F-d, 2c), cu predicții scrise înainte:** judecata lui F-5 pe criteriul „F7 față de azi nu mai departe decât
k × perechea legitimă (F32 față de azi)”, cu k și pașii scriși înainte, pe același model și pe un al doilea (alt seed) ca să nu fie
noroc; apoi nota pentru OS (F-e: `--pas-atentie-fa`, fără `-pmax`). Pe placă (F-6) decide regula §13.4 (1): pierderile în toleranța
oracolului față de martor.

## 20. Pasul F-d, partea 2c: F-5 judecat față de perechea legitimă — criteriul și predicțiile (scrise ÎNAINTE de cod, sesiunea 435, 7 dec 2026, ~21:20, FĂRĂ placă)

**De ce:** G-4 (= F-5) a ratat benzile de 10 pași (§19.1), dar și două pasuri de azi, ambele legitime, le ratează pe același model
mic (T449f). Benzile 1e-3 / 2e-3 vin din comparația cu PyTorch pe #513, nu din modelul mic cu lr 1e-3, unde Adam amplifică orice
diferență de rotunjire. Criteriul nou compară F7 cu **împrăștierea pe care o au deja pasurile legitime**, nu cu o bandă fixă.
G-4 rămâne scris RATAT; criteriul de aici e unul nou (F-5′), scris înainte de rulare.

**Ce se rulează (testul T449g, SIMULARE, modelul mic din T449: d = 64, T = 128, B = 2, 2 straturi, lr 1e-3, 10 pași):** pe fiecare
din **două seed-uri** — **A** (cel din T449: greutăți `0x00c1_7300_2026_1207`, lot `0x5eed_0000_0000_0449`) și **B** (nou, nerulat
niciodată: greutăți `0x0b0b_7300_2026_1207`, lot `0x5eed_0000_0000_0b0b`) — trei pasuri: **azi** (atenția pe nucleele tensoriale),
**F32** (atenția pe programele F32 `_3`, restul ca azi) și **F7**. Mărimile, toate față de „azi”, maximul pe cei 10 pași:
- `Lf` / `Ll` = abaterea relativă a pierderii medii (F7 / F32);
- `Nf` / `Nl` = abaterea relativă a normei gradientului (F7 / F32);
- `Wf` / `Wl` = cea mai mare abatere relativă (‖Δ‖/‖w‖) pe un tensor după 10 pași (fără treimea K a lui `in_proj_bias`, al cărei
  gradient exact e 0, ca în T449c / T305).

**Criteriul F-5′ (k = 3, scris acum):** pe un seed F-5′ ține dacă (1) `Lf ≤ 1e-3` (banda oracolului, neschimbată), (2)
`Nf ≤ 3 × max(Nl, 2e-3)` și (3) `Wf ≤ 3 × max(Wl, 1e-3)`. Podeaua = benzile vechi: dacă perechea legitimă iese mai strânsă decât
ele, se aplică banda veche. k = 3: F7 are față de f64 cel mult 1,10 × eroarea de azi pe un singur pas (F-1), iar diferențele cresc
apoi „haotic” (Adam), deci raportul pe 10 pași variază de la seed la seed; 3 lasă loc variației, dar prinde un drum de 5–10 × mai rău.

**Spus cinstit:** pe seed-ul A rezultatul se știe deja (§19.1: Nf 1,2e-2 / Nl 6,3e-3 ≈ 1,9; greutățile ~1,4 ×) — A nu e o predicție,
doar repetiția (H-1). **Predicția adevărată e seed-ul B.**

| # | Ce | Prezis | Încredere |
|---|---|---|---|
| H-1 | CALCUL: seed-ul A dă exact cifrele din T449c / T449f (pasul e determinist) și F-5′ ține pe A | da | 95 % |
| H-2 | seed B: `Lf ≤ 1e-3` și `Ll ≤ 1e-3` la toți cei 10 pași | da | 85 % |
| H-3 | seed B: `Nf / max(Nl, 2e-3) ≤ 3` | da | 65 % |
| H-4 | seed B: `Wf / max(Wl, 1e-3) ≤ 3` | da | 70 % |
| H-5 | seed B: pierderea scade la toate trei (pasul 10 < pasul 1), nimic infinit | da | 95 % |

**Regula de citire (scrisă acum):** H-2…H-4 țin pe ambele seed-uri → F-5′ CONFIRMAT („F7 e în familia pasurilor legitime”) → F-e
(nota pentru OS: rândul `--pas-atentie-fa`, lot 6, fără `-pmax`, cu martor; apoi lot 12). Oricare ratează pe B → **nu** trec la F-e:
întâi caut cauza (ce tensor, ce pas, ce program; cel mult 3 încercări), apoi BLOCAT + întrebare pentru Adrian. Oricum ar ieși, pe
placă decide regula §13.4 (1): cele 10 pierderi în toleranța oracolului față de martor (F-6).

### 20.1 Rezultatul (sesiunea 435, ~21:30–21:55, testul T449g `crates/nvidia-ga104/tests/sim_c173_flash_step.rs`, SIMULARE, 472 s)

**Codul:** doar testul (seed-ul ca parametru al lui `initial` / `batch` / `plan_mini` / `run_seeded`; T449a–f neschimbate, pe seed-ul
A). Nicio schimbare în biblioteci.

| # | Prezis | Ieșit | Stare |
|---|---|---|---|
| H-1 | seed A = cifrele din T449c / T449f; F-5′ ține pe A | Nf **1,20e-2**, Nl **6,25e-3** (raport **1,92**), Wf 4,14e-3 (`straturi.0.atentie.out_proj.bias`), Wl 2,93e-3 (raport **1,41**); pierderea Lf 5,62e-5 — aceleași cifre ca în §19.1 | **CONFIRMAT** |
| H-2 | seed B: Lf, Ll ≤ 1e-3 | Lf **1,28e-5**, Ll 1,99e-5 | **CONFIRMAT** |
| H-3 | seed B: Nf / max(Nl, 2e-3) ≤ 3 | Nf **2,36e-3**, Nl 2,52e-3 → raport **0,94** (F7 mai aproape de „azi” decât F32) | **CONFIRMAT** |
| H-4 | seed B: Wf / max(Wl, 1e-3) ≤ 3 | Wf **3,50e-3** (`straturi.1.atentie.in_proj_bias`), Wl 2,73e-3 → raport **1,28** | **CONFIRMAT** |
| H-5 | seed B: pierderea scade la toate trei, nimic infinit | 9,718 → 7,267 la toate trei | **CONFIRMAT** |

**Citirea (după regula scrisă înainte):** **F-5′ CONFIRMAT pe ambele seed-uri** — F7 stă în familia pasurilor legitime de azi: pe A
de ~1,9 × perechea la normă (pasurile 7–9), pe B chiar mai aproape decât perechea. F-5 cu benzile fixe rămâne scris RATAT (§19.1);
cauza era banda, nu F7 (pe A și perechea legitimă o ratează). Pe placă decide tot §13.4 (1): cele 10 pierderi în toleranța oracolului
față de martor (F-6).

**Următorul pas (F-d, 2d), găsit citind codul înainte de nota pentru OS:** martorul OS-ului (os-620) e pasul pe 8 biți
(`--pas-q8 … -pmax`, cu `q8_train::finish*`), nu pasul mixt simplu pe care l-am probat. Rândul `--pas-atentie-fa` cere deci întâi:
(1) ordinea `finish_flash` față de `q8_train::finish*` (ambele rescriu zona pe loc și adaugă la capătul ei) și dovada în SIMULARE că
F7 + pasul pe 8 biți fără `-pmax` = pasul pe 8 biți de azi fără `-pmax` în afara atenției, iar atenția = oracolul F7; (2) rândul de
martor fără `-pmax` (altfel comparăm două lucruri deodată). Predicțiile se scriu înainte, în sesiunea următoare. Apoi F-e (nota).

## 21. Pasul F-d, partea 2d: F7 în pasul pe 8 biți al OS-ului — plan și predicții (scrise ÎNAINTE de cod, sesiunea 436, 7 dec 2026, ~22:25, FĂRĂ placă)

**De ce:** martorul OS-ului (os-620) nu e pasul mixt simplu probat în §19–§20, ci pasul pe 8 biți: `--pas-q8 --pas-q8-v3
--pas-q8-v10 --pas-q8-cap --pas-q8-wq --pas-q8-wqa --pas-q8-cst --pas-q8-pmax --pas-atentie-v5` (= `os_chain(true)` din T430:
capul v10 + f16, `finish_wq_dyx` (v3), `finish_cst`, `finish_pmax`). Și `finish_flash`, și `q8_train::finish*` rescriu zona pe loc
și adaugă la capătul ei; `finish_flash` mai și **bagă** câte un QMD `attn_dsum` în lista de trimis, pe care rescrierile pe 8 biți
n-o cunosc.

**Ce citesc în cod (înainte):** rescrierile pe 8 biți ating doar produsele Linear, rotunjirile, LayerNorm-ul și sumele; atenția o
ating doar `-pmax2` (`finish_pmax_attn`, producătorii `_pm`) și, în OS, `-v5` / `-f1` / `-h16` (doar programul din QMD). `-pmax`
(`finish_pmax`) ia doar producătorii GELU; maximele perechii qkv le face tot `q8_wmax` peste tabel, citind dqkv după ce e scris —
nu contează cine l-a scris. Deci §19 (3) („fără `-pmax`”) a fost prea prudent: e adevărat pentru `-pmax2`, nu neapărat pentru `-pmax`.

**Ce adaug (doar adăugare, interfața publică neschimbată):** `flash_step::splice_dsum(chain, &flash)` — ia lista de trimis a
lanțului pe 8 biți (`chain`) și rezultatul lui `finish_flash` și pune fiecare `attn_dsum` chiar înaintea lui `attn_back_kv_fa`-ului
lui; refuz dacă un kv lipsește sau apare de două ori în `chain`, dacă un `attn_dsum` e deja acolo, dacă rezultatul flash e stricat.
**Ordinea recomandată: `finish_flash` ULTIMA** (după cap, după toate rescrierile pe 8 biți), pe lista `qb` / `n_in` pe care o folosesc
și ele; așa o rescriere care schimbă programul atenției (`-v5`) e acoperită, iar una care schimbă cbuf-ul (`-pmax2`) e refuzată de
verificările lui `finish_flash`, zona neatinsă.

**Testul (T450, în `sim_c168_p3_treapta_pe_lansare.rs`, lângă lanțul T417 / T430; modelul mic pe 8 biți: d = 128, 2 capete de 64,
T = 64, B = 2, 2 straturi, lr 1e-3; planul de azi + `with_flash`):**

| # | Ce | Prezis | Încredere |
|---|---|---|---|
| K-1 | CALCUL, modelul mic, lanțul OS fără `-pmax` (cap + wqa + cst): `finish_flash` ultima + `splice_dsum` → lista = a lanțului + 1 `attn_dsum` pe strat (+2), fiecare chiar înaintea kv-ului lui; zona = a lanțului octet cu octet în afara celor 3 locuri de atenție pe strat și a zonei adăugate (+2 × 0x900 B, ≤ 255 B aliniere) | da | 80 % |
| K-2 | SIMULARE, pasul 1: att și lse ale fiecărui strat = `attn_flash::fwd` pe qkv-ul stratului **bit cu bit**; D al stratului 0 = `attn_flash::dsum` bit cu bit (ca G-3, acum cu produsele pe 8 biți în jur) | da | 80 % |
| K-3 | SIMULARE, pasul 1: qkv al stratului 0 (nimic de atenție înaintea lui) = al pasului pe 8 biți de azi **bit cu bit** | da | 90 % |
| K-4 | SIMULARE, ordinea: `finish_flash` ÎNTÂI (înaintea capului și a rescrierilor pe 8 biți) + `splice_dsum` dă **aceiași biți** ca `finish_flash` ultima (pierderi, norme, greutăți după 10 pași) | da | 70 % |
| K-5 | SIMULARE, **`-pmax`**: lanțul OS întreg (cu `-pmax`) + F7 = lanțul fără `-pmax` + F7 **bit cu bit** (10 pași) — deci F7 merge peste martorul de azi, fără martor nou | da | 65 % |
| K-6 = F-5′ pe 8 biți | SIMULARE, 10 pași, față de „azi” (lanțul pe 8 biți, atenția pe nucleele tensoriale): perechea legitimă = același lanț cu atenția pe programele F32; criteriul §20 neschimbat (k = 3): `Lf ≤ 1e-3`, `Nf ≤ 3 × max(Nl, 2e-3)`, `Wf ≤ 3 × max(Wl, 1e-3)` (fără treimea K a lui `in_proj_bias`) | da | 65 % |
| K-7 | refuzuri: `splice_dsum` cu un kv lipsă / dublat / un dsum deja în listă; `finish_flash` după `-pmax2` (cbuf-ul atenției schimbat) refuzat, zona neatinsă | da | 85 % |

**Regula de citire (scrisă acum):** K-1…K-3 și K-6 țin → F-e (nota pentru OS) cu `finish_flash` ultima; dacă și K-5 ține, rândul
F7 = martorul de azi (os-620, cu `-pmax`) + `--pas-atentie-fa`, fără martor nou; dacă K-5 ratează, rândul și martorul fără `-pmax`
(cum spunea §20.1). K-4 ratat nu oprește nimic (doar ordinea devine obligatorie). K-6 ratat → nu trec la F-e, caut cauza (≤ 3
încercări). Pe placă decide tot §13.4 (1). Ce NU arată nimic de aici: biții sau timpul de pe placă (F-6 / F-7).

### 21.1 Rezultatul (sesiunea 436, ~22:35–23:05, testul T450 în `crates/nvidia-ga104/tests/sim_c168_p3_treapta_pe_lansare.rs`)

**Codul:** `flash_step::splice_dsum` (doar adăugare); în test, constructorul lanțului T417 (`q8x_accum_zone`) desfăcut în
`q8x_zone_of(…, flash: Option<FlashAt>)` (T417 / T419 / T430 neschimbate, aceeași cale când `flash` = `None`).

| # | Prezis | Ieșit | Stare |
|---|---|---|---|
| K-1 | lista = lanțul + 1 `attn_dsum` pe strat, fiecare chiar înaintea kv-ului; zona = a lanțului în afara locurilor atenției (+2 × 0x900) | 97 → **99** lansări; zona 190 976 → 195 584 B (**+4 608 = 2 × 0x900**); restul listei = lanțul; zona octet cu octet | **CONFIRMAT** (CALCUL) |
| K-2 | pasul 1: att, lse (ambele straturi), D (stratul 0) = oracolul `attn_flash` bit cu bit | bit cu bit | **CONFIRMAT** (SIMULARE) |
| K-3 | qkv al stratului 0 = al pasului de azi bit cu bit | bit cu bit | **CONFIRMAT** (SIMULARE) |
| K-4 | `finish_flash` întâi = ultima, bit cu bit (10 pași) | aceleași pierderi, norme, greutăți | **CONFIRMAT** (SIMULARE) |
| K-5 | lanțul cu `-pmax` + F7 = fără `-pmax` + F7, bit cu bit (10 pași), aceeași listă | da (99 lansări în ambele) | **CONFIRMAT** (SIMULARE) |
| K-6 = F-5′ pe 8 biți | Lf ≤ 1e-3; Nf ≤ 3 × max(Nl, 2e-3); Wf ≤ 3 × max(Wl, 1e-3) | Lf **1,86e-4** (Ll 3,04e-4); Nf **1,45e-2** / Nl 9,34e-3 = **1,56 ×**; Wf **9,9e-2** (`straturi.1.ln1.bias`) / Wl 1,12e-1 (`straturi.1.ln2.bias`) = **0,88 ×**; pierderea 9,732 → 7,051 la toate trei | **CONFIRMAT** (SIMULARE) |
| K-7 | refuzurile | `splice_dsum`: kv lipsă / dublat / dsum deja în listă / rezultat stricat / dsum fără kv — toate refuzate; `finish_flash` după `-pmax2`: „cbuf-ul atenției înainte nu e cel de azi”, zona neatinsă | **CONFIRMAT** |

Observație: pe pasul pe 8 biți greutățile mici (biasurile LayerNorm) se depărtează mult (~0,1) și între cele două pasuri legitime —
zgomotul rotunjirilor pe 8 biți, amplificat de Adam; F7 stă în aceeași familie (0,88 × perechea).

**Citirea (după regula scrisă înainte):** K-1…K-3 și K-6 țin → **F-e**; K-5 ține → rândul F7 = **martorul de azi (os-620, cu
`-pmax`) + `--pas-atentie-fa`**, fără martor nou. Ordinea recomandată: `finish_flash` ultima (K-4: oricum aceiași biți). Nota pentru
OS: `integration/cyber-universe/C-173_Fe_pas-atentie-fa.md`. Ce NU arată nimic de aici: biții și timpul de pe placă (F-6 / F-7);
calea `--lot-prin-ram` n-am probat-o cu F7 în SIMULARE (aceeași convenție `qb` / `n_in` ca rescrierile pe 8 biți — de urmărit).

## 22. F7 pe calea `--lot-prin-ram` — plan și predicții (scrise ÎNAINTE de cod, sesiunea 437, 7 dec 2026, ~23:30, FĂRĂ placă)

**De ce:** nota F-e spune „neprobat: `--lot-prin-ram` cu F7”. Pe calea prin RAM zona are în față copiile lotului (RAM → arenă,
`n_in` > 0) și la capăt copiile rezultatelor (arenă → RAM); `finish_flash` și rescrierile pe 8 biți primesc aceeași listă `qb` /
`n_in`. Până acum F7 a văzut doar `n_in` = 0 (fără cap) sau `n_in` = copiile capului (T450).

**Ce adaug:** nimic în biblioteci. În test, constructorul lanțului T450 (`q8x_zone_of`) primește opțional calea prin RAM
(împachetarea `batch_ram::pack_mixed_fast_via_ram_attn14_tiered_nt_filled`, ca T340); fără ea, aceeași cale octet cu octet.
Planul: `plan_mini(…).resident().with_flash()` (ordinea OS-ului: `with_flash` ultima).

**Testul T451** (în `sim_c168_p3_treapta_pe_lansare.rs`, lângă T450; modelul mic pe 8 biți al lui T450, lanțul OS cu capul):

| # | Ce | Prezis | Încredere |
|---|---|---|---|
| L-1 | CALCUL, pasul 1, lanțul fără `-pmax`, F7 ultima, prin RAM: lista trimisă = cele `n_in` copii ale lotului **primele și neatinse**, apoi lista T450a (aceleași tipuri `Fwd` / `Dsum` / `Kv` / `Dq` / `Same` în aceeași ordine, 99 de lansări), apoi cele `n_out` copii ale rezultatelor **ultimele**; zona = a lanțului prin RAM fără F7 + 2 × 0x900 B (≤ 255 aliniere), în rest octet cu octet în afara locurilor atenției | da | 75 % |
| L-2 | SIMULARE, 10 pași: F7 prin RAM (pierderile și norma citite din zona de tranzit cu `batch_ram::results`) = F7 fără RAM (T450, plan nerezident) **bit cu bit**: pierderi, norme, greutăți | da | 70 % |
| L-3 | SIMULARE, 10 pași: prin RAM, lanțul cu `-pmax` + F7 = fără `-pmax` + F7, bit cu bit (K-5 pe calea prin RAM) | da | 70 % |
| L-4 | la fiecare pas, pierderile pe rânduri și norma din zona de tranzit = cele din arenă (`loss_rows`, `res`), bit cu bit | da | 90 % |
| L-5 | refuz: `finish_flash` pe zona prin RAM cu `n_in` = 0 (OS-ul uită copiile din față) → refuzat, zona neatinsă | da | 85 % |

**Regula de citire (scrisă acum):** L-1, L-2, L-5 țin → în nota F-e rândul „neprobat: `--lot-prin-ram`” devine „probat în
SIMULARE (T451)”, nimic nou de cerut OS-ului (același `qb` / `n_in`). L-2 ratat → caut cauza (≤ 3 încercări); până atunci nota
cere OS-ului să refuze `--lot-prin-ram` împreună cu `--pas-atentie-fa`. L-3 ratat → pe calea prin RAM martorul fără `-pmax`.
Ce NU arată nimic de aici: placa (biții, timpul copiilor).

### 22.1 Rezultatul (sesiunea 437, ~23:35–23:50, testul T451 în `crates/nvidia-ga104/tests/sim_c168_p3_treapta_pe_lansare.rs`)

**Codul:** nimic în biblioteci. În test: `q8x_zone_ram` (= `q8x_zone_of` + calea prin RAM; `q8x_zone_of` îl cheamă cu `None`, aceeași
cale), `pack_ram451`, `run45x` (= `run450` + calea prin RAM; lotul în arenă golit după urcări, deci vine doar prin copii).

| # | Prezis | Ieșit | Stare |
|---|---|---|---|
| L-1 | copiile lotului primele, lista T450a, copiile rezultatelor ultimele; zona + 2 × 0x900 | **5** copii ale lotului + **99** (tipurile = ale lui T450a) + **2** copii de ieșire = 106 QMD; zona 194 560 → 199 168 B (**+4 608**); în rest octet cu octet | **CONFIRMAT** (CALCUL) |
| L-2 | F7 prin RAM = F7 fără RAM, bit cu bit (10 pași) | aceleași pierderi (9,7322 → 7,0506), norme; 0 greutăți diferite din 2 502 144 | **CONFIRMAT** (SIMULARE) |
| L-3 | prin RAM: `-pmax` + F7 = fără `-pmax` + F7 | bit cu bit, aceeași lungime a listei | **CONFIRMAT** (SIMULARE) |
| L-4 | rezultatele din zona de tranzit = ale arenei, la fiecare pas | bit cu bit, 10 / 10 pași (în T451b și T451c) | **CONFIRMAT** (SIMULARE) |
| L-5 | `n_in` = 0 pe zona prin RAM refuzat, zona neatinsă | refuzat („pas-flash: un QMD în afara zonei”), zona neatinsă; cu `n_in` corect trece | **CONFIRMAT** |

**Citirea (după regula scrisă înainte):** L-1, L-2, L-5 țin → în nota F-e „neprobat: `--lot-prin-ram`” devine „probat în SIMULARE
(T451)”; nimic nou de cerut OS-ului (același `qb` / `n_in`, cu copiile lotului numărate în `n_in`). Martorii (T450 a–e, T340,
T417 a–e, T430a) rerulați: aceleași cifre. Ce NU arată nimic de aici: placa.

## 23. Rezultatul de pe placă: F1 și D1 (os-624, 7 dec 22:35 / 22:51 / 23:08) — amândouă RATATE, renunțate (sesiunea 438)

Sesiunea Cyber-GPU 438, 8 dec 2026, în cloud. Cifrele = MĂSURAT de OS pe RTX 3070 Ti (Release os-624, OS `dcf43d8`, o singură
pornire, datele reale ale lui Kronos, lot 6, `--pas-q8 … -pmax --pas-atentie-v5`): `Cyber-hub/rezultate/os-automat/2026-12-07/
ciclu-auto-20261207-2235.txt` (martor), `…-2251.txt` (+ `--pas-atentie-f1`), `…-2308.txt` (+ `--pas-atentie-h16`). Socoteala: testul
**T452** (`crates/nvidia-ga104/tests/calc_c173_f1_d1_os624.rs`, CALCUL). OS-ul a verificat SHA-256 la toate programele noi; în profil
păstrează etichetele vechi (`attn_fwd_tc`, `attn_back_tile0_tc_v4`, `attn_back_tile_tc16_v4`).

| Rândul | Pasul plăcii (median, 10 pași) | simb/s | `attn_fwd` | dS | dQKV | numerele |
|---|---|---|---|---|---|---|
| martor | **70,338 ms** | 43 675 | 3,145 ms | 5,856 ms | 5,459 ms | — |
| F1 | 71,983 ms (**+1,645**) | 42 677 (−2,3 %) | **4,866** (+1,721) | 5,853 | 5,462 | aceleași 10 pierderi și norme |
| D1 | 70,886 ms (**+0,548**) | 43 338 (−0,8 %) | 3,140 | **6,357** (+0,501) | **5,560** (+0,101) | aceleași 10 pierderi și norme |

**F1-3 RATAT, D1-3 RATAT** (în rău), iar biții au ținut la amândouă (aceleași 10 pierderi și norme, 494 lansări). După regula scrisă
înainte (§10.3: câștig sub 0,1 ms → renunțat), **niciunul nu intră, nici ca opțiune**; rândurile `--pas-atentie-f1` / `-h16` nu mai
trebuie rulate.

**Ce a ieșit altfel și ce tai mai departe:**
1. **F1:** cele +1,72 ms ≈ toată „memoria fără ajutorul L2” socotită înainte (+1,68 ms, T436c): S scris și recitit (~85 MB pe strat)
   a costat cât la viteza memoriei, iar produsul scos n-a adus aproape nimic. Lecția A2 (os-576) fusese citită greșit: acolo nu
   „octeții au valorat ~0”, ci produsul era ieftin. Probabil a contat și că cele 4 citiri noi sunt `strong.gpu` (ocolesc L1, F1-2).
   **Pentru atenție: produsele pe nucleele tensoriale sunt aproape gratis, traficul cu memoria se plătește întreg.**
2. **D1:** aproape tot în programul dS (+0,50 ms): bariera cu semantică de buffer pe fiecare placă de chei (ca să nu suprascrie dP-ul
   altor fire) + scrieri de 64 biți în loc de 128. dQKV +0,10 ms: citirile de 64 biți și lărgirea f16 → f32 nu au compensat cei
   −42,5 MB citiți.
3. **Pentru F7 (`--pas-atentie-fa`, nota F-e):** lecția 1 îl susține (F7 nu mai scrie și nu mai recitește P — ~906 MB la lot 6, §10.2 —; nu scoate produse).
   Lecția 2 e un risc: `attn_back_kv_fa` scrie dS tot în jumătăți de rând, cu scrieri de 64 biți, iar trecerea dQ le citește ca la D1;
   F7 **nu** are bariera cu semantică de buffer (dP nu stă în memorie), deci partea lui ar trebui să fie sub +0,6 ms. Banda F-6
   (63,5–68,0 ms) rămâne cum a fost scrisă — nu se mută după ce am văzut cifre; doar riscul se notează.
4. „Piese rămase” cu aceiași biți în atenție: niciuna (F1 și D1 au fost ultimele). Drumul rămas e F7 (aprobat, cifre puțin diferite).

**Nou pentru placă:** nimic. OS-ul nu trebuie să schimbe nimic (F1 / D1 n-au fost niciodată implicite).

## 24. F7 cu acumularea loturilor (`--pas-q8-adunare-2`) — plan și predicții (scrise ÎNAINTE de cod, sesiunea 439, 8 dec 2026, ~01:15, FĂRĂ placă)

**De ce:** nota F-e cere OS-ului să refuze în linie `--pas-q8-adunare-2` împreună cu `--pas-atentie-fa` (neprobat). Adunarea (C-170
G3, T417 / T419 / T430b) rulează lanțul pe 8 biți de N ori pe micro-loturi (micro-lotul 0 pe planul cu `g = acc`), adună cu `vadd`
și pune optimizatorul doar după ultimul. Pe un plan flash lista de azi a adunării (`step_mixed_accum`) nu se poate face: trece prin
`forward_backward`, care refuză planul flash.

**Ce adaug (doar adăugare, interfața publică neschimbată):** `Plan::step_mixed_flash_accum(recipe, opt, step, S, n)` = lista lui
`step_mixed_flash` cu optimizatorul pe S·n (exact cum `step_mixed_accum` e `step_mixed` cu optimizatorul pe S·n); refuzuri: plan
fără `with_flash`, n ∉ {1, 2, 4 … 64}. În test: constructorul lanțului adunării (`q8x_accum_zone`) alege lista flash + `finish_flash`
ultima + `splice_dsum` când planul e flash (planul de azi: aceeași cale octet cu octet).

**Testul T453** (în `sim_c168_p3_treapta_pe_lansare.rs`, lângă T417 / T450; modelul mic pe 8 biți al lui T450, lanțul OS cu capul,
3 pași ca T417):

| # | Ce | Prezis | Încredere |
|---|---|---|---|
| M-1 | CALCUL: `step_mixed_flash_accum(n = 1)` = `step_mixed_flash`, lansare cu lansare; la n = 2 diferă **doar** lansările de după `opt_start` (coeficientul / norma pe S·2); înainte, identice | da | 90 % |
| M-2 | SIMULARE, lanțul OS **cu `-pmax`** (martorul os-620) + F7, adunare-2 pe același lot = același lanț + F7 fără adunare, **bit cu bit** (pierderi, toate greutățile, norma exact 2 ×); după tăietură doar `gnorm`, `gnorm`, `mm_train`, `opt_step`; micro-lotul 0 nu atinge g; zonele celor două lanțuri separate | da | 75 % |
| M-3 | același lucru fără `-pmax` | da | 75 % |
| M-4 | SIMULARE: drumul adunării cu n = 1 (lanțul + F7 prin noua listă) = `run450` cu F7 ultima (T450), bit cu bit (3 pași) — adică noua listă nu schimbă pasul obișnuit | da | 85 % |
| M-5 | toate cele 2 `attn_dsum` (câte unul pe strat) stau **înainte** de tăietură, iar după tăietură toate QMD-urile sunt `Same` | da | 90 % |
| M-6 | refuzuri: `step_mixed_flash_accum` pe un plan fără `with_flash`; n = 3 / 0 / 128 | da | 95 % |

**Regula de citire (scrisă acum):** M-1, M-2, M-4 țin → în nota F-e `--pas-q8-adunare-2` iese din lista „de refuzat în linie” și
primește pașii de legare (lista nouă pe ambele planuri, `finish_flash` ultima pe fiecare lanț, zonele flash ale lanțului `acc` la
adrese proprii); nimic nou ca program pentru placă. M-2 ratat → caut cauza (≤ 3 încercări); până atunci refuzul rămâne. M-3 ratat
cu M-2 ținut → adunarea + F7 doar cu `-pmax`. Ce NU arată nimic de aici: placa (biții, timpul; adunarea a ieșit pe placă 166 ms la
os-611, nu e rândul implicit).

### 24.1 Rezultatul (sesiunea 439, ~01:15–01:30, testul T453 în `crates/nvidia-ga104/tests/sim_c168_p3_treapta_pe_lansare.rs`)

**Codul:** `Plan::step_mixed_flash_accum` (doar adăugare). În test: `q8x_accum_zone` alege lista flash + `finish_flash` ultima când
planul e flash (pe planul de azi aceeași cale; T417a, T419a, T430a rerulate: aceleași cifre); `sim_run_q8x_accum_flash`.

| # | Prezis | Ieșit | Stare |
|---|---|---|---|
| M-1 | n = 1 = `step_mixed_flash`; n = 2 diferă doar de la `opt_start` | pașii 1 și 2: 82 lansări, identice la n = 1; la n = 2 tăietura la 78, aceleași până la ea, după ea 2 din 4 diferite (`gnorm` / descalarea pe S·2) | **CONFIRMAT** (CALCUL) |
| M-2 | cu `-pmax` + F7: adunare-2 = fără adunare, bit cu bit; norma 2 × | pierderi 9,732242 → 9,124684 → 8,677199 la amândouă; norme 9 997,848 = 2 × 4 998,924 (toți 3 pașii exact 2 ×); 0 greutăți diferite din 2 502 144; după tăietură `gnorm`, `gnorm`, `mm_train`, `opt_step`; g neatins; zone separate | **CONFIRMAT** (SIMULARE) |
| M-3 | la fel fără `-pmax` | aceleași cifre ca M-2 | **CONFIRMAT** (SIMULARE) |
| M-4 | drumul adunării cu n = 1 = `run450` F7 ultima, bit cu bit (3 pași) | aceleași pierderi, norme; 0 greutăți diferite | **CONFIRMAT** (SIMULARE) |
| M-5 | ambele `attn_dsum` înainte de tăietură; după ea doar `Same` | 99 QMD, tăietura la 95, `attn_dsum` la 50 și 81 | **CONFIRMAT** (CALCUL) |
| M-6 | refuzuri | plan fără flash: „pas-flash: step_mixed_flash_accum cere un plan with_flash”; n = 0 / 3 / 128 refuzate | **CONFIRMAT** |

**Citirea (după regula scrisă înainte):** M-1, M-2, M-4 țin → în nota F-e `--pas-q8-adunare-2` iese din lista „de refuzat în linie”
și primește pașii de legare; M-3 ține → merge și fără `-pmax`. Nimic nou ca program pentru placă. Ce NU arată nimic de aici: placa
(adunarea a costat pe placă 166 ms la os-611 — nu e rândul implicit; F7 + adunare se probează pe placă doar dacă OS-ul o cere).

## 25. Modelul de timp al atenției recalibrat pe cifrele plăcii, ÎNAINTE de F7 pe placă (sesiunea 440, 8 dec 2026, ~02:12–02:20, FĂRĂ placă)

Cererea centrului (hub `COMENZI.md`, 8 dec 00:20): „două predicții de atenție greșite în aceeași direcție, deci modelul de timp al
atenției trebuie recalibrat pe aceste cifre înainte de FlashAttention”. Scris **înainte** ca os-629 (`--pas-atentie-fa`) să ruleze
pe placă: nicio cifră F7 de pe placă nu era văzută. Banda veche F-6 / F-7 (§13.4) **rămâne cum a fost scrisă** și se judecă; aici se
adaugă F-6′ / F-7′, judecate și ele. Socoteala: testul **T454** (`crates/nvidia-ga104/tests/calc_c173_f6_recalibrare.rs`, CALCUL pe
cifre MĂSURATE: os-576 v4 / v5 / v6, os-624 martor / F1 / D1, os-620 dreapta lotului; octeții din forme; efectele = DEDUS).

### 25.1 Ce spun cele patru schimbări măsurate (T454a, T454b)

| Schimbarea | Octeți scoși din memorie (pe pas) | Produse | Prezis (mijloc) | MĂSURAT | Ratarea |
|---|---|---|---|---|---|
| A1 (dS fără zerouri) | 0,40 GB | 0 | −0,60 ms | −0,51 ms | +0,09 |
| A2 (dP nescris, recalculat) | 1,02 GB | +1 | −0,80 ms | **+1,14 ms** | **+1,94** |
| F1 (S păstrat, un produs mai puțin) | −1,02 GB (adăugați) | −1 | −0,65 ms | **+1,72 ms** | **+2,37** |
| D1 (dS în f16) | 0,76 GB | 0 | −0,70 ms | **+0,60 ms** (dS + dQKV) | **+1,30** |

1. **A1, singura scoatere „curată” (doar scrieri lipsă), a ieșit cât s-a socotit:** ~1,29 ms pe GB scos = ~78 % din viteza memoriei.
2. **A2 și F1 sunt exact opuse** (octeți și produse cu semn schimbat), dar **amândouă au încetinit**: niciun model „timp = a·octeți +
   b·produse” nu le potrivește pe amândouă. Ce costă la atenție nu sunt nici octeții singuri, nici produsele: e **schimbarea felului în
   care lucrează blocul** (o trecere în plus, bariere, lățimea scrierilor, operanzi aduși din nou).
3. **Modelul vechi a fost optimist la fiecare restructurare cu +1,25…+2,37 ms**, mereu în aceeași direcție. Asta e corecția aplicată
   mai jos, pe capătul lent.

### 25.2 F7 socotit din nou, program cu program (prin analogie cu programele măsurate; T454c)

| Programul F7 | Față de ce program de azi | Banda nouă (12 straturi, lot 6) |
|---|---|---|
| `attn_fwd_fa` | `attn_fwd_tc` 3,145 ms fără scrierea lui P (0,51 GB, la rata A1: −0,66 ms) și fără S-ul trecerii 2 (după F1: ~0); +0…+0,45 ms reîntinderea lui O și 128 de registre; −0,5 ms dacă o singură trecere aduce K o singură dată | **1,99–2,94 ms** |
| `attn_dsum` | nou: citește O și dO (0,23 GB) + 12 lansări | **0,35–0,51 ms** |
| `attn_back_kv_fa` | dS v5 (5,856) + trecerile dK, dV ale lui `tc16_v4` (2/3 din 5,459) = 9,50 ms; scoate 3,31 GB (P citit de 3 ori, dP scris și recitit, dS f32 scris și recitit de dK; în loc: dS f16 scris) la rata A1 = −4,27 ms; capătul lent: + ratarea maximă a unei restructurări (+2,37) + scrierile f16 pe 64 biți ale lui D1 fără bariera lui (+0,5) | **5,22–8,09 ms** |
| trecerea dQ (`-DDQ_ONLY`) | trecerea 0 a dQKV-ului D1 (care citea deja f16): 5,560 / 3; +0…+0,15 ms singură | **1,85–2,00 ms** |
| **atenția** | azi 14,46 ms (os-624) | **9,42–13,55 ms** |

### 25.3 Predicțiile recalibrate (scrise ÎNAINTE de os-629)

| # | Ce | Prezis | Încredere |
|---|---|---|---|
| F-6′ | placa, lot 6: atenția 14,46 → **9,4–13,5 ms**; pasul 70,34 → **65,3–69,4 ms** (câștig −0,9…−5,0 ms; banda veche F-6: 63,5–68,0); fiecare program în banda lui din §25.2 | da | 50 % |
| F-6′a | dacă un singur program iese din bandă, acela e `attn_back_kv_fa` (un singur bloc pe SM, 255 de registre), pe partea lentă | da | 60 % |
| F-7′ | placa, lot 12 (dreapta os-620: 11,17 + 9,88 ms pe secvență, minus câștigul atenției): **119,6–127,9 ms**, **+10,0…+17,6 %** simb/s față de martorul lot 6 (banda veche F-7: 112,9–128,7 ms, +9,2…+24,5 %) | da | 45 % |

**Ce înseamnă pentru hotărâre (regula §13.4, neschimbată):** pragul „câștig ≥ 1,0 ms → implicit” stă **înăuntrul** benzii noi, aproape
de capătul ei lent: e probabil (DEDUS ~75 %), nu sigur, ca F7 să intre implicit la lot 6; la lot 12 câștigul vine mai ales din memoria
eliberată, deci F-7′ e mai sigur decât F-6′. **Dacă `attn_back_kv_fa` iese peste 8,1 ms** (F-6′a), varianta următoare e scrisă de
acum: K / V nu se mai țin în registre (citite din memoria comună la fiecare placă de rânduri), țintă ≤ 128 de registre ca să încapă 2 blocuri de 256 de fire pe SM (65 536 de registre pe SM), altfel 128 de fire pe bloc —
plan + predicții întâi, doar după cifrele plăcii.

**Nou pentru placă:** nimic (doar socoteli). Ce NU arată nimic de aici: timpul real al lui F7 — doar os-629.

## 26. Citirea rândurilor F7 de pe placă, fixată în cod ÎNAINTE de cifre (sesiunea 442, 8 dec 2026 ~04:20; T456)

os-629 era publicat, dar nerulat; os-630 aduce rândul OS-ului P6-407 cu timpul pe program
(`--pas-atentie-fa pe program (mediana pe N pasi, ms pe pas): attn_fwd_fa …, attn_dsum …, attn_back_kv_fa …,
attn_back_tile_tc16_h16_dq …; F7 in total …`). Ca judecata să nu poată fi potrivită după cifre, benzile §13.4 (F-6 / F-7) și §25
(F-6′ / F-6′a / F-7′) și regula de citire §13.4 sunt acum constante în cod, neschimbate:
`nvidia_ga104::f7_verdict` — `parse_fa_profile` (rândul P6-407; ultimul câștigă; refuză un total care nu e suma celor patru sau o
valoare fără cele 3 zecimale), `parse_fa_arena_mib` (arena din rândul P6-405), `judge_f6` (atenția în F-6 și F-6′, fiecare program în
banda lui din §25.2, F-6′a, pragul de 8,1 ms pentru varianta kv cu ≤ 128 registre, regula: pierderi → afară; câștig ≥ 1,0 ms →
implicit; 0,3–1,0 → doar lotul mare; sub 0,3 → doar lot 12), `judge_f7` (lot 12 în F-7 / F-7′, câștigul simb/s = 2 × martor / lot 12,
arena F-7a 3 824–3 828 MiB, adică 3 826,5 ± 2 rotunjit în jos cum scrie OS-ul), `report_f6` (verdictul în cuvinte).

T456 (CALCUL): rândurile de probă sunt făcute cu exact șirurile de format din `cyber-universe` (`gpu_i14.rs`, P6-405 / P6-407, citit
din repo-ul public), cu valori **inventate**; capetele F-7′ dau exact +17,6 % / +10,0 %; suma benzilor pe program = 9,41–13,54 ms
(§25: 9,4–13,5). Pierderile (F-6a) și timpul pasului le dă tot raportul OS-ului (verdictul față de S141 și pașii martorului / ai
rândului), citite de mână, ca până acum. **Nou pentru placă:** nimic. Ce NU arată nimic de aici: cifrele F7 de pe placă.

## 27. Primul rând F7 de pe placă, citit mecanic (sesiunea 443, 8 dec 2026 ~08:11–08:17; T457 CALCUL pe cifre MĂSURATE)

**Sursa (MĂSURAT, os-630, aceeași pornire, lot 6, date reale, hub `rezultate/os-automat/2026-12-08/`):** martorul
`ciclu-auto-20261208-0740.txt` și rândul `--pas-atentie-fa` `ciclu-auto-20261208-0756.txt`; în plus, ciclul 08:13 = martorul din nou
(70,212 ms, **aceleași 10 pierderi și norme** ca la 07:40, la toate zecimalele tipărite → martorul e determinist, diferențele F7 nu
sunt zgomot de la o rulare la alta). Citirea = `f7_verdict` (benzile §13.4 / §25, neschimbate) + `losses_verdict` (nou, doar
adăugare: toleranța 1e-3 a regulii §13.4 (1), cu rotunjirea la 4 zecimale a raportului socotită în favoarea rândului).

| Ce | MĂSURAT | Banda scrisă înainte | Stare |
|---|---|---|---|
| pasul lot 6 | martor **70,334** → F7 **63,907 ms** (−6,43 ms, **48 069 simb/s = 122 % din Windows**, record) | F-6 63,5–68,0 / F-6′ 65,3–69,4 | F-6 **ÎN bandă**; F-6′ **SUB** (mai bine) |
| atenția (4 programe) | 14,46 → **8,043 ms** | F-6 7,7–12,2 / F-6′ 9,4–13,5 | F-6 ÎN; F-6′ SUB |
| `attn_fwd_fa` | 1,539 ms | 1,99–2,94 | SUB |
| `attn_dsum` | 0,480 ms | 0,35–0,51 | ÎN |
| `attn_back_kv_fa` | 4,148 ms | 5,22–8,09 | SUB (F-6′a nu; pragul 8,1 ms departe → nicio variantă ≤ 128 registre) |
| dQ | 1,876 ms | 1,85–2,00 | ÎN |
| arena lot 6 (F-7a) | 3 827 MiB | 3 824–3 828 | ÎN |
| **pierderile față de martor (§13.4 (1))** | max **1,31e-3** la pasul 8 (0,9952 → 0,9965, afară și cu rotunjirea); pasul 7 **1,04e-3** (nesigur, după a 5-a zecimală); ceilalți 8 pași ≤ 6,3e-4 | ≤ 1e-3 la fiecare pas | **RATAT** (la limită) |
| normele (doar afișate, fără bandă la placă) | max **9,9e-2** la pasul 4 (2,6540 → 2,9156); față de S141 F32: martor 2,9e-2, F7 **1,3e-1** | — | de semnalat |
| pasul lot 12 (F-7 / F-7′) | rândul 3 încă nevenit la 08:17 | 112,9–128,7 / 119,6–127,9 | NOT TESTED |

**Citirea după regula scrisă înainte (§13.4 (1)):** pierderile ies din toleranța oracolului față de martor la pasul 8 (și poate la 7)
→ **F7 NU devine implicit**, oricât de rapid e. Timpul (−6,43 ms, peste pragul de 1,0 ms) ar fi dus la „implicit” dacă pierderile
treceau. Benzile de timp: modelul recalibrat (§25) a fost **pesimist** de data asta (−1,4 … −5,5 ms sub F-6′), banda veche F-6 a
nimerit; programul kv a ieșit mult sub bandă (4,15 față de 5,22–8,09).

**Context, NU criteriu (adunat după cifre, deci nu schimbă verdictul):** (a) pe placă, cele două pasuri f16 legitime măsurate în
noiembrie (`dc04bfd` / `81bd97e`) se depărtează între ele cu ≤ 1e-4 la pierdere și ≤ 2,3e-4 la normă — dar pe pasul **pe 8 biți**
nu există încă pe placă o pereche legitimă cu altă rotunjire (toate variantele de azi au dat aceiași biți), deci nu știm cât de
larg e zgomotul legitim acolo; (b) pasul pe 8 biți de azi față de oracolul independent Q3 al lui Kronos (lot 2, o singură rulare,
2 dec) a ieșit **DIFERĂ**: Q1 1,4e-3, Q2 6,9e-3 — adică pasul pe 8 biți însuși trăiește mai departe de 1e-3 de un alt pas pe 8 biți
corect; (c) în SIMULARE (§21.1, K-6) F7 pe 8 biți stătea în familia legitimă (norma 1,56 × perechea, pierderea 1,9e-4).
Ce rămâne de lămurit cinstit: abaterea normei de la S141 (1,3e-1 față de 2,9e-2 la martor) — de ce pasul 4.

**Ce poate decide Adrian (nimic nu se schimbă fără „da”):** **A.** regula rămâne: F7 oprit, martorul rămâne implicit (se pierd cele
6,4 ms). **B.** un criteriu nou pentru pasul pe 8 biți, ca F-5′ la SIMULARE: pe placă, aceeași pornire, martor + o variantă
**legitimă** a pasului pe 8 biți care schimbă rotunjirea atenției (de ales cu sesiunea OS, de ex. atenția înainte pe programul F32
în loc de nucleele tensoriale) + F7; F7 trece dacă pierderea ≤ 3 × max(abaterea perechii, 1e-3) și norma ≤ 3 × max(abaterea perechii,
2e-3) la fiecare pas (k = 3, scris acum, înainte de orice cifră nouă). Până la un răspuns: F7 rămâne opțiune oprită implicit (cum e),
rândul lot 12 se judecă la F-7 / F-7′ când vine, doar ca informație.

**Nou pentru placă:** nimic (doar citire). Teste: T457a–d.

## 28. De ce norma pasului 4 sare ~10 % la F7 — pe hârtie, din cifrele plăcii, apoi o probă în SIMULARE (sesiunea 444, 8 dec 2026 ~09:15–, FĂRĂ placă)

**28.1 Ce spun cifrele plăcii (MĂSURAT, os-630, lot 6, date reale; doar aritmetică, socotită ~09:16, înainte de orice probă).**
Normele (înainte de tăierea la 1,0) și pierderile martorului (M), ale rândului F7, ale oracolului S141 F32 și S141 bf16:

| pas | F7 / M | M / S141 F32 | F7 / S141 F32 | S141 bf16 / F32 | pierderea F7 / M |
|---|---|---|---|---|---|
| 1 | −0,18 % | +1,39 % | +1,21 % | −0,01 % | −3,9e-4 |
| 2 | +0,03 % | +0,82 % | +0,85 % | +0,16 % | −1,9e-4 |
| 3 | −0,77 % | −0,60 % | −1,37 % | +0,02 % | +2,9e-4 |
| **4** | **+9,86 %** | **+2,86 %** (cel mai mare al martorului) | **+13,0 %** | −0,19 % | **−4,5e-4** |
| 5 | −0,46 % | +2,72 % | +2,25 % | +0,01 % | +3,0e-4 |
| 6 | −0,58 % | −1,15 % | −1,72 % | −0,45 % | −6,3e-4 |
| 7 | −0,19 % | +2,20 % | +2,00 % | −0,18 % | +1,0e-3 |
| 8 | +0,09 % | +2,19 % | +2,29 % | −0,17 % | +1,3e-3 |
| 9 | −0,28 % | +2,17 % | +1,88 % | −0,17 % | −6,1e-4 |
| 10 | −0,69 % | +2,00 % | +1,29 % | −0,11 % | −6,1e-4 |

Ce se poate spune cinstit doar din ele:
1. **E o abatere a gradientului unui singur pas, nu o deriva a drumului.** La pasul 4 greutățile sunt (aproape) aceleași în cele
   două rânduri: pierderea pasului 4 diferă cu 4,5e-4, iar pașii 1–3 cu ≤ 3,9e-4. Normele pașilor 5–10 revin la ≤ 0,7 % de martor.
   Deci la pasul 4 F7 a calculat **alt gradient pe același lot**, nu un gradient pe alte greutăți.
2. **Mărimea:** ‖g_F7 − g_M‖ ≥ |‖g_F7‖ − ‖g_M‖| = **0,262** (9,9 % din ‖g_M‖); dacă abaterea ar fi perpendiculară pe g_M, ar fi
   √(2,9156² − 2,6540²) = **1,21** (45 % din ‖g_M‖). Următoarea cea mai mare abatere a normei (pasul 3) e 0,77 % → pasul 4 e de
   **12,8 ×** peste. Pe placă, perechea f16 legitimă din noiembrie se depărta cu ≤ 2,3e-4 la normă → pasul 4 e de ~430 × peste ea.
   **Nu arată a rotunjire obișnuită** (care ar fi la fel de mică la toți pașii), ci a unui eveniment localizat pe lotul pasului 4.
3. **Lotul pasului 4 e „sensibil” și la martor:** martorul se depărtează de S141 cel mai mult tot la pasul 4 (+2,86 %), în timp ce
   bf16 al PyTorch față de F32 e acolo doar −0,19 %. Deci lotul 4 amplifică orice diferență a pasului pe 8 biți, iar F7 o amplifică
   mult mai tare.
4. **Pierderile pașilor 7–8 (cele care au oprit F7)** vin, foarte probabil, din același pas 4: tăierea la norma 1,0 și AdamW
   (β₂ = 0,999 ține minte pătratele) duc abaterea gradientului din pasul 4 în pașii următori. Asta e o deducție, nu o măsurătoare.

**28.2 Ipoteze (nedovedite; ce ar deosebi una de alta):**
- **I1 — atenția F7 însăși** greșește mult mai mult decât azi pe un tip de date pe care probele noastre nu l-au acoperit (T441 a
  folosit T ≤ 256, valori ~uniforme, softmax neascuțit; lotul real are T = 512, capete cu softmax foarte ascuțit / „scurgeri” spre
  primul simbol, dO mic la lot 6 cu S = 16 384). Se poate proba în SIMULARE (28.3).
- **I2 — întâlnirea cu pasul pe 8 biți:** o valoare mare (dar corectă în f16) a lui dQKV din F7 pe lotul 4 schimbă maximul după
  care se rotunjește perechea qkv pe 8 biți → zgomot mare pe toată perechea. Nu se poate proba fără lotul real (datele sunt pe
  stickul lui Adrian, 2,7 GB; în hub sunt doar pozițiile loturilor).
- **I3 — programul de pe placă ≠ modelul** într-un caz pe care SIMULAREA nu-l atinge. Doar placa poate arăta.

**28.3 Proba în SIMULARE (T458, PROCESOR, scrisă după predicții) și predicțiile (scrise ÎNAINTE de a rula, ~09:18):**
oracolul F7 (`attn_flash`) și lanțul de azi (`attn_fwd_tc` → `back0_model` → `attn_tc::model`) față de atenția în f64, pe
**T = 512**, un cap, în 4 regimuri: **R0** ca T441 (valori uniforme); **R1** softmax ascuțit (Q, K de 4 ori mai mari → logit-uri
×16) + o cheie 0 foarte mare („scurgerea” spre primul simbol); **R2** dO mic (amplitudine 2e-4: lângă cel mai mic număr normal f16,
6,1e-5); **R3** = R1 + R2.

| # | Predicția | Prag |
|---|---|---|
| P28-1 | în toate cele 4 regimuri, eroarea F7 față de f64 ≤ 1,5 × eroarea lanțului de azi, la dQ, dK, dV (ca F-1) | da, 70 % |
| P28-2 | în toate, F7 față de azi ≤ 2e-3 la dQ / dK / dV (norma relativă) | R0 da; R1–R3 50 % |
| P28-3 | nicio abatere F7 față de azi ≥ 1e-2 la dQ / dK / dV, în niciun regim (adică atenția singură, în model, NU poate da 10 % la norma gradientului) | da, 80 % |

Dacă P28-3 ține: **I1 slăbește** (în model), rămân I2 / I3 → doar o probă pe placă le deosebește (28.4). Dacă P28-3 cade: am găsit
regimul, iar F7 rămâne oprit până la o reparație (plan nou, predicții întâi).

**28.4 Ce s-ar cere pe placă (doar propunere, NIMIC fără „da”-ul lui Adrian; F7 rămâne oprit):** același martor + rândul F7, dar cu
norma gradientului **pe fiecare grup de greutăți** la pasul 4 (12 straturi × {qkv, proiecția atenției, MLP}, încorporări, cap). Dacă
diferența stă doar în qkv-ul unui strat → I2 / I3 în atenție; dacă e răspândită → altceva. Asta cere cod în OS (citirea normelor pe
bucăți din gradient), deci e o decizie a lui Adrian și a sesiunii OS, nu a mea.

**28.5 Rezultatul probei T458 (SIMULARE / PROCESOR, `crates/gpu-compute/tests/c173_f_norma_pas4.rs`, ~09:20; predicțiile din
28.3 neschimbate).** Eroarea relativă (norma) față de atenția în f64, T = 512, un cap:

| Regim | azi dQ / dK / dV | F7 dQ / dK / dV | F7 față de azi dQ / dK / dV |
|---|---|---|---|
| R0 uniform | 2,20e-4 / 2,22e-4 / 2,03e-4 | 2,36e-4 / 2,29e-4 / 2,03e-4 | 2,24e-4 / 2,19e-4 / 8,2e-6 |
| R1 ascuțit + „scurgere” | 2,21e-4 / 1,94e-4 / 1,57e-4 | 2,42e-4 / 2,20e-4 / 1,57e-4 | 2,15e-4 / 1,98e-4 / 2,0e-6 |
| R2 dO mic (2e-4) | **2,33e-2 / 2,21e-2** / 2,03e-4 | **2,33e-2 / 2,21e-2** / 2,03e-4 | 9,1e-4 / 8,7e-4 / 8,2e-6 |
| R3 = R1 + R2 | 2,03e-3 / 1,83e-3 / 1,57e-4 | 2,03e-3 / 1,82e-3 / 1,57e-4 | 4,1e-4 / 3,7e-4 / 2,0e-6 |

- **P28-1 (F7 ≤ 1,5 × azi): ține** în toate regimurile (cel mai rău raport 1,13 la dK în R1).
- **P28-2 (F7 față de azi ≤ 2e-3): ține** în toate (cel mai mare 9,1e-4, la dQ în R2).
- **P28-3 (nicio abatere F7 față de azi ≥ 1e-2): ține** — și e acum o aserțiune în test.

**Ce înseamnă (cinstit):** în model, atenția F7 singură rămâne la ≤ 1e-3 de lanțul de azi chiar pe date ascuțite, lungi (T = 512)
și cu dO mic. Asta **nu poate da 10 % la norma gradientului** → ipoteza I1 slăbește (în SIMULARE). Rămân I2 (întâlnirea cu
rotunjirea pe 8 biți a perechii qkv pe lotul real) și I3 (programul de pe placă ≠ model într-un caz neacoperit), pe care doar o
probă pe placă le deosebește (28.4). **Verdictul F7 nu se schimbă:** rămâne oprit, decizia A / B e a lui Adrian.

**Observație în plus (nu era întrebată, de semnalat):** în R2 (dO lângă cel mai mic număr normal f16) **ambele** lanțuri pierd ~2 %
la dQ / dK (dS cade în numerele subnormale ale f16). Scara erorii S = 16 384 a fost aleasă pentru lot 2 (`LOSS_SCALE_513`); la lot 6
d(logits) e de 3 × mai mic. Nu știm cât de mic e dO pe placă la lot 6 — nu e o cifră măsurată, deci doar o întrebare pentru mai
târziu (o scară mai mare la lot 6 ar fi o schimbare a pasului, cu plan și predicții, nu acum). Nu explică diferența F7 / martor
(e la fel la amândouă).

**Nou pentru placă:** nimic. Teste: T458 (PROCESOR) PASS; `gpu-compute` 129 PASS; fmt; clippy `-D warnings` (Rust 1.100.1);
build `x86_64-unknown-none`.

## 29. Răspunsul lui Adrian („1”, 8 dec 09:12) și regula probei lungi, scrisă ÎNAINTE de orice cifră (sesiunea 445, 8 dec 2026 ~10:20, FĂRĂ placă, fără cod)

**Ce a cerut (hub, centrul 09:13):** F7 devine implicit doar dacă (a) Cyber-GPU lămurește abaterea (pasul 4 +9,9 % la normă;
pierderea pasului 8 1,31e-3) și (b) o antrenare mai lungă martor / F7, pe aceleași date reale, arată că învață la fel, cu regula
scrisă înainte. Sesiunea OS (09:55): azi rândul `--date-reale` are fix 10 pași; cu o opțiune nouă `--pasi-513 N` se pot 500–2 000
de pași pe variantă (~70 s la 1 000 de pași). Din cauza pauzei C-190 (8 dec 12:00), nu s-a scris încă.

**29.1 Suspecții centrului față de dovezile pe care le avem deja (nimic rulat nou):**

| Suspect | Unde e acoperit | Ce arată |
|---|---|---|
| dS rotunjit în f16 | oracolul F7 (`attn_flash::back`) îl rotunjește exact ca programul; T458 R0–R3 (T = 512, softmax ascuțit + „scurgere”, dO mic) | F7 față de azi ≤ 9,1e-4 la dQ / dK / dV |
| lse (păstrat în loc de P) | `attn_flash::fwd` + refacerea P în `back`; T441 / T442 / T458 | idem; programele de pe placă = oracolul bit cu bit în SIMULARE (T442, T445, T447) |
| D = Σ f16(dO)·O | `attn_flash::dsum` (dO în f16, suma în f32); T445 / T458 | idem |

Cei trei **împreună**, în model, rămân la ≤ 1e-3 de lanțul de azi, deci nu pot da 10 % la norma gradientului (§28.5). Separat nu
i-am probat (oracolul nu are comutatoare pentru ei; ar fi cod nou, amânat de pauză). Rămân I2 (rotunjirea pe 8 biți a perechii qkv
pe lotul real) și I3 (placa ≠ model) — **amândouă cer placa**. Deci „varianta reparată” nu se poate aduce cinstit acum: nu știm ce
să reparăm. Ce se poate face e să pregătim proba care lămurește (29.2–29.3).

**29.2 Rândul cerut OS-ului (după repornire, doar cu „da”-ul lui Adrian):** aceeași pornire, lot 6, `--date-reale` (datele de pe
stick după pasul 10), **N = 1 000 de pași**: martorul, apoi `--pas-atentie-fa`, aceleași poziții ale loturilor în ambele. Pe fiecare
pas: pierderea și norma (înainte de tăiere). Opțional (pentru I2 / I3): la orice pas unde norma F7 / martor iese din ±5 %, normele pe
grupuri de greutăți (§28.4) pentru acel pas, în ambele rânduri.

**29.3 Regula (scrisă acum; nu se schimbă după cifre).** F7 „învață la fel” doar dacă trec toate trei:
- **LL-1** media pierderii pe pașii 751–1 000: |F7 − martor| / martor **≤ 1 %**;
- **LL-2** media mobilă pe 50 de pași a pierderii: F7 nu stă peste martor cu mai mult de **+2 %** la niciun pas după pasul 50;
- **LL-3** fără NaN / Inf / pași săriți; mediana raportului normelor F7 / martor în **[0,95; 1,05]**; pași cu raportul în afara
  ±5 %: **≤ 20 din 1 000** (dacă sunt mai mulți, „pasul 4” e un fenomen repetat, nu o întâmplare).
Oricare picată → F7 rămâne oprit. Toate trecute + (a) lămurită → propunerea către Adrian să devină implicit.

**Predicțiile mele (scrise înainte):** LL-1 trece (70 %); LL-2 trece (65 %); LL-3 trece (55 % — pasul 4 poate să se repete pe
loturi asemănătoare). Dacă LL-3 cade cu mulți pași ieșiți: I2 / I3 devin principalii suspecți și normele pe grupuri le deosebesc.

**Nou pentru placă:** nimic. Nicio linie de cod schimbată.

## 30. Pachetul F7 (C-192 nr. 2, SG-1): citirea probei lungi și proba de cauză, fixate în cod ÎNAINTE de cifre (sesiunea 446, 8 dec 2026 ~15:40, FĂRĂ placă)

**Ce cere SG-1 (Adrian, 8 dec 11:44):** F7 devine implicit doar dacă trec (a) proba de cauză (§28.4) și (b) proba lungă (§29).
Rândurile le face OS-ul (C-191 nr. 2, P6-409, în lucru de la 14:40). Partea noastră, înainte de orice cifră: judecata
mecanică, în cod, după regulile deja scrise — fără să le schimbăm.

**30.1 Proba lungă (b) — `nvidia_ga104::f7_long::judge_long`.** Intrare: pierderea și norma (înainte de tăiere) pe fiecare pas,
martor și F7, aceeași pornire. Regula = §29.3 neschimbată, cu citirea exactă scrisă acum:
- LL-1: media pierderii pe pașii 751–1 000 (numărați de la 1), |F7 − M| / M ≤ 1 %. Cere cel puțin 1 000 de pași în ambele
  rânduri; cu mai puțini → „nu se poate judeca” (nu „trece”).
- LL-2: media mobilă pe 50 de pași = media pașilor s − 49 … s; pentru fiecare s de la 51 la ultimul, MA_F7(s) ≤ 1,02 · MA_M(s).
- LL-3: aceeași lungime, nicio valoare NaN / Inf; mediana lui norma_F7 / norma_M în [0,95; 1,05]; pași cu |raport − 1| > 0,05:
  cel mult 20 (la 1 000 de pași).
- Verdict: trece doar dacă trec toate trei. Funcția întoarce și lista pașilor ieșiți din ±5 % (pentru 30.2).

**30.2 Proba de cauză (a) — `nvidia_ga104::f7_long::{grad_groups, judge_cause}`.** Ce se măsoară: norma gradientului pe
**grupuri** (pe fiecare strat: ln1, qkv = `in_proj` greutate + bias, out, ln2, fc, proj; plus `emb_token` (și capul legat),
`emb_pozitie`, `ln` final), la același pas, în martor și în F7. `grad_groups` dă intervalele din bufferul plat al gradientului
(ordinea `named_parameters()`, `Plan::off`); OS-ul poate socoti normele fie pe placă (programul `gnorm` existent, `Partial` +
`Finish` pe fiecare interval — nimic nou pe placă), fie pe procesor, după o citire a gradientului. Pașii: 1–10 (cuprind pasul 4
din os-630) și orice pas pe care OS-ul îl găsește ieșit din ±5 % dacă îl are la îndemână.

Regula (scrisă acum): r_g = n_F7,g / n_M,g; un grup **se abate** dacă |r_g − 1| > 1 % (pe placă perechea legitimă se abătea cu
≤ 2,3e-4 la norma totală). Drumul înapoi merge de la ultimul strat spre primul, iar în strat în ordinea proj → fc → ln2 → out →
qkv → ln1; `emb_token` (cu capul legat) și `emb_pozitie` nu localizează nimic (capul e primul, încorporarea ultima).
- **Stratul sursă** L* = cel mai înalt strat cu un grup care se abate; **grupul sursă** = primul grup care se abate în L*, în
  ordinea drumului înapoi.
- Verdict **Atenție(L*)**: grupul sursă e qkv (atenția înapoi a stratului L* scrie dQKV, din care iese gradientul qkv), iar
  `ln` final și toate straturile de deasupra lui L* nu se abat → abaterea pornește din atenția stratului L* (I2 sau I3).
- Verdict **AltGrup(L*, g)**: grupul sursă e altul (proj / fc / ln2 / out) → abaterea vine din drumul înainte sau din alt
  program, nu din atenția înapoi; F7 rămâne oprit și se scrie un plan nou.
- Verdict **Nimic**: niciun grup de strat nu se abate peste 1 % → la acel pas diferența e întinsă subțire (nu un eveniment).
- Pe lângă verdict: partea din Σ_g |n_F7,g² − n_M,g²| care stă în L* și dedesubt (cât din abatere explică sursa).
- **Ce NU deosebește această probă:** I2 de I3 (amândouă pornesc din atenția stratului L*). Dacă iese Atenție(L*), pasul
  următor (plan nou, cu predicții) e maximul lui dQKV al stratului L* în ambele rânduri — o diferență mare de maxim = I2.

**30.3 „dO lângă subnormale” (c), dacă OS-ul îl poate citi — `nvidia_ga104::f7_long::f16_small_share`.** Pe un buffer f16
(biți), numărul de valori zero, subnormale (|x| < 6,1e-5, ≠ 0) și normale. Unde: `d(logits)` scalat cu S (sau dO-ul atenției,
dacă OS-ul îl are), la pasul 4, lot 6. Regula: dacă subnormalele sunt ≥ 1 % din valorile nenule → semnal că S = 16 384 e mic
la lot 6 → plan separat (o schimbare a scării e o schimbare a pasului, nu se face în acest pachet). Doar informație.

**30.4 Predicțiile (scrise ÎNAINTE de cod și de cifre):**

| # | Predicția | Probabilitate |
|---|---|---|
| PL-1 | proba lungă: LL-1 trece | 70 % (ca §29.3) |
| PL-2 | LL-2 trece | 65 % |
| PL-3 | LL-3 trece | 55 % |
| PC-1 | la pasul 4 (sau primul pas ieșit din ±5 %), verdictul cauzei e **Atenție(L*)** | 60 % |
| PC-2 | … e **AltGrup** | 25 % |
| PC-3 | … e **Nimic** | 15 % |
| PC-4 | dacă iese Atenție(L*), sursa explică ≥ 90 % din Σ |n_F7² − n_M²| | 70 % |
| PS-1 | (c) subnormalele în `S·d(logits)` la lot 6 sunt < 1 % din valorile nenule | 60 % |

Testele (T459, CALCUL pe cifre inventate, etichetate ca atare) fixează doar citirea: că regula scrisă mai sus e cea din cod.
**Nou pentru placă:** nimic (nicio scriere, niciun program nou; `gnorm` există deja pe placă).

## 31. Verdictul pachetului F7 pe cifrele de pe placă (sesiunea 448, 10 dec 2026 ~09:30, FĂRĂ placă; cifrele MĂSURATE în os-647)

**Datele:** proba pornită de centru pe `os-647` (10 dec 08:01–08:46, workstation, RTX 3070 Ti): martorul (`ciclu-auto-20261210-0821.txt`,
SHA-256 `105d0b9c…f14d`) și F7 (`…-0839.txt`, `03462fa0…c20e`), aceeași pornire, lot 6, `--date-reale`, `--pasi-513 1000`,
`--norme-grupuri`; în hub `rezultate/os-automat/2026-12-10/`. Rândurile `pas-lung` (1 000 + 1 000) și `norme-grupuri` (10 + 10, câte
75 de grupuri) copiate neschimbate în `crates/nvidia-ga104/tests/date/os647_*.txt`. Citirea: `f7_long` din `ab1478c`, **regulile
neschimbate**; s-a adăugat doar `f7_long::os_rows`, care scoate prefixul pus de OS în fața rândurilor (prevăzut în nota pachetului).
Testul T460 (`calc_c192_f7_verdict_os647.rs`). Verificarea cititorului: pierderea pașilor 1 / 1000 și media 751–1000 a martorului
(1,66196) sunt aceleași ca în rezumatul OS-ului; OS-ul a socotit și el `judge_cause` pe aceleași rânduri — aceleași cauze.

**31.1 Proba lungă (b), §29.3:**
- LL-1 **TRECE**: |F7 − M| / M pe pașii 751–1000 = **0,0142 %** (prag 1 %).
- LL-2 **TRECE**: cel mai mare MA50_F7 / MA50_M − 1 = **+0,0601 %** la pasul 68 (prag +2 %).
- LL-3 **PICĂ**: totul finit; mediana normelor F7 / M = **1,0005** (în [0,95; 1,05]), dar **61 de pași** ieșiți din ±5 % (cel mult 20).
  Primul e tot pasul 4 (ca în os-630); restul sunt împrăștiați pe toată proba (24, 32, 46, 69–71, … 998).
- **Verdict (b): PICĂ → F7 rămâne oprit.**

**31.2 Proba de cauză (a), §30.2:** la **fiecare** din pașii 1–10 verdictul e **AltGrup** (sursa: s11.fc la pașii 1, 2, 4, 6, 10;
s11.proj la 3, 8; s11.ln2 la 5, 7; `ln` final la 9), niciodată Atenție(L*), niciodată Nimic. La pasul 4: AltGrup(s11.fc), grupurile
cele mai abătute fiind jos (s0.fc +50 %, s0.out +31 %, s2.ln1 +16 %, s0.proj +13 %). După regulă: abaterea nu pornește din atenția
înapoi → **F7 rămâne oprit și orice continuare cere un plan nou** (nu se începe fără comandă).

**31.3 Predicțiile (§30.4) față de cifre:** PL-1 (LL-1 trece, 70 %) — da; PL-2 (65 %) — da; PL-3 (LL-3 trece, 55 %) — **ratată**;
PC-1 (Atenție, 60 %) — **ratată**; PC-2 (AltGrup, 25 %) — a ieșit; PC-3 (Nimic) — nu; PC-4 — nu se aplică; PS-1 (subnormale) — nemăsurat
(rândul (c) n-a fost în pornire).

**31.4 Ce se vede, separat de verdict (observație, NU regulă nouă):**
- F7 schimbă și drumul **înainte** (`attn_fwd_fa`): pierderea pasului 1, cu aceleași greutăți, e deja alta (1,019073 → 1,018681,
  −3,8e-4 relativ). De aceea, încă de la pasul 1, se abat grupuri de sus (s11.fc) și de jos: proba §30.2 presupunea, fără s-o scrie,
  un drum înainte identic; pe placă nu e. Rezultatul AltGrup se citește deci „diferența e deja în drumul înainte”, nu „altă piesă
  e stricată”.
- Media învățării e aceeași (LL-1 și LL-2 trec cu de ~70 și ~33 de ori sub prag), dar norma pe pas „tremură” mai mult decât permite
  LL-3. Grupurile LayerNorm (`ln2` din straturile 7–10) au cele mai mari abateri relative, pe norme mici.
- Ce ar însemna asta pentru o hotărâre (F7 implicit cu altă regulă, sau un plan nou) **nu e al meu**: regula scrisă înainte a picat
  și rămâne neschimbată. Direcția C-197 (după verdict, doar ce ajută antrenarea lungă în OS) decide dacă F7 se mai reia.

**Nou pentru placă:** nimic. Cod: doar `os_rows` (adăugat) și testul T460.
