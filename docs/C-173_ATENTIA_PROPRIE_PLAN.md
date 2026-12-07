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
| F1-3 placa: `attn_fwd_tc` 3,135 → 2,1–2,8 ms; pasul −0,3…−1,0 ms; aceleași numere | — | **NOT TESTED** (de rulat) |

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
| D1-3 placa: dS + dQKV 11,28 → 10,2–11,0 ms; pasul −0,3…−1,1 ms; aceleași numere | — | **NOT TESTED** (de rulat) |

**Ce rămâne presupunere:** că `F2FP.PACK_AB` rotunjește la fel în ambele programe (aceeași instrucțiune — așa crede și modelul de azi) și
că bariera ordonează memoria bufferului pe placă (scrisă cu semantica cerută de Vulkan; NAK pune `membar`). Proba: rândul de pe placă.

**Nou pentru placă:** trei programe (dS 16416 B `67af1636…`, dQKV 17936 B `958ed4fe…`, dQKV `_pm` 22912 B `e316d19a…`), aceleași intrări,
fără registre ale plăcii, fără firmware, fără memorie nouă. Nimic nu a rulat pe placă. Nota pentru OS:
`integration/cyber-universe/C-173_D1_attn-ds-f16.md` (rândul `--pas-atentie-h16`, **amândouă programele deodată**).
