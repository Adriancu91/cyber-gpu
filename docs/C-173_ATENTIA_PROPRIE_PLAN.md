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
