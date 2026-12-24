# C-210, notele centrului 21:18 și 21:27 — ECONOMIA MOTORULUI: bugetul pasului, R-1, R-3, R-4, R-5, vocabularul

Sesiunea Cyber-GPU 501, 24 dec 2026, ~21:35–23:30 (ora României), în cloud, **FĂRĂ placă**. Ordinul: Adrian, 21:14 („calcule în bucle și
refolosire de calcule”), planul centrului `studiu/2026-12-23_programul-x10/ECONOMIA-MOTORULUI.md`. Nimic de aici n-a rulat pe RTX 3070 Ti.
Testul nou: **T515** (`crates/nvidia-ga104/tests/calc_c210_bugetul_pasului.rs`, CALCUL: construiește pe gazdă exact lista de comenzi a
pasului de noapte — aceleași octeți ca T473 — și citește din fiecare comandă ce zone de memorie atinge).

**Etichete:** MĂSURAT = cifră din rapoartele plăcii; CALCUL = socoteală pe gazdă din codul nostru (sigură pentru codul nostru, nu pentru
ce face OS-ul în jurul lui); DEDUS = estimare; „sigur / probabil” = cât ne bizuim.

## 1. Predicțiile T515 (scrise ÎNAINTEA testului; regula nu se schimbă după cifre)

Forma nopții: 12 × 768, lot 6 × 512, lanțul implicit (`--pas-q8` + v10 + capul f16 + `-wq -wqa -cst -pmax`), un micro-lot (cele 4
micro-loturi repetă aceeași listă). „Atinge” = adresa zonei apare în argumentele comenzii (cbuf) sau într-un tabel citit de ea.

| # | Ce | Regula (DA dacă) | Predicția |
|---|---|---|---|
| B1 | arena | `Plan::bytes` = 4 689 MiB (± 1) și lista are 487 de comenzi (ca T473) | DA, 95 % |
| B2 | `dlogits` (192 MiB, f32) | nicio comandă a lanțului nu-l atinge (capul o16 scrie doar copia f16 a lui dY) | DA, 75 % |
| B3 | `logits` (192 MiB, f32) | ultima comandă care îl atinge e eroarea (`xent_o16`), înaintea primei comenzi „inapoi” | DA, 70 % |
| B4 | vârful memoriei vii | cea mai mare sumă a zonelor vii la aceeași comandă ≤ totalul alocat − 300 MiB (adică R-3 poate câștiga ≥ 300 MiB) | DA, 65 % |
| B5 | vocabularul | comanda logit-urilor citește `emb_token.weight` (aceeași matrice ca intrarea); nu există altă matrice de ieșire | DA, 95 % |
| B6 | zonele de după arenă | fiecare (copiile int8, scratch-ul q8, copiile f16, dY f16, tabelele -wq / -wqa / -cst / -pmax) e atinsă de cel puțin o comandă (niciuna moartă) | DA, 85 % |

Rezultatul e la §7 (scris după rulare).

## 2. Pe scurt (pentru centru și pentru Adrian)

- **Socoteala centrului din §1 e corectă** (liberul ≈ 907 MiB). Două corecturi mici: (a) pasul de noapte are **1 964 de lansări**, nu 853
  (MĂSURAT, raportul nopții A `ciclu-auto-20261224-0324.txt` r. 351: „1964 lansari in 8 parti”; ≈ 4 × 491, câte un lanț de ~487 + copiile
  lotului pe micro-lot); (b) cele 372 MiB ale unei „copii a zonelor lanțului” sunt **exact toate zonele de după arenă** (copiile int8 ale
  greutăților 162,6 + scratch-ul q8 18,6 + copiile f16 29 + dY f16 96 + tabelele și lucrul lor 66,8 = 372,9 MiB, CALCUL T515).
- **Am găsit risipă nouă, fără niciun număr schimbat (R-3): ~390 MiB la 12 × 768, lot 6** (CALCUL, T515): `dlogits` (192 MiB) nu mai e scris
  de nimeni de când capul e pe f16 (o16); `dwide` (36 MiB) nu e folosit deloc; zonele drumului înapoi (162 MiB vii) încep după ce `logits`
  (192 MiB) moare și pot sta în locul lui. Cost: 0 ms.
- **R-4 „refac în loc să țin” e de 6–9 ori mai ieftin pe MiB decât mutarea în RAM** (DEDUS pe timpi MĂSURAȚI): de ex. `act` refăcut din `u`
  eliberează 432 MiB la 12 straturi pentru +9 ms pe pas (RAM: +71 ms pentru aceeași memorie).
- **R-5: la generare, pe placă, calculele simbolurilor scrise se țin deja** (sigur: cache-urile K / V de 36 MiB, 89 de lansări pe simbol, la fel
  la fiecare simbol). Câștigul ×3 nu poate veni de aici; timpul e în driver (~0,9 ms din ~1,9 ms pe simbol, MĂSURAT).
- **Vocabularul: sigur aceeași matrice** la intrare și la ieșire (`emb_token.weight` e singurul tensor 16 384 × 768; capul citește copia lui f16,
  refăcută la începutul fiecărui pas; gradientul ei primește și partea de la intrare, și pe cea de la ieșire).

## 3. Tabelul bugetului (12 × 768, lot 6 × 4, forma nopții A)

Memoria: zone din `Plan` și din zonele pasului pe 8 biți (CALCUL, T515, aceleași 487 de comenzi și aceiași octeți ca T473). „Viu” = de la prima
la ultima comandă a unui micro-lot (0 … 486) care numește zona; „tot pasul” = starea, intrările, tabelele (trec de la un pas la altul).

| Zona | MiB | Vie (comenzile unui micro-lot) | Ce e | Etichetă |
|---|---|---|---|---|
| `w` greutățile | 374,0 | tot pasul | f32 | CALCUL |
| `g` gradientul | 374,0 | tot pasul (scris 116 … 486) | f32 | CALCUL |
| `m`, `v` (AdamW) | 747,9 | tot pasul (citite doar la 486, optimizatorul) | f32 | CALCUL |
| ieșirile straturilor `x0`, `x_out` | 117,0 | 4 … 479 | 13 × 9 MiB | CALCUL |
| `x_mid` | 108,0 | 9 … 463 | 12 × 9 | CALCUL |
| `h1`, `h2` (ieșirile LN) | 216,0 | 5 … 474 | 24 × 9 | CALCUL |
| `qkv` | 324,0 | 6 … 471 | 12 × 27 | CALCUL |
| **P al atenției** | **864,0** | 7 … 471 | 12 × 72 (B · H · T · T f32) | CALCUL |
| `att` | 108,0 | 7 … 466 | 12 × 9 | CALCUL |
| **`u`, `act` (MLP)** | **864,0** | 11 … 453 | 24 × 36 | CALCUL |
| LN: medii, rstd | 0,6 | 5 … 479 | | CALCUL |
| `hf` (LN final, f32) | 9,0 | doar 113 (o singură comandă: scris, necitit — capul citește copia f16) | | CALCUL; „de prisos” = probabil |
| `logits` f32 | 192,0 | 114 … 115 | | CALCUL |
| **`dlogits` f32** | **192,0** | **niciodată scris** (adresa apare doar în argumentele erorii `xent_o16`, care nu scrie acolo) | | CALCUL + codul `v10_xent_o16` (sigur) |
| zonele drumului înapoi (`dx`×2, `dtmp`, `dwide2`, `dqkv`, `ds`) | 162,0 | 117 … 481 | | CALCUL |
| **`dwide`** | **36,0** | **neatins de nicio comandă** | | CALCUL (sigur) |
| norma (parțiale), lotul, listele | 0,2 | tot pasul / 483 … 484 | | CALCUL |
| **arena** | **4 689,9** | | MĂSURAT: 4 689 (r. 298) | CALCUL = MĂSURAT |
| `acc` (adunarea de 4) | 374 | tot pasul | | MĂSURAT (r. 341) |
| copiile int8 ale greutăților | 162,6 | 1 … 475 (refăcute la fiecare micro-lot) | | CALCUL = MĂSURAT 162 |
| scratch-ul q8 (lotul pe 8 biți) | 18,6 | 5 … 476 (`part`, 576 KiB, neatins) | | CALCUL |
| copiile f16 (capul v10) | 29,0 | 0 … 117 | | CALCUL; MĂSURAT 28 |
| dY f16 al capului | 96,0 | 115 … 117 | | CALCUL = MĂSURAT |
| tabelele `-wq -wqa -cst -pmax` + lucrul lor | 66,8 | tabelele tot pasul; lucrul 1 … 482 | | CALCUL = MĂSURAT 67 |
| **3 copii ale zonelor lanțului** (doar adunarea de azi) | **1 117** | câte una pe micro-lotul 1 … 3 | copia = cele 372,9 MiB de mai sus | MĂSURAT |
| **liber** | **≈ 907** | | 2 024 − 1 117 (r. 341) | MĂSURAT |

**Vârful memoriei vii** (un micro-lot, fără `acc` și fără copii): **4 711,5 MiB la comanda 115 (eroarea)** din 5 061,6 alocați. La vârf sunt vii
toate activările păstrate (2 602 MiB), starea (1 496), `logits` + `dlogits` (384), dY f16 (96), copiile f16 (29), jumătate din copiile int8 (81).

**Timpul pe feluri** (pasul de noapte MĂSURAT 273,3 ms; împărțirea = profilul MĂSURAT al unui lanț lot 6, os-620, `ciclu-auto-20261207-1045.txt`,
× 4 micro-loturi — DEDUS, profilul pe pas al nopții nu e în raport):

| Etapa | Un lanț (MĂSURAT) | Pe pas (× 4, DEDUS) | % |
|---|---|---|---|
| înapoi | 43,69 ms (367 lansări) | 174,7 | 64 % |
| înainte | 17,96 ms (111) | 71,9 | 26 % |
| copiile int8 ale greutăților (`q8`) | 1,62 (3) | 6,5 (VITEZA nr. 4 le face o dată: −4,9) | 2,4 % |
| eroarea | 1,25 (1) | 5,0 | 1,8 % |
| copia f16 a capului | 0,17 (1) | 0,7 | 0,3 % |
| optimizatorul | 5,53 (4) | 5,5 (o dată pe pas) | 2,0 % |
| adunarea `acc` + restul | — | 8,9 (273,3 − 264,4) | 3,3 % |

Programele cele mai scumpe (un lanț, MĂSURAT): produsele int8 `mm_s8_v9n_nt_rs*` 22,7 ms (32 %); **rotunjirile `q8_wq` + `q8_wmax` +
`q8_wscale*` 10,1 ms (14 %)** — din care doar 1,6 ms sunt copiile greutăților, restul e rotunjirea lui dY și X la cele 48 de perechi dX / dW;
atenția 14,4 ms (20 %); capul 7,0 ms; `colsum_part` 3,4; LN 3,5.

## 4. R-1: ce mai rămâne după zonele comune (nota 21:27, p. 3)

- **De ce are fiecare micro-lot copia lui** (sigur, `docs/C-205_ZONE_COMUNE.md` §2): micro-lotul 0 scria gradientul direct în `acc`, deci avea alt
  plan și alte tabele (tabelele `-wqa` / `-cst` țin adresa gradientului); OS-ul n-a refolosit zonele fără verificarea noastră (P6-366).
  Cu `micro_mixed_shared` toate micro-loturile au aceeași listă, plus o copie `acc = g`. **Ce s-ar strica:** nimic în biți (Z1–Z3 SIMULARE, la bit);
  condiția e în OS: aria lotului și zonele de comenzi `ctls_a` rămân câte una pe lanț. **Cost:** copia `acc = g`, ~1–2 ms pe pas (DEDUS).
- **După zonele comune nu mai e nimic dublat între micro-loturi** (sigur, T515: copia era exact zonele de după arenă). Ce mai rămâne de câștigat
  în jurul loturilor mici, deja scrise și predate: **VITEZA nr. 4** (copiile int8 + f16 o dată pe pas: −4…−6 ms, nicio memorie) și **VITEZA nr. 5**
  (fără `acc`: −326 MiB, −3…−8 ms). Ambele: aceleași numere, opțiuni oprite implicit, predicțiile la predările din `stare/cyber-gpu.md`.

## 5. R-3: zone care nu se întâlnesc în timp

| Ce | MiB | De ce se poate | Etichetă |
|---|---|---|---|
| `dlogits` f32 scos | 192 | nescris, necitit de când capul e pe o16 (C-168 F4e) | **sigur** (codul + T347 SIMULARE + T515) |
| `dwide` scos | 36 | nicio comandă a lanțului implicit nu-l numește (GELU' lipit scrie în `dwide2`) | **sigur** pe lanțul implicit (alte opțiuni vechi îl folosesc: rămâne pentru ele) |
| zonele drumului înapoi în locul lui `logits` | 162 | `logits` moare la 115, ele încep la 117 | **probabil** (OS-ul nu citește `logits` la antrenare — de confirmat de sesiunea OS) |
| `hf` f32 | 9 | scris, necitit | probabil (de verificat cine îl mai cere) |
| **total** | **~390** (+9) | aceleași adrese mutate, nicio comandă nouă, niciun program nou | **0 ms** |

Restul arenei nu se poate suprapune: toate activările păstrate sunt vii în același timp la capătul drumului înainte (vârful de la 115); acolo
ajută doar R-4. Un câștig mic, probabil, de cercetat: jumătate din copiile int8 (81 MiB) sunt vii doar înainte sau doar înapoi.
Câștigul nu crește cu straturile (`logits` ține de lot și vocabular): ~390 MiB și la 16 sau 26 de straturi, lot 6.
**Predicția pentru proba pe placă (scrisă acum, înaintea codului):** cu R-3 în bibliotecă și în OS, 6 × 4, 200 de pași față de martor:
R3-a pierderile la bit (95 %); R3-b liberul MĂSURAT +390 ± 10 MiB (85 %); R3-c pasul ±1 % (90 %). Trece doar cu a și b DA.

## 6. R-4: „refac în loc să țin” (lot 6 × 4, zone comune; T515-R4)

Pe strat, la lot 6: `h1`+`h2` 18 MiB, P 72, `att` 9, `u` 36, `act` 36, tot stratul fără ieșire 207 MiB (CALCUL). Timpul de refacere pe strat și micro-lot:
GELU 0,19 ms (DEDUS, banda), 2 LN 0,12 ms (MĂSURAT pe lansare), atenția înainte 0,26 ms (MĂSURAT), un strat întreg înainte 1,29 ms (MĂSURAT pe etapă).
Mutarea în RAM: 61,5 ms la 373 MiB = 0,165 ms pe MiB pe pas (MĂSURAT, M-1).

| Ce refacem | 12 straturi (pas ~275 ms) | 16 straturi (~356 ms) | 26 de straturi (~558 ms) | față de RAM, aceeași memorie | Biții |
|---|---|---|---|---|---|
| `act` din `u` (un GELU) | −432 MiB, +9,1 ms (+3,3 %) | −576, +12,1 (+3,4 %) | −936, +19,6 (+3,5 %) | ×8 mai ieftin | probabil aceiași (alt program decât coada `geluf` — de verificat în SIMULARE) |
| `h1`, `h2` (2 LN) | −216, +5,9 (+2,1 %) | −288, +7,8 | −468, +12,7 | ×6 | sigur aceiași (același program, aceleași intrări) |
| P (M-2, „P comun”) | −792 brut (M-2 a socotit +618 net), +13,8 (+5,0 %) | −1 080, +18,8 | −1 800, +31,4 | ×9 | la bit (T504, SIMULARE) |
| `att` (atenția înainte) | −108, +12,5 (+4,6 %) | −144, +16,7 | −234, +27,2 | ×1,4 — nu merită | sigur aceiași |
| tot stratul (o trecere înainte în plus) | −2 278, +56,7 (+20,6 %) | −3 106, +77,3 (+21,7 %) | −5 176, +128,8 (+23,1 %) | ×7 | probabil aceiași; nelegat în lanțul pe 8 biți |

Ordinea propusă (dacă trebuie memorie): R-3 (0 ms) → `act` din `u` → `h1`, `h2` → P (M-2) → tot stratul doar la nevoie. La 26 × 768 cu starea pe
placă lipseau 282 MiB: R-3 + `act` refăcut (~1,3 GiB) le acoperă de 4 ori, pentru ~+3,5 % la pas (DEDUS). Toate sunt „aceleași numere”, deci nu
intră la regula A / B a lui Kronos, dar fiecare cere SIMULARE la bit înaintea plăcii.

## 7. Rezultatul T515 (după rulare; predicțiile de la §1 neschimbate)

`cargo test --release -p nvidia-ga104 --test calc_c210_bugetul_pasului` (CALCUL, 24 dec, sesiunea 501): **2 / 2 PASS**.

| # | Rezultat | Predicția |
|---|---|---|
| B1 | **DA** — arena 4 689,9 MiB, 487 de comenzi | împlinită |
| B2 | **NU** — adresa lui `dlogits` apare în argumentele erorii (comanda 115); codul `xent_o16` nu scrie acolo, deci zona e totuși moartă (§5), dar regula scrisă („nicio comandă nu-l atinge”) nu e îndeplinită | ratată |
| B3 | **DA** — ultima atingere 115 = eroarea (atinge și dY f16), drumul înapoi începe la 117 | împlinită |
| B4 | **DA** — vârful 4 711,5 MiB din 5 061,6: până la 350 MiB (cu `dlogits` socotit viu) | împlinită |
| B5 | **NU** — logit-urile citesc copia f16 a lui `emb_token`, nu `w` direct; răspunsul la întrebare rămâne „aceeași matrice” (singurul tensor 16 384 × 768, copia e făcută din el) | ratată la literă |
| B6 | **NU** — o zonă mică neatinsă: `part` al scratch-ului q8 (576 KiB) | ratată |

## 8. R-5 și vocabularul

- **R-5, pe placă (sigur):** `kronos --gpu` ține cache-urile K / V ale fiecărui strat (`kronos_gen::VramBudget::caches` = 2 · straturi · 512 · 768 · 4 B
  = 36 MiB la 12 straturi; MĂSURAT r. 131 al raportului 2102: „cache-uri 36.0 MiB”). Fiecare simbol nou are aceleași 89 de lansări (r. 128), nu reface
  contextul. MĂSURAT (r. 135–159): 1 066 µs pe simbol pe placă (940 simb/s doar lansările), 517 simb/s cu driverul; atenția 250 µs, fc 224, qkv 175,
  proj 142, logit 87, out 73, LN 95. **Concluzie:** ×3 la un răspuns de 200 de simboluri nu poate veni din „ținut în loc de refăcut” (e deja ținut);
  cea mai mare parte rămasă e driverul (~0,87 ms pe simbol). Motorul lui Kronos din Windows îl spune Kronos.
- **(6) vocabularul (sigur):** 148 de tensori, unul singur 16 384 × 768 (`emb_token.weight`); 98 032 128 = 16 384·768 + 512·768 + 12 · 7 087 872 + 2·768
  (socoteala centrului e bună). Capul citește copia f16 a aceleiași matrice (`f16_copy`, comanda 0), iar 4 comenzi adună în `g` la `emb_token`
  (intrarea și ieșirea).
