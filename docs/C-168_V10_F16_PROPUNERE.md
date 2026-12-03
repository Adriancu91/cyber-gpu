# C-168 p.3 — v10: operanzii înmulțirii ținuți în f16 în memoria plăcii (propunerea, scrisă ÎNAINTE de cod)

Sesiunea Cyber-GPU 308, 29 nov 2026, ~21:15–22:30, în cloud, **fără placă**. Doar document: nimic nou n-a rulat, niciun program
nou, nicio schimbare în crate-uri. Pornește din diagnosticul P3l (os-523, `docs/C-157_OS523.md` §1 și §4) și din profilul pasului
os-526 (`Cyber-hub/rezultate/os-automat/2026-11-29/ciclu-auto-20261129-1750.txt`). Cifrele copiate de acolo sunt MĂSURATE;
socotelile sunt CALCUL; tot ce ține de viitor e DEDUS, cu încrederea scrisă lângă.

## 1. De ce (pe scurt, ce a arătat placa)

Pe forma qkv-513 la treapta de 100 KiB, programul `v9n_nt` face **0,902 ms**. Proba P3l l-a desfăcut în bucăți (MĂSURAT os-523):

| Bucata | ms | Din ce e peste d3 |
|---|---|---|
| d3 = doar `ldsm` + `hmma` + barieră (circuitele tensoriale, 40,3 TFLOP/s) | 0,539 | — |
| citirile operanzilor (12 `ld.global.b128` pe fir și felie; d2 → d3) | **0,283** | **78 %** |
| conversia f32 → f16 + scrierea în memoria comună (24 `f2fp` + 24 scrieri; d1 → d2) | 0,038 | 10 % |
| drumul L2 față de L1 (martor → d1) | 0,042 | 12 % |
| **martorul `v9n_nt`** | **0,902** | |

Operanzii stau azi în memoria plăcii ca **f32 (4 octeți pe număr)**, iar programul îi transformă în f16 abia după citire. Placa
înmulțește oricum pe f16. Deci jumătate din octeții citiți sunt aruncați la conversie. **v10 = aceleași programe v9, dar operanzii
vin deja ca f16 (2 octeți)**: jumătate din octeți, jumătate din instrucțiunile de citire, fără conversie în buclă.

Profilul pasului (lot 6, os-526, MĂSURAT): înmulțirile pe v9 = **46,3 ms din 109,9** (`v9_tn` 26 356 µs / 37 lansări, `v9n_nn`
12 364 / 36, `v9_nt` 7 566 / 13). Recordul P3n are aceleași trei familii: dW 25 376, `_nt` 7 815, `_nn` ≈ 12 364 → **45,6 ms**.
Celelalte înmulțiri (`v8n_res` 9 164, `v8n_geluf` 8 726, `v8n_gelu` 8 609, `v7` 6 918 = 33,4 ms) nu sunt pe v9 și nu intră în v10
(au cozile lipite: bias + rezidual / GELU; ar veni abia după, ca „v10 cu coadă”).

## 2. Proprietatea care face v10 sigur: ACEIAȘI BIȚI ca azi

Azi, în buclă: `f16vec4(vec4)` = conversia f32 → f16 cu rotunjire la cel mai apropiat (aceeași instrucțiune în toate programele
`mm_tc*`; oracolul `mm_tc` face la fel). Dacă **programul care produce operandul** scrie copia f16 cu **aceeași conversie**, valorile
f16 care intră în `hmma` sunt **exact aceleași**, în aceeași ordine → produsul are aceiași biți ca `mm_tc` pe operanzii f32. Deci:

- pasul mixt rămâne **bit cu bit** cel de azi (lot 2 = același oracol, fără nicio marjă nouă);
- învățarea nu se schimbă deloc (spre deosebire de C-169, unde 8 biți schimbă numerele și cer poarta P-II la Kronos);
- verificarea pe placă rămâne cea de azi: `mm_tc` pe f32 = `mm_tc_v10*` pe copiile f16, aceiași biți.

Cazurile-limită (CALCUL): numerele peste 65 504 devin ∞ la ambele drumuri; subnormalele f16 la fel (aceeași instrucțiune). Ce
trebuie verificat în cod (R1): că fiecare producător folosește chiar conversia din `mm_tc` (RN), nu alta (de pildă una cu tăiere).

## 3. Ce se schimbă în program (aceeași sursă `tools/nak/mm_tc_v9.comp`, un `-DOPF16` nou)

Pe felie de 32 și fir (CALCUL din sursă, ca în `docs/C-168_P3_V9_LISTARE.md`):

| | v9n azi (f32) | v10n (f16) | v9 azi (f32) | v10 (f16) |
|---|---|---|---|---|
| `ld.global.b128` | 12 (A 8 + B 4) | **6** (A 4 + B 2) | 8 | **4** |
| octeți citiți pe bloc și felie | 24 KiB | **12 KiB** | 32 KiB | **16 KiB** |
| conversii `f2fp` | 24 | **0** | 16 | **0** |
| scrieri în memoria comună (operand direct) | 4 × 32 biți pe unitate | **1 × 128 biți** | la fel | la fel |
| registre pentru valorile în drum | 48 | **24** | 32 | **16** |
| memoria comună | 30 720 B | 30 720 B (neschimbată: era deja f16) | 40 960 B | 40 960 B |

Ocuparea nu se schimbă (CALCUL): la 100 KiB, v9n e limitat la 3 blocuri / SM și de memoria comună (3 × 30 720 ≤ 102 400), iar v9 la
2; registrele mai puține nu adaugă un bloc. Câștigul vine doar din citiri.

**Operandul transpus** (B la `_nn`, A și B la `_tn` — adică dX și dW, 73 din cele 86 de lansări v9) e partea grea:
- azi: un `vec4` f32 citit de-a lungul lui x = 4 valori de pe același rând p; 4 rânduri p…p+3 → 8 scrieri de câte 2 valori f16;
- cu f16: un `b128` = **8 valori** de-a lungul lui x. Două drumuri:
  - **(T1) memoria comună în ordinea citită + `ldsm` cu transpunere** (`ldmatrix … .trans` din PTX ISA public; în GLSL =
    `coopMatLoad` cu așezarea opusă pe date de 16 biți). Cea mai curată, dar **nu știm dacă NAK 26.3.1 scoate `LDSM … .MT88`**
    din `coopMatLoad` pe așezarea opusă. Se vede pe listare (R2), fără placă.
  - **(T2) transpunerea în registre la scriere**: două rânduri p, p+1 (2 × `b128`) → 8 perechi lipite (`prmt`) → 8 scrieri de 32
    de biți. Aceleași scrieri ca azi, dar jumătate din citiri și 0 conversii, plus ~8 `prmt` (instrucțiuni întregi, ieftine).
  - Dacă nici T1, nici T2 nu ies curat pe listare (de pildă NAK mută iar acumulatoarele, ca la v9 cu 2 rânduri), dX / dW rămân pe
    v9 și v10 se oprește la `_nt` (doar 13 lansări).

## 4. Partea scumpă: cine scrie copiile f16

Fiecare operand trebuie să existe ca f16 în memoria plăcii **înainte** de înmulțire. Un program separat de conversie (citește 4,
scrie 2, apoi înmulțirea citește 2 = 8 octeți) ar fi mai rău decât azi (4). Deci copia o scrie **chiar programul care produce
valoarea**, în aceeași trecere (+2 octeți scriși, o singură dată). Inventarul pe pas (#513, lot 6 = 3 072 de rânduri, DEDUS din
forme; de verificat în cod la F0):

| Operand | Folosit ca | Cine îl scrie azi | Copie f16 scrisă de | Octeți f16 pe pas (DEDUS) |
|---|---|---|---|---|
| greutățile W (qkv, proj, fc, out, capul) | B la înainte (`_nt`) și la dX (`_nn`, transpus) | `opt_step` | `opt_step` (umbra f16 a fiecărei greutăți) | ~196 MB (98 M numere) |
| ieșirea LayerNorm 1 / 2 | A la qkv / fc înainte, Aᵀ la dW | `ln_fwd` | `ln_fwd` | 2 × 12 × 4,7 MB = 113 MB |
| ieșirea atenției | A la proj înainte (`v8n_res`, rămâne f32), Aᵀ la dW proj | `attn_fwd_tc` | `attn_fwd_tc` | 57 MB |
| GELU(H) | A la out înainte (`v8n_res`, f32), Aᵀ la dW out | `v8n_geluf` (coada) | coada `geluf` | 12 × 18,9 = 226 MB |
| gradienții dY (qkv, proj, fc, out, capul) | A la dX (`_nn`), B la dW (`_tn`, transpus) | `attn_back*`, `ln_back_res`, coada `gelu`, `xent` | aceiași | ~0,5 GB (cu capul: dlogits 3 072 × 16 384 = 100 MB) |

Total ≈ **1,1 GB scriși în plus pe pas** (DEDUS). La 450–560 GB/s (ce am măsurat la copieri mari, os-526: 562 GB/s trafic) =
**+2,0…+2,5 ms** dacă scrierile se adună integral la programele producătoare (cele mai multe sunt legate de memorie). Două tăieturi
posibile (de verificat la F0, CALCUL pe cod): (a) ieșirile LayerNorm par folosite **doar** de înmulțiri (`ln_back` recalculează x̂
din intrare, μ și rstd) → `ln_fwd` ar scrie **doar** f16 (−113 MB f32 în loc de +113 MB f16); (b) la fel, gradientul qkv din
`attn_back` dacă singurii cititori sunt dX și dW. Memoria în plus: ~1,1 GB în VRAM (de verificat față de limita de 7 GB).

**Legătura cu C-169:** pista pe 8 biți (`mm_s8`, I3: „operanzii citiți direct ca octeți”) cere **exact aceeași lucrare** la
producători (o copie îngustă + o scară pe rând). Producătorii f16 de la F3 se scriu cu formatul ca parametru, ca să servească ambele.
Diferența: v10 păstrează biții (fără risc pentru învățare), 8 biți nu (poarta P-II).

## 5. Fazele (fiecare cu poartă; nimic pe placă înainte de listare)

| Faza | Ce | Unde | Nou pentru placă |
|---|---|---|---|
| **F0** | inventarul exact din cod (cele 99 de lansări `mm_tc`: cine scrie A și B, cine mai citește f32-ul) + VRAM-ul în plus | CALCUL | nimic |
| **F1** | `-DOPF16` în `mm_tc_v9.comp` doar pentru `_nt` (ambii operanzi direcți) → `mm_tc_v10_nt`, `mm_tc_v10n_nt`; listarea NAK (R2, R3); modulul `nvidia_ga104::mm_tc_v10` (doar adăugare); SIMULARE: aceiași biți ca `mm_tc` | cloud (NAK + `gpu-sim`) | nimic încă |
| **F2** | rândul scurt pe placă `--mm-tc-f16`: qkv-513 @100k, v10 / v10n `_nt` + martorii v9 / v9n `_nt` în aceeași pornire; copiile f16 făcute de un program de conversie (în afara cronometrului) | placa, prin Release-ul OS | 2 programe v10 + 1 de conversie |
| **F3** | producătorii scriu copia (întâi `opt_step` + `ln_fwd` + capul = tot ce cere `_nt`) + pasul cu cele 13 `_nt` pe v10 | SIMULARE, apoi placa | producătorii cu copie |
| **F4** | operandul transpus (T1 sau T2) → `_nn` și `_tn`; listare, SIMULARE, rând scurt dX / dW, apoi pasul | ca F1–F3 | 4 programe v10 |

**Poarta G-v10 (după F2):** cel mai bun v10 `_nt` trebuie să fie cu **cel puțin 5 % mai rapid** decât cel mai bun v9 `_nt` pe
aceeași formă, în aceeași pornire (azi `v9_nt` 0,834 ms → ≤ 0,792 ms). Sub 5 %: v10 se oprește, scriem de ce, nu trecem la F3.
**Poarta G-v10b (după rândul scurt F4):** același prag pe dX și dW; dacă trece doar unul, doar acela intră în pas.

## 6. Predicțiile (scrise înainte de orice cod)

| # | Unde | Ce | Sigur |
|---|---|---|---|
| R1 | CALCUL (F0) | toți producătorii de la §4 pot scrie copia cu conversia din `mm_tc` (RN); niciun operand v9 nu vine din altă parte (de pildă direct din lot) | 80 % |
| R2 | listare NAK (F1) | `_nt` f16: **6 / 4 `ld.global.b128`** pe felie (v10n / v10), **0 `f2fp`** în buclă, scrierile operandului direct ca 128 de biți; nicio mutare în plus a acumulatoarelor (aceleași 18 `mov` ca v9n_nt) | 70 % |
| R3 | listare NAK (F1) | registrele: v10n_nt ≤ 160, v10_nt ≤ 128 (aceleași blocuri pe SM la 64 și 100 KiB ca v9) | 85 % |
| R4 | SIMULARE (F1) | `mm_tc_v10*` pe copiile f16 = `mm_tc` pe f32, **aceiași biți**, la 64 și 100 KiB, cu și fără BIAS | 95 % |
| R5 | placa (F2, DEDUS) | v10n_nt qkv-513 @100k: **0,70–0,82 ms** (v9n_nt 0,897; centrul 0,71 = citirile la jumătate) | 35 % |
| R6 | placa (F2, DEDUS) | v10_nt @100k: **0,66–0,76 ms** (v9_nt 0,834); deci G-v10 **trece** | 35 % |
| R7 | listare (F4) | operandul transpus: T1 (`ldsm` cu transpunere) **nu** iese din NAK 26.3.1 pe `coopMatLoad`; T2 (`prmt`) iese curat | 40 % |
| R8 | placa, pasul, lot 6 (DEDUS) | doar F3 (13 `_nt`): **−0,4…−1,4 ms** (brut −0,7…−1,6, copiile +0,2…+0,3) | 30 % |
| R9 | placa, pasul, lot 6 (DEDUS) | toate fazele (86 de lansări v9): brut −4,1…−9,5 ms, copiile +1,5…+2,5 ms → **net −2…−8 ms** (109,0 → ~101–107 ms, ~28 700–30 400 simb/s) | 25 % |

Socoteala lui R5 (CALCUL pe bucățile P3l): 0,539 (d3) + 0,283 / 2 (citirile, dacă urmează octeții) + ~0,010 (scrierile rămase, fără
conversie) + 0,042 / 2 (drumul L2) = **0,712**. Marginea de sus: citirile urmează numărul de instrucțiuni mai puțin decât octeții
(×0,8 în loc de ×0,5) și drumul L2 nu scade → 0,539 + 0,226 + 0,015 + 0,042 = **0,822**.

Cum se citește (regula scrisă acum): R5 / R6 în bandă → F3. Sub −5 % (G-v10 pică) → frâna nu era octeții, ci numărul de citiri în
zbor pe SM; atunci nu v10, ci mai multe trepte de citire înainte (3 trepte în memoria comună), cu altă propunere. Peste banda de jos
(mai rapid de 0,70) → bucata „drum L2” era subestimată; nu schimbă planul.

## 7. Riscuri

1. **Scrierile în plus** pot costa mai mult decât câștigă înmulțirile pe fazele dX / dW (R9 are copiile cât jumătate din câștig).
   De aceea F3 (doar `_nt`, copiile cele mai ieftine: greutăți + LayerNorm) vine înainte de F4.
2. **NAK** poate reîmpărți registrele altfel cu `-DOPF16` (ca la v9 cu 2 rânduri pe transpus). Listarea vine înaintea plăcii.
3. **Memoria plăcii:** ~1,1 GB în plus la lot 6 (DEDUS); de măsurat la F0 față de 7 GB.
4. **Interfața:** doar adăugări (`mm_tc_v10`, producătorii cu copie ca programe noi, pachete noi). Programele și pachetele de azi
   rămân neschimbate; OS-ul alege cu un steag nou, ca la v9.
5. **C-169 poate face v10 inutil pe unele forme:** dacă `mm_s8` trece P-I și P-II, înmulțirile acelea trec pe 8 biți. Producătorii
   de la F3 se scriu ca să servească ambele formate (§4), deci lucrul nu se pierde.

## 8. Surse
Doar ale noastre: diagnosticul P3l (os-523), profilul os-526, sursa `tools/nak/mm_tc_v9.comp`. Pentru T1: PTX ISA (documentația
publică NVIDIA, instrucțiunea `ldmatrix` cu `.trans`) — citită ca specificație, nimic copiat. Niciun cod străin.

## 9. Rezultat F0 + F1 (sesiunea 313, 30 nov 2026, ~08:12–09:30, în cloud, fără placă)

Planul și predicțiile R1–R9 de mai sus au fost scrise înainte (sesiunea 308). Ce a ieșit:

### F0 — inventarul din cod (T324, `crates/nvidia-ga104/tests/calc_c168_v10_f0.rs`, CALCUL)

Lista reală a pasului #513 (P5d, atenția pe circuite, pasul 1), lot 2 și lot 6, citită lansare cu lansare: pentru fiecare
înmulțire simplă (`MixedLaunch::Tc`) se caută cine mai numește o adresă din A sau din B.

| Ce | Rezultat |
|---|---|
| Înmulțiri simple pe pas (lot 6) | **99**: 13 `_nt` (12 × `inainte:qkv` + `inainte:logit`), 37 `_nn` (qkv / out / fc-dX × 12 + `cap-dX`), 49 `_tn` (cele 4 dW × 12 + `cap-dW`); restul (fc, out, proj înainte, proj-dX) au cozi lipite și nu intră în v10 |
| A la cele 13 `_nt` | `h1` al stratului / `hf` (capul): **scris doar de `ln_fwd`, citit doar de înmulțirea lui și de dW-ul aceluiași Linear** (`qkv-dW` / `cap-dW`); `ln_back` recalculează din x, μ, rstd și nu-l citește |
| B la cele 13 `_nt` | greutăți din bufferul plat: `W_qkv` al stratului și tabelul simbolurilor (capul legat); bufferul e scris de **`opt_step` — o singură lansare pe tot bufferul**, citit și de `emb_fwd`, `ln_fwd`, `ln_back*` (γ, β) |
| `h1`, `h2`, `hf` (toate) | citite doar de înmulțiri → tăietura (a) din §4 e posibilă, dar **abia după F4** (azi dW-urile le citesc ca f32) |
| Operanzi din altă parte (de pildă direct din lot) | niciunul: toți sunt buffere ale planului sau greutăți |
| Memoria copiilor `_nt` (F3) | lot 6: A 58,5 MiB + B 64,5 MiB = **123 MiB**; lot 2: 84 MiB |
| Pentru F4 | umbra f16 a tuturor greutăților = 187 MiB (98 032 128 de numere); dY-urile produselor `_nn` ca f16 = 528 MiB la lot 6 |

**R1: CONFIRMAT pentru `_nt`** (CALCUL): producătorii sunt doar `ln_fwd` (A) și `opt_step` (B). Ce rămâne de verificat la F3: că ambii
pot scrie copia cu aceeași conversie RN (codul lor), și că `opt_step`, fiind o singură lansare pe tot bufferul, primește o listă de
bucăți (qkv × 12 + tabelul simbolurilor) sau scrie umbra întreagă (+187 MiB scriși pe pas, ~0,4 ms la ~500 GB/s, DEDUS). Notă: la
primul pas copiile greutăților trebuie să existe înainte de primul „înainte” (o lansare de conversie la pornire).

### F1 — programele (T325, `crates/nvidia-ga104/tests/sim_c168_v10_f1.rs`; modulul `nvidia_ga104::mm_tc_v10`)

`tools/nak/mm_tc_v9.comp` cu `-DOPB_T -DOPF16` (Mesa NAK 26.3.1, unealta refăcută în cloud; v9_nt / v9n_nt refăcute întâi: aceleași
SHA-256 ca în modul). Fără `-DOPF16` sursa dă **exact același SPIR-V** pentru toate cele 9 variante de azi (cele 6 v9 + 3 de
diagnostic), verificat octet cu octet.

Prima variantă scria cele 8 jumătăți ale unei citiri ca 4 scrieri de 32 de biți (NAK nu le-a unit). A doua (ținută): aceeași memorie
comună văzută și ca `uvec4` (`GL_EXT_shared_memory_block`, blocuri care se suprapun) → **o scriere de 128 de biți pe citire**.
Comparația pe listare (bucla K, aceeași regulă de numărare ca T313):

| | v9_nt | v10_nt (4 × 32) | **v10_nt** | v9n_nt | v10n_nt (4 × 32) | **v10n_nt** |
|---|---|---|---|---|---|---|
| `ld.global…b128` | 8 | 4 | **4** | 12 | 6 | **6** |
| `f2fp` (conversii) | 16 | 0 | **0** | 24 | 0 | **0** |
| scrieri în memoria comună | 16 × 32 | 16 × 32 | **4 × 128** | 24 × 32 | 24 × 32 | **6 × 128** |
| întregi + `mov` | 64 | 50 | 55 | 90 | 68 | 75 |
| rânduri în buclă | — | 161 | **155** | — | 153 | **144** |
| `mov` | 10 | — | 11 | 18 | — | 19 |
| registre | 128 | 112 | **112** | 160 | 136 | **136** |
| `hmma` / barieră / `ldsm` | 32 / 1 / 40 | la fel | la fel | 32 / 1 / 16 | la fel | la fel |

SHA-256: `mm_tc_v10_nt` `e1696f06…f1ae46b2`, `mm_tc_v10n_nt` `7d4d9318…3c577c9bb5`; memoria comună 40 960 / 30 720 B (a lui v9);
0 scurgeri în memorie.

| # | Rezultat | Stare |
|---|---|---|
| R1 | vezi F0 | **CONFIRMAT** pentru `_nt` (CALCUL); conversia RN a producătorilor se verifică la F3 |
| R2 | 4 / 6 citiri de 128 de biți, 0 conversii, scrierile ca 128 de biți; `mov` 11 / 19 față de 10 / 18 (+1, nu „aceleași”) | **CONFIRMAT**, cu +1 `mov` și +4 / +6 deplasări de adresă (`shf.r`) |
| R3 | registre 112 (≤ 128) / 136 (≤ 160); aceleași blocuri pe SM ca v9 la 64 și la 100 KiB (test) | **CONFIRMAT** |
| R4 | prin pushbuffer + QMD, pe modelul plăcii: v10 / v10n pe copiile f16 = `mm_tc` = v9 `_nt` pe f32, **bit cu bit**, 12 seturi (cu și fără BIAS, valori la margini: egalități, subnormale, 1e-8 → 0), la 64 și la 100 KiB; refuzate: A nealiniat, alt bloc, grilă scurtă, alte forme, k % 32, n % lățime, ∞ în copie | **CONFIRMAT** (SIMULARE) |
| R5–R9 | — | NOT TESTED (placa) |

**Ce e nou pentru placă:** nimic trimis. Pentru F2 (rândul scurt `--mm-tc-f16`, doar cu fereastra centrului): cele 2 programe v10
+ copiile f16 făcute pe procesor (sau de un program de conversie, în afara cronometrului) + martorii v9 / v9n `_nt` în aceeași pornire;
fără registre noi, fără firmware. Poarta G-v10 rămâne cea din §5.

## 10. Comparația os-535 — F2 pe placă (sesiunea 317, 30 nov 2026, ~16:15, în cloud; cifrele sunt MĂSURATE de centru)

Sursa: `Cyber-hub/rezultate/2026-11-30-workstation-os535-v10/REZULTAT.md` și `rezultate/os-automat/2026-11-30/gpu-jurnal-290.txt`
(rândul `test-placa --tablou-viteza --mm-tc --mm-tc-f16`, nucleul os-535, 17 / 17 pași, 0 „NU TRECE”; fără `--viteza-1800`, proba
scurtă a încăput în fereastra de 600 s). Valorile din jurnal (hex → zecimal, citite de noi):

| qkv-513 @100k (aceeași pornire) | median ns (jurnal) | ms | TFLOP/s | prezis (§6) | verdict |
|---|---|---|---|---|---|
| `mm_tc_v9n_nt` (martor) | `0x000da2e0` = 893 664 | 0,894 | 24,3 | — | (v9n azi: 0,897–0,902) |
| `mm_tc_v9_nt` (martor) | `0x000cb0e0` = 831 712 | 0,832 | 26,1 | — | (v9 azi: 0,834) |
| **`mm_tc_v10n_nt`** | `0x000a7060` = 684 128 | **0,684** | 31,8 | R5: 0,70–0,82 | **sub bandă cu 2,3 %** (mai rapid) |
| `mm_tc_v10_nt` | `0x000abb60` = 703 328 | 0,703 | 30,9 | R6: 0,66–0,76 | **CONFIRMAT** |

- Corectitudinea: 40 / 40 seturi mici aceiași biți (`0x28`); pe qkv-513 ambele v10 = aceiași biți ca v9 (R4 pe placă: **CONFIRMAT**).
- **Poarta G-v10 (≤ 950 ‰): TRECUTĂ** — cel mai bun v10 / cel mai bun v9 = `0x336` = **822 ‰** (0,684 / 0,832).
- R5, citit după regula scrisă în §6: „peste banda de jos (mai rapid de 0,70) → bucata «drum L2» era subestimată; nu schimbă
  planul”. O scriem ca **ratată pe partea bună**, nu ca reușită: modelul (0,712 centrul) a greșit cu 4 %.
- **Lucru nou, neprezis:** la v9 programul lat era mai rapid (0,832 față de 0,894), la v10 **cel îngust câștigă** (0,684 față de
  0,703). Explicația (DEDUS, 55 %): la v9n citirile (12 pe felie) erau frâna și blocul lat le împărțea pe mai multe ieșiri; cu
  jumătate din citiri, v10n are 3 blocuri pe SM față de 2 la v10 (aceeași ocupare ca v9, R3) și ascunde mai bine așteptările.
  Consecință pentru pas: **în F3 qkv merge pe `v10n_nt`**, nu pe programul lat ales de regula „după umplere” a lui v9; capul
  (forma 3 072 × 16 384 × 768) se alege la fel ca azi, dar pe v10 (îngust dacă umple valul).
- Ce nu s-a măsurat: dX / dW pe v10 (F4, programele nu există încă) și v10 în pas (F3). Asta urmează, în ordinea din §5.

## 11. F3 — producătorii scriu copia f16: planul + predicțiile (scrise ÎNAINTE de cod, sesiunea 317)

Inventarul F0 (§9) spune exact ce trebuie: A la cele 13 `_nt` = ieșirea `ln_fwd` (`h1` × 12 + `hf`), B = `W_qkv` × 12 + tabelul
simbolurilor, toate scrise de `opt_step` (o lansare pe tot bufferul plat). Formele (#513, lot 6): rânduri 3 072, C = 768.

**F3a (sesiunea asta, doar programe + SIMULARE, nimic legat în pas):**
1. **`ln_fwd_h16`** — `tools/nak/ln_fwd.comp` cu `-DH16` (unealta a doua): LayerNorm de azi (y, μ, rstd scrise ca azi) + copia
   f16 a lui y scrisă în aceeași trecere, cu conversia din `mm_tc` (la cel mai apropiat, egalitate la par). Fără `-DH16` sursa dă
   exact SPIR-V-ul de azi. Copia: `yh[r·c + k]`, 2 octeți pe număr, adresa multiplu de 16 (cum cere `mm_tc_v10::fits`).
2. **`f16_copy`** — program nou, mic: `dst[i] = f16(src[i])` pe n numere (n % 8 = 0), 8 numere pe fir (2 citiri de 128 de biți,
   o scriere de 128 de biți). Folosit (a) **o dată la pornire** (copiile greutăților înainte de primul „înainte”, F0) și (b) **după
   `opt_step`, în fiecare pas**, pe cele 13 bucăți B (12 × `W_qkv` + tabelul). Varianta (b) e cea simplă; mai ieftină ar fi
   `opt_step` care scrie el umbra (fără recitirea a 135 MB), dar acolo compilatorul e altul (`opt_step` de azi e din unealta întâi,
   Mesa 25.0.7) și împărțirile / √ trebuie verificate pe listare — rămâne F3c, după ce F3b arată cât costă (b) pe placă.

**F3b (sesiunea următoare):** lista pasului cu copiile: `ln_fwd` → `ln_fwd_h16` la cele 13 LayerNorm care hrănesc `_nt` (12 × `ln1`
+ `lnf`; `ln2` hrănește `fc`, care nu e v10), 13 × `f16_copy` după `opt_step`, conversia de la pornire, cele 13 `_nt` pe
`mm_tc_v10*` (qkv pe `v10n`, vezi §10); un împachetator nou (doar adăugare) + SIMULARE: pasul = pasul P3p bit cu bit (pierderi,
gradienți, greutăți), lot 2 și lot 6. Apoi nota pentru OS și rândul pasului cu martorul P3p în aceeași pornire.

| # | Unde | Ce | Sigur |
|---|---|---|---|
| H1 | listare NAK (F3a) | `ln_fwd_h16`: partea LayerNorm = operațiile lui `ln_fwd` de azi (y = `FADD` + `FMUL` + `FFMA`, un `RSQ` pe rând); o conversie f32 → f16 pe element (`F2F.F16.F32` sau `F2FP`, la cel mai apropiat), scrieri de 16 biți; ≤ 32 registre, 0 `ldl` / `stl` | 75 % |
| H2 | listare NAK (F3a) | `f16_copy`: 2 `LDG.128`, 4 conversii pe perechi (`F2FP.PACK_AB`), 1 `STG.128` pe fir; ≤ 24 registre, fără memorie comună | 65 % |
| H3 | SIMULARE (F3a) | `ln_fwd_h16` = lanțul `ln_fwd` + `to_f16(y)`, **bit cu bit** (y, μ, rstd, yh), 3 forme (c = 256 / 768 / 1024, rânduri pe scări foarte diferite, un rând constant, o valoare mare); refuzurile nu scriu nimic | 95 % |
| H4 | SIMULARE (F3a) | `f16_copy` = `to_f16` bit cu bit, inclusiv marginile (egalități la par, subnormale f16, ≥ 65 520 → ∞, −0); refuzurile (n % 8, adrese nealiniate la 16, suprapuneri) nu scriu nimic | 95 % |
| H5 | placa (DEDUS) | `f16_copy` pe bucățile pasului (21,2 M + 12,6 M numere, 203 MB trafic): **0,36–0,48 ms** pe pas (420–560 GB/s, ca `opt_step` 573) | 45 % |
| H6 | placa, pasul lot 6 (DEDUS) | F3 întreg: înmulțirile `_nt` 7 815 → ~6 300–6 800 µs (brut **−1,0…−1,5 ms**; capul la 822 ‰ ca qkv), copiile **+0,45…+0,65 ms** (ln 61 MB scriși + `f16_copy` + 13 lansări) → **net −0,4…−1,0 ms** față de P3p în aceeași pornire (strânge R8) | 35 % |
| H7 | memoria plăcii (CALCUL, F3b) | în plus la lot 6: copiile A 58,5 MiB + B 64,5 MiB = **123 MiB** (F0); nimic altceva | 90 % |

Regula de citire (scrisă acum): H6 net mai slab de −0,3 ms → F3 nu intră în pas singur; se trece direct la F3c (umbra din
`opt_step`) + F4, unde câștigul e de ~6 ori mai mare. H5 peste 0,6 ms → `f16_copy` e frâna, tot F3c.

## 12. Rezultat F3a (sesiunea 317, 30 nov 2026, ~16:15–17:10, în cloud, fără placă)

Planul și predicțiile H1–H7 (§11) au fost urcate înainte de cod (`fe7c111`). Unealta NAK a doua (Mesa 26.3.1) refăcută în cloud;
`mm_tc_v10n_nt` recompilat = aceeași SHA-256 (`7d4d9318…`), deci unealta e aceeași.

| Ce | Rezultat | Stare |
|---|---|---|
| `tools/nak/ln_fwd.comp` `-DH16` → `ln_fwd_h16` | y, μ, rstd ca azi + `yh[r·c + k] = f16(y)` în aceeași buclă; fără `-DH16` (și cu `-DQ8`) SPIR-V identic cu cel de azi, verificat octet cu octet | compilat |
| `tools/nak/f16_copy.comp` → `f16_copy` | `dst = f16(src)`, 8 numere pe fir, n % 8, adrese la 16 B | compilat |
| **H1** (listarea `ln_fwd_h16`) | partea LayerNorm = operațiile lui `ln_fwd` de azi (2 `fmul`, 3 `ffma`, un `mufu.rsq`, y = `fadd` + `fmul` + `ffma`); singura diferență: azi −μ se face o dată (`fadd -rZ -μ`, exact) și fiecare buclă adună x + (−μ), NAK 26.3.1 scrie x − μ în fiecare buclă — aceeași operație IEEE, aceiași biți; conversia = **`f2f.f16.f32.re`** (la cel mai apropiat, egalitate la par), o scriere `u16`; **24 registre**, 0 `ldl` / `stl`, 32 B memorie comună | **CONFIRMAT** (CALCUL) |
| **H2** (listarea `f16_copy`) | 2 `ld.global…b128`, **4 `f2fp.pack_ab`** (exact conversia din v9), 1 `st.global…b128`; **24 registre** (la limita prezisă), fără memorie comună | **CONFIRMAT** (CALCUL) |
| **H3** (T329, SIMULARE) | prin pushbuffer + QMD: `ln_fwd_h16` = `ln_fwd` de azi + `to_f16(y)` **bit cu bit** (y, μ, rstd, yh), c = 256 / 768 / 1 024 / 1 536, rânduri pe scări foarte diferite, un rând constant, o valoare mare; copia conține și ±∞ și subnormale f16 (verificat); refuzurile (yh lipsă, impar, peste y, peste x) nu scriu nimic | **CONFIRMAT** |
| **H4** (T330, SIMULARE) | `f16_copy` = `to_f16` **bit cu bit**: egalități la par, 65 504 / 65 519,99 → 65 504, 65 520 → ∞, subnormale, −0, subnormale f32; grila exactă și grila cu ultimul bloc aproape gol; o grilă mai scurtă convertește doar firele lansate (ca pe placă); refuzurile nu scriu nimic | **CONFIRMAT** |
| T330c (lanțul) | `ln_fwd_h16` + `f16_copy` → `mm_tc_v10n_nt` (ales de `mm_tc_v10::pick`) = `mm_tc` pe originalele f32, **bit cu bit**, forma qkv (128 × 2 304 × 768) | **PASS** (SIMULARE) |
| H5, H6 (placa) | — | NOT TESTED |
| H7 (memoria) | 123 MiB la lot 6 (CALCUL F0, neschimbat) | se verifică la F3b |

Limita SIMULĂRII: modelul și oracolul folosesc aceeași conversie (`gpu_compute::mma::f32_to_f16`); legătura cu placa e listarea
(H1, H2: aceeași instrucțiune de conversie ca v9, care pe placă a dat aceiași biți în os-535).

**Ce e nou pentru placă (când va fi, la F3b):** două programe (`ln_fwd_h16` — partea LayerNorm = sursa lui `ln_fwd`, alt compilator;
`f16_copy` — o conversie). Fără registre ale plăcii, fără firmware, nimic nou în QMD. Nimic din ele n-a rulat pe placă.

## 13. F3b — lista pasului cu copiile: cum se leagă + predicțiile (scrise ÎNAINTE de cod, sesiunea 318)

**Cum (doar adăugări, un modul nou `nvidia_ga104::v10_step`; împachetatorii P3p rămân neatinși):**
1. `v10_step::plan(list, greutăți, baza_f16, îngust)` citește lista pasului: fiecare înmulțire simplă `_nt` (`MixedLaunch::Tc`, TB)
   al cărei A e ieșirea `y` a ultimei `ln_fwd` dinaintea ei și al cărei B stă în bufferul greutăților → o lucrare v10. Copiile:
   `yh` (o dată pe bufferul y) și `Bh` (o dată pe bucata de greutăți), așezate la `baza_f16`, aliniate la 256 B. Ce nu se potrivește
   rămâne pe v9 (se numără, nu e eroare).
2. `v10_step::finish(zona P3p gata împachetată, …)` schimbă **pe loc**: la cele 13 `_nt` — A / B în cbuf (adresele copiilor) și
   QMD-ul (programul v10 / v10n, registrele, bloc / grilă / memorie = ale lui v9 / v9n); la cele 13 `ln_fwd` — QMD-ul spre
   `ln_fwd_h16` cu cbuf-ul nou (0x800) pus într-o zonă adăugată la capătul zonei de control; plus 13 `f16_copy` (cbuf + QMD tot în
   zona adăugată) puse **la începutul pasului** (după copiile lotului pe drumul prin RAM). Treptele SM ale QMD-urilor vechi se
   păstrează exact (17 sau 26); cele noi iau treapta primei lansări a listei.
3. **Abatere de la §11 (scrisă acum):** copiile greutăților la începutul pasului, nu după `opt_step`: aceeași ordine față de
   `opt_step`-ul pasului trecut, același cost pe pas, și primul pas își face singur conversia de la pornire (fără program separat).
4. qkv pe `v10n` (§10: îngustul bate pe cel lat la v10), capul pe `v10` (lat); regula e un parametru.

| # | Unde | Ce | Sigur |
|---|---|---|---|
| J1 | CALCUL, #513 lot 6 și lot 2 | `plan` găsește exact 13 `_nt` (12 qkv + capul), 13 `ln_fwd` (12 `ln1` + `lnf`), 13 bucăți de greutăți (12 `W_qkv` + tabelul), 0 rămase pe v9; memoria copiilor lot 6 = **123 MiB** (= H7 / F0), lot 2 = 84 MiB | 90 % |
| J2 | CALCUL, #513 | zona după `finish` = zona P3p, cu excepția exactă a celor 13 cbuf-uri `_nt` (doar A, B), a 13 + 13 QMD-uri rescrise și a zonei adăugate; lista de QMD-uri = cea P3p cu 13 în plus la început; câmpurile de treaptă ale tuturor QMD-urilor vechi neschimbate | 90 % |
| J3 | SIMULARE, modelul mic, 5 pași rapizi | pierderile, gradientul pasului 1 și greutățile finale = P3p **bit cu bit**; modelul plăcii a rulat într-adevăr `ln_fwd_h16`, `f16_copy` și v10 / v10n (numărate) | 90 % |
| J4 | refuzuri | `_nt` cu alegere care nu e v9 → eroare, zona neatinsă; copiile peste greutăți / peste zonă → eroare; o listă fără `_nt` → nimic schimbat | 85 % |
| J5 | CALCUL | lansări pe pas = P3p + 13 | 95 % |

Ce rămâne pentru placă după F3b: H5, H6 (timpul), în rândul pasului cu martorul P3p în aceeași pornire (nota pentru OS).

## 14. Rezultat F3b (sesiunea 318, 30 nov 2026, ~18:12–19:20, în cloud, fără placă)

Planul și J1–J5 (§13) urcate înainte de cod (`300b45e`). Modulul `nvidia_ga104::v10_step` (`plan`, `finish`, `narrow_os535`,
`V10Programs`, `V10Plan`, `V10Kind`; doar adăugare). Testele: T331 în `crates/nvidia-ga104/tests/sim_c168_p3_treapta_pe_lansare.rs`.

| # | Rezultat | Stare |
|---|---|---|
| **J1** | #513 lot 2 și lot 6: 13 `_nt` (12 qkv pe v10n + capul pe v10), 13 `ln_fwd` (12 `inainte:ln1` + `inainte:ln-final`), 13 bucăți de greutăți, 0 rămase pe v9; copiile **84 MiB / 123 MiB** (exact F0 / H7) | **CONFIRMAT** (CALCUL) |
| **J2** | zona după `finish` = zona P3p, cu excepția exactă a cbuf-urilor `_nt` (doar a, b) și a celor 26 de QMD-uri rescrise (lot 2: 228 octeți schimbați, lot 6: 250) + 59 904 B adăugați la capăt; lista de QMD-uri = P3p cu 13 `f16_copy` la început; câmpurile de treaptă ale tuturor QMD-urilor vechi neschimbate; pe drumul prin RAM copiile vin după cele 5 copii ale lotului, la 17 | **CONFIRMAT** (CALCUL) |
| **J3** | modelul mic, 5 pași rapizi, prin pushbuffer + QMD: P3p + v10 = P3p **bit cu bit** (pierderile pe rânduri, gradientul pasului 1, greutățile finale); modelul plăcii a rulat pe pas 1 × `mm_tc_v10_nt`, 2 × `mm_tc_v10n_nt`, 3 × `ln_fwd_h16`, 3 × `f16_copy` (numărate în model; copiile pornesc din zero, deci un producător lipsă sau târziu ar fi schimbat biții) | **CONFIRMAT** (SIMULARE) |
| **J4** | refuzuri cu zona neatinsă: `_nt` pe alt program decât v9, program lipsă, QMD în afara zonei; copii peste greutăți / nealiniate refuzate; listă fără `ln_fwd` → nimic schimbat (cele 3 `_nt` rămân pe v9) | **CONFIRMAT** |
| **J5** | lansări pe pas: #513 412 → **425** (+13), modelul mic 82 → 85 (+3) | **CONFIRMAT** (CALCUL) |
| H5, H6 | timpul pe placă | NOT TESTED |

Limita SIMULĂRII: modelul și oracolul folosesc aceeași conversie f16; legătura cu placa: v10 a dat pe placă aceiași biți ca v9 în
os-535, iar conversia producătorilor e aceeași instrucțiune (listările H1 / H2). **Ce e nou pentru placă:** 4 programe, fără registre,
fără firmware; nota pentru OS: `integration/cyber-universe/C-168_V10_F3b_pas-v10.md` (rândul `--pas-v10` cu martorul P3p).

## 15. F4a — operandul transpus pe f16: planul + predicțiile (scrise ÎNAINTE de cod, sesiunea 320, 30 nov 2026, ~22:20)

Comparația `--pas-v10` (H5, H6) n-a venit încă (rândul e la OS, P6-293 în teste). Fără ea, pasul următor din §5: **F4**. În
sesiunea asta doar **F4a**: programele dX / dW pe f16 + listarea + SIMULARE, nimic legat în pas, nimic nou trimis plăcii.

**Ce se transpune (CALCUL din sursă și F0):** dX = `_nn` (A = dY direct, B = W stocat k × n → transpus), dW = `_tn` (A = dY stocat
k × m → transpus, B = X stocat k × n → transpus). Transpus înseamnă: în memoria plăcii 8 jumătăți vecine stau de-a lungul lui x
(rândul / coloana lui C), nu de-a lungul lui p (K). O citire de 128 de biți = 8 valori pe același p.

**Două drumuri, ambele compilate, ținem pe cel cu listarea mai bună:**
- **T1 (așezarea opusă în memoria comună):** felia transpusă se scrie în memoria comună **neschimbată** (o scriere de 128 de biți
  pe citire, ca la operandul direct), ca 32 de rânduri p × (X + 8) jumătăți (X = 128 sau 64; +8 = 16 octeți de umplutură: rândurile
  la 272 / 144 B → grupurile de 16 B 0, 1, 2, … pe linia de 128 B, fără conflicte). Fragmentele se citesc cu `coopMatLoad` pe
  așezarea opusă (A pe coloane, B pe rânduri). Încap în aceleași trepte de memorie comună ca v9 (A 8 704 ≤ 10 240 B, B 9 216 /
  4 608 ≤ 10 240 / 5 120) → aceeași ocupare. Aceleași NUA / NUB citiri ca la direct.
- **T2 (transpunerea în registre):** memoria comună rămâne ca azi (rânduri x × 40 jumătăți); o unitate = 2 rânduri p, p+1 (2 citiri
  de 128 de biți) → 8 perechi (p, p+1) lipite în registre → 8 scrieri de 32 de biți pe rândurile x0…x0+7.

| # | Unde | Ce | Sigur |
|---|---|---|---|
| K1 (= R7) | listare NAK | T1: NAK 26.3.1 **nu** scoate `ldsm … .trans` (`.mt88`) din `coopMatLoad` pe așezarea opusă la 16 biți — citește fragmentele cu `lds` mici; T2 iese curat | 60 % |
| K2 | listare NAK, varianta ținută | citiri de 128 de biți pe felie = cele de la `_nt` (v10n 6, v10 4), **0 `f2fp`**, nicio mutare în plus a acumulatoarelor (≤ 24 `mov` în buclă, ca v9 `_nn` / `_tn`) | 60 % |
| K3 | listare NAK | registre ≤ cele v9 (v9_nn 136 / v9_tn 128 / v9n_nn 168 / v9n_tn 160) și aceleași blocuri pe SM la 64 și 100 KiB | 75 % |
| K4 | SIMULARE | `mm_tc_v10*_nn` / `_tn` pe copiile f16 = `mm_tc` pe f32 (NN / TA), **bit cu bit**, cu și fără BIAS, formele dX / dW ale #513 micșorate, la 64 și 100 KiB | 95 % |
| K5 | refuzuri | alte opțiuni decât ale programului, m / n / k nealiniate, adrese nealiniate la 16, grilă greșită, ∞ în copie → eroare, C neatins | 90 % |
| K6 | placa, rândul scurt (DEDUS) | v10 / v9 pe aceeași formă: dX (`_nn`) **780–900 ‰**, dW (`_tn`) **780–900 ‰** cu T1, **850–950 ‰** cu T2; poarta G-v10b (≤ 950 ‰) trece pe ambele | 40 % |
| K7 | placa, pasul lot 6 (DEDUS) | după F4b (legarea în pas): dX + dW pe v9 (~38,7 ms din os-526: `_tn` 26,4 + `_nn` 12,4) × 0,80–0,90 = brut **−3,9…−7,7 ms**; copiile noi (dY ×  f16 ≈ 528 MiB + intrările dW `h2`, ieșirea atenției, GELU ≈ 0,4 GB scriși) **+1,5…+2,2 ms** → net **−1,7…−5,5 ms** | 25 % |

Regula de citire (scrisă acum): dacă T1 iese cu `ldsm .trans` și fără `mov`-uri în plus, T1 rămâne (mai puține scrieri decât T2).
Dacă niciuna nu iese curat (K2 pică pe ambele), dX / dW rămân pe v9 și scriem de ce; F4b nu începe. K6 / K7 se citesc doar pe placă.

## 16. Rezultat F4a (sesiunea 320, 30 nov 2026, ~22:20–23:50, în cloud, fără placă)

Planul și K1–K7 (§15) urcate înainte de cod (`315648f`). Unealta NAK a doua (Mesa 26.3.1) refăcută în cloud: `mm_tc_v10n_nt` și
`mm_tc_v9_tn` recompilate = aceleași SHA-256. Sursa `tools/nak/mm_tc_v9.comp` primește `-DOPF16` și pe operanzii transpuși
(T1 implicit, `-DT2` = T2 pe ambii, `-DT2A` = T2 doar pe A); fără ele, toate cele 11 programe de azi (6 v9, 2 v10 `_nt`, 3 de
diagnostic) dau **exact același SPIR-V**, verificat octet cu octet. Zece variante compilate (`build2.sh mm_tc_v10{,n}_{nn,tn}[_t2|_t2a]`).

**Listările (bucla K, regula T313; T333a, CALCUL):**

| | linii | `ld.b128` | `f2fp` | scrieri comune | citiri comune | `mov` | registre |
|---|---|---|---|---|---|---|---|
| v9_nn (martor) | 318 | 8 | 16 | 16 × 32 | 40 `ldsm` | 130 | 136 |
| **v10_nn (T1)** | **272** | 4 | 0 | 4 × 128 | 8 `ldsm` + **32 `ldsm.trans`** | 131 | **120** |
| v10_nn_t2 | 432 | 4 | 0 | 2 × 128 + 8 × 32 | 40 `ldsm` | 250 | 112 |
| v9n_nn (martor) | 320 | 12 | 24 | 24 × 32 | 16 `ldsm` | 130 | 168 |
| v10n_nn (T1) | 454 | 6 | 0 | 6 × 128 | 8 + 8 `ldsm.trans` | 323 | 144 |
| **v10n_nn_t2** | **278** | 6 | 0 | 4 × 128 + 8 × 32 | 16 `ldsm` | 130 | **144** |
| v9_tn (martor) | 196 | 8 | 16 | 16 × 32 | 40 `ldsm` | 10 | 128 |
| **v10_tn (T1)** | **219** | 4 | 0 | 4 × 128 | 32 `ldsm.trans` + **32 `lds.b32` + 32 `movm.trans`** | 21 | **112** |
| v10_tn_t2 / _t2a | 463 / 438 | 4 | 0 | — | — | 258 / 261 | 112 |
| v9n_tn (martor) | 198 | 12 | 24 | 24 × 32 | 16 `ldsm` | 10 | 160 |
| v10n_tn (T1) / _t2a | 517 / 298 | 6 | 0 | — | — | 331 / 131 | 144 |
| **v10n_tn_t2** | **204** | 6 | 0 | 24 × 32 | 16 `ldsm` | 10 | **136** |

Regula de alegere (scrisă în test): pe fiecare formă și lățime, varianta cu cele mai puține instrucțiuni în buclă. Ținute (modulul
`nvidia_ga104::mm_tc_v10`, doar adăugări: `V10_NN`, `V10N_NN`, `V10_TN`, `V10N_TN`, `PROGRAMS_DX_DW`, `PROGRAMS_ALL`, `layout`,
`fits_layout`, `pick_layout`; `pick` și `fits` de la F1 neschimbate): **T1 pe cele late, T2 pe cele înguste.** Pe cele înguste, T1
face NAK să mute acumulatorii în jurul fiecărui `hmma` (323 / 331 `mov`), aceeași boală ca la v9 cu 2 rânduri pe transpus.

| # | Rezultat | Stare |
|---|---|---|
| **K1** (= R7) | jumătate greșită: pe B (așezat pe rânduri, 16 biți) NAK 26.3.1 **scoate `ldsm.16.m8n8.trans`**; pe A (pe coloane) nu — scoate citiri de 32 de biți + `movm.16.m8n8.trans` (cum făcea și la v6). T2 iese curat pe cele înguste, prost pe cele late | **PARȚIAL** (B: ratat, A: confirmat) |
| **K2** | citiri 4 / 6 (jumătate din v9), 0 `f2fp`, 32 `hmma`, o barieră pe toate patru; `mov` = ale lui v9 (+1 / +11 la v10_tn). Pragul meu „≤ 24 `mov`, ca v9 `_nn`” era greșit scris: v9_nn are deja 130 — comparația corectă e cu v9 pe aceeași formă | **CONFIRMAT** (cu pragul corectat) |
| **K3** | registre ≤ v9 pe toate patru (120 / 144 / 112 / 136 față de 136 / 168 / 128 / 160); blocuri pe SM ≥ v9 la 64 și 100 KiB — **v10_nn are 2 blocuri pe SM la 100 KiB, v9_nn 1** (256 × 136 registre nu încăpeau de două ori); restul la fel | **CONFIRMAT**, cu un plus neprezis |
| **K4** | T333b: prin pushbuffer + QMD, cele patru pe copiile f16 = `mm_tc` = v9 pe f32, **bit cu bit**, 24 de seturi (3 forme × cu / fără BIAS × 4 programe, valori la margini), la 64 și la 100 KiB | **CONFIRMAT** (SIMULARE) |
| **K5** | refuzate fără nicio scriere în C: A nealiniat, alt bloc, grilă scurtă, celelalte transpuneri, k % 32, n % lățime, ∞ în A sau în B | **CONFIRMAT** (SIMULARE) |
| K6, K7 | timpul pe placă | NOT TESTED |

Ce spun listările despre placă (DEDUS, nu măsurat): `_nn` pierde ~45 de instrucțiuni pe felie față de v9 (14 %) și citește jumătate
din octeți — cel mai probabil câștig. `_tn` are **mai multe** instrucțiuni decât v9 (+23 / +6): conversiile au plecat, dar transpunerea
lui A costă (T1: 32 `lds` + 32 `movm`; T2: 24 scrieri de 32 de biți + 30 `prmt`). La `_tn` câștigul vine doar din octeți — dacă frâna
nu e citirea (ca la qkv în P3l), `_tn` poate ieși sub poarta G-v10b; de aceea K6 are banda `_tn` mai largă.

Limita SIMULĂRII: același model ca la F1 (lățirea f16 → f32 exactă + `gpu_compute::mm_tc::model`); legătura cu placa e listarea
(aceleași `hmma` în aceeași ordine). Instrucțiunile noi pentru placă (`ldsm … .trans`, `movm … .trans`, `prmt` pe perechi) **n-au
rulat niciodată pe placă** în programele noastre de antrenare — rândul scurt F4 le verifică biții înainte de orice pas.

**Ce e nou pentru placă (când va fi):** patru programe (`mm_tc_v10_nn`, `mm_tc_v10n_nn_t2`, `mm_tc_v10_tn`, `mm_tc_v10n_tn_t2`),
același cbuf ca `mm_tc` (0x700), aceeași memorie comună ca v9; fără registre ale plăcii, fără firmware. Nimic nu le folosește încă.

**Pasul următor (F4b):** rândul scurt dX / dW pe placă (`--mm-tc-f16-dxdw`: qkv-dX 3 072 × 768 × 2 304 și qkv-dW 2 304 × 768 × 3 072
la 100 KiB, cu martorii v9 în aceeași pornire, copiile f16 făcute de `f16_copy` în afara cronometrului) — nota pentru OS e
`integration/cyber-universe/C-168_V10_F4a_dxdw.md`; abia după poarta G-v10b, producătorii dY în f16 și legarea în pas.

## 17. F3b pe placă: os-538 (sesiunea 321, 1 dec 2026)

Comparația întreagă: `docs/C-157_OS538_V10.md`. P3p + v10 la lot 6 pe datele reale **108,242 ms** față de martorul P3p din
aceeași pornire 109,058 → **−0,816 ms** (H6 **CONFIRMAT**; sub toate cele 12 rânduri P3p din 30 nov), aceleași numere ca P3p și
ca S141; H7 123 MiB **CONFIRMAT**; H5 **NOT TESTED** (profilul sărit de OS: 419 nume / 432 QMD-uri → `StepProfile::with_v10`,
T334, nota `integration/cyber-universe/C-157_OS538_profil-v10.md`). După regula din §11: F3 rămâne în pas, P3p + v10 = martorul
nou. Următorul: profilul (H5, H6a), apoi F3c (copiile scrise de `opt_step`) și F4b (rândul scurt `--mm-tc-f16-dxdw`).

## 18. F3c — umbra f16 scrisă de `opt_step`: planul + predicțiile (scrise ÎNAINTE de cod, sesiunea 322, 1 dec 2026, ~02:30)

Azi (F3b, în pas din os-538): la începutul fiecărui pas, 13 lansări `f16_copy` recitesc cele 13 bucăți de greutăți (12 × `W_qkv` +
tabelul simbolurilor, 33,8 M numere: 135 MB citiți + 68 MB scriși) pe care `opt_step`-ul pasului trecut tocmai le-a scris.
F3c: `opt_step` scrie el copia f16 a lui w, în aceeași trecere, doar pe bucățile cerute. P3p are **o singură** lansare `opt:pas` pe
tot bufferul plat (98 M numere), deci bucățile se dau printr-un tabel mic, nu prin lansări separate.

**F3c-a (sesiunea asta: program + listare + SIMULARE, nimic legat în pas, nimic nou trimis plăcii):**
1. **`opt_step_h16`** = `tools/nak/opt_step.comp` cu `-DH16`, compilat cu **unealta întâi** (Mesa 25.0.7, aceeași care a făcut
   `opt_step` de pe placă), ca aritmetica AdamW să iasă din același compilator. Fără `-DH16` sursa dă exact SPIR-V-ul de azi.
   Două câmpuri noi la capătul constantelor (`tab` la 0x78, `nr` la 0x80): după ce scrie w, firul i caută în tabel (intrări
   `uvec4 {lo, hi, dst_lo, dst_hi}`, sortate, fără suprapuneri; se oprește la prima intrare cu i < lo) și, dacă lo ≤ i < hi, scrie
   `f16(w_nou)` la `dst + 2·(i − lo)` (la cel mai apropiat, egalitate la par). `nr = 0` → exact `opt_step`.
2. Modulul `nvidia_ga104::opt_step_h16` (doar adăugare): programul, constantele, `Entry`, tabelul din `v10_step::V10Plan::copies`
   (aceleași adrese `bh` ca azi), refuzurile. Modelul `gpu_sim::cmdproc::opt_step_h16_on_cpu`.
3. **Nu** în sesiunea asta: legarea în pas (F3d: `opt:pas` → `opt_step_h16`, cele 13 `f16_copy` scoase din pas și rulate o singură
   dată la pornire, tabelul în zona adăugată), apoi nota pentru OS.

Toate bucățile #513 încep și se termină la multipli de 256 (768, 2 304, 3 072 sunt multipli de 256), deci căutarea în tabel ia
aceeași ramură pe tot blocul (fără divergență). Căutarea e liniară (≤ 13 pași, citiri uniforme din același loc pentru tot warp-ul).

| # | Unde | Ce | Sigur |
|---|---|---|---|
| L1 | listare NAK 25.0.7 | partea `opt_step` a lui `opt_step_h16` = instrucțiunile lui `opt_step.sm86` de azi, în aceeași ordine (aceleași `fmul` / `fadd` / `mufu.rsq` / `mufu.rcp`, nicio fuziune nouă); fără `-DH16` SPIR-V identic octet cu octet | 70 % |
| L2 | listare NAK 25.0.7 | conversia = `f2f.f16.f32` la cel mai apropiat (ca `ln_fwd_h16` sub 26.3.1), o scriere de 16 biți; bucla tabelului cu citiri de 128 de biți; ≤ 32 registre, 0 `ldl` / `stl` | 65 % |
| L3 | SIMULARE (T335) | w, m, v = `opt_step` **bit cu bit** (AdamW și SGD), umbra = `to_f16(w_nou)` **bit cu bit** = `opt_step` + `f16_copy` (drumul F3b); în afara bucăților umbra rămâne neatinsă; `nr = 0` = `opt_step`; grilă scurtă = doar firele lansate | 95 % |
| L4 | refuzuri (T335) | tabel nesortat / suprapus, `hi` > n, `dst` impar, umbra peste g / w / m / v / tabel, `nr` > 64 → eroare, nimic scris | 90 % |
| L5 | CALCUL, #513 | tabelul din `V10Plan::copies` la lot 6: 13 intrări, 33,8 M numere, aceleași adrese `bh` ca F3b; memorie nouă pe placă: doar tabelul (208 B) | 95 % |
| L6 | placa, `opt:pas` (DEDUS) | `opt_step_h16` față de `opt_step` pe tot bufferul: **+0,10…+0,20 ms** (68 MB scriși în plus; căutarea ascunsă sub citiri) | 45 % |
| L7 | placa, pasul lot 6, după F3d (DEDUS) | față de P3p + v10 (F3b) în aceeași pornire: cele 13 `f16_copy` dispar (H5: 0,36–0,48 ms) → **net −0,2…−0,35 ms** | 35 % |

Regula de citire (scrisă acum): dacă L1 pică (alt compilator ar schimba aritmetica), F3c se oprește până se compară biții pe placă;
dacă L6 iese peste 0,3 ms pe placă, căutarea nu e ascunsă → tabel pe blocuri (un index pe bloc de 256) sau F3c renunțat.

## 19. Rezultat F3c-a (sesiunea 322, 1 dec 2026, ~02:12–04:45, în cloud, fără placă)

Planul și L1–L7 (§18) urcate înainte de cod (`78f2fbb`). Unealta NAK întâi (Mesa 25.0.7) refăcută în cloud: `opt_step` recompilat =
aceeași SHA-256 (`8e15a8b6…`), deci unealta e aceeași cu cea a programului de pe placă. `tools/nak/build.sh` primește `KSRC` /
`GLSL_DEFS` (goale = comanda de până acum); `sh tools/nak/build.sh opt_step_h16` → SHA-256 `8783091a…fca176d3`.

| # | Rezultat | Stare |
|---|---|---|
| SPIR-V fără `-DH16` | identic octet cu octet cu `opt_step` de azi (verificat); `opt_step.sm86.sass` neschimbat | CALCUL |
| **L1** | partea `opt_step` a lui `opt_step_h16` = cele 20 de operații ale lui `opt_step.sm86` (`fmul` / `fadd` cu FTZ, `mufu.sqrt`, 2 × `mufu.rcp`), în aceeași ordine, cu aceleași constante; nicio fuziune nouă | **CONFIRMAT** (CALCUL) |
| **L2** | conversia = **`f2f.f16.f32.re`** (la cel mai apropiat, egalitate la par — aceeași ca `ln_fwd_h16`), o scriere `u16`; intrarea tabelului = o citire `ld.global.constant.b128`; **19 registre** (= `opt_step`), 0 `ldl` / `stl`; 167 instrucțiuni (bucla e copiată în ambele ramuri SGD / AdamW; `opt_step`: 61) | **CONFIRMAT** (CALCUL) |
| **L3** (T335a–c) | prin pushbuffer + QMD: w, m, v = `opt_step` **bit cu bit** (AdamW și SGD); umbra = `to_f16(w_nou)` = `opt_step` + `f16_copy` (drumul F3b) **bit cu bit**, inclusiv 65 504 / 65 519 / ∞ / −0 / subnormale; golurile de aliniere dintre copii neatinse; tabel gol = `opt_step`; grilă scurtă = doar firele lansate | **CONFIRMAT** (SIMULARE) |
| **L4** (T335d) | 9 refuzuri fără nicio scriere (nesortat, suprapus, dst impar, peste w / m / tabel / altă copie, 65 de intrări, tabel nealiniat); `Args::fits` refuză aceleași | **CONFIRMAT** |
| **L5** (T335e) | #513 lot 6: 13 intrări din `V10Plan::copies` (tabelul + 12 `W_qkv`), 33 816 576 numere, toate marginile la multipli de 256, aceleași adrese `bh`; lansarea pe tot bufferul (98 032 128) trece `fits`; memorie nouă: tabelul, 208 B | **CONFIRMAT** (CALCUL) |
| L6, L7 (placa) | — | NOT TESTED |

Modulul `nvidia_ga104::opt_step_h16` (doar adăugare: `OPT_STEP_H16`, `Entry`, `Args`, `table_bytes`, `entries_from_copies`), modelul
`gpu_sim::cmdproc::opt_step_h16_on_cpu` (doar adăugare). Limita SIMULĂRII: modelul și oracolul folosesc aceeași conversie f16; legătura
cu placa e listarea (aceeași aritmetică AdamW ca programul de pe placă din os-538, aceeași instrucțiune de conversie ca `ln_fwd_h16`).

**Ce e nou pentru placă (când va fi, la F3d):** un program (`opt_step_h16` — `opt_step` + bucla tabelului + scrieri de 16 biți), un
tabel de 208 B. Fără registre, fără firmware. Nimic nu-l folosește încă; nimic nu a rulat pe placă.

**Pasul următor (F3d):** legarea în pas — `opt:pas` → `opt_step_h16` cu tabelul în zona adăugată, cele 13 `f16_copy` scoase din pas
și trimise o singură dată la pornire; SIMULARE: pasul = P3p + v10 bit cu bit (5 pași), lansări pe pas 425 → 412; apoi nota pentru OS
(rândul `--pas-v10` cu `--opt-h16`, martorul F3b în aceeași pornire).

## 20. F4c — capul legat înapoi pe f16 (`inapoi:cap-dW` / `cap-dX`): planul + predicțiile (scrise ÎNAINTE de cod, sesiunea 331, 1 dec 2026, ~22:40)

Rândul `--pas-q8` (os-547) e pe stick, încă nerulat; rândul scurt F4b (`--mm-tc-f16-dxdw`) n-a rulat. Fără cifre noi de pe placă,
pasul următor din coadă: **capul legat înapoi** pe programele F4a. În pasul P3p + v10 (martorul de azi, os-545: 107,7 ms la lot 6):

| lansarea | formă (lot 6) | azi (CALCUL, sesiunea 331, lista P3p) | operanzi | copii f16 care există deja (F3b) |
|---|---|---|---|---|
| `inapoi:cap-dW` | `_tn` 16 384 × 768 × 3 072 | `mm_tc_v9_tn` (os-545: **3 118 µs**, o lansare) | A = dlogits, B = `hf` | `hf` → `yh` al lui `ln-final` (îl scrie `ln_fwd_h16`) |
| `inapoi:cap-dX` | `_nn` 3 072 × 768 × 16 384 | **`mm_tc_v7`** (nu v9: regula P3p; timpul singur nu e în profil, < 6,1 ms) | A = dlogits, B = tabelul | tabelul → copia lui (`f16_copy` la începutul pasului) |

Singura copie nouă: **dlogits în f16** (n · v: lot 2 = 16 777 216 numere = 32 MiB, lot 6 = 50 331 648 = 96 MiB). În F4c-a o scrie
`f16_copy` (programul de pe placă din os-538), o lansare pusă **imediat după `eroarea`** (xent) și înaintea lui `cap-dW`.

**Ce scriu (doar adăugare, nimic schimbat în F3b):** modulul `nvidia_ga104::v10_head` — `plan(list, &V10Plan, f16_base, dx)` găsește
perechea (xent → cap-dW `_tn` → cap-dX `_nn`, A = `dlogits` al xent-ului, n·k = rows·v), ia `yh` / `bh` din planul v10 (refuz dacă
lipsesc), alege `V10_TN` lat pentru dW și `V10N_NN` îngust pentru dX (ca dX-urile v9n de azi); `finish(...)` peste zona deja
terminată de `v10_step::finish`: cele 2 cbuf-uri (a, b) + 2 QMD-uri rescrise (treptele SM păstrate), cbuf + QMD-ul copiei în zona
adăugată, adresa lui inserată după xent; `dx = false` lasă cap-dX pe ce era (doar dW mutat). Profilul: `StepProfile::with_v10_head`.
Pasul pe 8 biți (S4e) **nu** în sesiunea asta (inserția mută indicii lui `q8_train::finish`): după os-547.

| # | Unde | Ce | Sigur |
|---|---|---|---|
| N1 | CALCUL, #513 lot 2 / 6 | `plan` găsește exact 2 lucrări + 1 copie; 0 copii noi pentru B (`yh` și `bh` refolosite); memorie nouă 32 / 96 MiB | 90 % |
| N2 | CALCUL | zona = cea F3b cu excepția exact a 2 × 16 B de cbuf (a, b) și 2 QMD-uri + zona adăugată; lista QMD = F3b cu una inserată după xent (lansări pe pas +1); treptele SM păstrate | 90 % |
| N3 | SIMULARE, modelul mic 5 pași | P3p + v10 + capul = P3p + v10 **bit cu bit** (pierderi, gradientul pasului 1, greutățile), cu `dx` și fără; programele chiar rulate de câte ori spune planul. Copia dY pornește din zerouri, deci o ordine greșită ar schimba biții | 90 % |
| N4 | refuzuri | xent lipsă / alt A / alt rows·v, `yh` / `bh` lipsă din planul v10, alegerea cap-dW nu e `V9Tn`, cap-dX nu e `V7` / `V9*Nn`, QMD în afara zonei, program lipsă → eroare, zona neatinsă | 90 % |
| N5 | CALCUL | profilul (`with_v10` → `with_v10_head`) are atâtea nume câte QMD-uri | 90 % |
| N6 | placa, DEDUS | copia dY lot 6: ~0,6–0,8 ms (cele 13 copii de azi: 33,8 M numere în 463 µs → 50,3 M ≈ 0,69 ms); cap-dW v10 / v9 780–950 ‰ (F4a K6) → −0,16…−0,69 ms; cap-dX v7 → v10n: necunoscut azi (timpul lui v7 pe cap-dX nu e în profil) → **net pe pas −1,5…+0,5 ms** | 25 % |
| N7 | placa | aceleași numere ca martorul P3p + v10 (pierderi, norme) — biții dX / dW pe f16 = cei pe f32 (proprietatea F4a), **dacă** `f16_copy` rotunjește subnormalele dY ca `mm_tc` (dY = (softmax − onehot) · scală / N are multe valori sub 2⁻¹⁴) | 75 % |

Regula de citire (scrisă acum): rândul pe placă începe cu setul mic bit cu bit F4b (instrucțiunile `ldsm.trans` / `movm.trans` n-au
rulat pe placă); dacă N7 pică → capul rămâne pe f32 și căutăm conversia; dacă net (N6) > −0,3 ms → copia dY e prea scumpă: următorul
e `xent_h16` (xent scrie și f16, fără lansarea în plus) sau F4c renunțat; dacă doar dW câștigă, rămâne `dx = false`.

## 21. Rezultat F4c-a (sesiunea 331, 1–2 dec 2026, ~22:40–00:25, în cloud, fără placă)

Planul și N1–N7 (§20) urcate înainte de cod (`a7b9cc0`). Modulul nou `nvidia_ga104::v10_head` (doar adăugare: `plan`, `finish`,
`HeadPlan`, `Job`, `HeadKind`, `HeadPrograms`, `TAG_DW` / `TAG_DX` / `TAG_XENT`), `StepProfile::with_v10_head` și
`train_profile::HEAD_COPY_TAG` (`inapoi:cap-dY-f16`). Nimic schimbat în `v10_step`, în programe sau în modelele `gpu-sim`. Testele
T343 în `crates/nvidia-ga104/tests/sim_c168_p3_treapta_pe_lansare.rs`.

| # | Rezultat | Stare |
|---|---|---|
| **N1** (T343, CALCUL) | lot 2 / 6: 2 lucrări (cap-dW `V9Tn` → `mm_tc_v10_tn`, cap-dX **`V7`** → `mm_tc_v10n_nn_t2`) + 1 copie; B = `yh` al lui `ln-final` și copia tabelului din planul v10 (0 copii noi pentru B); copia dY **32 / 96 MiB**; `dx = false` → 1 lucrare | **CONFIRMAT** |
| **N2** (T343, CALCUL) | zona F3b: doar 17 / 18 octeți schimbați (adresele a / b din 2 cbuf-uri + câmpurile din 2 QMD-uri) + 2 304 B adăugați; lista = F3b cu o lansare inserată după xent (425 → 426); treptele SM păstrate pe toate QMD-urile vechi | **CONFIRMAT** |
| **N3** (T343, SIMULARE) | modelul mic, 5 pași: F3b + capul = F3b **bit cu bit** (pierderi, gradientul pasului 1, greutățile finale), cu `dx` și fără; `v10_tn` și `v10n_nn` rulate o dată pe pas (5 / 5; 0 pentru `v10n_nn` fără `dx`), o lansare în plus pe pas | **CONFIRMAT** |
| **N4** (T343) | 14 refuzuri (6 la `plan`, 8 la `finish`), zona neatinsă la fiecare | **CONFIRMAT** |
| **N5** (T343, CALCUL) | profilul `with_v10` → `with_v10_head`: 426 nume = 426 QMD-uri la lot 2 și 6 | **CONFIRMAT** |
| N6, N7 (placa) | timpul și biții pe placă | NOT TESTED |

Ce a ieșit altfel decât credeam: nimic din N1–N5; am verificat doar că cap-dX e pe v7 înainte să scriu predicțiile (CALCUL pe lista
P3p), deci asta nu e o predicție confirmată. Limita SIMULĂRII: modelul `f16_copy` și modelul `mm_tc` folosesc aceeași conversie
(`to_f16`), deci N3 nu poate vedea o diferență de rotunjire a subnormalelor pe placă (N7) — o vede doar rândul de pe placă.

**Ce e nou pentru placă (când va fi):** `mm_tc_v10_tn`, `mm_tc_v10n_nn_t2` (nerulate pe placă), o lansare `f16_copy` pe dY.
Nota pentru OS: `integration/cyber-universe/C-168_V10_F4c_cap.md` (rândul `--pas-v10-cap`, cu setul mic F4b întâi).

**Pasul următor:** comparația `--pas-q8` (os-547) când vine; apoi, dacă `--pas-v10-cap` câștigă pe placă, același cap peste pasul pe
8 biți (inserția cu indicii lui `q8_train::finish`) și `xent_h16` (fără lansarea copiei).

## 22. F3d — `opt_step_h16` legat în pas: planul + predicțiile (scrise ÎNAINTE de cod, sesiunea 332, 2 dec 2026, ~01:30)

Rândul `--pas-q8` (os-547) așteaptă bufferul mărit în OS, rândul `--pas-v10-cap` (F4c) n-a rulat → fără cifre noi de pe placă;
pasul scris de sesiunea 331: **F3d**. Azi (F3b, pe placă din os-538): la începutul fiecărui pas 13 `f16_copy` recitesc bucățile de
greutăți (12 × `W_qkv` + tabelul) pe care `opt:pas`-ul pasului trecut tocmai le-a scris. F3d: `opt:pas` → `opt_step_h16` (F3c-a,
§19) cu tabelul celor 13 bucăți, iar cele 13 `f16_copy` ies din pas și se trimit **o singură dată, la pornire** (convertesc
greutățile de start; de acolo încolo umbra o scrie `opt_step_h16` la capătul fiecărui pas, exact ce citea copia de la începutul
pasului următor).

**Cum (doar adăugare, modul nou `nvidia_ga104::v10_opt`; nimic schimbat în `v10_step`, `v10_head`, `opt_step_h16`):**
1. `plan(list, &V10Plan, weights)` găsește **singura** lansare `Std` `opt_step` cu eticheta `opt:pas`, îi citește argumentele din
   cbuf (refuz dacă cbuf-ul nu e exact cel scris de `opt_step::Args::cbuf` + zerouri), cere `w` / `n` = tot bufferul de greutăți,
   construiește tabelul cu `opt_step_h16::entries_from_copies(V10Plan::copies)`.
2. `finish(zone, zone_va, p3p_qmds, n_in, sent, plan, v, prog)` peste zona deja terminată de `v10_step::finish` (și, opțional,
   de `v10_head::finish`): verifică că `sent[n_in .. n_in+13]` sunt exact copiile planului v10 (cbuf-urile lor în zonă); în cbuf-ul
   lansării `opt:pas` (0x100 B, deja în zonă) scrie doar `tab` (0x78) și `nr` (0x80); în QMD-ul ei schimbă **doar adresa
   programului** (registrele sunt aceleași, 19 = 19, iar restul QMD-ului — grilă, bloc, cbuf, treaptă — rămâne octet cu octet);
   tabelul (208 B) într-o zonă adăugată de 256 B. Întoarce: lista de pornire (cele 13 copii), lista pasului (fără ele) și ce
   rulează fiecare QMD (`OptKind`: `Same` / `Startup` / `OptH16`, aliniat cu `sent`). Profilul: `StepProfile::with_v10_opt`.
3. Abaterea scrisă acum: copiile de la pornire se trimit **o dată**, înaintea primului pas (în SIMULARE: o trimitere separată, cu
   zona pasului 1). Pe drumul prin RAM, lista de pornire trebuie să vină după copiile lotului doar dacă acestea aduc greutățile;
   la #513 greutățile stau rezidente în VRAM, deci ordinea nu contează (o verific în test, CALCUL).

| # | Unde | Ce | Sigur |
|---|---|---|---|
| O1 | CALCUL, #513 lot 2 / 6 | `plan` găsește exact 1 `opt:pas` pe tot bufferul (n = numărul parametrilor), tabelul = 13 intrări (= T335e), 208 B; lista de pornire = cele 13 `f16_copy` ale F3b | 90 % |
| O2 | CALCUL | zona = cea F3b cu excepția a cel mult 12 octeți în cbuf-ul `opt:pas` (0x78..0x84) și a câmpurilor de adresă a programului din QMD-ul lui + 256 B adăugați; lansări pe pas **425 → 412** (= P3p), cu capul F4c 426 → 413; treptele SM ale tuturor QMD-urilor neschimbate | 90 % |
| O3 | SIMULARE, modelul mic, 5 pași | F3d = F3b **bit cu bit** (pierderi, gradientul pasului 1, greutățile finale), și peste capul F4c; `f16_copy` rulat doar la pornire (3 lansări în total, nu 15), `opt_step_h16` de 5 ori, `opt_step` de 0 ori. Martor negativ: fără lista de pornire, pierderea pasului 1 se schimbă (umbra pornește din zerouri) | 90 % |
| O4 | refuzuri | fără `opt:pas` / două / `opt:pas` care nu e pe tot bufferul / cbuf cu altceva ascuns, `sent` fără copiile la `n_in`, o copie cu alt conținut, QMD în afara zonei, program 0 / nealiniat → eroare, zona neatinsă | 90 % |
| O5 | CALCUL | profilul `with_v10_opt`: nume = QMD-urile pasului (412 / 413), `opt_step_h16` o dată, nicio copie `f16` în pas | 90 % |
| O6 | placa, DEDUS (= L6 + L7) | pasul lot 6 față de F3b în aceeași pornire: **net −0,2…−0,35 ms** (cele 13 copii ~0,46 ms dispar, `opt:pas` +0,10…+0,20 ms) | 35 % |
| O7 | placa | aceleași numere ca martorul F3b (pierderi, norme): aritmetica AdamW e aceeași (L1), conversia e cea a `ln_fwd_h16` | 85 % |

Regula de citire (scrisă acum): dacă O7 pică → F3d scos, F3b rămâne; dacă O6 iese > −0,1 ms → `opt:pas` costă mai mult decât
copiile (L6 > 0,3 ms) → tabel pe blocuri sau F3d renunțat.

## 23. Rezultat F3d (sesiunea 332, 2 dec 2026, ~01:30–02:50, în cloud, fără placă)

Planul și O1–O7 (§22) urcate înainte de cod (`8d7bebc`). Modulul nou `nvidia_ga104::v10_opt` (doar adăugare: `plan`, `finish`,
`opt_args`, `OptPlan`, `OptLists`, `OptKind`, `TAG_OPT`, `aux_bytes`) și `StepProfile::with_v10_opt`. Nimic schimbat în `v10_step`,
`v10_head`, `opt_step_h16`, programe sau modelele `gpu-sim`. Testele T344 în `crates/nvidia-ga104/tests/sim_c168_p3_treapta_pe_lansare.rs`.

| # | Rezultat | Stare |
|---|---|---|
| **O1** (T344, CALCUL) | lot 2 / 6: un singur `opt:pas`, pe tot bufferul (n = numărul parametrilor); tabelul = 13 intrări = cel din T335e, 208 B; lista de pornire = cele 13 `f16_copy` ale F3b | **CONFIRMAT** |
| **O2** (T344, CALCUL) | zona F3b: **5 octeți** schimbați (4 în cbuf-ul `opt:pas` la 0x78..0x84, 1 în adresa programului din QMD) + 256 B adăugați; lansări pe pas **425 → 412**, cu capul **426 → 413**; treptele SM neschimbate; prin RAM (modelul mic): cele 5 copii ale lotului rămân primele, 3 `f16_copy` la pornire, lista pasului = P3p prin RAM | **CONFIRMAT** |
| **O3** (T344, SIMULARE) | modelul mic, 5 pași: F3d = F3b **bit cu bit** (pierderi, gradientul pasului 1, greutățile finale), și peste capul F4c; `f16_copy` al greutăților rulat de 3 ori în total (pornirea), nu de 15; `opt_step_h16` de 5 ori; 82 lansări / pas (F3b 85), cu capul 83 (86). Martorul negativ: fără lista de pornire pierderea pasului 1 diferă | **CONFIRMAT** |
| **O4** (T344) | 18 refuzuri (6 la `plan`, 10 la `finish`, 2 la profil), zona neatinsă la fiecare | **CONFIRMAT** |
| **O5** (T344, CALCUL) | profilul `with_v10_opt`: 412 / 413 nume = QMD-urile pasului; `opt_step_h16` o dată, `opt_step` 0; nicio copie `f16` a greutăților în pas (cu capul: doar copia dY) | **CONFIRMAT** |
| O6, O7 (placa) | timpul și biții pe placă | NOT TESTED |

Ce a ieșit altfel decât credeam: în O3 am scris „copiile pornesc din zerouri”; în SIMULARE memoria nescrisă e nemapată (citirea ei e
o eroare), deci martorul negativ scrie el zerourile peste copii înainte de pasul 1. Limita SIMULĂRII: modelul `opt_step_h16` și modelul
`f16_copy` folosesc aceeași conversie f16 (`f32_to_f16`), deci O3 nu poate vedea o diferență între conversia programului de pe placă și
cea a lui `f16_copy`; legătura cu placa e listarea L2 (aceeași instrucțiune `f2f.f16.f32.re` ca `ln_fwd_h16`).

**Ce e nou pentru placă (când va fi):** `opt_step_h16` (nerulat pe placă) + tabelul de 208 B; cele 13 `f16_copy` mutate la pornire.
Nota pentru OS: `integration/cyber-universe/C-168_V10_F3d_opt-h16.md` (rândul `--pas-v10-opt`, martorul `--pas-v10` în aceeași pornire).

**Pasul următor:** comparația `--pas-q8` (os-547 rerulat cu bufferul mărit) când vine; altfel `xent_h16` (xent scrie și copia f16 a
lui dY, fără lansarea în plus a capului F4c), cu planul + predicțiile întâi.

## 24. F4d — `xent_h16`: cross-entropia scrie și copia f16 a lui dY: planul + predicțiile (scrise ÎNAINTE de cod, sesiunea 333, 2 dec 2026, ~03:25)

Rândul `--pas-q8` (os-547 → os-551, bufferul de 128 KiB) n-a rulat încă pe placă → fără cifre noi; pasul scris de sesiunea 332:
**`xent_h16`**. Azi (F4c-a, §20–21): după `eroarea` (xent) o lansare `f16_copy` recitește tot dY (lot 6: 50,3 M numere = 201 MB
citiți + 100 MB scriși) doar ca să-l scrie în f16 pentru capul pe v10. F4d: xent scrie el, în aceeași trecere, și `f16(dY)`.

**F4d-a (sesiunea asta: program + listare + SIMULARE; legarea în `v10_head` doar dacă rămâne timp, ca F4d-b):**
1. **`xent_h16`** = `tools/nak/xent.comp` cu `-DH16`, compilat cu **unealta întâi** (Mesa 25.0.7, aceeași care a făcut `xent` de pe
   placă), ca aritmetica (MUFU.EX2 / LG2 / RCP, ordinea sumelor) să iasă din același compilator. Fără `-DH16` sursa dă exact SPIR-V-ul
   de azi. Un câmp nou la capătul constantelor: `dl16` (adresa copiei, cbuf 0x50). Firul scrie `d = p·scale` în f32 (ca azi) și
   `f16(d)` (la cel mai apropiat, egalitate la par) la `dl16 + 2·(rând·v + k)`. Fără ramuri noi (programul cere mereu `dl16`).
2. Modulul `nvidia_ga104::xent_h16` (doar adăugare): programul, SHA-256, registrele, `Args { xent, dl16 }`, `cbuf` (0x58 B, încape în
   slotul de 0x100 al listei P3p), refuzurile. Modelul `gpu_sim::cmdproc::xent_h16_on_cpu` (xent + conversia `f32_to_f16`).
3. F4d-b (dacă rămâne timp): `v10_head` cu o opțiune `xent16` — QMD-ul `eroarea` trece pe `xent_h16` (adresa programului, registrele
   dacă diferă) + `dl16` în cbuf-ul lui; **nicio** lansare `f16_copy` inserată.

| # | Unde | Ce | Sigur |
|---|---|---|---|
| X1 | listare NAK 25.0.7 | fără `-DH16`: SPIR-V identic octet cu octet, `xent.sm86.sass` = SHA-256 de azi (`44cc3536…`) | 90 % |
| X2 | listare NAK 25.0.7 | partea xent a lui `xent_h16` = instrucțiunile lui `xent.sm86` în aceeași ordine (aceleași `mufu.ex2` / `mufu.lg2` / `mufu.rcp`, aceleași shuffle-uri, nicio fuziune nouă); conversia = `f2f.f16.f32.re` (ca `opt_step_h16`), o scriere de 16 biți pe element; ≤ 24 registre, 0 `ldl` / `stl` | 65 % |
| X3 | SIMULARE (T345) | prin pushbuffer + QMD: dY f32 și pierderea = `xent` **bit cu bit**; copia = `to_f16(dY)` = drumul F4c-a (`xent` + `f16_copy`) **bit cu bit**, inclusiv subnormalele f16, rândul cu ținta în afară (NaN, fără one-hot) și v care nu e multiplu de 256; în afara celor rows·v numere copia rămâne neatinsă | 95 % |
| X4 | refuzuri (T345) | `dl16` = 0 / impar / peste logits / dY / pierdere / ținte → `Args::cbuf` = `None` și modelul refuză fără nicio scriere | 90 % |
| X5 | CALCUL, #513 lot 2 / 6 | aceeași memorie ca F4c-a (copia 32 / 96 MiB, aceeași adresă); 0 B noi pe placă; `xent_h16` nu mai cere n % 8 = 0 (copia `f16_copy` îl cerea) | 95 % |
| X6 | placa, lot 6 (DEDUS) | `xent_h16` față de `xent`: +0,15…+0,3 ms (100 MB scriși în plus); copia F4c-a (~0,6–0,7 ms, N6) dispare → **net −0,3…−0,5 ms față de F4c-a** | 35 % |
| X7 | placa | aceleași numere ca F4c-a (pierderi, norme): conversia `f2f.f16.f32.re` = cea a copiei, dacă subnormalele f16 ies la fel (aceeași întrebare ca N7) | 80 % |
| X8 | CALCUL + SIMULARE (doar F4d-b) | zona F4c-a fără copia dY: lansări pe pas 426 → **425**, cu F3d 413 → **412**; QMD-ul xent: doar adresa programului (+ registrele dacă X2 dă alt număr) și 8 octeți în cbuf; modelul mic, 5 pași: = F3b **bit cu bit** | 85 % |

Regula de citire (scrisă acum): dacă X1 pică (unealta refăcută nu e aceeași), F4d se oprește; dacă X2 arată altă aritmetică în partea
xent, `xent_h16` nu se leagă până nu se compară biții pe placă; pe placă, dacă X6 > −0,15 ms față de F4c-a, scrierea a doua nu e
ascunsă → copia rămâne. Următorul pas posibil după F4d (nu acum): xent **fără** dY f32 când nimic nu-l mai citește (capul pe f16,
cu `dx`): −201 MB scriși pe pas la lot 6 — întâi verific în listă cine mai citește dY f32.

## 25. Rezultat F4d-a + F4d-b (sesiunea 333, 2 dec 2026, ~03:25–05:05, în cloud, fără placă)

Planul și X1–X8 (§24) urcate înainte de cod (`b147b6a`). Unealta NAK întâi (Mesa 25.0.7) refăcută în cloud. `tools/nak/build.sh`
primește `xent_h16` (`GLSL_DEFS=-DH16`, `KSRC=xent`, 48 B de constante) → SHA-256 `a232ea21…481ccdf55`.

| # | Rezultat | Stare |
|---|---|---|
| **X1** | SPIR-V fără `-DH16` identic octet cu octet cu cel de dinainte; `xent` recompilat = SHA-256 `44cc3536…` (fișierul neschimbat) → unealta e aceeași | **CONFIRMAT** (CALCUL) |
| **X2** | listarea `xent_h16` = cele 184 de operații ale lui `xent.sm86` în aceeași ordine (aceleași `mufu.exp2` / `mufu.rcp` / `mufu.log2`, aceleași 24 `fmul` / `fadd` / `ffma`), + 6 instrucțiuni după scrierea f32: `f2f.f16.f32.re`, 2 × `shf`, 2 × `iadd3`, `st.global…u16`; **19 registre** (= `xent`), 0 `ldl` / `stl`; 236 instrucțiuni (`xent` 230) | **CONFIRMAT** (CALCUL) |
| **X3** (T345) | prin pushbuffer + QMD: dY f32 și pierderea = `xent` **bit cu bit**; copia = `to_f16(dY)` = `xent` + `f16_copy` (drumul F4c-a) **bit cu bit**; cazuri: 16 × 512 cu scala 1/16, 8 × 1 000 cu scala 1/16 384 (sute de subnormale f16), 5 × 301 cu o țintă în afară (NaN), 1 × 37; după copie nimic scris; grilă scurtă = doar rândurile lansate | **CONFIRMAT** (SIMULARE) |
| **X4** (T345, T346) | 6 refuzuri ale programului (`dl16` 0 / impar / peste logits / ținte / dY / pierdere: `Args::cbuf` = `None`, modelul refuză fără nicio scriere) + 8 ale legării (zona neatinsă) | **CONFIRMAT** |
| **X5** (T346, CALCUL) | #513 lot 2 / 6: copia dY 32 / 96 MiB la **aceeași adresă** ca F4c-a, 0 B noi | **CONFIRMAT** |
| **X8** (T346) | CALCUL: lot 2 / 6: 426 → **425** = lista F3b QMD cu QMD; cu F3d **412** (= P3p); în zonă **4 octeți** schimbați (3 în cbuf-ul xent la 0x50, 1 în adresa programului; registrele 19 = 19), nimic adăugat, treptele SM păstrate; profilul = QMD-urile. SIMULARE: modelul mic, 5 pași: = F4c-a **bit cu bit** (pierderi, gradientul pasului 1, greutățile), și sub F3d; `xent_h16` 5 / 5, copia dY 0 (85 / 82 lansări pe pas față de 86 / 83) | **CONFIRMAT** |
| X6, X7 (placa) | timpul și biții pe placă | NOT TESTED |

Ce a ieșit altfel decât credeam: nimic din X1–X5 / X8; registrele au rămas 19, deci rescrierea câmpului de registre din QMD nu
schimbă niciun octet. Martorul negativ al lui X8 e implicit: copia dY nu mai e scrisă de nimeni altcineva în rularea cu `xent_h16`,
iar în SIMULARE memoria nescrisă e nemapată (citirea ei ar fi o eroare). Limita SIMULĂRII: modelul `xent_h16` și modelul
`f16_copy` folosesc aceeași conversie (`f32_to_f16`); legătura cu placa e listarea (aceeași `f2f.f16.f32.re` ca `opt_step_h16` /
`ln_fwd_h16`; `f16_copy` e compilat de Mesa 26.3.1 cu `f16vec4(vec4)`, deci X7 se vede doar pe placă).

**Ce e nou pentru placă (când va fi):** `xent_h16` (nerulat pe placă), peste capul F4c. Nota pentru OS:
`integration/cyber-universe/C-168_V10_F4d_xent-h16.md` (rândul `--pas-v10-cap-x16`, martorul `--pas-v10-cap`).

**Pasul următor:** comparațiile de pe placă când vin (`--pas-q8` întâi). Fără ele: xent **fără** dY f32 când capul e pe f16 cu
`dx` (întâi: cine mai citește dY f32 în lista #513), cu planul + predicțiile întâi.

## 26. F4e — `xent_o16`: cross-entropia scrie DOAR copia f16 a lui dY: planul + predicțiile (scrise ÎNAINTE de cod, sesiunea 334, 2 dec 2026, ~05:13)

Rândul `--pas-q8` e în os-551 (Release 04:44), încă nerulat pe placă → fără cifre noi; pasul scris de sesiunea 333: xent **fără**
dY f32 când capul e pe f16 cu `dx`. **Întâi cine mai citește dY f32** (CALCUL, sesiunea 334, inventarul T324 pe lista #513 a pasului 1,
orice adresă din `[dlogits, dlogits + 4·n)` în argumentele oricărei lansări): la lot 2 și la lot 6, din cele 412 lansări, **doar 3**
numesc dY f32: `eroarea` (xent, o scrie), `inapoi:cap-dW` și `inapoi:cap-dX` (o citesc). După F4c-a cu `dx` + F4d, amândouă citesc
copia f16 → **dY f32 e scris (lot 6: 50,3 M numere = 201 MB pe pas) și necitit de nimeni**. (Tot din inventar: logits f32 sunt
citite doar de xent — o idee pentru mai târziu, nu acum.) Limita inventarului: vede doar adresele scrise în argumente, nu o lansare
care ar primi o bază mai mică și ar ajunge în dY prin deplasare; de aceea și testul de SIMULARE de mai jos (dY f32 otrăvit cu NaN).

**F4e (doar adăugare; nimic schimbat în `xent`, `xent_h16`, `v10_head`, `v10_xent16`):**
1. **`xent_o16`** = `tools/nak/xent.comp` cu `-DH16 -DO16`, aceeași unealtă întâi (Mesa 25.0.7, refăcută în cloud): partea `H16`
   neschimbată, dar scrierea f32 a lui `d` scoasă. **Constantele rămân cele ale lui `xent_h16`** (și câmpul `dlogits` la 0x38, pe care
   programul nu-l mai folosește) → cbuf-ul legat e octet cu octet cel F4d; legarea schimbă doar programul din QMD. Fără `-DO16` sursa dă
   exact SPIR-V-urile de azi ale lui `xent` și `xent_h16`.
2. `nvidia_ga104::xent_o16` (programul, SHA-256, registrele; argumentele = `xent_h16::Args`) + modelul
   `gpu_sim::cmdproc::xent_o16_on_cpu` (= `xent_h16_on_cpu` fără scrierea f32: dY f32 rămâne neatins).
3. `nvidia_ga104::v10_xent_o16::finish(...)` peste zona lui `v10_xent16::finish`: **refuz** dacă planul capului nu are ambele lucrări
   (`dx = false` → cap-dX citește încă dY f32) sau dacă în listă o altă lansare decât xent / cap-dW / cap-dX numește o adresă din
   dY f32; altfel în QMD-ul `eroarea` doar adresa programului (+ registrele dacă diferă). Profilul: `StepProfile::with_v10_xent_o16`.

| # | Unde | Ce | Sigur |
|---|---|---|---|
| E1 | listare NAK 25.0.7 | fără `-DO16`: `xent` și `xent_h16` recompilate = SHA-256 de azi (`44cc3536…`, `a232ea21…`); `xent_o16` = instrucțiunile lui `xent_h16` fără scrierea f32 (aceleași `mufu.*`, aceleași `fmul` / `fadd` / `ffma`, în aceeași ordine), ≤ 19 registre, 0 `ldl` / `stl` | 75 % |
| E2 | SIMULARE (T347) | prin pushbuffer + QMD: pierderea și copia f16 = `xent_h16` **bit cu bit** (aceleași cazuri ca T345: subnormale f16, ținta în afară, v = 301 / 37); dY f32 (umplut înainte cu un tipar) **neatins**; aceleași refuzuri ca `xent_h16` fără nicio scriere | 95 % |
| E3 | CALCUL, #513 lot 2 / 6 | legarea: 425 lansări (cu F3d 412) — aceleași ca F4d; în zonă **doar** câmpurile de program din QMD-ul `eroarea` (≤ 4 octeți), cbuf neatins, treptele SM păstrate; dY f32 = 64 / 192 MiB pe care nu le mai scrie și nu le citește nimeni (OS-ul le poate elibera mai târziu — nu acum, adresele planului rămân) | 90 % |
| E4 | SIMULARE, modelul mic, 5 pași | = F4d **bit cu bit** (pierderi, gradientul pasului 1, greutățile finale), și sub F3d; dY f32 umplut cu NaN înainte de pasul 1 rămâne **NaN peste tot** după 5 pași (nimeni nu-l scrie, iar dacă l-ar citi cineva pierderile n-ar mai fi aceleași) | 90 % |
| E5 | refuzuri | capul fără `dx`, o lansare în plus care numește dY f32, `eroarea` care nu e pe `xent_h16` (registre / cbuf fără `dl16`), program 0 / nealiniat, QMD în afara zonei → eroare, zona neatinsă | 90 % |
| E6 | placa, lot 6 (DEDUS) | `xent_o16` față de `xent_h16`: −201 MB scriși → **−0,3…−0,5 ms pe pas** față de F4d (la ~450–550 GB/s efectivi) | 35 % |
| E7 | placa | aceleași numere ca F4d (pierderi, norme): aceeași aritmetică, doar o scriere în minus | 90 % |

Regula de citire (scrisă acum): dacă E1 arată altă aritmetică decât `xent_h16`, `xent_o16` nu se leagă până nu se compară biții pe
placă; pe placă, dacă E6 > −0,15 ms, scrierea f32 era deja ascunsă → F4e rămâne doar ca economie de memorie (192 MiB la lot 6).

## 27. Rezultat F4e (sesiunea 334, 2 dec 2026, ~05:13–06:40, în cloud, fără placă)

Planul și E1–E7 (§26) urcate înainte de cod (`0f28805`; ora din titlu corectată: planul a fost scris la ~05:13, nu 05:25). Unealta
NAK întâi (Mesa 25.0.7) refăcută în cloud. `tools/nak/build.sh` primește `xent_o16` (`GLSL_DEFS="-DH16 -DO16"`, `KSRC=xent`, 48 B
de constante) → SHA-256 `200457e0…6d314c84b4`.

| # | Rezultat | Stare |
|---|---|---|
| **E1** | `xent` și `xent_h16` recompilate = SHA-256 de azi (`44cc3536…`, `a232ea21…`), listările neschimbate → unealta e aceeași. Listarea `xent_o16` = cea a lui `xent_h16` minus exact 3 instrucțiuni (`iadd3`, `iadd3.x`, `st.global…b32` = adresa și scrierea f32); aceleași **42** de operații în virgulă mobilă (`mufu`, `fmul`, `fadd`, `ffma`, `fmnmx`, `f2f`) în aceeași ordine; **19 registre**; 0 `ldl` / `stl`; 233 instrucțiuni (`xent_h16` 236) | **CONFIRMAT** (CALCUL) |
| **E2** (T347, `sim_c168_v10_f4e.rs`) | prin pushbuffer + QMD: pierderea și copia f16 = `xent_h16` **bit cu bit** (16 × 512 cu 1 246 subnormale f16, 8 × 1 000 cu 4 592, 5 × 301 cu ținta în afară, 1 × 37); zona dY f32 din cbuf (umplută cu un tipar) **neatinsă**; după copie nimic scris; grila scurtă = doar rândurile lansate | **CONFIRMAT** (SIMULARE) |
| **E3** (T347, CALCUL) | #513 lot 2 / 6: lista = F4d (425; cu F3d 412), **1 octet** schimbat în zonă (adresa programului din QMD-ul `eroarea`; registrele 19 = 19), cbuf neatins, treptele SM păstrate, profilul `xent_h16` → `xent_o16` cu atâtea nume câte QMD-uri. Inventarul (T347 în `calc_c168_v10_f0.rs`): dY f32 64 / 192 MiB numit doar de `eroarea`, cap-dW, cap-dX; logits doar de `inainte:logit` și `eroarea` | **CONFIRMAT** |
| **E4** (T347, SIMULARE) | modelul mic, 5 pași: = F4d **bit cu bit** (pierderi, gradientul pasului 1, greutățile), și sub F3d; `xent_o16` 5 / 5, `xent_h16` 0; dY f32 (2 097 152 numere) umplut cu NaN înainte de pasul 1 = **NaN peste tot** după 5 pași; martorul F4d îl rescrie | **CONFIRMAT** |
| **E5** | 6 refuzuri ale programului (nimic scris) + 9 ale legării (capul fără `dx`, alt cititor al lui dY f32, `eroarea` încă pe `xent` în zona F4c-a / F3b, alte registre, alt index, QMD în afară, program 0 / nealiniat), zona neatinsă la fiecare | **CONFIRMAT** |
| E6, E7 (placa) | timpul și biții pe placă | NOT TESTED |

Ce a ieșit altfel decât credeam: în E3 am scris „≤ 4 octeți”; a ieșit **1** (adresa nouă diferă de cea a lui `xent_h16` într-un
singur octet, registrele sunt aceleași). Limita SIMULĂRII: modelul `xent_o16` folosește aceeași conversie (`f32_to_f16`) ca modelul
`xent_h16`; pe placă diferența e doar scrierea scoasă (listarea), deci E7 depinde de X7 (F4d).

**Ce e nou pentru placă (când va fi):** `xent_o16` (nerulat pe placă), peste F4d. Nota pentru OS:
`integration/cyber-universe/C-168_V10_F4e_xent-o16.md` (rândul `--pas-v10-cap-o16`, martorul `--pas-v10-cap-x16`).

**Pasul următor:** comparațiile de pe placă când vin (`--pas-q8` din os-551 întâi, Q1–Q8). Fără ele: lanțul capului pe f16 are acum
patru trepte nerulate (F4b set mic → F4c → F4d → F4e); următorul pas fără placă ar fi același cap peste pasul pe 8 biți (inserția cu
indicii lui `q8_train::finish`), dar el are sens doar dacă `--pas-q8` trece Q1–Q4 — deci întâi rezultatul os-551.

## 28. Rezultat F3d pe placă (os-553, sesiunea 337, 2 dec 2026 ~11:15): aceleași numere, fără câștig

Detalii: `docs/C-157_OS553.md` §2; socoteala T349. Martorul `--pas-v10` 108,11 ms, `--pas-v10 --pas-v10-opt` 108,32 ms (aceeași
pornire, lot 6, date reale). **O7 CONFIRMAT** (aceleași pierderi și norme la toți 10 pașii); **O6 RATAT**: net +0,21 ms (prezis
−0,2…−0,35). `opt_step_h16` 5 283 µs = `opt_step` 4 820 + exact cât costau copiile (462). `opt_step` e deja la ~569 GB/s; cei 2 B
f16 pe parametru copiat ar costa ~119 µs, restul (~344 µs) e căutarea în tabel făcută de fiecare fir (DEDUS). După regula din nota
F3d (> 0,3 ms): **F3d nu intră în implicit**; tabelul pe blocuri ar aduce cel mult ~0,34 ms și trece după S2c (C-169 §36).

## 29. Rezultat F4c + F4d + F4e pe placă (os-553, sesiunea 338, 2 dec 2026 ~14:15): aceleași numere, −2,82 ms pe pas

Detalii: `docs/C-157_OS553.md` §3; socoteala T350. **N7, X7, E7 CONFIRMATE** (aceleași pierderi și norme în toate cele 8 rânduri f16,
„ACELEASI NUMERE (mixt)” față de S141). **N6 RATAT în bine** (−2,05 ms, prezis −1,5…+0,5; cap-dX pe v7 costa ~4,05 ms); **X6 RATAT**
(−0,22 ms pe pas, prezis −0,3…−0,5; pe bucăți −0,45, regula „> −0,15 → copia rămâne” nu se aplică); **E6 RATAT în bine** (−0,61 ms,
prezis −0,3…−0,5). Capul întreg pe f16: 108,21 → 105,40 ms (mediana a 3 rânduri) = **29 147–29 197 simb/s, record pe calea corectă**.
Hotărârea: `--pas-v10-cap` + `-x16` + `-o16` implicite împreună peste `--pas-v10`. Pasul următor posibil: F4f — `xent` cu rândul ținut
în registre (o citire în loc de trei, aceiași biți, ~−0,7 ms, DEDUS), plan + predicții întâi.

## 30. F4f — `xent_r`: rândul de logit-uri ținut în registre, o singură citire: planul + predicțiile (scrise ÎNAINTE de cod, sesiunea 338, 2 dec 2026, ~14:30)

De ce (T350, DEDUS din sursă + cifrele os-553): `xent.comp` face trei treceri pe fiecare rând (maximul, suma, scrierea) și recitește
logit-urile f32 de fiecare dată; un rând = 16 384 × 4 B = 64 KiB, iar rândurile aflate în lucru pe placă (~288) nu încap în L2 (4 MiB)
→ toate trei citirile merg în memorie. Cu 3 citiri `xent` / `xent_h16` / `xent_o16` ies toate la ~550 GB/s (cu 2 nu s-ar potrivi).

**F4f (doar adăugare; nimic schimbat în `xent`, `xent_h16`, `xent_o16`, `v10_head`):**
1. `tools/nak/xent.comp` cu `-DR64` (doar împreună cu `-DH16 -DO16`) → programul `xent_r`: fiecare fir citește o singură dată
   valorile k = t, t + 256, …, t + 256·63 într-un tablou de 64 de registre (desfăcut complet, indici constanți; k ≥ v → nu se citește),
   apoi maximul, suma și scrierea copiei f16 din registre. Aceeași aritmetică, în aceeași ordine (maximul exact; suma fiecărui fir în
   ordinea k, de la 0,0; `exp` recalculat din aceeași valoare) → **aceiași biți** ca `xent_o16`. Fără `-DR64` SPIR-V-ul celorlalte trei
   rămâne același. Limita: v ≤ 16 384 (lansatorul refuză altfel).
2. `nvidia_ga104::xent_r` (încărcarea + legarea: în zona F4e doar programul și registrele din QMD-ul `eroarea`, cbuf-ul `xent_o16`
   neatins) + modelul în `gpu-sim` + opțiunea pentru OS `--pas-v10-cap-r` (peste `-o16`).

| # | Unde | Ce | Sigur |
|---|---|---|---|
| R1 | CALCUL (NAK 25.0.7) | `xent`, `xent_h16`, `xent_o16` recompilate = aceleași sume SHA-256; `xent_r` compilat **fără** `ldl` / `stl` (niciun registru vărsat în memoria locală), ≤ 128 registre | 75 % |
| R2 | CALCUL (listarea) | aceleași operații în virgulă mobilă pe element ca `xent_o16` (max, `exp` = `fadd` + `fmul` + `mufu.ex2`, suma, `fmul` cu 1/s și scala, `f2f.f16.f32`), aceeași ordine; 64 de citiri globale pe fir în loc de 3 × 64 | 80 % |
| R3 | SIMULARE | `xent_r` = `xent_o16` **bit cu bit** (copia f16 și pierderea) pe: 6 × 16 384 (forma #513), v = 300 (nu multiplu de 256), v = 37, scala 1/16 384 (subnormale f16), o țintă în afară (NaN); v > 16 384 → refuz, nimic scris | 90 % |
| R4 | CALCUL + SIMULARE | legarea pe #513 lot 2 / 6: aceleași 425 lansări (cu F3d 412); în zonă doar câmpurile program + registre ale QMD-ului `eroarea`; modelul mic, 5 pași: = F4e **bit cu bit** | 85 % |
| R5 | placa, lot 6 (DEDUS) | `xent_r` 0,50–0,80 ms (azi `xent_o16` 1,25) → **−0,45…−0,75 ms pe pas** față de `-o16` | 40 % |
| R6 | placa | aceleași numere ca `-o16` (pierderi, norme) | 90 % |

Regula de citire (scrisă acum): dacă R1 arată registre vărsate → `xent_r` nu se leagă (variantă: 512 fire pe rând, 32 de valori pe fir,
plan nou); dacă R3 pică → oprit. Pe placă: dacă R5 > −0,25 ms → rămâne doar opțiune; altfel devine implicit împreună cu capul f16.

## 31. Rezultat F4f (sesiunea 338, 2 dec 2026, ~14:50–17:00, în cloud, fără placă)

Planul și R1–R6 (§30) urcate înainte de cod (`1b14bc1`). Unealta NAK 25.0.7 refăcută în cloud (~12 min). Modulele noi (doar adăugare):
`nvidia_ga104::xent_r` (programul, `cbuf` cu verificarea v ≤ 16 384), `nvidia_ga104::v10_xent_r` (`finish`, `RKind`),
`StepProfile::with_v10_xent_r`, `gpu_sim::cmdproc::xent_r_on_cpu` (+ `XENT_R_MAX_V`). Teste T351 în
`crates/nvidia-ga104/tests/sim_c168_v10_f4f.rs` și `sim_c168_p3_treapta_pe_lansare.rs`.

| # | Rezultat | Stare |
|---|---|---|
| **R1** | `xent`, `xent_h16`, `xent_o16` recompilate = aceleași sume SHA-256; `xent_r` (SHA-256 `24365753…`) **fără** `ldl` / `stl`, dar **199 de registre** (prezis ≤ 128) | **RATAT** (registrele) |
| **R2** | 64 de citiri globale pe fir (+ ținta + logit-ul țintei), fără ramuri între ele; pe element aceleași operații ca `xent_o16` (`fadd` z − m, `fmul` cu log₂e, `mufu.ex2`, suma, `fmul` cu 1/s și cu scala, `f2f.f16.f32.re`); deosebirea: NAK calculează `exp(z − m)` **o dată** și îl păstrează pentru scriere (în `xent_o16` de două ori, din aceeași valoare → aceeași valoare) | **CONFIRMAT** |
| **R3** (SIMULARE) | = `xent_o16` bit cu bit pe 6 × 16 384, 8 × 1 000 (scala 1/16 384, 4 592 subnormale f16), 5 × 301 cu țintă în afară (NaN), 4 × 300, 1 × 37; grila scurtă = doar rândurile lansate; 16 385 → refuz la lansator și în model, nimic scris | **CONFIRMAT** |
| **R4** | lot 2 / 6: 425 lansări (cu F3d 412) = F4e; **2 octeți** schimbați (program + registre, QMD-ul `eroarea`), cbuf neatins, treptele SM păstrate, profilul `xent_o16` → `xent_r`; modelul mic, 5 pași = F4e **bit cu bit**, `xent_r` 5 / 5, `xent_o16` 0; 8 refuzuri, zona neatinsă | **CONFIRMAT** |
| R5, R6 | placa | NOT TESTED |

Ce a ieșit altfel decât credeam:
- **Două abateri de la sursa din plan, găsite în listare înainte de orice test:** (1) cu o ramură în jurul fiecărei citiri („k ≥ v →
  nu se citește”), NAK așteaptă fiecare citire înainte de următoarea (64 de citiri una după alta); (2) cu alegerea valorii imediat după
  citire, la fel. Sursa finală citește toate cele 64 de valori fără ramuri (indicele trecut de capătul rândului e adus la v − 1, o
  valoare din același rând, citită din nou) și le înlocuiește abia la maxim (−max) și la sumă (0,0): max(m, −max) = m și s + 0,0 = s
  exact → aceiași biți ca „sărit”. Așa NAK lasă până la 5 citiri în zbor pe warp (are 6 tabele de așteptare).
- **R1 ratat (199 de registre):** 64 de valori + cele 64 de `exp` păstrate pentru scriere. Un singur bloc de 256 de fire pe SM (8 warp-uri):
  citirea și calculul unui rând nu se mai suprapun cu ale altui bloc. Pentru R5 asta e riscul principal (DEDUS): dacă pe placă
  câștigul e sub 0,25 ms, următorul pas ar fi 512 fire pe rând × 32 de valori (plan nou).
- **Limita SIMULĂRII:** modelul `xent_r_on_cpu` e modelul lui `xent_o16` + refuzul rândului lung; R3 / R4 verifică drumul (QMD, cbuf,
  registre, lista, refuzurile), **nu** codul din registre. Biții programului real se văd doar pe placă (R6).

**Ce e nou pentru placă (când va fi):** `xent_r` (nerulat pe placă), peste `-o16`. Nota pentru OS:
`integration/cyber-universe/C-168_V10_F4f_xent-r.md` (rândul `--pas-v10-cap-r`, martorul `-o16`).

## 32. F3e — `opt_step_h16_v2`: căutarea în tabel o dată pe warp, nu 13 citiri una după alta: planul + predicțiile (scrise ÎNAINTE de cod, sesiunea 343, 3 dec 2026, ~02:30)

**De ce:** pe placă (os-553, §28) `opt_step_h16` a costat cât copiile pe care le înlocuia (5 283 µs față de `opt_step` 4 820 + 13
`f16_copy` 462). Scrierea celor 2 B f16 pe parametru copiat ar costa ~119 µs (CALCUL); restul de ~344 µs e, după listare (§19), bucla
tabelului: fiecare fir citește intrările una după alta (`ld.global.constant.b128`, apoi așteaptă rezultatul înaintea comparației,
până la 13 ori pe fir) — DEDUS. Regula din nota F3d (> 0,3 ms) a cerut „tabel pe blocuri sau F3d renunțat”.

**Ce schimbăm (doar adăugare, F3e):** aceeași sursă `tools/nak/opt_step.comp`, cu `-DH16 -DWARP` → programul **`opt_step_h16_v2`**
(aceeași unealtă întâi, Mesa 25.0.7, ca aritmetica AdamW să rămână a lui `opt_step`). Aceleași constante (tabelul la 0x78, `nr` la
0x80), același tabel de 16 B pe intrare. În loc de buclă: **la începutul programului**, înaintea lui `i < n` (toate cele 32 de fire
ale warp-ului sunt încă vii), firul cu numărul `k` din warp (k < nr) citește **o singură** intrare, `tab[k]`; fiecare fir spune dacă
intrarea lui conține începutul warp-ului (`lo ≤ i0 < hi`, i0 = i − k); `subgroupBallot` + cel mai mic bit → intrarea bună, adusă la
toate firele cu 4 `subgroupShuffle`. Apoi pasul AdamW neschimbat; la sfârșit, dacă `lo ≤ i < hi`, aceeași scriere f16. O citire a
tabelului pe fir (toate deodată, din aceleași 208 B), fără buclă. Fără `-DWARP` sursa dă exact SPIR-V-ul lui `opt_step_h16`.

**Condiția nouă** (verificată de driver și de model, altfel refuz fără nicio scriere): cel mult **32** de intrări; marginile pe
multipli de 32 (`lo % 32 = 0`, `hi % 32 = 0` sau `hi = n`) — un warp nu atinge două bucăți. La #513 toate marginile sunt pe
multipli de 256 (T335e), deci tabelul F3d trece neschimbat.

**Legarea:** `v10_opt::finish_v2` = `finish` cu programul `opt_step_h16_v2` (în QMD se schimbă adresa programului și, dacă NAK dă
alt număr de registre, câmpul registrelor; cbuf-ul și tabelul ca la F3d). Profilul: `StepProfile::with_v10_opt_v2` (numele
`opt_step_h16_v2`). Modulele noi: `nvidia_ga104::opt_step_h16_v2`, `gpu_sim::cmdproc::opt_step_h16_v2_on_cpu` (modelul urmează
algoritmul: citirea pe fir, votul pe warp, intrarea aleasă).

| # | Unde | Ce | Sigur |
|---|---|---|---|
| Z1 | listare NAK 25.0.7 | `opt_step`, `opt_step_h16` recompilate = aceleași SHA-256; partea AdamW a lui `_v2` = cele 20 de operații ale lui `opt_step`, aceeași ordine, nicio fuziune nouă | 85 % |
| Z2 | listare | **nicio buclă** (niciun salt înapoi); exact o citire `b128` a tabelului pe fir, un `vote` (ballot), ≤ 4 `shfl`; ≤ 24 registre; 0 `ldl` / `stl` | 60 % |
| Z3 | SIMULARE | pe seturile T335 cu margini pe 32: w, m, v și umbra = `opt_step_h16` **bit cu bit** (deci = `opt_step` + `f16_copy`); golurile neatinse; `nr = 0` = `opt_step` | 95 % |
| Z4 | refuzuri | cele ale lui `opt_step_h16` + 33 de intrări + `lo` / `hi` care nu sunt pe 32 (și `hi ≠ n`) → eroare, nimic scris (driver și model) | 90 % |
| Z5 | CALCUL, #513 lot 2 / 6 | tabelul F3d trece condiția; zona `finish_v2` = zona `finish` (F3d) cu excepția adresei programului (+ registrele, dacă diferă); 412 / 413 lansări, ca F3d | 90 % |
| Z6 | SIMULARE, modelul mic 5 pași | = F3d (deci = F3b) **bit cu bit**, cu și fără cap; dacă marginile modelului mic nu sunt pe 32, refuz (atunci Z6 = refuzul + un model mic aliniat) | 80 % |
| Z7 | placa, `opt:pas` (DEDUS) | `opt_step_h16_v2` ≤ `opt_step` + 0,18 ms (≤ ~5 000 µs, azi 5 283); pasul față de martorul `--pas-v10` în aceeași pornire: **net −0,25…−0,35 ms** | 35 % |
| Z8 | placa | aceleași pierderi și norme ca martorul (10 pași) | 85 % |

Regula de citire (scrisă acum): dacă Z1 pică, F3e se oprește (alt compilator = altă aritmetică). Dacă pe placă `opt_step_h16_v2`
iese tot peste `opt_step` + 0,3 ms, cauza nu e bucla → **F3d / F3e renunțate** (copiile rămân în pas, cum sunt azi în implicit).

## 33. Rezultat F3e (sesiunea 343, 3 dec 2026, ~02:13–03:30, în cloud, fără placă)

Planul și Z1–Z8 (§32) urcate înainte de cod (`aa61162`). Unealta NAK 25.0.7 refăcută în cloud (~20 min). `sh tools/nak/build.sh
opt_step_h16_v2` → SHA-256 `b34af779ecced52f…f7b8e4`, 149 instrucțiuni (v1: 167, `opt_step`: 61).

| # | Rezultat | Stare |
|---|---|---|
| **Z1** | `opt_step` (`8e15a8b6…`) și `opt_step_h16` (`8783091a…`) recompilate = aceleași sume; partea AdamW a lui `_v2` = cele 20 de operații ale lui `opt_step` (`fmul` / `fadd` FTZ, `mufu.sqrt`, 2 × `mufu.rcp`), aceeași ordine, aceleași constante (doar alte numere de registre) | **CONFIRMAT** (CALCUL) |
| **Z2** | niciun salt înapoi (fără buclă); o citire `ld.global.constant.b128` a tabelului pe fir, **înaintea** citirilor AdamW; un `vote.any` (ballot în registru uniform) + `brev` / `flo` (cel mai mic bit) + 4 `shfl.idx`; **19 registre** (= `opt_step`, deci QMD-ul nu-și schimbă registrele); 0 `ldl` / `stl` | **CONFIRMAT** (CALCUL) |
| **Z3** (T356a/b/d) | v2 = v1 bit cu bit: w, m, v și fiecare octet al zonei copiilor (inclusiv golurile) — AdamW pe bucățile T335a, `hi = n` nemultiplu de 32, SGD, grilă scurtă (3 blocuri peste n = 1 000), 32 de intrări, tabel gol; fiecare warp își ia bucata lui | **CONFIRMAT** (SIMULARE) |
| **Z4** (T356c) | 33 de intrări, `lo` pe 16, `hi` pe 8 (≠ n), două bucăți în același warp, tabel nesortat → `fits` refuză și modelul nu scrie nimic | **CONFIRMAT** |
| **Z5** (T356 Z5) | #513 lot 2 / 6, cu și fără cap: marginile pe 256, tabelul F3d trece v2; zona `finish_v2` = zona `finish` cu **1 octet** diferit (adresa programului în QMD-ul `opt:pas`); aceleași liste (412 / 413 lansări, 13 la pornire), treptele SM păstrate; profilul numește `opt_step_h16_v2` | **CONFIRMAT** (CALCUL) |
| **Z6** (T356 Z6) | modelul mic, 5 pași: F3e = F3b **bit cu bit** (pierderi, gradientul pasului 1, greutățile), cu și fără cap; `opt_step_h16_v2` 5 / 5, `opt_step_h16` 0; marginile modelului mic trec condiția pe 32 | **CONFIRMAT** (SIMULARE) |
| Z7, Z8 | placa | NOT TESTED |

Ce a ieșit altfel decât credeam: nimic în listare; registrele au rămas 19 (prezis ≤ 24), deci `finish_v2` schimbă doar adresa
programului. Martorul negativ: un model „intrarea primului fir pentru toate warp-urile” pică 3 din cele 4 teste T356 (verificat și
apoi scos). **Limita SIMULĂRII:** modelul urmează algoritmul (citirea pe fir, votul, intrarea aleasă), dar nu execută codul din
registre; votul și schimbul între fire pe placă se văd doar în rândul `--pas-v10-opt2` (Z8: aceleași pierderi = copiile f16 corecte).

**Ce e nou pentru placă (când va fi):** programul `opt_step_h16_v2` (nerulat), prin rândul `--pas-v10-opt2`. Nota pentru OS:
`integration/cyber-universe/C-168_V10_F3e_opt-h16-v2.md`.

## 34. Rezultat F4f pe placă (os-557, sesiunea 346, 3 dec 2026 ~10:15): aceleași numere, −0,37…−0,42 ms pe pas → implicit

Patru rânduri, două porniri (`ciclu-auto-20261203-0845 / -0900` și `-0934 / -1005`; OS `63948a3`; lot 6, datele reale): martor
`--pas-v10` (capul f16 implicit), `--pas-v10-cap-r`, martor, `--pas-v10-cap-r`. Socoteala: T361 (`calc_c157_os557.rs`); nota
`docs/C-157_OS557.md`.

| # | Rezultat | Stare |
|---|---|---|
| **R6** | aceleași 10 pierderi și norme pe toate cele 4 rânduri (1,0107 … 1,9418 / 2,1885 … 2,8721), „ACELEAȘI NUMERE” față de S141 | **CONFIRMAT** (MĂSURAT) |
| **R5** (programul) | `xent_r` **887 µs** pe ambele porniri (`xent_o16` 1 254 / 1 256) — prezis 0,50–0,80 ms | **RATAT** (mai lent, cu ~0,09 ms) |
| **R5** (pasul) | medianele: 105 224 / 105 158 față de 105 510 / 105 711 → **−0,42 ms** în medie (−0,29 / −0,55 pe perechi); în profil exact −0,37 ms, restul programelor ±30 µs | **RATAT** (sub banda −0,45…−0,75), **peste pragul de 0,25** |

Ce a ieșit altfel (DEDUS, CALCUL în T361): `xent_o16` mergea la ~561 GB/s cu trei citiri; `xent_r` merge la **~340 GB/s** cu una —
dacă ar fi ținut viteza lui `xent_o16` ar fi luat ~0,54 ms (în bandă). Banda presupunea aceeași viteză a memoriei; cele 199 de
registre lasă un singur bloc pe SM (64 de rânduri unul după altul pe fiecare SM, ~13,9 µs fiecare), deci citirile unui rând nu se
suprapun cu calculul și scrierea altuia — exact riscul scris în §31.

**Hotărârea, după regula din §30:** câștigul trece de 0,25 ms → `xent_r` **devine implicit** împreună cu capul f16 (`--pas-v10` aduce
`-cap -x16 -o16 -r`); `--pas-v10-cap-o16` rămâne martorul. Pasul următor posibil (plan + predicții întâi, nimic scris încă): `xent_r`
cu **două blocuri pe SM** (≤ 128 de registre: `exp` recalculat la scriere în loc de păstrat, sau 512 fire × 32 de valori), țintă
~0,54–0,65 ms, încă −0,25…−0,35 ms pe pas, aceiași biți.

## 35. Rezultat F3e pe placă (os-561, sesiunea 347, 3 dec 2026 ~11:30): aceleași numere, −0,30 ms în profil → implicit

Rândurile: `ciclu-auto-20261203-0934` (martor `--pas-v10`) / `-0950` (`--pas-v10-opt2`) / `-1005` (`-cap-r`), aceeași pornire, OS
`63948a3`; `-1111` (`-cap-r -opt2`, OS `e5c06d4`, altă pornire). Lot 6, datele reale. Socoteala: T362 (`calc_c157_os561_opt2.rs`);
nota `docs/C-157_OS561_OPT2.md`.

| # | Rezultat | Stare |
|---|---|---|
| **Z7** (programul) | `opt_step_h16_v2` **4 953 µs** pe ambele porniri (≤ `opt_step` 4 788 + 180 = 4 968; v1 în os-553: 5 283) | **CONFIRMAT** (la limită) |
| **Z7** (pasul) | în profil −0,29…−0,30 ms pe fiecare pereche (`opt_step` + 13 `f16_copy` → `_v2`); medianele −0,36 ms în aceeași pornire, −0,50 ms față de `-cap-r` din alte porniri; 432 → 419 lansări | **CONFIRMAT** |
| **Z8** | aceleași 10 pierderi și norme pe toate rândurile, „ACELEAȘI NUMERE” față de S141 — votul și schimbul între fire scriu umbra corect pe placă | **CONFIRMAT** (MĂSURAT) |

Ce a ieșit altfel: nimic important. Cauza bănuită în §32 (bucla tabelului) era cea bună: votul a scos 330 µs; ce rămâne peste `opt_step`
(165 µs) ≈ scrierea umbrei (~119 µs CALCUL) + ~46 µs. Copiile o dată la pornire costă ~12,7 ms (o singură dată).

**Hotărârea (regula din §30, folosită la `xent_r`):** câștig > 0,25 ms cu aceleași numere → `-opt2` **devine implicit**: `--pas-v10` =
`-cap -x16 -o16 -r -opt2`. Pasul pe 16 biți: ~104,7 ms = 29 342 simb/s.

## 36. F4g — `xent_r2`: același rând în registre, dar `exp` recalculat la scriere → două blocuri pe SM: planul + predicțiile (scrise ÎNAINTE de cod, sesiunea 347, 3 dec 2026, ~11:20)

**De ce (§31, §34):** `xent_r` a ieșit la 199 de registre pentru că NAK păstrează cele 64 de `exp(z − m)` din trecerea sumei până la
scriere. Cu 199 de registre încape un singur bloc de 256 de fire pe SM, iar pe placă memoria a mers la ~340 GB/s (`xent_o16`, trei
citiri, ~561 GB/s). La ~561 GB/s o citire ar lua ~0,54 ms (T361).

**Ce schimbăm (doar adăugare, F4g):** `tools/nak/xent.comp` cu `-DH16 -DO16 -DR64 -DRX` → programul **`xent_r2`**. Singura deosebire
față de `xent_r`: după `block_max`, firul 0 scrie maximul și într-o celulă separată a memoriei comune (`mrow`); după `block_sum`
(care are deja bariera lui) **trecerea de scriere citește maximul din `mrow`**, nu din registrul `m`. Compilatorul nu poate dovedi că
cele două sunt egale, deci nu mai poate refolosi `exp`-urile din trecerea sumei: le recalculează (exact cum face `xent_o16`) din
aceeași valoare `z[j]` și **același** m (aceiași biți, citiți din memorie) → aceleași operații pe element → **aceiași biți** ca `xent_r` /
`xent_o16`. Fără `-DRX` SPIR-V-ul lui `xent_r` (și al celorlalte trei) rămâne același. Costul în plus: 64 de `mufu.ex2` + 64 `fadd` +
64 `fmul` pe fir (~50 M `exp` pe pas la lot 6 ≈ 0,03 ms la viteza MUFU a plăcii — CALCUL), plus o citire din memoria comună.

**Legarea:** ca F4f — în QMD-ul `eroarea` doar adresa programului și registrele (și, dacă trece de o treaptă, memoria comună: 36 B față
de 32 B, aceeași treaptă). Modulele noi: `nvidia_ga104::xent_r2`, `v10_xent_r2::finish` (după `v10_xent_r::finish` sau direct după
`v10_xent_o16::finish`), `StepProfile::with_v10_xent_r2`, `gpu_sim::cmdproc::xent_r2_on_cpu` (= modelul lui `xent_r`). Opțiunea
propusă pentru OS: `--pas-v10-cap-r2` (în locul lui `-r`, niciodată împreună).

| # | Unde | Ce | Sigur |
|---|---|---|---|
| G1 | CALCUL (NAK 25.0.7) | `xent`, `xent_h16`, `xent_o16`, `xent_r` recompilate = aceleași SHA-256; `xent_r2` **≤ 128 registre** (deci 2 blocuri de 256 pe SM), 0 `ldl` / `stl` | 60 % |
| G2 | CALCUL (listarea) | 64 de citiri globale pe fir, fără ramuri între ele (ca `xent_r`); **2 × 64 `mufu.ex2`** (suma și scrierea), pe element aceleași operații ca `xent_o16`; o citire `lds` a lui `mrow` înaintea scrierii | 75 % |
| G3 | SIMULARE | `xent_r2` = `xent_r` = `xent_o16` **bit cu bit** pe seturile T351 (6 × 16 384, 8 × 1 000 cu scala 1/16 384, 5 × 301 cu țintă în afară, 4 × 300, 1 × 37); v > 16 384 → refuz | 90 % |
| G4 | CALCUL + SIMULARE | #513 lot 2 / 6: zona = zona F4f cu cel mult 3 octeți schimbați în QMD-ul `eroarea` (program, registre, eventual memoria comună); aceleași liste (432 / cu `-opt2` 419); modelul mic 5 pași = F4f bit cu bit | 85 % |
| G5 | placa, lot 6 (DEDUS) | `xent_r2` **0,54–0,70 ms** (azi `xent_r` 0,887) → pasul **−0,19…−0,35 ms** față de `-cap-r` | 40 % |
| G6 | placa | aceleași pierderi și norme ca `-cap-r` (10 pași) | 90 % |

Regula de citire (scrisă acum): dacă G1 dă tot > 128 de registre → `xent_r2` nu se leagă; varianta următoare ar fi 512 fire × 32 de
valori pe rând (plan nou). Dacă G3 pică → oprit. Pe placă: câștig > 0,25 ms față de `-cap-r` cu aceleași numere → implicit în locul lui
`-r`; între 0,1 și 0,25 → doar opțiune; sub 0,1 → renunțat (cauza nu era numărul de blocuri pe SM).

## 37. Rezultat F4g la listare (sesiunea 347, 3 dec 2026, ~11:25): `exp` recalculat, dar tot 199 de registre → F4g nu se leagă; cauza adevărată

Unealta NAK 25.0.7 refăcută în cloud (~15 min). `xent`, `xent_h16`, `xent_o16`, `xent_r` recompilate = **aceleași sume** (G1, partea
întâi: CONFIRMAT). `xent_r2` (SHA-256 `8c600aa0…377c`): **128 de `mufu.exp2`** (`xent_r`: 64) — compilatorul chiar recalculează `exp` la
scriere (G2: CONFIRMAT) —, dar tot **199 de registre** (G1: **RATAT**). După regula din §36, `xent_r2` nu se leagă (programul nu intră în
repo; sursa `-DRX` rămâne, fără efect asupra celorlalte).

**Cauza adevărată (CALCUL, citit în listare):** registrele nu le țin `exp`-urile, ci **condiția „k < v” a fiecăreia din cele 64 de
valori**: NAK calculează o dată indicii k = t + 256·j (64 de registre, folosiți la citire și la comparația cu ținta) și păstrează și
rezultatele comparației ca măști 0 / −1 (`sel !p rZ 0xffffffff`: 58 în `xent_r`, 118 în `xent_r2`), refolosite în maxim, sumă și
scriere. 64 valori + 64 indici + măștile ≈ 199. Explicația din §31 („64 de valori + 64 de `exp`”) era deci greșită pe jumătate. Și
varianta „512 fire × 32 de valori” din §31 / §36 ar avea aceeași problemă (indici și măști pentru fiecare valoare).

## 38. F4h — `xent_r3`: calea fără măști pentru rândurile pline (v = 16 384), bucla `xent_o16` pentru rest: planul + predicțiile (scrise ÎNAINTE de cod, sesiunea 347, ~11:30)

**Ce schimbăm (doar adăugare):** `tools/nak/xent.comp` cu `-DH16 -DO16 -DR64 -DRX -DRFULL` → **`xent_r3`**. Programul alege o dată, pe
`v` (același pentru toate firele, deci fără divergență): dacă **v = 16 384** (rândul umple exact 64 × 256; cazul #513), calea din
registre **fără nicio condiție pe element**: adresele = baza rândului + 1 024·j (deplasări constante în instrucțiunea de citire, fără
indici păstrați), maximul și suma peste toate cele 64 de valori, ținta comparată ca `tgt − t == 256·j` (o constantă), maximul recitit
din `mrow` la scriere (ca F4g, ca `exp` să nu fie păstrat). Altfel (v < 16 384): **bucla lui `xent_o16`** (trei citiri), neschimbată.
Aceiași biți pe ambele căi: calea plină e `xent_r` fără măștile care la v = 16 384 sunt toate „adevărat” (max(m, z) și s + e în aceeași
ordine), iar bucla e chiar `xent_o16`, egal bit cu bit cu `xent_r` (T351).

| # | Unde | Ce | Sigur |
|---|---|---|---|
| H1 | CALCUL (NAK 25.0.7) | cele patru vechi + `xent_r2` neschimbate; `xent_r3` **≤ 128 registre** (2 blocuri de 256 pe SM; ≤ 80 → 3), 0 `ldl` / `stl` | 55 % |
| H2 | CALCUL (listarea) | pe calea plină: 64 de citiri cu deplasări constante față de o singură adresă, fără `sel` de măști, 128 `mufu.exp2`; bucla = cea din `xent_o16` | 65 % |
| H3 | SIMULARE | `xent_r3` = `xent_r` = `xent_o16` **bit cu bit** pe seturile T351 (6 × 16 384 pe calea plină; 8 × 1 000, 5 × 301 cu țintă în afară, 4 × 300, 1 × 37 pe buclă); v > 16 384 → refuz | 90 % |
| H4 | CALCUL + SIMULARE | #513 lot 2 / 6: zona = zona F4f cu 2 octeți schimbați (program + registre în QMD-ul `eroarea`); aceleași liste; modelul mic 5 pași = F4f bit cu bit (acolo v < 16 384 → bucla) | 85 % |
| H5 | placa, lot 6 (DEDUS) | `xent_r3` **0,54–0,70 ms** (azi `xent_r` 0,887) → pasul **−0,19…−0,35 ms** față de `-cap-r` | 40 % |
| H6 | placa | aceleași pierderi și norme ca `-cap-r` (10 pași) | 90 % |

Regula de citire (scrisă acum): H1 > 128 de registre → F4h oprit (pe `eroarea` nu mai merg mai departe fără o idee nouă; câștigul
posibil e mic, ~0,3 ms din 104,7). H3 pică → oprit. Pe placă: câștig > 0,25 ms față de `-cap-r` → implicit în locul lui `-r`; 0,1–0,25 →
opțiune; sub 0,1 → renunțat.

## 39. Rezultat F4h (sesiunea 347, 3 dec 2026, ~11:35–12:10, în cloud, fără placă)

Planul și H1–H6 (§38) urcate înainte de cod (`a7dab5f`). Modulele noi (doar adăugare): `nvidia_ga104::xent_r3` (programul, `cbuf` cu
verificarea v ≤ 16 384), `nvidia_ga104::v10_xent_r3` (`finish`, `R3Kind`), `StepProfile::with_v10_xent_r3`,
`gpu_sim::cmdproc::{xent_r3_on_cpu, XENT_R3_NEEDS}`. `v10_xent_r::finish` își păstrează interfața; verificările și rescrierea au trecut
într-o funcție comună (`move_eroarea`, vizibilă doar în crate). Teste T363: `sim_c168_v10_f4h.rs` și `sim_c168_p3_treapta_pe_lansare.rs`.

| # | Rezultat | Stare |
|---|---|---|
| **H1** | `xent`, `xent_h16`, `xent_o16`, `xent_r` (și `xent_r2`) recompilate = aceleași sume; `xent_r3` (SHA-256 `ae0cc0db…9d76`, 27 040 B) **79 de registre** (`xent_r`: 199) → **3 blocuri de 256 pe SM**; 0 `ldl` / `stl` | **CONFIRMAT** |
| **H2** | calea plină: 64 de citiri `[r10..12 + 0x400·j]` dintr-o singură adresă, **nicio mască** (`sel … 0xffffffff`: 0; `xent_r`: 58), 128 `mufu.exp2`; bucla `xent_o16` pentru v < 16 384 (3 citiri în bucle) | **CONFIRMAT** |
| **H3** (SIMULARE) | `xent_r3` = `xent_r` = `xent_o16` bit cu bit: 6 × 16 384 și 3 × 16 384 cu țintă în afară (calea plină), 8 × 1 000 (scala 1/16 384, 4 592 subnormale), 5 × 301 (NaN), 4 × 300, 1 × 37, 2 × 16 383 (bucla); grila scurtă = doar rândurile lansate; 16 385 → refuz, nimic scris | **CONFIRMAT** |
| **H4** | #513 lot 2 / 6: 425 lansări (cu F3d 412) = F4f; față de zona F4f **2 octeți** (program + registre în QMD-ul `eroarea`), treptele SM păstrate, profilul `xent_o16` → `xent_r3`; modelul mic, 5 pași = F4f bit cu bit (`xent_r3` 5 / 5, `xent_r` și `xent_o16` 0); 6 refuzuri, zona neatinsă (și „după F4f” — F4h îl înlocuiește, nu vine după) | **CONFIRMAT** |
| H5, H6 | placa | NOT TESTED |

**Limita SIMULĂRII:** modelul `xent_r3_on_cpu` urmează rezultatul (= `xent_o16`), nu registrele; H3 / H4 verifică drumul (QMD, cbuf,
registre, lista, refuzurile). Biții și timpul programului real se văd doar pe placă (H5, H6). **Ce e nou pentru placă (când va fi):**
programul `xent_r3` (nerulat). Nota pentru OS: `integration/cyber-universe/C-168_V10_F4h_xent-r3.md`.

## 40. Rezultat F4h pe placă (os-566 rândul c, sesiunea 352, 3 dec 2026 ~21:30): aceleași numere, −0,314 ms → implicit

Ciclurile `ciclu-auto-20261203-1859 / -1915 / -1931` (martor `--pas-v10` cu `-r` / `--pas-v10-cap-r3` / martor). `xent_r3` **576 µs**
față de `xent_r` 890 µs (H5 program **CONFIRMAT**, banda 0,54–0,70); pasul: programul singur −0,314 ms (H5 pas **CONFIRMAT**, banda
−0,19…−0,35), medianele 104,368 față de 104,903 / 105,056 (9 pași, oprire 0x20 la 52 °C după pasul 9); aceleași 10 pierderi și norme
(H6 **CONFIRMAT**); 419 lansări. **Hotărârea (regula §38):** > 0,25 ms → `xent_r3` **implicit în locul lui `xent_r`** sub `--pas-v10`.
Socoteala T370, nota `docs/C-157_OS567.md`, pentru OS `integration/cyber-universe/C-157_OS567_r3-dy.md`. Cu asta `eroarea` a coborât
de la 1 255 µs (os-553) la 576 µs; pe calea f16 nu mai deschid altă treaptă pentru ea.
