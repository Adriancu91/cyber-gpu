# C-178 — limita la jumătate a calculului f16 cu sume f32 pe GeForce Ampere („gpu-unlock”): analiză pe hârtie

Sesiunea Cyber-GPU 371, 5 dec 2026, ~00:15–01:30 (ora României), în cloud, **fără placă**. Doar document + o socoteală (T399,
`crates/nvidia-ga104/tests/calc_c178_tensor_rate.rs`). **Nimic n-a rulat pe placă, nimic nu scrie vreun registru, niciun firmware
descărcat. Codul GPL al proiectului `Zagitta/gpu-unlock` nu a fost citit, copiat sau rulat**; am folosit doar ce scrie în comandă,
titlurile articolelor de presă și foaia publică NVIDIA. Cifrele copiate din jurnale sunt MĂSURATE; socotelile sunt CALCUL; restul
DEDUS, cu încrederea lângă.

## Verdict: **DOAR (2)** — deblocarea NU; suma în f16 da, ca experiment mic, pe trepte, cu poarta lui Kronos

| Întrebarea | Răspuns scurt |
|---|---|
| 1. Cât am câștiga cu ritm dublu f16+f32 | **−2,2 … −4,3 ms pe pas** (din 71,5) = **+3 … +6 %** → ~44 300 … 45 700 simb/s. Mic, fiindcă straturile Linear sunt deja pe int8 (0 câștig acolo). |
| 2. Suma în f16 (ritm plin, fără deblocare) | **Da, doar ca experiment**: câștigul maxim e același plafon (−2,2 … −4,3 ms), realist ~−1 … −2,5 ms; schimbă biții → cere poarta Kronos. Întâi o probă de măsurare, apoi capul înainte (logit-urile). |
| 3. Legal / clean-room | **NU** pentru deblocare: registre nedocumentate (regula noastră: nicio scriere în registre necunoscute), ocolirea protecțiilor microcontrolerului NVIDIA, singura sursă e cod GPL + inginerie inversă. |
| 4. Riscuri pentru placă | putere/căldură mai mari (paza 80/85/70 rămâne), stabilitate nevalidată de NVIDIA, garanția probabil pierdută, reversibilitatea neverificată. |
| 5. Comparația cu Windows | dacă reperul ar fi deblocat: 39 115 → ~48 900 … 58 700 simb/s (+25 … +50 % anunțat) → noi azi 73 … 88 % din el. Comparația corectă rămâne „fabrică față de fabrică”: **109,8 %**. |

## 1. Câte ms ar câștiga Kronos în OS

**Unde e timpul azi** (MĂSURAT, os-588, rândul `-cst` = configurația implicită de acum, ciclul `ciclu-auto-20261204-2339`, lot 6 × 512,
71 690 µs, 494 lansări):

| Fel de calcul | Programe | µs | % din pas | Atins de ritmul f16+f32? |
|---|---|---|---|---|
| f16 cu sume f32 (`hmma.16816.f32`) | atenția: `attn_back_tile0_tc` 5 865, `attn_back_tile_tc16_v4` 5 462, `attn_fwd_tc` 3 148; capul: `mm_tc_v10n_nn_t2` 2 497, `mm_tc_v10_nt` 2 405, `mm_tc_v10_tn` 2 118 | **21 495** | **30,0 %** | da |
| int8 (`imma`) | `mm_s8_v9n_nt_rs` (+ `_geluf`, `_gelu`, `_res`) | **22 425** | **31,3 %** | **nu** (și gpu-unlock spune 0 la INT8) |
| restul (rotunjiri, LayerNorm, Adam, sume, xent…) | memorie, nu circuite tensoriale | ~27 800 | ~39 % | nu |

**Cât de „legate de circuite” sunt programele f16** (CALCUL, T399b). Plafonul practic MĂSURAT de noi: proba `d3` din os-523 (doar
`ldsm` + `hmma` + barieră) = **40,3 TFLOP/s**; vârful public la 1,77 GHz = 43,5 (DEDUS din foaia GA102/GA104). Asta arată că placa
noastră e chiar la ritmul „jumătate” pentru f16+f32 (la ritm plin, d3 ar fi ieșit ~80).
- **Capul** (3 produse × 77,3 GFLOP: 3 072 × 16 384 × 768): 31,0 / 32,1 / 36,5 TFLOP/s = **77–91 % din d3** → aproape tot timpul lor
  e timp de circuite. Cu ritm dublu: −2,0 … −3,3 ms.
- **Atenția** (7 produse × 1,36 GFLOP × 12 straturi = 114 GFLOP în 14,5 ms): **~7,9 TFLOP/s = ~20 % din d3** → frâna e în altă parte
  (softmax, `exp`, memoria comună, barierele). Cu ritm dublu: −0,35 … −1,4 ms.

**Total (T399c): −2,2 … −4,3 ms pe pas** → 71 528 → ~67 200 … 69 300 µs → **~44 300 … 45 700 simb/s (113 … 117 % din Windows)**,
față de 42 948 azi. Încredere 60 % că rezultatul real ar fi în bandă. De ce atât de puțin față de „+25–50 % la antrenare”: acolo e
antrenare bf16 în PyTorch, unde aproape toate înmulțirile sunt pe f16/bf16; la noi cele mai mari sunt deja pe int8, care e de 4 ori
mai rapid decât f16+f32 și nu e limitat.

**Măsurători pe care le avem deja despre plafon:** d3 = 40,3 TFLOP/s (os-523, MĂSURAT); `mm_tc_v7` în pas 18,3 TFLOP/s (os-496);
`mm_tc_v6` 17,2; capul v10 31–37 TFLOP/s (os-588, CALCUL din MĂSURAT). **Nu avem** o măsurătoare cu sume f16 (vezi §2, proba propusă).

## 2. Suma în f16 (ritm plin, fără deblocare) — DA, doar ca experiment

Pe GeForce Ampere, foaia publică NVIDIA dă pentru 3070 Ti **87,0 TFLOP/s cu sume f16** față de **43,5 cu sume f32** (dens; DEDUS,
nemăsurat de noi). E aceeași instrucțiune (`hmma.16816.f16` în loc de `.f32`), documentată public în PTX; nu cere nimic ascuns.

**Ce ar câștiga:** același plafon ca la §1 (−2,2 … −4,3 ms), minus costul de mai jos. Realist **−1 … −2,5 ms** (DEDUS, 50 %).

**Unde se poate și unde nu** (după lungimea sumei K și ce urmează după):

| Produs | K | Sumă f16 directă? |
|---|---|---|
| capul înainte (logit-uri, `mm_tc_v10_nt`) | 768 | **candidatul 1**, cu „promovare” (mai jos); logit-urile merg în softmax → eroarea contează puțin în mărime, dar trebuie măsurată |
| capul dX (`_nn_t2`) | 16 384 | **NU** direct (16 384 de termeni în f16: eroare mare, risc de depășire 65 504) — doar cu promovare |
| capul dW (`_tn`) | 3 072 | doar cu promovare |
| atenția Q·Kᵀ | 64 | posibil, dar câștigul în atenție e mic (frâna nu e acolo) |
| atenția P·V, dS, dQ/dK/dV | 64 … 512 | posibil cu promovare; câștig mic |

**Promovarea** (DEDUS): fiecare `hmma` cu sumă f16 face doar k = 16 termeni, pornind de la 0; rezultatul se adună imediat într-un
acumulator f32 (o conversie + 4 adunări f32 pe fir la fiecare instrucțiune). Eroarea pe bucată ~2⁻¹¹ relativ (cât rotunjirea la f16
a intrărilor pe care o facem deja), fără depășire. Costul: ~1,5 cicluri de adunări f32 la fiecare ~4 cicluri de circuite → încape
în paralel, dar mănâncă din câștig.

**Riscul:** **biții se schimbă** (spre deosebire de v10, care a păstrat aceiași biți). Pierderea și examenul trebuie verificate de
Kronos, ca la pasul pe 8 biți (poarta P-II / oracolul Q3). Fără poarta lui Kronos, nimic nu intră în pas.

**Ordinea propusă (fiecare cu plan + predicții înainte de cod, dacă Adrian spune DA):**
1. **Proba ritmului** (nimic schimbat în pas): `d3` cu sume f16 (`d3h`), alături de `d3` — prezis **75 … 85 TFLOP/s** față de 40,3.
   Doar o instrucțiune publică, niciun registru. Dacă iese ~40 → foaia nu se aplică plăcii noastre și ne oprim.
2. Capul înainte (`mm_tc_v10_nt`) cu promovare, ca opțiune oprită implicit + comparația cu Kronos.
3. Abia apoi capul înapoi.

## 3. Legal și clean-room — **NU** pentru deblocare

- **Regula noastră** (prompt, `RISKS.md`): „nicio scriere în registre GPU necunoscute”. Registrele „speed selector” (SS0/SS1) nu sunt
  documentate de NVIDIA. Simplu: interzis la noi, indiferent cine scrie codul.
- **Secvența de privilegii pe microcontrolerul plăcii** (comanda spune: din cercetarea CMP) = ocolirea unei protecții pusă de NVIDIA
  în firmware. Firmware-ul NVIDIA (pachetul `linux-firmware`) vine cu licența lui, care interzice desfacerea și analiza lui (regula
  noastră 4); o metodă găsită prin inginerie inversă și care ocolește protecția lui e, foarte probabil, împotriva acelei licențe și a
  regulii „respectăm EULA NVIDIA”. În unele țări, ocolirea unei măsuri tehnice de protecție are și reguli de lege separate (nu sunt
  jurist; dacă vreodată contează, întrebați un avocat).
- **Clean-room:** ideile și faptele (o adresă, o valoare) nu sunt protejate de drepturi de autor, dar regula noastră cere o sursă pe
  care o putem cita ca specificație ne-GPL. Aici singura sursă a adreselor și a secvenței e codul GPL + inginerie inversă. Dacă le-am
  rescrie „din descrierea publică”, am rescrie de fapt conținutul operativ al codului GPL → **nu e compatibil cu `CLEAN_ROOM.md`**.
- **Proprietatea codului nostru:** nu e atinsă cât timp nu scriem așa ceva. Dacă l-am scrie, problema n-ar fi licența codului nostru, ci
  cele două puncte de mai sus.
- **Cu driverul nostru** în particular: placa rulează firmware-ul GSP 570.144 (semnat); umblatul la registre privilegiate înainte sau
  sub el poate opri pornirea GSP-ului — un risc în plus pe care nu-l putem testa fără placă.
- **Linia:** citit știrea / descrierea că există = da; măsurat cu instrucțiuni publice (proba `d3h`) = da; **orice scriere a acelor
  registre sau rularea secvenței = nu.**

## 4. Riscuri pentru placă (dacă cineva ar face-o oricum)

- **Căldură / putere:** circuitele tensoriale de 2 ori mai repezi trag mai mult curent. Azi pasul nostru stă la ~71–85 W din 290 W și
  34–50 °C (os-588, tabloul), deci la noi creșterea ar fi mică; paza 80/85/70 °C rămâne neschimbată și ar opri pasul oricum.
- **Stabilitate:** ritmul nu e validat de NVIDIA pentru GeForce; „stabil” e spusul utilizatorilor. Erorile tăcute (un rezultat greșit
  fără oprire) sunt cel mai mare risc pentru antrenare — oracolul nostru le-ar prinde doar la lot 2.
- **Garanție:** probabil pierdută (modificare a stării controlate de firmware).
- **Reversibilitate:** neverificată de noi; descrierea spune că se pierde la oprire, dar secvența de privilegii poate lăsa urme până la
  o oprire de curent completă.

## 5. Efectul asupra comparației cu Windows

- Reperul de azi: Windows + PyTorch bf16 = **39 115 simb/s**, „din fabrică”. Noi: **42 948 = 109,8 %** (os-588).
- Deblocarea e anunțată doar pe Linux. Dacă cineva ar rula PyTorch pe Linux cu ea, +25 … +50 % la antrenare (anunțat, neverificat)
  → **~48 900 … 58 700 simb/s**; noi azi am fi **73 … 88 %** din el; noi cu aceeași deblocare, cel mult ~45 700 = **78 … 93 %**.
- Concluzie: comparația cinstită rămâne **fabrică față de fabrică** (109,8 %). Dacă Adrian vrea o comparație „deblocat față de
  deblocat”, ea ne-ar fi defavorabilă, fiindcă noi am mutat deja greul pe int8.

## Surse

- Foaia publică: NVIDIA Ampere GA102 GPU Architecture Whitepaper V1 (Anexa A; vârfurile f16 cu sume f16 / f32 și int8).
- Măsurătorile noastre: os-523 (`d3`, `docs/C-157_OS523.md`), os-588 (`Cyber-hub/rezultate/os-automat/2026-12-04/ciclu-auto-20261204-2339.txt`).
- Doar ca existență a afirmațiilor (nu citit codul): comanda C-178 din `Cyber-hub/COMENZI.md`; articole de presă despre `gpu-unlock`
  (techspot, wccftech, tweaktown, decembrie 2026).
