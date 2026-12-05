# C-180 pasul 1 — proba ritmului cu sume în f16 (`d3h` / `d3p`): planul și predicțiile

Sesiunea Cyber-GPU 378, 5 dec 2026, în cloud, fără placă. **Scris înainte de cod.** Răspunde comenzii C-180 (Adrian, 5 dec 07:53):
„deblocarea = NU, definitiv; DA pentru verdictul (2) din `C-178_TENSOR_RATE.md`: întâi proba de măsurare `d3h`, în afara pasului;
dacă arată câștig, treptele cu suma în f16 în pas, fiecare cu martor și cu poarta Kronos”.

## 1. Ce știm și ce nu
- MĂSURAT (os-523): `mm_tc_d3_noldg` (bucla lui `mm_tc_v9n_nt` cu doar `ldsm` + `hmma` + bariera rămase la rulare), forma qkv-513
  la lot 6 (m 6144, n 2304, k 768) = **0,539 ms = 40,3 TFLOP/s**, ~86–93 % din vârful public pentru f16 cu sume f32 (43,5, DEDUS).
- Foaia publică NVIDIA (GA102/GA104, DEDUS, nemăsurat de noi): 3070 Ti dă **87,0 TFLOP/s cu sume f16** față de 43,5 cu sume f32.
  Aceeași instrucțiune publică PTX `mma.sync.m16n8k16` (SASS `hmma.16816.f16` în loc de `.f32`). Niciun registru, niciun firmware.
- NU știm: dacă placa noastră chiar dă ritmul dublu cu sume f16 (de asta proba), cât costă „promovarea” (suma f16 doar pe o felie
  scurtă, apoi adunată într-un acumulator f32 — ce am folosi în pas) și dacă `ldsm` + bariera devin plafonul la ritm dublu.

## 2. Proba: două programe noi din aceeași sursă ca `d3` (doar timp)
Din `tools/nak/mm_tc_v9.comp` cu `-DV9N -DOPB_T -DDIAG_NOLDG` (= `mm_tc_d3_noldg`, martorul), plus **un** comutator nou:

| Program | Comutator | Bucla K (la rulare) | Rezultatul |
|---|---|---|---|
| `mm_tc_d3_noldg` (martorul, neschimbat) | — | 16 `ldsm` + 32 `hmma.16816.f32` + bariera | f32, ca `mm_tc` pe operanzii repetați |
| `mm_tc_d3h` | `-DACC16` | aceleași 16 `ldsm` + 32 `hmma.16816.f16` + bariera; cele 16 acumulatoare ținute în f16 pe toată lungimea K | f16 → f32 doar la scriere |
| `mm_tc_d3p` | `-DACC16P` | aceleași `ldsm`; la fiecare acumulator: 2 `hmma.f16` pornite de la 0 (o felie K de 32), apoi convertit și adunat în acumulatorul f32 | f32 |

Toate: aceeași grilă, același bloc (128 de fire), aceeași memorie comună (30 720 B), același cbuf, aceeași QMD ca `d3`
(`mm_tc_v9::fits` cu `V9N_NT`). Citesc și scriu **doar** în A, B, C. Programul obișnuit și cele trei `d*` vechi ies **octet cu
octet** ca azi (SHA-256 verificat la recompilare). Rezultatul nu e al lui `mm_tc`: toate calculează produsul primei felii K repetate
(`mm_tc_diag::tiled_operands`), `d3h` cu sume f16 (deci alți biți), `d3p` cu sume f16 pe felii de 32.

**Verificarea că bucla a rulat** (altfel timpul nu înseamnă nimic): ordinea exactă de rotunjire a circuitelor la suma f16 nu e
documentată, deci **nu se judecă biții**, ci o margine scrisă acum: |C − R| ≤ τ, cu R = produsul în f64 pe operanzii repetați
rotunjiți la f16 și τ = 2⁻⁹ · Σ|termeni| + 2⁻¹⁴ (`d3h`, 24 de felii × 2 `hmma` adunate în f16) și τ = 2⁻¹⁰ · Σ|termeni| + 2⁻¹⁴
(`d3p`). Operanzii probei: valori mici (|a|, |b| ≤ 1, ca în os-523), deci fără depășire (|C| ≤ 768 ≪ 65 504). O buclă oprită
la jumătate ar da ~R/2, adică mult peste τ.

## 3. Predicțiile (scrise înainte de cod; procentele = cât de sigur sunt)
| # | Ce | Prezis | Sigur |
|---|---|---|---|
| H0 | CALCUL pe listare: `d3h` = aceleași 16 `ldsm` + 32 `hmma.16816.f16` (zero `.f32`) + bariera în buclă, registre ≤ 160; `d3p` = 32 `hmma.f16` + conversii + 64 de adunări f32 pe felie; aceleași blocuri pe SM ca `d3` la 64 și 100 KiB; programele vechi = aceleași sume | 80 % |
| H1 | placa: ambele rulează fără eroare / blocaj, verificarea de mai sus trece | 85 % |
| H2 | **`d3h` ≤ 0,34 ms** (≥ ×1,6 față de `d3` din aceeași pornire, ≥ 64 TFLOP/s): ritmul plin cu sume f16 se aplică plăcii noastre | 65 % |
| H2b | `d3h` în 0,256 … 0,290 ms (75 … 85 TFLOP/s, banda din C-178) | 45 % |
| H3 | `d3p` în 0,30 … 0,42 ms (52 … 72 TFLOP/s): promovarea mănâncă ≤ ~1/3 din câștig | 50 % |

Cum se citește (regula scrisă acum, ca să nu potrivim explicația după cifre):
- **`d3h` ≥ 0,85 × `d3`** (sub ×1,18) → foaia nu se aplică plăcii noastre (sau `ldsm` / bariera sunt plafonul) → **C-180 se
  oprește aici**, cum a cerut Adrian („fără câștig → se oprește acolo”).
- **`d3h` rapid și `d3p` ≤ 0,75 × `d3`** → pasul 2: capul înainte (`mm_tc_v10_nt`, K = 768) cu promovare, ca opțiune oprită
  implicit, cu martor în aceeași pornire și **poarta Kronos** (biții se schimbă). Plan + predicții întâi, cu câștigul socotit pe
  timpul capului din profilul os-588.
- **`d3h` rapid dar `d3p` ≥ 0,9 × `d3`** → promovarea pe felii de 32 costă prea mult; înainte de pas, plan separat (felii mai lungi
  de K = 64 / 128 cu marginea de eroare socotită, sau sumă f16 directă doar pentru logit-uri, K = 768) — tot cu poarta Kronos.
- Diferența 64 / 100 KiB doar ca informație (ocuparea e aceeași la `d3` și la cele noi, verificat la H0).

## 4. Ce e nou pentru placă
Două programe noi (`hmma.16816.f16` = aceeași instrucțiune publică, alt tip de sumă). Nicio scriere în registrele plăcii, niciun
firmware, nicio valoare nouă în QMD. Nimic legat în pas. Doar adăugări în `nvidia_ga104::mm_tc_diag`.

## 5. Rezultatul — H0 (sesiunea 378, CALCUL pe listări + SIMULARE); H1–H3 așteaptă placa
Codul s-a scris după §1–§4 (commit `3b7f004`, predicțiile neschimbate). Unealta NAK 26.3.1 refăcută în cloud; `mm_tc_v9n_nt`,
`mm_tc_d1_l1` și `mm_tc_d3_noldg` recompilate ies **octet cu octet** ca înainte (nicio diferență în `tools/nak/out2/`).

| Program | Registre | Instrucțiuni pe felie (care rulează) | Ce e în buclă | SHA-256 (început) |
|---|---|---|---|---|
| `mm_tc_d3_noldg` (martorul) | 160 | 97 | 32 `hmma.m16n8k16.f32`, 16 `ldsm`, bariera, 18 `mov` | `a540972f…` |
| `mm_tc_d3h` (`-DACC16`) | **128** | 118 | 32 `hmma.m16n8k16.f16`, 16 `ldsm`, bariera, **38 `mov`** (NAK mută o parte din acumulatoarele f16) | `b81c8eaa…` |
| `mm_tc_d3p` (`-DACC16P`) | 160 | 268 | 32 `hmma…f16`, 16 `ldsm`, bariera, **64 `f2f` + 64 `fadd`** (câte o conversie pe valoare, nu două deodată) | `d572e484…` |

- **H0 ✓** (T407a + `mm_tc_diag::tests::c180_programs_and_occupancy`): zero `hmma…f32` în cele două programe noi, aceleași `ldsm`
  și bariera, nicio citire / scriere globală în buclă, 0 memorie locală, aceeași memorie comună (30 720 B); **aceleași blocuri pe SM
  ca `d3`** la 64 și 100 KiB (memoria comună decide; cele 128 de registre ale lui `d3h` nu schimbă ocuparea).
- Observații pe listare (nu schimbă predicțiile, scrise înainte): `d3h` are +20 `mov` pe felie (ieftine față de cele ~512 cicluri
  de circuite tensoriale pe grup de fire și felie la ritm plin, CALCUL); la `d3p` cele 64 de `f2f` pe felie pot fi frâna dacă
  unitatea de conversie e lentă — exact ce măsoară H3. Dacă H3 iese prost, varianta următoare se gândește pe listare (conversii
  două deodată), nu în pas.
- **SIMULARE (T407b):** prin pushbuffer-ul și QMD-ul nostru, la 64 și 100 KiB, 24 de seturi (3 forme, cu / fără bias): rezultatul
  modelului (`gpu_compute::f16sum`, IPOTEZĂ) trece marginea `loop_ran`, jumătate de buclă e prinsă, refuzurile sunt ale lui `d3`.
  T407c: forma probei (qkv-513 la lot 6) încape, aceeași grilă 36 × 48 ca `d3`.
- Nimic n-a rulat pe placă. Nota pentru OS: `integration/cyber-universe/C-180_d3h_proba.md`.

## 6. Rezultatul pe placă — os-601 (sesiunea 386, comparația în `docs/C-180_OS601.md`, T412)
H1 **CONFIRMAT**; H2 **RATAT** (`d3h` 0,357 ms la 100 KiB = 663 ‰, ×1,51; 0,444 ms la 64 KiB = 744 ‰); H2b **RATAT**; H3 **RATAT**
(`d3p` 1 121 / 1 361 ‰, mai lent decât d3: conversiile f16 → f32 costă cât bucla f16). Regula §3: nici oprire, nici pasul 2 →
**plan separat**: proba `--proba-d3q` (promovare o dată la 128 / 256), predicțiile și regula în `docs/C-180_OS601.md` §3.
