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
