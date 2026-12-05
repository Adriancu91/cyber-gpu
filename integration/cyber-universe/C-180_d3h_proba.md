# C-180 pasul 1 — proba ritmului cu sume în f16 (`--proba-d3h`): două programe-martor, doar timp (testat doar în SIMULARE)

Sesiunea Cyber-GPU 378, 5 dec 2026, în cloud, fără placă. Răspunde comenzii C-180 (Adrian, 5 dec 07:53: „întâi proba de măsurare
`d3h`, în afara pasului”). Planul și predicțiile (scrise înainte de cod): `docs/C-180_D3H_PLAN.md`. Testele: T407
(`crates/nvidia-ga104/tests/sim_c180_d3h.rs`) + `mm_tc_diag::tests::c180_*`.

**Ordinea (C-180):** după piesele deja în coadă (os-590 `-pp`, os-593 `-rw`, os-594/595 `-pmax`). E o probă scurtă (câteva secunde
pe placă), nimic în pas.

## Ce e nou în crate (doar adăugări; nimic vechi schimbat)
- `nvidia_ga104::mm_tc_diag`: `D3H`, `D3P` (tipul `mm_tc_v9::Program`, ca `D3_NOLDG`), `C180_BASELINE` (= `D3_NOLDG`),
  `C180_PROGRAMS` (perechi program + fel de sumă), `SumF16`, `f16_sum_model`, `loop_ran(c, a, b, bias, m, n, k, kind)`, `Breach`.
- `gpu_compute::f16sum::{SumF16, f16_sum_model}` (modelul pe procesor, IPOTEZĂ); `gpu_sim::cmdproc::{mm_tc_d3h_on_cpu,
  mm_tc_d3p_on_cpu, MM_TC_D3H_NEEDS}`.
- Programele = `mm_tc_d3_noldg` cu alt fel de sumă pe circuitele tensoriale (`hmma.16816.f16`, instrucțiune publică):
  - `mm_tc_d3h`: acumulatoarele în f16 pe toată bucla K (ritmul plin din foaia NVIDIA);
  - `mm_tc_d3p`: suma f16 doar pe o felie K de 32, apoi convertită și adunată în f32 (ce am folosi în pas).
- Se lansează **exact ca `mm_tc_d3_noldg`**: bloc 128 de fire, grila `C180_BASELINE.grid(&args)`, memoria comună `p.shared()`,
  registrele `p.registers` (**128 la `d3h`**, 160 la `d3p`), același cbuf (`tc::Args::cbuf`), aceeași QMD (64 KiB și 100 KiB).

## Ce cerem OS-ului (când are placa)
1. Opțiunea nouă, oprită implicit: `--proba-d3h`. Forma: **qkv-513 la lot 6** (m 6144, n 2304, k 768, `TB`), ca la os-523.
   În **același ciclu**: `mm_tc_d3_noldg` (martorul), `mm_tc_d3h`, `mm_tc_d3p`, la **@64k și @100k**.
   Rândul propus: `test-placa --tablou-viteza --viteza-1800 --mm-tc-v9 --mm-tc-diag --proba-d3h --mm-tc-64k --mm-tc-100k`
   (sau doar `--proba-d3h`, dacă rulează singură martorul `d3`). **În jurnal: timpul median pe fiecare program și treaptă.**
2. **Operanzii: valori în [0, 1]** (nenegative, de ex. generatorul de la os-523 mutat în [0, 1)) — altfel verificarea de mai jos
   nu poate deosebi o buclă întreagă de una oprită. Timpul nu depinde de valori.
3. **Verificarea că bucla a rulat întreagă** (altfel timpul nu înseamnă nimic): NU se judecă biții (ordinea internă a sumelor f16 nu
   e documentată). Pentru fiecare program: `mm_tc_diag::loop_ran(c, ta, tb, bias, m, n, k, kind)` cu `(ta, tb) =
   tiled_operands(a, b, m, n, k)` și `kind` din `C180_PROGRAMS` trebuie să dea `Ok(())`. Pentru martor rămâne verificarea de la
   os-523 (aceiași biți ca `mm_tc` pe operanzii repetați). Dacă nu trece: raport cu `Breach` (indice, valoare, așteptat, margine),
   nu se reîncearcă; timpii acelui program nu se folosesc.
4. **Așteptat (scris înainte de placă):**
   - H1 (85 %): ambele rulează fără eroare / blocaj, verificarea trece.
   - H2 (65 %): `d3h` ≤ 0,34 ms (≥ ×1,6 față de `d3` din aceeași pornire, ≥ 64 TFLOP/s). H2b (45 %): 0,256 … 0,290 ms (75 … 85 TFLOP/s).
   - H3 (50 %): `d3p` în 0,30 … 0,42 ms.
5. Regula de decizie (§3 din plan): `d3h` ≥ 0,85 × `d3` → C-180 se oprește; `d3p` ≤ 0,75 × `d3` → pasul 2 (capul înainte cu
   promovare, opțiune oprită implicit, cu poarta Kronos); altfel plan separat.

## Ce e nou pentru placă
Două programe noi (aceeași instrucțiune publică `hmma`, alt tip de sumă). Citesc și scriu **doar** în A, B, C. Nicio scriere în
registrele plăcii, niciun firmware, nicio valoare nouă în QMD. Nimic legat în pas. Nicio schimbare incompatibilă.
