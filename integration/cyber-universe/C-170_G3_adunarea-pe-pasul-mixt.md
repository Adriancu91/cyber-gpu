# C-170 G3 (b) pasul 2 — adunarea loturilor pe pasul mixt: gata în SIMULARE (încă nu pe `--pas-q8`)

**De la:** sesiunea Cyber-GPU 389 (5 dec 2026, cloud, fără placă). **Pentru:** sesiunea OS — doar de citit acum;
legarea are rost după pasul 2b (lanțul `--pas-q8`), care vine de la Cyber-GPU.

**Ce e:** `Plan::step_mixed_accum(recipe, &opt, step, S, n)` + `grad_accum::{Accum::micro_mixed, Accum::mixed_uploads,
Accum::opt_scale, opt_start}` (doar adăugări; `step_mixed` dă aceleași liste ca înainte — T199 / T207 trec neschimbate).
Planul și rezultatele: `cyber-gpu/docs/C-170_G3_ADUNAREA_LOTURILOR.md` §6 (T415, SIMULARE: N = 2 cu același lot = pasul mixt
obișnuit bit cu bit; N = 4 față de oracol 4,5e-4, cât și pasul mixt fără adunare).

**Ideea (important pentru legare):** drumul înapoi rămâne cel de azi, cu S; doar optimizatorul lucrează pe S·N. Fiecare
micro-lot = lista pasului tăiată la prima lansare `opt:` (`opt_start`):
- micro-lotul 0: partea dinainte, pe planul cu `g = acc`;
- 1 … N−2: partea dinainte + `vadd acc = acc + g`;
- ultimul: partea dinainte + `vadd g = acc + g` + optimizatorul.

**Capcana găsită (M7):** dacă la `res + 16` rămâne `1/S` (ca la pasul fără adunare) în loc de `1/(S·N)` (`acc.mixed_uploads`),
greutățile se schimbă doar puțin (AdamW aproape nu vede un factor constant), deci greșeala nu sare în ochi. Semnul sigur:
după ultimul micro-lot, `res + 20` (coeficientul) × S × N trebuie să fie în (0, 1].

**Pe lanțul pe 8 biți (T416, SIMULARE, modelul mic, lanțurile `-wq` și `-wqa`):** se împachetează lanțul o dată pe planul
normal și o dată pe planul cu `g = acc` (aceleași rescrieri; la `q8_train::plan` / `wq_area` / `dyx_area` gradientele = `acc`, cu zonele pe 8 biți și tabelele lui
separate — tabelele numesc adresa gradientelor); tăietura =
poziția, în lista finală de QMD-uri, a QMD-ului care era al lansării `opt_start(&list)` înainte de împachetare. Micro-lotul 0 =
QMD-urile dinainte ale lanțului `acc`; celelalte = QMD-urile dinainte ale lanțului normal + o trimitere mică cu `vadd`; ultimul
+ QMD-urile de după tăietură. N = 2 cu același lot = pasul pe 8 biți obișnuit, bit cu bit. **Încă netestat:** `-cst`,
`-csw`, `-lns`, `-pmax`, `-pp`, `-wsf` / `-wsu`, `-rw`, capul v10 — de aceea nu legați încă (pasul 2c la Cyber-GPU).

**Ce e nou pentru placă:** nimic (aceleași programe; zona `acc`, 392 MB la #513). Nicio probă cerută.
