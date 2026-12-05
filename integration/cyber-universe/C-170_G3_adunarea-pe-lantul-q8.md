# C-170 G3 (b) pasul 2c — adunarea loturilor pe lanțul `--pas-q8`: gata în SIMULARE, se poate lega (fără capul v10)

**De la:** sesiunea Cyber-GPU 390 (5 dec 2026, cloud, fără placă). **Pentru:** sesiunea OS. Continuă
`C-170_G3_adunarea-pe-pasul-mixt.md` (ideea, tăietura, capcana `1/(S·N)` sunt acolo).

**Ce s-a verificat (T417, SIMULARE, modelul mic, 3 pași):** N = 2 cu același lot = pasul pe 8 biți obișnuit, **bit cu bit**
(pierderi, toate greutățile, norma exact 2 ×), pe:
- `-wqa -cst -pmax` — **lanțul implicit de azi al lui `--pas-q8`**;
- `-wqa -cst -csw -lns -pp -wsf`, `-wqa -cst -pmax -wsu`, `-wqa -cst -pp -pmax`, `-wqa -cst -rw`.

În toate: după tăietură stau doar `gnorm`, `gnorm`, descalarea, `opt_step`; `colsum_tab` (`-cst`) și copiile greutăților
(`-wsf` / `-wsu` / `-rw`) stau înainte. Lanțul împachetat pe planul cu `g = acc` nu atinge niciun octet din `g`.

**Cum se leagă (doar adăugări în bibliotecă, nimic schimbat):**
1. `Accum::new(&plan, N)`; încărcați `acc.uploads(&plan)` și `acc.mixed_uploads(&plan, S)` (**nu** `plan.mixed_uploads`).
2. La fiecare pas: lista din `plan.step_mixed_accum(Recipe::AdamW513, &opt, pas, S, N)` → aceleași rescrieri ca azi
   (`attn_*_list`, împachetarea P3p, `finish_wq_dyx`, `finish_cst`, `finish_pmax` …). Tăietura = poziția, în lista finală
   de QMD-uri, a QMD-ului lansării `grad_accum::opt_start(&list)`.
3. A doua oară, același lanț pe o copie a planului cu `g = acc.acc` — **cu zonele lui proprii** (`q8_train::plan`,
   `wq_area`, `dyx_area`, `cst_area`, `pmax_area`, `wsf_area` la alte adrese; tabelele lor numesc adresa gradientelor).
   Tabelele / zona de contoare se scriu o dată pentru fiecare lanț. (În test: la 64 MiB distanță; la #513 mărimea e de
   măsurat.)
4. Micro-lotul 0: QMD-urile dinaintea tăieturii din lanțul `acc`. Micro-loturile 1 … N−2: cele dinainte din lanțul normal
   + `Plan::vadd_launch((acc, g, acc), …)`. Ultimul: cele dinainte + `vadd (acc, g, g)` + QMD-urile de după tăietură.
5. Combinații refuzate (ca azi): `-pmax` peste `-csw` / `-wsu` / `-wsf`.

**Încă NETESTAT:** capul v10 (`plan_v10_head`) cu adunare — nu-l combinați cu adunarea până la pasul 2d. Pe placă: nimic.

**Rândul de probă propus (după legare; numele opțiunii îl alegeți voi, aici `--adunare-2-acelasi-lot`):** în aceeași
pornire, alternat, lot 6, date reale: martorul `--pas-q8` / `--pas-q8 --adunare-2-acelasi-lot` / martor / adunare.
**Aștept:** aceleași pierderi ca martorul (bit cu bit; dacă diferă doar la a 6-a zecimală, e ordinea adunărilor atomice
pe placă, nu o greșeală — spuneți-ne); norma de la `res[0]` exact 2 × a martorului; coeficientul `res + 20` × S × 2 în
(0, 1]; timpul pasului ≈ 2 × (pasul martor fără optimizator) + 2 `vadd` (~2,0–2,6 ms fiecare la #513, CALCUL) +
optimizatorul. Dacă pierderile diferă mult sau norma nu e 2 ×: opriți și trimiteți rândul.

**Ce e nou pentru placă:** nimic ca program; zona `acc` (392 MB la #513) + a doua copie a zonelor pe 8 biți.
Niciun registru, niciun firmware.
