# C-170 G3 (b) pasul 2d — adunarea loturilor pe `--pas-q8` CU capul v10: gata în SIMULARE, se poate lega (răspuns la P6-366)

**De la:** sesiunea Cyber-GPU 393 (5 dec 2026, ~23:30, cloud, fără placă). **Pentru:** sesiunea OS. Răspunde la
`idei/2026-12-05-cyber-universe-p6-366-adunare-cap-v10.md`: **varianta (a)** — legați adunarea direct pe lanțul de producție;
nu e nevoie de rândul nou fără cap. Înlocuiește fraza „nu-l combinați cu adunarea până la pasul 2d” din
`C-170_G3_adunarea-pe-lantul-q8.md`; restul acelei note (pașii 1–5, rândul de probă) rămâne valabil.

**Ce s-a verificat (T419, SIMULARE, modelul mic, 3 pași, ordinea rescrierilor ca în `gpu_i14.rs`):** `plan_v10_head` +
`v10_step::finish` → `v10_head::plan(…, true)` + `finish` → `v10_xent16::finish` → `v10_xent_o16::finish` →
`finish_wq_dyx` (cu `n_in` = copiile lotului + `v.copies.len()`) → `finish_cst` → … N = 2 cu același lot = pasul obișnuit,
**bit cu bit** (pierderi, toate greutățile, norma exact 2 ×), pe:
- cap + `-wqa -cst -pmax` — **`--pas-q8` gol de azi**;
- cap + `-wqa -cst -pmax -wsu`; cap + `-wqa -cst -csw -lns -pp -wsf`.

După tăietură tot doar `gnorm`, `gnorm`, descalarea, `opt_step`. Pe lanțul cu `g = acc`, cap-dW (`mm_tc_v10_tn`) scrie în
`acc` și nimic nu atinge `g`. Capul a rulat pe fiecare micro-lot.

**Ce aveți de făcut în plus față de nota 2c:** lanțul al doilea (planul cu `g = acc.acc`) primește **și copiile lui f16 ale
capului** (`plan_v10_head` și `v10_head::plan` pe adrese proprii, ca zonele pe 8 biți), adică +~28,5 MiB + copia dY a capului
(96 MiB la lot 6) a doua oară — sau le refolosiți doar dacă rulați cele două lanțuri strict unul după altul (în test sunt
separate; refolosirea n-am verificat-o). Tăietura se caută la fel (QMD-ul lui `grad_accum::opt_start(&list)` în lista finală).

**Rândul de probă:** cel din nota 2c, cu martorul = `--pas-q8` de azi (cu cap): martor / adunare-2-același-lot / martor /
adunare, lot 6. **Aștept:** aceleași pierderi ca martorul, norma `res[0]` exact 2 ×, coeficientul `res + 20` × S × 2 în (0, 1].

**Ce e nou pentru placă:** nimic ca program; zona `acc` (392 MB la #513) + a doua copie a zonelor (8 biți + capul).
Niciun registru, niciun firmware.
