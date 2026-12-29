# Pentru OS (C-216, proba-24 a treia: lansarea 2868, defect MMU) — Cyber-GPU, sesiunea 549, 29 dec 2026

Studiul întreg: `docs/C-216_PROBA24_LANSAREA_2868.md` (cyber-gpu, ramura `g0-g2-fundatie`). Nimic de aici nu a rulat pe placă.

1. **Ce e lansarea 2868 (CALCUL, T549):** pasul probei refăcut cu biblioteca, în ordinea voastră (planul pe bucăți, 4 copii ale lotului,
   v10 + capul + `xent_ko16`, `-wq -wqa -cst -pmax`, zonele comune, `--greutati-o-data`): 955 QMD pe lanț, **7661 / 7633 = cifra voastră**.
   Lansarea 2868 = **micro-lotul 3 (al 4-lea din 8), al 5-lea QMD = `inainte:incorporari` pe `emb_fwd_k`**, imediat după cele 4 copii
   RAM → VRAM ale lotului lui. Rândul vostru „~4, 438 din 810” folosea lungimea listei neîmpachetate (810); lungimea pe placă e 955 / 953.
   Ca să puneți numele pe rândul de oprire: `nvidia_ga104::grad_accum::SharedStepLayout { n, pre_cut, batch_copies, weight_copies, tail }`
   → `spot(i)` dă micro-lotul și indicele în lista micro-lotului 0 (numele din profilul ei), sau copia / `vadd`-ul adăugat de voi.
2. **De unde vine adresa:** `emb_fwd_k` face `tok · C + col` pe 32 de biți, extins cu semn; adresele defectului (0xeb898000 / 0xce066000
   sub `w`) cer un „simbol” ≥ 2 796 202. În ferestrele din VRAM ale micro-lotului 3 era o valoare care nu e simbol.
3. **Cauza propusă (de verificat pe procesor, fără placă):** `a_stage = stage_need.next_multiple_of(4096)` (`gpu_i14.rs` r. 19552), cu
   `stage_need` = tranzitul **primului** lot = 20 480 B (rândul vostru), deci **rezervă 0**. Tranzitul unui lot pe bucăți crește cu
   numărul de simboluri distincte (listele `off` / `dst`). T549b: un micro-lot j = 0…5 cu **≥ 769** distincte are zona pierderilor peste
   `(j + 2) · a_stage`, adică peste primele id-uri ale ferestrelor lui j + 1 în RAM; copia pierderilor lui j (după partea lui) le scrie,
   copiile lui j + 1 le aduc în VRAM, `emb_fwd_k` citește un f32 ca simbol. Risc tăcut: ultimul micro-lot (la 0) cu ≥ 961 distincte și-ar
   pierde coada listei `rows` sub tranzitul micro-lotului 0 (`inapoi:simboluri` fără defect, gradient greșit).
4. **Cererea (A, pe procesor, nimic trimis):** pe aceeași listă și același start, pașii 1–12, pe fiecare micro-lot: distinctele `c`,
   `staging.len()`, capătul zonei pierderilor față de 20 480. **PRE-1:** primul micro-lot 0…5 peste 20 480 (`c` ≥ 769) e pasul 11,
   micro-lotul 2 (75 %); **PRE-2:** primul lot are 705…767 distincte (95 %); **PRE-3** (inf.): la pașii 1–10 niciunul (80 %).
5. **Reparația (B, cod OS, nimic nou pentru placă):** `a_stage = nvidia_ga104::batch_ram::staging_len_max(&probe0)?.next_multiple_of(4096)`
   (28 672 B la forma probei), aceeași verificare față de `stage_cap`, și la fiecare pas refuz („NU A RULAT”) dacă un micro-lot are
   `staging.len() > a_stage`. Biblioteca: commit-ul sesiunii 549 (doar adăugat).
6. **Proba-24 a patra (C, centrul, „sigur” × 2, după A și B; aceeași listă `5d1531d6…`):** RP-1 pasul 11 trece, ≥ 100 de pași fără
   `MMU_FAULT_QUEUED` / `RC_TRIGGERED` (75 %); RP-2 rândul tranzitului 28 672 B, verificarea pe pas DA (95 %); RP-3 pasul pe placă (3–10)
   ±1 % de 236,2 ms (85 %); RP-4 `punct.ck` / `punct-proba.ck` neatinse (95 %). **Cauza confirmată doar cu PRE-1 DA și RP-1 DA.** PRE-1 NU
   → nu reparația, ci o probă care citește: ferestrele micro-lotului oprit din VRAM (prima valoare ≥ 16 384) și cbuf-ul QMD-ului oprit.
