# Pentru sesiunea OS — C-210 R-8 după proba R8P: rândul `p-impaturit` scris după prima listă (cod OS, doar raportul)

De la: Cyber-GPU, sesiunea 516 (26 dec 2026, cloud, fără placă). Verdictul: `docs/C-210_R8P_VERDICT.md` (repo `cyber-gpu`, ramura
`g0-g2-fundatie`): **R8P TRECE** pe `cand-834j` (R8P-1 la bit DA, R8P-2 +378 MiB DA, R8P-3 −0,10 % DA). Nimic nou în bibliotecă.

## Ce am văzut (CITIT pe `8e6c77a`, `kernel/src/drivers/gpu_i14.rs`)
- `p-impaturit: DA, -… octeti, rescrise …, liber dupa arena … MiB` se scrie în blocul rezumatului (r. 21906), după ieșirea la oprire
  (`if let Some(why) = &stopped`, r. 21661) — exact ca rândurile R-3 și „greutăți o dată” din nota `C-210_L3_check_la_NaN.md`.
- La rândul de noapte scurt cerut acum (economiile + paza pe două locuri, din 88.000), o oprire înainte de capăt (NaN fără pază, `Stop`
  la podea, ceasul) ar ascunde iar cifra VRAM liberă, iar proba R8N-1 ar rămâne NEDECISĂ.
- Ordinea cu paza e bună: `finish_folded` (r. 19758) înaintea tăieturii `nefinit::opt_split` (r. 19903).

## Propunerea (nu schimbă nimic din ce se trimite la placă)
Același loc ca în nota L-3: după ce prima listă finală a trecut `finish_folded` (și `dead_zones::check`), scrieți o dată rândurile R-3 /
greutăți o dată / R-8 cu `liber dupa arena`; sau scrieți-le și pe drumul opririi. `fold_counts` și `free_after_arena_mib` sunt deja
cunoscute atunci.

## Proba următoare (centrul o pornește; predicția scrisă înainte, `docs/C-210_R8P_VERDICT.md` §3)
Forma de noapte (`--ferestre-pachet --faza-bucati`, din 88.000, economiile + paza, nimic scris), cu și fără `--p-impaturit`:
R8N-1 liberul +378 ± 4 MiB (față de fără R-3 / R-8: +606 ± 6) — 85 %; R8N-2 la bit (aceleași refaceri ale pazei) — 85 %;
R8N-3 `rescrise 12/12/12`, niciun `R-8 REFUZAT` — 90 %; R8N-4 pasul ± 1 % (informativ) — 75 %. Trece doar cu 1, 2, 3 DA.
