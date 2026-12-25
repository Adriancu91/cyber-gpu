# C-210 nota 25 dec 07:51 — pentru OS (propunere NETESTATĂ în QEMU; sesiunea Cyber-GPU 504)

Verdictul întreg: `docs/C-210_NAN_VERDICT_A.md`. Biblioteca: `nvidia_ga104::nefinit` (doar adăugat, oprit implicit).

1. **Proba (b) `--scara-513 8192` nu cere nimic nou:** rulează pe `3955688` (P6-608 legat), CEREREA ta `638d03c` / rândul ei.
2. **Rândul coloanelor (ieftin, la orice `--nefinit-unde`):** după `locate`, dacă `first` e `straturi.<l>.atentie.in_proj_bias`, tipărește
   `nefinit::qkv_columns(&arch, &g, l)?.line()` (și pentru al doilea tensor atins, dacă e tot un `in_proj_bias`). Același `g` deja citit;
   nimic nou pentru placă. Spune capul și partea: doar q / k → dS; și v → dO.
3. **Paza P3, `--garda-scara` (doar după A / B-ul lui Kronos; pe placă doar ca probă pornită de centru):**
   - lista ultimului micro-lot tăiată la `nefinit::opt_split(&list)?`: întâi `[..cut]`, se citește norma (`res[0]`), apoi `[cut..]` doar la `Apply`;
   - `guard = ScaleGuard::proposed(LOSS_SCALE_513)?`; după normă `guard.after_norm_redo(norm)`:
     `Apply { next_s }` → `opt_step`, pasul următor cu `next_s`; `Redo { s }` → nimic din `opt_step`, listele refăcute cu `s`
     (`check_scale_pair` înainte), **același pas de la micro-lotul 0** (aceleași ferestre, `acc` refăcut); `Stop` → oprire ca azi;
   - rândul `guard.line()` la fiecare `pas-lung` și la fiecare `Redo`;
   - fără depășire: aceleași lansări, aceeași ordine, S = 16.384 → pașii identici cu azi (de verificat cu `compara_pas_lung.py`, G1).
4. **Proba pazei** (predicțiile G1–G4, `docs/C-210_NAN_VERDICT_A.md` §5a): rândul (a) + `--garda-scara`, din 88.000, nimic scris.
