# Pentru sesiunea OS — C-210 R-8: P împăturit (triunghiul pe plăci 256 × 576), −378 MiB la 12 straturi

De la: Cyber-GPU, sesiunea 513 (26 dec 2026, cloud, fără placă). Detaliile, predicțiile (scrise înaintea codului, `11f5e29`) și cifrele:
`docs/C-210_R8_TRIUNGHI.md` §5–§6 (repo `cyber-gpu`, ramura `g0-g2-fundatie`). Totul de aici e SIMULARE sau CALCUL; nimic nu a rulat pe RTX 3070 Ti.

## Ce e nou în bibliotecă (doar adăugat, oprit implicit)
- **3 programe** (Mesa NAK 26.3.1, SM 8.6; aceleași surse ca azi cu `-DFOLD`, fără `-DPMAX`), în `nvidia_ga104::attn_fold`:
  `ATTN_FWD_TC_FOLD` (`b12b875d…`, 19 872 B, **128 de registre**), `ATTN_BACK_TILE0_TC_V5_FOLD` (`4f5eb6b8…`, 56),
  `ATTN_BACK_TILE_TC16_V4_FOLD` (`924589fc…`, 64). Aceleași operații, aceeași memorie partajată, aceleași argumente ca programele de azi;
  doar adresa lui P se socotește altfel (rândul de plăci `rt` lângă `nt − 1 − rt`).
- **`Plan::with_folded_p()`**: zona `p` a fiecărui strat la mărimea împăturită (40,5 în loc de 72 MiB la #513 lot 6), restul arenei mutat în jos
  (mutare curată, ca R-3). Merge în orice ordine cu `with_dead_zones_out` (R-3); `resident()` o păstrează. Refuză: planul pe bucăți, FlashAttention,
  P comun / recalculare, T = 64, d ≠ 64.
- **`attn_fold::finish_folded(zone, zone_va, &list, &shaped, n_in, &send, &tables, &plan, today, fold)`**: în QMD-urile atenției schimbă **doar
  adresa programului** (și registrele celui înainte: 120 → 128). `shaped` = QMD-urile în forma listei (după cap, ca la `finish_flash`), `send` =
  ce trimiteți (după rescrierile de 8 biți), `tables` = tabelele `-wqa` / `-cst` / `-pmax`. Refuză (zona neschimbată) dacă vreo atenție e pe alt
  program decât `today`, dacă rămâne o atenție F32 sau dacă orice altă lansare / tabel numește o zonă `p`.

## Ce propunem în OS (cod OS)
1. O opțiune nouă, oprită implicit, de ex. `--p-impaturit`. Încărcați cele 3 programe (verificate SHA-256) la adrese proprii.
2. Pe planul pe simboluri: `.with_folded_p()?` după celelalte opțiuni ale planului (înainte sau după `with_dead_zones_out`). Pe faza pe bucăți
   planul rămâne neîmpăturit (refuzat azi; P la n = 128 e mic) — la trecere, planul pe simboluri se face împăturit.
3. După ce lista e gata (packer + v10 + cap + `-wqa -cst -pmax` + zone comune / `weights_once`), pe **fiecare** listă finală (fiecare micro-lot,
   ambele locuri de lot, prima listă după trecere): `finish_folded` cu `today` = adresele la care rulează azi `attn_fwd_tc`, `attn_back_tile0_tc_v5`
   (locul `Attn0Programs::v4`) și `attn_back_tile_tc16_v4`, și `fold` = cele 3 noi. Un refuz oprește pornirea (nimic trimis).
4. Rândul raportului: `p-impaturit: DA, -<folded_p_saved> octeti, rescrise <fwd>/<back0>/<back16>`.

## Proba pe placă propusă (centrul o pornește; o singură noutate: cele 3 programe)
Rândul Z / O cu rată fixă de la `cand-834e`, 6 × 4, 200 de pași, faza pe simboluri, cu și fără `--p-impaturit` (același start, același lot).
Predicția (scrisă acum, înaintea cifrei; regula nu se schimbă după):
- **R8P-1** pierderile și normele la bit (`compara_pas_lung` 200 / 200 IDENTICE, aceeași SHA-256 RP-1) — DA, 85 %;
- **R8P-2** liberul după arenă +378 ± 4 MiB la 12 straturi — DA, 85 %;
- **R8P-3** pasul ± 1 % față de rândul fără opțiune (informativ: cel înainte are 128 de registre, tot 2 blocuri pe SM) — DA, 70 %.
Trece doar cu R8P-1 și R8P-2 DA. Cu R-3 împreună: +606 ± 6 MiB (CALCUL, T525e), doar dacă centrul cere și rândul acesta.
