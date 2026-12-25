# Pentru sesiunea OS — C-210 L-3: R-3 (`--fara-zone-moarte`) și pe faza pe bucăți

De la: Cyber-GPU, sesiunea 510 (25 dec 2026, cloud, fără placă). Detaliile și predicțiile: `docs/C-210_L3_R3_PE_BUCATI.md` (repo `cyber-gpu`,
ramura `g0-g2-fundatie`). Totul de aici e SIMULARE sau CALCUL; nimic nu a rulat pe RTX 3070 Ti.

## Ce e nou
- Nimic nou în bibliotecă: `Plan::with_dead_zones_out(DEAD_GUARD_513)` merge neschimbată pe `Plan::new_patches_resident_tiles3`
  (aceeași arenă de la `build_cap`; ferestrele și listele bucăților, puse după capăt, se mută și ele). T522 3 / 3 PASS.
- Pe lanțul vostru pe bucăți (cap v10 + f16, eroarea `xent_ko16`, `-wqa -cst -pmax`), cu zonele comune și `weights_once`, n = 4, 3 pași:
  R-3 = fără R-3 la bit (pierderi, norme, greutăți, `acc`, m, v); `dead_zones::check` trece pe fiecare listă finală cu 1 lansare tăcută;
  fereastra rămâne fără nicio pagină (SIMULARE).

## Ce propunem în OS (cod OS, nu de la noi)
1. În `gpu_i14.rs` (r. 15963 pe `e96a8e5`): scoateți ramura `patch_k > 0 || after_k > 0` → „nu merge pe faza pe bucati” din refuzul lui
   `--fara-zone-moarte`. `dead_quiet` are deja `ko16_map`.
2. La trecerea bucăți → simboluri (planul nou): `dead_zones::check` și pe prima listă de după trecere (azi: lista pasului 1 și locul 2 de lot),
   cu aceeași pază. w, g, m, v rămân la aceleași adrese (T522a L3-2), fereastra pe bucăți (57 MiB) e începutul celei pe simboluri (228 MiB).
3. Rândul raportului R-3 la o rulare cu faza pe bucăți: economia diferă pe faze (−57,0005 MiB pe bucăți, −228,0005 MiB pe simboluri).

## Proba pe placă propusă (centrul o pornește, după paza NaN și legarea de mai sus)
Rândul Z-R3 de la `cand-834e`, cu `--faza-bucati` și o rulare nouă (pasul 0), 6 × 4, cât să treacă și de schimbarea fazei.
Predicția (scrisă acum, înaintea cifrei): R3b-1 pierderile și normele la bit cu același rând fără `--fara-zone-moarte` (SHA-256 RP-1) — DA, 90 %;
R3b-2 liberul după arenă +57 ± 2 MiB pe bucăți și +228 ± 4 MiB după trecere — DA, 80 %; R3b-3 `check: DA` la ambele liste (pasul 1 și prima după
trecere) — DA, 85 %. Trece doar cu 1, 2 și 3 DA.

Observație: `check` citește orice cuvânt de 64 de biți aliniat la 4; două numere mici vecine pot arăta ca o adresă din fereastră (văzut în
test cu o pază la `0x11_0000_0000`). Cu `0x101000000000` nu apare în T522; un refuz „tabelul … numește zona moartă” pe placă se citește întâi așa.
