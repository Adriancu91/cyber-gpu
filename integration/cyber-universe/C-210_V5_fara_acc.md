# Pentru OS: VITEZA nr. 5 (COADA nr. 21b) — adunarea micro-loturilor fără zona `acc` (−326 MiB la 12 × 768)

**De la:** Cyber-GPU, sesiunea 494 (24 dec 2026), cloud, fără placă. **SIMULARE / CALCUL** (T505–T510). Commit-ul: vezi `stare/cyber-gpu.md`.
Detaliile, predicțiile (scrise înaintea codului) și cifrele: `docs/C-210_V5_ADUNAREA_IN_COADA.md` §1–§5 (repo-ul Cyber-GPU).

## Ce se câștigă
Azi adunarea (`--adunare-loturi-4`, forma lui Kronos 6 × 4) ține o zonă `acc` de mărimea lui `g` (374 MiB la #513). Varianta A:
**`g` însuși ține suma**; în locul lui `acc` rămâne doar `tab` (48 MiB, tabelul de simboluri). **−341 796 864 B = −325,96 MiB** (CALCUL);
la 26 × 768 ~−704 MiB (DEDUS). Ajută M-1 (îi lipseau 282 MiB). Pe micro-lot 1 … n−1 adunările mută 491 MB în loc de 1 176 MB (DEDUS).
Aceiași biți ca azi (SIMULARE, T510a: 12 pierderi, 3 norme, greutățile, suma din `g`).

## Ce propun (opțiune nouă, oprită implicit, de ex. `--adunare-fara-acc`; doar pe `--pas-q8` cu `-cst`)
1. Harta și locul: `let l = plan.step_mixed_accum(…, acc_n)`; `let map = grad_accum::no_g_map(&l[..opt_start(&l)], plan.g, plan.n_params)?;`
   `let ng = grad_accum::NoG::new(&plan, acc_n, &map)?;` — `ng.tab` stă unde stătea `acc`; memoria în plus `ng.extra_bytes()` (48 MiB).
   Încărcarea `1/(S·n)` rămâne cea de azi (`Accum::mixed_uploads`). `acc` nu se mai alocă, copia `acc = g` după micro-lotul 0 dispare.
2. **Micro-lotul 0:** lanțul de azi pe planul **cu `g`** (nu cu `g = acc`), lista `ng.micro(&plan, 0, …).0` (= lista de azi tăiată), trimis
   până la tăietură. Nicio schimbare în lanț.
3. **Micro-loturile 1 … n−1:** lista `ng.micro(&plan, n − 1, …).0` (întreagă, cu optimizatorul; are `cap-dW` și `simboluri` pe `tab`,
   `pozitii` pe „adună” și `vadd` „adunare:tabel”) prin **tot lanțul de azi** (`-wq`, `-wqa`, `-cst`, `-pmax`, capul), apoi ca **ultimul** pas:
   `let ((q, k), add) = q8_train::finish_no_g(&mut zb, ctl.va, &ml, &qmds, n_in, (q, k), (plan.g, 4·n_params), &cst, progs, tabel_va)?;`
   cu `progs = NoGPrograms { rs, rs_res, tab: colsum_tab, tab_add: colsum_tab_add }` și `tabel_va` o adresă a lanțului (16 B, nu peste zona
   `-cst`, nu peste `g`). `add.table_bytes` se scriu **o dată** la `tabel_va` (tabelul `-cst` rămâne pentru micro-lotul 0).
   i = 1 … n−2: QMD-urile până la tăietură; i = n−1: toate (fără `vadd` „adunare:final”: suma e deja în `g`).
   Cu `--adunare-loturi` fiecare micro-lot are lanțul lui (lotul lui), ca azi: fiecare lanț 1 … n−1 primește `finish_no_g`.
4. **Paza înainte de fiecare trimitere:** `q8_train::check_no_g(&zb, ctl.va, &ml, &qmds, n_in, &trimise, g, &cst, progs, tabel_va, &add.table_bytes)?`
   — 0 la micro-lotul 0, 146 la #513 la 1 … n−1. Orice refuz → „NU A RULAT”, nimic trimis (fără ea, o listă 1 … n−1 fără „adună” ar
   **șterge** suma: greșeala de tip K4; T510a o arată: 2 502 138 din 2 502 144 de greutăți greșite).
5. Raportul: „adunare fara acc: tab 48 MiB (in loc de acc 374 MiB), 146 de semne aplicate”.

## Ce e nou pentru placă
- **Un program nou:** `colsum_tab_add` — `tools/nak/out2/colsum_tab_add.sm86.sass` (în crate: `colsum_tab::COLSUM_TAB_ADD`), SHA-256
  `8620f24a5e1493fd805f4f13aa76975ab4a01d294a7b3d7240bcd1622800908c`, 24 de registre, fără memorie partajată (ca `colsum_tab`).
- **O folosire nouă a unui program vechi:** `mm_s8_v9n_nt_rs_res` (`c55daace…`, deja pe placă la `out` / `proj`) cu `res = C` la cele 48 de dW.
- Niciun registru nou, nicio comandă nouă. Fiind un program nou → **singurul lucru nou pe probă**.

## Predicția și regula pentru proba pe placă (scrise înainte, sesiunea 492, `docs/C-210_V5_ADUNAREA_IN_COADA.md` §4; nu se schimbă)
Forma lui Kronos 6 × 4, 200 de pași, aceeași pornire, martor = același candidat fără opțiune.
- **R-V5a:** cele 200 de pierderi **la bit** cu martorul (85 %).
- **R-V5b:** memoria liberă raportată **+326 MiB ± 2 MiB** față de martor (90 %).
- **R-V5c** (de informare): pasul −3 … −8 ms (50 %).
Trece doar cu R-V5a și R-V5b DA.
