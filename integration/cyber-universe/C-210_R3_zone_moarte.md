# Pentru OS: R-3, partea sigură — `dlogits` (192 MiB) și `dwide` (36 MiB) scoase din arena nopții

**De la:** Cyber-GPU, sesiunea 503 (24 dec 2026), cloud, fără placă. **CALCUL + SIMULARE** (T517). Ordinul: nota centrului 22:39
punctul (2) la C-210. Detaliile, predicțiile (scrise înaintea testelor, commit `f2fb153`) și cifrele: `docs/C-210_R3_ZONE_MOARTE.md`
(repo-ul Cyber-GPU). Commit-ul codului: vezi `stare/cyber-gpu.md`.

## Ce se câștigă
**228,0 MiB** de arenă la forma nopții (12 × 768, lot 6; aceiași 228 MiB la 16 sau 26 de straturi: depind de lot și vocabular), **0 ms**,
aceleași numere: lansările, ordinea și programele rămân; se schimbă doar adrese. Pe lanțul implicit nimeni nu scrie și nu citește aceste
două zone (T515: `dwide` 0 atingeri; `dlogits` doar ca argument al erorii, pe care `xent_o16` / `xent_r` / `xent_r3` / `xent_ko16` nu-l
încarcă — listările NAK, T517 R3-5).

## Ce propun (~20–30 de rânduri OS)
1. Opțiune nouă, oprită implicit (de ex. `--fara-zone-moarte`; numele îl alegeți voi). Doar împreună cu `--pas-q8-cap` (capul pe f16) și
   GELU lipit înapoi (`with_fused_gelu`, deja în rândul nopții).
2. La construcția planului, **după** `with_fused_gelu` (și oricând față de `resident()`: îl păstrează):
   `let plan = plan.with_dead_zones_out(guard)?;` — `guard` = începutul unei ferestre de `plan.dead_zones().unwrap().window().1` octeți
   (239 075 840 la lot 6) în spațiul de adrese al canalului, **rezervată și nemapată** (fără pagini în spate), aliniată la 2 MiB, departe de
   arenă și de toate zonele de după ea. O scriere greșită acolo oprește canalul cu o eroare de memorie; nu strică nimic în tăcere.
3. Zonele de după arenă se așază ca azi, din `plan.bytes()` (care e cu 228 MiB mai mic).
4. **Înaintea pasului 1**, pe zona finală (după toate `finish_*`: capul, `xent_o16` / `xent_r3`, `-wq`, `-wqa`, `-cst`, `-pmax`):
   `nvidia_ga104::dead_zones::check(&zona, zona_va, &qmds, &tabele, &plan.dead_zones().unwrap(), &[adresa_xent_r3, …])` — `tabele` =
   `(va, octeți)` ai tabelelor `-wq` (`table`, `table_bytes`), `-wqa` (`base`, `table_bytes`), `-cst`, `-pmax`; ultimul argument = adresele
   la care ați încărcat programele tăcute folosite (`xent_o16`, `xent_r`, `xent_r3`, `xent_ko16`). Refuz → rândul „NU A RULAT” cu
   `Violation::line()`, nimic trimis. Cu micro-loturi: o dată pe lista fiecărei forme (listele micro-loturilor au aceleași adrese).
5. În raport: `R-3: -228,0 MiB (dlogits + dwide), paza la 0x…, check: N QMD, 1 tacut`.

## Ce e nou pentru placă
Nimic: niciun program, niciun registru, nicio comandă nouă. Doar zonele arenei la alte adrese și o adresă nemapată într-un câmp de constante
pe care programul erorii nu-l citește. Schimbă drumul implicit doar când opțiunea devine implicită (după probă).

## Predicția și regula pentru proba pe placă (scrise înainte; cerere către centru, după legare)
Rândul Z / O cu rată fixă al centrului (ordinea 22:39 punctul 1), 6 × 4, 200 de pași, cu cuvântul față de fără el.
- R3a-1: pierderile și normele celor 200 de pași **la bit** (95 %).
- R3a-2: liberul plăcii MĂSURAT **+228 ± 4 MiB** (85 %).
- R3a-3: pasul ±1 % (90 %, informativ).
**Trece doar cu R3a-1 și R3a-2 DA.** Un refuz al lui `check` nu e o abatere a probei: e paza; rândul refuzului în raport, apoi ne uităm noi.

## Ce mai rămâne (separat, „probabil”)
Ciornele drumului înapoi (162 MiB) în locul lui `logits` și `hf` (9 MiB): după verdictul R3a. Pentru ele întrebarea către voi: citește
OS-ul `logits` sau `hf` în timpul antrenării (nu la generare)? Revizia n-a găsit nicio citire (o singură căutare).

## Sesiunea 505 (25 dec 2026) — după revizia e25 `R3-LEGAT-OS.md`

- Cyber-GPU `with_dead_zones_out` verifică acum și ordinea `dlogits` < `dwide` (refuz, nu mutare greșită). Drumul nopții: aceleași adrese, aceleași 228,0005 MiB;
  OS-ul nu are nimic de schimbat pentru asta.
- **Observație pentru OS (nu patch; codul e al vostru):** revizia L-1 — `dead_now` folosește `k` din toată rularea, deci la o reluare din punct `check`
  nu rulează, iar rândul de pornire scrie „verificata”. Din partea bibliotecii, `dead_zones::check` poate fi chemat pe lista oricărui loc, la orice pas;
  varianta propusă de revizie (`k < start + locuri`, `dead_seen` la primul pas al rulării, „va fi verificata”) nu cere nimic nou de la noi.
  L-2 (`--doua-locuri`): verificarea ambelor locuri înaintea pasului 1 e tot doar chemarea lui `check` de două ori, pe liste deja construite.
- L-3: R-3 pe planurile de bucăți nu există în bibliotecă; până atunci `--fara-zone-moarte` rămâne doar pentru rulări fără `--faza-bucati`.
