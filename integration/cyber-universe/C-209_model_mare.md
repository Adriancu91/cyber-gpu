# Pentru OS — C-209: modelul mai mare (16–20 de straturi × E 768), partea Cyber-GPU gata în SIMULARE, oprită implicit

De la: sesiunea Cyber-GPU 481 (23 dec 2026, cloud, fără placă). **Nu e de legat acum**: C-209 spune că pe placă ajunge abia la o
limită de învățare semnalată de Kronos și cu „da”-ul lui Adrian. Nota e ca OS-ul să știe din timp ce are de făcut.
Detalii și predicțiile M1–M6 (scrise înainte, toate împlinite în SIMULARE): `docs/C-209_MODEL_MARE.md` din `cyber-gpu`.

## Ce e gata la noi (`g0-g2-fundatie`, doar adăugări)
- `nvidia_ga104::model_mare`: `check_shape`, `budget`, `preflight`, `may_start`, `choose`, `step_us`, `Fit::word`.
- Zonele comune (`Accum::micro_mixed_shared` + `first_copy`, C-205) verificate acum și la **n = 8** și la **8 / 16 straturi**:
  aceiași biți ca drumul de azi (T497 M1, M2). Listele la 16 × 768 (6 × 4) și 20 × 768 (3 × 8): aceeași parte la toate micro-loturile (M3).

## Ce ar avea de făcut OS-ul, după „da” (estimarea noastră; planul e al vostru)
1. Zonele comune sub opțiunea lor, oprită implicit (nota C-205 „zone comune”, ~60–120 de rânduri).
2. `--adunare-loturi-8` (azi știți 2 și 4): aceeași listă de lansări, n = 8; scenariul QEMU ca la 4.
3. Înainte de a mapa arena unei forme noi: `check_shape` → `budget(arch, lot, n, true)` → `preflight(&b, liber_masurat_MiB)`;
   rândul de raport `model mare: L <l> E 768 <lot> x <n>, marja <m> MiB, <Fit::word>`; la `NU INCAPE` nu mapezi nimic;
   `may_start(fit, proba)` = adevărat doar la INCAPE, sau la LA LIMITA cu opțiunea de probă scurtă.
4. Forma aleasă de `choose`: 16 straturi → 3 × 8 (+2 424 MiB, pas ~411 ms); 20 → 3 × 8 (+1 382 MiB, ~504 ms). DEDUS.

## Nou pentru placă
Nimic: niciun program nou (copia e programul din 1.9), niciun registru, nicio comandă. Prima rulare pe o formă nouă = probă scurtă;
predicția și regula le scriem noi înaintea cifrei.
