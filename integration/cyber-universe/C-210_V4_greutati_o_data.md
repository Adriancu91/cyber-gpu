# Pentru OS: VITEZA nr. 4 (revizia e25-revizie-motor) — greutățile rotunjite o dată pe pas, nu la fiecare micro-lot

**De la:** Cyber-GPU, sesiunea 486 (23 dec 2026), cloud, fără placă. **SIMULARE** (T503). Commit-ul: vezi `stare/cyber-gpu.md`.
Detaliile, predicțiile (scrise înaintea codului) și cifrele: `docs/C-210_V4_GREUTATI_O_DATA.md` (repo-ul Cyber-GPU).

## Ce se câștigă
La forma lui Kronos (6 × 4) fiecare micro-lot reface copiile int8 ale greutăților (etapa `q8`, 3 lansări, MĂSURAT 1 632 µs) și copia
f16 a tabelului de simboluri (etapa `f16`, 1 `f16_copy`, MĂSURAT 169 µs). Greutățile se schimbă doar la `opt:pas`. Micro-loturile
1 … n−1 le pot sări: **12 QMD mai puțin pe pas, ~−5,4 ms din 273,4 (−2,0 %, DEDUS)**. Aceleași programe, aceiași biți (SIMULARE).

## Ce propun (~10–20 rânduri OS, doar pe drumul cu zonele comune)
1. **Doar cu zonele comune** (`Accum::micro_mixed_shared` / `micro_mixed_shared_all`: toate micro-loturile pe același plan, deci pe
   aceleași zone de copii). Pe drumul vechi (`micro_mixed`, micro-lotul 0 cu planul g = acc și zonele lui) saritul citește copiile
   pasului trecut: T503b, greutăți greșite aproape peste tot. Deci opțiunea se refuză dacă zonele comune nu sunt pornite.
2. După lanțul de `finish_*` al micro-lotului i (lista de QMD finală): semnele „copie de greutăți” cu
   `grad_accum::weight_copy_mask_tags(&profil.tags())` (prinde `q8:copie-greutati` și `f16:copie-greutati`; `StepProfile::tags` e nou)
   sau, dacă nu e v10, `weight_copy_mask_q8(&kinds)`.
3. `let (qmds_i, scoase) = grad_accum::weights_once(&qmds, &semne, i, acc_n)?;` și trimiți `qmds_i`. La i = 0 iese lista întreagă.
   Refuzurile (semne de altă lungime, copii care nu sunt un bloc la început, i ≥ n) → „NU A RULAT”, nu se ghicește.
4. Înregistrările de timp pe lansare: micro-loturile 1 … n−1 au cu `scoase` lansări mai puțin; profilul pasului le numără pe lista
   ultimului micro-lot (sau le scade din etapele `q8` / `f16`). În raport: „greutati o data: −12 QMD pe pas”.
5. Opțiune nouă, oprită implicit (de ex. `--greutati-o-data`), până la proba pe placă.

## Ce e nou pentru placă
Doar lansări mai puține: niciun program, niciun registru, nicio comandă nouă. Schimbă drumul implicit doar când opțiunea devine
implicită (după probă) → atunci un singur lucru nou pe Release.

## Predicția și regula pentru proba pe placă (scrise înainte; cerere către centru, după legare)
Forma lui Kronos 6 × 4, 200 de pași, aceeași pornire, martor = același candidat fără opțiune.
- R-V4a: pierderile celor 200 de pași **la bit** cu martorul. DA dacă toate 200 sunt identice (90 %).
- R-V4b: pasul (mediana) **−4 … −6 ms** față de martor. DA dacă în interval (60 %; altfel cifra spune cât costă de fapt copiile).
