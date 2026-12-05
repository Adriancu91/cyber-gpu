# C-183 G1 — Bucla lungă în crate (SIMULARE)

Sesiunea Cyber-GPU 392, 5 dec 2026, de la ~22:10 (ora României), în cloud, FĂRĂ placă. Pasul G1 din
`docs/C-183_ANTRENARI_IN_OS.md` §4 (lipsurile L1, L5 și partea de crate din L6). Nimic de aici nu rulează pe RTX 3070 Ti.

Marcaje: **CITIT**, **DEDUS**, **PROPUS**, **SIMULARE** (doar pe modelul `gpu-sim`), **CALCUL**.

## 1. Ce face (specificația, CITITĂ din repo-ul Kronos)

Bucla lui Kronos (`cyberspace/module/model_trepte.py`, `bucla` + `rata_dupa_ceas` + `pas_optimizator`):

1. la începutul fiecărui pas: `acum` = secundele de la start; dacă `acum ≥ buget` sau `pasi ≥ pasi_max` (când e dat)
   → gata;
2. faza: „bucati” cât `acum < min(minute_bucati · 60, buget)` (doar dacă K > 1), altfel „simboluri”;
3. rata: `f = 1; f = min(f, acum / încălzire); f = min(f, (buget − acum) / răcire); rata = vârf · max(0, f)`
   (fiecare `min` doar dacă secundele lui > 0), în f64;
4. pasul optimizatorului cu rata asta (N micro-loturi, `loss / N`, tăierea 1,0, AdamW o dată);
5. `pasi += 1`; simbolurile fazei += N · lot · context;
6. pierderea pasului nu e un număr finit → oprire („pierderea nu e un număr finit la pasul k”), semnal cu starea;
7. altfel, dacă `după ≥ următorul_semnal`: semnal (media pierderilor de la semnalul trecut, rata, pașii…), lista
   pierderilor se golește, `următorul_semnal += interval` până trece de `după`; paznicul poate opri aici;
8. la sfârșit, dacă n-a oprit nimic și au rămas pierderi nesemnalate: încă un semnal.

## 2. Ce scriu (PROPUS; doar adăugări, nimic redenumit)

- **`gpu_compute::run_loop`** (no_std, fără ceas propriu: OS-ul dă secundele): `ClockLr` (rata după ceas, aceleași
  operații f64 ca Python) și `LongRun` (mașina de stări a buclei: `next(acum)` → pasul k cu rata și faza, sau oprirea
  cu motivul; `after_step(pierdere, normă, după)` → continuă / semnal / oprire; `stop_guard` pentru paznicul OS-ului;
  `finish(acum)` → rezumatul, cu aceleași câmpuri ca `stare` / rezultatul lui Kronos).
- **`gpu_compute::kgr1`** (no_std): scrierea unui fișier KGR1 **F32** din greutățile citite de pe placă
  (`Arch::tensors()` = ordinea `state_dict` fără `cap.weight`, cap legat), pe bucăți (antetul, apoi fiecare tensor),
  ca OS-ul să nu țină 392 MB de două ori; și citirea înapoi (F32), pentru testul dus-întors și pentru greutățile de
  start ale lui Kronos (L3).
- **T418** (`crates/nvidia-ga104/tests/sim_c183_g1_loop.rs`, SIMULARE): bucla întreagă pe placa simulată, cu ceasul
  dat de test (1 s pe pas), N = 2 micro-loturi, AdamW, tăierea 1,0.

Rata intră pe placă exact ca azi: `AdamW::lr` schimbat înainte de a construi lista pasului → `AdamW::scalars(t)` →
scalarii din cbuf-ul programului `opt_step` (CITIT `train_step.rs`). **Niciun program nou, niciun registru nou.**

## 3. Predicțiile (scrise ÎNAINTE de cod)

| # | Predicția | Cum se verifică |
|---|---|---|
| R1 | `ClockLr::at` = funcția Python **bit cu bit** (f64) pe 12 puncte, inclusiv capetele (0, încălzirea, `buget − 0,01`, `buget`, după buget, fără încălzire / răcire) | valorile scrise de Python 3 (`struct.pack('<d')`) în test |
| R2 | bucla cu buget 50 s, 1 s pe pas, interval 10 s: **50 de pași**, semnale după pașii 10, 20, 30, 40, 50 și **niciun** semnal final (lista e goală); `pasi_max` = 7 → 7 pași, semnal final cu pașii 1–7 | test de logică |
| R3 | pierdere NaN / ±inf la pasul k → oprire după pasul k (k pași numărați, ca Kronos), motivul `NotFinite(k)`, semnalul cu starea; nimic după | test de logică + T418 (NaN pus de mână într-o greutate) |
| R4 | T418: 50 de pași × N = 2 pe placa simulată, rata schimbată **la fiecare pas** (încălzire 20 s, răcire 30 s, vârf 1e-3 — fiecare pas are altă rată, primul are rata 0) față de oracolul procesorului: pierderi ≤ 1e-3 relativ, greutăți ≤ 1e-3 (așteptat ~1e-5–1e-4: după 3 pași T414d dădea 8,2e-6, eroarea crește încet) | T418b |
| R5 | aceeași rulare cu rata fixă 1e-3 se depărtează de cea cu rata după ceas de **> 10 ×** abaterea față de oracol (rata chiar intră pe placă) | T418b |
| R6 | pasul 1 cu rata 0: greutățile după pasul 1 = cele de start **bit cu bit** (decay = 1, step_size = 0), dar m, v s-au mișcat | T418c |
| R7 | KGR1 F32: greutățile citite din placă → fișier → citite înapoi = **aceiași biți**; fișa (`ModelCard`) spune `f32`, cap legat, forma modelului; mărimea = antet + Σ rotunjit la 32 (4 · n) | T418d + test în crate |
| R8 | CALCUL #513: 148 de tensori, 98 032 128 de parametri → zona de date **392 128 512 o** (toți tensorii au 4·n multiplu de 32), antetul ~10 KiB fără tokenizer | test CALCUL |
| R9 | trunchierea fișierului oriunde → eroare, nu panică; un tensor Q8_0 la citirea F32 → refuz | test în crate |

Ce **nu** face G1: faza pe bucăți (G2), comanda OS (O1), scrierea pe disc (OS), paznicul de temperatură (doar
`stop_guard`, motivul vine din OS).

## 4. Rezultate (sesiunea 392, commit `acc0b17`)

Modelul T418: cel mic al pasului de aur (vocabular 256, context 32, E 64, 4 capete, 2 straturi), lot 2 × 32, N = 2,
AdamW 0,9 / 0,999 / 1e-8 / 0,1, tăierea 1,0; loturi aleatorii (de aceea pierderea stă la ~ln 256 = 5,55 — testul
verifică aritmetica, nu învățarea).

| # | Rezultat | Stare |
|---|---|---|
| R1 | 12 / 12 puncte, aceiași biți f64 ca Python (`run_loop::tests::r1_…`) | **CONFIRMAT** |
| R2 | 50 de pași; semnale după 10, 20, 30, 40, 50; niciun semnal final; `pasi_max` 7 → 7 pași + semnalul final (media 4,0) — și pe placa simulată (T418b) | **CONFIRMAT** |
| R3 | NaN / +inf / −inf la pasul 23 → oprit după 23 (logica); NaN pus în `ln.bias` pe placa simulată înainte de pasul 4 → oprit după pasul 4 (T418d) | **CONFIRMAT (SIMULARE)** |
| R4 | 50 × N = 2, rata alta la fiecare pas: pierderi 8,6e-8, greutăți **1,5e-6** față de oracol (prag 1e-3) | **CONFIRMAT (SIMULARE)**; prezisesem 1e-5–1e-4 → abaterea e de ~10 × mai mică decât am crezut (modelul mic, N = 2) |
| R5 | rata fixă 1e-3 față de rata după ceas: 1,05e-1 (= 70 000 × abaterea de la oracol) | **CONFIRMAT (SIMULARE)** |
| R6 | pasul 1 cu rata 0: greutățile = cele de start bit cu bit; m mișcat | **CONFIRMAT (SIMULARE)** |
| R7 | greutățile din placa simulată → KGR1 F32 (476 064 o) → citite înapoi = aceiași biți; fișa: `f32`, cap legat, forma modelului; bucățile scrise una după alta = fișierul întreg | **CONFIRMAT (SIMULARE)** |
| R8 | #513: 148 tensori, zona de date 392 128 512 o, antetul < 12 KiB (fără tokenizer) | **CONFIRMAT (CALCUL)** |
| R9 | fișierul tăiat (la fiecare 97 de octeți) → eroare; un tensor Q8_0 → refuz; alt model → refuz | **CONFIRMAT** |

Ce rămâne (nu e G1): G2 faza pe bucăți; O1 comanda OS (ceasul, discul, `progres.csv` din `Snapshot`, paznicul prin
`stop_guard`); P1 pe placă. **Nimic nou pentru placă**: niciun program, niciun registru; rata intră prin scalarii
`opt_step` de azi.

Cum se folosește din OS (schiță, pentru O1): `LongRun::new(cfg)`; la fiecare tură `next(secunde)` → `Step { step, lr }`:
`opt.lr = lr`, apoi listele `Accum::micro(.., &opt, step)` ca azi; după pas `after_step(pierdere, normă, secunde)` →
`Signal` = un rând în `progres.csv`, `Stop` = salvarea și sfârșitul; la final `finish(secunde)` → `rezultat.json`;
modelul: `kgr1::header_f32` + `kgr1::tensor_bytes` pe fiecare tensor citit din placă (`Plan::unflat`).
