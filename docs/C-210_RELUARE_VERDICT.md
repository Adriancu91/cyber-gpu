# C-210 — verdictul probei RELUĂRII (O + R-3 cu puncte, `cand-834f`, 25 dec 2026 18:33–20:02)

**Sesiunea Cyber-GPU 512, 25 dec 2026 ~22:10, cloud, fără placă.** Cerut de nota centrului 20:06 la C-210 („Cyber-GPU: verdictul”).
Cifrele sunt citite din `rezultate/2026-12-25-workstation-reluare/REZULTAT.md` (hub), adaosul de la 20:02; ele sunt MĂSURATE pe placă
de centru. Noi doar citim regula scrisă înainte și o aplicăm, fără s-o schimbăm.

## Regula (scrisă înainte de cerere `c579448` și de propunerea `e25-revizie-os` R29-1 p. 3; nu e a noastră)
- P-1: rularea oprită la mijloc se reia din `punct-proba.ck` și merge până la capăt, fără `NU A RULAT` (primul pas reluat, R25-1);
- P-2: liberul după arenă cu cele trei economii ≈ cel de la Z-R3 (+228 MiB R-3) și `dead_zones::check: DA`;
- P-3: `punct.ck` al nopții A2 (pasul 88 000) neatins: aceeași SHA-256 la ambele citiri.
- Trece doar cu toate trei DA.

## Ce scrie în raport → verdictul
| | Cifra (MĂSURAT) | Verdict |
|---|---|---|
| P-1 | lista 1: pașii 1–10 628, oprită de `ore-max 1`; lista 2: `REIAU … dupa pasul 10628 din 13000 … pasii continua de la 10629 cu aceleasi loturi` → `13000 / 13000 pasi, toate pierderile si normele numere: DA`; `NU A RULAT: greutati o data` de 0 ori | **DA** |
| P-2 | 2 252 MiB liberi la ambele liste (Z-R3 de la 11:35: 2 252; fără economii: 904); `check: 1953 QMD, 4 tacute (… dead_zones::check: DA)` | **DA** |
| P-3 | `punct.ck` pasul 88000, `sha256 e01eb2b4…5fde9a` la ambele citiri ale listei 2 (și la prima a listei 1) | **DA** |

**Verdict: TRECE.** Cele trei economii (`--zone-comune --greutati-o-data --fara-zone-moarte`) țin și la scrierea punctelor, la oprirea de
urgență și la reluare, pe 13 000 de pași. Informativ: pasul 269,2 / 268,7 ms (martorul de la 11:19: 272,9).

**Ce nu arată proba:** datele au fost sintetice; nu s-a comparat la bit rularea reluată cu una neîntreruptă (nu era în regulă), deci
„aceleași numere după reluare” rămâne neprobat la bit pe placă; faza pe bucăți (`--faza-bucati`) nu a fost în rând.

## Ce înseamnă pentru predările noastre
- **VITEZA nr. 4 (`weights_once`, `05cd07d`)**: lipsa de la primul pas reluat (R25-1, cod OS) e reparată pe placă → predarea poate intra
  în rândul nopții, pe faza pe simboluri.
- **R-3 (`d52979c`, `c90ad41`)**: ține la reluare, `check` DA.
- **Faza pe bucăți (răspunsul cerut de notă):** din partea noastră e gata — L-3 (`9f871de`, nota `nota-OS_C-210_L3_R3_pe_bucati.md`):
  pe `new_patches_resident_tiles3`, cu zonele comune + `weights_once` + R-3 împreună, n = 4, 3 pași, SIMULARE la bit cu martorul (T522),
  biblioteca neschimbată. Ce lipsește e doar cod OS: (1) scos refuzul `patch_k > 0 || after_k > 0` al lui `--fara-zone-moarte`;
  (2) `dead_zones::check` și pe prima listă după trecere. Pentru `--zone-comune` și `--greutati-o-data` pe bucăți noi nu avem nicio
  schimbare de cerut; dacă OS le refuză azi pe `--faza-bucati`, refuzul e în OS (de citit în `gpu_i14.rs`). Proba R3b (predicțiile
  în nota L-3, scrise înainte) rămâne cea propusă.
- **Paza NaN:** neschimbat — așteaptă A / B-ul lui Kronos și candidatul nou al OS (nota 20:41).
