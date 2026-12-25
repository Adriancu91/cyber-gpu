# C-210, nota centrului 25 dec 10:05 — paza P3 legată cu GR-1…GR-3 (revizia de motor `GARDA-REFACERE.md`)

Sesiunea Cyber-GPU 506, 25 dec 2026, 10:09– (ora României). Cloud, **fără placă**: nimic de aici nu a rulat pe RTX 3070 Ti.
Etichete: MĂSURAT (cifră de pe placă), SIMULARE (`gpu-sim`), PROCESOR (test pe gazdă, fără modelul plăcii), CITIT (cod citit), CALCUL.
Ce am citit: hub `echipa-25/e25-revizie-motor/gata/economie-motor/GARDA-REFACERE.md` (sesiunea 29), `NEFINIT-A.md` §2–§5,
`echipa-25/e25-revizie-os/RUNDA-5.md` R25-1, `R3-LEGAT-OS.md` L-1; OS `gpu_i14.rs` r. 18435-18450, 20293-20297, 22668-22690 (CITIT,
doar citire; nu scriu în OS). Predicțiile de la §3 sunt scrise **înaintea** codului și a testului T519; regulile nu se schimbă după cifre.

## 1. Ce cere nota și ce e al nostru
| Punctul | Al cui | Ce fac aici |
|---|---|---|
| (1) R25-1 / L-1: la reluare `k == 0` în loc de `k == start` („NU A RULAT”, check-ul R-3 sărit) | cod OS (reparația e a reviziei OS, `reparatii-5/R25-1/`) | Nimic de cod la noi. Observația pentru paza P3: refacerea pasului k trece iar prin `prepare(k)`; tot ce e „o dată pe rulare” trebuie legat de `start`, nu de 0, altfel la proba G1–G4 (care **se reia** din punctul 88.000) aceeași greșeală. Deci rândul pazei **nu** ia `--zone-comune --greutati-o-data --fara-zone-moarte` până la R25-1 (ca nota). |
| (2) GR-1…GR-3, de legat odată cu paza, înaintea probei ei | bibliotecă (bucățile pure) + OS (legarea) | Adaug în `nefinit.rs` (doar adăugat, oprit implicit): GR-1 cuvântul 1/(S·n) urmărit și **citit înapoi**; GR-2 norma împărțită la S-ul **pasului**; GR-3 cele trei chei ale punctului; plus GR-6 (pierderea nefinită = normă NaN) și GR-7 / GR-8 (refuzul dinainte). GR-4 / GR-5: doar în nota OS (sunt ordinea buclei OS). |
| (3) `NEFINIT-A.md` §2–§5 pentru verdictul NaN | — | §2–§4 au intrat în verdictul 504 (`C-210_NAN_VERDICT_A.md`); §5.2 = `qkv_columns` (T518). Rămâne §5.4 (contorul scărilor pe 8 biți căzute la 1,0 = K3): e pe placă, nu pe gazdă — îl trec în coadă ca propunere, fără cod azi. |

## 2. Bucățile noi (în cuvinte)
- **GR-1 `InvScaleWord`:** ține minte cu ce S a fost scris și **confirmat** cuvântul de la `res + 16`. `to_write(S)` dă octeții când S s-a
  schimbat (înjumătățire **și** dublare), altfel nimic. `confirm(octeții citiți de pe placă, S)` trece doar dacă sunt exact 1/(S·n);
  `require(S)` refuză trimiterea unui pas la S dacă cuvântul nu e confirmat pentru S. `check_scale_pair_read_back` = `check_scale_pair`
  pe octeții **citiți**, nu pe cei pe care procesorul i-ar scrie (golul spus de revizie: azi funcția trece fără să știe dacă s-a scris ceva).
- **GR-2 + GR-6 `ScaleGuard::after_step(norma_scalata, pierderea, n)`:** norma = res[0] / S_pasului / n, cu S-ul **pasului** (cel de
  dinaintea verdictului), apoi verdictul ca `after_norm_redo`; o pierdere nefinită face norma NaN (ca oprirea de azi, r. 20329).
- **GR-3 `ScaleGuard::meta()` / `ScaleGuard::resumed(...)`:** cheile `scara`, `garda_buni`, `garda_refaceri`; lipsă = plafonul / 0 / 0
  (punctele vechi se citesc ca azi). Refuz: S nu e putere a lui 2 între podea și plafon, `garda_buni` ≥ `grow_after`, sau un punct scris
  în mijlocul unei refaceri.
- **GR-7 / GR-8 `guard_flags_ok(doua_locuri, v10_opt)`:** paza refuzată dinainte, cu mesaj, cu `--doua-locuri` sau `--pas-v10-opt*`.

## 3. Predicțiile T519 (scrise înainte)
Pe forma `antrenare mini` din T512 / T513 (4 micro-loturi), cu S = 2 048 și S / 2 = 1 024 ca T513. Regula: fiecare rând trece doar
dacă se vede exact ce scrie.
| # | Ce | Predicția | Încredere |
|---|---|---|---|
| G1 | SIMULARE, **fără depășire**: cuvântul scris o singură dată prin `InvScaleWord` (ca OS-ul azi), 3 pași = lista întreagă de azi | w, m, v și normele **la bit**; `to_write` dă octeți doar la primul pas | 97 % |
| G2 | SIMULARE, valoare nefinită PLANTATĂ la pasul 1, refacere la S / 2 **fără** rescrierea cuvântului (golul GR-1) | octeții citiți de pe modelul plăcii sunt 1/(2 048·4); `confirm` și `check_scale_pair_read_back` **refuză**; pasul trimis totuși dă w **diferit** de o rulare nouă la S / 2 (biții nu se potrivesc) | 90 % |
| G3 | SIMULARE, aceeași plantare, refacere **cu** `to_write` + `confirm` | cuvântul citit = 1/(1 024·4) la bit; pasul refăcut = primul pas al unei rulări noi la S / 2, w, m, v **la bit** | 92 % |
| G4 | PROCESOR, GR-2: după o refacere și un pas bun la S / 2 | norma raportată = res[0] / (1 024·4), nu / (2 048·4); la refacere norma e NaN | 98 % |
| G5 | PROCESOR, GR-3: un șir de 60 de norme (cu 3 depășiri, `grow_after` = 5), punct la fiecare 7 pași buni, reluare din fiecare | verdictele de după reluare = cele ale rulării neîntrerupte, toate; lipsă = 2 048 / 0 / 0; cele 4 refuzuri refuză | 95 % |
| G6 | PROCESOR, GR-6 + GR-7 / GR-8 | normă 1,0 cu pierdere ∞ → `Redo`; cele 3 combinații cu `--doua-locuri` / `--pas-v10-opt` refuzate, cea fără ele trece | 98 % |

## 4. Pentru OS (NETESTAT în QEMU): `integration/cyber-universe/C-210_nota1005/README.md`

## 5. Rezultatele T519 (după cod; regula de la §3 neschimbată)
| # | A ieșit | Verdict |
|---|---|---|
| G1 | 3 pași cu cuvântul scris o dată = lista de azi, w, m, v și normele **la bit**; `writes` = 1 (SIMULARE) | **DA** |
| G2 | cuvântul citit `0x39000000` = 1/(2 048·4); `confirm`, `check_scale_pair_read_back`, `require` **refuză**; pasul trimis totuși: norma la fel (6 234,542, e făcută înaintea optimizatorului), dar **1 149 727 din 1 150 720** valori ale lui w diferite de o rulare nouă la S / 2 (SIMULARE, valoare PLANTATĂ) | **DA** — greșeala GR-1 e reală și se vede doar în greutăți |
| G3 | cuvântul citit `0x39800000` = 1/(1 024·4); `confirm` DA; pasul refăcut = primul pas al unei rulări noi la S / 2, w, m, v **la bit**, 0 valori diferite (SIMULARE, PLANTAT) | **DA** |
| G4 | după refacere, norma 0,75 pe S = 1 024 (pe S-ul de la pornire ar fi ieșit 0,375); la refacere NaN (PROCESOR) | **DA** |
| G5 | 8 reluări, toate pe același drum cu rularea neîntreruptă; un punct scris cu S = 1 024; lipsă = 2 048 / 0 / 0; cele 4 refuzuri refuză (PROCESOR) | **DA** — cinstit: **prima rulare a testului a picat** din vina codului meu: refuzam `garda_buni ≥ grow_after` și la plafon, unde numărul crește mai departe (`after_norm` nu-l golește acolo). Am îndreptat **codul** (refuzul doar sub plafon) și cazul de refuz (`scara` 1 024, `garda_buni` 5); regula G5 („aceleași verdicte; 4 refuzuri refuză”) n-am schimbat-o. |
| G6 | normă 1,0 cu pierdere ∞ → `Redo` la 1 024; cele 3 combinații cu `--doua-locuri` / `--pas-v10-opt` refuzate, cea fără ele trece (PROCESOR) | **DA** |

Alte verificări: fmt, clippy `-D warnings`, build no_std, T512 3/3 și T513 (fișierul SIMULARE întreg, 5/5, cu `Rig` schimbat doar prin adăugare: `word_each_step`), T518 2/2, `--lib nefinit` 5/5.
**NOT TESTED pe placă.** Nimic nou pentru placă (niciun registru, nicio comandă, niciun program): bucățile intră pe placă doar prin legarea OS a lui `--garda-scara`.
