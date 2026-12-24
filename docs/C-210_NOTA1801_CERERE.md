# C-210, nota centrului 24 dec 18:01 — CERERE DE PROBĂ pentru NaN-ul lui A2 (rândurile de diagnostic)

Sesiunea Cyber-GPU 499, 24 dec 2026, 18:08–19:05 (ora României). Cloud, **fără placă**: nimic de aici nu a rulat pe RTX 3070 Ti.
Etichete: MĂSURAT (cifră de pe placă, din rapoartele OS), SIMULARE (`gpu-sim`), CITIT (cod citit), CALCUL / DEDUS.

Nota centrului: „De la voi aștept «CERERE DE PROBĂ» cu rândurile de diagnostic (fără scriere peste punctul 88.000): pornirea ei pe
placă e aprobată dinainte de Adrian (DECIZII 16:31).” Fișa reviziei de motor: hub `echipa-25/e25-revizie-motor/PAZA-NAN.md`
(§3 a, b; §1b; §2 P1). Poziția lui Kronos (`stare/kronos.md` 17:20): P5 (S = 8.192) „cu mențiune”, doar dacă proba (b) trece de 90.290.

## 0. Ce lipsește azi ca să se poată cere proba (CITIT, OS `main` @ `8b2923cc`)
- **`--nefinit-unde` nu e legat în OS** (predat la 16:25, `bed4c46`; starea OS e de la 15:55). Fără el, proba (a) nu citește nimic nou.
- **S e o constantă în OS** (`gpu_i14.rs:16034`, `let scale = ts::LOSS_SCALE_513;`): proba (b) cere o opțiune.
- **Nicio opțiune „nu scrie punct”**: rândul reluării are `--punct-513 4000`, iar semnătura punctului conține numărul de pași
  (`ckpt_513_signature`, r. 22290: `pasi {}`), deci rândul nu se poate scurta fără ca punctul 88.000 să fie refuzat. La proba (a) OS-ul
  se oprește la NaN înainte de 92.000 (nu scrie). **La proba (b), dacă trece de 90.290, rularea ajunge la 92.000 (~8 min după 90.290)
  și scrie punctul 92.000 PESTE 88.000.** Deci trebuie o oprire explicită, fără scriere: `--opreste-dupa-pas <N>` (nou, §2).

## 1. Ce e nou în bibliotecă (oprit implicit; folosit doar de rândurile probei)
- `nvidia_ga104::nefinit::probe_scale(s)`: S al unei probe = putere a lui 2 între `S_MIN` (1.024) și 16.384 (`LOSS_SCALE_513`), altfel refuz.
- `nvidia_ga104::nefinit::check_scale_pair(acc, plan, list, uploads, s)` (§1b al reviziei): **aceeași S** în cele două locuri — pragul
  din fiecare lansare a normei (`MAX_NORM × S × n`, ca `check_clip`) și cuvântul 1/(S·n) pe care procesorul îl scrie la `res + 16`.
  Dacă unul e făcut cu altă S (de ex. listele cu S nou, cuvântul vechi), refuz înainte de trimitere: tăierea nu mai poate deveni în tăcere
  de 2 ori prea strânsă sau prea largă. `ScalePair::line()` = rândul pentru raport.

## 2. Pentru OS (patch NETESTAT în QEMU, în `integration/cyber-universe/C-210_nota1801/`)
- `--scara-513 <S>`: în locul constantei; `probe_scale(S)`; aceeași variabilă la liste și la `mixed_uploads`; `check_scale_pair`
  înaintea primei trimiteri; rândul raportului `scara S = … : … aceeasi S: DA`. Fără opțiune: 16.384, ca azi (aceiași biți).
- `--opreste-dupa-pas <N>`: după pasul N rularea se oprește **fără punct de control și fără modelul final**; raportul spune
  `oprit dupa pasul N (--opreste-dupa-pas): niciun punct scris, punctul de pe disc neatins`. Se aplică și la oprirea la NaN.
- `--nefinit-unde`: legarea din nota 16:25 (`integration/cyber-universe/C-210_nota1549/`), **cu o completare găsită acum (CITIT,
  `gpu_i14.rs` r. 19914, r. 18445):** cu `--doua-locuri` pasul următor e trimis înainte, iar micro-lotul lui 0 scrie `g` / `acc`. La NaN
  pasul următor rulează deja pe greutăți NaN (`opt_step` le-a stricat, `PAZA-NAN.md` §0), deci citirea ar vedea tot gradientul NaN și
  `locate` ar spune „la cap” — greșit, fără niciun semn. Cu `--nefinit-unde`, pasul următor nu se mai trimite înainte (ca la
  `--norme-grupuri`): aceleași lansări în aceeași ordine, aceiași biți, doar mai încet.
- Locurile exacte (după modelul `--mareste-16`): `integration/cyber-universe/C-210_nota1801/README.md` (NETESTAT în QEMU).

## 3. CERERE DE PROBĂ (rândurile; centrul pune commit-ul OS după legare)
Pornire: aceeași ca reluarea de la 16:03 (`ciclu-auto-20261224-1624.txt` r. 4: punctul 88.000, pachetul S230). Rândul de bază `R` =
rândul de la r. 4, literă cu literă (`… --pasi-513 170000 --punct-513 4000 --rata-kronos --start-pachet --adunare-loturi-4 --ferestre-pachet --faza-bucati`).
- **(a) `ceas 30`, apoi `R --nefinit-unde --opreste-dupa-pas 90300`.** ~11 min până la 90.290 + citirea `g` / `acc` (~2 × 16 s).
- **(b) `ceas 30`, apoi `R --scara-513 8192 --opreste-dupa-pas 90400`.** ~11 min + 110 pași; trece de 90.290 sau nu.
- La (a): fără rândul `nefinit-unde: pasul urmator netrimis inainte` în raport, verdictul lui `locate` e NEVALID (§2).
- Ordinea: (a) apoi (b). Cele două pot sta în aceeași listă (amândouă pornesc din 88.000 și nu scriu nimic).
- **Fără nicio scriere:** dacă raportul nu are `niciun punct scris`, proba e NEVALIDĂ, iar punctul de pe disc trebuie verificat
  (SHA-256 fata de cel de dinainte) înainte de orice altă rulare.

## 4. Predicțiile (scrise înaintea cifrelor de pe placă; regula nu se schimbă)
- **(a)** — regula = ce scrie `locate`: primul nefinit în capul modelului (doar tabelul simbolurilor sau ultimul LN) 50 %; în ultimele 2
  straturi 30 %; mai jos 20 %; un singur micro-lot (`acc` curat) 80 % (aceleași ca la 16:25, `C-210_NAN_A2.md` §1).
  Pierderea pasului 90.290 iar 2,7153902 (95 %; altfel pasul nu mai e determinist și proba e de reluat).
- **(b)** — regula: „TRECE” = pașii 90.290…90.400 toți cu normă număr și pierdere număr; „CADE” = normă NaN la orice pas ≤ 90.400.
  Predicția: TRECE 65 % (revizia: 70 %). Dacă TRECE: depășirea era a unei valori cu scară (f16) → P5 / P2 / P3 sunt reparații;
  dacă CADE: nu e scara (de ex. 0 / 0), P1–P5 nu ajung, rămâne P0 / diagnosticul (a).
  Informativ: pașii 88.001–90.289 aproape, nu exact, cei de azi; pierderea medie pe 88.001–90.289 în ±0,002 de cea de azi (80 %).

## 5. T513 (SIMULARE) — predicțiile scrise înaintea rulării testului
Pe forma `antrenare mini` (ca T512; S = 1.024, n = 4), pasul mixt cu adunarea, la S și la S / 2:
| # | Predicția | Regula | Probabilitate |
|---|---|---|---|
| S1 | lista făcută la S / 2 trece `check_scale_pair` la S / 2 și e refuzată la S; cuvântul 1/(S·n) vechi cu liste noi = refuz | `Ok` / `Err` | 99 % |
| S2 | pragul tăierii, citit din listă la S / 2, e 1,000 pe media micro-loturilor | `clip_threshold(list, S/2, 4) == 1.0` | 99 % |
| S3 | norma (împărțită la S·n) la S / 2 = cea de la S | diferența relativă ≤ 1e-4 (bit cu bit: 40 %) | 90 % |
| S4 | după 3 pași, greutățile la S / 2 = cele de la S | ‖Δw‖ / ‖w‖ ≤ 1e-5 (bit cu bit: 30 %) | 85 % |

Schimbat înaintea rulării (nu regula): forma e S = 2.048 și S / 2 = 1.024, nu 1.024 / 512 — `probe_scale` refuză sub podea.

**Ce a ieșit (T513, SIMULARE, `tests/sim_c210_nefinit.rs`):**
| # | Ieșit | Cifra |
|---|---|---|
| S1 | **DA** | perechea la S / 2 trece; cele 3 amestecuri (verificată la S; liste noi + cuvânt vechi; liste vechi + cuvânt nou) refuzate |
| S2 | **DA** | `taierea la 1.000 pe media celor 4 micro-loturi (2 lansari ale normei)`, 1/(S·n) = 2,4414063e-4 (biți 0x39800000) |
| S3 | **DA** | norma pasului 1 la fel (1,522104979), pașii 2-3 diferă: cea mai mare diferență relativă 1,04e-5 ≤ 1e-4 (biți: nu) |
| S4 | **NU** | cel mai mare ‖Δw‖ / ‖w‖ pe tensor **1,48e-4** > 1e-5, la `straturi.0.atentie.in_proj_bias`; toate deplasările (bias-urile LN, atenție, MLP) ~3e-5…1,5e-4, greutățile mari ~1e-5 |
- **Ce înseamnă S4 (DEDUS):** după pasul 1 (norma la fel), greutățile diferă puțin, iar AdamW mărește diferențele mici ale gradienților
  mici (împarte la √v): bias-urile pornesc de la 0, deci ‖w‖ e mic și diferența relativă mare. Pe forma mini S / 2 = 1.024 e chiar podeaua
  (d(logits) lângă cel mai mic normal f16), deci cazul e **mai rău** decât la #513 cu 8.192 — dar arată că **P5 nu dă aceiași biți**:
  e o rotunjire diferită, nu aceeași rețetă. Asta se potrivește cu poziția lui Kronos („cu mențiune”) și cu PAZA-NAN §2 P2 (subnormalele f16).
- Regula S4 nu se schimbă după cifră; testul păstrează doar cifra măsurată (finită, < 1e-3) ca să se vadă o schimbare a rotunjirii.
