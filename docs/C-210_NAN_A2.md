# C-210, nota centrului 24 dec 15:49 — NaN-ul nopții A2 (pasul 90.290)

Sesiunea Cyber-GPU 498, 24 dec 2026, 16:10–16:40 (ora României). Cloud, **fără placă**: nimic de aici nu a rulat pe RTX 3070 Ti.
Etichete: MĂSURAT (cifră de pe placă, din rapoartele OS), SIMULARE (`gpu-sim`), CITIT (cod citit), CALCUL / DEDUS.
Răspunsul pentru centru și OS: hub `integrare/cyber-gpu/C-210/raspuns_C-210_nota1549_NaN_A2.md`.

## 0. Ce știm deja (MĂSURAT, din rapoartele A2; citirea reviziei `echipa-25/e25-revizie-motor/NOAPTEA-A2.md` §2b)
- Pasul 90.290: pierderea **2,7153902 (număr)**, norma gradientului **NaN**. Pierderea raportată e media celor 4 micro-loturi,
  deci **drumul înainte a fost finit în toate patru**; stricat e doar drumul înapoi (sau norma).
- Normele de dinainte obișnuite (media 0,454, cea mai mare 0,674): oprire bruscă, nu o antrenare care fuge.
- Pe 801k (`36dee321`), la NaN OS-ul doar oprește: **nu citește `g`**, deci din rapoartele de azi nu se poate spune unde (CITIT,
  `gpu_i14.rs` r. 20102-20104 pe `main`).

- **Reluarea de la 16:03 (MĂSURAT, `ciclu-auto-20261224-1624.txt` r. 267, 1234, 1243):** din punctul 88.000, pasul 90.289 norma 0,576499 (la fel),
  apoi **pasul 90.290 iar NaN, cu aceeași pierdere 2,7153902** → pasul e determinist, cauza e în calcul. Punctul 88.000 rămâne pe disc.

## 1. Unde apare primul nefinit — `nvidia_ga104::nefinit::locate` (nou, oprit implicit)
- După un pas cu norma nefinită, `g` (gradientul adunat pe care s-a luat norma) e încă pe placă: `opt_step` doar îl citește
  (CITIT: `grad_accum.rs`, `opt_args`). Cu adunarea pe 4, `acc` ține suma micro-loturilor 0…2 (`g = acc + g` la ultimul).
- Drumul înapoi scrie gradienții de la cap spre intrare, iar un NaN / infinit coboară prin dX. Deci **primul tensor în ordinea
  drumului înapoi** care are un nefinit numește bucata unde a pornit: ultimul LN, apoi straturile de la ultimul la primul (în strat:
  MLP ieșire, MLP intrare, ln2, atenția ieșire, atenția intrare, ln1), apoi tabelul pozițiilor. Tabelul simbolurilor (legat de cap)
  e raportat aparte: primește cap-dW primul și intrarea la urmă — „doar el stricat” = la cap.
- `acc` curat și `g` nu = **ultimul micro-lot**; `acc` stricat = unul din micro-loturile de dinainte.
- Pentru OS: la nefinit, înainte de oprire, citește `g` și `acc` (2 × 392 MiB la 98 M de parametri; la ritmul punctelor de
  control de azi ~16 s fiecare, DEDUS din 990,8 s / 20 de puncte × 1,2 GiB), apoi `locate(arch, &g, Some(&acc))`, `verdict()` și
  `lines(8)` în raport. **Doar citiri de memorie deja citite la punctele de control: niciun registru, nicio comandă nouă.**
- Rândul de listă cerut (după legarea în OS, opțiunea `--nefinit-unde`): reluarea din punctul 88.000, exact ca cea de la 16:03,
  plus opțiunea; ceasul **30 min** (~11 min până la pasul 90.290 + citirea; CALCUL). Are rost: reluarea de la 16:03 a căzut iar la
  90.290 cu aceeași pierdere (§0). **Predicția (înaintea cifrei; regula = ce scrie `locate`):** primul nefinit în capul modelului (doar tabelul simbolurilor
  sau ultimul LN) 50 %; în ultimele 2 straturi 30 %; mai jos 20 %; un singur micro-lot 80 %.

## 2. Paza propusă — `opt_split` + `ScaleGuard` (nouă, oprită implicit; matematica după o depășire = decizia lui Kronos)
- **Pas sărit, fără program nou pe placă:** lista ultimului micro-lot se trimite în două bucăți, tăiată înaintea lui `opt_step`
  (drumul înapoi, `acc + g`, cele două lansări ale normei și produsul 1/S întâi; procesorul citește norma; `opt_step` doar dacă e
  număr). Un pas sărit lasă w, m, v și contorul `t` al lui AdamW cum erau; lotul se consumă (ca `GradScaler`).
- **Scara:** la nefinit S / 2; după 2.000 de pași buni la rând S × 2, **niciodată peste plafon = 16.384 (S de azi)**; podea 1.024;
  după 4 pași săriți la rând oprire, ca azi. Fără nicio depășire, pasul e **exact cel de azi** (aceleași lansări, aceeași ordine).
- **Ce schimbă matematica:** doar după o depășire (un lot sărit; câteva mii de pași cu S mai mic, deci altă rotunjire pe f16).
  Trece întâi pe la Kronos (regula A / B). Variantă mai mică, la alegerea lui: doar pasul sărit, S neschimbat.
- **Costul:** o trimitere în plus pe pas (procesorul așteaptă norma): ~0,1–1 ms din 278,6 ms (≤ 0,4 %, DEDUS, nemăsurat).
- **Pentru OS, la legare:** la `Skip` nu trimite `opt_step`, nu crește `t`, rescrie 1/(S·n) la `res + 16`, listele următoare cu
  S nou; S și contoarele gărzii intră în punctul de control (altfel reluarea pornește iar de la 16.384); rândul `guard.line()`.
- **Pentru brațul B (16 × 768, 3 × 8):** revizia socotește riscul de ~2 ori mai mare (micro-lot de 1.536 de rânduri). Recomand
  paza (cel puțin pasul sărit) înaintea nopții B, dacă Kronos o primește.

## 3. Predicțiile T512 (SIMULARE) și ce a ieșit
Scrise în sesiune înaintea rulării finale; N1 a rulat o dată înainte (în aceeași formă), N2–N5 după ce prima formă (S = 2²² ca să
depășească singur) a arătat că modelul plăcii **refuză intrări f16 nefinite** (`SIM: mm_tc: intrari invalide`): depășirea însăși
nu se poate face în SIMULARE, deci nefinitul e **PLANTAT** în `g` / `acc` după drumul înapoi.
| # | Predicția | Regula | Ieșit |
|---|---|---|---|
| N1 | lista tăiată la `opt_step` = lista întreagă | 3 pași × 4 micro-loturi: w, m, v și normele la bit | DA |
| N2 | un nefinit în `g` → norma nefinită, pasul sărit | `!norm.is_finite() && !applied` | DA (3 cazuri) |
| N3 | pasul sărit nu atinge w, m, v | octeții la fel ca înainte | DA |
| N4 | `locate` numește tensorul și micro-lotul | tensorul plantat; `Last` pentru `g`, `Earlier` pentru `acc`; tabelul simbolurilor → „la cap” | DA |
| N5 | după săritură nu rămâne nimic | pasul următor la S / 2 = pasul 1 al unei rulări noi la S / 2, la bit (w, m, v, norma) | DA |
- Pe forma `antrenare mini` (V 16.384, E 64, 2 straturi, lot 2 × 32, n = 4, S = 1.024), `tests/sim_c210_nefinit.rs`.
- Testele unitare `nefinit::tests` (4): ordinea drumului înapoi, primul nefinit, tabelul simbolurilor, garda (înjumătățire,
  creștere, plafon, podea, oprire).

## 4. Pentru OS (patch în `integration/cyber-universe/C-210_nota1549/`, NETESTAT în QEMU; `cargo check --features qemu-test` trece)
- **(3) `budget_513_line` / `phase_513_line`:** primesc `ran = losses.len()` (pașii care chiar au rulat; la NaN pasul stricat nu
  intră). `None` și `ran < steps` → „bugetul NU a fost atins: rularea s-a OPRIT INAINTE, după pasul {ran} din cei {steps}”.
- **(4) Coada după 2 ESUAT:** azi nu se poate reporni din hub fără să atingă cineva fișierul de stare (CITIT, `coada.rs`:
  `failures_in_a_row` merge înapoi până la un `GATA`; oricât s-ar șterge `coada: OPRITA`, cele două `ESUAT` rămân și OS-ul o
  oprește iar). Patch-ul: centrul scrie în **coada lui** (`placa/coada-os.md`) un rând `coada: REPORNITA dupa Q-<nr> · Adrian, ora`
  (doar cu „da”-ul lui Adrian); OS-ul nu mai numără eșecurile rândurilor ≤ `<nr>` și nu mai ține seama de un `coada: OPRITA` scris
  înaintea unui rând mai nou decât `<nr>`. Fișierul de stare rămâne scris doar de OS. Testul 8b în `self_test`.

## Surse
- Micikevicius et al., „Mixed Precision Training” (ICLR 2018) — ideea scării dinamice; `torch.cuda.amp.GradScaler` — comportamentul
  (pas sărit, S / 2, creștere după un șir de pași buni). Doar idei; codul e al nostru (`docs/PROVENANCE.md`).
