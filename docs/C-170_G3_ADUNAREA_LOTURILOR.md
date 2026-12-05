# C-170 G3 (b) — adunarea loturilor în motor (planul + predicțiile, scrise ÎNAINTE de cod)

**Sesiunea 388, 5 decembrie 2026, în cloud, FĂRĂ placă.** Comanda: `COMENZI.md` din hub, C-170 punctul 7 (b): „gradientul
adunat pe k felii, AdamW o dată; aceeași matematică, oracol PyTorch cu `adunare`, ca rețeta laboratorului (lot 12 × adunare 8)
să poată rula la noi”. Coada permanentă C-157 nu mai are nimic de comparat de pe placă acum (`--proba-gol-lansari`, `-wsf` /
`-wsu` n-au rulat; C-180 așteaptă „da”-ul lui Adrian), deci iau acest punct, care nu cere placa.

De ce acum: rețeta care a atins ținta în laborator (S148, „scurt-40” la 50 de minute) folosește **adunare 8**; fără adunare,
motorul nostru nu poate rula aceeași rețetă (lot 12 × 8 = 96 de rânduri pe pasul optimizatorului nu încap ca un singur lot).

## 1. Ce face PyTorch (specificația)

`cyberspace/module/model_trepte.py`, `pas_optimizator`: `zero_grad`; pentru fiecare din cele N loturi `(loss / N).backward()`
(gradientele se adună în `.grad`, în ordinea loturilor); apoi `clip_grad_norm_(1.0)` și **un singur** `optimizer.step()`.
Pierderea raportată = media celor N pierderi.

## 2. Cum o facem pe placă (fără program nou)

Toate bucățile există deja în `train_step::Plan`:
- `forward_backward(loss_scale)` primește deja factorul pierderii: `xent` scrie `dlogits = (softmax − țintă) · loss_scale / rânduri`.
  Cu `loss_scale = 1/N` și **N putere a lui 2**, `(1/N)/rânduri` = `fl(1/rânduri)/N` **exact**, iar tot drumul înapoi e liniar
  în dlogits (produse, sume, LayerNorm înapoi, GELU înapoi, atenția înapoi) → fiecare gradient iese **exact** `g_i / N`
  (înmulțirea cu o putere a lui 2 nu rotunjește, cât timp nu coborâm în numerele subnormale). Exact ce face `(loss/N).backward()`.
- Zona nouă `acc` (4 · n_params octeți), după arenă. Micro-lotul 1 scrie gradientele **direct în `acc`** (același plan, cu
  `g = acc`); micro-loturile 2 … N−1 scriu în `g` și apoi `vadd acc = acc + g`; ultimul scrie în `g` și `vadd g = acc + g`.
  Adunarea e la stânga, în ordinea loturilor, ca în PyTorch (adunarea IEEE e comutativă, deci `acc + g` = `g + acc` bit cu bit).
- Apoi neschimbat: cele două lansări ale normei (`gnorm`), tăierea la 1,0 și `opt_step` pe `g`, o singură dată.
- Fără copiere, fără zerouri între micro-loturi (rândurile din `emb_pozitie` pe care nu le scrie nimeni rămân 0 în ambele zone).
- Loturile vin prin locurile de lot existente (`with_batch_slots` / `rebatch` / `batch_uploads`); pierderile fiecărui micro-lot
  se citesc după el (media o face procesorul, ca azi).

Ce adaug (doar adăugări, interfața veche neatinsă): în `train_step.rs` două funcții publice care despart `Plan::step` în
„drumul înainte + înapoi cu factorul dat” și „optimizatorul”, plus lansarea `vadd` publică; modulul nou `grad_accum.rs`
(lista de lansări pe micro-loturi, zona `acc`, ce urcă procesorul o dată). Doar pe planul F32 de referință („pasul de aur”);
pașii de producție (`--pas-q8…`) vin într-un pas următor, după ce asta trece.

## 3. Predicțiile (scrise înainte de cod)

| # | Ce prezic | Cum se verifică | Încredere |
|---|---|---|---|
| A1 | `grads_only(1.0)` + `opt_only` = `Plan::step` lansare cu lansare (aceleași cbuf-uri, aceleași grile, aceleași etichete), pe planul simplu și pe cel cu lipiri + recalcul | test pe listă | 95 % |
| A2 | adunare N = 1 = pasul obișnuit, bit cu bit (aceeași listă) | test pe listă | 95 % |
| A3 | adunare N = 2 cu **același lot de două ori** = pasul obișnuit pe acel lot, **bit cu bit** (pierderi, norme, greutățile după 3 pași), în SIMULARE | SIMULARE, forma `antrenare mini` | 80 % (riscul: un pas aproximativ al simulării care nu e liniar în gradient) |
| A4 | adunare N = 4 pe loturi diferite, 3 pași ai optimizatorului: față de oracolul procesorului (PyTorch: `loss/N`, sumă la stânga, tăiere, AdamW) abaterea relativă a greutăților < 1e-3 și pierderile < 1e-3 (toleranța OS de la T204) | SIMULARE + oracol | 85 % |
| A5 | numărul de lansări pe pasul optimizatorului = N · L_înapoi + (N − 1) `vadd` + L_opt (pe `antrenare mini`: L_opt = 3) | test | 95 % |
| A6 | N = 0, N = 3, N = 6 refuzate (doar puteri ale lui 2: altfel `g/N` nu mai e exact); `acc` nu se suprapune cu arena | test | 95 % |
| A7 | costul pe placă (CALCUL, nu măsurat): fiecare `vadd` peste #513 citește 2 · 4 · n_params și scrie 4 · n_params ≈ 1,18 GB → ~2,0–2,6 ms la 450–600 GB/s; la adunare 8 = 7 `vadd` ≈ 14–18 ms pe pasul optimizatorului, față de 8 micro-pași × ~70 ms ≈ 560 ms → ~3 %. Memoria nouă: `acc` = 4 · n_params ≈ 392 MB la #513 | calcul în test | 70 % |

Dacă A3 ratează: caut pasul neliniar (nu slăbesc testul); dacă A7 se dovedește prea scump pe placă, pasul următor ar fi
`dW += ` direct în programele gradientelor (fără `vadd`), cu martor în aceeași pornire.

## 4. Ce e nou pentru placă

Nimic încă: aceleași programe ca pasul de aur (inclusiv `vadd`), doar o zonă în plus în VRAM. Nu se cere nicio probă pe placă
până nu e legată și calea de producție (pas următor).

## 5. Rezultatele (sesiunea 388, după cod) — T414, `crates/nvidia-ga104/tests/sim_c170_g3_accum.rs`

| # | Ce a ieșit | Stare |
|---|---|---|
| A1 (T414a) | `grads_only(1.0)` + `opt_only` = `Plan::step` lansare cu lansare, pe planul simplu și pe cel cu lipiri + recalcul, la `adamw_513` (pașii 1, 7) și `sgd` | **CONFIRMAT** (test pe listă) |
| A2 (T414b) | adunare 1 = `Plan::step`, aceeași listă; zero octeți în plus | **CONFIRMAT** |
| A3 (T414c) | adunare 2 cu același lot de două ori = pasul obișnuit, **bit cu bit**: pierderi, norme și toate greutățile după 3 pași, pe ambele planuri | **CONFIRMAT** (SIMULARE) |
| A4 (T414d) | adunare 4 pe 12 loturi diferite, 3 pași: pierderile = oracolul (abatere 0), greutățile la **8,2e-6** (prag 1e-3), pe ambele planuri; și diferă clar de pasul fără adunare | **CONFIRMAT** (SIMULARE + oracol) |
| A5 (T414b) | lansări = N · L_înapoi + (N − 1) + 3, pentru N = 2, 4, 8 | **CONFIRMAT** |
| A6 (T414b) | N = 0, 3, 6, 12, 128 refuzate; micro-lot în afara pasului, pasul 0 și numărul greșit de planuri refuzate; `acc` aliniat, după arenă | **CONFIRMAT** |
| A7 (T414e) | #513: 98 032 128 de parametri → `acc` **392,1 MB**; un `vadd` mută 1,18 GB → **1,96–2,61 ms** la 600–450 GB/s | CALCUL (nemăsurat) |

**Concluzie:** motorul (pasul de aur F32) poate face acum pasul optimizatorului pe 2, 4, 8 … micro-loturi cu exact matematica
lui PyTorch (`loss / N`, sumă în ordine, tăiere, AdamW o dată). La rețeta laboratorului (adunare 8) costul socotit e 7 `vadd`
≈ 14–18 ms pe pasul optimizatorului (~3 % din 8 micro-pași) și 392 MB de VRAM.

**Pasul următor (nu în sesiunea asta):** aceeași adunare pe pașii de producție (`--pas-q8…`, `step_mixed`): acolo gradientele
trec prin zona pe 8 biți și prin pasul AdamW cu umbra f16 — de verificat că factorul 1/N ajunge exact la `xent` și că scara
de pe coloane nu se schimbă; apoi nota pentru OS cu rândul de probă (martor fără adunare în aceeași pornire).

---

## 6. Pasul 2 — adunarea pe pasul mixt (drumul spre `--pas-q8…`): planul + predicțiile, scrise ÎNAINTE de cod (sesiunea 389)

**Sesiunea 389, 5 decembrie 2026, 19:15, în cloud, FĂRĂ placă.** Pe placă n-a venit nimic nou de comparat
(`--proba-gol-lansari`, `-wsf` / `-wsu` n-au rulat; C-180 așteaptă „da”-ul lui Adrian), deci continui coada cu pasul 2.

### 6.1 Problema

Pasul de producție nu e o listă simplă: `step_mixed` → împachetarea P3p → `v10_step::finish` → `v10_head` →
`q8_train::plan` / `finish` → încă 10+ rescrieri (`-wq`, `-wqa`, `-cst`, `-csw`, `-pp`, `-wsf`, `-pmax` …). Dacă aș face
câte o listă „doar gradiente” pentru fiecare micro-lot, fiecare rescriere ar trebui să accepte o listă fără optimizator
(unele, ca `-wqa`, se leagă chiar de `opt_step`). Prea fragil.

### 6.2 Ideea: același pas, tăiat în două la începutul optimizatorului

1. **Nu împart pierderea la N, ci scara de la final.** Pasul mixt înmulțește deja d(logits) cu S (putere a lui 2) și,
   la optimizator, compară norma cu S·1,0 și împarte coeficientul cu S (`1/S` scris de procesor la `res + 16`). Pentru
   adunare: drumul înapoi rămâne **exact cel de azi, cu S**, iar optimizatorul primește **S·N** (norma comparată cu
   S·N·1,0, `1/(S·N)` la `res + 16`). Suma `S·g₁ + … + S·g_N` = S·N × (media lui PyTorch, `Σ gᵢ/N`), **exact** (puterile
   lui 2 nu rotunjesc), deci norma și coeficientul ies aceleași. Bonus: valorile f16 din drumul înapoi nu scad de N ori
   (cu `loss/N` ar coborî spre numerele f16 subnormale).
2. Funcție nouă `Plan::step_mixed_accum(recipe, opt, step, S, N)` = `step_mixed` cu drumul înapoi pe S și optimizatorul
   pe S·N. La N = 1 e **exact** `step_mixed`. Lista ei trece prin **toate rescrierile de azi neschimbate** (e o listă
   de pas întreagă, ca azi).
3. Tăietura: prima lansare a optimizatorului (eticheta `opt:` — `opt:norma-parti` la AdamW). Tot ce e înainte =
   „drumul înainte + înapoi”; de acolo încolo = optimizatorul (și ce rescrierile pun după el, de ex. rotunjirea
   greutăților pe 8 biți de la `-wqa`).
4. Ca la pasul de aur: micro-lotul 0 rulează **partea dinainte** a pasului făcut pe planul cu `g = acc`; micro-loturile
   1 … N−2 partea dinainte a pasului normal + `vadd acc = acc + g`; ultimul partea dinainte + `vadd g = acc + g` +
   **partea de după** (optimizatorul, o dată). Pe placă: OS-ul împachetează lanțul de două ori (planul cu `g` și cel cu
   `g = acc`) și trimite din fiecare doar QMD-urile de care e nevoie; cele două `vadd` stau într-o zonă mică separată.
5. Cântarul: greutățile nu se schimbă între micro-loturi, deci ce se reface la începutul fiecărui pas (copiile f16 ale
   greutăților, copiile pe 8 biți) dă aceiași octeți de fiecare dată — corect, doar puțin timp în plus.

**În sesiunea asta:** pașii 1–4 pe pasul mixt (`mm_tc`, `mm_tc_gelu`) în SIMULARE, pe forma `antrenare mini`, la nivel
de listă (`Accum::micro_mixed`). Lanțul întreg de producție (tăietura găsită pe QMD-uri după toate rescrierile,
zona `g = acc`) = pasul 2b, într-o sesiune următoare, cu predicțiile lui (M8–M10 de mai jos, scrise acum).

### 6.3 Predicțiile (scrise înainte de cod)

| # | Ce prezic | Cum se verifică | Încredere |
|---|---|---|---|
| M1 | `step_mixed_accum(…, S, 1)` = `step_mixed(…, S)`, lansare cu lansare; `Accum::micro_mixed` la N = 1 = `step_mixed` | test pe listă | 95 % |
| M2 | pentru N = 2, 4, 8: partea de dinaintea tăieturii e **identică** cu a lui `step_mixed(S)` (lansare cu lansare); partea de după are aceleași lansări, doar pragul normei S·N·1,0 diferă; partea de după = 4 lansări (`norma-parti`, `norma-taiere`, `descalare`, `pas`) | test pe listă | 90 % |
| M3 | N = 2 cu **același lot de două ori** = pasul mixt obișnuit pe acel lot, **bit cu bit**: pierderile, greutățile după 3 pași, iar norma din `res[0]` = exact 2 × norma pasului obișnuit (SIMULARE, planul simplu și cel cu ambele lipiri) | SIMULARE | 80 % (riscul: `+1e-6` din numitorul tăierii; prezic că se pierde în rotunjire, norma scalată fiind ≫ 16) |
| M4 | N = 4 pe 12 loturi diferite, 3 pași: față de oracolul procesorului (`loss/N`, sumă, tăiere, AdamW) pierderile în `MIX_TOL_LOSS_REL` (1e-3) și greutățile în `MIX_TOL_W_REL_NORM` (1e-3); abaterea greutăților ≤ 3 × cea a pasului mixt fără adunare față de oracolul lui (același punct de plecare) | SIMULARE + oracol | 80 % |
| M5 | partea dinainte a planului cu `g = acc` nu scrie **niciun octet** în zona `g` (verificat pe memoria simulării: `g` umplut cu un tipar înainte, neschimbat după) | SIMULARE | 90 % |
| M6 | refuzuri: N nu e putere a lui 2, S·N > 2²⁴, N > 64; micro-lot în afara pasului; pasul 0 | test | 95 % |
| M7 | `mixed_uploads` pentru adunare = `1/(S·N)` la `res + 16` (o funcție nouă, `Accum::mixed_uploads`); cu `1/S` (greșeala probabilă a legării) testul vede greutăți diferite (tăierea de N ori prea slabă) | SIMULARE (plantat) | 90 % |
| M8 (2b) | după tot lanțul `--pas-q8` (#513, CALCUL pe zonă): tăietura = primul QMD al programului `gnorm`; după el doar `gnorm`, `gnorm`, descalarea, `opt_step` și ce pune `-wqa` după optimizator (rotunjirea greutăților); niciun produs al gradientelor | test pe zonă | 75 % |
| M9 (2b) | lanțul împachetat pe planul cu `g = acc`: partea dinainte nu atinge `g` (aceeași probă ca M5, pe lanțul q8 al modelului mic) | SIMULARE | 70 % (riscul: o rescriere care ia adresa gradientelor din altă parte decât lista) |
| M10 (2b) | costul (CALCUL): zona de control dublă la #513 + 2 lansări `vadd` pe micro-lot; aceleași ~2,0–2,6 ms pe `vadd` ca la A7 | calcul | 70 % |

Dacă M3 ratează doar din `+1e-6`: notez abaterea exactă (în ulp) și nu slăbesc testul fără să scriu de ce. Dacă M5
ratează: tăietura e greșită sau planul cu `g = acc` scapă o adresă — se repară înainte de orice notă pentru OS.

### 6.4 Rezultatele (sesiunea 389, după cod) — T415, `crates/nvidia-ga104/tests/sim_c170_g3_accum_mixed.rs`

Forma `antrenare mini`, S = 1024, planul simplu și cel cu ambele lipiri (`mm_tc_gelu` în listă), rezident + `rebatch`.

| # | Ce a ieșit | Stare |
|---|---|---|
| M1 (T415a) | `step_mixed_accum(…, 1)` = `step_mixed`; `micro_mixed` la N = 1 = `step_mixed` (pașii 1 și 5) | **CONFIRMAT** |
| M2 (T415a) | N = 2, 4, 8: partea dinaintea tăieturii identică cu `step_mixed`; după ea aceleași 4 lansări (`norma-parti`, `norma-taiere`, `descalare`, `pas`), diferă doar cele două ale normei (pragul S·N); micro-lotul 0 = partea dinainte a planului cu `g = acc` | **CONFIRMAT** |
| M3 (T415b) | N = 2 cu același lot de două ori: pierderile și toate cele 1 150 720 de greutăți **bit cu bit** egale cu pasul mixt obișnuit după 3 pași; norma = **exact 2 ×** (4 698,35 / 2 349,18 …) — `+1e-6` s-a pierdut în rotunjire, cum am prezis | **CONFIRMAT** (SIMULARE) |
| M4 (T415c) | N = 4 pe 12 loturi, 3 pași: pierderile la 3,0e-6 de oracol (prag 1e-3), greutățile la **4,47e-4** (prag 1e-3); pasul mixt fără adunare față de oracolul lui: 4,55e-4 → adunarea nu adaugă abatere | **CONFIRMAT** (SIMULARE + oracol) |
| M5 (T415d) | micro-lotul 0 (planul cu `g = acc`) nu schimbă niciun octet din `g` (tipar pus înainte, identic după); `acc` scris, finit | **CONFIRMAT** (SIMULARE) |
| M6 (T415a) | refuzate: N = 0, 3, 6, 128; S nu e putere a lui 2; S·N > 2²⁴; micro-lot 4 din 4; pasul 0 | **CONFIRMAT** |
| M7 (T415e) | cu `1/S` în loc de `1/(S·N)`: **greutățile NU se depărtează de 10 ori** (7,4e-4 față de 4,5e-4) — prezicerea mea era greșită: AdamW nu vede aproape deloc un factor constant pe gradient (doar ε-ul lui îl simte). Greșeala se vede sigur pe **coeficientul** citit de `opt_step` (`res + 20`): exact 4 × mai mare la pasul 1 (0,000642 față de 0,000160). Testul verifică acum coeficientul, iar greutățile doar „mai departe de oracol” | **RATAT ca formulare** (greșeala e prinsă, dar pe alt semn) |
| M8 (T416, pasul 2b început) | lanțul pe 8 biți al modelului mic (`step_mixed_accum` → împachetarea P3p în trepte → `q8_train::finish_wq`, ca T368b): tăietura găsită pe QMD-ul primei lansări `opt:`; după ea **doar** `gnorm`, `gnorm`, descalarea (`mm_train` 1×1×1), `opt_step` — copiile pe 8 biți ale greutăților (`-wq`) stau la începutul pasului, deci se refac la fiecare micro-lot (aceiași octeți) | **CONFIRMAT** pe lanțurile `-wq` și `-wqa` (`finish_wq_dyx`) (CALCUL pe zonă + SIMULARE) |
| M9 (T416, `-wq` și `-wqa`) | lanțul împachetat a doua oară pe planul cu `g = acc` (cu zonele lui pe 8 biți și tabelele lui, care numesc `acc`): partea dinainte nu atinge `g`; N = 2 cu același lot = pasul pe 8 biți obișnuit **bit cu bit** (pierderi, 2 502 144 greutăți, 3 pași), norma exact 2 × | **CONFIRMAT** (SIMULARE) |
| M10 | costul: aceleași `vadd` ca la A7 (~2,0–2,6 ms la #513, CALCUL); mărimea zonei de control dublate nemăsurată | CALCUL parțial |
| — | rescrierile din lanțul implicit al OS-ului care nu sunt în T416: `-cst`, `-csw`, `-lns`, `-pp`, `-wsf` / `-wsu`, `-pmax`, `-rw`, capul v10 | **NETESTAT** (pasul 2c) |

**Concluzie:** pe pasul mixt (`mm_tc`) adunarea pe N micro-loturi e gata în SIMULARE: drumul înapoi neatins (aceeași
listă), optimizatorul pe S·N, iar N = 2 cu același lot dă exact pasul obișnuit. Lecția M7: o greșeală de scară la AdamW nu se
vede în greutăți — OS-ul trebuie să verifice coeficientul (`res + 20` · S · N ∈ (0, 1]).

**Pasul următor (2c):** aceeași probă (M8 + M9, N = 2 același lot = pasul obișnuit bit cu bit) pe lanțul implicit al OS-ului,
rescriere cu rescriere (`-wq` și `-wqa` sunt deja făcute în T416): `-cst` / `-csw` (sumele pe coloane), `-lns`, `-pmax`,
`-pp`, `-wsf` / `-wsu`, `-rw`, capul v10. Abia după ea, nota OS cu rândul de probă
(martor fără adunare în aceeași pornire).

## 7. Pasul 2c — aceeași probă pe restul lanțului pe 8 biți: planul + predicțiile, scrise ÎNAINTE de cod (sesiunea 390)

**Sesiunea 390, 5 decembrie 2026, 20:20, în cloud, FĂRĂ placă.** Pe placă n-a venit nimic nou (`--proba-gol-lansari`,
`-wsf` / `-wsu` n-au rulat; C-180 așteaptă „da”-ul lui Adrian), deci continui cu 2c.

**Ce e implicit azi în OS** (os-601): `--pas-q8` = `-wq` + `-wqa` + `-cst` + `-pmax`. Opțiuni: `-csw`, `-lns`, `-pp`,
`-wsf` / `-wsu`. `-rw` = NU (PREDAREA `b356c7c`), `-pmax2` scos din coadă. Capul v10 e alt lanț (`plan_v10_head`) —
rămâne pentru pasul 2d.

**Cum:** aceeași probă ca T416 (N = 1 față de N = 2 cu același lot, 3 pași, modelul mic, lanțul împachetat a doua oară
pe planul cu `g = acc`, cu zonele și tabelele lui, la 64 MiB distanță), dar lanțul e cel al lui T385 / T389
(`sim_run_q8_y`: `finish_wq_dyx` → `finish_cst` → [`finish_csw` → `finish_lns`] → [`finish_pp`] → [`finish_pmax`] →
[`finish_wsu` / `finish_wsf` / `finish_rows_w`]), pornit din `step_mixed_accum`. Patru cazuri:

| Caz | Lanțul | De ce |
|---|---|---|
| T417a | `-wqa -cst -pmax` | **lanțul implicit al OS-ului de azi** |
| T417b | `-wqa -cst -csw -lns -pp -pmax -wsf` | toate opțiunile care pot veni implicite, una peste alta |
| T417c | `-wqa -cst -pmax -wsu` | alternativa lui `-wsf` |
| T417d | `-wqa -cst -rw` | `-rw` (respins pe placă, dar în bibliotecă; ca să știm că nu strică dacă revine) |

### 7.1 Predicțiile (scrise înainte de cod)

| # | Ce prezic | Cum se verifică | Încredere |
|---|---|---|---|
| M11 | în toate cele 4 cazuri, după tăietură (QMD-ul primei lansări `opt:`) stau **doar** `gnorm`, `gnorm`, descalarea (`mm_train`), `opt_step`: `colsum_tab` (`-cst`) se pune înaintea primului `gnorm`, deci înaintea tăieturii; copiile greutăților (`-wsf` / `-wsu` / `-rw`) stau la începutul pasului | test pe zonă | 85 % |
| M12 | micro-lotul 0 (lanțul pe `g = acc`) nu schimbă niciun octet din `g`, în toate cazurile — inclusiv sumele pe coloane (`-cst`, `-csw`, `-lns`), care scriu în partea de bias a gradientelor | SIMULARE | 75 % (riscul: o zonă care ia adresa gradientelor din tabelul altui lanț) |
| M13 | N = 2 cu același lot = pasul pe 8 biți obișnuit al aceluiași lanț, **bit cu bit** (pierderi, toate greutățile, 3 pași), norma exact 2 ×, în toate cele 4 cazuri | SIMULARE | 80 % |
| M14 | zonele lanțului pe `g` și ale celui pe `g = acc` nu se suprapun (la 64 MiB distanță), iar contorul lui `-wsf` rămâne 0 după fiecare micro-lot (altfel al doilea micro-lot ar porni din contor greșit) | test + SIMULARE | 85 % |

Dacă M12 ratează pe un caz: rescrierea aceea citește o adresă de gradient din altă parte decât lista — se repară (sau se
notează pentru OS „nu se combină cu adunarea”) înainte de orice notă. Dacă M13 ratează doar pe `-pmax` sau `-wsf`: caut
o stare care rămâne între micro-loturi (maxime parțiale, contor).

### 7.2 Rezultatele (sesiunea 390, după cod) — T417, `crates/nvidia-ga104/tests/sim_c168_p3_treapta_pe_lansare.rs`

Modelul mic, S = 1024, 3 pași, N = 1 față de N = 2 cu același lot; pregătirea plăcii simulate mutată în `board_q8_full`
(aceeași pentru `sim_run_q8_y`; T385e trece neschimbat).

| Caz | M11 după tăietură | M12 `g` neatins | M13 bit cu bit (pierderi, 2 502 144 greutăți, norma 2 ×) | M14 zone / contor | Stare |
|---|---|---|---|---|---|
| T417a `-wqa -cst -pmax` (**implicit OS**) | `gnorm, gnorm, mm_train, opt_step` | da | da (9,732143 / 9,12507 / 8,67881; norma 10 000,218 = 2 × 5 000,109) | da / — | **CONFIRMAT** (SIMULARE) |
| T417b `-wqa -cst -csw -lns -pp -wsf` | idem | da | da | da / zona `-wsf` identică cu cea scrisă după fiecare parte | **CONFIRMAT** (SIMULARE) |
| T417c `-wqa -cst -pmax -wsu` | idem | da | da | da / — | **CONFIRMAT** (SIMULARE) |
| T417d `-wqa -cst -rw` | idem | da | da | da / — | **CONFIRMAT** (SIMULARE) |
| T417e `-wqa -cst -pp -pmax` | idem | da | da | da / — | **CONFIRMAT** (SIMULARE) |

**Două greșeli ale mele, prinse de teste (nu ale bibliotecii):** (1) primul T417b avea `-pmax` peste `-csw` / `-wsf` —
biblioteca refuză corect („perechile nu au q8_wmax / q8_wscale / q8_wq de azi”), exact cum OS-ul le tratează ca excluse;
cazul a fost refăcut fără `-pmax` și am adăugat T417e (`-pp -pmax`). (2) Verificam zona `-wsf` ca „numai zerouri”, dar
ea are și anteturi; semnul corect = zona arată exact ca la scriere (contoarele înapoi la 0).

**Concluzie:** adunarea pe N micro-loturi merge pe **lanțul implicit al OS-ului** (`--pas-q8` = `-wq -wqa -cst -pmax`) și pe
toate opțiunile lui de azi, în SIMULARE: tăietura e aceeași peste tot (după ea doar optimizatorul), lanțul pe `g = acc`
nu atinge `g`, iar N = 2 cu același lot dă exact pasul obișnuit. **Încă netestat:** capul v10 (`plan_v10_head`, pasul 2d)
și placa.

**Pasul următor:** 2d (capul v10) — sau, dacă OS-ul leagă acum, rândul de probă din nota
`integration/cyber-universe/C-170_G3_adunarea-pe-lantul-q8.md`.

## 8. Pasul 2d — adunarea cu capul v10 (lanțul de producție al OS-ului): planul + predicțiile, scrise ÎNAINTE de cod (sesiunea 393)

**Sesiunea 393, 5 decembrie 2026, 23:30, în cloud, FĂRĂ placă.** OS-ul a întrebat (`idei/2026-12-05-cyber-universe-p6-366-adunare-cap-v10.md`):
în OS `--pas-q8` gol = `-v3 -v10 -cap -wq -wqa -cst -pmax`, deci capul v10 e mereu acolo, iar martorul fără cap cade pe
lanțul vechi `-v2`. Răspunsul nostru = varianta (a): facem pasul 2d acum, ca OS-ul să lege adunarea direct pe lanțul de producție.

**Lanțul (ordinea din OS, `gpu_i14.rs`, citită, și din T353 / T388):** `step_mixed_accum` → P3p în trepte →
`q8_train::plan` → `plan_v10_head` + `v10_step::finish` (logit pe `mm_tc_v10_nt`, `lnf` pe `ln_fwd_h16`, o `f16_copy` a
tabelului simbolurilor după copiile lotului) → `v10_head::plan(…, dx = true)` + `finish` (cap-dW pe `mm_tc_v10_tn`, cap-dX pe
`mm_tc_v10n_nn`) → `v10_xent16::finish` → `v10_xent_o16::finish` → `finish_wq_dyx` (cu `n_in` = copiile capului) →
`finish_cst` → [opțiuni] → `finish_pmax` / ultima rescriere. Testul T419 = T417 cu `head: true` în `ChainX`
(aceleași zone: lanțul pe `g` și cel pe `g = acc`, la 64 MiB, fiecare cu copiile lui f16 ale capului).

| Caz | Lanțul | De ce |
|---|---|---|
| T419a | cap + `-wqa -cst -pmax` | **`--pas-q8` gol de azi (producția)** |
| T419b | cap + `-wqa -cst -pmax -wsu` | opțiunea cu `-pmax` |
| T419c | cap + `-wqa -cst -csw -lns -pp -wsf` | celelalte opțiuni, una peste alta |

### 8.1 Predicțiile (scrise înainte de cod)

| # | Ce prezic | Cum se verifică | Încredere |
|---|---|---|---|
| M15 | după tăietură (QMD-ul primei lansări `opt:`) stau tot **doar** `gnorm`, `gnorm`, descalarea (`mm_train`), `opt_step`: rescrierile capului ating doar înainte / cap-dW / cap-dX / eroarea, iar `f16_copy` stă la începutul pasului | test pe zonă | 85 % |
| M16 | micro-lotul 0 (lanțul pe `g = acc`) nu schimbă niciun octet din `g` — și cap-dW pe `mm_tc_v10_tn` (gradientul tabelului de simboluri, legat) scrie în `acc` | SIMULARE | 75 % (riscul: planul capului ia adresa dW din altă parte decât lista) |
| M17 | N = 2 cu același lot = pasul obișnuit al aceluiași lanț cu cap, **bit cu bit** (pierderi, toate greutățile, 3 pași), norma exact 2 ×, în toate cele 3 cazuri | SIMULARE | 80 % |
| M18 | zonele celor două lanțuri (inclusiv copiile f16 ale capului) nu se suprapun; contorul `-wsf` rămâne 0 | test + SIMULARE | 85 % |
| M19 | N = 1 cu cap = N = 1 fără cap (T417a), bit cu bit pe pierderi și greutăți (capul pe v10 dă aceiași biți, ca la T342 V5 / T353 Q3) — în cazul a | SIMULARE | 65 % (n-a fost niciodată simulat capul împreună cu `-wqa -cst -pmax`) |

Dacă M16 ratează: capul nu se combină cu adunarea până la reparare — nota pentru OS spune asta, nimic de legat. Dacă doar
M19 ratează: notez abaterea (nu e o condiție pentru adunare; martorul OS-ului e oricum `--pas-q8` cu cap).

### 8.2 Rezultatele (sesiunea 393, după cod) — T419, `crates/nvidia-ga104/tests/sim_c168_p3_treapta_pe_lansare.rs`

Modelul mic, S = 1024, 3 pași, N = 1 față de N = 2 cu același lot; capul pus ca în OS (`ChainX.head`, programele capului
pe placa simulată prin `add_cap_programs`, mutate din `board_q8_cap` — T353 trece neschimbat, T417 la fel).

| Caz | M15 după tăietură | M16 `g` neatins | M17 bit cu bit (pierderi, 2 502 144 greutăți, norma 2 ×) | M18 zone / contor | capul a rulat (tn / nn / o16 / h16) | Stare |
|---|---|---|---|---|---|---|
| T419a cap + `-wqa -cst -pmax` (**producția**) | `gnorm, gnorm, mm_train, opt_step` | da | da (9,732143 / 9,12507 / 8,67881; norma 10 000,218 = 2 × 5 000,109) | da / — | 9 / 9 / 9 / 0 (3 pași × 3 micro-loturi) | **CONFIRMAT** (SIMULARE) |
| T419b cap + `-wqa -cst -pmax -wsu` | idem | da | da | da / — | 9 / 9 / 9 / 0 | **CONFIRMAT** (SIMULARE) |
| T419c cap + `-wqa -cst -csw -lns -pp -wsf` | idem | da | da | da / contor 0 | 9 / 9 / 9 / 0 | **CONFIRMAT** (SIMULARE) |
| M19 (T419a) cu cap = fără cap, N = 1 | pierderi, norme și toate greutățile aceiași biți | — | — | — | — | **CONFIRMAT** (SIMULARE) |

**Concluzie:** adunarea pe N micro-loturi merge și pe **lanțul de producție al OS-ului** (`--pas-q8` gol = cap v10 + `-wqa
-cst -pmax`), în SIMULARE: capul (inclusiv cap-dW, gradientul tabelului de simboluri legat) scrie în `acc` pe lanțul
`g = acc`, nimic din cap nu stă după tăietură, iar N = 2 cu același lot dă exact pasul obișnuit. Răspunsul pentru OS la
P6-366 = **(a)**, se poate lega acum pe lanțul care rulează. Pe placă: nimic.
