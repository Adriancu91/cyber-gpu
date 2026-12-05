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
