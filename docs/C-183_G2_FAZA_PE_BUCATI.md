# C-183 G2 — Faza pe bucăți (K = 4): oracolul procesorului, apoi placa (SIMULARE)

Sesiunea Cyber-GPU 394, 6 dec 2026, de la ~00:10 (ora României), în cloud, FĂRĂ placă. Pasul G2 din
`docs/C-183_ANTRENARI_IN_OS.md` §4 (lipsa L4). Nimic de aici nu rulează pe RTX 3070 Ti.

Marcaje: **CITIT**, **DEDUS**, **PROPUS**, **SIMULARE** (doar pe modelul `gpu-sim`), **CALCUL**, **PROCESOR** (CPU contra CPU).

## 1. Ce face (specificația, CITITĂ din repo-ul Kronos)

`cyberspace/module/model_trepte.py` (S135, Patch-Level Training, arxiv 2407.12665):

- fereastra fazei pe bucăți are `context + K` simboluri; `n = (context + K) / K − 1` (= `context / K`, 128 la #513);
  `blocuri = fereastra[:, :(n+1)·K]` → `[lot, n+1, K]`; intrarea = `blocuri[:, :n]`, țintele = `blocuri[:, 1:]`;
- `_GPTTrepte.inainte_bucati`: `x = emb_token(blocuri).mean(dim=2) + emb_pozitie(arange(n))`, apoi **aceleași**
  straturi, `ln`, capul legat → logits `[lot, n, V]` (fără parametri noi);
- `pierdere_bucati`: `−log_softmax(logits).gather(-1, tinte [lot, n, K]).mean()` — media pe `lot · n · K` termeni;
- `pas_optimizator`: identic cu faza pe simboluri (pierderea ÷ N, tăierea 1,0, același AdamW, nerepornit la trecerea
  bucăți → simboluri); bucla (G1, `run_loop::Phase::Patches`) alege faza după ceas.

Derivatele (DEDUS, scrise aici ca să fie verificate de teste, nu crezute):
- `d logits[r, :] = (softmax(logits[r]) − (1/K)·Σ_j onehot(tinte[r, j])) / (lot·n)`;
- `d emb_token[s, :] += (1/K)·dx[r, :]` pentru fiecare apariție `(r, j)` a simbolului `s` în bucata de intrare `r`
  (de două ori dacă apare de două ori în aceeași bucată), plus partea capului legat;
- `d emb_pozitie[i, :] = Σ_b dx[b·n + i, :]` (ca azi, cu T = n).

## 2. Ce scriu (PROPUS; doar adăugări, nimic redenumit)

**Pasul (a), sesiunea 394 — oracolul procesorului:**
- `gpu_compute::train::PatchBatch` (ferestrele `[lot, (n+1)·K]`, `n`, `K`) și `PatchBatch::from_windows`
  (aceeași tăiere ca `pierdere_pe_bucati`);
- `embed_patch_rows` / `embed_patch_back_rows` (media celor K încorporări: sumă f64, ÷ K, rotunjită o dată la f32, apoi
  `+ pos` în f32; înapoi: pentru fiecare rând și fiecare simbol distinct din bucată, `dx · (c/K)` adunat în f64 — c = de câte ori apare în bucată; c/K exact pentru K putere a lui 2 — rotunjit o dată);
- `softmax_xent_k` (K ținte pe rând, f64, ca `softmax_xent`);
- `loss_and_grad_patches` (F32, ca `loss_and_grad`) — rețeaua dintre încorporări și logits e **aceeași funcție** ca la
  simboluri (`forward` / `backward` primesc acum `x` de la început și gradientul logit-urilor din afară; refactorizare
  internă, interfața publică neschimbată);
- `golden_run_phases` — `p` pași pe bucăți, apoi `s` pași pe simboluri, același AdamW 513 + tăierea 1,0;
- unealta `tools/pas-bucati/pas_bucati.py` (PyTorch pe procesor, importă **neschimbate** `_GPTTrepte` și
  `pierdere_bucati` din o copie a repo-ului Kronos) → `crates/gpu-compute/tests/date/pas_bucati_mic/`, cu SHA-256;
- T420 (`crates/gpu-compute/tests/c183_g2_patches.rs`).

**Pasul (b), sesiunile următoare — placa (SIMULARE):** programele NAK `emb_fwd_k` (media celor K + poziția),
`xent_k` (K ținte; varianta `xent_o16` a lanțului de producție), `emb_back` refolosit (rândurile listate pe apariție;
scara 1/K — exactă pentru K putere a lui 2 — fie într-o variantă `-DSCALE`, fie înmulțită în `dx` înainte); lista
pasului pe bucăți în `train_step` (`Plan::step_patches`), T = n = 128 (atenția merge deja la T multiplu de 64).
Predicțiile pasului (b) (registre, lansări, octeți) se scriu în §5 ÎNAINTE de codul lui.

## 3. Predicțiile pasului (a) (scrise ÎNAINTE de cod)

| # | Predicția | Cum se verifică |
|---|---|---|
| B1 | K = 1: `loss_and_grad_patches` = `loss_and_grad` pe același lot **bit cu bit** (pierderea și toți tensorii) | T420a, MIC, lotul pasului de aur |
| B2 | K = 4 cu fiecare bucată făcută din același simbol de 4 ori (intrare și ținte): = `loss_and_grad` pe lotul simbolurilor bucăților (T = n) **bit cu bit** (media a 4 copii e exactă; `dx/4` adunat de 4 ori în f64 = `dx`) | T420b |
| B3 | `softmax_xent_k` = media celor K apeluri `softmax_xent` (o coloană de ținte pe rând): pierderile ≤ 1e-12 relativ, `dlogits` ≤ 1 ulp f32 | test în crate |
| B4 | față de PyTorch (codul Kronos neschimbat, F32, procesor, MIC, lot 2, fereastra 36, K = 4, n = 8): pierderea pasului 1 ≤ `TOL_LOSS_REL` (1e-5), gradientul pasului 1 ≤ `TOL_GRAD_ABS` (1e-5) și ≤ `TOL_GRAD_REL_NORM` (1e-3) pe fiecare tensor — aceleași praguri ca T151 | T420c |
| B5 | trecerea: 5 pași pe bucăți + 5 pe simboluri (lotul pasului de aur), AdamW 513 nerepornit: cele 10 pierderi ≤ 1e-5 relativ, greutățile după pasul 5 și 10 ≤ `TOL_ADAMW_W_ABS` (1e-4); așteptat mult sub (~1e-7, ca T151) | T420c |
| B6 | martorul: aceeași rulare cu AdamW **repornit** la pasul 6 se depărtează de PyTorch peste prag la greutăți (testul chiar vede trecerea) | T420c |
| B7 | ferestre greșite (lungimea nu e (n+1)·K, n = 0, n > context, simbol ≥ V) → eroare, nu panică | test în crate |
| B8 | CALCUL #513 (context 512, K = 4, lot 6): 128 de poziții pe fereastră → 768 de rânduri pe micro-lot în loc de 3 072 — capul (matmul + `xent`) și straturile pe ¼ din rânduri, aceleași simboluri văzute pe pas (6 · 512) | test CALCUL |

Ce **nu** face pasul (a): nimic pe placă, niciun program nou, niciun registru.

## 4. Rezultate pasul (a) (sesiunea 394, commit `c8c2545`) — PROCESOR, nimic pe placă

Datele PyTorch: `tools/pas-bucati/pas_bucati.py` (torch 2.15.0+cpu, 1 fir, algoritmi deterministici) cu
`module/model_trepte.py` din repo-ul Kronos **neschimbat**, greutățile de start ale pasului de aur mic; 2 ferestre × 36
(sămânța 1183), K = 4, n = 8; 5 pași pe bucăți + 5 pe simboluri; 1,6 MB în `crates/gpu-compute/tests/date/pas_bucati_mic/`,
fiecare fișier verificat cu SHA-256 din `reteta.json` în test (85 din 85).

| # | Rezultat | Verdict |
|---|---|---|
| B1 | K = 1 = pasul pe simboluri **bit cu bit** (pierderea 44,193806 și toți tensorii) | CONFIRMATĂ |
| B2 | bucăți din același simbol × 4 = pasul pe simboluri (T = 8) **bit cu bit** (pierderea 40,727215, toți tensorii) | CONFIRMATĂ |
| B3 | `softmax_xent_k` față de media a 4 × `softmax_xent`: pierderi 0 (identice), `dlogits` ≤ 1 ulp | CONFIRMATĂ |
| B4 | față de PyTorch / Kronos: pierderea pasului 1 26,742098 (PyTorch 26,742096), gradientul pasului 1: abs 8,3e-7, normă relativă 1,4e-6 (praguri 1e-5 / 1e-3) | CONFIRMATĂ |
| B5 | cele 10 pierderi ≤ 8,6e-8 relativ; greutățile după pasul 5: 8,8e-6, după pasul 10: 1,1e-5 (prag 1e-4) — sub prag, dar **nu** „~1e-7” cum scrisesem: T151 (simboluri, AdamW) dă tot 1,05e-5 la pasul 10; AdamW mărește diferențele mici unde gradientul e aproape 0 (`in_proj_bias`) | CONFIRMATĂ (pragul); subestimarea „~1e-7” greșită |
| B6 | martorul AdamW repornit la pasul 6: 4,2e-4 față de PyTorch (> prag 1e-4 și > 10 × rularea bună) — testul vede trecerea cu același AdamW | CONFIRMATĂ |
| B7 | ferestre / simboluri / forme greșite → eroare, nicio panică | CONFIRMATĂ |
| B8 | #513: n = 128, 768 de rânduri pe micro-lot (lot 6) în loc de 3 072, aceleași 3 072 de simboluri văzute | CONFIRMATĂ (CALCUL) |

Refactorizarea internă (`forward_from` / `backward_from`) nu schimbă nimic la pasul pe simboluri: T151 (PyTorch, 10 pași
SGD și AdamW) dă aceleași cifre ca înainte; T418 (bucla G1 pe placa simulată) trece.

**Ce înseamnă:** avem acum, pe procesor, pasul fazei pe bucăți așa cum îl face Kronos (aceeași pierdere, aceleași
derivate, aceeași trecere la simboluri fără repornirea optimizatorului), verificat față de PyTorch cu codul lui Kronos.
E oracolul față de care se va măsura placa la pasul (b).

## 5. Pasul (b) — predicțiile plăcii

### 5.1 `emb_fwd_k` (sesiunea 394, scrise ÎNAINTE de program)

Programul (PROPUS, `tools/nak/emb_fwd_k.comp`): un fir pe (rând, coloană), blocuri de 64 pe coloană, grila
[⌈C/64⌉, n, B]; citește simbolurile **direct din ferestre** (bucata i a textului b începe la `(b·(n+1) + i)·K`, deci
placa primește doar ferestrele, aceleași și pentru ținte); `a = 0; a += emb[tok_j, k]` pentru j < K (lanț `fadd.ftz`),
apoi `x = a · inv_k + pos[i, k]` cu `inv_k` dat de driver (fără împărțire și fără `RCP` pe placă). Argumentele: tok, emb,
pos, x, C, n, K, inv_k (48 de octeți de constante).

| # | Predicția | Cum se verifică |
|---|---|---|
| E1 | NAK îl compilează: ≤ 24 de registre, 0 memorie locală / partajată, o buclă; aritmetica `fadd.ftz` + (`ffma.ftz` sau `fmul.ftz` + `fadd.ftz`) | dump-ul NAK |
| E2 | pentru K putere a lui 2, `ffma(a, 1/K, p)` = `fadd(fmul(a, 1/K), p)` (înmulțirea exactă) → modelul procesorului nu depinde de ce alege NAK; cu K = 1 = `emb_fwd_gpu` **bit cu bit** | test în crate |
| E3 | SIMULARE: lansat prin pushbuffer + QMD în modelul procesorului de comenzi (MIC, B = 2, n = 8, K = 4, C = 64) → x = modelul procesorului **bit cu bit**; rândurile din afara grilei neatinse | T421 |
| E4 | față de oracolul `embed_patch_rows` (suma în f64): ≤ 1e-6 absolut pe greutățile de start ale pasului de aur (lanțul f32 de 4 termeni ~N(0,1): ≤ 3 rotunjiri de ~2⁻²³·4, apoi ÷ 4) | T421 |
| E5 | `Args::cbuf` refuză adrese 0, C / n / K = 0, n sau B peste limita grilei, `inv_k` ≠ 1/K | test în crate |
| E6 | nimic nou pentru placă în afară de program: niciun registru, aceeași cale de lansare | citire de cod |

### 5.2 Rezultate `emb_fwd_k` (sesiunea 394) — COMPILAT, rulat doar în SIMULARE

Mesa 25.0.7 reconstruit în cloud; `emb_fwd` recompilat a ieșit **identic** (aceeași sumă SHA-256), deci unealta e aceeași.
`emb_fwd_k.sm86.sass`: 55 de instrucțiuni, 19 registre, SHA-256 `c43b8b289ce052ad8ae9261a22689827e956c6ebb28fa2419ae2a32423c8738d`.

| # | Rezultat | Verdict |
|---|---|---|
| E1 | 19 registre, 0 memorie locală / partajată, o buclă cu un `fadd.ftz`, la sfârșit **`ffma.ftz a, c[0x54], pos`** (NAK a unit înmulțirea cu adunarea); nicio `mufu`, barieră, atomică | CONFIRMATĂ |
| E2 | K = 1 = `emb_fwd_gpu` **bit cu bit**; `ffma(a, ¼, p)` = `fadd(fmul(a, ¼), p)` pe 200 000 de perechi — **doar cât a/4 e număr normal**: sub 2⁻¹²⁶ FTZ-ul produsului le desparte (predicția mea nu spunea asta; modelul procesorului urmează exact `ffma`, cum a ales NAK, deci nu contează pentru rezultat) | CONFIRMATĂ, cu limita scrisă |
| E3 | placa simulată = modelul **bit cu bit** (MIC, ferestrele lui T420; și C = 96, B = 3, n = 5, un simbol repetat); nimic scris după x | **PASS (SIMULARE)** |
| E4 | față de oracolul `embed_patch_rows`: 2,4e-7 maxim (849 din 1 024 valori identice); C = 96: 2,4e-7 | **PASS (SIMULARE)** |
| E5 | `Args::cbuf` refuză adrese 0, C / n / K / B = 0, n sau B > 65 535; `inv_k` îl calculează `Args` (1/K), deci nu poate fi dat greșit — partea „`inv_k` ≠ 1/K” din predicție nu se aplică | CONFIRMATĂ (reformulată) |
| E6 | un singur program nou, niciun registru, aceeași cale de lansare | CONFIRMATĂ |


### 5.3 `xent_k` (sesiunea 394, scrise ÎNAINTE de program)

Programul (PROPUS, `tools/nak/xent_k.comp`, fișier nou — `xent.comp` rămâne neatins): `xent` (bucla de bază, 256 de fire,
un bloc pe rând) cu **K ≤ 4 ținte** citite din ferestre (bucata i + 1 a textului b, la `(b·(n+1) + i + 1)·K`), grila
[n, B] (rândul b·n + i fără împărțire). Pentru fiecare k: `p = e^(z−m)·(1/s)`; c = câte ținte sunt k; dacă c > 0,
`p = p − c·inv_k`; `d = p · scale`. Pierderea rândului: `L = ln s + m` o dată, apoi `l = Σ_j (L − z[t_j])` în ordinea j,
`loss = l · inv_k`; o țintă ≥ V → NaN. Argumentele: logits, ferestre, dlogits, loss, V, scale, n, K, inv_k. Lanțul de
producție (`xent_o16` / capul f16) se face după ce pasul întreg merge pe F32.

| # | Predicția | Cum se verifică |
|---|---|---|
| X1 | NAK: ≤ 32 de registre, 32 o memorie partajată, aceleași `MUFU.EX2` / `LG2` / `RCP` ca `xent`, 0 memorie locală | dump-ul NAK |
| X2 | modelul procesorului cu K = 1 = `xent_gpu256` **bit cu bit** (d și pierderea) | test |
| X3 | SIMULARE: placa simulată = modelul **bit cu bit** (logit-urile fazei pe bucăți ale lui T420, B = 2, n = 8, V = 256, K = 4; plus un rând cu aceeași țintă de 2 ori și unul cu toate 4 la fel) | T422 |
| X4 | față de oracolul `softmax_xent_k`: d ≤ 1e-6 absolut (scale = 1/16), pierderea ≤ 1e-5 absolut (pierderi ~27) | T422 |
| X5 | `Args::cbuf` refuză K = 0 sau K > 4, n / B / V = 0, adrese 0, scale nefinit | test în crate |

### 5.4 Rezultate `xent_k` (sesiunea 394) — COMPILAT, rulat doar în SIMULARE

`xent` recompilat a ieșit **identic** (aceeași sumă). `xent_k.sm86.sass`: 382 de instrucțiuni, 20 de registre,
SHA-256 `20167552d52778e8dcc7e2bdec530eb3b8a531399d7b60e5022d7fe532810bc4`.

| # | Rezultat | Verdict |
|---|---|---|
| X1 | 20 de registre, 32 o partajată, o barieră, `MUFU.EX2` / `LG2` / `RCP` ca `xent`, 0 memorie locală; NAK: numărul țintelor → `i2f`, negat, **`ffma.ftz −c, inv_k, p`**, apoi `fmul.ftz` cu scara; pierderea `ffma(lg2, ln 2, m)`, lanțul de `fadd.ftz`, `fmul.ftz` cu `inv_k` — exact ordinea scrisă | CONFIRMATĂ |
| X2 | modelul cu K = 1 = `xent_gpu256` **bit cu bit** (V = 1, 255, 256, 300, 1 000) | CONFIRMATĂ |
| X3 | placa simulată = modelul **bit cu bit** (logit-urile fazei pe bucăți din T420; un rând cu aceeași țintă de 2 ori, unul cu toate 4 la fel); o țintă ≥ V → NaN doar pe rândul ei | **PASS (SIMULARE)** |
| X4 | față de `softmax_xent_k`: d 7,5e-9, pierderi 1,6e-6 (pierderea medie ~28) — mult sub prag | **PASS (SIMULARE)** |
| X5 | `Args::cbuf` refuză K = 0 / > 4, n / B / V = 0, adrese 0, scara nefinită | CONFIRMATĂ |

**Ce rămâne din pasul (b):** încorporările înapoi (`emb_back` refolosit: rândurile pe apariție + scara 1/K, sau o
variantă), lista pasului pe bucăți în `train_step` (`emb_fwd_k` → straturile cu T = n → capul → `xent_k` → înapoi →
`gnorm` → `opt_step`) și pasul întreg pe placa simulată față de `loss_and_grad_patches`; apoi varianta f16 a capului
(lanțul de producție).


### 5.5 `emb_back_k` și pasul întreg pe bucăți (sesiunea 395, scrise ÎNAINTE de cod)

**Programul (PROPUS):** `emb_back.comp` cu `-DSCALE` → `emb_back_k` (sursa e una; fără `-DSCALE` aceiași octeți ca azi).
Singura schimbare: un `float scale` în constante (0x58) și suma segmentului înmulțită o dată cu el, la sfârșit:
`g = a · scale` (scrie) sau `g = g + a · scale` (adaugă). Lista simbolurilor pe bucăți (`EmbSegments::patch_tokens`,
în `gpu_compute::layer`): un segment pe simbol distinct din bucățile de intrare (crescător), cu rândul r = b·n + i
trecut **o dată pentru fiecare apariție** (deci de 2 ori dacă simbolul apare de 2 ori în bucată), rândurile crescător.
Atunci `Σ dx · 1/K` = exact formula `Σ_r dx[r] · c_rs / K` (pentru K putere a lui 2 înmulțirea cu 1/K e exactă cât
rezultatul e număr normal). Pozițiile rămân pe `emb_back` (scrie, fără scară, T = n).

| # | Predicția | Cum se verifică |
|---|---|---|
| K1 | `emb_back` recompilat din sursa cu `#ifdef` = **aceiași octeți** (`fca7b007…`); `emb_back_k`: ≤ 20 de registre, 0 memorie locală / partajată, bucla de `fadd.ftz` neschimbată + un `fmul.ftz` (scrie) sau un `ffma.ftz` / `fmul`+`fadd` (adaugă) la sfârșit | dump-ul NAK |
| K2 | modelul procesorului cu scale = 1 = `emb_back_gpu` **bit cu bit**; `patch_tokens` cu K = 1 = `EmbSegments::tokens` pe simbolurile de intrare (aceleași liste) | test în crate |
| K3 | SIMULARE: placa simulată = modelul procesorului **bit cu bit** (gradientul de ieșire al lui T420 / date aleatoare, MIC, K = 4, peste dW-ul capului); rândurile lui g din niciun segment neatinse | T423 |
| K4 | față de oracolul `embed_patch_back_rows` (sumă f64): ≤ 1e-6 absolut pe `d emb_token` (sume de ≤ 64 de termeni ~1e-3) | T423 |
| K5 | `Args::cbuf` refuză scale nefinit sau 0; `patch_tokens` refuză ferestre de lungime greșită și simboluri ≥ V | test în crate |

**Pasul întreg (PROPUS):** `Plan::new_patches(arch, lot, n, K, ferestre, bază)` = planul de azi cu T = n, plus: zona
ferestrelor `[lot, (n+1)·K]` (intrare **și** ținte, încărcate o dată) și lista simbolurilor pe bucăți; în
`forward_backward`, dacă planul e pe bucăți: `emb_fwd_k` în loc de `emb_fwd`, `xent_k` în loc de `xent`
(scale = 1/(lot·n)), `emb_back_k` (scale = 1/K) în loc de `emb_back` pe simboluri; tot restul lanțului (straturile,
capul legat, `gnorm`, `opt_step`) **neschimbat**. Doar adăugări: `Prog::EmbFwdK`, `Prog::XentK`, `Prog::EmbBackK`,
câmpul privat `patch_k`, metodele noi; planurile de azi dau aceleași lansări.

| # | Predicția | Cum se verifică |
|---|---|---|
| S1 | lansările pe pas = cele ale lui `Plan::new` cu T = n (același număr; 3 programe înlocuite, niciuna în plus) | T424 |
| S2 | SIMULARE, MIC (lot 2, n = 8, K = 4, ferestrele lui T420), pasul întreg (`adamw_513`) pe placa simulată față de `loss_and_grad_patches` + AdamW pe procesor: pierderea ≤ 1e-5 relativ, gradientul ≤ 1e-5 abs, greutățile după 1 pas ≤ 1e-6 abs (aceleași praguri ca pasul pe simboluri, T151 / `judge`) | T424 |
| S3 | 5 pași pe bucăți pe placa simulată, aceleași ferestre, față de oracolul procesorului: cele 5 pierderi ≤ 1e-5 relativ, greutățile ≤ 1e-4 abs (pragul T420) | T424 |
| S4 | față de PyTorch / Kronos (datele T420): cele 5 pierderi ≤ 1e-5 relativ, greutățile după pasul 5 ≤ 1e-4 abs | T424 |
| S5 | planurile de azi neatinse: `Plan::new` dă exact aceleași lansări (aceleași cbuf-uri) ca înainte (T151 / T418 / suita întreagă trec) | CI |
| S6 | CALCUL #513 (lot 6, n = 128, K = 4): arena față de pasul pe simboluri cu T = 512 — activările pe ¼ din rânduri, P pe 1/16; zona ferestrelor 6·129·4 u32 = 12,4 KB | test CALCUL |

### 5.6 Rezultate `emb_back_k` și pasul întreg (sesiunea 395) — COMPILAT, rulat doar în SIMULARE

Mesa 25.0.7 reconstruit în cloud. `emb_back` recompilat din sursa cu `#ifdef SCALE`: **aceiași octeți** (`fca7b007…`).
`emb_back_k.sm86.sass`: 81 de instrucțiuni, 19 registre, SHA-256 `fb6030e6b4ddda908c123fbb2fd8aa4ed71878eda711c1b3f9f6da58194494f7`.

| # | Rezultat | Verdict |
|---|---|---|
| K1 | 19 registre, 0 memorie locală / partajată, bucla de `fadd.ftz` neschimbată, la sfârșit **`fmul.ftz a, c[0x58]`** apoi `fadd.ftz g, a` (NAK **nu** le-a unit în `ffma`); `emb_back` aceiași octeți | CONFIRMATĂ |
| K2 | scale = 1 → `emb_back_gpu` **bit cu bit** (scrie și adaugă); `patch_tokens` cu K = 1 = `EmbSegments::tokens` pe intrări; bucăți de 4 copii → aceleași destinații, de 4 ori rândurile | CONFIRMATĂ |
| K3 | placa simulată = modelul **bit cu bit** (d emb_token și d emb_pozitie; MIC pe ferestrele T420: 54 de segmente, 64 de rânduri; și C = 96, B = 3, n = 5, un simbol de 2 ori într-o bucată, o bucată din același simbol × 4); rândurile din niciun segment = dW-ul capului, neatinse | **PASS (SIMULARE)** |
| K4 | față de `embed_patch_back_rows`: MIC 0 (toate 16 384 identice — puține apariții pe simbol), C = 96: tok 0, poziții 1,9e-9 | **PASS (SIMULARE)** |
| K5 | `Args::cbuf` refuză scale 0 / NaN / ∞, adrese 0, C / S = 0, S > 65 535; `patch_tokens` refuză ferestre de lungime greșită, K = 0, lot 0, un simbol ≥ V (și printre ținte); modelul refuză liste care ies din tabel | CONFIRMATĂ |

**Pasul întreg (T424, MIC, lot 2, n = 8, K = 4, ferestrele lui T420):**

| # | Rezultat | Verdict |
|---|---|---|
| S1 | aceleași 31 de lansări ca planul pe simboluri cu T = n, aceleași etichete; exact 3 schimbate (`emb_fwd`→`emb_fwd_k`, `xent`→`xent_k`, `emb_back` simboluri→`emb_back_k`); arena = cea a planului pe simboluri + ferestrele și listele după ea (< 64 KiB) | CONFIRMATĂ |
| S2 | 1 pas AdamW: pierderea 26,742096 față de 26,742098 (7,1e-8 rel.), gradientul 8,3e-7 abs; **greutățile 1,7e-6 abs — peste 1e-6 cât scrisesem**: 1e-6 e pragul pasului pe simboluri pentru **SGD**, al lui pentru AdamW e 1e-4 (primul pas AdamW mută fiecare greutate cu ~lr·semn(g), deci unde |g| e aproape de eps o diferență de 1e-7 în gradient se vede ca 3 % din lr); cu **SGD** același pas: 1,2e-7 (sub 1e-6) | pierderea, gradientul CONFIRMATE; greutăți AdamW **RATATĂ** (prag greșit ales de mine; sub pragul proiectului 1e-4); SGD CONFIRMATĂ |
| S3 | 5 pași față de procesor: pierderi 7,3e-8 rel., greutăți 5,8e-6 abs | **PASS (SIMULARE)** |
| S4 | 5 pași față de PyTorch / codul Kronos: pierderi 7,4e-8 rel. (26,742096 → 25,90861, scad la fiecare pas), greutăți după pasul 5: 8,5e-6 abs, gradientul pasului 1: 5,2e-7 abs | **PASS (SIMULARE)** |
| S5 | planurile de azi: aceleași lansări (T418, T151 și restul suitei trec; doar adăugări, ramurile noi doar când `patch_k > 0`) | **PASS** (suita: vezi IMPLEMENTATION_STATUS) |
| S6 | CALCUL #513 (lot 6, n = 128, K = 4): arena 2 118,7 MiB față de 4 688,7 MiB pe simboluri cu T = 512; parametrii (w, g, m, v) 1 495,9 MiB în ambele; activările 622,9 față de 3 192,8 MiB (**5,1× mai puțin**); ferestrele 12 384 B | CONFIRMATĂ (CALCUL) |

**Ce înseamnă:** pasul fazei pe bucăți (cum îl face Kronos) merge cap-coadă pe placa simulată, cu aceleași programe ca
pasul de azi plus trei, și dă aceleași pierderi ca PyTorch rulând codul lui Kronos (diferențe de ordinul 1e-7). Nimic
din asta n-a rulat pe RTX 3070 Ti.

**Ce rămâne din G2:** arena rezidentă pe bucăți (ferestrele noi între pași fără să refaci planul, ca `rebatch` /
`batch_uploads`), adunarea loturilor (`grad_accum`) pe bucăți și lanțul de producție (`--pas-q8`: capul f16 cu
`xent_o16`, 8 biți) — azi planul pe bucăți e cel F32 simplu (`Plan::new`), refuză explicit `resident`,
`with_recompute`, `rebatch`.

### 5.7 Arena rezidentă pe bucăți (sesiunea 396, scrise ÎNAINTE de cod)

Sesiunea Cyber-GPU 396, 6 dec 2026, de la ~03:15 (ora României), în cloud, FĂRĂ placă.

**Ce scriu (PROPUS; doar adăugări):** ca la pasul pe simboluri (C-160 P8: `resident` / `rebatch` / `batch_uploads`),
dar pentru planul pe bucăți, prin metode **noi** (cele de azi rămân refuzate pentru un plan pe bucăți, ca în T424a):
- `Plan::new_patches_resident(arch, lot, n, K, ferestre, bază)` — arena lui `new_patches`, dar așezată așa încât
  **nicio adresă să nu depindă de lot**: partea pe simboluri construită ca rezidentă, iar listele simbolurilor pe bucăți
  cu loc pentru cel mai rău lot: `cap = min(lot·n·K, V)` segmente; rândurile = exact `lot·n·K` (o intrare pe apariție,
  mereu atâtea);
- `Plan::rebatch_patches(ferestre)` — același plan, aceleași adrese, doar listele (și numărul de segmente) noi;
- `Plan::batch_uploads_patches(ferestre)` — ce scrie procesorul între pași: ferestrele + cele 3 liste (pozițiile nu
  depind de lot); `step_reads` neschimbat (pierderile pe `lot·n` rânduri + norma);
- `Plan::traffic` socotit corect și pentru planul pe bucăți; `with_batch_slots` refuză un plan pe bucăți (azi ar lua
  ferestrele drept simboluri).

| # | Predicția | Cum se verifică |
|---|---|---|
| R1 | `new_patches_resident` dă **aceleași lansări** (programe, etichete, grile) ca `new_patches` pe aceleași ferestre; `rebatch_patches` pe alte ferestre păstrează **toate adresele** (w, g, m, v, activări, ferestre, liste), schimbă doar numărul de segmente al lui `emb_back_k` | T425a |
| R2 | SIMULARE, MIC (lot 2, n = 8, K = 4): 6 pași pe **6 loturi diferite** (ferestrele T420, apoi 5 loturi pseudo-aleatoare, între ele unul cu toate simbolurile distincte — `cap` plin — și unul cu doar 3 simboluri distincte, ca să se vadă că resturile listelor vechi nu contează) pe **o singură arenă**, urcată o dată, apoi doar `batch_uploads_patches` = drumul „plan nou la fiecare pas” (`new_patches` + w, m, v mutate de mână) **bit cu bit** (pierderile, greutățile, m, v după fiecare pas) | T425b |
| R3 | aceeași rulare față de oracolul procesorului (`loss_and_grad_patches` + tăierea 1,0 + AdamW 513 pe aceleași 6 loturi): pierderile ≤ 1e-5 relativ, greutățile după pasul 6 ≤ 1e-4 abs | T425b |
| R4 | refuzuri fără scriere: `rebatch_patches` / `batch_uploads_patches` pe un plan nerezident sau pe simboluri; ferestre de altă formă, simbol ≥ V; `batch_uploads_patches` cu alte ferestre decât ale planului; `with_batch_slots` pe bucăți; `resident()` / `rebatch()` de azi tot refuză planul pe bucăți | T425a |
| R5 | CALCUL #513 (lot 6, n = 128, K = 4): între pași urcă ferestrele (12 384 B) + listele (`cap` = min(3 072, V) segmente: ≤ 4·(2·3 072 + 1 + 3 072) ≈ 36,9 KB) → **< 50 KB pe pas**; se citesc 4·768 + 4 = 3 076 B; arena rezidentă față de `new_patches` mai mare doar cu listele (< 64 KiB) | T425c (CALCUL) |

### 5.8 Rezultate arena rezidentă pe bucăți (sesiunea 396) — rulat doar în SIMULARE

Niciun program nou (aceleași trei de la §5.6). Cod: `Plan::new_patches_resident`, `Plan::rebatch_patches`,
`Plan::batch_uploads_patches`; `Plan::traffic` socotește ferestrele și rândurile pe apariție pentru planul pe bucăți;
`with_batch_slots` refuză acum un plan pe bucăți. `new_patches` dă exact ce dădea (aceeași funcție, ramura nerezidentă).

| # | Rezultat | Verdict |
|---|---|---|
| R1 | aceleași lansări ca `new_patches` (program, etichetă, grilă, strat); pe 6 loturi `rebatch_patches` păstrează toate adresele (w, g, m, v, ferestre, liste, sfârșitul arenei) și toate cbuf-urile în afară de `emb_back_k`; segmente pe lot 54, 59, 57, **64 (loc plin)**, 59, **3** | CONFIRMATĂ |
| R2 | 6 pași pe 6 loturi pe o singură arenă = „plan nou la fiecare pas” **bit cu bit** (pierderile, w, m, v după fiecare pas), și după lotul cu loc plin, și după cel cu 3 simboluri | **PASS (SIMULARE)** |
| R3 | față de procesor: pierderi 8,3e-8 relativ (26,742 → 27,009 → 24,773 → 25,928 → 23,129 → 12,236 — loturi diferite, deci nu scad monoton; ultimul are doar 3 simboluri), greutăți după pasul 6: 6,0e-6 abs | **PASS (SIMULARE)** |
| R4 | refuzurile: plan nerezident, plan pe simboluri, altă formă, simbol ≥ V, alte ferestre decât ale planului, `with_batch_slots`, `resident()` / `rebatch()` / `batch_uploads()` de azi | CONFIRMATĂ |
| R5 | CALCUL #513 (lot 6, n = 128, K = 4): urcă pe pas **49 252 B** (ferestre 12 384 + liste 36 868 — exact cât socotisem), se citesc 3 076 B; arena rezidentă = cea a lui `new_patches` (2 118,7 MiB; diferența 0 aici, pentru că lotul de probă are deja toate cele 3 072 de simboluri distincte) | CONFIRMATĂ (CALCUL) |

**Ce înseamnă:** faza pe bucăți poate rula acum ca antrenarea de azi pe simboluri: arena urcată o dată, apoi la fiecare
pas doar ~49 KB (ferestrele + listele), greutățile rămân pe placă. Pe placa simulată dă exact aceleași numere ca
drumul lent. Nimic din asta n-a rulat pe RTX 3070 Ti.

**Ce rămâne din G2:** adunarea loturilor (`grad_accum`) pe bucăți și lanțul de producție (`--pas-q8`: capul f16 cu
`xent_o16` → un `xent_k` pe f16, 8 biți).

### 5.9 Adunarea loturilor pe bucăți (sesiunea 396, scrise ÎNAINTE de test)

**DEDUS din cod:** `grad_accum::Accum` (C-170 G3) lucrează pe orice `Plan` prin `grads_only(1/n)` + `vadd` + `opt_only`;
la planul pe bucăți factorul ajunge în `xent_k` (`scale = factor / (lot·n)`), deci **nu trebuie cod nou** — doar
verificat. Fiecare micro-lot = `rebatch_patches` + `batch_uploads_patches` pe aceeași arenă rezidentă (§5.8).

| # | Predicția | Cum se verifică |
|---|---|---|
| A1 | `Accum` cu n = 1 pe un plan pe bucăți = `plan.step` (aceeași listă); cu n = 2 micro-lotul 0 scrie în `acc`, ultimul se termină cu `vadd` + normă + `opt_step`; programele = cele ale pasului pe bucăți + `vadd` | T426a |
| A2 | SIMULARE, MIC: n = 2 cu **aceleași** ferestre în ambele micro-loturi, 3 pași = pasul pe bucăți obișnuit pe acele ferestre **bit cu bit** (pierderi, w, m, v) — g/2 + g/2 = g exact | T426b |
| A3 | SIMULARE, MIC: n = 4 cu 4 loturi **diferite** pe micro-lot, 3 pași (12 micro-loturi) față de procesor (gradientul fiecărui micro-lot × 1/4, adunat în ordine în f32, tăierea 1,0, AdamW 513): media pierderilor ≤ 1e-5 relativ, greutățile după pasul 3 ≤ 1e-4 abs | T426b |
| A4 | CALCUL #513 (lot 6, n = 128, K = 4, n = 4 micro-loturi = 24 de texte pe pas): `acc` = 4 · parametri (~374 MiB) → arena cu `acc` ≈ 2,49 GiB, sub plafonul de ~7 GB al workstation-ului | T426c (CALCUL) |

### 5.10 Rezultate adunarea loturilor pe bucăți (sesiunea 396) — rulat doar în SIMULARE

Niciun cod nou în bibliotecă (cum prezisesem la §5.9): doar testul T426 (`crates/nvidia-ga104/tests/sim_c183_g2_accum.rs`).

| # | Rezultat | Verdict |
|---|---|---|
| A1 | n = 1 = `plan.step` (75 de lansări, aceleași cbuf-uri); n = 2: micro-lotul 0 = 72 de lansări (fără normă / optimizator), ultimul = 76 (`adunare:final` + normă + `opt_step`); doar programele pasului pe bucăți + `vadd` | CONFIRMATĂ |
| A2 | n = 2 cu aceleași ferestre de două ori, 3 pași = pasul obișnuit pe bucăți **bit cu bit** (pierderi, w, m, v) | **PASS (SIMULARE)** |
| A3 | n = 4 cu 4 loturi diferite, 3 pași (12 micro-loturi): media pierderilor 26,197302 / 26,057268 / 25,91933 = procesorul (1,8e-8 relativ), greutăți după pasul 3: 3,0e-6 abs | **PASS (SIMULARE)** |
| A4 | CALCUL #513 (lot 6, n = 128, K = 4, 4 micro-loturi = 24 de texte pe pas): `acc` 374,0 MiB, arena cu `acc` **2 492,7 MiB** | CONFIRMATĂ (CALCUL) |

**Ce rămâne din G2:** lanțul de producție `--pas-q8` pe bucăți (capul f16 cu `xent_o16` → un `xent_k` pe f16, 8 biți).

### 5.11 Lanțul `--pas-q8` pe bucăți, partea 1: programul `xent_ko16` (sesiunea 397, scrise ÎNAINTE de program)

Sesiunea Cyber-GPU 397, 6 dec 2026, de la ~04:15 (ora României), în cloud, FĂRĂ placă.

**DEDUS din cod:** lanțul de producție (`--pas-q8` în OS: `-v10 -cap` + `-wqa -cst -pmax`) pune capul pe f16: `v10_head`
adaugă copia f16 a lui `dlogits` după `eroarea`, apoi `v10_xent16` mută `eroarea` pe `xent_h16` (scrie și copia) și
`v10_xent_o16` pe `xent_o16` (scrie **doar** copia f16 + pierderea). Toate trei cer `eroarea` = `Prog::Xent` (o țintă pe
rând); planul pe bucăți are acolo `xent_k` → azi lanțul refuză planul pe bucăți. Restul lanțului (v10, 8 biți) nu
depinde de eroare. Deci lipsesc: (1) un `xent_k` care scrie doar copia f16 (`xent_ko16`), (2) rescrierea zonei care
mută `eroarea` de pe `xent_k` pe `xent_ko16` și scoate copia, (3) `v10_head::plan` să accepte `xent_k` (azi refuză).
Partea 1 (această sesiune) = (1); (2) + (3) + pasul întreg pe placa simulată = partea 2.

**Programul (PROPUS):** `xent_k.comp` cu `-DH16 -DO16` → `xent_ko16` (sursa e una; fără opțiuni aceiași octeți ca
`xent_k`). Constantele = cele ale lui `xent_k` + `dl16` (adresa copiei f16) la 0x60 (după `inv_k` la 0x58, aliniat la
8); `d[k]` calculat exact ca în `xent_k`, scris **doar** ca binary16 (la cel mai apropiat, egalitate → par) la
`dl16 + 2·(rând·V + k)`; `dlogits` f32 rămâne în constante, nescris; pierderea neschimbată.

| # | Predicția | Cum se verifică |
|---|---|---|
| H1 | `xent_k` recompilat din sursa cu `#ifdef` = **aceiași octeți** (`20167552…`); `xent_ko16`: ≤ 24 de registre, 32 o partajată, aceleași `MUFU.EX2` / `LG2` / `RCP`, 0 memorie locală, o conversie f32→f16 (`f2f.f16.f32`) și o scriere de 16 biți în bucla finală, nicio scriere de 32 de biți în bucla finală | dump-ul NAK |
| H2 | modelul procesorului (`xent_ko16_on_cpu`): copia = `f32_to_f16` a lui `d` din `xent_k_gpu256` **bit cu bit**, pierderile = ale lui `xent_k` bit cu bit; cu K = 1 copia = cea a lui `xent_o16_on_cpu` pe aceleași rânduri bit cu bit | T427 |
| H3 | SIMULARE: placa simulată (pushbuffer + QMD) = modelul **bit cu bit** (logit-urile fazei pe bucăți ale lui T422, B = 2, n = 8, V = 256, K = 4, cu rândul cu țintă dublă și cel cu 4 ținte la fel); `dlogits` f32 și tot ce e după copie / pierderi neatinse | T427 |
| H4 | față de oracolul `softmax_xent_k`: copia f16 ≤ ½ ulp f16 al valorii + 1e-6 absolut (rotunjirea f16 domină: la scale = 1/16 valorile ≤ 1/16, ½ ulp ≤ 2⁻¹⁶ ≈ 1,5e-5) | T427 |
| H5 | `Args::cbuf` refuză în plus `dl16` = 0 sau impar; modelul refuză o copie peste logits / ferestre / dlogits / pierderi, înainte să scrie ceva | test în crate + T427 |
| H6 | nimic nou pentru placă în afară de program: niciun registru, aceeași cale de lansare; `Plan::new_patches` și lanțurile de azi neatinse | citire de cod, suita |

### 5.12 Rezultate `xent_ko16` (sesiunea 397) — COMPILAT, rulat doar în SIMULARE

Mesa 25.0.7 reconstruit în cloud; `xent_k` recompilat din sursa cu `#ifdef H16`: **aceiași octeți** (`20167552…`).
`xent_ko16.sm86.sass`: 392 de instrucțiuni, 20 de registre, SHA-256 `f7eb44a6be98f8cf6c30665dea4cce2c2fe8c8320637fccab8cb1f17c9ed23b1`.

| # | Rezultat | Verdict |
|---|---|---|
| H1 | 20 de registre, 0 memorie locală, 32 o partajată, `MUFU.EX2` / `LG2` / `RCP`, `bar.sync`; aceeași aritmetică a lui `xent_k` (`ffma.ftz … c[0x58]`, `fmul.ftz … c[0x4c]`), apoi **`f2f.f16.f32.re`** și o scriere `u16` la `c[0x60]`; doar 2 scrieri globale (copia u16 + pierderea b32), `c[0x38]` (`dlogits` f32) nu e citit deloc | CONFIRMATĂ |
| H2 | copia = `f32_to_f16(d)` al lui `xent_k_gpu256` **bit cu bit**, pierderile = ale lui `xent_k` bit cu bit; K = 1 = copia lui `xent_o16` (V = 1, 255, 256, 300, 1 000) | CONFIRMATĂ |
| H3 | placa simulată = modelul **bit cu bit** (logit-urile T422, rândul cu țintă dublă și cel cu 4 la fel); `dlogits` f32 neatins; nimic scris după copie / pierderi; o țintă ≥ V → NaN doar pe rândul ei | **PASS (SIMULARE)** |
| H4 | față de `softmax_xent_k`: copia 1,33e-5 maxim (sub ½ ulp f16 al fiecărei valori + 1e-6), pierderile 1,6e-6 | **PASS (SIMULARE)** |
| H5 | `Args::cbuf` refuză `dl16` 0 / impar / peste logits, ferestre, dlogits, pierderi; modelul refuză singur aceleași cbuf-uri forțate, fără să scrie | CONFIRMATĂ |
| H6 | un singur program nou, niciun registru, aceeași cale de lansare; `xent_k` și planurile de azi neatinse (T422, T424 trec) | CONFIRMATĂ |

**Ce rămâne din G2 (partea 2 a lanțului `--pas-q8`):** `v10_head::plan` să accepte `eroarea` pe `xent_k` (azi cere
`xent`), rescrierea zonei `xent_k` → `xent_ko16` (copia scoasă, nimeni altcineva nu citește `dlogits` f32) și pasul întreg
pe bucăți cu `-v10 -cap -wqa -cst -pmax` pe placa simulată față de pasul pe bucăți F32 / procesor.
**DEDUS la sfârșitul sesiunii 397 (de verificat):** lanțul de producție pornește de la forma de plan `new_tiles3` +
`with_colsum_split` / `with_fused_back` / `with_fused_gelu` / `with_fused_gelu_fwd` / `with_fused_res_fwd` (atenția pe
plăci de 64, P comun), iar planul pe bucăți e construit azi pe forma simplă (`build_cap` fără P comun, fără plăci). Deci
partea 2 începe cu un constructor nou (doar adăugare) — planul pe bucăți rezident pe forma `new_tiles3` — încercat pe
MINI cu n = 64 (atenția pe plăci cere T multiplu de 64; MIC are n = 8), apoi capul + 8 biți. Ordinea propusă:
(2a) planul pe bucăți `tiles3` = planul pe bucăți simplu bit cu bit pe pasul F32 și pe cel mixt; (2b) `v10_head::plan`
acceptă `xent_k` + rescrierea `xent_k` → `xent_ko16`; (2c) lanțul întreg (`-v10 -cap -wqa -cst -pmax`) = același lanț
fără cap bit cu bit (ca M19), adunarea loturilor ca T419. Predicțiile fiecărei părți se scriu înainte de cod.

### 5.13 Lanțul `--pas-q8` pe bucăți, partea 2a: planul pe bucăți pe forma `new_tiles3` (sesiunea 398, scrise ÎNAINTE de cod)

Sesiunea Cyber-GPU 398, 6 dec 2026, de la ~05:15 (ora României), în cloud, FĂRĂ placă.

**DEDUS din cod:** `new_tiles3` = arena lui `Plan::new` + `set_tiles(attn_fwd_tile2)` + `tiles3`; opțiunile lanțului
(`with_colsum_split`, `with_fused_back`, `with_fused_gelu`, `with_fused_gelu_fwd`, `with_fused_res_fwd`) doar pun
steaguri și nu refuză un plan pe bucăți; `rebatch_patches` clonează planul (păstrează steagurile). Deci lipsește doar
constructorul.

**Ce scriu (PROPUS; doar adăugări):** `Plan::new_patches_tiles3` și `Plan::new_patches_resident_tiles3` (aceleași
argumente ca `new_patches` / `new_patches_resident`) = arena pe bucăți + atenția pe plăci, a treia generație.

| # | Predicția | Cum se verifică |
|---|---|---|
| T1 | arena lui `new_patches_tiles3` = a lui `new_patches` (toate adresele, sfârșitul arenei), la fel cea rezidentă; pasul F32 are același număr de lansări, diferă **doar** lansările atenției (programele `_3`, grila [⌈n/64⌉, H, B]); `programs()` = `PROGRAMS_TILES3`, `patch_programs()` = cele 3; refuză d > 64 ca `new_tiles` | T428a |
| T2 | SIMULARE, MINI (V = 16 384, C = 128, H = 2, L = 2), lot 2, n = 64, **K = 1**, cu opțiunile lanțului (forma `plan_mini`): pasul F32 pe 3 pași = planul pe simboluri `plan_mini` pe aceleași simboluri **bit cu bit** (pierderi, w, m, v) — `emb_fwd_k` / `xent_k` / `emb_back_k` cu K = 1 dau biții lui `emb_fwd` / `xent` / `emb_back` (E2, X2, K2) | T428b |
| T3 | la fel pe **pasul mixt** (`step_mixed` + atenția pe nucleele tensoriale + `pack_tiered_nt_filled`, ca `sim_run` din T339): 3 pași bit cu bit (pierderi, w); (T3b, încredere mică) și pasul pe 8 biți de bază (`q8_train::plan` + `finish`) primește lista pe bucăți și dă aceiași biți | T428c |
| T4 | SIMULARE, MINI, lot 2, n = 64, **K = 4**, arena rezidentă `tiles3`: pasul F32 pe 3 pași față de oracolul `loss_and_grad_patches` + tăierea 1,0 + AdamW: pierderi ≤ 1e-5 relativ, greutăți ≤ 1e-4 abs; pasul mixt față de pasul F32 al plăcii: pierderi ≤ 1e-3 relativ | T428d |
| T5 | nimic nou pentru placă: niciun program nou, niciun registru; `new_patches` / `new_tiles3` neschimbate (T424, T425 trec) | suita |

### 5.14 Rezultate partea 2a (sesiunea 398) — rulat doar în SIMULARE

Niciun program nou. Cod: `Plan::new_patches_tiles3`, `Plan::new_patches_resident_tiles3` (doar adăugări). Test T428 în
`crates/nvidia-ga104/tests/sim_c168_p3_treapta_pe_lansare.rs` (aceeași placă simulată ca T339 / T417; cele 3 programe
pe bucăți încărcate deasupra celorlalte, în locurile 170–172, pentru că indicii lor 31 / 32 erau ocupați în acel test).

| # | Rezultat | Verdict |
|---|---|---|
| T1 | toate adresele = ale lui `new_patches` (și rezident); 75 de lansări în ambele, diferă doar cele **6** ale atenției (`_3`, grila [1, 2, 2]), restul identice (program, cbuf, grilă, etichetă); `rebatch_patches` păstrează adresele și atenția; d = 128 refuzat; refuzurile formei rămân | CONFIRMATĂ |
| T2 | K = 1, pasul F32, 3 pași: = `plan_mini` pe simboluri **bit cu bit** (pierderi; w, m, v: 0 diferențe din 2 502 144) | **PASS (SIMULARE)** |
| T3 | K = 1, pasul mixt: bit cu bit; **și pasul pe 8 biți de bază** (`q8_train::plan` + `finish`) primește lista pe bucăți și dă aceiași biți (T3b, unde avusesem încredere mică) | **PASS (SIMULARE)** |
| T4 | K = 4, arena rezidentă `tiles3`, F32 față de procesor: pierderi 1,0e-7 relativ (9,7187 → 9,4241 → 9,1596); greutăți după 3 pași **2,68e-4 abs — peste 1e-4 cât prezisesem** (pragul meu era al rețetei 513, lr 5e-5; aici lr = 1e-3, iar regula proiectului e 2·lr = 2e-3); e **un singur element** din 2,5 milioane peste 1e-4 (`straturi.0.mlp.2.weight`), restul ≤ 2,6e-5; pe simboluri, același LR: 2,3e-5. Pasul mixt față de F32: 1,85e-5 relativ | pierderi + mixt CONFIRMATE; **greutățile: predicția RATATĂ** (PASS pe regula proiectului) |
| T5 | niciun program nou, niciun registru; T424, T425, T426 trec | CONFIRMATĂ |

**De ce un singur element (DEDUS, neverificat):** AdamW împarte la √v; unde gradientul unui element e foarte mic,
o diferență mică de rotunjire între placă și procesor mută pasul aproape cât lr. Pe bucăți gradientul încorporărilor
și al straturilor e o medie pe 4 ținte, deci mai multe elemente mici. Nu e o greșeală de structură: pierderile se
potrivesc la 1e-7 și K = 1 dă exact biții planului pe simboluri.

**Ce înseamnă:** planul pe bucăți are acum forma de plan a lanțului de producție, cu arena rezidentă, și trece prin
pasul mixt și prin pasul pe 8 biți de bază fără nicio schimbare. Nimic din asta n-a rulat pe RTX 3070 Ti.

**Următorul pas (partea 2b):** `v10_head::plan` acceptă `eroarea` pe `xent_k` + rescrierea `xent_k` → `xent_ko16`;
apoi 2c, lanțul întreg (`-v10 -cap -wqa -cst -pmax`) pe bucăți. Predicții întâi.

### 5.15 Lanțul `--pas-q8` pe bucăți, partea 2b: capul f16 pe `xent_k` → `xent_ko16` (sesiunea 399, scrise ÎNAINTE de cod)

Sesiunea Cyber-GPU 399, 6 dec 2026, de la ~06:15 (ora României), în cloud, FĂRĂ placă.

**DEDUS din cod:** `v10_head::plan` caută `eroarea` doar pe `Prog::Xent` și citește rândurile din grila `[rânduri, 1, 1]`;
`xent_k` are aceleași locuri în constante pentru `dlogits` (0x38) și `v` (0x48), dar grila `[n, B, 1]`. `v10_head::finish`
verifică eroarea tot prin aceeași funcție. `v10_xent16` / `v10_xent_o16` citesc argumentele cu `xent_args`, care întoarce
`None` pentru `xent_k` → pe bucăți ar refuza singure (bine: n-au voie să pună `xent_h16` peste `xent_k`).

**Ce scriu (PROPUS; doar adăugări):** (1) în `v10_head`: eroarea poate fi și `xent_k` (rânduri = n·B din grilă); nimic
altceva nu se schimbă pe simboluri. (2) modulul nou `v10_xent_ko16::finish` = pașii `v10_xent16` + `v10_xent_o16` într-unul
singur, pe bucăți: `eroarea` (`xent_k`) trece pe `xent_ko16` (constantele lui `xent_k` + `dl16` = copia planului capului),
copia `f16_copy` de după ea iese din pas; aceleași condiții ca `xent_o16` (capul cu ambele produse pe copie, nimeni altcineva
nu numește `dlogits` f32). (3) `StepProfile::with_v10_xent_ko16` (copia iese, `xent_k` → `xent_ko16`).

| # | Predicția | Cum se verifică |
|---|---|---|
| U1 | CALCUL, MINI, lot 2, n = 64, K = 4, arena rezidentă `tiles3`, lista mixtă: `v10_head::plan(.., dx = true)` găsește `eroarea` pe `xent_k` la **același index** ca pe lista pe simboluri `plan_mini`, cele 2 lucrări la xent+1 / xent+2 cu aceleași forme (m, n, k, steaguri); copia n = B·n·V = 2 097 152, 4 MiB | T429a |
| U2 | refuzuri, zona neatinsă: `v10_xent16::finish` și `v10_xent_o16::finish` refuză planul capului pe bucăți; `v10_xent_ko16::finish` refuză planul pe simboluri, un cap fără cap-dX, un program lipsă / nealiniat, o copie care nu e după eroare | T429a |
| U3 | SIMULARE, K = 1, 3 pași (mixt + v10 + cap): pe bucăți cu `xent_ko16` = pe simboluri cu `xent_h16` + `xent_o16` **bit cu bit** (pierderi, w, m, v); `xent_ko16` a rulat de 3 ori, `xent_k` și `f16_copy`-ul lui `dlogits` de 0 ori pe lanțul pe bucăți | T429b |
| U4 | SIMULARE, K = 4, 3 pași: lanțul pe bucăți cu cap + `xent_ko16` = același pas pe bucăți doar cu v10 (fără cap) **bit cu bit** (ca T343 N3 / M19: `mm_tc*` rotunjesc oricum operanzii la f16); `dlogits` f32 umplut cu NaN înainte rămâne NaN (nimeni nu-l scrie, iar dacă l-ar citi cineva biții n-ar mai fi aceiași) | T429c |
| U5 | profilul pasului pe bucăți (`from_mixed` → `with_v10` → `with_v10_head` → `with_v10_xent_ko16`) are atâtea lansări câte QMD-uri se trimit, cu `xent_ko16` în loc de `xent_k` și fără `f16_copy`-ul capului | T429a |
| U6 | nimic nou pentru placă: niciun program nou (doar `xent_ko16` din sesiunea 397), niciun registru; pe simboluri `v10_head` dă aceleași planuri (T343, T346, T347, T419 trec) | suita |

### 5.16 Rezultate partea 2b (sesiunea 399) — rulat doar în SIMULARE

Niciun program nou (`xent_ko16` e din sesiunea 397). Cod: `v10_head` acceptă `eroarea` pe `xent_k` (rânduri = n·B din
grilă); modulul nou `v10_xent_ko16` (`finish`, `xent_k_args`, `KoKind`); `StepProfile::with_v10_xent_ko16`. Doar
adăugări. Test T429 în `crates/nvidia-ga104/tests/sim_c168_p3_treapta_pe_lansare.rs` (`xent_ko16` în locul 173).

| # | Rezultat | Verdict |
|---|---|---|
| U1 | `eroarea` pe `xent_k` la indexul 17 = pe simboluri; lucrările (18, `mm_tc_v10_tn`, 16 384 × 128 × 128, TA) și (19, `mm_tc_v10n_nn_t2`, 128 × 128 × 16 384) = pe simboluri; copia dY 4 MiB, n = 2 097 152; 85 de QMD-uri pe pas cu cap, ca pe simboluri | CONFIRMATĂ |
| U2 | `v10_xent16` și `v10_xent_o16` refuză planul pe bucăți; `v10_xent_ko16` refuză planul pe simboluri, capul fără cap-dX, programul 0 / nealiniat, copia mutată; zona neatinsă la fiecare refuz | CONFIRMATĂ |
| U3 | K = 1, 3 pași: cap f16 pe bucăți (`xent_ko16`) = pe simboluri (`xent_h16` + `xent_o16`) **bit cu bit** (pierderi; w, m, v: 0 diferențe din 2 502 144); `xent_ko16` a rulat de 3 ori; `dlogits` f32 rămas NaN | **PASS (SIMULARE)** |
| U4 | K = 4, 3 pași: cu cap = fără cap **bit cu bit** (0 diferențe); `dlogits` f32 rămas NaN (nescris, iar un cititor ar fi stricat biții); aceleași lansări pe pas | **PASS (SIMULARE)** |
| U5 | profilul = QMD-urile trimise la fiecare pas (pe bucăți și pe simboluri) | CONFIRMATĂ |
| U6 | niciun program nou, niciun registru; T343, T346, T347, T419a, T428 trec (15 teste, 900 s), testele crate-ului 604 | CONFIRMATĂ |

**Ce înseamnă:** capul f16 al lanțului de producție merge acum și pe pasul pe bucăți, cu aceleași cifre. Nimic din asta
n-a rulat pe RTX 3070 Ti.

**Următorul pas (partea 2c):** lanțul întreg `-v10 -cap -wqa -cst -pmax` pe bucăți (`qt::plan_v10_head` + rescrierile pe
8 biți peste capul pe `xent_ko16`) = același lanț fără cap bit cu bit (ca M19), apoi adunarea loturilor (ca T419).
Predicții întâi.

### 5.17 Lanțul `--pas-q8` pe bucăți, partea 2c: lanțul întreg `-v10 -cap -wqa -cst -pmax` (sesiunea 400, scrise ÎNAINTE de cod)

Sesiunea Cyber-GPU 400, 6 dec 2026, de la ~07:15 (ora României), în cloud, FĂRĂ placă.

**DEDUS din cod:** lanțul de producție al OS-ului (T419, `q8x_accum_zone`) = `qt::plan_v10_head` + `v10_step::finish` →
`v10_head` → (`xent_h16`, `xent_o16`) → `finish_wq_dyx` → `finish_cst` → [`finish_pmax`] cu lista QMD a capului
(`qmds[n_in + index]`). Pe simboluri `v10_xent16::finish` scoate copia f16 a lui `dlogits` din listă, deci indicii de după
ea se aliniază din nou cu lista; `v10_xent_ko16::finish` (2b) scoate exact aceeași copie → rescrierile pe 8 biți primesc
o listă cu aceeași formă. `grad_accum::Accum` merge pe bucăți (sesiunea 396). Deci pe bucăți lipsește doar **legarea**:
în locul perechii `xent_h16` + `xent_o16` vine `xent_ko16`; nicio funcție nouă în crate.

**Ce scriu (PROPUS):** doar test (T430, în `sim_c168_p3_treapta_pe_lansare.rs`): sonda T417 / T419 primește planul,
încărcările și placa din afară (pe simboluri aceleași apeluri ca azi), iar pe un plan pe bucăți capul se termină cu
`xent_ko16`. Placa = `board_q8_full` + cele 3 programe pe bucăți + capul + `xent_ko16`. Nimic schimbat în crate-uri.

| # | Predicția | Cum se verifică |
|---|---|---|
| V1 | SIMULARE, MINI, lot 2, n = 64, **K = 1**, arena rezidentă `tiles3`, N = 1, 3 pași, lanțul OS (`cap + -wqa -cst -pmax`): pe bucăți = același lanț pe simboluri (T419a) **bit cu bit** (pierderi, norme, greutăți) | T430a |
| V2 | la fel cu **K = 4**: lanțul cu cap = același lanț pe bucăți fără cap **bit cu bit** (M19 pe bucăți) | T430b |
| V3 | K = 4, cu cap, **adunarea a 2 loturi** (același lot de două ori) = pasul simplu al aceluiași lanț **bit cu bit**: pierderi, greutăți, norma exact × 2; după tăietură doar optimizatorul (`gnorm`, `gnorm`, `mm_train`, `opt_step`); micro-lotul 0 nu atinge g; zonele lanțurilor separate | T430b |
| V4 | programele capului au rulat pe fiecare micro-lot: `mm_tc_v10_tn` / `mm_tc_v10n_nn` / `xent_ko16` câte **9** (3 pași × (1 + 2) micro-loturi), `xent_h16` / `xent_o16` **0** | T430b |
| V5 | (încredere medie) aceleași V2–V4 și cu toate opțiunile (`-wqa -cst -csw -lns -pp -wsf`): bit cu bit, contorul `-wsf` rămâne 0 | T430c |
| V6 | nimic nou pentru placă: niciun program nou, niciun registru, nicio funcție nouă în crate; T417, T419, T428, T429 neschimbate | suita |

### 5.18 Rezultate partea 2c (sesiunea 400) — rulat doar în SIMULARE

Niciun program nou, nicio funcție nouă în crate-uri. Doar testul: sonda T417 / T419 (`sim_run_q8x_accum_on`,
`t417_case_with`) primește planul și placa din afară; pe un plan pe bucăți capul se termină cu `xent_ko16` (în locul
perechii `xent_h16` + `xent_o16`). T430 în `crates/nvidia-ga104/tests/sim_c168_p3_treapta_pe_lansare.rs`.

| # | Rezultat | Verdict |
|---|---|---|
| V1 | K = 1, lanțul OS (`cap + -wqa -cst -pmax`), 3 pași: pe bucăți = pe simboluri **bit cu bit** (pierderi 9,7321 → 9,1251 → 8,6788; norme 5 000,1 / 5 957,6 / 6 144,9; 0 greutăți diferite din 2 502 144); `xent_ko16` o dată pe pas | **PASS (SIMULARE)** |
| V2 | K = 4: cu cap = fără cap **bit cu bit** (pierderi 9,7186 → 9,4246 → 9,1590, aceleași cu pasul F32 al lui T428d la ~1e-4; 0 greutăți diferite) | **PASS (SIMULARE)** |
| V3 | K = 4, cu cap, 2 loturi adunate = pasul simplu **bit cu bit**; norma exact × 2 (5 608,342 = 2 × 2 804,171); după tăietură `gnorm`, `gnorm`, `mm_train`, `opt_step`; g neatins de micro-lotul 0; zonele separate | **PASS (SIMULARE)** |
| V4 | `mm_tc_v10_tn` / `mm_tc_v10n_nn` / `xent_ko16` câte 9, `xent_o16` / `xent_h16` 0 | CONFIRMATĂ |
| V5 | toate opțiunile (`-wqa -cst -csw -lns -pp -wsf`), K = 4: 2 loturi = pasul simplu, cu cap = fără cap **bit cu bit** (aceleași pierderi ca V2), contorul `-wsf` rămas 0; capul 9 / 9 / 9 pe `xent_ko16` | **PASS (SIMULARE)** (încrederea medie, confirmată) |
| V6 | nimic nou pentru placă; T417a, T419a, T428a, T429a–c trec după schimbarea sondei (aceleași cifre) | CONFIRMATĂ |

**Ce înseamnă:** lanțul de producție al OS-ului (`--pas-q8`: v10 + capul f16 + 8 biți + `-pmax`) merge acum întreg și
pe pasul pe bucăți (faza K = 4 a Kronos), inclusiv cu adunarea loturilor, cu aceleași cifre ca fără cap. Cu asta
**pasul G2 din C-183 e gata în SIMULARE**. Nimic din asta n-a rulat pe RTX 3070 Ti.

**Ce rămâne pentru OS (O1, partea lor):** comanda din OS care alege planul pe bucăți (`Plan::new_patches_resident_tiles3`
+ opțiunile lui `plan_mini`) în faza K = 4 și leagă capul cu `v10_xent_ko16::finish` în locul lui `v10_xent16` +
`v10_xent_o16`; placa are nevoie în plus de 4 programe (`emb_fwd_k`, `xent_k`, `emb_back_k`, `xent_ko16`).

### 5.19 Partea 2d: trecerea bucăți → simboluri **pe placă** (sesiunea 400, scrise ÎNAINTE de cod)

**De ce:** trecerea cu același AdamW e verificată azi doar pe PROCESOR (T420c, B5–B6). Pe placă întrebarea e alta: ce
trebuie scris în memorie la trecere. **DEDUS din cod:** `build_cap` pune w, g, m, v primele, de la `base`, în ambele
planuri (pe bucăți arena simbolurilor e construită cu același `build_cap`) → la aceeași bază și același model au
aceleași adrese oricare ar fi n față de T. Restul (simboluri, liste, blocul `res`, scara 1/S) și zonele lanțului pe
8 biți (tabelele, copiile) depind de plan → se scriu din nou la trecere. AdamW: pasul (corecția) continuă (4, 5, 6).

**Procedura propusă pentru OS:** la trecere se construiește planul pe simboluri la aceeași bază, se scrie tot ce dă
`uploads` **în afară de w, g, m, v**, plus `mixed_uploads` și tabelele lanțului pe simboluri; numărul pasului continuă.

| # | Predicția | Cum se verifică |
|---|---|---|
| W1 | CALCUL: w, g, m, v la aceleași adrese în planul pe bucăți (K = 4, n = 64) și în cel pe simboluri (T = 64) pe MINI; la fel cu T = 128 față de n = 64 și pe forma #513 (lot 6, n = 128, K = 4 față de T = 512) | T431a |
| W2 | SIMULARE, MINI, lot 2, lanțul OS (`cap + -wqa -cst -pmax`), N = 1: 3 pași pe bucăți (K = 4) + 3 pe simboluri **pe aceeași placă**, după procedura de mai sus = o placă nouă care primește w, m, v citite după pasul 3 și face pașii 4–6 pe simboluri: **bit cu bit** (pierderi; w, m, v) — nimic altceva nu trece dintr-o fază în alta | T431b |
| W3 | SIMULARE, pasul F32, aceeași trecere față de oracolul procesorului (`loss_and_grad_patches` × 3, apoi `loss_and_grad` × 3, același AdamW): pierderi ≤ 1e-5 relativ, greutăți ≤ 2·lr | T431c |
| W4 | martorul: m-ul plăcii după pasul 6 față de un AdamW **repornit** la pasul 4 se depărtează de cel puțin 10 × mai mult decât față de cel nerepornit (testul chiar vede că optimizatorul nu se repornește) | T431c |
| W5 | nimic nou pentru placă: niciun program, niciun registru, nicio funcție nouă în crate | suita |

### 5.20 Rezultate partea 2d (sesiunea 400) — rulat doar în SIMULARE

Niciun program nou, nicio funcție nouă în crate-uri; doar T431 (același fișier de test).

| # | Rezultat | Verdict |
|---|---|---|
| W1 | w, g, m, v la aceleași adrese: MINI (n = T = 64) și forma #513 (lot 6, n = 128, K = 4 față de T = 512; arenele 2 118 / 4 688 MiB). Cazul MINI cu T = 128 din predicție n-a fost făcut (contextul MINI e 64); forma #513 acoperă n ≠ T | CONFIRMATĂ |
| W2 | lanțul OS, 3 pași pe bucăți (9,7186 → 9,4246 → 9,1590) + 3 pe simboluri pe aceeași placă (9,7370 → 9,4494 → 9,1217) = placa nouă cu w, m, v de după pasul 3: **bit cu bit** (pierderi; w, m, v: 0 diferențe din 2 502 144) | **PASS (SIMULARE)** |
| W3 | pasul F32 prin aceeași trecere față de procesor (același AdamW): pierderi 1,05e-7 relativ pe toți cei 6 pași; greutăți 2,68e-4 abs (sub 2·lr = 2e-3; același element ca T428d) | **PASS (SIMULARE)** |
| W4 | m-ul plăcii: 8,0e-7 față de AdamW-ul nerepornit, 1,6e-2 față de cel repornit la pasul 4 (de ~20 000 de ori) | CONFIRMATĂ |
| W5 | nimic nou pentru placă | CONFIRMATĂ |

**Ce înseamnă:** la trecerea din faza pe bucăți în faza pe simboluri, pe placă nu se mută și nu se copiază nimic din
starea antrenării: greutățile, m și v stau pe loc; procesorul scrie doar datele noului plan (simbolurile, listele,
blocul `res`, 1/S, tabelele lanțului) și numărul pasului continuă. Cu 2c și 2d, **G2 (C-183) e gata în SIMULARE**.
Nimic din asta n-a rulat pe RTX 3070 Ti.
