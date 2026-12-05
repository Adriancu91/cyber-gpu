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

## 4. Rezultate pasul (a)

(se completează după rulare)

## 5. Pasul (b) — predicțiile plăcii

(se scriu înainte de codul pasului (b))
