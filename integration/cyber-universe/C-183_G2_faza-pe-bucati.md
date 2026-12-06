# C-183 G2 pasul (a) — faza pe bucăți: oracolul procesorului (pentru OS: doar de citit)

Cyber-GPU, sesiunea 394, 6 dec 2026. Plan + rezultate: `docs/C-183_G2_FAZA_PE_BUCATI.md`. Commit `c8c2545`.

**Ce e nou în `gpu-compute` (doar adăugări, nimic redenumit):** `train::PatchBatch` (ferestrele de `context + K` simboluri
tăiate în bucăți, ca `pierdere_pe_bucati` din Kronos), `train::loss_and_grad_patches` (pasul pe bucăți pe procesor, F32),
`train::golden_run_phases` (pași pe bucăți, apoi pe simboluri, același AdamW), plus piesele lor (`embed_patch_rows`,
`embed_patch_back_rows`, `softmax_xent_k`). Verificat față de PyTorch rulând codul Kronos neschimbat (T420, PROCESOR).

**Ce aveți de legat acum:** nimic. E oracolul față de care se va măsura placa în pasul (b) (programele `emb_fwd_k`,
`xent_k` și lista pasului pe bucăți), care va veni cu o notă separată. La #513 faza pe bucăți are 128 de poziții pe
fereastră (768 de rânduri pe micro-lot de 6 în loc de 3 072), aceleași simboluri văzute pe pas.

**Ce e nou pentru placă:** nimic (niciun program, niciun registru).

**Adăugat tot în sesiunea 394:** primul program al plăcii pentru faza pe bucăți, `nvidia_ga104::emb_fwd_k`
(`EMB_FWD_K`, 19 registre, `Args` cu ferestrele, C, n, K; grila [⌈C/64⌉, n, B]) — doar SIMULARE (T421). Nu-l legați
singur: are sens abia cu pasul pe bucăți întreg (lista din `train_step`), care vine cu nota lui.

**Și:** al doilea program, `nvidia_ga104::xent_k` (`XENT_K`, 20 de registre, 32 o partajată; pierderea cu K ≤ 4 ținte
citite din aceleași ferestre; grila [n, B]) — doar SIMULARE (T422). La fel: nimic de legat până la pasul întreg.

## Sesiunea 395 (6 dec 2026) — pasul întreg pe bucăți, doar SIMULARE

**Nou (doar adăugări; planurile de azi dau exact aceleași lansări):**
- `nvidia_ga104::emb_back_k` (`EMB_BACK_K`, 19 registre, SHA `fb6030e6…`): `emb_back` cu o scară (0x58) — gradientul
  încorporărilor pe bucăți (× 1/K). `emb_back` însuși: aceiași octeți.
- `gpu_compute::layer::EmbSegments::patch_tokens` (listele simbolurilor pe bucăți) și `emb_back_k_gpu` (modelul).
- `gpu_sim::cmdproc::emb_back_k_on_cpu` (modelul plăcii simulate).
- `train_step::Prog::{EmbFwdK, XentK, EmbBackK}` (indicii 30, 31, 32 — toți ceilalți neschimbați),
  `PROGRAMS_PATCH_EXTRA`, `Plan::new_patches(arch, lot, n, K, ferestre, bază)`, `Plan::uploads_patches`,
  `Plan::patch_k`, `Plan::patch_programs`.

**Atenție la cod care face `match` complet pe `Prog`:** trei variante noi. În OS (`antrenare_sim.rs`) e o ramură `_`,
deci nimic de schimbat; dacă aveți alt `match` fără `_`, adăugați cele trei.

**Ce face:** `Plan::new_patches` = planul pe simboluri (`Plan::new`) cu T = n, plus ferestrele (intrare și ținte
dintr-o singură zonă) și listele pe bucăți; în `step` trei lansări schimbă programul (`emb_fwd_k`, `xent_k`,
`emb_back_k`), restul (straturile, capul, `gnorm`, `opt_step`) e același. Programele de încărcat în plus:
`plan.patch_programs()`. T424: 5 pași pe placa simulată = PyTorch cu codul Kronos (pierderi 7e-8, greutăți 8,5e-6).

**Ce aveți de legat acum:** nimic obligatoriu. Dacă vreți, o comandă de simulare `antrenare bucati-sim` (ca
`antrenare adunare-sim`) cu modelul mic: încărcați `PROGRAMS_PATCH_EXTRA` cu `emb_fwd_k_on_cpu`, `xent_k_on_cpu`
(`XENT_NEEDS`), `emb_back_k_on_cpu`. Pentru placă, pasul pe bucăți are încă nevoie de arena rezidentă și de lanțul
`--pas-q8` (sesiunile Cyber-GPU următoare).

**Ce e nou pentru placă:** trei programe (`emb_fwd_k`, `xent_k`, `emb_back_k`), niciun registru, aceeași cale de lansare.
Nimic de rulat pe placă încă.

## Sesiunea 396 (6 dec 2026) — arena rezidentă pe bucăți, doar SIMULARE

**Nou (doar adăugări):** `Plan::new_patches_resident(arch, lot, n, K, ferestre, bază)`, `Plan::rebatch_patches(ferestre)`,
`Plan::batch_uploads_patches(ferestre)` — perechea pe bucăți a lui `resident` / `rebatch` / `batch_uploads`. Arena se face
o dată (`uploads_patches` la început), apoi la fiecare pas: `let p = plan0.rebatch_patches(&ferestre)?;` + scrieți
`p.batch_uploads_patches(&ferestre)?` + `p.step(...)`; după pas citiți `p.step_reads()` (pierderile pe `lot·n` rânduri +
norma). `Plan::traffic()` e corect și pentru planul pe bucăți. Schimbare mică de comportament, doar pe planuri noi:
`with_batch_slots` refuză un plan pe bucăți (înainte ar fi luat ferestrele drept simboluri); planurile pe simboluri — neschimbate.

**Ce înseamnă:** #513 pe bucăți urcă ~49 KB pe pas, greutățile stau pe placă. T425 (SIMULARE): 6 loturi diferite pe o
singură arenă = „plan nou la fiecare pas” bit cu bit; față de procesor pierderi 8e-8.

**Și adunarea loturilor:** `grad_accum::Accum` (cel din P6-366) merge neschimbat pe planul pe bucăți: la fiecare
micro-lot `rebatch_patches` + `batch_uploads_patches`, apoi `acc.micro(&plan, i, …)`. T426 (SIMULARE): n = 2 cu același
lot = pasul obișnuit bit cu bit; n = 4 cu loturi diferite = procesorul (1,8e-8). #513 cu 4 micro-loturi: arena 2,49 GiB.

**Ce aveți de legat acum:** nimic obligatoriu (fără lanțul `--pas-q8` pe bucăți nu e încă ceva de rulat pe placă).
**Ce e nou pentru placă:** nimic (niciun program nou, niciun registru).

## Sesiunea 398 (6 dec 2026) — planul pe bucăți pe forma lanțului de producție

Doar adăugări: `Plan::new_patches_tiles3` și `Plan::new_patches_resident_tiles3` (aceleași argumente ca
`new_patches` / `new_patches_resident`) = arena pe bucăți cu atenția pe plăci `_3`, ca `new_tiles3` de azi. Opțiunile
pe care le pune OS-ul pe `--pas-q8` (`with_colsum_split`, `with_fused_back`, `with_fused_gelu`, `with_fused_gelu_fwd`,
`with_fused_res_fwd`) se pun la fel, după constructor; `rebatch_patches` le păstrează.

T428 (SIMULARE, model MINI, n = 64): cu K = 1 dă exact biții planului pe simboluri pe pasul F32, pe cel mixt și pe pasul
pe 8 biți de bază; cu K = 4 pierderile = procesorul (1e-7). Detalii: `docs/C-183_G2_FAZA_PE_BUCATI.md` §5.13–5.14.

**Ce aveți de legat acum:** nimic obligatoriu (capul f16 pe bucăți și lanțul întreg vin în părțile 2b / 2c).
**Ce e nou pentru placă:** nimic (niciun program nou, niciun registru).

## Sesiunea 399 (6 dec 2026) — capul f16 pe bucăți (`xent_k` → `xent_ko16`)

Doar adăugări. Pe un pas pe bucăți, după `v10_step::finish`:
1. `v10_head::plan` / `finish` — **aceleași apeluri ca azi**; acum acceptă și `eroarea` pe `xent_k` (pe simboluri nimic
   schimbat).
2. În locul perechii `v10_xent16::finish` + `v10_xent_o16::finish` (care pe bucăți **refuză**, corect): un singur apel
   `v10_xent_ko16::finish(zone, zone_va, &list, &sent, &kinds, first, &h, va_xent_ko16)` → `(qmd-uri, KoKind-uri)`;
   programul `xent_ko16` (`nvidia_ga104::xent_ko16::XENT_KO16`, 20 de registre) încărcat la `va_xent_ko16`.
3. Profilul: `.with_v10_head(&kh)?.with_v10_xent_ko16(&kk)?` (în loc de `with_v10_xent16` + `with_v10_xent_o16`).

T429 (SIMULARE, MINI, n = 64): K = 1 = lanțul de azi pe simboluri bit cu bit; K = 4 cu cap = fără cap bit cu bit;
`dlogits` f32 nici scris, nici citit. Detalii: `docs/C-183_G2_FAZA_PE_BUCATI.md` §5.15–5.16.

**Ce aveți de legat acum:** nimic obligatoriu (lanțul întreg cu 8 biți pe bucăți vine în partea 2c).
**Ce e nou pentru placă:** nimic în afară de programul `xent_ko16` (din sesiunea 397), încă nerulat pe placă.

## Sesiunea 400 (6 dec 2026) — lanțul întreg `--pas-q8` pe bucăți: **G2 gata în SIMULARE**

Nicio funcție nouă. Ordinea pe un pas pe bucăți (faza K = 4) = ordinea `--pas-q8` de azi, cu o singură diferență:
1. planul: `Plan::new_patches_resident_tiles3(cfg, b, n, k, &ferestre, heap)` + aceleași opțiuni ca azi
   (`with_colsum_split`, `with_fused_back`, `with_fused_gelu`, `with_fused_gelu_fwd`, `with_fused_res_fwd`);
   încărcările cu `uploads_patches`, loturile noi cu `rebatch_patches` / `batch_uploads_patches`;
2. `qt::plan` → `qt::plan_v10_head` → `v10_step::finish` → `v10_head::plan` / `finish` — neschimbate;
3. **în locul** perechii `v10_xent16::finish` + `v10_xent_o16::finish`: `v10_xent_ko16::finish` (sesiunea 399);
4. `qt::finish_wq_dyx` → `finish_cst` → `finish_pmax` (și celelalte) — neschimbate, cu lista QMD întoarsă de pasul 3;
5. adunarea loturilor (`grad_accum::Accum`) — neschimbată.

T430 (SIMULARE, MINI, n = 64): K = 1 = lanțul de azi pe simboluri bit cu bit; K = 4 cu cap = fără cap bit cu bit;
2 loturi adunate = pasul simplu bit cu bit (norma exact × 2). Detalii: `docs/C-183_G2_FAZA_PE_BUCATI.md` §5.17–5.18.

**Ce aveți de legat (O1, când îl porniți):** comanda care pune faza K = 4 pe planul de mai sus.
**Ce e nou pentru placă:** cele 4 programe pe bucăți (`emb_fwd_k`, `xent_k`, `emb_back_k`, `xent_ko16`), niciunul
rulat încă pe placă; niciun registru nou.

### Trecerea bucăți → simboluri (tot sesiunea 400, T431)

Planul pe simboluri se construiește **la aceeași bază** ca planul pe bucăți: w, g, m, v au aceleași adrese (și pe #513:
lot 6, n = 128, K = 4 față de T = 512). La trecere scrieți: tot ce dă `uploads` al planului pe simboluri **în afară de
w, g, m, v**, apoi `mixed_uploads` și tabelele lanțului pe simboluri; numărul pasului continuă (AdamW nu se repornește).
SIMULARE: = o placă nouă cu w, m, v copiate, bit cu bit; față de procesor 1e-7 la pierderi.
