# C-210, nota centrului 25 dec 07:51 — verdictul probei (a) `--nefinit-unde` și paza potrivită

Sesiunea Cyber-GPU 504, 25 dec 2026, 08:10– (ora României). Cloud, **fără placă**: nimic de aici nu a rulat pe RTX 3070 Ti.
Etichete: MĂSURAT (cifră de pe placă, din rapoartele OS), SIMULARE (`gpu-sim`), PROCESOR (test pe gazdă, fără modelul plăcii),
CITIT (cod citit), CALCUL / DEDUS.
Ce am citit: hub `rezultate/2026-12-25-workstation-nefinit/REZULTAT.md` (centrul, din raportul `ciclu-auto-20261225-0737.txt`),
`echipa-25/e25-revizie-motor/NEFINIT-A.md` (revizia de motor, sesiunea 27), codul nostru la `d52979c`.
Predicțiile de mai jos (§5) sunt scrise **înaintea** codului nou și a testului T518; regulile nu se schimbă după cifre.

## 1. Verdictul față de predicția mea (scrisă la 24 dec 16:25 și 18:08, `C-210_NAN_A2.md` §1, `C-210_NOTA1801_CERERE.md` §4)
| Predicția | Regula (ce scrie `locate`) | A ieșit (MĂSURAT) | Verdict |
|---|---|---|---|
| capul modelului (tabelul simbolurilor sau ultimul LN) 50 % | primul nefinit în cap | `straturi.1.atentie.in_proj_bias` | **NU** (cea mai probabilă a mea a căzut) |
| ultimele 2 straturi 30 % | straturile 10–11 | stratul 1 | **NU** |
| mai jos 20 % | straturile 0–9 | **straturile 1 și 0** | **DA** (cea mai puțin probabilă) |
| un singur micro-lot 80 % | `acc` curat = ultimul micro-lot | „acc are deja nefinite” = unul dintre micro-loturile 0…2 | **NEDECIS** la literă: `acc` e suma a trei micro-loturi, nu spune câte au căzut. Partea pe care o presupuneam (ultimul) e **NU**. |
| pierderea 90.290 iar 2,7153902 (95 %) | aceeași pierdere | 2,7153902 | **DA** (pasul e determinist) |

Cinstit: am pus capul pe primul loc pentru că acolo sunt cele mai mari produse f16; locul real e la intrare. Greșeala mea a fost
să socotesc doar mărimea produselor, nu și unde ajung valorile mari ale atenției (straturile de jos, §2).

## 2. Pricina
**Bănuiala centrului („depășire la suma pe coloane a deplasărilor”) — NU (CITIT + CALCUL).**
- Gradientul deplasării qkv e făcut de `Self::bias_grad(… "inapoi:qkv-db")` (`train_step.rs:3482`) = programul `Colsum`
  (`tools/nak/colsum.comp`, `colsum_part.comp`): **intrare f32, sumă f32, ieșire f32**, fără nicio bucată f16.
- CALCUL: ca o sumă f32 de numere finite să dea ±∞ pe 6 × 512 = 3.072 de rânduri ale unui micro-lot, ar trebui ca o valoare să treacă
  de 3,4·10³⁸ / 3.072 ≈ 1,1·10³⁵ (în unitățile lui S). Cel mai mare |g| curat al pasului e 1,3·10⁵. Nu se poate.
- Deci **dqkv (f32) avea deja ±∞ / NaN înainte de sumă**. Suma f32 e tocmai **plasa** care a făcut căderea vizibilă (§3).

**Unde se naște (probabil; CITIT + forma numerelor, nedovedit pe placă):** în **atenția înapoi**, la rotunjirea în f16 a unei
mărimi înmulțite cu S, înaintea produselor pe circuitele f16 — dS (`attn_back_tile_tc16_v4.comp` r. 190; cu `-DH16` deja în
programul dS) sau dO (trecerea 2, dV = Pᵀ·dO). Peste 65.504 în unitățile lui S (peste ~4 adevărat la S = 16.384) valoarea devine
±∞, iar ∞ − ∞ și 0 · ∞ dau NaN în dQ / dK / dV.
- **Stratul 1: 128 + 1 valori.** 128 = 2 × 64 = coloanele **q și k ale unui singur cap** (un cap are 64). dQ = dS·K și dK = dSᵀ·Q
  depind de dS; dV = Pᵀ·dO nu. O depășire a lui **dS** strică q și k ale capului și lasă v curat; una a lui dO ar strica și v
  (și, prin dP = dO·Vᵀ, tot capul: 192). **Cel mai probabil: dS într-un cap al stratului 1** (probabil, ca revizia; raportul nu
  scrie coloanele — de aici unealta nouă de la §4).
- **Stratul 0: 1.460 de valori (~63 % din 2.304).** Mult mai multe capete. Cea mai simplă explicație (probabil): dX-ul liniarei qkv a
  stratului 1 trece pe **8 biți** (`q8_train.rs:67/71`); cu un maxim infinit scara cade la 1,0 și iese un număr **finit, greșit și
  mare** (K3 al reviziei, acum văzut pe placă: `in_proj_weight` și `ln1` ale stratului 1 curate). Gunoiul acesta intră în stratul 0
  și îi depășește dS-ul în multe capete. A doua depășire independentă rămâne posibilă; raportul nu le desparte.
- **Micro-lotul** e unul dintre 0…2 (MĂSURAT). Care: nu se știe.

## 3. Paza potrivită
- **Nu la suma deplasărilor.** Suma e f32 și e singurul loc care a văzut căderea; o „pază” acolo (tăiere, înlocuire cu 0) ar
  ascunde NaN-ul și ar lăsa să treacă gunoiul finit al lui K3 din greutățile straturilor 0–1. **Asta ar fi cea mai rea alegere.**
- **Plasa e completă în straturi** (CITIT, ca revizia §2): toate cele 4 liniare ale unui strat au deplasare f32 din același dY
  (`train_step.rs:3339`, `3366`, `3407`, `3482`), deci o depășire a oricărui dY ajunge în normă. Capul nu are deplasare, dar d(logits)
  e mărginit (|p − y| ≤ 1 ori S / rânduri), deci acolo depășirea nu are de unde veni (DEDUS, necitit pe toate rescrierile nopții).
- **Paza propusă = P3 al reviziei: pasul REFĂCUT cu S / 2** (nou în bibliotecă, §4: `ScaleGuard::after_norm_redo`): la o normă
  nefinită **nu** se trimite `opt_step` (w, m, v și contorul AdamW neatinse, ca la `opt_split` din 498), S se înjumătățește și
  **același pas se reface de la capăt, cu toate cele 4 micro-loturi** (aceleași ferestre; vinovatul e unul dintre primele trei, deci
  nu ajunge refacerea ultimului). După cel mult 4 refaceri la rând, sau sub podeaua 1.024, oprire ca azi. S crește înapoi (× 2) după
  2.000 de pași buni, niciodată peste 16.384. **Fără depășire, fiecare pas e exact cel de azi** (aceleași lansări, aceeași ordine;
  același S). Față de varianta din 498 („pasul sărit”, lotul pierdut), refacerea **nu pierde lotul și nu schimbă ordinea datelor**.
- Schimbă matematica **doar după o depășire** (pasul refăcut are altă rotunjire f16) → intră doar cu regula A / B a lui Kronos.
- Nou pentru placă la legare: nimic (aceleași programe; lista ultimului micro-lot trimisă în două bucăți, tăiată înaintea lui
  `opt_step`, plus o citire a normei pe pas — ~0,1–1 ms din ~278, DEDUS).

## 4. Proba (b) `--scara-513 8192` — mai are rost? **Da, și e următorul pas.**
- E gata (OS `3955688`, P6-608), nu cere nimic nou pentru placă și nu scrie nimic.
- Răspunde exact la întrebarea pazei: **ajunge o margine de 2× la locul acesta?** Dacă TRECE de 90.290, refacerea cu S / 2 (§3)
  are leacul pentru acest pas. Dacă CADE, depășirea e de peste 2× → fie mai multe înjumătățiri (paza le face singură, până la podea),
  fie paza țintită a reviziei (P4: doar dS / dO ale atenției pe f32 sau cu scara lor) — o hotărăște Kronos.
- Regula și predicția lui (b) rămân cele scrise la 24 dec 18:08 (`C-210_NOTA1801_CERERE.md` §4): TRECE = pașii 90.290 … 90.400 cu
  normă și pierdere număr, 65 %. Nu le schimb după (a).
- **Ce i-ar trebui în plus ca să lămurească și dS / dO:** rândul nou `qkv_columns` (§5, T518) la stratul primului nefinit, dacă CADE.

## 5. Predicțiile (scrise înainte)
### 5a. Proba pazei pe placă (după legarea în OS; probă de diagnostic, nu scrie nimic, din punctul 88.000, `ceas 30`)
Rândul (a) + `--garda-scara` (cuvântul OS, de numit la legare), S de pornire 16.384.
| # | Predicția | Regula | Probabilitate |
|---|---|---|---|
| G1 | pașii 88.001 … 90.289 identici cu reluarea de la 16:03 | `compara_pas_lung.py 1624 <nou> --de-la 88001 --pana-la 90289` → `IDENTICE` | 95 % |
| G2 | la 90.290: o refacere, S 16.384 → 8.192, apoi normă număr | rândul gărzii: 1 refacere la 90.290, S după = 8.192 | 65 % (ca (b); aici greutățile de la 90.290 sunt exact cele ale lui A2, la (b) sunt cele după 2.289 pași la S / 2 — G2 e proba mai directă) |
| G3 | pașii 90.291 … 90.400 toți număr | normă și pierdere număr la fiecare | 60 % |
| G4 | `puncte de control scrise in aceasta rulare: 0`, punctul 88.000 neatins | rândul + sha256 `e01eb2b4…` la capăt | 99 % |

### 5b. T518 (PROCESOR, funcții pure pe gazdă: `nvidia_ga104::nefinit`)
| # | Predicția | Regula | Probabilitate |
|---|---|---|---|
| Q1 | un g cu NaN plantat în q și k ale capului 3 din stratul 1 (fără v) → `qkv_columns` numără 64 + 64 în capul 3, 0 în v, iar forma e „dS” | numere exacte + `QkvPattern::QkOnly` | 99 % |
| Q2 | același g + o coloană v a capului 3 → forma „dO / intrarea” | `QkvPattern::WithV` | 99 % |
| Q3 | g de altă mărime sau strat peste numărul straturilor → refuz | `Err` | 99 % |
| Q4 | g curat → `Clean`; rândul pentru raport e ASCII | `Clean` + `is_ascii` | 99 % |
| R1 | `after_norm_redo` pe 5.000 de norme număr la S = plafon → mereu `Apply`, S neschimbat (= azi) | toate `Apply`, S = 16.384 | 99 % |
| R2 | NaN → `Redo { s: 8192 }` (același pas), apoi număr → `Apply`; după 2.000 buni S = 16.384 | secvența exactă | 99 % |
| R3 | 5 NaN la rând → a cincea `Stop`; de la S = podea, un NaN → `Stop` | `Stop` | 99 % |
| R4 | `after_norm` (pasul sărit, 498) neschimbat de adăugare | testele T512 trec neatinse | 99 % |

**Ce a ieșit (T518, PROCESOR, `crates/nvidia-ga104/tests/calc_c210_nefinit_coloane.rs`): 2 / 2 PASS, Q1–Q4 DA, R1–R4 DA.**
- Q1: `coloanele qkv ale stratului 1: capul 3 (q 64, k 64, v 0); doar q / k: dS (scorurile) a iesit nefinit, probabil la rotunjirea f16`.
- Q2: același + o coloană v → `capul 3 (q 64, k 64, v 1); si v: dO (dV = P^T dO) sau intrarea atentiei era deja stricata`.
- R2: `Redo { s: 8192 }` → `Apply { 8192 }` → după 2.000 de pași buni `Apply { 16384 }`. R4: T512 (SIMULARE) trece neatins (3 / 3).
- Verificat local: `cargo fmt --check`, `clippy -D warnings` (nvidia-ga104 + T518), build `no_std` x86_64, T512 + T518. Doar adăugat:
  `qkv_columns`, `QkvColumns`, `QkvPattern`, `RedoVerdict`, `ScaleGuard::after_norm_redo`; nimic redenumit sau șters.

## 6. Pentru OS (propunere, NETESTATĂ în QEMU): `integration/cyber-universe/C-210_nota0751/README.md`
1. **Acum, nimic nou de legat pentru (b):** proba (b) rulează pe `3955688` așa cum e.
2. **La (b) și la orice probă `--nefinit-unde`:** după rândurile lui `locate`, un rând `qkv_columns(arch, &g, l)` pentru stratul primului
   nefinit, dacă e `atentie.in_proj_bias` (aceeași citire a lui `g`; nimic nou pentru placă).
3. **Paza (după A / B-ul lui Kronos):** `--garda-scara` = lista ultimului micro-lot tăiată la `opt_split`; după citirea normei,
   `after_norm_redo`: `Apply` → `opt_step`; `Redo { s }` → listele refăcute toate cu `s` (`check_scale_pair` înaintea trimiterii) și
   același pas de la micro-lotul 0, `acc` refăcut; `Stop` → oprire ca azi. Rândul `ScaleGuard::line()` la `pas-lung`.
