# C-210 — drumul de mărire pe placă: Kronos 16 × 768, mărit din modelul antrenat, în forma lui de antrenare

Sesiunea Cyber-GPU 483, 23 dec 2026, de la 12:10 (ora României), în cloud, **FĂRĂ placă**. Comanda: **C-210** / C-205, nota
centrului din **10:40** („MĂRIREA, «da»-ul lui Adrian: la 16 × 768, din modelul antrenat, imediat ce conversația trece EC-1 și G-1
trece … **cyber-gpu + cyber-universe: G-1 și drumul de mărire pe placă devin prioritare** după ce e în lucru M-1; proba pe placă o
pune centrul în coadă. Peste 16 × 768: alt «da»”). M-1 e în lucru la OS (preluat 09:40). Testul nou: **T500**
(`crates/nvidia-ga104/tests/sim_c210_drumul_marit.rs`). Nimic de aici n-a rulat pe placă.

## 1. Ce înseamnă „drumul de mărire pe placă”

Brațul B al comparației lui Kronos (S222: 16 × 768 mărit față de 12 × 768 nemărit, 304 min fiecare, aceleași date și ferestre)
trece pe placă prin patru lucruri, toate deja în biblioteca noastră, dar niciodată puse cap la cap:

1. **mărirea** (`model_mare::grow`, T499): din modelul de 12 × 768 de pe disc, „printre” (după straturile 2, 5, 8, 11), straturile
   noi = copia celui de dedesubt cu ieșirile (`atentie.out_proj`, `mlp.2`, greutate + deplasare) la zero; m, v ale celor noi zero.
   Am verificat azi că regula se potrivește cu modelul lui Kronos (`module/model_gpt.py`, `_Bloc`): în fiecare strat ordinea
   `named_parameters()` e `ln1` (2), `atentie.in_proj_*` (2), `atentie.out_proj.*` (2), `ln2` (2), `mlp.0` (2), `mlp.2` (2) →
   ieșirile sunt tensorii 4, 5, 10, 11 = `ZERO_OUTPUTS`. Deci modelul mărit în OS și cel al lui Kronos (S221) au aceleași numere.
2. **forma** (`model_mare::choose`, T497): la 16 × 768, 6 × 4 cu zonele comune e doar **LA LIMITĂ** (+303 MiB peste rezervă,
   DEDUS); **3 × 8 cu zonele comune INCAPE** (+2 424 MiB, pasul ~411 ms, DEDUS). Ambele fac **24 de ferestre pe pas** → aceeași
   rețetă și aceleași ferestre ca brațul A (6 × 4), doar gruparea lor pe placă diferă.
3. **zonele comune** (`Accum::micro_mixed_shared` + `first_copy`, T495; codul OS ~60–120 de rânduri, nota C-205): fără ele
   16 straturi nu încap deloc.
4. **starea AdamW rămâne pe placă** (la 16 × 768 nu e nevoie de M-1; M-1 e pentru ≥ 196 M).

Ce lipsea: dovada că cele patru merg **împreună**, și regula probei scurte pe placă, scrisă înaintea cifrei.

## 2. Predicțiile SIMULĂRII D1–D5 (scrise ÎNAINTEA codului; nu se schimbă după cifre)

Forma mini = cea din T495 / T499 (vocabular 16 384, context 32, E 64, 4 capete, AdamW, S = 1024). Modelul „antrenat” = 2 straturi
după 4 pași (ca T499). „6 × 4” al formei mini = lot 2 × 4 micro-loturi; „3 × 8” = lot 1 × 8 micro-loturi, pe **aceleași 8 rânduri**.

| Nr. | Ce | Regula | Predicția |
|---|---|---|---|
| D1 | startul brațului B = capătul brațului A | modelul mărit (2 → 4 printre, 2 → 3 sus), pe drumul cu adunare și zone comune (n = 4, lot 2): pierderile pe toate rândurile celor 4 micro-loturi ale primului pas identice la bit cu ale modelului nemărit pe același drum | DA, 85 % |
| D2 | gruparea nu schimbă pierderea unui rând | modelul mărit, primul pas: lot 1 × 8 față de lot 2 × 4 pe aceleași 8 rânduri → fiecare pierdere de rând identică la bit; media pasului diferă cel mult 1e-6 (relativ) | DA, 75 % |
| D3 | modelul mărit pe drumul de pe placă = drumul de azi | modelul mărit, lot 1 × 8 cu zonele comune față de adunarea de azi (n − 1 copii), 3 pași: pierderile, normele, greutățile, `acc` identice la bit | DA, 85 % |
| D4 | forma aleasă la 16 × 768 | la liberul MĂSURAT 7 474 MiB: `choose(16)` = 3 × 8 comune, INCAPE, marja 2 300 … 2 550 MiB, pasul 395 … 425 ms; 6 × 4 comune = LA LIMITĂ (250 … 350 MiB), pornește doar ca probă | DA, 90 % |
| D5 | judecata probei de pe placă (§3) în cod | `model_mare::judge_grow_probe`: pe rânduri inventate, fiecare regulă DP-1…DP-4 dă DA / NU / NEDECIS cum scrie în §3; verdictul întreg | DA, 90 % |

## 3. Proba scurtă pe placă „DP” și regula ei (scrisă ÎNAINTEA cifrei; o pune centrul în coadă, ≤ 30 min de placă)

**Ce e nou pentru placă:** forma 16 × 768 (aceleași programe, de 16 ori pe strat în loc de 12) și copia `acc = g` a zonelor comune
(programul de copiere din 1.9, deja pe placă). Niciun registru și nicio comandă nouă. Totul oprit implicit, sub o opțiune OS.

**Rândurile (o listă, în ordinea asta):**
- **(r)** martorul: modelul K-C1 (sau 1.9 de noapte), 12 × 768, 6 × 4, drumul de azi, **20 de pași**, aceleași ferestre de început;
- **(a)** același model **mărit în OS** la 16 × 768 printre, **3 × 8 cu zonele comune**, **200 de pași**, aceleași ferestre;
- **(b)** (opțional, aceeași listă) mărit, **6 × 4 cu zonele comune**, 200 de pași — pornește doar ca probă (LA LIMITĂ).

**Regula (citită mecanic de `judge_grow_probe`):**
- **DP-1 (startul corect):** pierderea pasului 1 la (a) față de (r): |Δ| ≤ 1e-5 (gruparea 3 × 8 schimbă doar ordinea adunării
  celor 24 de pierderi, D2); la (b) față de (r): **diferența 0** (aceeași grupare, D1). NU → greșeală în mărire sau în zonele
  comune: **nu se antrenează nimic mărit**.
- **DP-2 (încape):** la (a), liberul pe placă după arenă ≥ 300 MiB (pragul M-1c al centrului). (b) doar notat.
- **DP-3 (nu diverge):** toate pierderile (a) numere finite și media pașilor 151–200 ≤ media pașilor 1–50 + 0,05.
- **DP-4 (pasul, informativ, nu pică proba):** mediana pasului (a) în 411 ms ± 15 % (350 … 473); (b) în 356 ms ± 15 %. În afara
  benzii = socoteala noastră se reface, nu „picat”.
- **Verdictul:** DP-1, DP-2, DP-3 DA → **drumul de mărire merge pe placă**: brațul B al lui S222 poate intra în coadă la 3 × 8
  (sau la 6 × 4, dacă (b) are și DP-1 = 0, DP-3 DA și liberul ≥ 300 MiB — e cu ~13 % mai rapidă). Lipsă de rând = NEDECIS.

**Predicțiile noastre (înaintea cifrei):** DP-1 DA (85 %; la (b) diferența 0); DP-2 DA, liberul la (a) ~2 400–2 700 MiB (80 %);
DP-3 DA (85 %); DP-4 în bandă (65 %); (b): liberul ~250–600 MiB, sub 300 cu 40 %.

**Ce NU spune proba:** dacă modelul mărit învață mai bine (asta e S222, al lui Kronos); nici viteza de pe forma mărită ca record.

## 4. Pentru OS (ce leagă, pe scurt; nota întreagă în `integration/cyber-universe/C-210_drumul_marit.md`)

Opțiunea nouă, oprită implicit (de pildă `--mareste-16`): după încărcarea modelului de 12 × 768, `model_mare::grow(…, 16,
Placement::Spread, NewLayer::CopyBelow)` pe greutăți și `NewLayer::Zeros` pe m, v (sau m, v zero peste tot, dacă pornirea e din
`start_f32.kgr`); în raport harta `grow_map` și suma SHA-256 a greutăților mărite (pentru comparația cu S221); poarta `choose(16,
liberul MĂSURAT)`; `Plan::new_tiles3` la 16 straturi; adunarea cu `micro_mixed_shared` + `first_copy`. La 304 min: dacă rata
lui Kronos merge după pași, nu după timp, capătul ei trebuie pus la pașii brațului B (pasul lui B e ~1,5 × al lui A, DEDUS, deci B face ~2/3 din pașii lui A în același timp).

## 5. Rezultatul (după rulare)

`cargo test --release -p nvidia-ga104 --test sim_c210_drumul_marit -- --nocapture` (sesiunea 483, 23 dec, ~96 s): **5 / 5 PASS**.

| Nr. | Rezultat | Predicția |
|---|---|---|
| D1 | **DA** (SIMULARE) — 2 → 4 printre și 2 → 3 sus, planurile `Plain` și `Fused`, n = 4, lot 2, zonele comune: 4 micro-loturi × 64 de rânduri identice la bit cu modelul nemărit; media pasului 1 = 9,714078 la amândouă | împlinită |
| D2 | **DA** (SIMULARE) — lot 1 × 8 față de lot 2 × 4 pe aceleași 8 rânduri: toate cele 256 de pierderi de rând identice la bit; media pasului chiar egală (abaterea relativă 0, sub 1e-6) | împlinită |
| D3 | **DA** (SIMULARE) — modelul mărit, lot 1 × 8, zonele comune = adunarea de azi, 3 pași: pierderile, normele, greutățile și `acc` la bit; ieșirile straturilor noi învață | împlinită |
| D4 | **DA** (CALCUL / DEDUS) — 16 × 768 → 3 × 8 comune, INCAPE, +2 424 MiB, pasul ~410,7 ms; 6 × 4 comune LA LIMITĂ, +303 MiB, ~356,2 ms, pornește doar ca probă | împlinită |
| D5 | **DA** — `judge_grow_probe` pe 9 cazuri inventate: DA / NU / NEDECIS cum scrie în §3; lipsa unui rând nu dă niciodată DA | împlinită |

Verificări: fmt; clippy `-D warnings` (biblioteca + T500); build `x86_64-unknown-none`; lib 622 PASS; T497 PASS.

**De știut, cinstit:** forma mini nu are cuantizarea pe rânduri la scara lui Kronos; dacă pe placă (a) iese cu Δ ≠ 0 dar ≤ 1e-5
față de (r), e ordinea adunării celor 24 de pierderi (DP-1 trece); orice abatere mai mare = greșeală. Pe placă: NOT TESTED.
