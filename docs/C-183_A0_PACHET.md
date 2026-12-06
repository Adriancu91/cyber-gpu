# C-183 A0 → Cyber-GPU: citirea pachetului de pornire Kronos (sesiunea 401)

Sesiunea Cyber-GPU 401, 6 dec 2026, ~08:15 (ora României), în cloud, **fără placă**. Coada C-157: C-183 G2 e gata în
SIMULARE; O1 (comanda din OS) e a sesiunii OS, P1 e pe placă cu Adrian. Între timp Kronos a terminat partea pe procesor
a lui A0 (hub `integrare/kronos/PACHET_OS.md`, 6 dec 07:18): `ferestre.bin` (KFE1), `reteta.json`, iar `start_f32.kgr`
vine după „da init” (S165). Pasul acesta pregătește în crate-urile noastre cele două lucruri pe care O1 le va citi.

## 1. Ce am găsit citind fișa (înainte de cod)

1. **O lipsă reală pe drumul înapoi (L10).** Unealta Kronos `unelte/kgr1_in_model_pt.py` (`kgr1_in_salvat`) refuză un
   fișier fără cheile `kronos.setari`, `kronos.vocabular`, `kronos.ordine`. Funcția noastră din G1,
   `gpu_compute::kgr1::kronos_f32_keys`, scrie doar cheile obișnuite (`arhitectura` … `tokenizer.bpe`). Deci un model
   antrenat în OS și salvat cum spune nota G1 **n-ar putea fi trecut în `model.pt`** → examenele K1 n-ar avea ce citi.
   Remediul (doar adăugări): cheile se citesc din `start_f32.kgr` al pachetului și se duc neschimbate în modelul salvat,
   cu o singură schimbare, `sursa`. Startul și modelul antrenat au aceeași arhitectură, aceleași setări, același
   vocabular, aceeași ordine — deci copierea cheilor e exactă.
2. **`ferestre.bin` nu are încă un cititor în Rust.** Formatul KFE1 e simplu (fișa + `FORMAT.md` din pachet); îl scriem
   noi, după specificație (nu traducere a codului Python).

## 2. Ce se adaugă (doar adăugări, interfața veche neschimbată)

- `gpu_compute::kgr1::read_keys(f)` → toate cheile-valori ale unui fișier KGR1, în ordinea din fișier (`OwnedValue`:
  Int / Float / Text).
- `gpu_compute::kgr1::carry_keys(start_keys, arch, sursa)` → cheile modelului salvat: aceleași, în aceeași ordine, cu
  `sursa` înlocuită; refuză dacă lipsește una din cele 3 chei `kronos.*` obligatorii, dacă `fel` ≠ `f32`, dacă
  `arhitectura` ≠ `kronos_gpt` sau dacă forma din chei (`n_straturi`, `n_capete`, `n_emb`, `context`, `vocabular`) ≠
  `arch`. Plus `key_values(&[(String, OwnedValue)])` → `Vec<(&str, KeyValue)>` pentru `header_f32` de azi.
- `gpu_compute::kfe1` (nou): `Windows::parse(bytes)` — antetul (pași, adunare, lot, context, K, grupele), începuturile
  (i64) și grupele (u8); `index(step, micro, j)` = (pas × adunare + micro) × lot + j; `start(i)`, `group(i)`;
  `window_len(Phase)` = context + K pe bucăți, context + 1 pe simboluri; `batch(step, micro)` → cele `lot` începuturi.
  Refuză: alt început decât `KFE1`, altă versiune decât 1, mărime ≠ antet, depășiri la înmulțiri, început negativ,
  grupă ≥ G și ≠ 255, nume de grupă care nu e UTF-8. Fără panică pe nicio intrare.

## 3. Predicțiile (scrise ÎNAINTE de cod)

- **A1 — aceiași octeți ca scriitorul Kronos.** Un fișier „start” scris de `exporta_greutati.scrie` (Python, Kronos,
  neschimbat) cu cheile lui `chei_kgr1` (15 chei, cu `kronos.*` cu diacritice și `kronos.metadata` gol) pe un model mic:
  Rust îl citește (`read_f32` + `params_for` trec, `ModelCard::from_kgr1` trece), duce cheile cu `sursa` nouă și scrie
  „modelul antrenat” (alte numere, aceeași formulă și în Python) → fișierul Rust = fișierul scris de Python cu aceleași
  chei și aceleași numere **octet cu octet**. (Risc: alinierea la 32 sau ordinea cheilor; DEDUS ~85 % să treacă din
  prima.)
- **A2 — cheile duse.** 15 chei, în aceeași ordine, doar `sursa` diferă; textele cu diacritice identice octet cu octet.
- **A3 — refuzurile.** Fără `kronos.ordine` → eroare; `fel` = `q8_0` → eroare; `n_emb` alt decât `arch` → eroare;
  un fișier G1 de azi (doar `kronos_f32_keys`) → eroare cu mesaj clar (asta e exact lipsa de la §1.1).
- **F1 — mărimea fișierului real.** Formula antetului dă pentru pachetul real (16 296 pași × 2 × 12, cele 7 grupe
  `en wiki web carti ro_alt cod numere`) exact **3 520 029 o** — mărimea scrisă în fișă (36 + 28 + 29 + 9 × 391 104).
  Verificare independentă a așezării câmpurilor: dacă am pune pașii pe 32 de biți, ar ieși 3 520 025.
- **F2 — citirea.** Un `ferestre.bin` mic scris de unealta noastră de test după `FORMAT.md` (3 pași × 2 × 4, 7 grupe,
  plus un fișier „fără amestec” cu toate grupele 255): toate începuturile și grupele citite = cele scrise; `index` =
  ordinea din fișă; `window_len` 516 / 513 la context 512, K 4.
- **F3 — refuzurile.** Magic greșit, versiunea 2, un octet în plus / în minus, grupa 7 la G = 7, început negativ,
  `pasi` uriaș (înmulțirea depășește) → eroare, niciodată panică.

Toate pe procesor (CALCUL, nu SIMULARE: nu e nimic de placă aici). Nimic nou pentru placă.

## 4. Rezultatul

Cod + test: `gpu_compute::kfe1` (nou), `kgr1::{read_keys, carry_keys, key_values, OwnedValue, KRONOS_BACK_KEYS}`
(adăugări), T432 (`crates/gpu-compute/tests/c183_a0_package.rs`, 5 teste). Fixturile `tests/date/pachet_a0_mic/` le
scrie `tools/c183_a0/genereaza_fixturi.py` cu scriitorul Kronos neschimbat (importat din copia `cyberspace` dată ca
argument; nimic copiat). Sumele SHA-256:

```
c182f51198630e8778fd4357cb73b6883ea81934b2d9d67a7bbdf6e81886a21a  start.kgr            (6 400 o)
86f1e29d461f5d49c3faba706f17f474a14307d7cc0a86f5ab5f2ce8fd0de20c  antrenat.kgr         (6 400 o)
be2a5ea7bdeba6af6cc49c210d3e2e0edc83dad9ef2c2e7860e52014ca5b86b8  ferestre_amestec.kfe1 (309 o)
e77fe54b84003a12e1b3d9a632115cc09c42aa0c4dfb057264388058ccbad03e  ferestre_uniform.kfe1 (309 o)
```

| predicția | rezultat |
|---|---|
| A1 aceiași octeți ca scriitorul Kronos | **CONFIRMAT** din prima: fișierul întreg și cel scris pe bucăți (antet + tensori) = `antrenat.kgr` octet cu octet |
| A2 cheile duse | **CONFIRMAT**: 15 chei, aceeași ordine, doar `sursa` diferă, diacriticele identice; fișierul scris poartă iar cheile |
| A3 refuzurile | **CONFIRMAT**: fără oricare din cele 3 chei `kronos.*` / fără `sursa` / `fel` q8_0 / `n_emb` 16 / alt număr de straturi → eroare; fără `kronos.metadata` → merge (opțională la Kronos); fișierul G1 de azi → eroare |
| F1 mărimea pachetului real | **CONFIRMAT** (CALCUL): 3 520 029 o; fișierele mici: 309 o = formula |
| F2 citirea | **CONFIRMAT**: 24 de începuturi (> 2³², deci chiar pe 64 de biți) și grupe = cele scrise; `index` ca în fișă; 516 / 513; scriitorul nostru = scriitorul de test după FORMAT.md, octet cu octet |
| F3 refuzurile | **CONFIRMAT**: magic, versiune, ±1 octet, grupa 7, început negativ, `pasi` = 2⁶⁴−1, orice tăietură → eroare, fără panică |

Nimic nou pentru placă. Ce NU e verificat: fișierele reale ale pachetului (stau pe workstation, nu în repo), `reteta.json`
(nu e în hub) și `start_f32.kgr` (încă nescris, după S165 „init”). Nota pentru OS:
`integration/cyber-universe/C-183_A0_pachetul-kronos.md`.

## 5. Partea a doua (sesiunea 402): rețeta pachetului → `RunConfig` (plan + predicții ÎNAINTE de cod)

Sesiunea 402, 6 dec 2026, ~11:12, în cloud, fără placă. `reteta.json` nu e în hub (doar sumele: 9 228 o / 9 243 o), dar
**codul care îl scrie e public**: `cyberspace/unelte/pachet_os.py` (`main`, `_argv_din`, `argumente_din_rulare`), iar
comanda rulării de referință `S160_A_t38` e scrisă în raportul Kronos `docs/rapoarte/2026-12-05_1959_S160_date_d4.md`
(§(3): cea de la (1) cu `--minute 38 --minute-bucati 15.2 --incalzire-minute 1.9 --racire-minute 9.5`). Rețeta are
`argumente` (= `vars(...)` al parserului `laborator_date`) și `comanda_windows` (doar opțiunile diferite de implicite).

### 5.1 Ce lipsește azi

`run_loop::RunConfig` (G1) se construiește de mână. O1 (comanda din OS) va trebui să-l umple din pachet; dacă o
socoteală (minute → secunde, faza pe bucăți doar la rețeta 1) e făcută altfel decât la Kronos, bucla din OS ar trece pe
simboluri sau ar răci rata în altă secundă decât Windows — tocmai ce măsoară P1 (c). Și nimic nu verifică azi că
`ferestre.bin` (adunare, lot, context, K) și startul (straturi, capete, n_emb, context) sunt ale aceleiași rețete.

### 5.2 Ce se adaugă (doar adăugări)

- `run_loop::KronosArgs` — câmpurile `laborator_date` care contează pentru buclă și formă (`reteta`, `minute`, `k`,
  `minute_bucati`, `straturi`, `capete`, `n_emb`, `context`, `lot`, `adunare`, `rata`, `incalzire_minute`,
  `racire_minute`, `secunde_intre_randuri`), cu implicitele parserului Kronos (`KronosArgs::DEFAULT`).
- `KronosArgs::from_command(text)` — citește `comanda_windows` (opțiunile lipsă = implicite, ca argparse). Opțiunile
  cunoscute care nu schimbă bucla (`--iesire`, `--harta`, `--amestec` — ponderile sunt deja în grupele din
  `ferestre.bin` —, `--samanta`, `--dispozitiv`, `--martori`, `--fara-r1`, `--fara-examene`, `--memorie-max-gb`) se
  acceptă; refuză: opțiuni necunoscute, `--amestec-2` / `--minut-schimb` (tragerea după ceas; pachetul le refuză și el),
  valori lipsă sau necitibile, `--reteta` lipsă sau ≠ 0/1, rețeta 1 cu K < 2 sau `minute_bucati` ≤ 0 (ca
  `argumente_din_rulare`).
- `RunConfig::from_kronos(&KronosArgs)` — aceleași operații f64 ca Kronos: buget `minute · 60.0`, încălzire / răcire
  `· 60.0`, faza pe bucăți `patch_seconds(minute_bucati, k, buget)` doar la rețeta 1 (la 0: K = 1, minute 0),
  `micro = adunare`, `batch = lot`, `ctx = context`, semnale `secunde_intre_randuri`, `max_steps = 0`.
- `KronosArgs::check_windows(&kfe1::Windows)` și `KronosArgs::check_arch(&Arch)` — refuză pachetul dacă `ferestre.bin`
  sau startul nu sunt ale acestei rețete (adunare, lot, context, K-ul fazei; straturi, capete, n_emb, context).

Fixtura (`tools/c183_a0/reteta_fixtura.py`, importă codul Kronos **neschimbat** din copia dată ca argument): parsează
comanda S160_A_t38 publicată cu `laborator_date.parser()`, scrie blocurile `argumente`, `comanda_windows`
(`pachet_os._argv_din`), `setari_model` (`laborator_trepte.setari_model`), `faze` ca în `pachet_os.main`, plus rata
(`ModelTrepte.rata_dupa_ceas`) și pragul bucăților (`ModelTrepte.secunde_bucati`) chemate pe setările acestea, în 24 de
secunde alese (marginile fazelor, 0, bugetul, după buget). Valorile f64 se dau ca biți.

### 5.3 Predicțiile

- **R1 — rețeta S160_A_t38 dă exact numerele Kronos.** Din `comanda_windows` scrisă de `_argv_din`: buget **2 280 s**,
  bucăți **912 s**, încălzire **114 s**, răcire **570 s**, adunare 2, lot 12, context 512, semnale 60 s, vârf 6e-4 —
  fiecare = valoarea din `setari_model` / `faze` **bit cu bit**; 12 288 simboluri pe pas. (Risc: `1.9 · 60.0` nu e
  exact 114 în f64 — tocmai de aceea comparăm biții, nu zecimalele; DEDUS ~95 %.)
- **R2 — rata în cele 24 de secunde = `rata_dupa_ceas` Kronos bit cu bit**, iar faza (bucăți dacă `acum < prag`) = a lui
  Kronos în toate.
- **R3 — dus-întors.** `from_command(comanda_windows)` = `argumente` din fixtură pe toate cele 14 câmpuri; comanda
  originală din raport (cu `--minute 40 …` înlocuite) dă același `KronosArgs` ca `comanda_windows` (aceeași rețetă,
  scrisă altfel: opțiunile implicite lipsă / prezente).
- **R4 — implicitele.** `--reteta 0 --iesire x` → `KronosArgs::DEFAULT` cu rețeta 0 → fără fază pe bucăți (0 s), buget
  3 600 s, adunare 8; `--reteta 1 --iesire x` → bucăți 2 400 s (40 min < 60 min).
- **R5 — refuzurile.** Opțiune necunoscută, `--amestec-2 …`, `--minute` fără valoare, `--minute abc`, `--reteta 2`, fără
  `--reteta`, `--reteta 1 --k 1` → eroare, fără panică.
- **R6 — potrivirea cu pachetul.** `check_windows` trece pe un `ferestre.bin` cu antetul pachetului real (16 296 × 2 ×
  12, context 512, K 4) și refuză lot 6 / K 1 / context 256; `check_arch` trece pe 12 × 12 × 768 × 512 și refuză 11
  straturi. La rețeta 0, K-ul cerut e 1.

Toate pe procesor (CALCUL). Nimic nou pentru placă.

### 5.4 Rezultatul (sesiunea 402)

Cod (doar adăugări, `gpu-compute`): modulul nou `run_recipe` (`KronosArgs`, `KronosArgs::DEFAULT`, `from_command`,
`k_bucata`, `patch_minutes`, `check_windows`, `check_arch`; `RunConfig::from_kronos`), `KronosArgs` reexportat și din
`run_loop`. Test T433 (`crates/gpu-compute/tests/c183_a0_recipe.rs`, 5 teste). Fixturile `tests/date/reteta_s160/` le
scrie `tools/c183_a0/reteta_fixtura.py` cu codul Kronos neschimbat (importat dintr-o copie `cyberspace` la `1dd0842`,
PyTorch pe procesor, nimic copiat):

```
80f951f9a78892ee5a6ce5d2afb9ff848472a163401349c93e7828422686b98b  reteta_fixtura.json (1 770 o)
5153ac552c1185eab1f7436398c641f7868cbc81922f50d971440d371d225d67  asteptat.txt        (1 372 o)
```

`comanda_windows` scrisă de `_argv_din` pentru S160_A_t38: `--reteta 1 --minute 38.0 --minute-bucati 15.2 --iesire
lucru/laborator/S160_A_t38 --adunare 2 --incalzire-minute 1.9 --racire-minute 9.5 --fara-r1 --amestec … --martori`
(`--k 4`, `--rata 6e-4`, `--samanta 1163`, `--dispozitiv cuda` lipsesc: sunt implicitele).

| predicția | rezultat |
|---|---|
| R1 numerele S160_A_t38 | **CONFIRMAT** din prima: 2 280 / 912 / 114 / 570 s, vârf 6e-4, semnale 60 s, 2 × 12 × 512 = 12 288 simboluri pe pas — toate = `setari_model` / `secunde_bucati` Kronos **bit cu bit** (`1.9 · 60.0` dă exact 114 în f64) |
| R2 rata și faza în 24 de secunde | **CONFIRMAT**: `ClockLr::at` = `rata_dupa_ceas` bit cu bit în toate (marginile încălzirii, ale fazei pe bucăți la 912 s ± 1e-9, ale răcirii, bugetul, după buget); faza la fel |
| R3 dus-întors | **CONFIRMAT**: cele 14 câmpuri = `argumente` din fixtură; comanda din raport (toate opțiunile scrise) = `comanda_windows` (doar cele diferite); doar opțiunile, fără program = la fel |
| R4 implicitele | **CONFIRMAT**: rețeta 0 → fără fază pe bucăți, 3 600 s, adunare 8; rețeta 1 → 2 400 s; 10 min cu bucăți 40 min → 600 s (`min`, ca Kronos) |
| R5 refuzurile | **CONFIRMAT**: 14 intrări greșite (necunoscut, `--amestec-2`, fără valoare, `abc`, `nan`, `--reteta 2`, fără `--reteta`, K 1, bucăți 0, lot 0, K −4, `--minute=38`, gol) → eroare, fără panică; rețeta 0 cu K 1 trece (ca la Kronos) |
| R6 potrivirea cu pachetul | **CONFIRMAT**: antetul pachetului (2 × 12, 512, K 4) trece; lot 6 / K 1 / context 256 / adunare 8 refuzate; la rețeta 0 se cere K 1; forma 12 × 12 × 768 × 512 trece, 11 straturi / context 513 refuzate |

Ce rămâne NOT TESTED: `reteta.json` reală (9 228 o, pe workstation; comanda din ea e scrisă de același `_argv_din`, deci
DEDUS să dea același rezultat), fișierele reale ale pachetului, orice pe placă.

**O diferență de știut (nu se schimbă nimic acum):** rețeta Kronos spune `precizie: bf16 cu autocast`, greutățile și
AdamW în f32; pasul din OS (`--pas-q8`, lanțul implicit) e pe 8 biți / f16, cu greutățile și AdamW în f32. Bucla și rata
sunt acum aceleași biți; pierderea pe pas nu va fi (altă precizie) — exact ce măsoară pragurile P1 (c) (|Δ pierdere| ≤
0,03 la 5 și 30 min). Restul rețetei: AdamW (0,9 / 0,999 / 1e-8, scădere 0,1 pe toți parametrii, tăiere 1,0) = cel din
`gpu_compute::train::AdamW` și pasul de aur; `dropout` 0; `abatere_incorporari` nu contează (startul vine din fișier);
amestecul e deja în grupele din `ferestre.bin`. Nimic nou pentru placă.
