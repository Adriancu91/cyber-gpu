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

(se completează după cod)
