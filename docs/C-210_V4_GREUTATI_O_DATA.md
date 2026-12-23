# VITEZA nr. 4 și nr. 5 din revizie: greutățile rotunjite o dată pe pas; adunarea în coada produselor

**Sesiunea Cyber-GPU 486, 23 dec 2026, cloud, FĂRĂ placă.** Totul de aici e **SIMULARE** (modelul `gpu-sim`), CALCUL sau DEDUS.
Sursa: nota centrului 18:06 la C-210 (hub, `COMENZI.md`): „din `VITEZA.md` întâi cele două fără risc (greutățile rotunjite o dată
pe pas; adunarea în coada produselor, −374 MiB — ajută M-1), restul doar cu măsurare pe placă cerută centrului”;
`echipa-25/e25-revizie-motor/VITEZA.md` §4, §5; profilul MĂSURAT din `HARTA-PAS.md`. COADA nr. 21.

## 1. Nr. 4 — ce spune revizia și ce am verificat în cod

- La forma lui Kronos (lot 6 × 4, zonele comune C-205) fiecare micro-lot își reface la început copiile int8 ale greutăților
  (etapa „q8”, 3 lansări `q8_wmax` / `q8_wscale` / `q8_wq` pe tabelul tuturor Linear, MĂSURAT 1 632 µs) și copia f16 a tabelului
  de simboluri pentru cap (etapa „f16”, 1 `f16_copy`, MĂSURAT 169 µs). Greutățile se schimbă doar la `opt:pas`, la ultimul micro-lot.
- Verificat în bibliotecă: lansările acestea au în profil etichetele `q8:copie-greutati` (`train_profile::Q8_COPY_TAG`, puse de
  `StepProfile::with_q8` pentru `Q8Kind::Weight`) și `f16:copie-greutati` (`F16_COPY_TAG`, `V10Kind::Copy`). Ambele stau la
  începutul pasului, înaintea oricărui calcul. Copiile stau în zonele planului (zona pe 8 biți, zona f16), deci **doar cu zonele
  comune** (același plan la toate micro-loturile, `Accum::micro_mixed_shared`) micro-loturile 1 … n−1 citesc ce a scris micro-lotul 0.
  Pe drumul vechi (`micro_mixed`, micro-lotul 0 pe un plan cu g = acc și zone proprii) săritul ar citi copiile pasului trecut.
- Partea noastră (doar adăugări): `grad_accum::weights_once` — din lista de QMD a unui micro-lot și semnul „copie de greutăți” al
  fiecăreia, scoate copiile la micro-loturile 1 … n−1; micro-lotul 0 rămâne întreg. Semnele: `weight_copy_mask_q8` (din
  `Q8Kind`) și `weight_copy_mask_tags` (din etichetele profilului, prinde și `f16_copy`); `StepProfile::tags` (citirea etichetelor).

## 2. Predicțiile pentru nr. 4 (scrise ÎNAINTEA codului și a testului; regula nu se schimbă după cifre)

Forma: modelul mic al T416 (vocabular 16 384, context 64, E 128, 2 capete, 2 straturi, lot 2 × 64; lanțul `-wqa` = `finish_wq_dyx`, `cols_t` v3), adunare **n = 4**,
**3 pași**, **12 loturi diferite** (câte unul pe micro-lot), zonele comune (toate micro-loturile pe planul cu g; după micro-lotul 0
copia `acc = g`), ca forma lui Kronos.

| # | Ce | Regula (DA dacă) | Predicția |
|---|---|---|---|
| V4-1 | Greutățile o dată (micro-loturile 1–3 fără lansările `Q8Kind::Weight`) față de drumul de azi cu zonele comune | pierderile celor 12 micro-loturi, normele celor 3 pași, greutățile după pasul 3, `acc` și copiile int8 păstrate: **identice la bit** | DA, 90 % |
| V4-2 | Câte lansări | pe pas: 3 × (n − 1) = **9 QMD mai puțin**; programele de rotunjire a greutăților rulează 1 dată pe pas, nu 4 | DA, 95 % |
| V4-3 | Martorul de pază: același sărit pe drumul vechi (`micro_mixed`, micro-lotul 0 cu zonele lui) | greutățile după 3 pași **diferă** de drumul de azi în cel puțin o poziție (de aceea `weights_once` e doar pentru zonele comune) | DA, 85 % |
| V4-4 | Refuzurile `weights_once` | semnele de altă lungime; i ≥ n; n care nu e putere a lui 2; o copie de greutăți după prima lansare de calcul (nu la început) → refuzate; o listă fără copii → aceeași listă, 0 scoase | DA, 95 % |
| V4-5 | Semnele din etichete = semnele din `Q8Kind` | pe lista modelului mic: `weight_copy_mask_tags(StepProfile…with_q8.tags())` = `weight_copy_mask_q8(kinds)` | DA, 90 % |
| V4-6 | CALCUL la #513, lot 6 × 4 | QMD mai puțin pe pas: 3 × 3 (q8) + 3 × 1 (`f16_copy`) = **12**; timpul DEDUS: 3 × (1 632 + 169) µs = **−5,4 ms din 273,4 (−2,0 %)** | DA, 95 % (aritmetică) |

**Pentru placă (doar după legarea în OS; cerere, nu se rulează de aici):** forma lui Kronos 6 × 4, 200 de pași, aceeași pornire
cu martorul. Regula: pierderile la bit cu martorul la fiecare pas (aceleași programe, aceiași biți) și pasul **−4 … −6 ms**.
Predicția: pierderile la bit (90 %), câștigul −4,5 … −5,5 ms (60 %). Nimic nou pentru placă în afară de lansările mai puține:
niciun program, niciun registru, nicio comandă nouă.

## 3. Nr. 5 — adunarea în coada produselor: ce am verificat (fără cod în sesiunea asta)

(Completat după nr. 4, în aceeași sesiune.)
