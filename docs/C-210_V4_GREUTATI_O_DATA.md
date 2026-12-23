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

Scris după nr. 4, în aceeași sesiune, din citirea listei #513 lot 6 (`list_513`, CALCUL pe gazdă) și a codului. **Nimic de aici n-a rulat.**

- **Memoria (CALCUL): confirmată.** #513 are 98 032 128 de parametri → `g` = `acc` = 4 × 98 032 128 B = **373,97 MiB** fiecare
  (747,9 MiB împreună, ca în revizie). Dacă produsele scriu direct în `acc`, bufferul `g` separat dispare: **−374 MiB** la 12 × 768;
  la 26 × 768 (197 M) ar fi −752 MiB — cam cât îi lipsește lui M-1 sub 4 GiB (nota 18:40), deci se leagă de nr. 22.
- **Cine scrie gradientul (citit din listă, lot 6):** 48 de produse dW (`qkv/out/fc/proj-dW`, pe 8 biți), 1 `cap-dW` (capul f16,
  `mm_tc_v10_tn`), sumele bias și γ/β (`colsum_part` + a doua trecere: cu `-cst` un singur `colsum_tab`), 2 `emb_back`
  (`pozitii` scrie, `simboluri` **adună** peste `cap-dW`: tabelul de simboluri e legat de cap). `gnorm` și `opt:pas` doar citesc.
- **Biții (DEDUS din ordinea operațiilor):** pentru un produs care își calculează întâi rezultatul p în f32 și apoi îl scrie,
  `acc + p` rotunjit o dată = `acc + g` de azi (g = p rotunjit în f32, același număr) → **aceiași biți**, la dW, la `colsum_tab`
  (suma parțialelor, apoi `+ acc`) și la `emb_back pozitii`. **Excepția:** rândurile tabelului de simboluri: azi `acc + (cap + emb)`,
  cu coada `(acc + cap) + emb` → alt ordin al sumei, biți diferiți (în toleranța f32). Revizia spune „biții se schimbă” pentru tot;
  socoteala noastră spune: doar acolo. Se verifică în SIMULARE înainte de orice altceva.
- **De ce nu e „fără risc” și nu intră într-o sesiune:** fiecare producător are nevoie de un mod „adună în acc” în **programul** lui:
  cozile pe 8 biți ale produselor dW, `mm_tc_v10_tn`, `colsum_tab` (și `emb_back`, care are deja „Add”). Asta înseamnă **cel puțin 3
  programe noi compilate cu NAK** (SHA-256 noi pe placă), modelele lor în `gpu-sim`, plus contractul „micro-lotul 0 scrie” — exact
  locul greșelii K4. Pe placă, mai multe programe noi deodată se lovesc de regula „un singur lucru nou pe probă” (`REGULI.md` §6).
- **Propunerea (COADA nr. 21b):** în pași, fiecare oprit implicit: (1) `colsum_tab` cu „adună” + SIMULARE la bit; (2) coada dW pe 8
  biți; (3) `cap-dW` + regula pentru tabelul de simboluri; (4) planul fără `g` separat (−374 MiB) și proba pe placă cerută
  centrului. Predicțiile fiecărui pas se scriu înaintea codului lui. Regula propusă pentru SIMULARE (scrisă acum): gradientul pasului
  1 la n = 4 = drumul de azi **la bit** pe toți parametrii în afara tabelului de simboluri; acolo |Δ| ≤ 2 ulp relativ.

## 4. Rezultatul nr. 4 (T503, SIMULARE / CALCUL, `tests/sim_c168_p3_treapta_pe_lansare.rs`)

| # | Cifrele | Verdict |
|---|---|---|
| V4-1 | n = 4, 3 pași, 12 loturi diferite, zonele comune: cele 12 pierderi (9,703937 … 9,717897), cele 3 norme, greutățile după pasul 3, `acc`, copiile int8 — **identice la bit** | **DA** |
| V4-2 | QMD pe pas: azi 440, o dată 431 (**9 = 3 × 3 scoase** la fiecare pas); `q8_wmax` / `q8_wscale` / `q8_wq` rulate: azi 108, o dată 99 (= 3 × (4 × 8 perechi + 1)) | **DA** |
| V4-3 | același sărit pe drumul vechi: greutăți diferite 2 502 139 din 2 502 144, pierderi diferite 11 din 12 (doar micro-lotul 0 al pasului 1 la fel) | **DA — paza e necesară** |
| V4-4 | refuzate: altă lungime, i ≥ n, n = 3 / 0 / 128, copie după calcul (și la i = 0); fără copii → aceeași listă, 0 scoase; după copiile lotului (nemarcate) blocul trece | **DA** |
| V4-5 | semnele din etichetele profilului = cele din `Q8Kind` (113 QMD, 3 copii la început); `f16:copie-greutati` marcat, `inapoi:cap-dY-f16` nu | **DA** |
| V4-6 | #513 lot 6 `-wqa`: 583 QMD pe micro-lot, 580 la micro-loturile 1–3; + `f16_copy` → **12 mai puțin pe pasul 6 × 4**; DEDUS −5,4 ms din 273,4 (−1,98 %) | **DA** |

T503 4/4 PASS (a, b, c SIMULARE; d CALCUL). fmt; clippy `-D warnings` pe bibliotecă și pe fișierul de test atins; no_std; lib 624 PASS;
T416, T428d, T495, T501 PASS. **NOT TESTED pe placă.** Nota OS: `integration/cyber-universe/C-210_V4_greutati_o_data.md`.
