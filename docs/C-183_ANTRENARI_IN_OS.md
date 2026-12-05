# C-183 punctul 3 — Antrenările Kronos în OS: ce lipsește (planul scurt)

Sesiunea Cyber-GPU 391, 5 dec 2026, ~21:15–22:30 (ora României). Cerut de Adrian în hub, `COMENZI.md` C-183 (5 dec 21:01):
„ținta e ca rularea de noapte S1xx să poată porni din OS, nu din Windows … poarta de calitate Kronos (examenul
neschimbat, aceeași măsură) rămâne obligatorie. Fără grabă care să strice măsurătorile.”

Doar document. Nimic rulat pe placă, nicio linie de driver schimbată. Planul se propune; ordinea și „da”-urile rămân la
Adrian, la sesiunea OS și la Kronos (supraveghetorul lui are coada lui, `plan/coada.md`).

Marcaje: **MĂSURAT** (cu dovada), **CITIT** (din cod / fișiere care există), **DEDUS** (socotit aici din cifre MĂSURATE
sau CITITE), **PROPUS** (de făcut).

## 1. De unde pornim (ce există azi)

| Ce | Azi în OS (prin crate-urile Cyber-GPU) | Dovada |
|---|---|---|
| pasul #513 pe placă (12 straturi, E 768, 12 capete, context 512, vocabular 16 384) | da: `antrenare-513`, lot 6, pasul pe 8 biți `--pas-q8` (`-wqa -cst -pmax` implicit), 10 pași | CITIT `cyber-universe/kernel/src/drivers/gpu_i14.rs` (`train_513_resident`) |
| viteza pasului | **69,77 ms pe pas (placa), 69,80 ms întreg, 44 027 simb/s**, arena **4 690 MiB** | MĂSURAT — `Cyber-hub/rezultate/os-automat/2026-12-05/gpu-jurnal-490.txt` (rândurile `kt antrenare-513 …`) |
| aceeași rețea în Windows (PyTorch, bf16) | 39 265 simb/s (linia #513, lot 12 × adunare 8, 5 ore) | MĂSURAT de Kronos — hub `integrare/kronos/FISA_ANTRENARE.md` §1 |
| adunarea loturilor (N micro-loturi, `loss / N`, tăierea 1,0, AdamW o dată) | da, în SIMULARE pe toate lanțurile (`grad_accum::Accum`, T414–T417); legată în OS ca `antrenare adunare-sim` (P6-363) | CITIT — `docs/C-170_G3_ADUNAREA_LOTURILOR.md`; hub `COMENZI.md` C-158 (19:30) |
| datele reale | doar pentru oracol: `--date-reale` citește bucățile Kronos (`index.json`, int16, SHA-256 verificat) la pozițiile S141 (10 pași, lot 2 sau 6) | CITIT `cyber-universe/kernel/src/shell/antrenare_mini.rs` (P6-261) |
| greutățile de start | generate în OS (±0,0346), nu cele ale lui Kronos | CITIT `gpu_i14.rs` (comentariul P6-172) |
| rata, AdamW | AdamW 0,9 / 0,999 / 1e-8 / scăderea 0,1 pe toți parametrii; rata și corecția după `t` intră ca scalari în cbuf-ul pasului optimizatorului, calculați pe procesor pentru fiecare pas | CITIT `gpu-compute/src/train.rs` (`AdamW::scalars(t)`), `nvidia-ga104/src/train_step.rs` (`OptScalars::adamw`) |
| citirea greutăților înapoi | există (`Plan::w` / `Plan::g` citite ca `f32`, despărțite pe tensori) | CITIT `train_step.rs` |
| fișierul de model KGR1 | OS-ul îl citește (Q8_0); formatul are și F32 (felul 0) | CITIT hub `integrare/kronos/format_greutati.md` |
| paza de temperatură | ceasul termic + pragul 80/85/70 °C, doar SIMULARE | CITIT `integration/cyber-universe/C-157_P5_ceas-termic.md` |
| cea mai lungă rulare continuă a pasului #513 în OS | zeci de pași (rândurile de probă) — niciodată minute întregi | CITIT — jurnalele `os-automat`; M4 („pasul pe ≥ 30 min”) e doar propus în `docs/C-170_G4_CEREREA_DE_VITEZA.md` |

Ce face o rulare de noapte Kronos (S160, CITIT din `cyberspace/plan/coada.md` și `unelte/laborator_date.py`,
`unelte/laborator_trepte.py`, `module/model_trepte.py`):

- **rețeaua** = cea a lui #513, pornită de la zero (sămânța 1163; încorporările din N(0; 0,02));
- **bugetul după ceas**: 40 de minute; rata de vârf 6e-4, încălzire 2 min, constantă, răcire liniară la 0 în ultimele 10 min;
- **faza pe bucăți** (Patch-Level Training, `--reteta 1 --k 4`): primele 16 minute, fiecare fereastră de 512 simboluri
  tăiată în 128 de bucăți de 4; intrarea = media încorporărilor celor 4, ieșirea = o distribuție, eroarea = media
  erorilor față de cele 4 simboluri ale bucății următoare; apoi faza obișnuită, cu aceleași greutăți și același AdamW;
- **lot 12 × 512, adunare 2** = 12 288 de simboluri pe pasul optimizatorului;
- **amestecul de date pe 7 grupe** (`en`, `wiki`, `web`, `carti`, `ro_alt`, `cod`, `numere`, cu ponderile din comandă),
  ferestre trase la sorți din harta `harta_surse_w2.json`;
- **bf16 cu autocast** în PyTorch; greutățile, gradientele și AdamW în F32;
- **la fiecare minut** un rând în `progres.csv`; paznicul: 7 000 MB sau 83 °C → oprire;
- **la sfârșit** `model.pt`, apoi examenele (română curat, `examen_bpb`, martorii cod / numere / fabule / europarl),
  SHA-256 pe 21 de fișiere înainte și după, raportul, commit, push.

## 2. Ce lipsește — lista întreagă

| # | Lipsește | Cine | Mărimea | Program nou pe placă? |
|---|---|---|---|---|
| L1 | **Bucla lungă**: pas după pas până la bugetul de minute, rata după ceas (încălzire / constantă / răcire), N = 4 micro-loturi de 6 (= cele 12 × 2 ale lui Kronos), oprire la NaN | Cyber-GPU (crate) + OS (comanda) | mică: rata e deja un scalar scris pe procesor la fiecare pas | nu |
| L2 | **Aceleași date ca în Windows**: ferestrele trase după amestecul pe 7 grupe | Kronos scrie **lista ferestrelor** (grupa, poziția, faza) pentru sămânța rulării; OS-ul doar o citește | ~1,6 MB pe 40 min (DEDUS: ~205 000 de ferestre × 8 o) | nu |
| L3 | **Aceeași pornire**: greutățile de start ale lui Kronos (sămânța 1163) | Kronos le scrie o dată ca KGR1 F32 (~392 MB) | un fișier | nu |
| L4 | **Faza pe bucăți (K = 4)** | Cyber-GPU | cea mai mare piesă: media încorporărilor înainte / înapoi + eroarea pe 4 ținte; atenția la T = 128 merge deja (`attn_fwd_tc` ia T multiplu de 64, CITIT) | **da: 2–3 programe mici** (NAK, cu oracol pe procesor) |
| L5 | **Salvarea modelului**: greutățile citite din placă → KGR1 F32 pe disc, la sfârșit și o dată la ~10 min (punct de siguranță) | Cyber-GPU (scrierea fișierului, în crate) + OS (discul) | 392 MB pe salvare (DEDUS: 98 032 128 parametri × 4 o) | nu |
| L6 | **Jurnalul rulării**: `progres.csv` la minut (pași, simboluri, eroarea, norma, rata, memoria, °C), `rezultat.json` la sfârșit; opțional `live/kronos.json` (C-182) | OS | mică | nu |
| L7 | **Paznicul**: °C (pragul Kronos 83, propunerea noastră 80/85/70) și memoria; oprire curată cu salvare | OS + Cyber-GPU (ceasul termic e gata în SIMULARE) | mică | nu (doar citiri deja folosite) |
| L8 | **Verificarea datelor**: SHA-256 pe fișierele citite, înainte și după | OS | mică (OS-ul o face deja pentru bucăți) | nu |
| L9 | **Locul pe disc**: bucățile (~2,68 GB, 27 de fișiere de 100 MB), harta, lista ferestrelor, modelele | OS — partiția nouă de pe SSD (C-184) | — | nu |
| L10 | **Trecerea modelului în Kronos**: KGR1 F32 → `model.pt` (aceeași `state_dict` ca `ModelGPT`), ca examenele neschimbate să-l citească | Kronos (o unealtă nouă în `unelte/`, cu test dus-întors) | mică | nu |
| L11 | **Examenul**: întâi în Windows, neschimbat, pe modelul trecut prin L10; abia mai târziu în OS (vezi §4, pasul E) | Kronos | — | nu |
| L12 | **Pornirea fără om**: OS-ul citește o coadă de rulări de pe disc la pornire (ca executantul Windows) | OS | medie | nu |

Ce **nu** lipsește (aleg conștient să nu facem): recalculul activărilor (nu e nevoie la 12 straturi); salvarea stărilor
AdamW pentru reluare (laboratorul nu reia rulări; o rulare căzută e „nevalidă”, ca acum); examenele de conversație
(S15 / S4 / chat) — nu fac parte din poarta S160.

## 3. Calcule (DEDUS, de verificat pe placă)

- **Memoria**: arena la lot 6 **4 690 MiB** (MĂSURAT) + zona de adunare `acc` 392 MB (~374 MiB, CALCUL din C-170 G3) =
  **~5 064 MiB**, sub regula de 7 GB a workstation-ului. Lotul 12 direct nu încape sigur → N = 4 × lot 6.
- **Viteza**: 6 × 512 / 69,8 ms = 44 000 simb/s ≈ **×1,12** față de PyTorch pe aceeași rețea (39 265). Un `vadd` al
  adunării ≈ 2,0–2,6 ms la fiecare micro-lot în plus (CALCUL C-170 G3) → la N = 4 ~−3 % → **~42 700 simb/s** pe faza
  obișnuită.
- **În 40 de minute** (fără faza pe bucăți): ~102 M simboluri, ~8 300 de pași ai optimizatorului. Faza pe bucăți e de
  ~4× mai rapidă în PyTorch; la noi la fel doar dacă programele L4 nu adaugă lansări scumpe (de măsurat).
- **Salvarea**: 392 MB; pe SSD (C-184) secunde, pe stick zeci de secunde (DEDUS: 10–40 MB/s) — de aceea punctul de
  siguranță se ia în afara ceasului antrenării, iar ceasul ratei îl ignoră.

**Atenție la măsură:** OS-ul trece prin mai multe simboluri în aceleași minute. Comparația „la minute egale” (ce
contează pentru Adrian) și cea „la simboluri egale” (calitatea pasului) se scriu amândouă; poarta o alege Kronos,
înainte de rulare.

## 4. Ordinea propusă (fiecare pas mic, testat, cu dovadă)

| Pas | Ce | Cine | Unde | Dovada cerută |
|---|---|---|---|---|
| **A0** | Pachetul de pornire al rețetei S160: greutățile de start (KGR1 F32), lista ferestrelor (pe faze), fișa rețetei (JSON: minute, rata, încălzire, răcire, K, minute pe bucăți, lot, adunare, AdamW, praguri); și unealta KGR1 F32 → `model.pt` (L10) | Kronos | procesor | test dus-întors: `model.pt` → KGR1 → `model.pt` = aceiași biți; lista = ferestrele trase de `laborator_date.py` cu aceeași sămânță |
| **G1** | Bucla lungă în crate (L1, L5, L6 partea de crate): rata după ceas, N = 4, oprirea la NaN, scrierea KGR1 F32 | Cyber-GPU | SIMULARE (modelul mic) | ~50 de pași cu rata schimbată la fiecare pas = oracolul procesorului; fișierul scris = greutățile din placă bit cu bit |
| **G2** | Faza pe bucăți (L4): media încorporărilor, eroarea pe 4 ținte, trecerea bucăți → simboluri cu același AdamW | Cyber-GPU | SIMULARE | față de oracolul procesorului (scris după `pierdere_bucati` a lui Kronos) ≤ 1e-3; predicțiile (registre, lansări) scrise înainte de cod |
| **O1** | Comanda OS (numele îl alege OS-ul, ex. `antrenare-kronos --fisa …`): datele de pe partiția C-184, SHA-256, `progres.csv`, `rezultat.json`, modelul, paznicul | OS | QEMU, modelul mic | test QEMU ca până acum |
| **P1** | Pe placă, în fereastra centrului: (a) **5 min** pe #513, faza obișnuită: viteza nu scade, °C, memoria, salvarea, pierderea coboară; (b) **M4: 30 min** (tot G4); (c) **echivalența**: aceeași pornire și aceleași ferestre, 10 min, OS față de PyTorch — curbele de pierdere în banda scrisă înainte | OS rulează, Cyber-GPU compară | placa | jurnalele `os-…`; banda pentru (c) o scrie Kronos înainte (zgomotul dintre semințe e deja MĂSURAT de el: S138 (0′) z = 0,0029 la română) |
| **K1** | **Poarta**: o rulare S160 întreagă (A la 40 min) pornită din OS; examenele lui Kronos, neschimbate, în Windows pe modelul trecut prin A0 | Kronos decide, cu „da”-ul lui Adrian | placa, noaptea | pragurile S160 (română ≤ 1,5343, `examen_bpb` ≤ 0,5444, cod ≤ 1,1302, numere ≤ 0,6156) și, scris înainte, cât de departe poate fi de S160 (1) (1,5171 / 0,5310) |
| **E** | Abia după K1: examenele bpb în OS (trecerea înainte pe placă, pe aceleași ferestre de 512) | Cyber-GPU + OS; Kronos judecă | placa | pe modele cunoscute (#513, ieșirea K1) aceleași cifre ca examenul Kronos, la o diferență scrisă înainte (diferența bf16 / F32 la examen e azi NU E ÎN JURNAL la Kronos) |
| **N** | Pornirea fără om (L12): coada de rulări pe disc, citită la pornire | OS | QEMU, apoi placa | o noapte întreagă |

Până la K1 trecut, antrenările de noapte rămân în Windows. Până la E trecut, examenele rămân în Windows.

## 5. Riscuri

1. **Nicio rulare lungă în OS până acum** — tot ce știm e pe zeci de pași. P1 (a) și (b) vin înaintea oricărei rulări
   judecate. Opririle cunoscute (`i7-citit`, 6 din ~490 de jurnale) sunt la pornire, nu în mijlocul pasului.
2. **Aritmetica diferă de Windows**: noi pe 8 biți (rețeta Kronos Q3, care a trecut P-II în S144, dar în PyTorch,
   cu o rotunjire imitată), Windows în bf16. De aceea K1 e o poartă, nu o formalitate; dacă pică, varianta e pasul mixt
   f16 (~105 ms, MĂSURAT os-554) — mai încet decât Windows.
3. **Faza pe bucăți e cod nou** (L4); dacă întârzie, o variantă intermediară e o rulare fără bucăți (rețeta 0), dar
   atunci comparația se face cu o rulare Windows tot fără bucăți (Kronos are deja rețeta 0 măsurată) — nu cu S160.
4. **Discul**: fără partiția C-184, datele (2,7 GB) și modelele (392 MB fiecare) stau pe stick — încape, dar salvarea
   e lentă și uzează stick-ul.
5. **Placa caldă 40 de minute**: în Windows 63–64 °C (MĂSURAT de Kronos); în OS nemăsurat → P1 (b).

## 6. Ce e nou pentru placă

Acum: **nimic** (document). Pe drum: doar L4 (2–3 programe noi, după G2) și rulări mai lungi. Niciun registru nou,
niciun firmware.
