# C-210 G-1 — mărirea lui Kronos (12 → 16 × 768) din modelul antrenat, fără să-și piardă notele

Sesiunea Cyber-GPU 482 (a doua parte), 23 dec 2026, de la 09:42 (ora României), în cloud, **FĂRĂ placă**. Comanda: **C-210**, nota
centrului din 09:13 (Adrian 09:11): „pe lângă M-1, proba nouă G-1 … tot în simulare, oprit implicit”. Pragul e al centrului, scris
dinainte în `studiu/2026-12-23_programul-x10/PROBE-1.md`: **G-1a** — imediat după mărire, româna și N1 diferă de notele modelului
nemărit cu cel mult 0,002, iar N2 și N4 sunt aceleași numere. Testul nou: **T499** (`crates/nvidia-ga104/tests/sim_c210_marirea.rs`).
Nimic de aici n-a rulat pe placă. Notele (română, N1, N2, N4) le dă Kronos; noi verificăm ce stă sub ele: pierderea pe fiecare rând.

## 1. Cum se mărește fără să se schimbe nimic

Un strat al lui Kronos adaugă la „curentul” modelului două bucăți: `x + atenție(LN1(x))`, apoi `+ mlp(LN2(·))`. Fiecare bucată se
termină cu o înmulțire cu o matrice (`atentie.out_proj`, `mlp.2`) plus o deplasare. **Dacă aceste patru tensori sunt zero, stratul nou
adaugă exact 0**: `x + 0 = x` la bit, în f32 și pe drumul pe 16 / 8 biți al plăcii (0 rămâne 0 la rotunjire). Restul stratului nou
(LN-urile, `in_proj`, `mlp.0`) poate fi orice; îl luăm **copiat din stratul de dedesubt**, ca să pornească cu ceva deja învățat, nu cu
zgomot. Starea AdamW (m, v) a straturilor noi pornește de la zero; a celor vechi se păstrează.

Unde intră straturile noi (le alege Kronos; noi le dăm pe amândouă):
- **Sus** (`Placement::Top`): după ultimul strat (12 → 16: straturile 12–15 noi, copii ale stratului 11);
- **Printre** (`Placement::Spread`): câte unul după fiecare grup egal (12 → 16: după straturile 2, 5, 8, 11) — cere ca numărul
  vechi să se împartă exact la cel adăugat.

## 2. Ce adăugăm (doar adăugări)

`nvidia_ga104::model_mare::grow(from, params, to_layers, placement, NewLayer)` — tensorii în ordinea `named_parameters()`, noii în
locul ales; `NewLayer::CopyBelow` (copia stratului de dedesubt, cu cele patru ieșiri la zero) pentru greutăți, `NewLayer::Zeros`
pentru m și v. Plus `grow_map` (pentru fiecare strat nou: din ce strat vechi vine; pentru fiecare vechi: unde ajunge), ca OS-ul și
Kronos să scrie în raport ce s-a făcut. Nimic din drumul de azi nu o cheamă; OS-ul / Kronos o leagă la mărire, cu „da”-ul lui Adrian.

## 3. Predicțiile G1–G5 (scrise ÎNAINTEA codului; nu se schimbă după cifre)

Forma mini a SIMULĂRII = cea din T495 (vocabular 16 384, context 32, E 64, 4 capete, lot 2 × 32, AdamW, S = 1024). Modelul
„antrenat” = 2 straturi după 4 pași de antrenare în SIMULARE.

| Nr. | Ce | Regula | Predicția |
|---|---|---|---|
| G1 | pierderea pe fiecare rând, pe placa simulată | 2 → 3 (sus) și 2 → 4 (printre), pasul mixt pe 16 biți: pierderile pe toate cele 64 de rânduri, pe 3 loturi ținute deoparte, identice la bit cu modelul nemărit | DA, 85 % |
| G2 | același lucru pe oracolul f32 al procesorului | `gpu_compute::train::loss_and_grad`: pierderea medie identică la bit, 2 → 3 și 2 → 4 | DA, 90 % |
| G3 | modelul mărit învață | după un pas de antrenare pe modelul mărit, ieșirile straturilor noi (`out_proj`, `mlp.2`) nu mai sunt zero și pierderea pasului următor e finită | DA, 90 % |
| G4 | forma lui Kronos | 12 → 16 × 768: 16 straturi, 126 383 616 greutăți (= `arch(16)`), straturile vechi neschimbate la bit, cele patru ieșiri ale celor noi zero, restul = stratul de dedesubt; m, v noi zero; harta corectă la sus și printre | DA, 95 % |
| G5 | refuzurile | altă lățime / alte capete, mai puține straturi, printre cu împărțire neexactă (12 → 17), tensori lipsă sau de altă mărime | DA, 95 % |

**Pentru proba de pe placă (G-1a, pragul centrului):** dacă G1 trece, notele modelului mărit sunt **aceleași numere** ca ale celui
nemărit (diferență 0, mult sub 0,002), fiindcă fiecare pierdere de rând e aceeași la bit. Predicție: G-1a trece cu diferența 0 (85 %).

## 4. Rezultatul (după rulare)

`cargo test --release -p nvidia-ga104 --test sim_c210_marirea -- --nocapture` (sesiunea 482, 23 dec, ~73 s): **5 / 5 PASS**.

| Nr. | Rezultat | Predicția |
|---|---|---|
| G1 | **DA** (SIMULARE) — 2 → 3 (sus) și 2 → 4 (printre), planurile `Plain` și `Fused`, pasul mixt: 64 de rânduri × 3 loturi ținute deoparte, pierderile identice la bit | împlinită |
| G2 | **DA** (PROCESOR) — oracolul f32 și, în plus, oracolul pasului pe 8 biți (`loss_and_grad_q8`, lanțul de azi): pierderea identică la bit, 2 → 3 și 2 → 4 (un rând numai cu zerouri primește scara 1,0, produsul rămâne 0) | împlinită |
| G3 | **DA** (SIMULARE) — după un pas, cele patru ieșiri ale straturilor noi nu mai sunt zero; pierderea pasului următor finită | împlinită |
| G4 | **DA** (CALCUL) — 12 → 16 × 768: 126 383 616 greutăți; vechii neschimbați la bit; ieșirile noi zero; restul = stratul de dedesubt; m, v noi zero; harta: sus = 4 copii ale lui 11; printre = după 2, 5, 8, 11 | împlinită |
| G5 | **DA** — refuzurile (12 → 12, 12 → 10, printre 12 → 17, tensor lipsă / scurt, altă lățime) | împlinită |

**De știut, cinstit:** modelul „antrenat” al testului are doar 4 pași (pierderea ~9,72, aproape de început); identitatea la bit nu
depinde de cât a învățat modelul (adunăm exact 0), dar pe un model adevărat se vede abia la proba pe placă. **Ce înseamnă pentru
G-1a:** dacă placa face ce face simularea, notele modelului mărit sunt **aceleași numere** (diferența 0). Pe placă: NOT TESTED.
Ce nu spune: dacă mărirea „sus” sau „printre” învață mai bine — asta o pre-înregistrează Kronos (C-205 p. 3), cu „da”-ul lui Adrian.
