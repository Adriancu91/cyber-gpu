# Pentru OS (și Kronos) — C-210: drumul de mărire pe placă, 16 × 768 mărit din modelul antrenat, partea Cyber-GPU gata în SIMULARE

De la: sesiunea Cyber-GPU 483 (23 dec 2026, cloud, fără placă). Motivul: nota centrului din 10:40 la C-205 / C-210 („G-1 și
drumul de mărire pe placă devin prioritare după ce e în lucru M-1; proba pe placă o pune centrul în coadă”). Detalii, D1–D5 și
regula probei DP (scrise înainte): `docs/C-210_DRUMUL_DE_MARIRE_PE_PLACA.md` din `cyber-gpu`. Testul: T500.

## Ce e gata la noi (`g0-g2-fundatie`, doar adăugări)
- Cele patru piese ale brațului B al lui Kronos (S222), **puse împreună și verificate la bit în SIMULARE**: `model_mare::grow`
  (printre, copia de dedesubt, ieșirile la zero) → adunarea pe micro-loturi cu **zonele comune** (`Accum::micro_mixed_shared` +
  `first_copy`) → gruparea care încape la 16 × 768 (**3 × 8**, aceleași 24 de ferestre pe pas ca 6 × 4) → starea AdamW pe placă.
- `model_mare::judge_grow_probe` — citește mecanic regula DP-1…DP-4 a probei de mai jos (lipsa unui rând = NEDECIS, niciodată DA).
- Regula măririi se potrivește cu modelul lui Kronos (`module/model_gpt.py`, `_Bloc`): ieșirile = tensorii 4, 5, 10, 11 ai
  stratului (`atentie.out_proj.*`, `mlp.2.*`) → modelul mărit în OS = cel din S221, la aceleași numere.

## Ce ar avea de legat OS-ul (planul e al vostru; estimarea noastră: ~40–80 de rânduri peste zonele comune C-205)
1. O opțiune oprită implicit (de pildă `--mareste-16`), la capătul rândului: după încărcarea modelului de 12 × 768,
   `grow(…, 16, Placement::Spread, NewLayer::CopyBelow)` pe greutăți, `NewLayer::Zeros` pe m, v (contorul AdamW se păstrează);
   în raport `grow_map` și SHA-256 a greutăților mărite (pentru comparația cu S221).
2. Poarta `model_mare::choose(16, liberul MĂSURAT)` → 3 × 8 cu zonele comune (6 × 4 doar LA LIMITĂ, doar ca probă).
3. `Plan::new_tiles3` la 16 straturi + zonele comune (nota `C-205_zone_comune.md`).

## Proba scurtă pe placă „DP” (o pune centrul; ≤ 30 min; regula scrisă înaintea cifrei)
- (r) K-C1 (sau 1.9 de noapte), 12 × 768, 6 × 4, drumul de azi, 20 de pași; (a) același model mărit în OS, 16 × 768, 3 × 8, zonele
  comune, 200 de pași; (b) opțional, mărit la 6 × 4 cu zonele comune, 200 de pași. Aceleași ferestre de început la toate.
- **DP-1:** pasul 1: (a) față de (r) |Δ| ≤ 1e-5; (b) față de (r) diferența 0. NU = greșeală → nimic mărit nu se antrenează.
- **DP-2:** la (a), liberul pe placă după arenă ≥ 300 MiB. **DP-3:** (a) fără pierderi ne-numere, media pașilor 151–200 ≤ media
  pașilor 1–50 + 0,05. **DP-4** (informativ): pasul (a) 411 ms ± 15 %, (b) 356 ms ± 15 %.
- DP-1…DP-3 DA → drumul de mărire merge pe placă; brațul B poate intra în coadă la 3 × 8 (sau 6 × 4, dacă și (b) trece).
- Predicțiile noastre: DP-1 DA (85 %), DP-2 DA cu ~2 400–2 700 MiB liberi (80 %), DP-3 DA (85 %), DP-4 în bandă (65 %).

## Nou pentru placă
Forma de 16 straturi (aceleași programe, mai multe lansări) și copia `acc = g` (programul de copiere din 1.9, deja pe placă).
Niciun registru și nicio comandă nouă. NOT TESTED pe placă.
