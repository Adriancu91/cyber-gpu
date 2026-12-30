# Notă pentru OS (C-216, Cyber-GPU 557): `--mareste-20` — calea mărirea 12 → 16 → 20 și lista v2

Doar observație; nu scriem în repo-ul OS. Sursa: predarea `e25-revizie-motor` R73-2…4 (`echipa-25/e25-revizie-motor/P20-SI-7cfb89d.md` §2)
și testul nostru T557 (`crates/nvidia-ga104/tests/calc_c216_candidat_mareste20.rs`, CALCUL / SIMULARE pe procesor, 6 / 6).

1. Pachetul are 12 straturi: `model_mare::grow(.., 20, Placement::Spread, ..)` direct din 12 dă `marire: printre cere impartire exacta`.
   Calea pe care o propunem pentru probă: **două apeluri** `grow` (12 → 16, apoi 16 → 20), ambele `Placement::Spread`, greutățile cu
   `NewLayer::CopyBelow`, m și v cu `NewLayer::Zeros`. Harta finală: `0 1 2 nou<2 nou<2 3 4 5 nou<5 nou<5 6 7 8 nou<8 nou<8 9 10 11 nou<11 nou<11`;
   aceeași funcție la bit ca modelul de 12 (T557-3); 154.735.104 greutăți. Nicio funcție nouă în bibliotecă.
2. Lista: `LISTA-PROPUSA-20x768-v2.txt` (630 o., `29342b8c9bceaf3c9f652104bda63869d3ccaa5830961e1c0d492a9167d76517`), cu
   `--adunare-fara-acc` ultimul cuvânt; lista veche (`ec554a6c…`) e înlocuită (`tools/verifica-rand.py`: ambele rânduri REFUZATE).
3. Zona de comenzi de 1 MiB și cele 5 locuri din R73-4 rămân cum le-a scris revizia.
