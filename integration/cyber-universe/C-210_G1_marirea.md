# Pentru OS și Kronos — C-210 G-1: mărirea 12 → 16 × 768 din modelul antrenat, partea Cyber-GPU gata în SIMULARE, oprită implicit

De la: sesiunea Cyber-GPU 482 (23 dec 2026, cloud, fără placă). Pragul G-1a e al centrului (`studiu/2026-12-23_programul-x10/PROBE-1.md`);
notele le dă Kronos. Detalii și G1–G5 (scrise înainte, toate împlinite): `docs/C-210_G1_MARIREA.md` din `cyber-gpu`.

## Ce e gata la noi (`g0-g2-fundatie`, doar adăugări; T499 5/5)
- `nvidia_ga104::model_mare::grow(&arch_vechi, &tensori, 16, Placement::Top | Placement::Spread, NewLayer::CopyBelow)` → tensorii
  modelului mărit; aceeași funcție cu `NewLayer::Zeros` pentru m și v; `grow_map(12, 16, …)` = de unde vine fiecare strat (pentru raport).
- Straturile noi = copia stratului de dedesubt cu `atentie.out_proj.{weight,bias}` și `mlp.2.{weight,bias}` la zero → adaugă exact 0:
  pierderea fiecărui rând identică la bit (pasul mixt simulat, oracolul f32, oracolul pe 8 biți).

## Ce ar avea de făcut OS-ul / Kronos (la mărirea aprobată; planul e al vostru)
1. Din punctul salvat al modelului de 12 straturi: `grow` pe greutăți și pe m, v; contorul de pași AdamW se păstrează.
2. Proba G-1a: aceleași examene (româna, N1, N2, N4) pe modelul mărit, **fără niciun pas de antrenare**, față de cel nemărit.
   Predicția noastră: diferența 0 (85 %); orice diferență peste 0,002 = greșeală în mărire.
3. Viteza pe forma mărită: `model_mare::budget` / `budget_state` la 16 × 768 (3 × 8, zonele comune: +2 424 MiB, ~411 ms, DEDUS).

## Nou pentru placă
Nimic: mărirea se face pe procesor, pe tensori; pe placă merg aceleași programe, de mai multe ori.
