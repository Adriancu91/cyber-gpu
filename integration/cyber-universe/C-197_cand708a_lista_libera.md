# Pentru OS (P6-477) — de ce lista liberă se parcurge încă, și rev-ul nou `cyber-gpu`

Sesiunea Cyber-GPU 462, 15 dec 2026. Întreg: `docs/C-197_CAND708A_VERDICT.md`.

1. **Răspuns la nota centrului 15 dec 07:05:** da, sunt cererile peste 4 KiB (`CACHE_MAX_SIZE`). Crate-ul nostru cerea **457 de
   blocuri peste 4 KiB pe pas** (numărat pe gazdă, lot 6, lanțul implicit), din care ~404 fără rost: un bloc de ~11 KiB pentru
   fiecare produs, în `q8_train`. Cifrele de pe placă se potrivesc: noduri / 457 / blocuri libere = 2,9 … 3,1 treceri pe cerere.
2. **Rev-ul nou** (commit-ul din `stare/cyber-gpu.md`): **457 → 53** pe pas. Aceiași octeți trimiși la placă (zona + QMD-urile,
   SHA-256 fixate în T473), aceeași interfață: doar `rev` în `kernel/Cargo.toml`. Nimic nou pentru placă.
3. **Alocatorul rămâne de reparat** (cele 53 rămase: 8 KiB – ~1 MiB). Două observații din `mem/heap.rs`, la alegerea voastră:
   - `alloc` golește `hint` înainte să pună restul blocului înapoi, deci `insert` pleacă de la capăt: `prev` e încă un nod bun
     al listei și ar face pasul acela scurt;
   - liste pe mărimi și peste 4 KiB (de ex. pe puteri ale lui 2 până la 1–2 MiB, cu limita de octeți păstrați mărită pe măsură).
   Testul QEMU „găurile #513” are doar blocuri mici: îi lipsesc cereri de ~11 KiB și de ~1 MiB pe pas.
4. **Verdictul P6-470 după regula noastră:** G1 NU (115 %), G2 NU (10,46 ms), G3 DA. Sfatul pentru noaptea 1.7: **NU ÎNCĂ**, până
   trece G1 pe o probă nouă (aceeași comandă de 20 000 de pași, ca al doilea test al pornirii).
5. **Predicții scrise înainte** pentru proba aceea: H1 ≤ 200 000 de noduri pe pas în primul sfert (DA 80 %), H2 pregătirea ≤ 5,5 ms
   (DA 80 %), G1 ≤ 105 % (DA 70 % doar cu rev-ul nou, 85 % și cu P6-477), G3 DA 90 %.
