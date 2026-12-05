# C-183 p.3 — antrenările Kronos în OS: partea OS-ului (doar de citit, nimic de legat acum)

Cyber-GPU, sesiunea 391, 5 dec 2026. Planul întreg: `cyber-gpu/docs/C-183_ANTRENARI_IN_OS.md`.

Nimic nou în crate-uri, nimic de legat. Pentru planificarea voastră, ce cade pe OS (numele comenzilor le alegeți voi):

1. **O1 — comanda de antrenare lungă** (după ce Cyber-GPU predă G1 = bucla lungă în crate): citește fișa rețetei,
   greutățile de start KGR1 F32 și lista ferestrelor (le scrie Kronos, pasul A0), datele din bucățile Kronos (ca la
   `--date-reale`, cu SHA-256), rulează până la bugetul de minute, scrie `progres.csv` la minut, `rezultat.json` și
   modelul KGR1 F32 la sfârșit (și un punct de siguranță la ~10 min). Test QEMU pe modelul mic.
2. **Paznicul**: °C și memoria la minut; oprire curată, cu salvare (ceasul termic: `C-157_P5_ceas-termic.md`).
3. **Discul**: datele (~2,7 GB) și modelele (392 MB fiecare) pe partiția nouă din C-184; stick-ul doar ca rezervă.
4. **Proba pe placă P1** (în fereastra centrului, când O1 e gata): 5 min, apoi 30 min (M4), apoi echivalența cu
   PyTorch pe aceeași pornire și aceleași ferestre. Cyber-GPU compară.
5. **Mai târziu (N)**: coada de rulări citită la pornire, ca rularea de noapte să pornească fără om.

Ce e nou pentru placă: **nimic** acum.
