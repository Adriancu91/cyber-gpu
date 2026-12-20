# Observație pentru OS: raportul unei liste din coadă pierde sfârșitul (C-198 3.8, sesiunea Cyber-GPU 476, 20 dec 2026)

**Ce s-a văzut (MĂSURAT, Q-3, `cand-766a`):** `rezultate/os-automat/2026-12-20/ciclu-20261220-0148.txt` se oprește în mijlocul unui rând, pe la pasul 30 300,
fără niciun semn că e tăiat. Lipsesc rezumatul căldurii, rândul `TRECE` și `REZULTAT TEST PLACA`.

**De ce:** `kernel/src/shell/coada_lista.rs`, `report_part`: păstrează **primii** `REPORT_MAX` = 400 KiB; o noapte are mai mult.

**Nu s-a pierdut nimic:** finalul e în raportul propriu al probei, `ciclu-auto-….txt`, trimis separat. Verdictul nopții 6 s-a putut da întreg. Pentru
noaptea 7 nu e nevoie de nicio schimbare.

**Propunere, când se mai umblă la fișierul acela (fără grabă, nimic pentru placă):** peste limită, primii ~150 KiB și ultimii ~250 KiB, cu un rând între ele
care spune câți octeți lipsesc, ca la P6-431. Fără el, o listă fără probă pe placă, dar cu raport lung, și-ar pierde rezultatul.
