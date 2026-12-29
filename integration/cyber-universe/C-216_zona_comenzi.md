# Notă pentru OS — C-216, proba-24: zona de comenzi și fereastra BAR0 (Cyber-GPU, sesiunea 545, 29 dec 2026)

Studiul întreg, cu predicțiile scrise înainte (`3330f81`) și verdictul: `docs/C-216_ZONA_COMENZI.md`. Totul e CALCUL /
SIMULARE, nimic rulat pe placă.

1. **Zona de comenzi 128 KiB → 1 MiB** (`gpu_i10::PUSH_BYTES = 0x100000`; generarea rămâne pe `PUSH_BYTES_TOKENS`).
   Biblioteca (T545): pasul de 24 × 768 3 × 8 (7.633 lansări, 30 + 1 părți, 367.376 o.) trece prin cercul `WorkQueue` de
   1 MiB fără opriri și fără amânări la orice tăietură; inelul GPFIFO al canalului de lucru = 0x400 intrări, în zbor ≤ 31.
   512 KiB ar ajunge (minimul cercului: 360 KiB); 1 MiB ține până la ~21.800 de lansări pe pas. Nou pentru placă: nimic.
2. **Rândul în poarta formei** (și în SIMULARE): `nvidia_ga104::gsp::work_queue::StepCut::guard(n_lansari, taietura, split)`
   (sau `one_piece`) `.fit_line(l.push.size)` → `comenzile unui pas: … -> INCAPE (rezerva …) / NU INCAPE (lipsesc …)`,
   socotit pe lungimea listei formei de pe placă înainte de orice mapare. Scenariul `-513-mareste-24-proba` a trecut
   123 / 123 fiindcă în SIMULARE pasul se face pe modelul mic (`gpu_i14.rs` r. 15443–15460), nu pe 24 × 768.
   `simulate_guard_steps(zona, &cut, pasi, ENTRIES, &no_ahead)` dă și ce s-ar amâna.
3. **Fereastra BAR0 (`vram_window`):** pe o citire 0xffffffff (sau PRIV) a registrului 0x1700 biblioteca nu mai scrie
   valoarea construită peste ea (azi: `0xffffffff <- 0xfc013388`, `gpu-jurnal-663.txt` r. 6324); întoarce același
   `HardwareFault 0xffffffff` și scrie nota `LOST_READ_NOTE`. Rândul `ks: … eroare hardware 0xffffffff` rămâne; scrierea
   greșită (probabil a 12-a „scriere blocată” la `i14-simbol`) dispare. De ce citirea dă 0xffffffff după o oprire
   timpurie: necunoscut.
4. **Raportul:** susținem e25-revizie-motor §6.3 — oprirea P6-307 și un rând cu 0 pași din N = `NU A RULAT`, nu `TRECE`.

**Predicția pentru proba-24 reluată** (aceeași listă `5d1531d6…`, zona 1 MiB; scrisă înainte): ZR-1 rândul „367376
octeti … din zona de comenzi de 1024 KiB”, fără oprirea P6-307 (95 %); ZR-2 `pasi rulati` > 0 la ambele rânduri (85 %);
ZR-3 `0 amanate` (80 %, informativ); ZR-4 16 × 768 6 × 4 tot 124.080 o. (95 %, inf.). Trece doar cu ZR-1 și ZR-2 DA.
