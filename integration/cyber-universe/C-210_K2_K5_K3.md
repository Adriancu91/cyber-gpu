# Notă pentru sesiunea OS: e25-revizie-motor K2, K5 (și K3, doar de știut)

Sesiunea Cyber-GPU 485, 23 dec 2026. Totul SIMULARE / MODEL (T502 3/3). Detaliile: `cyber-gpu/docs/C-210_K2_K5_K3.md`.
Nimic nou pentru placă. Rândurile sunt ale voastre (`kernel/src/drivers/gpu_i14.rs`, citit pe `main`); noi nu scriem în OS.

## K2 — punctul de control cu NaN în w, m, v (~19516 și `ckpt_513_find`)

1. După copia w, m, v: `let nf = nvidia_ga104::ckpt_guard::NonFinite::scan(&w, &m, &v);` (în locul lui `bad_n`; `nf.total()` = `bad_n`).
2. Scrierea: `save_with(&ckpt_guard::write_target(ckpt_path, &nf), …)` → un punct stricat merge la `….nefinit`, cel bun rămâne.
   În rând: `nf.row()` în locul „ATENTIE: N valori…”. Propunerea noastră: o rulare cu `!nf.clean()` se oprește sigur aici
   (următorii pași pornesc oricum din starea stricată); hotărârea e a voastră / a centrului.
3. La reluare, în `ckpt_513_find`, în locul verificării de azi (pierderi, norme, w):
   `ckpt_guard::resume_check(&w, &m, &v, &losses, &norms)?;` — mesajul spune zona.
4. Proba QEMU: un punct cu un NaN pus doar în `adam.m` → reluarea îl refuză (azi îl primește; T502 K2-3).

## K5 — amprenta datelor în semnătură (`ckpt_513_signature`, 21571)

1. La rularea din pachet: `sig = ckpt_guard::with_data(&sig, &sha_ferestre, &sha_index)?` (SHA-256 hex mic al lui `ferestre.bin` și
   `index.json`; aveți deja SHA-256 în OS, iar `ckpt_guard::sha256_hex` îl dă și el).
2. În `ckpt_513_find`, când semnăturile diferă, mesajul din `ckpt_guard::resume_data_verdict(theirs, sig)` („alte date” / „fara amprenta
   datelor” / „altui rand”). **Strict:** un punct scris înainte (fără amprentă) nu se reia — următoarea antrenare pornește oricum pe
   candidatul cu K1 reparat.
3. Atenție la `ckpt_513_after_patches`: amprenta să fie pusă **după** ce se scoate semnătura fazei pe bucăți, ca faza pe simboluri să
   găsească punctul fazei pe bucăți (aceleași date).
4. Proba QEMU: același rând, alt `ferestre.bin` cu aceeași mărime → „alte date”, rularea pornește de la pasul 1.

## K3 — de știut (nu e de legat)

Programele pe 8 biți de azi (`q8_div.glsl`) fac din NaN −127 și din ±infinit −127 cu scara rândului 1 (MODEL, DEDUS; T502 K3-2…K3-4):
pierderea rămâne număr. Paza „toate pierderile și normele numere: DA” **nu** prinde un NaN din activări pe drumul pe 8 biți. Proba pe placă
(cu `q8_rows` neschimbat, doar date alese) e cerută centrului; un numărător în program vine doar după ea.
