# C-206 p. 5, partea Cyber-GPU — ce poate spune puntea despre placa video (doar citire)

Sesiunea 480, 22 dec 2026 (cloud, fără placă). Comanda: C-206 (Adrian, 22 dec 12:09–12:13), p. 5 „citire din toate dosarele
utile …, temperaturi, **placa video**”. Ordinea pașilor o propune sesiunea OS (1, 2, 3, 6, 5, 4); partea noastră e pregătită
dinainte, ca OS-ul s-o lege când ajunge la p. 5. **Etichetă: SIMULARE** (logică pură, tablouri sintetice). Nimic pe placă.

## 1. Problema

Puntea (OS, `kernel/src/net/punte.rs`) răspunde la cereri de la claude.ai. Dacă întreabă „cum e placa?”, singura cale cinstită
e o **copie în RAM** a ultimei citiri a tabloului (RUSD) pe care bucla de antrenare a OS-ului o face deja (la 5 s,
`Watch::EVERY_MS_DEFAULT`, `EarlyDashboard::read_at`). Puntea nu are voie să atingă placa: nicio comandă RM, niciun registru,
nici măcar pagina RUSD. Când nu rulează nicio lucrare, GSP-RM nu e pornit, deci **temperatura de acum nu se vede**: a o afla
ar cere pornirea plăcii, adică ceva nou pe placă (alt „da”).

Riscul de evitat: o valoare veche prezentată ca fiind de acum (de ex. 64 °C de acum 3 ore, când placa e la 84 °C).

## 2. Ce am scris (doar adăugări): `nvidia_ga104::gsp::card_view`

- `CardSnapshot` — copia: tabloul, ora citirii (ms de la pornire), vârsta valorii la citire (`StepSample::age_ms`), dacă
  paznicul oprise lucrarea.
- `classify(fapte, copia, acum, limite)` → una din patru stări:
  - **LUCREAZA** — lucrarea ține placa, GSP-RM citește, iar valoarea are cel mult 10 s (`silent_ms`, aceeași regulă ca a
    paznicului) și temperatura e citită. Numai aici apare cuvântul **MASURAT**, cu vârsta, banda 80 / 85 / 70 °C și dacă o
    lucrare nouă ar putea porni (`may_start` al paznicului).
  - **TABLOU MUT** — lucrarea ține placa, dar valoarea e mai veche de 10 s, vârsta e necunoscută, ceasul a dat înapoi sau
    temperatura n-a fost citită: nicio valoare de acum; ultima apare doar ca „NU e de acum”.
  - **ODIHNA** — nicio lucrare: „temperatura de acum nu se vede”; ultima citire, dacă există, doar cu „NU e de acum, acum N min”.
  - **LIPSESTE** — nicio placă NVIDIA pe PCI la pornire.
- `bridge_text` — textul punții (ASCII, ca celelalte rânduri ale ei); `may_start_now` — `Some` doar din LUCREAZA, altfel
  `None` („nu se poate spune de aici”); `reasons_short` — motivele încetinirii pe nume, cele care opresc lucrarea marcate.

## 3. Teste — T496, 9 / 9 PASS (SIMULARE)

`crates/nvidia-ga104/tests/sim_c206_placa_punte.rs`: placa lipsă; valori proaspete = MASURAT; regula de 10 s include vârsta
valorii (citită acum 4 s, dar cu marca veche de 7 s = 11 s → TABLOU MUT; exact 10 s încă LUCREAZA); vârstă necunoscută sau
ceas înapoi → niciodată LUCREAZA; ODIHNA nu spune niciodată MASURAT și nu dă banda paznicului; benzile la 70 / 71 / 79 / 80 /
84 / 85 °C; pornirea nouă doar rece și fără motiv de oprire; secțiunile necitite = „necitit”, fără temperatură = TABLOU MUT;
motivele pe nume. Plus: fmt, clippy `-D warnings`, `nvidia-ga104` no_std (x86_64-unknown-none), testele bibliotecii 622 PASS.

## 4. Pentru OS (nota: `integration/cyber-universe/C-206_placa_in_punte.md`)

Legarea, estimată (DEDUS) la ~30–50 de rânduri: o copie `Mutex<Option<CardSnapshot>>` scrisă la fiecare `read_at`, un semn
„citește acum” cât trăiește `EarlyDashboard` cu `start.polling()`, „placa există” din sondajul PCI de la pornire; în punte,
o unealtă `placa` doar de citire (sau un rând în `stare`) = `bridge_text(classify(...))`. Rev-ul `nvidia-ga104` nou.

**Nimic nou pentru placă:** nicio comandă, niciun registru, nicio citire în plus; copia se face la citirile care există deja.

## 5. Predicția și regula (scrise ÎNAINTEA oricărei cifre de pe placă)

La prima probă pe stick cu legarea OS (o rulare #513 de cel puțin 10 min + o cerere `placa` în timpul ei și una după ea):
- **P1 (LUCREAZA):** în timpul rulării, textul începe cu `placa video: LUCREAZA`, vârsta ≤ 10 s, iar temperatura diferă cu
  cel mult 2 °C de rândul `kw tabloul` din raport cel mai apropiat în timp. DA / NU. Predicție: DA (90 %).
- **P2 (ODIHNA):** după rulare, textul începe cu `placa video: ODIHNA` și nu conține `MASURAT`. DA / NU. Predicție: DA (95 %).
- **P3 (fără cost):** pasul rulării cu cereri `placa` rămâne în ±1 % față de aceeași rulare fără ele (sau față de martorul
  formei lui Kronos, 273,3 ms). DA / NU. Predicție: DA (95 %) — puntea citește doar RAM.
- Pasul trece doar cu P1, P2, P3 toate DA. Regula nu se schimbă după ce se văd cifrele.

Sursele: `rusd.rs` / `rusd_watch.rs` (ale noastre, din antetele NVIDIA MIT 570.144, deja în `docs/PROVENANCE.md`);
OS: `kernel/src/net/punte.rs`, `kernel/src/drivers/gpu_golden.rs` (citite, neschimbate). NOT TESTED pe placă.
