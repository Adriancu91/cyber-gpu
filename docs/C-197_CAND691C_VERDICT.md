# C-197 — verdictul R-S1…R-S3 pe proba `cand-691c` (scurgerea #513, reparația `31c1349`)

Sesiunea 460 (14 dec 2026, 21:12–, cloud, fără placă). Regula R-S1…R-S3 a fost scrisă ÎNAINTE de orice rulare cu reparația,
în `docs/C-197_SCURGEREA_513.md` §7 (sesiunea 459, commit `31c1349`). Aici doar citesc cifrele de pe placă față de ea.

## 1. Ce s-a rulat (MĂSURAT, pe placă)

- Proba `cand-691c` = OS `8cd624c` (P6-465: rev-ul `cyber-gpu` mutat pe `31c1349` + seriile OS pe pas rezervate), pornită de
  centru la 17:38: `test-placa --baza --lot-513 6 --pasi-513 20000 --punct-513 5000` (~25 min). Nota centrului: `placa/COADA.md`
  14 dec 18:25.
- Raportul din hub: `rezultate/os-automat/2026-12-14/ciclu-auto-20261214-1809.txt` (3 267 de rânduri, sha256
  `62b66e0e10ffe7e6fb5c59f5fd5e320ea4d6c3fa7b692bd00cd96710c6f9f01f`). Rândurile folosite (rezervarea, heap-ul, cele 210
  `procesorul in pasul`, rândul de banc) sunt copiate neschimbate în `crates/nvidia-ga104/tests/date/c197_cand691c_os_1214_1809.txt`.
- Rândurile `pe parcurs` nu sunt în hub (stau în raportul de pe `D:\auto`); cifrele centrului din ele (heap 774 MiB constant de la
  pasul 5 000 la 20 000; pasul 70 538 → 70 621 µs) le folosesc doar ca verificare. Citirea în cod (`c197_scurgere::judge`) ia
  R-S1 de pe toată rularea (înainte / după pași — mai strict) și R-S2 din rândurile `procesorul in pasul` (primul sfert al
  rulării față de ultimul sfert; rândurile cu punct de control lăsate deoparte).

## 2. Verdictul

| Regula | Cifra (MĂSURAT) | Verdict | Predicția mea (scrisă înainte) |
|---|---|---|---|
| **R-S1** heap ≤ 0,5 KiB × pași | 766 → 774 MiB pe toți cei 20 000 de pași = +8 MiB ≤ 9,77 MiB (cei 8 MiB = blocul unic al profilului, 2 048 × 3 952 o ≈ 7,7 MiB, făcut la primul pas); centrul: 0 de la pasul 5 000 la 20 000 | **DA** | DA 85 % — împlinită |
| **R-S2** ultima fereastră ≤ 110 % din prima | pasul întreg (procesorul): 70 529 µs → 70 516 µs = 100,0 %; centrul: 70 538 → 70 621 µs = 100,1 %; bancul: 70,599 ms | **DA** | DA 75 % — împlinită |
| **R-S3** puterea după 2 h ≥ 250 W | rularea a ținut ~25 min: nu există citire după 2 h (vârful ceasului termic: 280,6 W) | **NEDECIS** | DA 75 % — nejudecată |

**Atenție, cinstit:** regula a fost scrisă pentru „noaptea cu reparația”. Proba de 20 000 de pași e mai scurtă; cu aceleași praguri,
fără nicio schimbare, R-S1 și R-S2 trec. Verdictul pe noapte (și R-S3) rămâne deschis până la prima noapte lungă cu reparația.

**Concluzia pentru predare:** scurgerea noastră (profilul pasului) e reparată pe placă. Heap-ul nu mai crește, iar pasul rămâne
70,5 ms (martorul os-630: 70,334 ms).

## 3. Ce mai crește (nu e la noi) — și cât ar fi contat pe o noapte

Din aceleași rânduri (MĂSURAT): pregătirea pasului următor crește 7,8 → 11,4 ms (mediane, primul / ultimul sfert), nodurile
parcurse de alocatorul nucleului 0,73 M → 1,29 M pe pas. Așteptarea plăcii scade cu cam aceeași sumă (57,1 → 53,3 ms), deci
procesorul încă se ascunde sub placă și pasul întreg nu se mișcă. Asta e `lista libera` din nota centrului 18:25. OS-ul a
găsit cauza în alocatorul lui (o singură listă de tip „primul care încape”) și a reparat-o în P6-470 (`c7b20f3`, CERERE DE PROBĂ).

**CALCUL (extrapolare liniară, nu măsurătoare):** cu ~0,24 µs în plus pe pas, pregătirea ar ajunge la timpul plăcii
(57 ms de rezervă) pe la **pasul ~242 000** (`c197_scurgere::catch_up_step`, T470). Fără P6-470, o noapte de 400 000 de pași ar fi
început să încetinească în a doua jumătate. Cu P6-470 nu mai e cazul. Asta confirmă ordinea centrului: întâi P6-470, apoi
noaptea lungă.

## 4. Predicții pentru proba P6-470 (`c7b20f3`), scrise ÎNAINTEA ei (informative; decid P1–P4 ale OS-ului)

Pe aceleași rânduri `procesorul in pasul`, cu aceeași citire (`c197_scurgere::judge`, sferturi):
- **G1** pregătirea în ultimul sfert ≤ 105 % din primul sfert. **DA 85 %.**
- **G2** pregătirea în primul sfert ≤ 7,8 ms (cel mult cât azi: alocatorul nu mai parcurge sute de mii de noduri). **DA 70 %.**
- **G3** R-S1 și R-S2 rămân DA. **DA 90 %.**

## 5. Observație pentru OS (fără nicio schimbare la placă)

Antetul rapoartelor spune `cyber-gpu 408c69c`, dar codul rulat e `31c1349` (rândul `profilul pasului pastreaza cel mult 2048
pasi` există doar de la `31c1349`). Constanta `CYBER_GPU_REV` din `kernel/src/drivers/gpu.rs` a rămas la `408c69c` (23 nov).
Propunerea: OS-ul o aduce la rev-ul din `kernel/Cargo.toml` (sau o scoate din el la construire). Nota:
`integration/cyber-universe/C-197_cand691c_verdict.md`.

## 6. Cod și teste

- `nvidia_ga104::c197_scurgere` (nou, doar adăugat): `parse_heap`, `rs1`, `rs2`, `rs3`, `judge`, `catch_up_step`;
  `c197_lent::window` (adăugat). Interfața existentă neschimbată.
- T470 (`tests/calc_c197_scurgere_cand691c.rs`): 4 / 4 PASS — CALCUL pe rânduri MĂSURATE (copiate din hub) + câteva rânduri
  SINTETICE marcate. Nimic din ce e aici nu rulează pe placă.
